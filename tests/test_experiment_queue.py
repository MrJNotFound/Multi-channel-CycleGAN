import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training.experiment_queue import queue_lock, run_jobs, select_experiments


class ExperimentQueueTests(unittest.TestCase):
    def test_planned_five_epoch_stop_and_pause_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = root / 'child.py'
            for next_epoch in (2, 6):
                torch.save({'next_epoch': next_epoch}, root / f'fixture_{next_epoch}.pth')
            child.write_text('''import json,sys
from pathlib import Path
from shutil import copyfile
p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True)
if sys.argv[2]=='False':
 copyfile(Path(__file__).with_name('fixture_2.pth'), p/'latest_training_state.pth')
 print('@@MLCGUI '+json.dumps({'type':'run_paused','epoch':1}),flush=True)
else:
 copyfile(Path(__file__).with_name('fixture_6.pth'), p/'latest_training_state.pth')
 print('@@MLCGUI '+json.dumps({'type':'run_finished'}),flush=True)
''', encoding='utf-8')
            jobs = [dict(id='short', label='short', values=dict(
                name='short', checkpoints_dir=str(root / 'checkpoints'),
                n_epochs=100, n_epochs_decay=100, stop_after_epoch=5))]

            def command(values, python):
                return [python, str(child), str(Path(values['checkpoints_dir']) / values['name']),
                        str(values.get('continue_train', False))]

            with patch('training.experiment_queue.command_for', side_effect=command):
                run_jobs(jobs, root, {}, sys.executable)
                state = json.loads((root / 'queue_state.json').read_text())
                self.assertEqual(state['status'], 'paused')
                self.assertEqual(state['jobs']['short']['status'], 'paused')
                run_jobs(jobs, root, {}, sys.executable, resume=True)
            state = json.loads((root / 'queue_state.json').read_text())
            self.assertEqual(state['status'], 'completed')
            self.assertEqual([p.name for p in (root / 'checkpoints/short').glob('*training_state.pth')],
                             ['latest_training_state.pth'])

    def test_selection_is_unique_and_full_spif_is_last(self):
        plan = {'experiments': [{'id':'full','label':'SPIF'},
                                {'id':'a','label':'CycleGAN'},
                                {'id':'b','label':'SP-loss-only'}]}
        self.assertEqual([e['id'] for e in select_experiments(plan)], ['a','b','full'])
        self.assertEqual([e['id'] for e in select_experiments(plan,['full','b'])], ['b','full'])
        with self.assertRaises(ValueError):
            select_experiments(plan,['a','a'])
        with self.assertRaises(ValueError):
            select_experiments(plan,['missing'])

    def test_failure_stops_queue_resume_never_repeats_completed_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = root/'child.py'
            torch.save({'next_epoch': 2}, root / 'fixture_2.pth')
            torch.save({'next_epoch': 3}, root / 'fixture_3.pth')
            child.write_text('''import json,sys
from pathlib import Path
from shutil import copyfile
name,directory,resume=sys.argv[1:]
p=Path(directory); p.mkdir(parents=True,exist_ok=True)
with (p.parent.parent/'executed.txt').open('a') as f: f.write(name+'\\n')
failed = name=='second' and resume=='False'
copyfile(Path(__file__).with_name('fixture_2.pth' if failed else 'fixture_3.pth'), p/'latest_training_state.pth')
if failed: sys.exit(7)
print('@@MLCGUI '+json.dumps({'type':'run_finished','total_iters':2}),flush=True)
''',encoding='utf-8')
            jobs = [{'id':name,'label':name,'values':{
                'name':name,'checkpoints_dir':str(root/'checkpoints'),
                'n_epochs':1,'n_epochs_decay':1}}
                for name in ('first','second','third')]

            def command(values, python):
                return [python,str(child),values['name'],
                        str(Path(values['checkpoints_dir'])/values['name']),
                        str(values.get('continue_train',False))]

            with patch('training.experiment_queue.command_for',side_effect=command):
                with self.assertRaises(RuntimeError):
                    run_jobs(jobs,root,{},sys.executable)
                state=json.loads((root/'queue_state.json').read_text(encoding='utf-8'))
                self.assertEqual(state['jobs']['first']['status'],'completed')
                self.assertEqual(state['jobs']['second']['status'],'failed')
                self.assertEqual(state['jobs']['third']['status'],'pending')
                run_jobs(jobs,root,{},sys.executable,resume=True)
                run_jobs(jobs,root,{},sys.executable)
            self.assertEqual((root/'executed.txt').read_text().splitlines(),
                             ['first','second','second','third'])
            state=json.loads((root/'queue_state.json').read_text(encoding='utf-8'))
            self.assertEqual(state['status'],'completed')

    def test_complete_epoch_recovery_exports_weights_from_latest_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'checkpoints' / 'recover'
            names = ('G_A', 'G_B', 'D_A', 'D_B')
            networks = {name: {'weight': torch.tensor([index])} for index, name in enumerate(names)}
            stored_bundle = root / 'fixture.pth'
            torch.save({'next_epoch': 3, 'networks': networks}, stored_bundle)
            child = root / 'child.py'
            child.write_text('''import sys
from pathlib import Path
from shutil import copyfile
source, checkpoint = map(Path, sys.argv[1:])
checkpoint.mkdir(parents=True, exist_ok=True)
copyfile(source, checkpoint / 'latest_training_state.pth')
sys.exit(7)
''', encoding='utf-8')
            jobs = [dict(id='recover', label='recover', values=dict(
                name='recover', checkpoints_dir=str(checkpoint.parent),
                n_epochs=1, n_epochs_decay=1, complete_epoch_state=True))]
            with patch('training.experiment_queue.command_for', return_value=[
                sys.executable, str(child), str(stored_bundle), str(checkpoint),
            ]) as command:
                with self.assertRaises(RuntimeError):
                    run_jobs(jobs, root, {}, sys.executable)
                run_jobs(jobs, root, {}, sys.executable, resume=True)
                command.assert_called_once()

            status = json.loads((root / 'queue_state.json').read_text(encoding='utf-8'))
            self.assertTrue(status['jobs']['recover']['recovered_final_save'])
            self.assertEqual([p.name for p in checkpoint.glob('*training_state.pth')],
                             ['latest_training_state.pth'])
            for name in names:
                weights = torch.load(checkpoint / f'2_net_{name}.pth', weights_only=True)
                self.assertTrue(torch.equal(weights['weight'], networks[name]['weight']))

    def test_queue_lock_excludes_second_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            with queue_lock(directory):
                with self.assertRaises(RuntimeError):
                    with queue_lock(directory):
                        pass


if __name__=='__main__':
    unittest.main()
