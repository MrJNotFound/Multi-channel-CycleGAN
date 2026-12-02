import sys
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image
import pytest
import torch

from launch_queue_monitor import read_state, request_stop
from training.experiment_queue import run_jobs


@pytest.mark.parametrize(("action", "expected"), [("PAUSE", "paused"), ("STOP", "interrupted")])
def test_monitor_stops_only_selected_queue_at_requested_boundary(tmp_path, monkeypatch, action, expected):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(var, "1")
    for side in ("A", "B"):
        folder = tmp_path / "dataset" / f"train{side}"
        folder.mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (64, 64), (60 + i, 50, 100)).save(folder / f"{i}.png")
    values = dict(model="cycle_gan_single_none_base", dataset_mode="unaligned", gpu_ids="-1",
                  num_threads=0, dataroot=str(tmp_path / "dataset"), checkpoints_dir=str(tmp_path / "weights"),
                  netG="resnet_6blocks", ngf=4, ndf=4, load_size=64, crop_size=64,
                  batch_size=1, n_epochs=2, n_epochs_decay=0, no_html=True, save_epoch_freq=5)
    jobs = [dict(id=name, label=name, values={**values, "name": name}) for name in ("first", "next")]
    run = tmp_path / "queue"
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run_jobs, jobs, run, {}, sys.executable)
        deadline = time.monotonic() + 60
        while not future.done() and time.monotonic() < deadline:
            if (run / "queue_state.json").exists():
                state = read_state(run)
                if state["jobs"]["first"].get("pid"):
                    break
            time.sleep(0.02)
        else:
            if future.done():
                future.result()
            pytest.fail("Training child did not become observable")
        with pytest.raises(ValueError):
            request_stop(run, "previous-session", action)
        request_stop(run, state["control_directory"], action)
        future.result(timeout=120)
    state = read_state(run)
    assert state["status"] == state["jobs"]["first"]["status"] == expected
    assert state["jobs"]["next"]["status"] == "pending"
    with pytest.raises(ValueError):
        request_stop(run, state["control_directory"], action)
    saved = tmp_path / "weights" / "first" / "latest_training_state.pth"
    if action == "PAUSE":
        assert torch.load(saved, weights_only=True, map_location="cpu")["next_epoch"] == 2
    else:
        assert not saved.exists()
