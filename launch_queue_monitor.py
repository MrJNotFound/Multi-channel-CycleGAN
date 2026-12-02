"""Desktop monitor for existing background training queues."""

import json
from pathlib import Path
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from training.experiment_queue import queue_lock


RUNS = Path(__file__).resolve().parent / "runs"
STATUS = {"pending": "等待", "running": "训练中", "completed": "已完成", "paused": "已暂停",
          "interrupted": "已停止", "failed": "失败"}


def read_state(directory):
    return json.loads((directory / "queue_state.json").read_text(encoding="utf-8-sig"))


def queue_active(directory, state):
    if state["status"] != "running" or not (directory / "queue.lock").is_file():
        return False
    try:
        with queue_lock(directory):
            return False
    except RuntimeError:
        return True


def control_directory(directory, state):
    name = state.get("control_directory", "")
    if not re.fullmatch(r"\.queue-control-[a-zA-Z0-9_-]+", name):
        return None
    path = directory / name
    return path if path.is_dir() else None


def request_stop(directory, displayed_session, action):
    state = read_state(directory)
    control = control_directory(directory, state)
    if (action not in {"PAUSE", "STOP"} or control is None or
            displayed_session != control.name or not queue_active(directory, state)):
        raise ValueError("队列已经结束或切换，请查看最新状态。")
    # Each launch has its own control directory. A late click cannot stop a subsequent run.
    (control / action).touch()


def recent_log(directory, job_id, job):
    path = directory / "logs" / (Path(job_id).name + ".log")
    if not path.exists() and job.get("log"):
        path = Path(job["log"])
    if not path.is_file():
        return job.get("error", "")
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 32768))
        if size > 32768:
            stream.readline()
        lines = stream.read().decode("utf-8", errors="replace").splitlines()
    return "\n".join(line for line in lines if line.strip() and not line.startswith("@@MLCGUI "))


class QueueMonitor:
    def __init__(self, root, directory=None):
        self.root = root
        root.title("后台训练队列")
        root.geometry("880x560")
        self.directory = directory
        self.state = {}
        frame = ttk.Frame(root, padding=12)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(2, weight=1)
        frame.rowconfigure(4, weight=1)
        self.path = tk.StringVar(value="")
        self.status = tk.StringVar(value="")
        ttk.Label(frame, textvariable=self.path).grid(row=0, column=0, sticky="w")
        ttk.Button(frame, text="选择队列目录", command=self.browse).grid(row=0, column=1)
        ttk.Label(frame, textvariable=self.status).grid(row=1, column=0, columnspan=2, sticky="w", pady=8)

        self.table = ttk.Treeview(frame, columns=("job", "state", "epoch", "samples"),
                                  show="headings", height=7, selectmode="browse")
        for key, title, width in (("job", "实验", 265), ("state", "状态", 85),
                                  ("epoch", "Epoch", 85), ("samples", "本轮已处理 / 样本数", 140)):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, anchor="w")
        self.table.grid(row=2, column=0, columnspan=2, sticky="nsew")
        self.table.bind("<<TreeviewSelect>>", lambda _event: self.show_log())
        ttk.Label(frame, text="所选实验的最近日志").grid(row=3, column=0, sticky="w", pady=(8, 2))
        self.log = tk.Text(frame, height=9, wrap="word", state="disabled")
        self.log.grid(row=4, column=0, columnspan=2, sticky="nsew")

        buttons = ttk.Frame(frame)
        buttons.grid(row=5, column=0, columnspan=2, sticky="e", pady=(8, 0))
        self.pause = ttk.Button(buttons, text="本轮保存后停止队列", command=lambda: self.stop("PAUSE"))
        self.stop_now = ttk.Button(buttons, text="立即停止队列", command=lambda: self.stop("STOP"))
        self.pause.pack(side="left", padx=4)
        self.stop_now.pack(side="left")
        self.refresh()
        self.timer = root.after(2000, self.tick)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def tick(self):
        self.refresh()
        self.timer = self.root.after(2000, self.tick)

    def close(self):
        self.root.after_cancel(self.timer)
        self.root.destroy()

    def browse(self):
        folder = filedialog.askdirectory(parent=self.root, initialdir=self.directory.parent if self.directory else RUNS)
        if not folder:
            return
        selected = Path(folder)
        if not (selected / "queue_state.json").is_file():
            messagebox.showerror("选择队列", "请选择含 queue_state.json 的运行目录。", parent=self.root)
            return
        self.directory = selected
        self.table.delete(*self.table.get_children())
        self.refresh()

    def refresh(self):
        self.pause.state(["disabled"])
        self.stop_now.state(["disabled"])
        if self.directory is None:
            self.status.set("请选择要监视的训练队列。")
            return
        self.path.set(str(self.directory))
        try:
            self.state = read_state(self.directory)
            active = queue_active(self.directory, self.state)
            control = control_directory(self.directory, self.state) if active else None
            status = self.state["status"]
            display = STATUS.get(status, status)
            if status == "running" and not active:
                display = "调度器已退出，显示最后记录"
            elif active and control is None:
                display = "训练中（旧版队列仅可查看）"
            if control is not None:
                if (control / "STOP").is_file():
                    display = "已请求立即停止，等待当前批次结束"
                else:
                    self.stop_now.state(["!disabled"])
                    if (control / "PAUSE").is_file():
                        display = "将在本轮保存后停止"
                    else:
                        self.pause.state(["!disabled"])
            jobs = self.state["jobs"]
            done = sum(job["status"] == "completed" for job in jobs.values())
            self.status.set(f"{display}    已完成 {done} / {len(jobs)} 项")
            for key, job in jobs.items():
                p = job.get("progress", {})
                label = job.get("label", key)
                state = STATUS.get(job["status"], job["status"])
                epoch = f"{p['epoch']} / {p.get('final_epoch', '—')}" if "epoch" in p else "—"
                samples = f"{p['epoch_iter']} / {p.get('dataset_size', '—')}" if "epoch_iter" in p else "—"
                row = (label, state, epoch, samples)
                if self.table.exists(key):
                    self.table.item(key, values=row)
                else:
                    self.table.insert("", "end", iid=key, values=row)
            if jobs and not self.table.selection():
                key = self.state.get("current") or next(iter(jobs))
                if key in jobs:
                    self.table.selection_set(key)
                    self.table.see(key)
            self.show_log()
        except (OSError, ValueError, KeyError) as exc:
            self.status.set(f"暂时无法读取队列：{exc}")

    def show_log(self):
        selected = self.table.selection()
        jobs = self.state.get("jobs", {})
        try:
            text = recent_log(self.directory, selected[0], jobs[selected[0]]) if selected and selected[0] in jobs else ""
        except OSError as exc:
            text = str(exc)
        if self.log.get("1.0", "end-1c") != text:
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.log.insert("end", text)
            self.log.see("end")
            self.log.configure(state="disabled")

    def stop(self, action):
        session = self.state.get("control_directory")
        if action == "STOP" and not messagebox.askyesno(
            "立即停止队列", "在批次边界退出，本轮未保存的进度会丢失。确定停止？", parent=self.root
        ):
            return
        try:
            request_stop(self.directory, session, action)
        except (OSError, ValueError) as exc:
            messagebox.showerror("停止队列", str(exc), parent=self.root)
        self.refresh()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="directory containing queue_state.json")
    args = parser.parse_args()
    latest = max(RUNS.glob("*/queue_state.json"), key=lambda p: p.stat().st_mtime, default=None)
    root = tk.Tk()
    QueueMonitor(root, args.directory.resolve() if args.directory else (latest.parent if latest else None))
    root.mainloop()
