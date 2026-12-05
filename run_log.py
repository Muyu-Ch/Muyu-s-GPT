"""Append-only run history with periodic heartbeats and artifact snapshots."""

from datetime import datetime
from pathlib import Path
import shutil
import signal
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parent


class RunLog:
    def __init__(self, kind, root=ROOT, heartbeat_seconds=30, console_seconds=5):
        self.root = Path(root)
        self.path = self.root / "RUN_HISTORY.md"
        self.kind = kind
        self.run_id = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.archive = self.root / "outputs" / "runs" / self.run_id
        self.heartbeat_seconds = heartbeat_seconds
        self.console_seconds = console_seconds
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.started = self.phase_started = self.activity = time.monotonic()
        self.last_console = self.last_disk = 0
        self.phase, self.done, self.total = "启动", None, None
        self.phase_times = {}

    def _write(self, text):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")

    def note(self, text):
        with self.lock:
            stamp = datetime.now().astimezone().isoformat(timespec="seconds")
            line = f"[{stamp}] {text}"
            print(line, flush=True)
            self._write(f"- {line}")

    def markdown(self, text):
        with self.lock:
            self._write("\n" + text + "\n")

    def _status(self):
        elapsed = time.monotonic() - self.phase_started
        text = self.phase
        if self.total is not None:
            text += f" | {self.done}/{self.total} ({self.done / max(1, self.total):.1%})"
            if self.done:
                rate = self.done / max(elapsed, .001)
                text += f" | {rate:.2f}/秒 | 预计剩余 {max(0, self.total - self.done) / rate:.0f}秒"
        return text + f" | 本阶段已用 {elapsed:.0f}秒"

    def update(self, phase, done=None, total=None):
        with self.lock:
            now = time.monotonic()
            changed = phase != self.phase
            if changed:
                self.phase_started = self.phase_times.setdefault(phase, now)
            self.phase, self.done, self.total, self.activity = phase, done, total, now
            final = total is not None and done == total
            if changed or final or now - self.last_disk >= self.heartbeat_seconds:
                self.note(self._status())
                self.last_disk = self.last_console = now
            elif now - self.last_console >= self.console_seconds:
                print(self._status(), flush=True)
                self.last_console = now

    def callback(self, phase):
        self.update(phase)
        return lambda done, total: self.update(phase, done, total)

    def snapshot(self, *paths):
        self.archive.mkdir(parents=True, exist_ok=True)
        for path in paths:
            path = Path(path)
            if path.is_dir():
                shutil.copytree(path, self.archive / path.name, dirs_exist_ok=True)
            elif path.is_file():
                shutil.copy2(path, self.archive / path.name)
        self.note(f"结果归档：outputs/runs/{self.run_id}/（不含模型权重）")

    def _heartbeat(self):
        while not self.stop.wait(self.heartbeat_seconds):
            with self.lock:
                idle = time.monotonic() - self.activity
                self.note(f"进程心跳 | {self._status()} | 距上次进度更新 {idle:.0f}秒")

    def __enter__(self):
        if not self.path.exists():
            self.path.write_text("# 训练与生成运行记录\n\n", encoding="utf-8")
        self.markdown(f"## {self.kind} · {self.run_id}")
        self.note("开始运行")
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()
        self.old_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, self._terminate)
        return self

    @staticmethod
    def _terminate(signum, frame):
        raise SystemExit(f"收到信号 {signum}")

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join(timeout=2)
        signal.signal(signal.SIGTERM, self.old_term)
        if exc_type is None:
            status = "完成"
        elif issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            status = f"中断：{exc_type.__name__}: {exc}"
        else:
            status = f"失败：{exc_type.__name__}: {exc}"
        self.note(f"{status} | 总用时 {time.monotonic() - self.started:.1f}秒")
        return False
