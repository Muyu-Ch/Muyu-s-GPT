"""Checks for progress callbacks and persistent run records: python -m unittest test_run_logging."""

from pathlib import Path
import tempfile
import threading
import unittest

import torch

from model import GPTLanguageModel, LoopedGPTLanguageModel
from run_log import RunLog


class LoggingTests(unittest.TestCase):
    def test_callbacks_preserve_sampling(self):
        torch.set_num_threads(1)
        for cls in (GPTLanguageModel, LoopedGPTLanguageModel):
            kwargs = {"n_layer": 2} if cls is GPTLanguageModel else {"n_loop": 2}
            model = cls(8, n_embd=16, n_head=2, block_size=8, dropout=0.0, **kwargs).eval()
            methods = [(model.generate, {})]
            if cls is LoopedGPTLanguageModel:
                methods += [(model.generate_n_loops, {"n_loops": 1}),
                            (model.generate_with_exit_gate, {"min_loops": 2})]
            for method, options in methods:
                seen = []
                x = torch.zeros((1, 1), dtype=torch.long)
                torch.manual_seed(21)
                expected = method(x, 5, **options)
                torch.manual_seed(21)
                actual = method(x, 5, progress_callback=lambda n, total: seen.append((n, total)), **options)
                pairs = zip(expected, actual) if isinstance(expected, tuple) else [(expected, actual)]
                for a, b in pairs:
                    self.assertTrue(torch.equal(a, b))
                self.assertEqual(seen, [(n, 5) for n in range(1, 6)])

    def test_runs_append_and_snapshot_survives_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "metrics.csv"
            source.write_text("old results")
            with RunLog("训练", root=root) as first:
                first.update("训练", 1, 2)
                first.snapshot(source)
            before = first.path.read_text()
            source.write_text("new results")
            with RunLog("生成", root=root) as second:
                second.update("生成", 2, 2)
            self.assertTrue(second.path.read_text().startswith(before))
            self.assertEqual((first.archive / source.name).read_text(), "old results")
            self.assertNotEqual(first.run_id, second.run_id)

    def test_failure_and_interrupt_are_recorded(self):
        with tempfile.TemporaryDirectory() as folder:
            for error in (RuntimeError("test failure"), KeyboardInterrupt()):
                with self.assertRaises(type(error)):
                    with RunLog("测试", root=folder):
                        raise error
            text = (Path(folder) / "RUN_HISTORY.md").read_text()
            self.assertIn("失败：RuntimeError", text)
            self.assertIn("中断：KeyboardInterrupt", text)

    def test_heartbeat_without_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            event = threading.Event()
            with RunLog("测试", root=folder, heartbeat_seconds=.02) as run:
                original = run.note

                def observe(text):
                    original(text)
                    if "进程心跳" in text:
                        event.set()

                run.note = observe
                self.assertTrue(event.wait(1))
            self.assertIn("距上次进度更新", run.path.read_text())


if __name__ == "__main__":
    unittest.main()
