"""What the sandbox guarantees. These run real commands in real bubblewrap, offline."""

import os
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from selab import paths, sandbox
from selab.locomo import Conversation, export_memory
from selab.sandbox import Sandbox, SandboxError

HAS_BWRAP = shutil.which("bwrap") is not None


@unittest.skipUnless(HAS_BWRAP, "needs bubblewrap")
class SandboxTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.memory = Path(tmp.name) / "memory"
        self.memory.mkdir()
        (self.memory / "m.txt").write_text("remember me\n")
        self.outside = Path(tmp.name) / "outside.txt"
        self.outside.write_text("canary\n")

    def sandbox(self, **kwargs) -> Sandbox:
        box = Sandbox(self.memory, **kwargs)
        self.addCleanup(box.close)
        return box

    # What the agent can do

    def test_reads_memory_and_reports_exit_code(self):
        result = self.sandbox().run("grep -c remember /memory/m.txt; exit 3")
        self.assertEqual(result.output, "1\n")
        self.assertEqual(result.exit_code, 3)

    def test_stderr_is_captured(self):
        self.assertEqual(self.sandbox().run("echo oops >&2").output, "oops\n")

    def test_shell_tools_and_python_work(self):
        result = self.sandbox().run("python3 -c 'print(6*7)' | sed s/42/ok/")
        self.assertEqual(result.output, "ok\n")

    def test_scratch_persists_between_runs_only(self):
        box = self.sandbox()
        self.assertEqual(box.run("pwd; echo $HOME; echo note > n; echo t > /tmp/t").exit_code, 0)
        self.assertEqual(box.run("cat n").output, "note\n")
        self.assertNotEqual(box.run("cat /tmp/t").exit_code, 0)
        other = self.sandbox()
        self.assertNotEqual(other.run("cat n").exit_code, 0)

    # What the agent cannot reach

    def test_memory_and_system_are_read_only(self):
        box = self.sandbox()
        for target in ("/memory/x", "/memory/m.txt", "/usr/x", "/x", "/dev/x", "/dev/shm/x"):
            self.assertNotEqual(box.run(f"echo x > {target}").exit_code, 0, target)
        self.assertEqual((self.memory / "m.txt").read_text(), "remember me\n")
        self.assertEqual(box.run("echo x > /dev/null").exit_code, 0)

    def test_project_data_and_host_files_are_hidden(self):
        box = self.sandbox()
        hidden = [paths.PROJECT, paths.DATA, paths.OUT, Path.home(), self.outside]
        for path in hidden:
            self.assertNotEqual(box.run(f"ls '{path}'").exit_code, 0, path)
        top = set(box.run("ls /").output.split()) - {"etc"}  # /etc only on Debian, see below
        self.assertEqual(top, {"bin", "dev", "lib", "lib64", "memory", "proc", "tmp", "usr", "work"})
        self.assertEqual(box.run("ls /home /run /sys /root 2>/dev/null | wc -l").output, "0\n")
        self.assertIn(box.run("ls /etc 2>/dev/null").output, ("", "alternatives\n"))  # only Debian's symlink farm

    def test_environment_is_empty(self):
        with mock.patch.dict(os.environ, {"SETR_LLM_API_KEY": "canary"}):
            box = self.sandbox()
            result = box.run("env; cat /proc/*/environ /proc/*/cmdline 2>/dev/null")
        # assertFalse, so that a failure cannot print the host's real environment
        self.assertFalse("canary" in result.output or "SETR_" in result.output, "host environment leaked")
        self.assertFalse(os.environ.get("HOME", "?") in result.output, "host environment leaked")

    def test_no_bwrap_process_or_host_paths_in_proc(self):
        box = self.sandbox()
        self.assertEqual(box.run("cat /proc/1/comm").output, "cat\n")  # bash exec'd cat as PID 1
        output = box.run("cat /proc/*/cmdline").output
        self.assertFalse(str(self.memory) in output or box.scratch.name in output, "host path leaked")

    def test_host_file_descriptors_do_not_leak(self):
        with open(self.outside) as f:
            os.set_inheritable(f.fileno(), True)
            output = self.sandbox().run("ls -l /proc/self/fd").output
        self.assertNotIn("outside", output)

    def test_no_network_to_host_loopback(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            port = server.getsockname()[1]
            server.settimeout(0.3)
            result = self.sandbox().run(f"echo hi > /dev/tcp/127.0.0.1/{port}")
            self.assertNotEqual(result.exit_code, 0)
            with self.assertRaises(TimeoutError):
                server.accept()

    def test_no_routes_off_the_machine(self):
        self.assertEqual(self.sandbox().run("cat /proc/net/route | wc -l").output, "1\n")  # header only

    def test_only_its_own_processes_are_visible(self):
        output = self.sandbox().run("for p in /proc/[0-9]*; do cat $p/comm; done").output
        self.assertFalse(set(output.split()) - {"bash", "cat"}, "foreign process visible")

    # Limits

    def test_timeout_kills_everything(self):
        box = self.sandbox(timeout_s=0.5)
        start = time.monotonic()
        result = box.run("sleep 987.5 & sleep 987.5")
        self.assertLess(time.monotonic() - start, 3)
        self.assertTrue(result.timed_out)
        self.assertIsNone(result.exit_code)
        self.assertIn("timeout", result.output)
        self.assertNoHostProcess("sleep 987.5")

    def test_closing_output_does_not_escape_the_timeout(self):
        result = self.sandbox(timeout_s=0.5).run("exec >&- 2>&-; sleep 986.5")
        self.assertTrue(result.timed_out)
        self.assertNoHostProcess("sleep 986.5")

    def test_background_process_ends_with_its_command(self):
        start = time.monotonic()
        result = self.sandbox().run("setsid sleep 985.5 & echo done")
        self.assertLess(time.monotonic() - start, 3)
        self.assertEqual(result.output, "done\n")
        self.assertEqual(result.exit_code, 0)
        self.assertNoHostProcess("sleep 985.5")

    def test_output_is_capped_without_buffering_it_all(self):
        result = self.sandbox(max_output_bytes=100, timeout_s=0.5).run("yes")
        self.assertTrue(result.truncated)
        self.assertTrue(result.timed_out)
        self.assertLess(len(result.output), 300)

    def test_truncation_keeps_the_exit_code(self):
        result = self.sandbox(max_output_bytes=10).run("seq 1000; exit 4")
        self.assertTrue(result.truncated)
        self.assertEqual(result.exit_code, 4)
        self.assertIn("first 10 of 3893 bytes", result.output)

    def test_invalid_utf8_does_not_raise(self):
        self.assertIn("�", self.sandbox().run(r"printf '\xff'").output)

    def test_memory_limit(self):
        result = self.sandbox(max_memory_mb=256).run("python3 -c 'bytearray(10**9)' 2>&1 | tail -1")
        self.assertIn("MemoryError", result.output)

    def test_file_size_limit(self):
        box = self.sandbox(max_file_mb=1)
        box.run("head -c 5M /dev/zero > big")
        self.assertEqual(box.run("stat -c %s big").output, f"{1024 * 1024}\n")

    def test_tmp_size_limit(self):
        box = self.sandbox()
        result = box.run("head -c 100M /dev/zero > /tmp/a; head -c 100M /dev/zero > /tmp/b; du -sm /tmp | cut -f1")
        self.assertLessEqual(int(result.output.split()[-1]), sandbox.TMP_BYTES // 2**20)

    def test_process_limit_stops_fork_bombs(self):
        box = self.sandbox(max_processes=64, timeout_s=1)
        result = box.run("for i in $(seq 200); do sleep 984.5 2>/dev/null & done 2>/dev/null; echo /proc/[0-9]*")
        self.assertLess(len(result.output.split()), 70)
        self.assertNoHostProcess("sleep 984.5")

    def test_scratch_over_limit_is_emptied(self):
        box = self.sandbox(max_scratch_mb=1)
        result = box.run("head -c 2M /dev/zero > big")
        self.assertTrue(result.scratch_reset)
        self.assertIn("/work emptied", result.output)
        self.assertNotEqual(box.run("ls big").exit_code, 0)

    def test_close_removes_scratch_even_with_locked_dirs(self):
        box = self.sandbox()
        box.run("mkdir -p a/b; touch a/b/c; chmod 000 a/b a")
        scratch = box.scratch.name
        box.close()
        self.assertFalse(os.path.exists(scratch))

    def test_rejects_bad_commands_without_running_them(self):
        box = self.sandbox()
        self.assertEqual(box.run("a\0b").exit_code, 2)
        self.assertEqual(box.run("x" * 200_000).exit_code, 2)

    def test_many_threads_at_once(self):
        from concurrent.futures import ThreadPoolExecutor

        box = self.sandbox()
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(lambda i: box.run(f"echo {i}").output, range(32)))
        self.assertEqual(results, [f"{i}\n" for i in range(32)])

    # Fail closed

    def test_refuses_memory_dirs_that_expose_gold_answers(self):
        for path in (paths.DATA / "locomo", paths.PROJECT):
            path.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(SandboxError):
                Sandbox(path)

    def test_missing_memory_dir(self):
        with self.assertRaises(SandboxError):
            Sandbox(self.memory / "nope")

    def test_no_bubblewrap_means_no_sandbox(self):
        with mock.patch("shutil.which", return_value=None), self.assertRaises(SandboxError):
            Sandbox(self.memory)

    def test_broken_bubblewrap_means_no_sandbox(self):
        with mock.patch("shutil.which", return_value="/usr/bin/false"), self.assertRaises(SandboxError):
            Sandbox(self.memory)

    def assertNoHostProcess(self, marker: str) -> None:
        deadline = time.monotonic() + 2
        while subprocess.run(["pgrep", "-f", f"^{marker}"], capture_output=True).returncode == 0:
            self.assertLess(time.monotonic(), deadline, f"survivor: {marker}")
            time.sleep(0.05)


class ExportMemoryTest(unittest.TestCase):
    def test_only_turns_are_exported(self):
        qa = {"question": "SECRET-Q", "answer": "SECRET-A", "category": 1, "evidence": ["SECRET-E"]}
        conv = Conversation("c", ["[d] A: one", "[d] B: two"], {"SECRET-E": 0}, [qa])
        with tempfile.TemporaryDirectory() as tmp:
            path = export_memory(conv, Path(tmp) / "memory")
            self.assertEqual(path.read_text(), "[d] A: one\n[d] B: two\n")
            self.assertEqual(os.listdir(path.parent), ["turns.txt"])


if __name__ == "__main__":
    unittest.main()
