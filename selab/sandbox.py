"""A bash sandbox for agents: they see the memories and a scratch dir, and nothing else.

Built on bubblewrap. Each `run` is one fresh bash in new namespaces:

  /memory   the memories to play with: read-only, or writable with memory_writable=True (then it
            is the caller's copy to lose: limits on /work's size do not cover it, only max_file_mb)
  /work     writable, the working dir and $HOME; persists between runs of one Sandbox
  /tmp      writable, small, emptied after every run
  /usr      read-only, the host's tools (grep, python3, ...)

Hidden: the home dir, the project (so gold answers in data/ and past results in out/), /etc (but
/etc/alternatives, which Debian's /usr/bin links into), /run
and the host's other processes. There is no network and the environment is empty. If bubblewrap
cannot start, the constructor raises: commands never run unsandboxed.

Limits: wall-clock timeout, output size, per-process memory, file size, process count, scratch size.
Memory is capped per process, not in total, and a sandbox stops mistakes and curious models, not
kernel exploits.
"""

from __future__ import annotations

import os
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from .paths import DATA, OUT

TMP_BYTES = 64 * 1024 * 1024
MAX_COMMAND_BYTES = 100_000  # stays under Linux's limit on one argument
LIMITS = 'ulimit -c 0; ulimit -v "$1"; ulimit -f "$2"; ulimit -u "$3"; shift 3; exec /usr/bin/bash -c "$1"'


class SandboxError(RuntimeError):
    """The sandbox cannot be used."""


@dataclass(frozen=True)
class Result:
    output: str  # stdout and stderr interleaved, then a note on any limit that was hit
    exit_code: int | None  # None when the command was killed for timing out
    timed_out: bool = False
    truncated: bool = False
    scratch_reset: bool = False


class Sandbox:
    def __init__(
        self,
        memory_dir: str | Path,
        timeout_s: float = 10.0,
        max_output_bytes: int = 16_384,
        max_memory_mb: int = 1024,
        max_file_mb: int = 64,
        max_processes: int = 256,
        max_scratch_mb: int = 256,
        memory_writable: bool = False,
    ):
        self.memory_dir = Path(memory_dir).resolve()
        if not self.memory_dir.is_dir():
            raise SandboxError(f"memory dir not found: {self.memory_dir}")
        for secret in (DATA.resolve(), OUT.resolve()):
            if self.memory_dir.is_relative_to(secret) or secret.is_relative_to(self.memory_dir):
                raise SandboxError(f"memory dir overlaps {secret}, which holds gold answers or results")
        self.bwrap = shutil.which("bwrap")
        if not self.bwrap:
            raise SandboxError("bubblewrap is not installed (bwrap not found)")
        self.timeout_s = timeout_s
        self.memory_writable = memory_writable
        self.max_output_bytes = max_output_bytes
        self.limits = [str(max_memory_mb * 1024), str(max_file_mb * 1024), str(max_processes)]
        self.max_scratch_bytes = max_scratch_mb * 1024 * 1024
        self.scratch = self._new_scratch()
        probe = self.run("true")
        if probe.exit_code != 0:
            self.close()
            raise SandboxError(f"bubblewrap failed to start: {probe.output.strip()}")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.scratch.cleanup()

    def run(self, command: str) -> Result:
        """Run one bash command. Never raises for anything the command itself does."""
        if "\0" in command or len(command.encode(errors="replace")) > MAX_COMMAND_BYTES:
            return Result("error: command is too long or contains a NUL byte", 2)
        deadline = time.monotonic() + self.timeout_s
        proc = subprocess.Popen(
            [*self._bwrap_args(), "/usr/bin/bash", "-c", LIMITS, "limits", *self.limits, command],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env={},  # --clearenv alone is not enough: bwrap's own process would keep the host's
            start_new_session=True,  # bwrap and its children form one group to kill on timeout
        )
        try:
            kept, dropped = self._read_until(proc, deadline)
            timed_out = not self._wait_until(proc, deadline) if not self._expired(deadline) else True
        finally:
            _kill_group(proc)
            proc.wait()

        notes = []
        if dropped:
            notes.append(f"[output truncated: first {len(kept)} of {len(kept) + dropped} bytes shown]")
        if timed_out:
            notes.append(f"[killed: exceeded the {self.timeout_s:g}s timeout]")
        scratch_reset = self._scratch_bytes() > self.max_scratch_bytes
        if scratch_reset:
            self.scratch.cleanup()
            self.scratch = self._new_scratch()
            notes.append(f"[/work emptied: over the {self.max_scratch_bytes // 2**20} MB limit]")
        text = kept.decode(errors="replace")
        if notes:
            text += ("" if not text or text.endswith("\n") else "\n") + "\n".join(notes) + "\n"
        return Result(text, None if timed_out else proc.returncode, timed_out, bool(dropped), scratch_reset)

    def _bwrap_args(self) -> list[str]:
        return [
            self.bwrap,
            "--unshare-all",  # includes the network: only an isolated loopback is left
            "--unshare-user",
            "--as-pid-1",  # no bwrap process inside, so /proc shows neither its arguments nor its state
            "--disable-userns",
            "--assert-userns-disabled",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--hostname", "sandbox",
            "--ro-bind", "/usr", "/usr",
            *_usr_links(),
            "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",  # Debian's /usr/bin/python3 links here
            "--proc", "/proc",
            "--dev", "/dev",
            "--remount-ro", "/dev",  # bwrap's /dev is an unbounded tmpfs that would otherwise fill RAM
            "--size", str(TMP_BYTES), "--tmpfs", "/tmp",
            "--bind" if self.memory_writable else "--ro-bind", str(self.memory_dir), "/memory",
            "--bind", self.scratch.name, "/work",
            "--remount-ro", "/",
            "--chdir", "/work",
            "--setenv", "PATH", "/usr/bin",
            "--setenv", "HOME", "/work",
            "--setenv", "TMPDIR", "/tmp",
            "--setenv", "LANG", "C.UTF-8",
        ]  # fmt: skip

    def _read_until(self, proc: subprocess.Popen, deadline: float) -> tuple[bytes, int]:
        """Read output until EOF or the deadline, keeping only the first max_output_bytes."""
        kept, dropped = bytearray(), 0
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while not self._expired(deadline) and selector.select(deadline - time.monotonic()):
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                room = self.max_output_bytes - len(kept)
                kept += chunk[:room]
                dropped += max(0, len(chunk) - room)
        proc.stdout.close()
        return bytes(kept), dropped

    @staticmethod
    def _expired(deadline: float) -> bool:
        return time.monotonic() >= deadline

    @staticmethod
    def _wait_until(proc: subprocess.Popen, deadline: float) -> bool:
        """A command can close its output and keep running, so EOF does not mean it has exited."""
        try:
            proc.wait(max(0.0, deadline - time.monotonic()))
            return True
        except subprocess.TimeoutExpired:
            return False

    @staticmethod
    def _new_scratch() -> tempfile.TemporaryDirectory:
        return tempfile.TemporaryDirectory(prefix="sandbox-work-", ignore_cleanup_errors=True)

    def _scratch_bytes(self) -> int:
        total = 0
        for root, _dirs, files in os.walk(self.scratch.name):
            for name in files:
                try:
                    total += os.lstat(os.path.join(root, name)).st_size
                except OSError:
                    pass
        return total


def _usr_links() -> list[str]:
    """/bin, /lib, ... as the host links them into /usr (Arch: /lib64 -> usr/lib; Debian: usr/lib64)."""
    args = []
    for name in ("bin", "lib", "lib32", "lib64"):
        host = Path("/") / name
        if host.is_symlink():
            args += ["--symlink", os.readlink(host), str(host)]
        elif name == "bin":
            args += ["--symlink", "usr/bin", "/bin"]
    return args


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
