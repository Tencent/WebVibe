#!/usr/bin/env python3
"""Run a command as a child subreaper so its orphaned descendants are reaped.

PID 1 in this pod is `sleep infinity`, which never reaps, so every Chromium
launch would otherwise leave zombies that count against the cgroup pid limit.
Usage: reaper.py command [args ...]. Exits with the command's status once no
descendant is left. SIGTERM and SIGINT are forwarded to the command.
"""
import ctypes
import os
import signal
import sys

PR_SET_CHILD_SUBREAPER = 36


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: reaper.py command [args ...]")
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER) failed")
    child = os.fork()
    if child == 0:
        os.execvp(sys.argv[1], sys.argv[1:])
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, _frame: os.kill(child, signum))
    status = 0
    while True:
        try:
            pid, raw = os.waitpid(-1, 0)
        except ChildProcessError:
            return status
        except InterruptedError:
            continue
        if pid == child:
            status = os.waitstatus_to_exitcode(raw)
            if status < 0:
                status = 128 - status


if __name__ == "__main__":
    raise SystemExit(main())
