"""Adapters and child processes: `load` imports an adapter by module or file; `SESSION` starts a process in a group of
its own, `signal_group` and `terminate` stop that group (POSIX process groups; on Windows a new process group, ended
with `taskkill /T /F` for its whole tree); `utf8` puts an entry point in Python's UTF-8 mode on Windows."""

import contextlib
import importlib
import importlib.util
import os
import signal
import subprocess
import sys
from pathlib import Path


WINDOWS = os.name == "nt"
# Popen keyword arguments that put the child in a group of its own, the group `signal_group` stops
SESSION = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if WINDOWS else dict(start_new_session=True)


def load(spec, name="loaded"):
    """A module, file or attribute: `package.module`, `path/file.py`, or either followed by `:attribute` (a Windows
    drive's colon, as in `D:\\a.py`, is part of the path)."""
    drive = WINDOWS and len(spec) > 1 and spec[1] == ":" and spec[0].isalpha()
    head, body = (spec[:2], spec[2:]) if drive else ("", spec)
    target, _, attribute = body.rpartition(":") if ":" in body else (body, "", "")
    target = head + target
    if target.endswith(".py") or Path(target).exists():
        module_spec = importlib.util.spec_from_file_location(name, target)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    return getattr(module, attribute) if attribute else module


def utf8():
    """Make this process and its children read and write text as UTF-8. Windows' default is the locale's code page
    (GBK on Chinese Windows), which cannot read this repository's UTF-8 docs and logs: there, without Python's UTF-8
    mode, run this same command again with $PYTHONUTF8=1 (inherited by the simulator, SAM and model CLIs) and exit
    with its code. Call first in an entry point's main()."""
    if WINDOWS and not sys.flags.utf8_mode:
        os.environ["PYTHONUTF8"] = "1"
        sys.exit(subprocess.call([sys.executable, *sys.orig_argv[1:]]))


def signal_group(process, kill=False):
    """Ask the group `process` leads (started with `SESSION`) to stop (SIGTERM), or kill it (`kill`). A group already
    gone is fine. Windows has no TERM to send: asking does nothing (a CTRL_BREAK to a process that does not lead its
    own group reaches every process on the console, this one's caller included), and killing ends the whole tree."""
    if WINDOWS:
        if kill:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL if kill else signal.SIGTERM)


def terminate(process, grace=2.0):
    """Stop a process started with `SESSION` and its whole group: TERM, then KILL after `grace` s. The group is always
    killed at the end (a child may ignore TERM after its parent has exited)."""
    signal_group(process)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=grace)
    signal_group(process, kill=True)
    process.wait()
