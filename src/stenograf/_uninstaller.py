"""The script that takes stenograf off this computer once stenograf has exited.

:mod:`stenograf.uninstall` decides what goes; this file only carries it out.
It runs as a copy in a temporary folder, on the interpreter the environment
was built from, for the reason the updater does: the environment is among what
it deletes, and on Windows nothing inside a running program's folder can be
deleted. So it waits until every stenograf process is gone — the processes it
was handed, then the lock every stenograf process holds shared
(:func:`_updater.acquire`), for *every* install on the machine, since they
share the launchers and the data — and touches nothing at all if one is still
there. Then it leaves a sentence (:attr:`Request.notice`) for the app's next
start, because the person who clicked Remove has no window left to read it in
— and the same when only part of it could be removed.

Unlike :mod:`stenograf._updater`, it is no contract between releases: an app
copies *its own* copy of this file, so the request and the script that reads
it always come from the same release. It does import that module, copied
beside it, for the lock and the process helpers; both files are standard
library only, since neither may import the stenograf being deleted.

The order is chosen so that a failure halfway leaves something a person can
finish: the launchers go first (nothing can start the app while its files go),
then the program, then — only once nothing of the program can start — the
Windows Installed-apps entry that opens it, and the user's data last.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

if __package__:  # imported as stenograf._uninstaller: by the library, by the tests
    from stenograf import _updater
else:  # run as the copy; -I leaves its own folder off the path
    sys.dont_write_bytecode = True  # a __pycache__ would outlive the copy
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _updater  # pyright: ignore[reportMissingImports]

UNINSTALL_WAIT_S = 300.0


def settle(path: Path) -> Path:
    """``path`` as the file system will act on it: absolute, every folder on
    the way resolved, the last part kept as it is.

    The rules below judge a path by its name, and deletion follows the file
    system: ``stenograf-data/link/..`` *reads* as ``stenograf-data`` but *is*
    the folder above ``link``'s target. Resolving the folders on the way makes
    the two agree; the last part is left alone so a symlinked launcher is
    unlinked rather than its target deleted."""
    # Never os.path.abspath: it drops ".." on paper, which is the very mistake.
    absolute = path if path.is_absolute() else Path.cwd() / path
    if absolute.name in ("", ".", ".."):
        return Path(os.path.realpath(absolute))
    return Path(os.path.realpath(absolute.parent)) / absolute.name


@dataclass(frozen=True)
class Request:
    """What :func:`stenograf.uninstall.start` hands over, as JSON. Every path in
    it has been through :func:`settle`."""

    wait_pids: tuple[int, ...]
    lock_files: tuple[Path, ...]
    uv: str | None
    environment: Path | None
    bin_dir: Path | None
    launchers: tuple[Path, ...]
    registry_key: str | None
    data: tuple[Path, ...]
    keep: tuple[Path, ...]
    notice: Path | None = None
    """Where to say why nothing was removed, for the app's next start."""

    @classmethod
    def read(cls, path: Path) -> Request:
        raw = json.loads(path.read_text(encoding="utf-8"))

        def optional(key: str) -> Path | None:
            value = raw.get(key)
            return settle(Path(value)) if isinstance(value, str) and value else None

        def several(key: str) -> tuple[Path, ...]:
            return tuple(settle(Path(p)) for p in raw.get(key, ()))

        return cls(
            wait_pids=tuple(int(pid) for pid in raw.get("wait_pids", ())),
            lock_files=several("lock_files"),
            uv=raw.get("uv") or None,
            environment=optional("environment"),
            bin_dir=optional("bin_dir"),
            launchers=several("launchers"),
            registry_key=raw.get("registry_key") or None,
            data=several("data"),
            keep=several("keep"),
            notice=optional("notice"),
        )


def refusal(path: Path, keep: tuple[Path, ...]) -> str | None:
    """Why ``path`` must not be touched at all, or ``None`` when it may be.

    The second line of defence behind :func:`stenograf.uninstall.plan`, which
    applies the same rule: a wrong entry in a request must never become a
    deleted home folder. A folder has to say it is ours by its own name — one
    with stenograf in it, or a Hugging Face model folder. What may be touched
    is still not deleted whole when meetings are inside it (:func:`protected`).
    """
    settled = settle(path)
    home = Path(os.path.realpath(Path.home()))
    if settled == home or settled == Path(settled.anchor) or len(settled.parts) < 3:
        return "it is a top-level folder"
    if os.path.ismount(settled):
        return "it is a whole drive"  # /Volumes/stenograf-models: named for its job
    if any(settled == settle(kept) for kept in keep):
        return "it is where your meetings are"
    if settled.is_dir() and not _is_link(settled):
        name = settled.name.lower()
        if "stenograf" not in name and not name.startswith("models--"):
            return "its name does not say it belongs to stenograf"
        if is_meeting(settled):
            return "it is a meeting"
    return None


_MEETING_NAME = re.compile(r"meeting-\d{8}-\d{6}(-\d+)?")


def is_meeting(folder: Path) -> bool:
    """A meeting folder, by name or by what is in it.

    Generous on purpose, since a wrong yes costs a few kilobytes and a wrong
    no costs a meeting: any ``transcript.*`` (a crash checkpoint is
    ``transcript.partial.md``, subtitles are ``.srt``), any ``audio.*`` (0.1.0
    recorded ``audio.wav``), or the name every release gives the folder."""
    if _MEETING_NAME.fullmatch(folder.name):
        return True
    try:
        names = [entry.name for entry in os.scandir(folder) if entry.is_file()]
    except OSError:
        return True  # unreadable: assume the worst
    return any(name.startswith(("transcript.", "audio.")) for name in names)


def protected(folder: Path, keep: tuple[Path, ...]) -> list[Path]:
    """The folders inside ``folder`` (itself included) that must survive it.

    A kept path, and every meeting folder (:func:`is_meeting`). Looked for
    rather than trusted to the settings: ``[output] dir`` can point anywhere, a
    settings.toml that does not parse cannot say where, and early releases
    wrote their meetings into the data folder. A meeting folder is kept whole,
    notes and voiceprints included. Links are not followed: what they point at
    is not inside ``folder``.
    """
    kept = {settle(path) for path in keep}
    found = []
    for directory, folders, _files in os.walk(folder):
        here = Path(directory)
        if settle(here) in kept or is_meeting(here):
            found.append(here)
            folders.clear()  # whole: nothing below it is looked at, or deleted
            continue
        folders[:] = [name for name in folders if not _is_link(here / name)]
    return found


def _is_link(path: Path) -> bool:
    """A symlink, or a Windows junction — which ``is_symlink`` does not see."""
    return path.is_symlink() or bool(getattr(os.path, "isjunction", lambda _: False)(path))


class _Run:
    def __init__(self, request: Request, log: IO[str]) -> None:
        self.request = request
        self.log = log
        self.left: list[str] = []
        self.patient_until = 0.0
        """One deadline for the whole run, not one per file: beside a meeting
        every item is deleted on its own, and five stuck ones must not cost
        five waits."""

    def note(self, text: str) -> None:
        self.log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        self.log.flush()

    def wait_for_exit(self) -> bool:
        deadline = time.monotonic() + _updater.EXIT_WAIT_S
        while any(_updater.process_alive(pid) for pid in self.request.wait_pids):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.2)
        return True

    def give_up(self, sentence: str) -> int:
        """Stop with nothing removed, and tell the next start why."""
        self.note(f"{sentence} Nothing was removed.")
        self.tell(f"Stenograf was not removed: {sentence}")
        return 1

    def tell(self, sentence: str) -> None:
        """Leave ``sentence`` for the app's next start, or the next ``steno
        uninstall`` — whichever a person reaches for once nothing happened."""
        if self.request.notice is None:
            return
        with contextlib.suppress(OSError):
            self.request.notice.parent.mkdir(parents=True, exist_ok=True)
            self.request.notice.write_text(sentence, encoding="utf-8")

    def remove(self, path: Path) -> None:
        if not (path.exists() or _is_link(path)):
            return
        reason = refusal(path, self.request.keep)
        if reason is not None:
            self.note(f"left {path}: {reason}")
            self.left.append(str(path))
            return
        directory = path.is_dir() and not _is_link(path)
        guarded = protected(path, self.request.keep) if directory else []
        self._delete(path)
        if not (path.exists() or _is_link(path)):
            self.note(f"removed {path}")
            return
        for folder in guarded:
            self.note(f"kept {folder}: a meeting")
        stray = _outside(path, guarded) if directory else [path]
        if stray:
            self.note(f"could not remove {', '.join(str(p) for p in stray[:5])}")
            self.left.append(str(path))

    def _delete(self, path: Path) -> None:
        if _is_link(path):
            # A junction is removed like an empty folder, never walked into.
            with contextlib.suppress(OSError):
                if path.is_symlink():
                    path.unlink()
                else:
                    os.rmdir(path)
            return
        if not path.is_dir():
            self._retrying(lambda: _unlink(path), lambda: not path.exists())
            return
        guarded = protected(path, self.request.keep)
        if not guarded:
            self._retrying(
                lambda: shutil.rmtree(path, ignore_errors=True), lambda: not path.exists()
            )
            return
        if path in guarded:
            return
        try:
            children = list(path.iterdir())
        except OSError:
            return
        for child in children:
            self._delete(child)

    def _retrying(self, attempt: Callable[[], object], done: Callable[[], bool]) -> None:
        """``attempt()`` until ``done()`` or the run's patience is spent.

        Right after a process exits, Windows (and its virus scanner) can hold
        a file in its folder for a moment longer; the launcher that started a
        terminal command exits a moment after the command itself."""
        while True:
            attempt()
            if done() or time.monotonic() >= self.patient_until:
                return
            time.sleep(1.0)

    def remove_registry_key(self) -> None:
        key = self.request.registry_key
        if key is None or sys.platform != "win32":
            return
        import winreg

        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)
        except FileNotFoundError:
            return
        except OSError as exc:
            self.note(f"could not remove the registry entry {key}: {exc}")
            self.left.append(f"HKEY_CURRENT_USER\\{key}")
            return
        self.note(f"removed the registry entry {key}")

    def remove_program(self) -> bool:
        """Remove the uv tool environment; whether nothing is left that could start."""
        environment = self.request.environment
        if environment is None:
            return True
        if not _updater.names_stenograf(environment):
            self.note(f"left {environment}: it is not a stenograf installation")
            return True
        entrypoints = _entrypoints(environment)
        if self.request.uv is not None and self._uv_uninstall(environment):
            return True
        # No uv, or uv refused: what `uv tool uninstall` deletes is the folder
        # and the commands its receipt lists, so delete exactly those.
        self.note("removing the program without uv")
        for command in entrypoints:
            self.remove(command)
        # Judged ours above, once: a first attempt can take the receipt that says
        # so with it, and a second one that asked again would do nothing.
        self._retrying(
            lambda: shutil.rmtree(environment, ignore_errors=True),
            lambda: not environment.exists(),
        )
        if environment.exists():
            self.note(f"could not remove {environment}")
            self.left.append(str(environment))
            return not _can_start(environment)
        self.note(f"removed {environment}")
        return True

    def _uv_uninstall(self, environment: Path) -> bool:
        assert self.request.uv is not None
        variables = {**os.environ, "UV_TOOL_DIR": str(environment.parent)}
        if self.request.bin_dir is not None:
            variables["UV_TOOL_BIN_DIR"] = str(self.request.bin_dir)
        command = [self.request.uv, "tool", "uninstall", "stenograf"]
        self.note("running " + " ".join(command))
        try:
            done = subprocess.run(
                command,
                env=variables,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=UNINSTALL_WAIT_S,
                **_updater.quiet(),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.note(f"uv could not run: {exc}")
            return False
        self.note(done.stdout)
        return done.returncode == 0 and not environment.exists()


def _unlink(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


def _outside(folder: Path, guarded: list[Path]) -> list[Path]:
    """What is left under ``folder`` that no kept folder accounts for: files,
    and folders that hold no kept folder."""
    kept = [settle(path) for path in guarded]
    left = []
    for directory, folders, files in os.walk(folder):
        here = settle(Path(directory))
        if any(here.is_relative_to(path) for path in kept):
            folders.clear()
            continue
        if not any(path.is_relative_to(here) for path in kept):
            left.append(Path(directory))
            folders.clear()
            continue
        left.extend(Path(directory) / name for name in files)
        # A link to a folder is listed among the folders, and never walked.
        left.extend(Path(directory) / name for name in folders if _is_link(Path(directory) / name))
    return left


def _can_start(environment: Path) -> bool:
    """Whether the Installed-apps entry could still open stenograf from what is
    left of ``environment``. A terminal standing in the folder, or one library
    the virus scanner holds, leaves a remnant that cannot — and an entry whose
    Uninstall button starts nothing is one the user cannot get rid of."""
    package = environment / "Lib" / "site-packages" / "stenograf"
    return (environment / "Scripts" / "pythonw.exe").is_file() and (
        package / "__main__.py"
    ).is_file()


def _entrypoints(environment: Path) -> list[Path]:
    """The commands uv put on PATH for this environment, from its receipt."""
    try:
        receipt = tomllib.loads((environment / "uv-receipt.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    tool = receipt.get("tool")
    entries = tool.get("entrypoints") if isinstance(tool, dict) else None
    paths = []
    for entry in entries or ():
        if isinstance(entry, dict) and isinstance(entry.get("install-path"), str):
            path = settle(Path(entry["install-path"]))
            if path.name.lower().removesuffix(".exe") in ("steno", "stenograf"):
                paths.append(path)
    return paths


def run(request: Request, log: IO[str]) -> int:
    """Carry the request out; 0 when everything named in it is gone."""
    job = _Run(request, log)
    job.note("--- uninstall ---")
    if not job.wait_for_exit():
        return job.give_up("Stenograf did not close.")
    with contextlib.ExitStack() as locks:
        for lock_file in request.lock_files:
            try:
                locks.enter_context(
                    _updater.acquire_within(lock_file, exclusive=True, seconds=_updater.LOCK_WAIT_S)
                )
            except _updater.LockHeld:
                return job.give_up(
                    "Stenograf was started again, or is running elsewhere (a meeting in a "
                    "terminal?)."
                )
            except OSError as exc:
                # A file system that cannot lock at all (some network homes): the
                # processes we were handed are gone, the best answer there is.
                job.note(f"could not take {lock_file} ({exc}); going on")
        job.patient_until = time.monotonic() + _updater.RENAME_WAIT_S
        with _updater._uninterrupted():
            for launcher in request.launchers:
                job.remove(launcher)
            if job.remove_program():
                job.remove_registry_key()
            else:
                job.note("kept the Installed apps entry: the program can still start")
            locks.close()  # they live in a folder about to be deleted
            for folder in request.data:
                job.remove(folder)
    if job.left:
        job.note("left behind: " + ", ".join(job.left))
        job.tell(
            "Stenograf was only partly removed. Still there: "
            + ", ".join(job.left[:3])
            + (" …" if len(job.left) > 3 else "")
        )
        return 1
    job.note("done")
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1:
        print("usage: _uninstaller.py REQUEST.json", file=sys.stderr)
        return 2
    request_file = Path(arguments[0]).absolute()
    folder = request_file.parent
    # Not a folder this run deletes, and on Windows not one it could while
    # standing in it.
    with contextlib.suppress(OSError):
        os.chdir(folder)
    request = Request.read(request_file)
    with (folder / "uninstall.log").open("a", encoding="utf-8") as log:
        code = run(request, log)
    # The log stays, for whoever wonders what happened; the operating system
    # clears its temporary folder in time.
    for name in ("_uninstaller.py", "_updater.py", request_file.name):
        with contextlib.suppress(OSError):
            (folder / name).unlink()
    return code


if __name__ == "__main__":
    sys.exit(main())
