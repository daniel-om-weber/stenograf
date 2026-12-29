"""Taking stenograf off a computer: what the plan lists and what the script deletes.

The script runs against a pretend machine in a temporary folder, with
``fake_uv.py`` playing uv. Two things are asserted throughout: what is gone
afterwards, and that the meetings are not.
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from click.testing import CliRunner
from conftest import TOOL_TIMEOUT_S
from fake_uv import build_environment

from stenograf import _uninstaller, _updater, uninstall, update
from stenograf._uninstaller import Request, protected, refusal

FAKE_UV = Path(__file__).parent / "fake_uv.py"

posix_uv = pytest.mark.skipif(sys.platform == "win32", reason="the pretend uv is a shell script")


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch):
    monkeypatch.setattr(_updater, "EXIT_WAIT_S", 1.0)
    monkeypatch.setattr(_updater, "LOCK_WAIT_S", 0.5)
    monkeypatch.setattr(_updater, "RENAME_WAIT_S", 0.5)


class Machine:
    """A pretend standard install with everything the script touches around it."""

    def __init__(self, root: Path, monkeypatch) -> None:
        self.home = root / "home"
        monkeypatch.setenv("HOME", str(self.home))
        monkeypatch.setenv("USERPROFILE", str(self.home))
        self.tool_dir = self.home / "uv" / "tools"
        self.environment = self.tool_dir / "stenograf"
        self.bin_dir = self.home / "bin"
        self.bin_dir.mkdir(parents=True)
        build_environment(self.environment, "0.9.1")
        self.commands = [self.bin_dir / "steno", self.bin_dir / "stenograf"]
        for command in self.commands:
            command.write_text("#!/bin/sh\n", encoding="utf-8")
        entries = ",\n".join(
            f'  {{ name = "{p.name}", install-path = {json.dumps(str(p))} }}' for p in self.commands
        )
        (self.environment / "uv-receipt.toml").write_text(
            f'[tool]\nrequirements = [{{ name = "stenograf" }}]\nentrypoints = [\n{entries}\n]\n',
            encoding="utf-8",
        )
        self.app = self.home / "Applications" / "Stenograf.app"
        (self.app / "Contents").mkdir(parents=True)
        (self.app / "Contents" / "Info.plist").write_text("plist", encoding="utf-8")
        self.data = self.home / "Library" / "Application Support" / "stenograf"
        self.data.mkdir(parents=True)
        (self.data / "settings.toml").write_text("", encoding="utf-8")
        (self.data / "profiles.json").write_text("{}", encoding="utf-8")
        self.cache = self.home / "Library" / "Caches" / "stenograf"
        (self.cache / "nemotron").mkdir(parents=True)
        self.meetings = self.home / "Documents" / "Meetings"
        self.meeting = self.meetings / "meeting-20261127-100000"
        self.meeting.mkdir(parents=True)
        (self.meeting / "transcript.md").write_text("hello", encoding="utf-8")
        monkeypatch.delenv("STENOGRAF_CACHE", raising=False)
        monkeypatch.setattr(update, "find_uv", lambda: None)  # plan() asks; nothing runs it
        self.lock = self.data / "update" / "0123456789ab" / "in-use.lock"
        self.lock.parent.mkdir(parents=True)
        self.log_file = root / "uninstall.log"
        self.uv_log = root / "uv-calls.jsonl"
        self.uv = root / "uv-wrapper"
        self.uv.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_UV}" "$@"\n')
        self.uv.chmod(0o755)
        monkeypatch.setenv("FAKE_UV_LOG", str(self.uv_log))
        self._monkeypatch = monkeypatch

    def mode(self, mode: str) -> None:
        self._monkeypatch.setenv("FAKE_UV_MODE", mode)

    def request(self, **changes) -> Request:
        fields = {
            "wait_pids": (),
            "lock_files": (self.lock,),
            "uv": str(self.uv),
            "environment": self.environment,
            "bin_dir": self.bin_dir,
            "launchers": (self.app,),
            "registry_key": None,
            "data": (self.data, self.cache),
            "keep": (self.meetings,),
        }
        fields.update(changes)
        return Request(**fields)

    def run(self, request: Request | None = None) -> int:
        with self.log_file.open("a", encoding="utf-8") as log:
            return _uninstaller.run(request or self.request(), log)

    @property
    def log(self) -> str:
        return self.log_file.read_text(encoding="utf-8")

    def untouched(self) -> bool:
        return all(
            path.exists()
            for path in (self.app, self.environment, self.data, self.cache, *self.commands)
        )


@pytest.fixture
def machine(tmp_path, monkeypatch):
    return Machine(tmp_path, monkeypatch)


# -- the script ---------------------------------------------------------------


@posix_uv
def test_everything_goes_but_the_meetings(machine):
    assert machine.run() == 0, machine.log

    for path in (machine.app, machine.environment, machine.data, machine.cache, *machine.commands):
        assert not path.exists(), path
    assert (machine.meeting / "transcript.md").read_text(encoding="utf-8") == "hello"
    calls = [json.loads(line) for line in machine.uv_log.read_text().splitlines()]
    assert calls == [
        {
            "argv": ["tool", "uninstall", "stenograf"],
            "tool_dir": str(machine.tool_dir),
            "bin_dir": str(machine.bin_dir),
        }
    ]


def test_meetings_inside_a_stenograf_folder_survive_it_whole(machine):
    # Early releases wrote meetings into the data folder; Daniel's own machine
    # still has one there (found by the first dry run, 2026-11-27).
    old = machine.data / "meetings" / "meeting-20260710-171459"
    old.mkdir(parents=True)
    for name in ("transcript.md", "transcript.notes.md", "voiceprints.json"):
        (old / name).write_text(name, encoding="utf-8")

    assert machine.run(machine.request(uv=None)) == 0, machine.log

    assert sorted(p.name for p in old.iterdir()) == [
        "transcript.md",
        "transcript.notes.md",
        "voiceprints.json",
    ]
    assert sorted(p.name for p in machine.data.iterdir()) == ["meetings"]
    assert not machine.cache.exists()


def test_without_uv_the_program_goes_by_its_receipt(machine):
    assert machine.run(machine.request(uv=None)) == 0, machine.log

    assert not machine.environment.exists()
    assert not any(command.exists() for command in machine.commands)


@posix_uv
def test_when_uv_refuses_the_receipt_does_it(machine):
    machine.mode("fail")

    assert machine.run() == 0, machine.log

    assert not machine.environment.exists()
    assert not any(command.exists() for command in machine.commands)


def test_nothing_is_touched_while_stenograf_runs_elsewhere(machine):
    # A meeting in a terminal holds the lock shared, as every stenograf does.
    other = _updater.acquire(machine.lock, exclusive=False)
    try:
        assert machine.run() == 1
    finally:
        other.close()

    assert machine.untouched()
    assert "running elsewhere" in machine.log


def test_nothing_is_touched_while_the_app_has_not_exited(machine):
    app = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert machine.run(machine.request(wait_pids=(app.pid,))) == 1
    finally:
        app.kill()
        app.wait(timeout=TOOL_TIMEOUT_S)

    assert machine.untouched()
    assert "did not close" in machine.log


def test_a_folder_that_does_not_say_it_is_stenograf_s_is_left(machine):
    pictures = machine.home / "Pictures"
    pictures.mkdir()
    (pictures / "holiday.jpg").write_bytes(b"jpg")

    assert machine.run(machine.request(data=(pictures,), uv=None)) == 1

    assert (pictures / "holiday.jpg").exists()
    assert "does not say it belongs to stenograf" in machine.log


def test_a_folder_that_is_not_a_stenograf_install_is_not_uninstalled(machine):
    (machine.environment / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "black" }]\n', encoding="utf-8"
    )

    machine.run(machine.request(uv=None))

    assert machine.environment.exists()
    assert "not a stenograf installation" in machine.log


# -- the rules both halves apply -----------------------------------------------


def test_the_rules_never_allow_a_home_or_a_meetings_folder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    meetings = home / "Documents" / "Meetings"
    for folder in (meetings, home / "Pictures", home / ".cache" / "stenograf"):
        folder.mkdir(parents=True)
    hub = home / ".cache" / "huggingface" / "hub" / "models--VoiceVibe--parakeet"
    hub.mkdir(parents=True)
    store = home / "elsewhere" / "profiles.json"
    store.parent.mkdir()
    store.write_text("{}", encoding="utf-8")

    keep = (meetings,)
    assert refusal(home, keep) is not None
    assert refusal(Path(home.anchor), keep) is not None
    assert refusal(meetings, keep) is not None
    assert refusal(home / "Pictures", keep) is not None
    assert refusal(home / ".cache" / "stenograf", keep) is None
    assert refusal(hub, keep) is None
    assert refusal(store, keep) is None  # a file stenograf was told to keep there


def test_a_meeting_folder_is_found_and_kept_whole(tmp_path):
    folder = tmp_path / "stenograf"
    meeting = folder / "meetings" / "meeting-1"
    (meeting / "deeper").mkdir(parents=True)
    (meeting / "audio.opus").write_bytes(b"")
    (folder / "update").mkdir()
    kept = tmp_path / "stenograf" / "chosen"
    kept.mkdir()

    assert sorted(protected(folder, (kept,))) == sorted([kept, meeting])
    assert protected(folder / "update", (kept,)) == []


# -- the plan -------------------------------------------------------------------


def test_the_plan_lists_what_stenograf_put_here_and_keeps_the_meetings(
    machine, tmp_path, monkeypatch
):
    from stenograf import output

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("STENOGRAF_DATA", str(machine.data))
    monkeypatch.setenv("STENOGRAF_CACHE", str(machine.cache))
    monkeypatch.setattr(update, "root", lambda: machine.data / "update")
    monkeypatch.setattr(output, "default_output_home", lambda: machine.meetings)
    hub = machine.home / ".cache" / "huggingface" / "hub"
    (hub / "models--VoiceVibe--parakeet-ultra-nounk-mlx").mkdir(parents=True)
    (hub / "models--someone--else").mkdir(parents=True)
    monkeypatch.setattr(uninstall, "_hugging_face_cache", lambda: hub)
    monkeypatch.setattr(
        update,
        "describe_install",
        lambda: update.Install("standard", machine.environment, machine.bin_dir),
    )
    old = machine.data / "meetings" / "meeting-1"
    old.mkdir(parents=True)
    (old / "transcript.md").write_text("", encoding="utf-8")

    plan = uninstall.plan()

    assert [item.path for item in plan.launchers] == [machine.app]
    assert plan.program is not None and plan.program.path == machine.environment
    assert [item.path for item in plan.data] == [
        machine.data,
        machine.cache,
        hub / "models--VoiceVibe--parakeet-ultra-nounk-mlx",
    ]
    assert [item.path for item in plan.kept] == [machine.meetings, machine.data / "meetings"]
    # Shown, not passed on: the script keeps the meeting itself, and keeping
    # its parent would keep whatever else sits beside it.
    assert [item.guard for item in plan.kept] == [True, False]
    assert plan.manual is None


def test_a_cache_moved_somewhere_unnamed_stays_and_says_why(machine, tmp_path, monkeypatch):
    models = machine.home / "models"
    models.mkdir()
    monkeypatch.setenv("STENOGRAF_CACHE", str(models))
    monkeypatch.setattr(uninstall, "_hugging_face_cache", lambda: None)

    plan = uninstall.plan()

    assert models not in [item.path for item in plan.removed]
    assert any(item.path == models and "not removed" in item.label for item in plan.kept)


def test_a_pip_install_is_told_how_to_remove_the_program(machine, monkeypatch):
    monkeypatch.setattr(uninstall, "_hugging_face_cache", lambda: None)
    monkeypatch.setattr(update, "describe_install", lambda: update.Install("pip"))

    plan = uninstall.plan()

    assert plan.program is None
    assert plan.manual is not None and "pip uninstall stenograf" in plan.manual


# -- the hand-over ----------------------------------------------------------------


def _plan_for(machine: Machine) -> uninstall.Plan:
    return uninstall.Plan(
        launchers=(uninstall.Item("The app", machine.app),),
        program=uninstall.Item("The program", machine.environment),
        data=(uninstall.Item("Settings", machine.data), uninstall.Item("Models", machine.cache)),
        kept=(uninstall.Item("Your meetings", machine.meetings),),
        registry_key=None,
        manual=None,
        uv=str(machine.uv),
    )


@posix_uv
def test_the_copied_script_runs_on_a_bare_interpreter(machine, tmp_path, monkeypatch):
    """``python -I _uninstaller.py`` beside a copy of ``_updater.py``: no
    site-packages and no stenograf to import, as on a user's machine."""
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(update, "lock_path", lambda: machine.lock)
    monkeypatch.setattr(
        update,
        "describe_install",
        lambda: update.Install("standard", machine.environment, machine.bin_dir),
    )

    log = uninstall.start(_plan_for(machine), wait_pids=[])

    deadline = time.monotonic() + TOOL_TIMEOUT_S
    request = log.parent / "request.json"
    while request.exists() or not (log.exists() and "done" in log.read_text(encoding="utf-8")):
        assert time.monotonic() < deadline, log.read_text() if log.exists() else "no log"
        time.sleep(0.05)
    assert not machine.environment.exists()
    assert not machine.data.exists()
    assert machine.meeting.exists()
    # What ran is gone; what it wrote stays for whoever wonders.
    assert sorted(p.name for p in log.parent.iterdir()) == ["uninstall.log"]


def test_the_hand_over_refuses_while_another_stenograf_runs(machine, monkeypatch):
    monkeypatch.setattr(update, "lock_path", lambda: machine.lock)
    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(a))
    monkeypatch.setattr(update, "root", lambda: machine.lock.parent.parent)
    assert update.hold_lock() == "held"
    other = _updater.acquire(machine.lock, exclusive=False)
    try:
        with pytest.raises(uninstall.UninstallError, match="still running"):
            uninstall.start(_plan_for(machine), wait_pids=[])
    finally:
        other.close()
    assert started == []
    # Still this process's share: a refused uninstall leaves the app as it was.
    assert update._lock_state == "held"


# -- the command ------------------------------------------------------------------


@pytest.fixture
def handed_over(machine, monkeypatch):
    calls = []
    monkeypatch.setattr(uninstall, "plan", lambda: _plan_for(machine))

    def start(plan, *, wait_pids):
        calls.append(wait_pids)
        return Path("/tmp/stenograf-uninstall-x/uninstall.log")

    monkeypatch.setattr(uninstall, "start", start)
    return calls


def test_the_command_lists_both_sides_and_asks(handed_over, machine):
    from stenograf.cli import main

    result = CliRunner().invoke(main, ["uninstall"], input="n\n")

    assert result.exit_code == 0, result.output
    assert str(machine.app) in result.output
    assert f"Your meetings: {machine.meetings}" in result.output
    assert "Nothing was removed." in result.output
    assert handed_over == []


def test_the_command_hands_over_when_told_yes(handed_over):
    from stenograf.cli import main

    result = CliRunner().invoke(main, ["uninstall", "--yes"])

    assert result.exit_code == 0, result.output
    assert handed_over == [update.launch_chain()]
    assert "uninstall.log" in result.output


def test_the_command_says_why_it_cannot_start(machine, monkeypatch):
    from stenograf.cli import main

    monkeypatch.setattr(uninstall, "plan", lambda: _plan_for(machine))

    def refuse(plan, *, wait_pids):
        raise uninstall.UninstallError("Stenograf is still running elsewhere")

    monkeypatch.setattr(uninstall, "start", refuse)

    result = CliRunner().invoke(main, ["uninstall", "--yes"])

    assert result.exit_code == 1
    assert "still running elsewhere" in result.output


# -- the Windows entry --------------------------------------------------------------


def test_setup_and_every_update_write_the_installed_apps_entry(tmp_path, monkeypatch):
    import types

    from stenograf import shortcut

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shortcut, "_windows_desktop", lambda: tmp_path / "Desktop")
    monkeypatch.setattr(shortcut, "_windows_programs", lambda: tmp_path / "Programs")
    fake = types.SimpleNamespace(write_shortcut=lambda path, **kwargs: None)
    monkeypatch.setitem(sys.modules, "stenograf.winlink", fake)
    written = []
    monkeypatch.setattr(shortcut, "_register_uninstall_entry", lambda: written.append(1))

    shortcut.install_shortcut()
    shortcut.refresh_shortcut()  # with no link left, the entry is still rewritten

    assert written == [1, 1]


@pytest.mark.skipif(sys.platform != "win32", reason="the registry exists only on Windows")
def test_the_installed_apps_entry_opens_the_app_s_own_page(monkeypatch):
    import winreg

    key = r"Software\stenograf-tests\Uninstall"
    monkeypatch.setattr(uninstall, "WINDOWS_UNINSTALL_KEY", key)
    monkeypatch.delenv(uninstall.NO_REGISTRY)
    try:
        uninstall.register_windows_entry()
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as entry:
            command, _ = winreg.QueryValueEx(entry, "UninstallString")
            name, _ = winreg.QueryValueEx(entry, "DisplayName")
        assert name == "Stenograf"
        assert command.endswith(" -m stenograf uninstall --gui")
        assert uninstall._windows_entry_exists()
    finally:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)


# -- what the review found ------------------------------------------------------


@pytest.mark.parametrize(
    "files",
    [
        ("audio.wav", "transcript.partial.md"),  # 0.1.0's recording, a crashed run
        ("transcript.srt",),
        ("transcript.partial.json",),
        (),  # an empty folder that still carries a meeting's name
    ],
)
def test_every_kind_of_meeting_folder_survives(machine, files):
    meeting = machine.data / "meetings" / "meeting-20260710-141923"
    meeting.mkdir(parents=True)
    for name in files:
        (meeting / name).write_text(name, encoding="utf-8")

    assert machine.run(machine.request(uv=None)) == 0, machine.log

    assert meeting.is_dir()
    assert sorted(p.name for p in meeting.iterdir()) == sorted(files)
    assert not (machine.data / "settings.toml").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_a_dot_dot_behind_a_link_is_judged_where_it_lands(machine):
    # Reads as ~/stenograf-data; is the home folder.
    desktop = machine.home / "Desktop"
    desktop.mkdir()
    (desktop / "letter.txt").write_text("keep me", encoding="utf-8")
    (machine.home / "stenograf-data").mkdir()
    (machine.home / "stenograf-data" / "link").symlink_to(desktop)
    sneaky = machine.home / "stenograf-data" / "link" / ".."

    assert refusal(sneaky, ()) is not None
    assert machine.run(machine.request(data=(sneaky,), uv=None)) == 1

    assert (desktop / "letter.txt").read_text(encoding="utf-8") == "keep me"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_a_linked_launcher_is_unlinked_not_followed(machine, tmp_path):
    target = tmp_path / "elsewhere" / "stenograf.desktop"
    target.parent.mkdir()
    target.write_text("someone else's", encoding="utf-8")
    link = machine.home / ".local" / "share" / "applications" / "stenograf.desktop"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)

    assert machine.run(machine.request(launchers=(link,), uv=None)) == 0, machine.log

    assert not link.is_symlink() and target.exists()


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="needs POSIX permissions, and root ignores them",
)
def test_a_file_that_would_not_go_is_reported(machine):
    folder = machine.home / ".local" / "share" / "applications"
    folder.mkdir(parents=True)
    entry = folder / "stenograf.desktop"
    entry.write_text("", encoding="utf-8")
    folder.chmod(0o555)
    try:
        code = machine.run(machine.request(launchers=(entry,), uv=None))
    finally:
        folder.chmod(0o755)

    assert code == 1
    assert entry.exists()
    assert "could not remove" in machine.log and "done" not in machine.log


def test_the_installed_apps_entry_stays_while_the_program_does(machine, monkeypatch):
    removed = []
    monkeypatch.setattr(_uninstaller._Run, "remove_program", lambda self: False)
    monkeypatch.setattr(
        _uninstaller._Run, "remove_registry_key", lambda self: removed.append(True)
    )

    machine.run(machine.request(registry_key="Software\\stenograf-test"))

    assert removed == []
    assert "kept the Installed apps entry" in machine.log


def _hold(file: Path):
    """Keep ``file`` from being deleted, as another program's open handle does
    on Windows; returns what lets go of it."""
    if sys.platform == "win32":
        return file.open("rb").close
    file.parent.chmod(0o555)
    return lambda: file.parent.chmod(0o755)


def _program_files(machine) -> tuple[Path, Path, Path]:
    """What the Installed apps entry starts — interpreter and package — and a library."""
    packages = machine.environment / "Lib" / "site-packages"
    files = (
        machine.environment / "Scripts" / "pythonw.exe",
        packages / "stenograf" / "__main__.py",
        packages / "PySide6" / "Qt6Core.dll",
    )
    for file in files:
        file.parent.mkdir(parents=True)
        file.write_text("", encoding="utf-8")
    return files


def test_a_program_file_held_for_a_moment_is_waited_for(machine, monkeypatch):
    # Every other folder was; the program got one attempt, and a library held
    # for 5 s left a remnant behind (seen on the GPD, 2026-12-29).
    monkeypatch.setattr(_updater, "RENAME_WAIT_S", 10.0)
    release = _hold(_program_files(machine)[2])
    timer = threading.Timer(0.5, release)
    timer.start()
    try:
        assert machine.run(machine.request(uv=None)) == 0, machine.log
    finally:
        timer.join()

    assert not machine.environment.exists()


@pytest.mark.parametrize("still_starts", [False, True])
def test_the_entry_goes_with_the_last_thing_it_could_start(machine, monkeypatch, still_starts):
    removed = []
    monkeypatch.setattr(
        _uninstaller._Run, "remove_registry_key", lambda self: removed.append(True)
    )
    interpreter, package, library = _program_files(machine)
    releases = [_hold(file) for file in ((interpreter, package) if still_starts else (library,))]
    try:
        assert machine.run(machine.request(uv=None, registry_key="Software\\x")) == 1
    finally:
        for release in releases:
            release()

    assert removed == ([] if still_starts else [True])
    assert f"left behind: {machine.environment}" in machine.log


def test_removing_nothing_leaves_a_sentence_for_the_next_start(machine, tmp_path):
    notice = tmp_path / "notice.txt"
    other = _updater.acquire(machine.lock, exclusive=False)
    try:
        machine.run(machine.request(notice=notice))
    finally:
        other.close()

    assert machine.untouched()
    assert notice.read_text(encoding="utf-8").startswith("Stenograf was not removed:")


def test_another_install_s_running_app_stops_the_uninstall(machine, monkeypatch):
    # A checkout removing the shared launchers and data while the installed
    # app runs: two environments, two locks.
    root = machine.lock.parent.parent
    monkeypatch.setattr(update, "root", lambda: root)
    monkeypatch.setattr(update, "lock_path", lambda: root / "checkout0000" / "in-use.lock")
    assert update.hold_lock() == "held"
    installed = _updater.acquire(machine.lock, exclusive=False)
    try:
        assert machine.lock in uninstall.lock_files()
        assert uninstall.others_running()
    finally:
        installed.close()
    assert not uninstall.others_running()


def test_a_start_that_cannot_prepare_keeps_this_process_s_lock(machine, monkeypatch):
    import tempfile

    monkeypatch.setattr(update, "lock_path", lambda: machine.lock)
    assert update.hold_lock() == "held"

    def no_space(**_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tempfile, "mkdtemp", no_space)

    with pytest.raises(uninstall.UninstallError, match="could not be prepared"):
        uninstall.start(_plan_for(machine), wait_pids=[])
    assert update._lock_state == "held"


def test_the_plan_on_windows_names_the_shared_local_folder_once(machine, tmp_path, monkeypatch):
    from stenograf import shortcut

    local = machine.home / "AppData" / "Local"
    (local / "stenograf" / "cache").mkdir(parents=True)
    (local / "stenograf" / "update").mkdir()
    links = [machine.home / folder / "Stenograf.lnk" for folder in ("Programs", "Desktop")]
    for link in links:
        link.parent.mkdir(parents=True, exist_ok=True)
        link.write_bytes(b"lnk")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(update, "root", lambda: local / "stenograf" / "update")
    monkeypatch.setattr(shortcut, "_windows_link_paths", lambda: links)
    monkeypatch.setattr(uninstall, "_windows_entry_exists", lambda: True)
    monkeypatch.setattr(uninstall, "_hugging_face_cache", lambda: None)

    plan = uninstall.plan()

    assert [item.path for item in plan.launchers] == links
    shared = [item for item in plan.data if item.path == local / "stenograf"]
    assert [item.label for item in shared] == ["Downloaded models and update records"]
    assert not any(item.path == local / "stenograf" / "cache" for item in plan.data)
    # The cache's own name is just "cache": it goes with the folder around it,
    # and must neither be shown as staying nor handed to the script to keep.
    assert not any(item.path.is_relative_to(local) for item in plan.kept)
    assert (uninstall.REGISTRY_LABEL, "") in plan.removed_rows()


def test_the_plan_on_linux_names_the_menu_entry_and_its_icon(machine, monkeypatch):
    xdg = machine.home / ".local" / "share"
    entry = xdg / "applications" / "stenograf.desktop"
    icon = xdg / "icons" / "hicolor" / "512x512" / "apps" / "stenograf.png"
    for path in (entry, icon):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    monkeypatch.setattr(uninstall, "_hugging_face_cache", lambda: None)

    plan = uninstall.plan()

    assert [item.path for item in plan.launchers] == [entry, icon]


def test_the_shared_notes_model_is_shown_and_kept(machine, monkeypatch):
    hub = machine.home / "hub"
    notes = hub / "models--Qwen--Qwen3-8B-MLX-4bit"
    notes.mkdir(parents=True)
    monkeypatch.setattr(uninstall, "_hugging_face_cache", lambda: hub)

    plan = uninstall.plan()

    assert notes not in [item.path for item in plan.removed]
    assert any(item.path == notes and not item.guard for item in plan.kept)


@pytest.mark.parametrize(
    "repository", ["mlx-community/parakeet-tdt-0.6b-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx"]
)
def test_the_speech_model_of_an_earlier_release_goes_too(machine, monkeypatch, repository):
    # An update leaves it where it is: 2.5 GB nothing mentioned (GPD, 2026-12-29).
    hub = machine.home / "hub"
    model = hub / ("models--" + repository.replace("/", "--"))
    model.mkdir(parents=True)
    monkeypatch.setattr(uninstall, "_hugging_face_cache", lambda: hub)

    assert model in [item.path for item in uninstall.plan().removed]


def test_a_throwaway_install_writes_no_installed_apps_entry(monkeypatch):
    # Set for every test (conftest) and by scripts/update_e2e.py: the registry
    # has no variable that moves it, so this is the only thing between a test
    # install and the user's real entry.
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv(uninstall.NO_REGISTRY, "1")

    uninstall.register_windows_entry()  # off Windows, reaching winreg would raise


def test_a_partial_removal_says_what_is_left(machine, tmp_path, monkeypatch):
    notice = tmp_path / "notice.txt"

    def stuck(job):  # Defender holding a file in the environment
        job.left.append(str(machine.environment))
        return False

    monkeypatch.setattr(_uninstaller._Run, "remove_program", stuck)

    assert machine.run(machine.request(notice=notice)) == 1

    text = notice.read_text(encoding="utf-8")
    assert text.startswith("Stenograf was only partly removed")
    assert str(machine.environment) in text


def test_stuck_items_share_one_wait(machine, monkeypatch):
    # Beside a meeting each item goes on its own; five stuck ones once waited
    # five times (measured by the review: 10.1 s at a 2 s wait).
    monkeypatch.setattr(_updater, "RENAME_WAIT_S", 3.0)
    meeting = machine.data / "meeting-20260101-090000"
    meeting.mkdir()
    for index in range(5):
        (machine.data / f"stuck-{index}.bin").write_bytes(b"")
    monkeypatch.setattr(_uninstaller, "_unlink", lambda path: None)

    began = time.monotonic()
    machine.run(machine.request(data=(machine.data,), launchers=(), environment=None))

    assert time.monotonic() - began < 8.0
    assert (machine.data / "stuck-0.bin").exists()  # really stuck: reported, not hidden
    assert "could not remove" in machine.log


def test_a_whole_drive_is_never_a_stenograf_folder(machine, monkeypatch):
    drive = machine.home / "Volumes" / "stenograf-models"
    drive.mkdir(parents=True)
    real = os.path.ismount
    monkeypatch.setattr(os.path, "ismount", lambda path: str(path) == str(drive) or real(path))

    assert refusal(drive, ()) == "it is a whole drive"


def test_the_command_tells_what_happened_last_time(handed_over, machine):
    from stenograf.cli import main

    uninstall.notice_path().parent.mkdir(parents=True, exist_ok=True)
    uninstall.notice_path().write_text("Stenograf was not removed: it did not close.")

    result = CliRunner().invoke(main, ["uninstall"], input="n\n")

    assert "Last time: Stenograf was not removed: it did not close." in result.output
