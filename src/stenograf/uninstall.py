"""Taking stenograf off this computer: what goes, what stays, and the hand-over.

The library behind three doors — the app's *Remove Stenograf* page, ``steno
uninstall``, and on Windows the entry under Settings → Apps → Installed apps,
which this module also writes (:func:`register_windows_entry`). All three show
the same :func:`plan` (as :meth:`Plan.removed_rows` / :meth:`Plan.kept_rows`)
and call the same :func:`start`.

**What goes**: the launchers, the program (a uv tool environment), settings,
saved voice profiles and whatever else sits in the data folder, the downloaded
models — including the speech models' folders in the shared Hugging Face cache,
those of earlier releases too — and the update records. **What stays**: the
meetings, always — wherever they are found, not only where the settings say;
uv; Ollama and its models; the default notes model, a stock model other
programs use too; and any folder whose own name does not say it is
stenograf's, such as a cache moved with ``$STENOGRAF_CACHE``. The rules
that keep a mistake from deleting a home folder or a meeting live in
:mod:`stenograf._uninstaller`
(:func:`~stenograf._uninstaller.refusal`,
:func:`~stenograf._uninstaller.protected`), and both this module and the
script apply them.

**Who deletes**: not this process. A running program cannot delete itself on
Windows, and the app must not lose its files while its window is still up, so
:func:`start` copies :mod:`stenograf._uninstaller` to a temporary folder,
starts it detached on the base interpreter (the updater's pattern, see
:mod:`stenograf.update`), and returns; the caller then exits. The script waits
for every stenograf process of every install to end, and removes nothing if
one does not — saying so at the app's next start (:func:`take_notice`).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from stenograf import __version__, _uninstaller, _updater, paths, shortcut, update

WEBSITE = "https://daniel-om-weber.github.io/stenograf/"

WINDOWS_UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\stenograf"
"""Per user, so writing it needs no administrator — like everything ``steno
setup`` writes. Settings → Apps lists entries from here beside the
machine-wide ones."""

NO_REGISTRY = "STENOGRAF_NO_REGISTRY"
"""Set, :func:`register_windows_entry` writes nothing. For anything that runs a
throwaway install on a real Windows account — the tests, the end-to-end update
check — since the registry, unlike the folders, has no variable that moves it."""

DATA_LABEL = "Settings, saved voice profiles, and anything else kept in this folder (a glossary)"
"""Said out loud because people keep their own files here — the glossary that
``[vocab] glossary_file`` points at most often."""
ALWAYS_KEPT = "uv, and Ollama with its models (other programs may use them)"
REGISTRY_LABEL = "The entry under Settings → Apps → Installed apps"

_EARLIER_MODELS = (
    "mlx-community/parakeet-tdt-0.6b-v3",  # speech, macOS, up to 0.8.1: 2.3 GB
    "istupakov/parakeet-tdt-0.6b-v3-onnx",  # speech, Windows and Linux, up to 0.7.0: 2.5 GB
    "avencera/speakrs-models",  # speakers, 0.7.0
)
"""Hugging Face repositories only an earlier release used. An update leaves them
where they are, so nothing else ever deletes them."""


class UninstallError(Exception):
    """The uninstall cannot start; the message is the sentence the user reads."""


@dataclass(frozen=True)
class Item:
    label: str
    path: Path
    guard: bool = field(default=True, compare=False)
    """For a kept item: whether the script is told to keep it. Meetings found
    inside a stenograf folder are shown but not passed on — the script finds
    and keeps every meeting by itself, and passing their *parent* would keep
    everything beside them too."""


@dataclass(frozen=True)
class Plan:
    launchers: tuple[Item, ...]
    program: Item | None
    """The uv tool environment, when this install is one the script can remove."""
    data: tuple[Item, ...]
    kept: tuple[Item, ...]
    registry_key: str | None
    manual: str | None
    """A sentence for what the user removes themselves (a pip install, a
    checkout), or ``None``."""
    uv: str | None = None

    @property
    def removed(self) -> tuple[Item, ...]:
        program = (self.program,) if self.program is not None else ()
        return (*self.launchers, *program, *self.data)

    def removed_rows(self) -> list[tuple[str, str]]:
        """``(label, path)`` per line under "Removed", as both front-ends show it."""
        rows = [(item.label, str(item.path)) for item in self.removed]
        if self.registry_key is not None:
            rows.append((REGISTRY_LABEL, ""))
        return rows

    def kept_rows(self) -> list[tuple[str, str]]:
        """``(label, path)`` per line under "Stays"."""
        return [(item.label, str(item.path)) for item in self.kept] + [(ALWAYS_KEPT, "")]


def plan() -> Plan:
    """Everything stenograf put on this computer, split into what goes and what stays."""
    kept: list[Item] = [Item("Your meetings", path) for path in _meeting_folders()]
    keep_paths = tuple(item.path for item in kept)

    def sort(candidates: list[Item]) -> list[Item]:
        # Outermost first: Windows' model cache is LOCALAPPDATA\stenograf\cache,
        # whose own name says nothing, and judged before the folder around it
        # it was listed as staying — and handed to the script as a folder to
        # keep, which left 2.9 GB behind (seen on the GPD, 2026-11-27).
        chosen: list[Item] = []
        for item in sorted(candidates, key=lambda item: len(item.path.parts)):
            if not (item.path.exists() or item.path.is_symlink()):
                continue
            if any(item.path.is_relative_to(other.path) for other in chosen):
                continue  # already goes with the folder it is in
            reason = _uninstaller.refusal(item.path, keep_paths)
            if reason is not None:
                if all(other.path != item.path for other in kept):
                    kept.append(Item(f"{item.label} — not removed: {reason}", item.path))
                continue
            chosen.append(item)
        return [item for item in candidates if item in chosen]

    launchers = sort(_launchers())
    data = sort(_data_folders())
    for item in data:
        if not item.path.is_dir() or item.path.is_symlink():
            continue
        found = _uninstaller.protected(item.path, keep_paths)
        for parent in dict.fromkeys(meeting.parent for meeting in found):
            count = sum(meeting.parent == parent for meeting in found)
            label = f"Meetings found inside a stenograf folder ({count})"
            kept.append(Item(label, parent, guard=False))
    hub = _hugging_face_cache()
    if hub is not None:
        notes = _hub_folder(hub, _notes_model())
        if notes.is_dir():
            label = "The default notes model, shared with other programs (delete it yourself)"
            kept.append(Item(label, notes, guard=False))

    install = update.describe_install()
    program = None
    manual = None
    environment = install.environment
    if environment is not None and _updater.names_stenograf(environment):
        program = Item("The program", _uninstaller.settle(environment))
    elif install.kind == "pip":
        manual = f"Remove the program itself with:  {sys.executable} -m pip uninstall stenograf"
    else:
        manual = "This is a development checkout: its folder stays, remove it yourself."

    registry = WINDOWS_UNINSTALL_KEY if _windows_entry_exists() else None
    return Plan(
        launchers=tuple(launchers),
        program=program,
        data=tuple(data),
        kept=tuple(kept),
        registry_key=registry,
        manual=manual,
        # Looked up here, on the worker thread that builds the plan: it may run
        # `uv --version` several times, which the app's click must not wait on.
        uv=update.find_uv(),
    )


def _meeting_folders() -> list[Path]:
    from stenograf.flow import standing_settings
    from stenograf.output import default_output_home, output_home

    folders = [output_home(standing_settings()), default_output_home()]
    return list(dict.fromkeys(_uninstaller.settle(folder) for folder in folders))


def _launchers() -> list[Item]:
    if sys.platform == "darwin":
        bundles = [shortcut._app_path()]
        # The app may have been moved; its launcher says where it was started from.
        moved = os.environ.get("STENOGRAF_APP_BUNDLE")
        if moved and moved.endswith(".app"):
            bundles.insert(0, Path(moved))
        items = [Item("The app", bundle) for bundle in bundles]
    elif sys.platform == "win32":
        items = [Item("Start menu and desktop shortcut", p) for p in shortcut._windows_link_paths()]
    elif sys.platform.startswith("linux"):
        entry = shortcut._desktop_entry_path()
        icon = (
            entry.parent.parent
            / "icons"
            / "hicolor"
            / "512x512"
            / "apps"
            / f"{shortcut.DESKTOP_FILE_NAME}.png"
        )
        items = [Item("The application-menu entry", entry), Item("Its icon", icon)]
    else:
        items = []
    return _settled(items)


def _data_folders() -> list[Item]:
    # On Windows the update records' folder is also the models' (LOCALAPPDATA\
    # stenograf holds both), and the plan keeps only the outer one.
    windows = sys.platform == "win32"
    records = "Downloaded models and update records" if windows else "Update records"
    items = [
        Item(DATA_LABEL, paths.data_dir()),
        Item(DATA_LABEL, shortcut.launch_target_path().parent),
        Item("Downloaded models", paths.cache_dir()),
        Item(records, update.root().parent),
    ]
    store = _profile_store()
    if store is not None:
        items.append(Item("Saved voice profiles (moved in settings.toml)", store))
    hub = _hugging_face_cache()
    if hub is not None:
        for repository in _hugging_face_models():
            label = f"Model {repository} (stenograf's, in the shared Hugging Face folder)"
            items.append(Item(label, _hub_folder(hub, repository)))
    return _settled(items)


def _settled(items: list[Item]) -> list[Item]:
    """Every path through :func:`~stenograf._uninstaller.settle`, the first of
    two spellings of one place kept."""
    unique: dict[Path, str] = {}
    for item in items:
        unique.setdefault(_uninstaller.settle(item.path), item.label)
    return [Item(label, path) for path, label in unique.items()]


def _profile_store() -> Path | None:
    from stenograf.flow import standing_settings

    return standing_settings().speakers.profile_store


def _hugging_face_cache() -> Path | None:
    try:
        from huggingface_hub import constants
    except ImportError:
        return None
    return Path(constants.HF_HUB_CACHE)


def _hub_folder(hub: Path, repository: str) -> Path:
    return hub / ("models--" + repository.replace("/", "--"))


def _hugging_face_models() -> list[str]:
    """What any release downloaded into the shared cache and the notes do not use."""
    from stenograf.asr import parakeet

    return [parakeet.MODEL_ID, *_EARLIER_MODELS]


def _notes_model() -> str:
    from stenograf.notes import mlx

    return mlx.DEFAULT_MODEL


# -- the hand-over ------------------------------------------------------------


def lock_files() -> list[Path]:
    """The lock of every stenograf install on this machine, this one first.

    One per environment (:func:`stenograf.update.work_dir`), and the installs
    share the launchers and the data — so a checkout removing them must wait
    for the installed app as well."""
    own = update.lock_path()
    others = sorted(path for path in update.root().glob("*/in-use.lock") if path != own)
    return [own, *others]


def others_running() -> bool:
    """Whether a stenograf process other than this one is running, of any install.

    Asked by taking each lock every stenograf process holds shared, which only
    works with this process's own share given up first — so it is given up for
    good unless someone else answers. A file system that cannot lock answers
    no; the script then judges by the processes it waits for."""
    update.release_lock()
    for path in lock_files():
        try:
            probe = _updater.acquire(path, exclusive=True)
        except _updater.LockHeld:
            update.hold_lock()
            return True
        except OSError:
            continue
        probe.close()
    return False


def start(chosen: Plan, *, wait_pids: list[int]) -> Path:
    """Hand ``chosen`` to the script and return where it will write its log.

    The caller exits right after; the script starts once every process in
    ``wait_pids`` has. Raises :class:`UninstallError` when another stenograf is
    running (a meeting in a terminal, the app beside a terminal command) or the
    script cannot be started — and this process then still holds its lock."""
    try:
        folder = Path(tempfile.mkdtemp(prefix="stenograf-uninstall-"))
        package = Path(__file__).resolve().parent
        for name in ("_uninstaller.py", "_updater.py"):
            shutil.copyfile(package / name, folder / name)
        install = update.describe_install()
        request = {
            "wait_pids": wait_pids,
            "lock_files": [str(path) for path in lock_files()],
            "uv": chosen.uv,
            "environment": str(chosen.program.path) if chosen.program is not None else None,
            "bin_dir": str(install.bin_dir) if install.bin_dir is not None else None,
            "launchers": [str(item.path) for item in chosen.launchers],
            "registry_key": chosen.registry_key,
            "data": [str(item.path) for item in chosen.data],
            "keep": [str(item.path) for item in chosen.kept if item.guard],
            "notice": str(notice_path()),
        }
        request_file = folder / "request.json"
        request_file.write_text(json.dumps(request, indent=2), encoding="utf-8")
    except OSError as exc:
        raise UninstallError(f"The uninstaller could not be prepared ({exc}).") from exc
    if others_running():
        shutil.rmtree(folder, ignore_errors=True)
        raise UninstallError(
            "Stenograf is still running elsewhere — quit the app (its menu-bar or "
            "tray icon → Quit) and any meeting in a terminal, then try again."
        )
    with contextlib.suppress(OSError):
        notice_path().unlink()
    try:
        subprocess.Popen(
            [update._base_python(), "-I", str(folder / "_uninstaller.py"), str(request_file)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(folder),
            **_updater.detached(),
        )
    except OSError as exc:
        update.hold_lock()
        raise UninstallError(f"The uninstaller could not be started ({exc}).") from exc
    return folder / "uninstall.log"


def notice_path() -> Path:
    """Where the script says why it removed nothing, or not everything. Beside
    the update records, at a place no variable moves, so the next start finds it."""
    return update.root() / "uninstall-failed.txt"


def take_notice() -> str | None:
    """The sentence an uninstall that removed nothing, or not all, left — once."""
    path = notice_path()
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    with contextlib.suppress(OSError):
        path.unlink()
    return text or None


# -- the Windows "Installed apps" entry ---------------------------------------


def register_windows_entry() -> None:
    """Write (or rewrite) the entry under Settings → Apps → Installed apps.

    Run by ``steno setup`` and after every update, so the version it shows is
    the installed one. Its Uninstall button opens the app's own *Remove
    Stenograf* page. Never fatal: a policy that forbids the key costs the entry,
    not the setup."""
    if sys.platform != "win32" or os.environ.get(NO_REGISTRY):
        return
    import winreg

    windowed = shortcut._windowed_python()
    values: list[tuple[str, int, object]] = [
        ("DisplayName", winreg.REG_SZ, "Stenograf"),
        ("DisplayVersion", winreg.REG_SZ, __version__),
        ("Publisher", winreg.REG_SZ, "stenograf"),
        ("DisplayIcon", winreg.REG_SZ, str(shortcut.WINDOWS_ICON)),
        ("InstallLocation", winreg.REG_SZ, sys.prefix),
        ("URLInfoAbout", winreg.REG_SZ, WEBSITE),
        ("UninstallString", winreg.REG_SZ, f'"{windowed}" -m stenograf uninstall --gui'),
        ("QuietUninstallString", winreg.REG_SZ, f'"{windowed}" -m stenograf uninstall --yes'),
        ("NoModify", winreg.REG_DWORD, 1),
        ("NoRepair", winreg.REG_DWORD, 1),
    ]
    with (
        contextlib.suppress(OSError),
        winreg.CreateKey(winreg.HKEY_CURRENT_USER, WINDOWS_UNINSTALL_KEY) as key,
    ):
        for name, kind, value in values:
            winreg.SetValueEx(key, name, 0, kind, value)


def _windows_entry_exists() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        winreg.OpenKey(winreg.HKEY_CURRENT_USER, WINDOWS_UNINSTALL_KEY).Close()
    except OSError:
        return False
    return True
