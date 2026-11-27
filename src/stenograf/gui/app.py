"""The desktop application shell: one window, a screen stack, one base class.

The Qt side is deliberately thin — the same rule the CLI follows:
a screen gathers inputs, shows progress and calls a library entry point
(:mod:`stenograf.flow`); anything it needs that the library lacks belongs in
the library, not here.

Three decisions carry most of the design:

**One state property per screen, not one per field.** :class:`Screen` exposes a
single ``state`` map to QML and one ``changed`` signal. ``screen.state.status``
in a binding costs nothing to add — no ``Property``/``Signal``/getter triplet
per field, which is where PySide UIs usually drown in boilerplate. Streams
(captions) still use real signals: appending to a list model must not
re-evaluate every binding on the screen.

**Slow work goes to a worker thread with a marshalled reply**
(:meth:`Screen.work`). Blocking the GUI
thread freezes rendering, and a Qt object may only be touched from its own
thread; :meth:`Screen.post` is the single hop back, built on the fact that a
signal emitted off-thread to a slot on a GUI-thread object queues itself.

**The redraw budget**: bind the view to model updates,
never to a clock. There is exactly one timer that repaints for a whole meeting —
the meeting screen's 1 Hz elapsed clock; the others either run only while their
panel is on screen (the names countdown) or fire hourly (the update check) — and
no idle animations; the StackView's page
transitions are switched off in ``Main.qml`` for the same reason. Hover
feedback animates because it is event-driven and stops. A spinner, a pulsing
REC dot or a caption easing would hold the compositor awake for a whole
meeting, against a live pipeline tuned to ~0.6 W. The budget's real lever is
elsewhere, though: a window that is *visible at all* is redrawn at the display's
refresh rate, so the app is at its cheapest with no window — which is what the
menu bar buys (:mod:`stenograf.gui.tray`).

The application object is a ``QApplication`` rather than the ``QGuiApplication``
a pure Qt Quick app would need, for exactly one reason: ``QSystemTrayIcon``'s
menu is a QtWidgets widget, and building one under a bare ``QGuiApplication``
aborts the process on ``qFatal``.
"""

from __future__ import annotations

import getpass
import signal
import socket
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from PySide6.QtCore import (
    Property,
    QCoreApplication,
    QObject,
    QSocketNotifier,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import QGuiApplication, QIcon
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtWidgets import QApplication

from stenograf import ASSETS
from stenograf.log import logger
from stenograf.shortcut import APP_USER_MODEL_ID, APPLICATION_NAME, DESKTOP_FILE_NAME

if TYPE_CHECKING:
    from collections.abc import Callable

    from PySide6.QtGui import QWindow

    from stenograf.gui.meeting import MeetingScreen

QML_DIR = Path(__file__).parent / "qml"
"""Where the ``.qml`` files live; they ship inside the wheel next to this module."""

_INSTANCE_REPLY_MS = 500
"""How long to wait for a running instance to answer (:func:`claim_single_instance`).

Generous for what it covers: the connection is accepted by the kernel from the
listening socket's backlog, so an instance whose GUI thread is busy still answers
instantly. A name with nothing behind it is refused immediately and never waits."""

MENU: tuple[tuple[str, str, str, str], ...] = (
    ("Setup", "Start meeting", "Capture this meeting with live captions.", "mic"),
    ("Transcribe", "Transcribe a recording", "Turn an audio file into a transcript.", "headphones"),
    ("Notes", "Generate notes", "Summarize a finished meeting's transcript.", "sparkles"),
    ("Settings", "Settings", "Show the active configuration.", "sliders"),
    ("Doctor", "Check setup", "Verify models, permissions, and audio devices.", "check-circle"),
    ("quit", "Quit", "Leave the app.", "power"),
)
"""``(page, label, description, icon)`` per home-menu entry, in display order.
The first is the menu's main action and the last its way out; ``page``
names the QML file a click opens; ``quit`` is the one entry that is not a page."""

_T = TypeVar("_T")


class Screen(QObject):
    """Base for the object behind one QML page: reactive state, background work.

    Subclasses put display values in :meth:`set` and expose intents as ``@Slot``
    methods; QML reads ``screen.state.<field>`` and calls those slots. Every page
    calls :meth:`opened` from ``Component.onCompleted``, which is where a screen
    that must refresh itself on each visit (settings, doctor, the setup form's
    standing defaults) does its work — the objects are long-lived, the pages are
    not.
    """

    changed = Signal()
    """Emitted whenever :meth:`set` changes anything; re-evaluates QML bindings."""

    _posted = Signal(object)

    def __init__(self, app: StenografGui) -> None:
        # Parented to the shell (which is parented to the application), so a
        # screen outlives the QML that binds to it: an engine torn down first
        # destroys its items quietly, while the reverse order re-evaluates every
        # binding against a null object and floods stderr with TypeErrors.
        super().__init__(app)
        self.app = app
        self._state: dict[str, object] = {}
        # The thread hop. Both ends live on the GUI thread, so an emit from a
        # worker resolves to a queued connection and the call runs on the event
        # loop.
        self._posted.connect(self._run_posted)

    # -- state -------------------------------------------------------------

    @Property("QVariantMap", notify=changed)  # type: ignore[operator]  # PySide decorator
    def state(self) -> dict[str, object]:
        """Everything this screen displays, as one QML-readable map."""
        return self._state

    def get(self, key: str, default: object = None) -> object:
        """One display field, for Python readers — ``state`` is a QML Property,
        and reaching through the descriptor from outside QML does not type."""
        return self._state.get(key, default)

    def set(self, **fields: object) -> None:
        """Update display fields and repaint the bindings that read them.

        Values must be QML-friendly (str/bool/number/list/dict) — a ``Path``
        reaches QML as an opaque object, so convert on the way in."""
        self._state.update(fields)
        self.changed.emit()

    # -- threading ---------------------------------------------------------

    def post(self, fn: Callable[..., object], *args: object, **kwargs: object) -> None:
        """Run ``fn(*args, **kwargs)`` on the GUI thread; safe to call from any thread."""
        self._posted.emit(lambda: fn(*args, **kwargs))

    @Slot(object)
    def _run_posted(self, call: Callable[[], object]) -> None:
        call()

    def work(
        self,
        job: Callable[[], _T],
        *,
        done: Callable[[_T], object] | None = None,
        failed: Callable[[str], object] | None = None,
        name: str = "gui-work",
    ) -> threading.Thread:
        """Run ``job`` off the GUI thread and deliver its outcome back on it.

        Exactly one of ``done``/``failed`` fires, both on the GUI thread. The
        thread is a daemon so a closed window never blocks process exit — the
        shell joins whatever is still meaningful (a finalize, a notes run) after
        the event loop stops."""

        def run() -> None:
            try:
                result = job()
            except Exception as exc:  # noqa: BLE001 — every failure is UI, not a crash
                if failed is not None:
                    self.post(failed, str(exc))
                return
            if done is not None:
                self.post(done, result)

        thread = threading.Thread(target=run, name=name, daemon=True)
        thread.start()
        return thread

    # -- lifecycle ---------------------------------------------------------

    @Slot()
    def opened(self) -> None:
        """The page for this screen just appeared (no-op by default)."""


def open_folder(folder: Path) -> str | None:
    """Show ``folder`` in the desktop's file manager; the reason when it cannot."""
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices

    if not folder.is_dir():
        # The run names its folder at start, but the first write creates it.
        return f"{folder} does not exist yet"
    if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
        return f"nothing on this machine opens folders — find it at {folder}"
    return None


def open_file(path: Path) -> str | None:
    """Open ``path`` in the desktop's app for its type; the reason when it cannot."""
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices

    if not path.is_file():
        return f"{path.name} is not there"
    if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
        return f"nothing on this machine opens {path.suffix} files — find it at {path}"
    return None


def copy_transcript(folder: Path) -> str | None:
    """Put ``folder``'s transcript on the clipboard; the reason when it cannot.

    Read back from disk rather than from the screen, so speakers named after the
    finalize are in it. Markdown — the same text as ``transcript.md`` — because
    it keeps who said what and when, and the places a transcript is pasted
    (chat, a notes vault, a language model) render or ignore the emphasis."""
    from stenograf.output import load_transcript

    try:
        transcript = load_transcript(folder)[0]
    except ValueError as exc:
        return str(exc)
    QGuiApplication.clipboard().setText(transcript.to_markdown())
    return None


class StenografGui(QObject):
    """The shell QML talks to: the menu, the screen objects, and navigation.

    Navigation is one signal in one direction — Python asks, ``Main.qml``'s
    StackView acts — so no screen needs a reference to the stack and pages stay
    plain QML files.
    """

    navigation = Signal(str, str)
    """``(page, mode)`` with mode ``push`` / ``replace`` / ``root`` / ``pop``."""

    quitting = Signal()
    """A quit is waiting on a meeting to finish (see :meth:`quit_app`)."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        from stenograf.gui.meeting import MeetingScreen
        from stenograf.gui.screens import (
            DoctorScreen,
            NotesScreen,
            SettingsScreen,
            SetupScreen,
            TranscribeScreen,
            UninstallScreen,
        )
        from stenograf.gui.updates import UpdateScreen

        self.window: QWindow | None = None
        """The one window, once the QML has produced it (see :func:`build`)."""

        self.maximize_on_first_show = False
        """Set by :func:`run` when the screen is small (:func:`opens_maximized`);
        spent by the first :meth:`show_window`, so a later show from the menu
        bar keeps whatever size the user left the window at."""

        self._quitting = False
        self._abandoned = False
        self.standalone = False
        """The window holds the *Remove Stenograf* page and nothing else
        (``steno uninstall --gui``): leaving the page leaves the app."""
        self._screens: dict[str, Screen] = {
            "Setup": SetupScreen(self),
            "Meeting": MeetingScreen(self),
            "Transcribe": TranscribeScreen(self),
            "Notes": NotesScreen(self),
            "Settings": SettingsScreen(self),
            "Doctor": DoctorScreen(self),
            "Uninstall": UninstallScreen(self),
        }
        # Not a page — there is no Update.qml — but reached the same way: the
        # home screen, the Settings page and the menu bar all ask for it by name.
        self.updates = UpdateScreen(self)
        self._screens["Update"] = self.updates

    @Property("QVariantList", constant=True)  # type: ignore[operator]  # PySide decorator
    def menu(self) -> list[dict[str, str]]:
        return [
            {"page": page, "label": label, "description": desc, "icon": icon}
            for page, label, desc, icon in MENU
        ]

    @Property(str, constant=True)  # type: ignore[operator]  # PySide decorator
    def icon_url(self) -> str:
        """The app icon, for the menu's header — the same file the window uses."""
        return QUrl.fromLocalFile(str(ASSETS / "icon.png")).toString()

    @Slot(str, result=QObject)
    def screen(self, page: str) -> Screen | None:
        """The object behind a page, handed to it as a property when it opens."""
        return self._screens.get(page)

    # -- navigation --------------------------------------------------------

    @Slot(str)
    def open(self, page: str) -> None:
        self.navigation.emit(page, "push")

    @Slot(str)
    def replace(self, page: str) -> None:
        """Open ``page`` *instead of* the current one (setup → meeting: Back
        from the meeting must land on Home, not on the form that started it)."""
        self.navigation.emit(page, "replace")

    @Slot()
    def back(self) -> None:
        if self.standalone:
            QCoreApplication.quit()
            return
        self.navigation.emit("", "pop")

    @Slot(str)
    def reset_to(self, page: str) -> None:
        """Clear the stack and open ``page`` — for navigation from outside the window.

        The menu bar's *Start meeting* has no idea what the window was last left
        on, and pushing onto whatever that was would stack a second copy of a
        page the user is already looking at."""
        self.navigation.emit(page, "root")

    # -- the window --------------------------------------------------------

    @Slot()
    def show_window(self) -> None:
        """Bring the window up, from hidden or from behind."""
        from stenograf.gui.tray import set_dock_icon

        if self.window is None:
            return
        # Before the window, not after: an app in accessory mode cannot be
        # brought to the front, so a show() first would raise a window that
        # stays behind the frontmost app.
        set_dock_icon(True)
        if self.maximize_on_first_show:
            self.maximize_on_first_show = False
            self.window.showMaximized()
        else:
            self.window.show()
        self.window.raise_()
        self.window.requestActivate()

    @Slot()
    def hide_window(self) -> None:
        """Put the app away without ending it — only ever called with a tray up.

        The meeting, if there is one, keeps running: that is the difference
        between this and :meth:`quit_app`, and the reason the tray exists."""
        from stenograf.gui.tray import set_dock_icon

        if self.window is None:
            return
        self.window.hide()
        set_dock_icon(False)

    # -- shutdown ----------------------------------------------------------

    @Slot()
    def quit_app(self) -> None:
        """Leave for good — but let a running meeting finish first.

        In tray mode a meeting normally has no window in front of it, so quitting
        mid-meeting stops being the rare accident it was when the window *was*
        the app. Dropping capture on the floor here would cost the transcript, so
        the window goes away immediately (that is the feedback the click owes)
        and the app quits once :meth:`~stenograf.gui.meeting.MeetingScreen.shutdown`
        has stopped capture and the finalize has landed on disk. The menu bar
        says so meanwhile, and a second Quit gives up on it — the checkpoint
        survives, and a wait with no way out would be the worse bug."""
        self.hide_window()
        meeting = self._meeting()
        if self._quitting or not meeting.running:
            self._abandoned = self._quitting  # nothing left for join_meetings to do
            QCoreApplication.quit()
            return
        self._quitting = True
        self.quitting.emit()
        threading.Thread(target=self._finish_then_quit, name="gui-quit", daemon=True).start()

    @property
    def quitting_now(self) -> bool:
        """Whether a quit is already waiting on the meeting (the tray asks)."""
        return self._quitting

    def _finish_then_quit(self) -> None:
        meeting = self._meeting()
        try:
            meeting.shutdown()
        finally:
            meeting.post(QCoreApplication.quit)  # back onto the GUI thread to leave

    def join_meetings(self) -> None:
        """Finish meeting work an ended event loop would otherwise abandon.

        The fallback path, for every exit that is not :meth:`quit_app`: ⌘Q, and
        a window closed with no tray to close into. Meeting threads are daemons,
        so simply returning here kills whatever they are still doing; instead
        capture is stopped and the finalize (and the notes tail) awaited — see
        ``MeetingScreen.shutdown``. Say so on stderr first: if the app was
        started from a terminal, an unexplained pause reads as a hang."""
        meeting = self._meeting()
        if self._abandoned or not meeting.running:
            return
        print(
            "the app quit with a meeting still running — stopping capture and "
            "finishing the transcript; Ctrl-C abandons it. A notes run is not "
            "waited on — `steno notes --last` regenerates it afterwards",
            file=sys.stderr,
        )
        meeting.shutdown()

    def _meeting(self) -> MeetingScreen:
        from stenograf.gui.meeting import MeetingScreen

        meeting = self._screens["Meeting"]
        assert isinstance(meeting, MeetingScreen)
        return meeting


def build(app: QGuiApplication) -> tuple[QQmlApplicationEngine, StenografGui]:
    """Create the shell and load the QML tree onto ``app`` (no window shown yet).

    Split out of :func:`run` so tests can build the real application object
    graph — the one thing worth checking automatically about QML — without
    entering an event loop or needing a display."""
    QQuickStyle.setStyle("Basic")  # full styling control; native styles resist it
    gui = StenografGui(app)  # owned by the application: it must outlive the engine
    engine = QQmlApplicationEngine()
    # Two roads not taken (measured on PySide6 6.11):
    # qmlRegisterSingletonInstance() makes the ApplicationWindow root reject
    # every QML-declared child, and setContextProperty() resolves late, so each
    # Component's first binding pass reads null and logs a TypeError. An initial
    # root property is set before component completion: every binding correct on
    # the first pass, zero warnings.
    engine.setInitialProperties({"app": gui})
    # Qt prints why a load failed to stderr — which an app-icon launch and
    # `pythonw` do not have, so the one actionable line (a missing Qt plugin,
    # a QML syntax error) is exactly what the user cannot see. Collected here
    # so it travels with the exception instead. The signal still fires for the
    # default handler, so the printed output is unchanged where it exists.
    # Disconnected again below: the engine outlives this function, and a live
    # connection would append every runtime QML warning of the whole session to
    # a list nothing reads.
    reasons: list[str] = []
    collect = engine.warnings.connect(lambda errors: reasons.extend(e.toString() for e in errors))
    engine.load(QUrl.fromLocalFile(str(QML_DIR / "Main.qml")))
    engine.warnings.disconnect(collect)
    if not engine.rootObjects():
        detail = "; ".join(reasons) if reasons else "Qt gave no reason"
        raise RuntimeError(f"the interface failed to load from {QML_DIR}: {detail}")
    gui.window = engine.rootObjects()[0]  # type: ignore[assignment]  # an ApplicationWindow is a QWindow
    return engine, gui


_ROOMY = (1080, 760)
"""The smallest available desktop, in logical pixels, on which the window opens
at its own 1000x680 rather than maximized: that size plus a margin to see the
desktop around it."""


def opens_maximized(window: QWindow | None) -> bool:
    """Whether the window should start maximized on the screen it opens on.

    On a desktop barely larger than the window (a 1080p handheld at 150 % is
    1280x720 logical) a floating 1000x680 window only wastes the edges; filling
    the screen gives every page the room. Wayland reports the whole panel as
    available, so the margin in :data:`_ROOMY` is what catches that case too."""
    if window is None:
        return False
    screen = window.screen()
    if screen is None:
        return False
    available = screen.availableSize()
    return available.width() < _ROOMY[0] or available.height() < _ROOMY[1]


def claim_single_instance(parent: QObject | None = None) -> QLocalServer | None:
    """Claim this user's "Stenograf is running here" name, once per machine.

    Returns the listening server if this process is the only Stenograf, and
    ``None`` if another one answered — that one has been asked to show its
    window, and this process must exit 0 (the caller says so in one line).

    Closing the window only *hides* it (:mod:`stenograf.gui.tray`), which makes
    clicking the launcher again the natural way to ask for the window back — and
    with nothing claimed, that gesture starts a second app instead: two tray
    icons, two microphone claims, two meeting folders written in parallel. macOS
    is covered by LaunchServices, which keeps tracking the bundle and delivers a
    re-open as an activation; Linux and Windows have no equivalent. The claim is
    made unconditionally anyway, since a terminal ``steno --gui`` can start a
    second copy beside the bundle on macOS too.

    **The connection is the whole message.** There is nothing to say beyond "a
    launch happened over here", so no protocol is invented for it — and a
    connection the running app never reads still wakes its event loop.
    """
    name = _instance_name()
    probe = QLocalSocket()
    probe.connectToServer(name)
    if probe.waitForConnected(_INSTANCE_REPLY_MS):
        probe.disconnectFromServer()
        return None
    server = QLocalServer(parent)
    # Nothing answered a moment ago, so a socket still sitting there was left by
    # an instance that crashed — and Qt refuses to listen on a name that exists.
    QLocalServer.removeServer(name)
    if not server.listen(name):
        # Never fatal: an app that will not open is worse than one that can be
        # opened twice. Note it and carry on.
        logger.warning(
            "could not claim %s (%s) — a second launch will start a second copy",
            server.fullServerName() or name,
            server.errorString(),
        )
    return server


def _instance_name() -> str:
    """The single-instance name: one per user, since the namespace is not.

    Qt turns a bare name into a socket in the temp directory — ``/tmp``, shared
    by every account on Linux — or, on Windows, into a named pipe in the
    machine-global pipe namespace. Both need the user in the name so two people
    logged into one machine do not lock each other out. ``$XDG_RUNTIME_DIR``
    would be the tidier home on Linux, but handing Qt an absolute path only
    works on Unix, and one name that works on all three platforms is worth more
    than the directory.
    """
    return f"stenograf-{getpass.getuser()}"


def claim_windows_identity() -> None:
    """Tell the Windows shell which application this process is (no-op elsewhere).

    The Windows half of the identity ``setDesktopFileName`` establishes on
    Wayland, and the same class of defect when it is missing: with no
    AppUserModelID the shell has nothing to match a window against, so every
    window groups under ``pythonw.exe`` in the taskbar, a pinned shortcut never
    lights up as the running app, and a tray balloon is attributed to Python.
    Qt claims none of its own.

    **Before the first window exists.** The shell reads the id off the process
    when a window is created and stamps it onto that window; setting it
    afterwards leaves the windows already on screen carrying the default, which
    is the confusing half-state. The ``.lnk`` that ``steno setup`` installs
    declares the same :data:`~stenograf.shortcut.APP_USER_MODEL_ID` in its
    property store (:mod:`stenograf.winlink`) — the match is between those two
    strings, so they come from one constant.
    """
    if sys.platform != "win32":  # also lets the type checker use win32 stubs
        return
    import ctypes

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)


def _relaunched(server: QLocalServer, gui: StenografGui) -> None:
    """Answer a second launch: drain its connection and put the window up.

    Draining is not politeness — unaccepted connections count against
    ``maxPendingConnections``, and a server that has stopped accepting refuses
    the *next* launch, which then starts the second instance this whole path
    exists to prevent.
    """
    while (connection := server.nextPendingConnection()) is not None:
        connection.close()
        connection.deleteLater()
    gui.show_window()


def _hand_signals_to_qt(
    app: QApplication, quit: Callable[[], None] | None = None
) -> Callable[[], None]:
    """Make SIGTERM — and Ctrl-C — end the app through the normal quit path.

    A logout is a SIGTERM (the session manager's on Linux; the app-bundle stub
    forwards one on macOS), and the default disposition kills the process
    around the ``finally`` that stops capture and lands the finalize. A Python
    signal handler cannot run while Qt's C++ loop blocks, so the handler
    itself does nothing: the interpreter's wakeup byte goes down a socketpair,
    the QSocketNotifier wakes the loop, and the quit funnels through
    ``join_meetings()`` like every other exit.

    Returns a restore callable for after ``exec()``: ``join_meetings`` says
    "Ctrl-C abandons it", which needs the default dispositions back. A no-op
    off the main thread, where handlers cannot be installed. ``quit`` is a
    seam for tests; it defaults to ``app.quit``.
    """
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    receiver, sender = socket.socketpair()
    sender.setblocking(False)  # the interpreter writes from the signal path
    previous_fd = signal.set_wakeup_fd(sender.fileno())
    notifier = QSocketNotifier(receiver.fileno(), QSocketNotifier.Type.Read, app)
    quit_call = quit or app.quit

    def wake(_socket: object) -> None:
        receiver.recv(64)  # drain, or the notifier fires forever
        quit_call()

    notifier.activated.connect(wake)
    previous = {
        num: signal.signal(num, lambda *_: None)  # the byte IS the handling
        for num in (signal.SIGINT, signal.SIGTERM)
    }

    def restore() -> None:
        signal.set_wakeup_fd(previous_fd)
        for num, handler in previous.items():
            signal.signal(num, handler)
        notifier.setEnabled(False)
        receiver.close()
        sender.close()

    return restore


def run(*, tray: bool = False, uninstall: bool = False) -> int:
    """Open the app and run it until it quits; returns the exit code.

    With ``tray`` the app starts in the menu bar with no window at all — the
    login-item shape, and the one that idles at the wakeup floor. Where no tray
    host exists the flag degrades to a normal window, since the alternative is
    an app the user cannot reach.

    With ``uninstall`` the window holds only the *Remove Stenograf* page — what
    Windows' Installed apps list opens. It claims no single instance (the
    running app would only show its own window), puts up no tray icon and runs
    no update check; the page itself refuses while another stenograf runs."""
    from stenograf.gui.tray import install

    app = QApplication.instance() or QApplication(sys.argv)
    assert isinstance(app, QApplication)
    # Not setApplicationDisplayName: Qt appends it to every window title, and
    # the KDE titlebar then reads "stenograf — Stenograf" (measured 2026-07-25).
    # The name is what the tray, the SNI title and the notification app name all
    # come from, so it is the display name that is redundant, not this.
    app.setApplicationName(APPLICATION_NAME)
    app.setOrganizationName("stenograf")
    # The Linux half of the same identity: this is the app_id a Wayland window
    # carries, and it has to name the desktop entry `steno setup` wrote or the
    # window arrives iconless and separate from its own launcher. Ignored on
    # macOS and Windows. The constant lives with the entry that must match it.
    app.setDesktopFileName(DESKTOP_FILE_NAME)
    claim_windows_identity()
    # Named here rather than left to the platform: launched from
    # `Stenograf.app` the Dock already shows the bundle's icon, but started
    # from a terminal — or on Linux and Windows — this is the only thing
    # standing between the app and a generic Python tile.
    app.setWindowIcon(QIcon(str(ASSETS / "icon.png")))

    # Before anything is built: the cheapest thing a second launch can do is
    # hand its click over and leave. Said out loud since bare `steno` became
    # the default entry — a terminal user staring at a silent exit-0 while a
    # window pops up elsewhere is a bug; an icon launch has no console and
    # discards the line.
    if uninstall:
        return _run_uninstall(app)
    instance = claim_single_instance(app)
    if instance is None:
        print("stenograf is already running — brought its window to front")
        return 0

    _engine, gui = build(app)
    instance.newConnection.connect(lambda: _relaunched(instance, gui))
    status_item = install(gui)
    if status_item is not None:
        # The window is now closeable without ending the app, so Qt's own rule
        # would quit us the moment it hides.
        app.setQuitOnLastWindowClosed(False)
    elif tray:
        logger.warning(
            "this desktop has no system tray, so --tray opened a window instead "
            "(stock GNOME needs the AppIndicator extension)"
        )
    # Shown from here, not by the QML: a headless test can build the whole tree
    # (catching every QML error) without a window ever being realized.
    gui.maximize_on_first_show = opens_maximized(gui.window)
    if tray and status_item is not None:
        # The window was never shown, so this only drops the Dock tile — an app
        # asked for the menu bar must not start life as a tile with no window.
        gui.hide_window()
    else:
        gui.show_window()
    # After the window exists: this is what tells a waiting updater that the
    # version it just installed got as far as its interface.
    gui.updates.begin(tray=tray and status_item is not None)
    if instance.hasPendingConnections():
        # A launch that raced the QML load: `newConnection` fired before the slot
        # above existed, and Qt does not re-emit it. Answered here rather than
        # earlier so the --tray hide cannot undo it.
        _relaunched(instance, gui)
    # finally: since bare `steno` opens this window, Ctrl-C in the terminal is
    # an ordinary exit gesture — and an exception out of exec() must not skip
    # the one call that stops capture and awaits the finalize. Signals are
    # restored before that call: its "Ctrl-C abandons it" escape hatch needs
    # the default SIGINT back.
    restore_signals = _hand_signals_to_qt(app)
    try:
        code = app.exec()
    finally:
        restore_signals()
        gui.join_meetings()
    return code


def _run_uninstall(app: QApplication) -> int:
    _engine, gui = build(app)
    gui.standalone = True
    gui.replace("Uninstall")
    gui.show_window()
    restore_signals = _hand_signals_to_qt(app)
    try:
        return app.exec()
    finally:
        restore_signals()


__all__ = [
    "MENU",
    "QML_DIR",
    "Screen",
    "StenografGui",
    "build",
    "claim_single_instance",
    "claim_windows_identity",
    "run",
]
