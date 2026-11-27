"""``steno uninstall`` — take stenograf off this computer; the meetings stay."""

from __future__ import annotations

import click


@click.command()
@click.option("--yes", "-y", is_flag=True, help="Remove without asking first.")
@click.option(
    # What the Windows "Installed apps" entry runs: the app's own page, since a
    # person who clicked Uninstall there has no terminal to answer in.
    "--gui",
    is_flag=True,
    hidden=True,
)
def uninstall(yes: bool, gui: bool) -> None:
    """Remove stenograf from this computer. Your meetings stay.

    Lists what goes and what stays, asks, then removes stenograf in the
    background once this command (and every other stenograf) has ended.
    """
    if gui:
        from stenograf.gui import run_gui

        run_gui(uninstall=True)
        return

    from stenograf import uninstall as removal
    from stenograf import update

    if (notice := removal.take_notice()) is not None:
        click.echo(f"Last time: {notice}")
    chosen = removal.plan()
    click.echo("This removes:")
    for label, path in chosen.removed_rows():
        click.echo(f"  {label}: {path}" if path else f"  {label}")
    click.echo("This stays:")
    for label, path in chosen.kept_rows():
        click.echo(f"  {label}: {path}" if path else f"  {label}")
    if chosen.manual is not None:
        click.echo(chosen.manual)

    if not yes and not click.confirm("Remove Stenograf?", default=False):
        click.echo("Nothing was removed.")
        return
    try:
        log = removal.start(chosen, wait_pids=update.launch_chain())
    except removal.UninstallError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        "Stenograf removes itself in the background as soon as this command has "
        f"ended; it takes a few seconds. What it did is written to {log}"
    )
