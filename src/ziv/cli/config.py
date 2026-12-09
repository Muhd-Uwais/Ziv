"""CLI subcommands for viewing and updating global ziv configuration"""

from __future__ import annotations

import logging
from typing import Annotated

import typer
from rich import box
from rich.panel import Panel
from rich.table import Table

from ziv.utils.cli_utils import (
    VerboseOption,
    console,
    print_error,
    print_success,
    print_warning,
)
from ziv.utils.errors import ZivConfigError


logger = logging.getLogger(__name__)

config_app = typer.Typer(
    name="config",
    help="View and update global Ziv settings in ~/.ziv/config.json (show, set-topk, reset).",
    no_args_is_help=True,
)


@config_app.command("show")
def show_config(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print global configuration as JSON."),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Display active settings from ~/.ziv/config.json"""
    from ziv.utils.config_utils import load_global_config
    from ziv.utils.paths import GLOBAL_CONFIG_PATH

    try:
        config = load_global_config()
    except ZivConfigError as exc:
        print_error(str(exc), title="Configuration Error")
        raise typer.Exit(code=1) from exc

    if json_output:
        console.print_json(data=config)
        return

    default_model = config.get("default_model")
    default_topk = config.get("default_topk_search", 5)
    installed_count = len(config.get("installed_models", {}))

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Setting", style="bold dim")
    table.add_column("Value")

    table.add_row(
        "Default Model",
        f"[bold cyan]{default_model}[/bold cyan]"
        if default_model
        else "[dim]None (run ziv model install)[/dim]",
    )
    table.add_row("Default Top-K", f"[yellow]{default_topk}[/yellow]")
    table.add_row("Installed Models", str(installed_count))
    table.add_row("Schema Version", str(config.get("config_schema_version", 1)))
    table.add_row("Config Path", f"[dim]{GLOBAL_CONFIG_PATH}[/dim]")

    console.print(
        Panel(
            table,
            title="[bold cyan]Global Configuration[/bold cyan]",
            title_align="left",
            border_style="cyan",
            box=box.ROUNDED,
            expand=False,
        )
    )


@config_app.command("set-topk")
def set_topk(
    topk: Annotated[
        int,
        typer.Argument(
            min=1,
            max=15,
            help="Default number of search results to return (1–15).",
        ),
    ],
    verbose: VerboseOption = False,
) -> None:
    """Set the default top-k result limit for `ziv search`."""
    from ziv.utils.config_utils import set_default_topk

    try:
        saved = set_default_topk(topk)
    except ZivConfigError as exc:
        print_error(str(exc), title="Configuration Error")
        raise typer.Exit(code=1) from exc

    print_success(
        f"Default top-k search limit set to [bold cyan]{saved}[/bold cyan].",
        title="Configuration Updated",
        hint="Override per query anytime with [cyan]ziv search -l <k> \"...\"[/cyan].",
    )

@config_app.command("reset")
def reset_config(
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Skip confirmation prompt.",
        ),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Reset ~/.ziv/config.json to default settings (preserves installed models on disk)."""
    from ziv.utils.config_utils import reset_global_config

    if not yes:
        confirmed = typer.confirm(
            "Reset ~/.ziv/config.json to default settings? (Installed models on disk will be re-registered)"
        )
        if not confirmed:
            print_warning("Configuration reset cancelled.", title="Cancelled")
            raise typer.Exit(code=0)

    try:
        config = reset_global_config()
    except ZivConfigError as exc:
        print_error(str(exc), title="Reset Failed")
        raise typer.Exit(code=1) from exc

    recovered = len(config.get("installed_models", {}))
    print_success(
        f"Reset global configuration to defaults ([dim]{recovered} installed model(s) synced from disk[/dim]).",
        title="Configuration Reset",
    )    