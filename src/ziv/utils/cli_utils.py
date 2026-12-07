"""Shared Rich console, logging configuration, and CLI output helpers."""

from __future__ import annotations

import logging
from typing import Annotated


import typer
from rich import box
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel


console = Console()


def setup_logging(verbose: bool) -> None:
    """Configure logging level and formatter."""
    level = logging.INFO if verbose else logging.ERROR
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                rich_tracebacks=True,
                console=console,
                show_path=verbose,
            )
        ],
        force=True,
    )


def _verbose_callback(value: bool) -> bool:
    if value:
        setup_logging(True)
    return value


VerboseOption = Annotated[
    bool,
    typer.Option(
        "--verbose",
        "-v",
        help="Enable verbose logging output.",
        callback=_verbose_callback,
        is_eager=True
    ),
]


def _render_panel(
        message: str,
        *,
        title: str,
        border_style: str,
        hint: str | None = None,
) -> None:
    body = f"{message}\n[dim]Hint:[/dim] {hint}" if hint else message
    console.print(
        Panel(
            body,
            title=title,
            title_align="left",
            border_style=border_style,
            box=box.ROUNDED,
            expand=False
        )
    )


def print_success(
        message: str,
        title: str = "Success",
        hint: str | None = None,
) -> None:
    _render_panel(
        message,
        title=f"[bold green]✔ {title}[/bold green]",
        border_style="green",
        hint=hint,
    )


def print_warning(
        message: str,
        title: str = "Warning",
        hint: str | None = None,
) -> None:
    _render_panel(
        message,
        title=f"[bold yellow]⚠ {title}[/bold yellow]",
        border_style="yellow",
        hint=hint,
    )


def print_error(
        message: str,
        title: str = "Error",
        hint: str | None = None,
) -> None:
    _render_panel(
        message,
        title=f"[bold red]✗ {title}[/bold red]",
        border_style="red",
        hint=hint,
    )


def print_info(
        message: str,
        title: str = "Info",
        hint: str | None = None,
) -> None:
    _render_panel(
        message,
        title=f"[bold cyan]ℹ {title}[/bold cyan]",
        border_style="cyan",
        hint=hint,
    )
