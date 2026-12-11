"""CLI subcommands for managing Ziv embedding models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Literal, Optional

import typer
from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from ziv.utils.cli_utils import (
    VerboseOption,
    console,
    print_error,
    print_info,
    print_success,
    print_warning,
)
from ziv.utils.errors import (
    ZivConfigError,
    ZivDefaultModelError,
    ZivError,
    ZivModelNotFound,
)

logger = logging.getLogger(__name__)

ModelIdentifier = Literal["fast", "code",
                          "embedder-fast-onnx", "embedder-code-onnx"]

model_app = typer.Typer(
    name="model",
    help="Manage the full embedding model lifecycle (install, list, info, set-default, remove).",
    no_args_is_help=True,
)


def _format_size_mb(path: Path) -> str:
    """Return human-readable directory size in MB."""
    if not path.exists():
        return "0.00 MB"
    total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return f"{total_bytes / (1024 * 1024):.2f} MB"


@model_app.command("list")
def list_models(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print installed models as JSON."),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """List installed models, active default, and disk readiness."""
    from ziv.utils import config_utils
    from ziv.core.remover import is_model_installed

    try:
        config = config_utils.load_global_config()
    except ZivConfigError as exc:
        print_error(str(exc), title="Configuration Error")
        raise typer.Exit(code=1) from exc

    default_model = config.get("default_model")
    models = config.get("installed_models", {})
    logger.info("Loaded %d installed model(s) (default=%s).",
                len(models), default_model)

    if json_output:
        console.print_json(
            data={"default_model": default_model, "models": models})
        return

    if not models:
        print_warning(
            "No embedding models are currently installed.",
            title="No Installed Models",
            hint="Run [cyan]ziv model install fast[/cyan] to download a model.",
        )
        return

    table = Table(
        show_header=True,
        header_style="bold dim",
        box=box.ROUNDED,
        show_edge=False,
        padding=(0, 2),
    )
    table.add_column("Active", justify="center", width=6)
    table.add_column("Model", style="cyan")
    table.add_column("Dim", justify="right", style="yellow")
    table.add_column("Pooling")
    table.add_column("Max Len", justify="right")
    table.add_column("Status", justify="left")

    for name, meta in models.items():
        is_active = name == default_model
        active_badge = "[bold green]✔[/bold green]" if is_active else "[dim]·[/dim]"
        model_label = f"[bold green]{name}[/bold green]" if is_active else name

        model_path = Path(meta.get("path", ""))
        ready = bool(meta.get("path")) and is_model_installed(model_path)
        status = (
            "[green]Ready[/green]"
            if ready
            else "[yellow]⚠ Incomplete[/yellow]"
        )

        table.add_row(
            active_badge,
            model_label,
            str(meta.get("embedding_dim", "-")),
            str(meta.get("pooling", "-")),
            str(meta.get("max_length", "-")),
            status,
        )

    footer = Table.grid(expand=True)
    footer.add_column(justify="left")
    footer.add_column(justify="right")
    footer.add_row(
        Text("Default model", style="dim"),
        Text(
            str(default_model or "None"),
            style="bold green" if default_model else "dim",
        ),
    )

    content = Group(
        table,
        Rule(style="dim green"),
        footer,
    )

    console.print(
        Panel(
            content,
            title="[bold green]Installed Models[/bold green]",
            title_align="center",
            border_style="green",
            box=box.ROUNDED,
            expand=False,
        )
    )


@model_app.command("info")
def model_info(
    name: Annotated[
        Optional[ModelIdentifier],
        typer.Argument(
            help="Model name or alias to inspect (defaults to active default_model)."
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print model metadata as JSON."),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Show metadata, readiness, and local path for an installed model."""
    from ziv.utils import config_utils
    from ziv.core.remover import is_model_installed
    from ziv.core.model_registry import MODEL_ALIASES

    try:
        config = config_utils.load_global_config()
    except ZivConfigError as exc:
        print_error(str(exc), title="Configuration Error")
        raise typer.Exit(code=1) from exc

    default_model = config.get("default_model")
    installed_models = config.get("installed_models", {})

    if name is not None:
        target = MODEL_ALIASES.get(name, name)
        logger.debug(
            "Inspecting explicitly requested model '%s' -> '%s'", name, target)
    else:
        target = default_model
        logger.debug(
            "No model name provided; falling back to default_model=%s", target)

    if not target:
        print_warning(
            "No model specified and no active default model is set.",
            title="No Active Model",
            hint="Run [cyan]ziv model install fast[/cyan] or pass a model name.",
        )
        raise typer.Exit(code=1)

    if target not in installed_models:
        logger.error("Model '%s' is not installed.", target)
        print_error(
            f"Model '{target}' is not installed.",
            title="Model Not Found",
            hint=f"Run [cyan]ziv model install {name or target}[/cyan] first.",
        )
        raise typer.Exit(code=1)

    meta = installed_models[target]
    model_path = Path(meta.get("path", ""))
    is_active = target == default_model
    ready = bool(meta.get("path")) and is_model_installed(model_path)
    size_str = _format_size_mb(model_path)

    if json_output:
        console.print_json(
            data={
                "name": target,
                "is_default": is_active,
                "ready": ready,
                "disk_size": size_str,
                **meta,
            }
        )
        return

    installed_at = meta.get("installed_at")
    if not installed_at:
        installed_at = "Recovered from disk" if meta.get(
            "recovered") else "Unknown"

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Field", style="bold dim")
    table.add_column("Value")

    table.add_row("Name", f"[bold cyan]{target}[/bold cyan]")
    table.add_row(
        "Default",
        "[bold green]✔ Active default[/bold green]" if is_active else "[dim]No[/dim]",
    )
    table.add_row(
        "Status",
        "[green]✔ Ready[/green]" if ready else "[yellow]⚠ Incomplete files[/yellow]",
    )
    table.add_row("Embedding Dim",
                  f"[yellow]{meta.get('embedding_dim', '-')}[/yellow]")
    table.add_row("Pooling", str(meta.get("pooling", "-")))
    table.add_row("Max Length", str(meta.get("max_length", "-")))
    table.add_row("Disk Size", size_str)
    table.add_row("Installed At", str(installed_at))
    table.add_row("Path", f"[dim]{model_path}[/dim]")

    console.print(
        Panel(
            table,
            title=f"[bold cyan]Model Info · {target}[/bold cyan]",
            title_align="left",
            border_style="cyan",
            box=box.ROUNDED,
            expand=False,
        )
    )


@model_app.command("install")
def install_model(
    name: Annotated[
        ModelIdentifier,
        typer.Argument(
            help="Model alias or name to install (e.g., fast, code)."),
    ] = "fast",
    set_default: Annotated[
        bool,
        typer.Option(
            "--set-default",
            help="Set this model as default_model after installation.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="Re-download and overwrite if already installed.",
        ),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Download and register a model in ~/.ziv/models/ and config.json."""
    from ziv.core.downloader import download_model, resolve_model
    from ziv.core.remover import is_model_installed

    try:
        spec = resolve_model(name)
    except ZivModelNotFound as exc:
        print_error(str(exc), title="Unknown Model")
        raise typer.Exit(code=1) from exc

    needs_download = force or not is_model_installed(spec.path)

    if needs_download:
        print_info(
            f"[bold]Repository:[/bold] [cyan]{spec.repo_id}[/cyan]\n"
            f"[bold]Destination:[/bold] [dim]{spec.path.resolve()}[/dim]\n"
            f"[bold]Estimated Size:[/bold] ~{spec.estimated_size_mb} MB",
            title=f"Installing · {spec.model}",
        )

    try:
        with console.status(
            f"[cyan]Preparing {spec.model}...[/cyan]",
            spinner="dots",
        ) as status:
            result = download_model(
                name,
                force=force,
                set_default=set_default,
                on_stage=lambda msg: status.update(f"[cyan]{msg}[/cyan]"),
            )
    except KeyboardInterrupt as exc:
        print_warning(
            "Download interrupted by user. Temporary files were cleaned up.",
            title="Download Interrupted",
        )
        raise typer.Exit(code=130) from exc
    except ZivConfigError as exc:
        print_warning(
            str(exc),
            title="Config Update Failed",
            hint=f"Run [cyan]ziv model install {name}[/cyan] again to register it.",
        )
        raise typer.Exit(code=1) from exc
    except ZivError as exc:
        logger.error("Model installation failed for '%s': %s", name, exc)
        print_error(str(exc), title="Installation Failed")
        raise typer.Exit(code=1) from exc

    if result.already_installed:
        lines = [
            f"Model [bold cyan]{result.model}[/bold cyan] is already installed ([dim]{result.size_mb:.2f} MB[/dim]).",
            f"[dim]{result.path}[/dim]",
        ]
        if result.is_default and set_default:
            lines.append(
                "Set as active [bold green]default_model[/bold green].")
        print_success(
            "\n".join(lines),
            title="Already Installed",
            hint=f"Run [cyan]ziv model install {name} --force[/cyan] to re-download.",
        )
        return

    lines = [
        f"Installed [bold cyan]{result.model}[/bold cyan] ([dim]{result.size_mb:.2f} MB[/dim]).",
        f"[dim]{result.path}[/dim]",
    ]
    if result.is_default:
        lines.append(
            "Active [bold green]default_model[/bold green] is set to this model.")

    print_success("\n".join(lines), title="Model Installed")


@model_app.command("set-default")
def use_model(
    name: Annotated[
        ModelIdentifier,
        typer.Argument(
            help="Installed model name or alias to set as default."),
    ],
    verbose: VerboseOption = False,
) -> None:
    """Switch the active default embedding model in ~/.ziv/config.json."""
    from ziv.utils.config_utils import set_default_model

    try:
        model = set_default_model(name)
    except ZivModelNotFound as exc:
        print_error(
            str(exc),
            title="Model Not Found",
            hint=f"Run [cyan]ziv model install {name}[/cyan] first.",
        )
        raise typer.Exit(code=1) from exc

    print_success(f"Default model set to [bold cyan]{model}[/bold cyan].")


@model_app.command("remove")
def remove_model_cmd(
    name: Annotated[
        ModelIdentifier,
        typer.Argument(
            help="Model name or alias to remove from disk and config.json."),
    ],
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="Remove even if it is currently set as default_model.",
        ),
    ] = False,
    verbose: VerboseOption = False,
) -> None:
    """Delete an installed model directory and remove it from config.json."""
    from ziv.core.remover import remove_model as core_remove_model

    try:
        with console.status(f"[cyan]Removing model '{name}'...[/cyan]"):
            result = core_remove_model(name, force=force)
    except ZivDefaultModelError as exc:
        print_warning(
            str(exc),
            title="Active Default Protected",
            hint=f"Run [cyan]ziv model remove {name} --force[/cyan] to remove it anyway.",
        )
        raise typer.Exit(code=1) from exc
    except ZivModelNotFound as exc:
        print_error(
            str(exc),
            title="Model Not Found",
            hint="Run [cyan]ziv model list[/cyan] to see installed models.",
        )
        raise typer.Exit(code=1) from exc
    except ZivError as exc:
        print_error(str(exc), title="Removal Failed")
        raise typer.Exit(code=1) from exc

    lines = [
        f"Removed [bold cyan]{result.model}[/bold cyan] ([dim]freed {result.freed_mb:.2f} MB[/dim])."
    ]
    if result.was_default:
        if result.new_default:
            lines.append(
                f"Active default reassigned to [bold green]{result.new_default}[/bold green]."
            )
        else:
            lines.append(
                "[yellow]No installed models remain; default_model is now unset.[/yellow]"
            )

    print_success("\n".join(lines), title="Model Removed")
