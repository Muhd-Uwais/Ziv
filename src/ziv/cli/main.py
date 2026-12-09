"""Ziv CLI: semantic code search for your local codebase."""

from __future__ import annotations

import logging
import os
import time
from typing import Annotated, Literal, Optional

import typer
from rich import box
from rich.panel import Panel
from rich.table import Table

from ziv.cli.model import ModelIdentifier, model_app
from ziv.cli.config import config_app
from ziv.utils.cli_utils import (
    VerboseOption,
    console,
    print_error,
    print_info,
    print_success,
    print_warning,
    setup_logging,
)
from ziv.utils.errors import (
    ZivConfigError,
    ZivError,
    ZivIndexMismatchError,
    ZivIndexNotFoundError,
    ZivModelNotFound,
    ZivPortInUseError,
    ZivServerAlreadyRunningError,
    ZivServerStartError,
    ZivServerStopError,
    ZivServerUnavailable,
)
from ziv.utils.paths import SERVER_LOG_PATH

logger = logging.getLogger(__name__)

BatchSizeOption = Annotated[
    Literal[32, 64, 128, 512],
    typer.Option(
        "--batch-size",
        "-b",
        help="Batch size for embedding requests (higher is faster, uses more RAM).",
    ),
]

app = typer.Typer(
    context_settings={"help_option_names": ["--help", "-h"]},
    add_completion=True,
    help=(
        "Local File Intelligence Tool (Semantic Code Search)\n\n"
        "ziv builds a local semantic index of your codebase so you can\n"
        "search it with natural language queries."
    ),
    no_args_is_help=True,
)
app.add_typer(model_app, name="model")
app.add_typer(config_app, name="config")


def _get_version() -> str:
    from importlib.metadata import version

    try:
        return version("ziv")
    except Exception:
        return "0.4.0"


def _version_callback(value: bool) -> None:
    if value:
        console.print(
            f"[bold cyan]ziv[/bold cyan] version [green]{_get_version()}[/green]")
        raise typer.Exit()


def _format_model_badge(model: str | None, dim: int | None) -> str:
    """Format a model name and vector dimension for Rich terminal panels."""
    if model and dim:
        return f"[bold cyan]{model}[/bold cyan] ([yellow]{dim}d[/yellow])"
    if model:
        return f"[bold cyan]{model}[/bold cyan]"
    if dim:
        return f"[yellow]{dim}d[/yellow]"
    return "[dim]unknown model[/dim]"


@app.callback()
def main(
    version: Annotated[
        Optional[bool],
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show Ziv version and exit.",
        ),
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """
    Main entry point for Ziv.

    Examples:
      ziv model install
      ziv start
      ziv build-index .
      ziv search "find config loading"
      ziv status
    """
    if not verbose:
        setup_logging(False)


@app.command(
    help=(
        "Start the background embedding server.\n\n"
        "Loads default_model from ~/.ziv/config.json unless --model is given.\n\n"
        "Examples:\n"
        "  ziv start\n"
        "  ziv start --model code\n"
        "  ziv start -m embedder-code-onnx -p 44291"
    )
)
def start(
    model: Annotated[
        Optional[ModelIdentifier],
        typer.Option(
            "--model",
            "-m",
            help="Installed model name or alias to load instead of default_model.",
        ),
    ] = None,
    port: Annotated[
        Optional[int],
        typer.Option(
            "--port",
            "-p",
            help="Port to bind the server on (auto-selects a free port if omitted).",
        ),
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Start the background embedding server."""
    from ziv.api.process_manager import start_server
    from ziv.utils.config_utils import resolve_server_model

    try:
        model_meta = resolve_server_model(model)
    except (ZivModelNotFound, ZivConfigError) as exc:
        print_error(
            str(exc),
            title="Model Unavailable",
            hint="Run [cyan]ziv model list[/cyan] or [cyan]ziv model install <name>[/cyan].",
        )
        raise typer.Exit(code=1) from exc

    target_model = model_meta["model"]

    try:
        with console.status(
            f"[cyan]Starting embedding server ({target_model})...[/cyan]",
            spinner="arc",
        ):
            result = start_server(port=port, model_name=target_model)
    except ZivServerAlreadyRunningError as exc:
        if exc.model_name and exc.model_name != target_model:
            print_warning(
                f"Server is already running (PID: {exc.pid}) with model "
                f"[bold cyan]{exc.model_name}[/bold cyan].",
                title="Server Already Running",
                hint=f"Run [cyan]ziv stop[/cyan] first to switch to [cyan]{target_model}[/cyan].",
            )
            raise typer.Exit(code=1) from exc

        print_info(
            f"Server is already running (PID: [bold]{exc.pid}[/bold]) at [cyan]{exc.url}[/cyan]"
            + (f" ([green]{exc.model_name}[/green])" if exc.model_name else "")
            + ".",
            title="Server Active",
        )
        return
    except ZivPortInUseError as exc:
        print_error(
            str(exc),
            title="Port In Use",
            hint="Omit [cyan]--port[/cyan] to let Ziv pick an available port automatically.",
        )
        raise typer.Exit(code=1) from exc
    except ZivServerStartError as exc:
        print_error(
            str(exc),
            title="Server Start Failed",
            hint=f"Inspect server logs at [cyan]{SERVER_LOG_PATH}[/cyan].",
        )
        raise typer.Exit(code=1) from exc

    print_success(
        f"Server started at [bold cyan]{result.url}[/bold cyan] "
        f"([dim]PID {result.pid}, ready in {result.startup_time_sec:.1f}s[/dim]).",
        title="Server Ready",
    )
    status(verbose=verbose)


@app.command(
    help=(
        "Build a semantic index over your codebase.\n\n"
        "Scans files, chunks code, and stores embeddings in .ziv/.\n\n"
        "Examples:\n"
        "  ziv build-index .\n"
        "  ziv build-index src --batch-size 64"
    )
)
def build_index(
    path: Annotated[
        str,
        typer.Argument(
            help="Root path to index (default: current directory)."),
    ] = ".",
    batch_size: BatchSizeOption = 32,
    verbose: VerboseOption = False,
) -> None:
    """Build or rebuild the semantic search index for a codebase."""
    from ziv.pipelines.index_builder import BuildIndex

    try:
        indexer = BuildIndex()
        indexer.build_index(root_path=path, batch_size=batch_size)
    except ZivServerUnavailable as exc:
        print_error(
            str(exc) or "Embedding server is not running.",
            title="Server Unavailable",
            hint="Run [cyan]ziv start[/cyan] before building an index.",
        )
        raise typer.Exit(code=1) from exc
    except ZivError as exc:
        logger.error("Index build failed: %s", exc)
        print_error(str(exc), title="Index Build Failed")
        raise typer.Exit(code=1) from exc


@app.command(
    help=(
        "Search your indexed codebase with a natural language query.\n\n"
        "Examples:\n"
        "  ziv search \"where is request context handled?\"\n"
        "  ziv search -l 5 \"session management\""
    )
)
def search(
    query: Annotated[
        str,
        typer.Argument(help="Natural language query."),
    ],
    limit: Annotated[
        int,
        typer.Option("--limit", "-l", min=1, max=15,
                     help="Results to display (1-15)."),
    ] = 3,
    verbose: VerboseOption = False,
) -> None:
    """Search the indexed codebase with a natural language query."""
    from ziv.pipelines.retriever import Retriever

    try:
        retriever = Retriever()
        results = retriever.search(query, limit)
    except ZivServerUnavailable as exc:
        print_error(
            str(exc) or "Background embedding server is not running.",
            title="Server Unavailable",
            hint="Run [cyan]ziv start[/cyan] to launch the server.",
        )
        raise typer.Exit(code=1) from exc
    except ZivIndexMismatchError as exc:
        indexed_badge = _format_model_badge(exc.indexed_model, exc.indexed_dim)
        active_badge = _format_model_badge(exc.active_model, exc.active_dim)

        if exc.indexed_model:
            hint = (
                f"Run [cyan]ziv build-index .[/cyan] to re-index with "
                f"[bold]{exc.active_model or 'the active model'}[/bold], "
                f"or switch back via [cyan]ziv stop && ziv start -m {exc.indexed_model}[/cyan]."
            )
        else:
            hint = "Run [cyan]ziv build-index .[/cyan] to rebuild the index for the active model."

        print_warning(
            f"Local index was built with {indexed_badge}, "
            f"but the active server is running {active_badge}.",
            title="Index Model Mismatch",
            hint=hint,
        )
        raise typer.Exit(code=1) from exc
    except (ZivIndexNotFoundError, FileNotFoundError) as exc:
        print_error(
            "No semantic index found for this directory.",
            title="Index Not Found",
            hint="Run [cyan]ziv build-index .[/cyan] first to index your codebase.",
        )
        raise typer.Exit(code=1) from exc
    except ZivError as exc:
        logger.error("Search failed: %s", exc)
        print_error(str(exc), title="Search Failed")
        raise typer.Exit(code=1) from exc

    console.print()

    if not results:
        print_warning(
            f"No matching code chunks found for [italic]\"{query}\"[/italic].",
            title="No Results",
            hint="Try rephrasing your query or run [cyan]ziv build-index[/cyan] to refresh.",
        )
        return

    console.print(
        f"[bold]🔍 Query:[/bold] [italic cyan]\"{query}\"[/italic cyan]"
        f" [dim]— {len(results)} result(s) found[/dim]\n"
    )

    table = Table(
        show_header=True,
        header_style="bold dim",
        box=box.ROUNDED,
        style="honeydew2",
        padding=(0, 2),
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("File", style="cyan", no_wrap=True)
    table.add_column("Score", style="yellow", justify="right", width=7)

    for i, item in enumerate(results, 1):
        score = item.get("score", 0.0)
        file_path = item["file_path"]
        table.add_row(str(i), file_path, f"{score:.3f}")

    console.print(table)


@app.command(
    help=(
        "Stop the background embedding server.\n\n"
        "Usage:\n"
        "  ziv stop"
    )
)
def stop(verbose: VerboseOption = False) -> None:
    """Stop the running background embedding server."""
    from ziv.api.process_manager import stop_server

    try:
        with console.status("[cyan]Stopping embedding server...[/cyan]", spinner="bouncingBall"):
            result = stop_server()
    except ZivServerStopError as exc:
        print_error(str(exc), title="Stop Failed")
        raise typer.Exit(code=1) from exc

    if result.stopped:
        print_success(
            f"Stopped background embedding server ([dim]PID {result.pid}[/dim]).",
            title="Server Stopped",
        )
    elif result.was_stale:
        print_warning(
            f"Recorded server process (PID {result.pid}) was already inactive; cleaned up stale state.",
            title="Stale Instance Cleaned",
        )
    else:
        print_info(
            "No background embedding server is currently running.", title="Server Offline")


@app.command(
    help=(
        "Show the status of the background embedding server.\n\n"
        "Usage:\n"
        "  ziv status"
    )
)
def status(verbose: VerboseOption = False) -> None:
    """Display process liveness, endpoint URL, and model readiness."""
    from ziv.api.process_manager import get_server_status, read_instance

    is_alive, pid, api_data = get_server_status()
    _, _, url = read_instance()

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="bold dim")
    table.add_column("Value")

    if not is_alive:
        table.add_row(
            "Process",
            "[bold red]○ Offline[/bold red]\n"
            "[dim]Run [cyan]ziv start[/cyan] to launch the server.[/dim]",
        )
    else:
        table.add_row("Process", "[bold green]● Running[/bold green]")
        table.add_row("PID", f"[white]{pid}[/white]")
        if url:
            table.add_row("Endpoint", f"[cyan]{url}[/cyan]")

        if api_data:
            raw_status = api_data.get("model_status", "unknown")
            model_status_text = (
                "[bold green]✔ Ready[/bold green]"
                if raw_status == "Ready"
                else f"[yellow]⠿ {raw_status}[/yellow]"
            )
            table.add_row("Model Status", model_status_text)
            table.add_row(
                "Model", f"[bold cyan]{api_data.get('model_name', '-')}[/bold cyan]")
            if api_data.get("model_dim"):
                table.add_row("Embedding Dim",
                              f"[yellow]{api_data['model_dim']}[/yellow]")
        else:
            table.add_row("API Health", "[yellow]⠿ Initializing[/yellow]")

    console.print(
        Panel(
            table,
            title="[bold cyan]ziv[/bold cyan] [dim]·[/dim] [bold white]Server Status[/bold white]",
            title_align="left",
            border_style="green" if is_alive else "red",
            box=box.ROUNDED,
            expand=False,
        )
    )


@app.command(
    help=(
        "Open a feedback form in your browser.\n\n"
        "Usage:\n"
        "  ziv feedback"
    )
)
def feedback(verbose: VerboseOption = False) -> None:
    """Launch the local feedback web form in your default browser."""
    from ziv.cli.feedback import launch_feedback

    launch_feedback(version=_get_version())


def run_cli() -> None:
    """CLI entry point with execution timing."""
    start_time = time.perf_counter()
    try:
        app()
    finally:
        if not any(key.endswith("_COMPLETE") for key in os.environ):
            duration = time.perf_counter() - start_time
            try:
                console.print(
                    f"\n[dim]✨ Finished in [white]{duration:.2f}s[/white][/dim]")
            except UnicodeEncodeError:
                console.print(
                    f"\n[dim]* Finished in [white]{duration:.2f}s[/white][/dim]")


if __name__ == "__main__":
    run_cli()
