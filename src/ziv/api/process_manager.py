"""Start, stop, and inspect the background embedding server process."""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import psutil
import requests

from ziv.utils.errors import (
    ZivPortInUseError,
    ZivServerAlreadyRunningError,
    ZivServerStartError,
    ZivServerStopError,
)
from ziv.utils.paths import (
    SERVER_INSTANCE_PATH,
    SERVER_LOG_PATH,
    ZIV_HOME,
)


logger = logging.getLogger(__name__)

SERVER_APP = "ziv.api.embed_server:app"
SERVER_HOST = "127.0.0.1"
READY_TIMEOUT_SEC = 30.0
HEALTH_TIMEOUT_SEC = 1.0


@dataclass(frozen=True)
class ServerStartResult:
    """Metadata returned after starting the embedding server."""

    pid: int
    port: int
    url: str
    model_name: str | None
    startup_time_sec: float


@dataclass(frozen=True)
class ServerStopResult:
    """Summary returned after stopping or inspecting the embedding server."""

    stopped: bool
    pid: int | None
    was_stale: bool = False


# ==== Network & Instance Helpers ====================

def _find_free_port() -> int:
    """Return an available local TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((SERVER_HOST, 0))
        return sock.getsockname()[1]


def _is_port_in_use(port: int) -> bool:
    """Return True when the given TCP port is already bound on SERVER_HOST."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((SERVER_HOST, port))
            return False
        except OSError:
            return True


def read_instance() -> tuple[int | None, int | None, str | None]:
    """Read persisted server process metadata (pid, port, url)."""
    if not SERVER_INSTANCE_PATH.exists():
        return None, None, None

    try:
        lines = SERVER_INSTANCE_PATH.read_text(encoding="utf-8").splitlines()
        pid_s, port_s, url = lines[:3]
        return int(pid_s), int(port_s), url.strip()
    except (ValueError, IndexError, OSError) as exc:
        logger.debug("Invalid or unreadable instance file %s: %s",
                     SERVER_INSTANCE_PATH, exc)
        return None, None, None


def _write_instance(pid: int, port: int, url: str) -> None:
    """Atomically persist running server metadata."""
    ZIV_HOME.mkdir(parents=True, exist_ok=True)
    temp_path = SERVER_INSTANCE_PATH.with_suffix(".tmp")
    temp_path.write_text(f"{pid}\n{port}\n{url}\n", encoding="utf-8")
    temp_path.replace(SERVER_INSTANCE_PATH)
    logger.debug(
        "Wrote server instance file (pid=%d, port=%d, url=%s)", pid, port, url)


def _remove_instance_file() -> None:
    """Delete the instance file if it exists."""
    try:
        SERVER_INSTANCE_PATH.unlink()
        logger.debug("Removed server instance file: %s", SERVER_INSTANCE_PATH)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Failed to remove instance file %s: %s",
                       SERVER_INSTANCE_PATH, exc)


def _process_is_alive(pid: int) -> bool:
    """Check whether a PID exists and is not a zombie process."""
    if pid <= 0 or not psutil.pid_exists(pid):
        return False
    try:
        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


# ==== Public Inspection API ====================

def get_server_url() -> str | None:
    """Return the current server URL if the recorded PID is alive."""
    pid, _, url = read_instance()
    if pid is None or url is None:
        return None
    if not _process_is_alive(pid):
        logger.debug("Recorded server PID %d is no longer alive.", pid)
        return None
    return url


def get_server_status() -> tuple[bool, int | None, dict[str, Any] | None]:
    """Return (is_alive, pid, health_payload) for the background server."""
    pid, _, url = read_instance()
    if pid is None or url is None or not _process_is_alive(pid):
        return False, None, None

    try:
        response = requests.get(
            f"{url.rstrip('/')}/health", timeout=HEALTH_TIMEOUT_SEC)
        if response.ok:
            return True, pid, response.json()
        logger.debug("Health endpoint returned HTTP %d for PID %d",
                     response.status_code, pid)
    except requests.RequestException as exc:
        logger.debug("Health endpoint unreachable for PID %d: %s", pid, exc)

    return True, pid, None


# ==== Process Lifecycle ====================

def _build_subprocess_kwargs(log_file: Any) -> dict[str, Any]:
    """Build platform-specific subprocess options for detached execution."""
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_file,
        "stderr": log_file,
        "close_fds": True,
    }

    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        kwargs.update(
            {
                "startupinfo": startupinfo,
                "creationflags": (
                    subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
                ),
            }
        )
    else:
        kwargs["start_new_session"] = True

    return kwargs


def _terminate_pid(pid: int) -> None:
    """Terminate a process gracefully, escalating to force kill if needed."""
    logger.debug("Terminating server process PID %d...", pid)

    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if not _process_is_alive(pid):
                return
            time.sleep(0.2)

        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError as exc:
        raise ZivServerStopError(
            f"Permission denied stopping server PID {pid}.") from exc

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if not _process_is_alive(pid):
            return
        time.sleep(0.2)

    logger.warning(
        "Server PID %d did not exit after SIGTERM; sending SIGKILL.", pid)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError as exc:
        raise ZivServerStopError(
            f"Permission denied force-killing server PID {pid}.") from exc


def start_server(
    port: int | None = None,
    model_name: str | None = None,
) -> ServerStartResult:
    """Start the background embedding server and wait until its model is ready."""
    ZIV_HOME.mkdir(parents=True, exist_ok=True)

    is_alive, existing_pid, health = get_server_status()
    if is_alive:
        _, _, existing_url = read_instance()
        running_model = (health or {}).get("model_name")
        logger.warning(
            "Start aborted: server already running (pid=%s, url=%s, model=%s).",
            existing_pid,
            existing_url,
            running_model,
        )
        raise ZivServerAlreadyRunningError(
            f"Server is already running (PID: {existing_pid}) at {existing_url}.",
            pid=existing_pid,
            url=existing_url,
            model_name=running_model,
        )

    _remove_instance_file()

    if port is None:
        resolved_port = _find_free_port()
        logger.debug("Auto-selected free port %d.", resolved_port)
    else:
        if _is_port_in_use(port):
            logger.error("Requested port %d is already in use.", port)
            raise ZivPortInUseError(
                f"Port {port} is already in use. Choose another port or omit --port."
            )
        resolved_port = port

    server_url = f"http://{SERVER_HOST}:{resolved_port}/"
    env = os.environ.copy()
    if model_name:
        env["ZIV_SERVER_MODEL"] = model_name
    else:
        env.pop("ZIV_SERVER_MODEL", None)

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        SERVER_APP,
        "--host",
        SERVER_HOST,
        "--port",
        str(resolved_port),
    ]
    logger.info(
        "Launching embedding server (model=%s, url=%s, log=%s)",
        model_name or "default",
        server_url,
        SERVER_LOG_PATH,
    )

    start_monotonic = time.monotonic()
    process: subprocess.Popen[Any] | None = None

    try:
        with SERVER_LOG_PATH.open("a", encoding="utf-8") as log_file:
            timestamp = datetime.now(timezone.utc).isoformat()
            log_file.write(
                f"\n=== Ziv Embedding Server Start [{timestamp}] "
                f"(port={resolved_port}, model={model_name or 'default'}) ===\n"
            )
            log_file.flush()

            process = subprocess.Popen(
                cmd,
                env=env,
                **_build_subprocess_kwargs(log_file),
            )

        _write_instance(process.pid, resolved_port, server_url)
        logger.debug("Spawned Uvicorn process with PID %d", process.pid)

        deadline = start_monotonic + READY_TIMEOUT_SEC
        while time.monotonic() < deadline:
            exit_code = process.poll()
            if exit_code is not None:
                _remove_instance_file()
                logger.error(
                    "Server process (PID %d) exited prematurely with code %d.",
                    process.pid,
                    exit_code,
                )
                raise ZivServerStartError(
                    f"Server exited unexpectedly (code {exit_code}). "
                    f"Inspect logs at: {SERVER_LOG_PATH}"
                )

            is_running, _, health = get_server_status()
            if is_running and health:
                model_status = str(health.get("model_status", ""))
                if model_status == "Ready":
                    elapsed = round(time.monotonic() - start_monotonic, 2)
                    logger.info(
                        "Server ready at %s (PID %d) in %.2fs.",
                        server_url,
                        process.pid,
                        elapsed,
                    )
                    return ServerStartResult(
                        pid=process.pid,
                        port=resolved_port,
                        url=server_url,
                        model_name=health.get("model_name") or model_name,
                        startup_time_sec=elapsed,
                    )
                if model_status.startswith("error"):
                    _terminate_pid(process.pid)
                    _remove_instance_file()
                    raise ZivServerStartError(
                        f"Server failed during model initialization ({model_status})."
                    )

            time.sleep(0.5)

        # Timed out waiting for readiness — clean up the hung process
        logger.error(
            "Timed out after %.0fs waiting for server PID %d to become ready.",
            READY_TIMEOUT_SEC,
            process.pid,
        )
        _terminate_pid(process.pid)
        _remove_instance_file()
        raise ZivServerStartError(
            f"Timed out after {int(READY_TIMEOUT_SEC)}s waiting for server to load model. "
            f"Check logs at: {SERVER_LOG_PATH}"
        )

    except (ZivServerStartError, ZivPortInUseError, ZivServerAlreadyRunningError):
        raise
    except PermissionError as exc:
        _remove_instance_file()
        logger.exception("Permission denied while starting Uvicorn")
        raise ZivServerStartError(
            "Permission denied while starting the embedding server."
        ) from exc
    except OSError as exc:
        _remove_instance_file()
        logger.exception("OS error while starting server")
        raise ZivServerStartError(
            f"System error starting server: {exc}") from exc


def stop_server() -> ServerStopResult:
    """Stop the running embedding server and clean up its instance metadata."""
    pid, _, _ = read_instance()

    if pid is None:
        logger.info("Stop requested, but no server instance file exists.")
        return ServerStopResult(stopped=False, pid=None, was_stale=False)

    if not _process_is_alive(pid):
        logger.warning(
            "Recorded server PID %d is already dead; cleaning up stale metadata.", pid)
        _remove_instance_file()
        return ServerStopResult(stopped=False, pid=pid, was_stale=True)

    try:
        _terminate_pid(pid)
        _remove_instance_file()
        logger.info("Stopped embedding server (PID %d).", pid)
        return ServerStopResult(stopped=True, pid=pid, was_stale=False)
    except ZivServerStopError:
        raise
    except Exception as exc:
        logger.exception("Unexpected error stopping server PID %d", pid)
        raise ZivServerStopError(
            f"Failed to stop server PID {pid}: {exc}") from exc
