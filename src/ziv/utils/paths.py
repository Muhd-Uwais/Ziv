"""Central filesystem path constants for Ziv."""

from pathlib import Path

ZIV_HOME = Path.home() / ".ziv"
GLOBAL_CONFIG_PATH = ZIV_HOME / "config.json"
MODELS_DIR = ZIV_HOME / "models"
SERVER_INSTANCE_PATH = ZIV_HOME / "server.instance"
SERVER_LOG_PATH = ZIV_HOME / "server.log"