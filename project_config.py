"""Read paths only. Model and scientific settings remain in the selected scripts."""
import json
import os
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent
_config_path = Path(os.environ.get("CARBONATE_CONFIG", REPO_ROOT / "config/config.local.json"))
if not _config_path.is_absolute():
    _config_path = REPO_ROOT / _config_path
if not _config_path.is_file():
    _config_path = REPO_ROOT / "config/config.example.json"
CONFIG = json.loads(_config_path.read_text(encoding="utf-8"))
def resolve(value):
    p = Path(value).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p
DATA_ROOT = resolve(os.environ.get("CARBONATE_DATA_ROOT", CONFIG["data_root"]))
STUDY_ROOT = resolve(os.environ.get("CARBONATE_STUDY_ROOT", CONFIG["study_root"]))
def input_file(key):
    p = Path(CONFIG["files"][key]).expanduser()
    return p if p.is_absolute() else DATA_ROOT / p
