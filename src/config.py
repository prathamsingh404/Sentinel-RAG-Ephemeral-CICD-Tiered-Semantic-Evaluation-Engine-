"""Read the runtime settings shared by the graph and retrieval factories."""

from pathlib import Path

import yaml

_PACKAGE_DIR = Path(__file__).resolve().parent
RESOURCE_ROOT = _PACKAGE_DIR / "resources"
if not RESOURCE_ROOT.is_dir():
    RESOURCE_ROOT = _PACKAGE_DIR.parent

def load_rag_config():
    path = RESOURCE_ROOT / "config/rag_config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))
