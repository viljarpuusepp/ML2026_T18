from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]   # -> app/
PROJECT_ROOT = APP_DIR.parent                   # -> root/

APP_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "configs"
RUNTIME_DIR = PROJECT_ROOT / "runtime"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
