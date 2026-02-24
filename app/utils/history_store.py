import json
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = APP_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = DATA_DIR / "history.json"
LAST_RESULT_FILE = DATA_DIR / "last_result.json"

LEGACY_HISTORY_FILE = APP_DIR / "history.json"
LEGACY_LAST_RESULT_FILE = APP_DIR / "last_result.json"


def _migrate_legacy(src: Path, dst: Path):
    if src.exists() and not dst.exists():
        try:
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        except Exception:
            pass

# --------------------
# History Functions
# --------------------

def load_history():
    _migrate_legacy(LEGACY_HISTORY_FILE, HISTORY_FILE)
    if not HISTORY_FILE.exists():
        return []
    try:
        with HISTORY_FILE.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []
    
def save_history(history):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_FILE.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)

# ------------------------
# Last Result Functions
# ------------------------
def load_last_result():
    _migrate_legacy(LEGACY_LAST_RESULT_FILE, LAST_RESULT_FILE)
    if not LAST_RESULT_FILE.exists():
        return None
    try:
        with LAST_RESULT_FILE.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None
    
def save_last_result(result):
    if result is None:
        if LAST_RESULT_FILE.exists():
            LAST_RESULT_FILE.unlink()
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with LAST_RESULT_FILE.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)
