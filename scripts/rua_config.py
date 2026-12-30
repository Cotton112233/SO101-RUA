"""Per-installation settings. No hardware, camera or network access."""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
LOCAL_FILE = PROJECT / "rua.local.json"
LOCAL = json.loads(LOCAL_FILE.read_text(encoding="utf-8-sig")) if LOCAL_FILE.is_file() else {}
MODEL = (PROJECT / LOCAL.get("model_xml", "sim/so101_new_calib.xml")).resolve()


def record_path(name):
    """Use an explicitly selected run, never silently substitute the latest one."""
    path = LOCAL.get("records", {}).get(name)
    if not path:
        raise FileNotFoundError(f"请在 rua.local.json 指定 records.{name}，参考 rua.example.json")
    return PROJECT / path
