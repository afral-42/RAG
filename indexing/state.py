import json
from pathlib import Path


def get_files_to_index(
    raw_dir: str, cache_dir: str
) -> tuple[list[str], dict[str, float]]:
    raw_path = Path(raw_dir)
    state_file = Path(cache_dir) / "index_state.json"

    old_state: dict[str, float] = {}
    if state_file.exists():
        with open(state_file, "r", encoding="utf-8") as f:
            old_state = json.load(f)

    new_state: dict[str, float] = {}
    files_to_update = []

    for filepath in raw_path.rglob("*"):
        if filepath.is_file() and filepath.suffix in [".py", ".md"]:
            path_str = str(filepath)
            current_mtime = filepath.stat().st_mtime
            new_state[path_str] = current_mtime

            if path_str not in old_state or old_state[path_str] < current_mtime:
                files_to_update.append(path_str)

    for old_path_str in old_state:
        if old_path_str not in new_state:
            files_to_update.append(old_path_str)

    return files_to_update, new_state


def save_index_state(cache_dir: str, state: dict[str, float]) -> None:
    state_file = Path(cache_dir) / "index_state.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
