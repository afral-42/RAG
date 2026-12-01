"""Track which corpus files still need to be indexed."""

import json
from pathlib import Path


def get_files_to_index(
    raw_dir: str, cache_dir: str
) -> tuple[list[str], dict[str, float]]:
    """Compare the corpus with the saved modification times.

    Args:
        raw_dir: Directory that contains the source files.
        cache_dir: Directory that stores ``index_state.json``.

    Returns:
        Paths to reindex, including deleted ones, and the new state.
    """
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
            known = old_state.get(path_str)
            if known is None or known < current_mtime:
                files_to_update.append(path_str)

    for old_path_str in old_state:
        if old_path_str not in new_state:
            files_to_update.append(old_path_str)

    return files_to_update, new_state


def save_index_state(cache_dir: str, state: dict[str, float]) -> None:
    """Persist the modification times of the indexed files.

    Args:
        cache_dir: Directory that receives ``index_state.json``.
        state: Mapping from file path to modification time.
    """
    state_file = Path(cache_dir) / "index_state.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
