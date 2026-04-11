"""
Wordlist management — stores .txt wordlists in project_root/wordlists/
"""

import json
from pathlib import Path

WORDLIST_DIR = Path(__file__).parent / "wordlists"
SYSTEM_ROCKYOU = Path("/usr/share/wordlists/rockyou.txt")


def ensure_dir():
    WORDLIST_DIR.mkdir(exist_ok=True)


def _meta_path(wl: Path) -> Path:
    return wl.with_suffix(".meta.json")


def _cached_line_count(wl: Path) -> int | None:
    """Return cached line count if the file hasn't changed, else None."""
    meta = _meta_path(wl)
    if not meta.exists():
        return None
    try:
        data = json.loads(meta.read_text())
        if data.get("mtime") == wl.stat().st_mtime:
            return int(data["lines"])
    except Exception:
        pass
    return None


def _save_line_count(wl: Path, lines: int) -> None:
    try:
        _meta_path(wl).write_text(json.dumps({"mtime": wl.stat().st_mtime, "lines": lines}))
    except Exception:
        pass


def _count_lines(wl: Path) -> int:
    count = 0
    with wl.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            count += chunk.count(b"\n")
    return count


def list_wordlists() -> list[dict]:
    ensure_dir()
    result = []
    for wl in sorted(WORDLIST_DIR.glob("*.txt")):
        try:
            size = wl.stat().st_size
            lines = _cached_line_count(wl)
            if lines is None:
                lines = _count_lines(wl)
                _save_line_count(wl, lines)
            result.append({
                "name": wl.name,
                "path": str(wl.resolve()),
                "size": size,
                "lines": lines,
            })
        except Exception:
            pass
    return result


def save_wordlist(name: str, data: bytes) -> Path:
    ensure_dir()
    safe = Path(name).name
    if not safe.endswith(".txt"):
        safe += ".txt"
    path = WORDLIST_DIR / safe
    path.write_bytes(data)
    return path


def link_system_rockyou() -> bool:
    """Symlink system rockyou.txt into wordlists dir. Returns True if successful."""
    ensure_dir()
    if not SYSTEM_ROCKYOU.exists():
        return False
    dest = WORDLIST_DIR / "rockyou.txt"
    if dest.exists():
        return True
    dest.symlink_to(SYSTEM_ROCKYOU)
    return True


def delete_wordlist(name: str):
    path = WORDLIST_DIR / Path(name).name
    if path.parent.resolve() == WORDLIST_DIR.resolve() and path.exists():
        path.unlink()


def get_context_string() -> str:
    """Text injected into password_cracking agent context describing available wordlists."""
    wls = list_wordlists()
    if not wls:
        return ""
    lines = ["Available wordlists (use full path with hashcat -w or john --wordlist):"]
    for wl in wls:
        lines.append(f"  {wl['path']}  ({wl['lines']:,} lines, {_fmt(wl['size'])})")
    return "\n".join(lines)


def _fmt(size: int) -> str:
    for unit, threshold in [("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)]:
        if size >= threshold:
            return f"{size / threshold:.1f} {unit}"
    return f"{size} B"
