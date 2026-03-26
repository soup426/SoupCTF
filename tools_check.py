"""
Tool availability checker — used by the sidebar health panel.
Cached so the check only runs once per process.
"""

import shutil
from functools import lru_cache

TOOL_REGISTRY = [
    # (binary_name, category, install_hint)
    ("strings",    "forensics",  "apt install binutils"),
    ("file",       "forensics",  "apt install file"),
    ("binwalk",    "forensics",  "apt install binwalk"),
    ("exiftool",   "forensics",  "apt install libimage-exiftool-perl"),
    ("steghide",   "forensics",  "apt install steghide"),
    ("stegseek",   "forensics",  "github.com/RickdeJager/stegseek"),
    ("zsteg",      "forensics",  "gem install zsteg"),
    ("foremost",   "forensics",  "apt install foremost"),
    ("tshark",     "network",    "apt install tshark"),
    ("nmap",       "recon",      "apt install nmap"),
    ("gobuster",   "web",        "apt install gobuster"),
    ("ffuf",       "web",        "go install github.com/ffuf/ffuf/v2@latest"),
    ("john",       "passwords",  "apt install john"),
    ("hashcat",    "passwords",  "apt install hashcat"),
    ("hashid",     "passwords",  "pip install hashid"),
    ("xxd",        "forensics",  "apt install xxd"),
    ("volatility3","memory",     "pip install volatility3"),
]


@lru_cache(maxsize=1)
def check_tools() -> list[dict]:
    return [
        {
            "name": t[0],
            "category": t[1],
            "install": t[2],
            "available": bool(shutil.which(t[0])),
        }
        for t in TOOL_REGISTRY
    ]


def tool_summary() -> tuple[int, int]:
    """Returns (available_count, total_count)."""
    tools = check_tools()
    return sum(1 for t in tools if t["available"]), len(tools)
