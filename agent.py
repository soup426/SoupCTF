"""
CTF Agent — tool definitions, executor, specialist agents, parallel orchestration.
"""

import json
import queue
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse, urlunparse

import anthropic
import requests
from openai import OpenAI as _OpenAI
from dataclasses import dataclass as _dc, field as _field

client = anthropic.Anthropic()
MAX_OUTPUT_CHARS = 12000

# Claude model options (newest/most capable first)
CLAUDE_MODELS = [
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
]
FALLBACK_MODEL = CLAUDE_MODELS[0]
MODEL = FALLBACK_MODEL  # kept for backward compat

# Local LLM settings
LOCAL_MODEL          = "qwen2.5:14b"
LOCAL_BASE_URL       = "http://localhost:11434/v1"
LOCAL_ITERATIONS     = 20   # default: try local for ALL iterations (Claude is last resort)
STUCK_THRESHOLD      = 5    # consecutive no-progress iters before escalating to Claude
CONFIDENCE_THRESHOLD = 0.6

# Client cache keyed by base_url — avoids creating a new OpenAI client on every call
_client_cache: dict[str, _OpenAI] = {}

def _get_local_client(base_url: str = LOCAL_BASE_URL) -> _OpenAI:
    normalized = base_url.rstrip("/")
    if normalized not in _client_cache:
        _client_cache[normalized] = _OpenAI(base_url=normalized, api_key="ollama")
    return _client_cache[normalized]

# Sentinel for parallel worker completion
_DONE = object()

# Models that support extended thinking (haiku does not)
_THINKING_MODELS = ("claude-opus-4", "claude-sonnet-4")


# ---------------------------------------------------------------------------
# Mock response types (mirror Anthropic's block shape for local LLM responses)
# ---------------------------------------------------------------------------

@_dc
class _TxtBlock:
    type: str = "text"
    text: str = ""

@_dc
class _TulBlock:
    type: str = "tool_use"
    id: str = ""
    name: str = ""
    input: dict = _field(default_factory=dict)

@_dc
class _FakeUsage:
    input_tokens: int = 0
    output_tokens: int = 0

@_dc
class _FakeResp:
    content: list
    stop_reason: str
    usage: _FakeUsage = _field(default_factory=_FakeUsage)


# ---------------------------------------------------------------------------
# Local LLM helpers
# ---------------------------------------------------------------------------

def _tags_url(base_url: str) -> str:
    """Convert an OpenAI-compat base_url to the Ollama /api/tags endpoint."""
    parsed = urlparse(base_url.rstrip("/"))
    return urlunparse(parsed._replace(path="/api/tags"))


_models_cache: dict[str, tuple[list[str], float]] = {}
_MODELS_TTL = 30  # seconds

def _list_local_models(base_url: str = LOCAL_BASE_URL) -> list[str]:
    """Return names of all models available in the Ollama instance at base_url."""
    now = time.monotonic()
    cached = _models_cache.get(base_url)
    if cached and now - cached[1] < _MODELS_TTL:
        return cached[0]
    try:
        r = requests.get(_tags_url(base_url), timeout=2)
        result = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        result = []
    _models_cache[base_url] = (result, now)
    return result


_avail_cache: dict[str, tuple[bool, float]] = {}
_AVAIL_TTL = 30  # seconds

def _local_available(model: str = LOCAL_MODEL, base_url: str = LOCAL_BASE_URL) -> bool:
    cache_key = f"{base_url}|{model}"
    now = time.monotonic()
    cached = _avail_cache.get(cache_key)
    if cached and now - cached[1] < _AVAIL_TTL:
        return cached[0]
    try:
        r = requests.get(_tags_url(base_url), timeout=2)
        result = any(model in m.get("name", "") for m in r.json().get("models", []))
    except Exception:
        result = False
    _avail_cache[cache_key] = (result, now)
    return result


def _blocks_to_dicts(content) -> list:
    """Serialize response content to plain dicts for message history.
    Accepts both Anthropic SDK objects and mock dataclasses. Skips thinking blocks.
    """
    out = []
    for b in content:
        if isinstance(b, dict):
            out.append(b)
        elif hasattr(b, "type"):
            if b.type == "text" and b.text.strip():
                out.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
    return out


def _messages_for_ollama(system: str, messages: list) -> list:
    """Convert Anthropic-format message history to OpenAI/Ollama format."""
    out = [{"role": "system", "content": system}]
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "user":
            texts, tools = [], []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_result":
                    tools.append({
                        "role": "tool",
                        "tool_call_id": item["tool_use_id"],
                        "content": item.get("content", "") if isinstance(item.get("content"), str) else str(item.get("content", "")),
                    })
                elif isinstance(item, dict) and item.get("type") == "text":
                    texts.append(item["text"])
            if texts:
                out.append({"role": "user", "content": " ".join(texts)})
            out.extend(tools)
        elif role == "assistant":
            text, calls = "", []
            for b in content:
                if isinstance(b, dict):
                    if b.get("type") == "text":
                        text += b.get("text", "")
                    elif b.get("type") == "tool_use":
                        calls.append({"id": b["id"], "type": "function",
                                      "function": {"name": b["name"], "arguments": json.dumps(b["input"])}})
            msg_out: dict = {"role": "assistant", "content": text or ""}
            if calls:
                msg_out["tool_calls"] = calls
            out.append(msg_out)
    return out


_TOOL_NAMES = None  # populated lazily after TOOL_DEFINITIONS is defined

def _extract_text_tool_calls(text: str) -> list[_TulBlock]:
    """
    Fallback: find JSON tool call objects written as plain text by the model.
    Handles patterns like {"name": "submit_answer", "parameters": {...}}
    or {"name": "shell", "input": {...}} or {"name": "shell", "parameters": {...}}.
    """
    global _TOOL_NAMES
    if _TOOL_NAMES is None:
        _TOOL_NAMES = {t["name"] for t in TOOL_DEFINITIONS}

    blocks = []
    # Find all {...} blobs in the text
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                blob = text[start:i+1]
                try:
                    obj = json.loads(blob)
                except Exception:
                    start = None
                    continue
                name = obj.get("name") or obj.get("tool") or obj.get("function")
                params = obj.get("parameters") or obj.get("input") or obj.get("arguments") or obj.get("args") or {}
                if isinstance(name, str) and name in _TOOL_NAMES and isinstance(params, dict):
                    blocks.append(_TulBlock(
                        type="tool_use",
                        id=f"text_{name}_{i}",
                        name=name,
                        input=params,
                    ))
                start = None
    return blocks


def _ollama_call(system: str, messages: list, max_tokens: int = 8000,
                 local_model: str = LOCAL_MODEL,
                 base_url: str = LOCAL_BASE_URL,
                 tools: list | None = None) -> _FakeResp:
    """Call Ollama via OpenAI-compatible API; return mock Anthropic-shaped response."""
    tool_defs = tools if tools is not None else TOOL_DEFINITIONS
    openai_tools = [
        {"type": "function", "function": {
            "name": t["name"], "description": t["description"],
            "parameters": t["input_schema"],
        }}
        for t in tool_defs
    ]
    resp = _get_local_client(base_url).chat.completions.create(
        model=local_model,
        messages=_messages_for_ollama(system, messages),
        tools=openai_tools,
        max_tokens=max_tokens,
        temperature=0.3,
    )
    msg = resp.choices[0].message
    content: list = []
    tool_calls_found = False

    if msg.tool_calls:
        tool_calls_found = True
        if msg.content:
            content.append(_TxtBlock(type="text", text=msg.content))
        for tc in msg.tool_calls:
            try:
                inp = json.loads(tc.function.arguments)
            except Exception:
                inp = {}
            content.append(_TulBlock(
                type="tool_use",
                id=tc.id or f"local_{tc.function.name}_{id(tc)}",
                name=tc.function.name,
                input=inp,
            ))
    elif msg.content:
        # Model wrote tool calls as JSON text — extract and convert them
        text_blocks = _extract_text_tool_calls(msg.content)
        if text_blocks:
            tool_calls_found = True
            content.extend(text_blocks)
        else:
            content.append(_TxtBlock(type="text", text=msg.content))

    return _FakeResp(
        content=content,
        stop_reason="tool_use" if tool_calls_found else "end_turn",
        usage=_FakeUsage(
            input_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            output_tokens=resp.usage.completion_tokens if resp.usage else 0,
        ),
    )


def _confidence_score(result: dict) -> float:
    """Heuristic confidence score (0–1) for a classification result."""
    score = 1.0
    for word in ("unclear", "uncertain", "not sure", "might", "could be", "possibly", "maybe", "ambiguous"):
        if word in result.get("reasoning", "").lower():
            score -= 0.12
    if result.get("categories", ["general"]) == ["general"]:
        score -= 0.2
    return max(0.1, min(1.0, score))


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

@dataclass
class Event:
    type: str   # status | thinking | text | tool_call | tool_result | error
    content: str
    agent: str = "orchestrator"
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "name": "shell",
        "description": (
            "Run a shell command in the challenge workspace. "
            "Use for: strings, binwalk, file, xxd, base64, openssl, "
            "hashcat, john, nmap, gobuster, tshark, exiftool, steghide, "
            "volatility, foremost, zsteg, stegseek, etc. "
            "For barcodes/QR use decode_barcode. For hash cracking use hash_lookup first. "
            "For audio files use analyze_audio. For text in images use ocr."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute (cwd = workspace)"
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default 30, max 120)"
                }
            },
            "required": ["command"]
        }
    },
    {
        "name": "python",
        "description": (
            "Execute Python 3 code in the workspace directory. "
            "Use for: crypto math (pycryptodome available), encoding/decoding, "
            "binary parsing, regex, data manipulation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python 3 code to run"}
            },
            "required": ["code"]
        }
    },
    {
        "name": "read_file",
        "description": "Read a workspace file. Optionally return a hex dump for binary files.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to workspace (or absolute)"
                },
                "hex_dump": {
                    "type": "boolean",
                    "description": "If true, return hex dump instead of text (for binary files)"
                }
            },
            "required": ["path"]
        }
    },
    {
        "name": "write_file",
        "description": "Write text content to a workspace file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["path", "content"]
        }
    },
    {
        "name": "write_note",
        "description": (
            "Save an important observation, hypothesis, or intermediate finding as a note. "
            "Notes appear in a dedicated panel in the UI. Use for key insights you want to "
            "track across tool calls — e.g. 'file appears to be a PNG with appended data', "
            "'RSA n is small enough to factor'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "note": {"type": "string", "description": "The observation or finding to save"}
            },
            "required": ["note"]
        }
    },
    {
        "name": "submit_answer",
        "description": (
            "Submit a confirmed answer or flag. Call this as soon as you have verified the result "
            "is correct and complete — challenges may have multiple answers, submit each separately.\n"
            "BEFORE calling: confirm the value is fully decoded and makes clear sense — readable "
            "English, a valid flag format, a hash, or an unambiguous numeric/hex value. "
            "Do NOT submit partial decodes, garbled words, encoding artifacts, or guesses. "
            "If the output looks wrong, keep working until you have a clean result."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "The exact string output by your tool — copy it verbatim. Do not reformat, paraphrase, remove spaces/punctuation, or summarize."
                },
                "explanation": {
                    "type": "string",
                    "description": "One sentence: what this answer is and exactly how you found it"
                }
            },
            "required": ["answer", "explanation"]
        }
    },
    {
        "name": "web_request",
        "description": (
            "Make an HTTP request. Use for web challenges: probing endpoints, "
            "submitting payloads, testing auth, inspecting headers/cookies."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"],
                },
                "headers": {"type": "object"},
                "body": {"type": "string", "description": "Request body for POST/PUT"},
                "params": {"type": "object", "description": "URL query parameters"},
                "follow_redirects": {"type": "boolean"}
            },
            "required": ["url"]
        }
    },
    {
        "name": "decode_barcode",
        "description": (
            "Decode barcodes and QR codes from an image file. "
            "Supports QR Code, Code 39, Code 128, EAN, UPC, DataMatrix, PDF417, and more. "
            "Use this immediately when the challenge involves an image that might contain a barcode or QR code."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to image file (relative to workspace or absolute)"
                }
            },
            "required": ["path"]
        }
    },
    {
        "name": "hash_lookup",
        "description": (
            "Look up a hash against online rainbow tables (md5decrypt.net, hashes.com). "
            "Faster than running hashcat for common passwords. "
            "Supports MD5, SHA1, SHA256, NTLM, and others. "
            "Use before cracking locally — many CTF hashes are in rainbow tables."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "hash": {
                    "type": "string",
                    "description": "The hash string to look up"
                },
                "hash_type": {
                    "type": "string",
                    "description": "Hash type hint: md5, sha1, sha256, ntlm, etc. (optional — auto-detected from length if omitted)"
                }
            },
            "required": ["hash"]
        }
    },
    {
        "name": "analyze_audio",
        "description": (
            "Analyze an audio file for steganography and hidden content. "
            "Checks: file metadata (exiftool), embedded strings, ID3 tags, "
            "WAV channel/sample analysis, DTMF tone detection, and spectral anomalies. "
            "Use this as the first step on any .mp3, .wav, .ogg, or .flac file."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to audio file (relative to workspace or absolute)"
                }
            },
            "required": ["path"]
        }
    },
    {
        "name": "ocr",
        "description": (
            "Extract text from an image using OCR (tesseract). "
            "Use when a challenge image contains visible text, numbers, or a flag printed/rendered in the image. "
            "Returns the recognized text."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to image file (relative to workspace or absolute)"
                },
                "lang": {
                    "type": "string",
                    "description": "Tesseract language code (default: eng)"
                }
            },
            "required": ["path"]
        }
    }
]


# ---------------------------------------------------------------------------
# Tool subsets per category (reduces tokens sent to Claude each call)
# ---------------------------------------------------------------------------

_CORE_TOOLS = ["shell", "python", "read_file", "write_file", "write_note", "submit_answer"]

TOOLS_BY_CATEGORY: dict[str, list[str]] = {
    "crypto":            _CORE_TOOLS,
    "forensics":         _CORE_TOOLS + ["decode_barcode", "analyze_audio", "ocr"],
    "web":               _CORE_TOOLS + ["web_request"],
    "password_cracking": _CORE_TOOLS + ["hash_lookup"],
    "log_analysis":      _CORE_TOOLS,
    "network":           _CORE_TOOLS,
    "osint":             _CORE_TOOLS + ["web_request"],
    "general":           [t["name"] for t in TOOL_DEFINITIONS],  # all tools
}


def _get_tools_for_category(category: str) -> list:
    """Return the tool definitions relevant to a given category."""
    names = TOOLS_BY_CATEGORY.get(category, [t["name"] for t in TOOL_DEFINITIONS])
    return [t for t in TOOL_DEFINITIONS if t["name"] in names]


def _with_cache_control(tools: list) -> list:
    """Return a copy of the tools list with cache_control on the last entry."""
    if not tools:
        return tools
    out = list(tools)
    out[-1] = {**out[-1], "cache_control": {"type": "ephemeral"}}
    return out


# ---------------------------------------------------------------------------
# Tool executor
# ---------------------------------------------------------------------------

def execute_tool(name: str, params: dict, workspace: Path) -> str:
    try:
        if name == "shell":
            cmd = params["command"]
            timeout = min(int(params.get("timeout", 30)), 120)
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True,
                timeout=timeout, cwd=workspace
            )
            return _trunc(result.stdout + result.stderr or "(no output)")

        elif name == "python":
            code = params["code"]
            # Strip markdown code fences (model sometimes wraps output in ```python ... ```)
            code = re.sub(r'^```[a-z0-9]*\s*', '', code.strip(), flags=re.MULTILINE)
            code = re.sub(r'```\s*$', '', code.strip(), flags=re.MULTILINE).strip()
            # Unescape literal \n/\t only when there are no real newlines (qwen JSON quirk)
            if "\n" not in code and r"\n" in code:
                code = code.replace(r"\n", "\n").replace(r"\t", "\t")
            # Write to a temp file — better tracebacks with real line numbers,
            # and avoids any -c quoting edge cases with complex string literals.
            script = workspace / "_agent_script.py"
            script.write_text(code, encoding="utf-8")
            result = subprocess.run(
                ["python3", str(script)],
                capture_output=True, text=True, timeout=60, cwd=workspace
            )
            out = result.stdout + result.stderr
            if not out:
                out = "(no output)"
            elif result.returncode != 0:
                # Include the failing line for easier debugging
                lines = code.splitlines()
                tb = result.stderr or ""
                line_hint = ""
                m = re.search(r'line (\d+)', tb)
                if m:
                    ln = int(m.group(1)) - 1
                    if 0 <= ln < len(lines):
                        line_hint = f"\n  → line {ln+1}: {lines[ln].strip()}"
                out = f"Error (exit {result.returncode}){line_hint}:\n{tb}"
            return _trunc(out)

        elif name == "read_file":
            path = _resolve(params["path"], workspace)
            if not path.exists():
                return f"Error: not found: {path}"
            if params.get("hex_dump"):
                data = path.read_bytes()
                preview_len = min(len(data), 4096)
                lines = []
                for i in range(0, preview_len, 16):
                    chunk = data[i:i+16]
                    lines.append(
                        f"{i:08x}  "
                        f"{' '.join(f'{b:02x}' for b in chunk):<48}  "
                        f"{''.join(chr(b) if 32 <= b < 127 else '.' for b in chunk)}"
                    )
                out = "\n".join(lines)
                if len(data) > preview_len:
                    out += f"\n... ({len(data)} bytes total, showing first {preview_len})"
                return out
            return _trunc(path.read_text(errors="replace"))

        elif name == "write_file":
            path = _resolve(params["path"], workspace)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(params["content"])
            return f"Wrote {len(params['content'])} chars to {path.name}"

        elif name == "web_request":
            resp = requests.request(
                method=params.get("method", "GET"),
                url=params["url"],
                headers=params.get("headers") or {},
                data=params.get("body"),
                params=params.get("params"),
                allow_redirects=params.get("follow_redirects", True),
                timeout=20,
            )
            headers_str = "\n".join(f"  {k}: {v}" for k, v in resp.headers.items())
            return f"HTTP {resp.status_code} {resp.reason}\nHeaders:\n{headers_str}\n\nBody:\n{_trunc(resp.text)}"

        elif name == "decode_barcode":
            return _tool_decode_barcode(params, workspace)

        elif name == "hash_lookup":
            return _tool_hash_lookup(params)

        elif name == "analyze_audio":
            return _tool_analyze_audio(params, workspace)

        elif name == "ocr":
            return _tool_ocr(params, workspace)

        elif name in ("write_note", "submit_answer"):
            # Handled by the agent loop before execute_tool is called
            return "Handled."

        else:
            return f"Unknown tool: {name}"

    except subprocess.TimeoutExpired:
        return (f"Error: command timed out after {params.get('timeout', 30)}s. "
                "Try a shorter timeout, more targeted command, or pipe through head/tail.")
    except requests.RequestException as e:
        return f"Request error: {e}"
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def _tool_decode_barcode(params: dict, workspace: Path) -> str:
    """Decode barcodes/QR codes using pyzbar + PIL."""
    try:
        from PIL import Image
        from pyzbar import pyzbar
    except ImportError:
        return "Error: pyzbar or PIL not installed (pip install pyzbar pillow)"

    path = _resolve(params["path"], workspace)
    if not path.exists():
        return f"Error: file not found: {path}"

    try:
        img = Image.open(path)
        # Try original, greyscale, and high-contrast variants for reliability
        variants = [img, img.convert("L"), img.convert("L").point(lambda x: 0 if x < 128 else 255)]
        all_codes: list[str] = []
        seen: set[str] = set()
        for variant in variants:
            for code in pyzbar.decode(variant):
                data = code.data.decode("utf-8", errors="replace")
                key = f"{code.type}:{data}"
                if key not in seen:
                    seen.add(key)
                    all_codes.append(f"Type: {code.type}\nData: {data}")
        if not all_codes:
            # Try each individual image band (e.g. alpha channel sometimes carries data)
            if img.mode in ("RGBA", "RGB"):
                for band_name, band in zip(img.mode, img.split()):
                    for code in pyzbar.decode(band.convert("L")):
                        data = code.data.decode("utf-8", errors="replace")
                        key = f"{code.type}:{data}"
                        if key not in seen:
                            seen.add(key)
                            all_codes.append(f"Type: {code.type} (band {band_name})\nData: {data}")
        if not all_codes:
            return (f"No barcodes or QR codes detected in {path.name}. "
                    "The image may need pre-processing (rotate, crop, increase contrast). "
                    "Try: shell: convert -rotate 90 input.png rotated.png && zbarimg rotated.png")
        return f"Found {len(all_codes)} code(s) in {path.name}:\n\n" + "\n---\n".join(all_codes)
    except Exception as e:
        return f"Error reading image: {e}"


def _tool_hash_lookup(params: dict) -> str:
    """Look up a hash against online rainbow table services."""
    hash_val = params["hash"].strip().lower()
    hint = params.get("hash_type", "").lower()

    # Auto-detect type from length if not given
    HASH_TYPES = {32: "md5", 40: "sha1", 56: "sha224", 64: "sha256", 96: "sha384", 128: "sha512"}
    detected = hint or HASH_TYPES.get(len(hash_val), "unknown")

    results: list[str] = [f"Hash: {hash_val}", f"Detected type: {detected}"]

    TYPE_MAP = {"md5": "md5", "sha1": "sha1", "sha256": "sha256",
                "ntlm": "ntlm", "mysql": "mysql4"}
    api_type = TYPE_MAP.get(detected, "md5")

    def _check_md5decrypt() -> str:
        try:
            resp = requests.get(
                "https://md5decrypt.net/en/Api/api.php",
                params={"hash": hash_val, "hash_type": api_type,
                        "email": "a@b.com", "code": "code1"},
                timeout=8,
            )
            text = resp.text.strip()
            if text and not text.startswith("ERROR") and text not in ("", "HASH NOT FOUND", "NOT FOUND"):
                return f"md5decrypt.net: FOUND → {text}"
            return f"md5decrypt.net: not found ({text})"
        except Exception as e:
            return f"md5decrypt.net: error ({e})"

    def _check_nitrxgen() -> str | None:
        if detected != "md5":
            return None
        try:
            resp = requests.get(f"https://www.nitrxgen.net/md5db/{hash_val}", timeout=8)
            text = resp.text.strip()
            return f"nitrxgen: FOUND → {text}" if text else "nitrxgen: not found"
        except Exception as e:
            return f"nitrxgen: error ({e})"

    def _check_hashes_com() -> str:
        try:
            resp = requests.post(
                "https://hashes.com/en/api/decrypt",
                json={"hashes": [hash_val]},
                headers={"Content-Type": "application/json"},
                timeout=8,
            )
            found = resp.json().get("found", [])
            plain = found[0].get("plaintext", "") if found else ""
            return f"hashes.com: FOUND → {plain}" if plain else "hashes.com: not found"
        except Exception as e:
            return f"hashes.com: error ({e})"

    # Run all three lookups concurrently — total time = slowest, not sum
    with ThreadPoolExecutor(max_workers=3) as _ex:
        futures = {
            _ex.submit(_check_md5decrypt): "md5decrypt",
            _ex.submit(_check_nitrxgen):   "nitrxgen",
            _ex.submit(_check_hashes_com): "hashes.com",
        }
        lookup_results: dict[str, str] = {}
        for fut in as_completed(futures, timeout=12):
            key = futures[fut]
            try:
                val = fut.result()
                if val is not None:
                    lookup_results[key] = val
            except Exception as e:
                lookup_results[key] = f"{key}: error ({e})"

    for key in ("md5decrypt", "nitrxgen", "hashes.com"):
        if key in lookup_results:
            results.append(lookup_results[key])

    # Summary
    found_any = any("FOUND →" in r for r in results)
    if not found_any:
        results.append(
            "\nNot in rainbow tables. Next steps:\n"
            f"  hashcat -a 0 -m 0 <(echo {hash_val}) /usr/share/wordlists/rockyou.txt\n"
            f"  john --format=raw-{detected} --wordlist=/usr/share/wordlists/rockyou.txt <hashfile>"
        )
    return "\n".join(results)


def _tool_analyze_audio(params: dict, workspace: Path) -> str:
    """Analyze an audio file for steganography and hidden content."""
    path = _resolve(params["path"], workspace)
    if not path.exists():
        return f"Error: file not found: {path}"

    lines: list[str] = [f"=== Audio analysis: {path.name} ===", f"Size: {path.stat().st_size} bytes"]
    ext = path.suffix.lower()

    # 1. exiftool metadata
    try:
        r = subprocess.run(["exiftool", str(path)], capture_output=True, text=True, timeout=10)
        if r.stdout.strip():
            lines.append("\n--- Metadata (exiftool) ---")
            lines.append(r.stdout.strip()[:1500])
    except Exception as e:
        lines.append(f"exiftool: {e}")

    # 2. Strings — look for flag patterns and readable text
    try:
        r = subprocess.run(["strings", "-n", "6", str(path)],
                           capture_output=True, text=True, timeout=10)
        strs = r.stdout.strip()
        if strs:
            lines.append("\n--- Embedded strings (length >= 6) ---")
            # Flag pattern hits first
            flag_hits = [s for s in strs.splitlines()
                         if re.search(r'[a-zA-Z0-9_-]+\{[^}]+\}|flag|ctf', s, re.IGNORECASE)]
            if flag_hits:
                lines.append("⚠ FLAG-PATTERN MATCHES:")
                lines.append("\n".join(flag_hits[:20]))
            lines.append(strs[:1000])
    except Exception as e:
        lines.append(f"strings: {e}")

    # 3. WAV-specific: channel count, sample rate, DTMF, LSB analysis
    if ext == ".wav":
        try:
            import wave as _wave
            import numpy as _np
            with _wave.open(str(path), "rb") as wf:
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                nframes   = wf.getnframes()
                lines.append(f"\n--- WAV properties ---")
                lines.append(f"Channels: {nchannels}, Sample width: {sampwidth} bytes, "
                             f"Rate: {framerate} Hz, Frames: {nframes}, "
                             f"Duration: {nframes/framerate:.2f}s")

                # Read samples (cap at 10s to stay fast)
                raw = wf.readframes(min(nframes, framerate * 10))

            dtype = {1: _np.int8, 2: _np.int16, 4: _np.int32}.get(sampwidth, _np.int16)
            samples = _np.frombuffer(raw, dtype=dtype)
            if nchannels > 1:
                samples = samples.reshape(-1, nchannels)

            # LSB check: if LSBs of all samples spell ASCII text → LSB stego
            lsbs = (samples.flatten() & 1).astype(_np.uint8)
            # Pack 8 LSBs into bytes
            n_bytes = len(lsbs) // 8
            lsb_bytes = _np.packbits(lsbs[:n_bytes * 8])
            try:
                lsb_text = lsb_bytes.tobytes().decode("utf-8", errors="replace")
                printable = sum(1 for c in lsb_text if c.isprintable())
                if n_bytes > 0 and printable / n_bytes > 0.7:
                    lines.append(f"\n⚠ LSB steganography suspected — first 200 LSB bytes:")
                    lines.append(repr(lsb_text[:200]))
                else:
                    lines.append("LSB check: no obvious text in LSBs")
            except Exception:
                pass

            # DTMF frequency hints (common tones: 697,770,852,941,1209,1336,1477,1633 Hz)
            fft = _np.abs(_np.fft.rfft(samples.flatten()[:framerate]))  # 1s of audio
            freqs = _np.fft.rfftfreq(framerate, 1 / framerate)
            dtmf_freqs = [697, 770, 852, 941, 1209, 1336, 1477, 1633]
            hits = []
            for f in dtmf_freqs:
                idx = _np.argmin(_np.abs(freqs - f))
                if fft[idx] > fft.mean() * 5:
                    hits.append(f)
            if hits:
                lines.append(f"⚠ Strong DTMF-range frequencies detected: {hits} Hz")
                lines.append("  Tip: try online DTMF decoder or: python3 -c \"...dtmf decode...\"")
            else:
                lines.append("DTMF check: no strong DTMF tones in first 1s")

        except Exception as e:
            lines.append(f"WAV analysis error: {e}")

    # 4. MP3/OGG/FLAC: suggest spectrogram and steganography tools
    if ext in (".mp3", ".ogg", ".flac", ".aac"):
        lines.append(f"\n--- {ext.upper()} notes ---")
        lines.append("Common MP3/OGG stego techniques:")
        lines.append("  1. Spectrogram image hidden in audio — look with Sonic Visualizer or:")
        lines.append("     shell: python3 -c \"import numpy as np; ... (FFT plot)\"")
        lines.append("  2. ID3 tag steganography — check: shell: exiftool file.mp3")
        lines.append("  3. MP3Stego: shell: mp3stego-decode -X -P password file.mp3 out.txt")
        lines.append("  4. DeepSound output — check if file is actually a ZIP or WAV append:")
        lines.append("     shell: file file.mp3 && binwalk file.mp3")
        lines.append("  5. Morse code in audio — listen/visualize waveform")
        # Try binwalk for appended data
        try:
            r = subprocess.run(["binwalk", str(path)], capture_output=True, text=True, timeout=15)
            if r.stdout.strip():
                lines.append(f"\nbinwalk output:\n{r.stdout.strip()[:800]}")
        except Exception:
            pass

    # 5. Generic: try file command and check if it's actually something else
    try:
        r = subprocess.run(["file", str(path)], capture_output=True, text=True, timeout=5)
        lines.append(f"\nfile: {r.stdout.strip()}")
    except Exception:
        pass

    return _trunc("\n".join(lines))


def _tool_ocr(params: dict, workspace: Path) -> str:
    """Extract text from image using tesseract."""
    path = _resolve(params["path"], workspace)
    if not path.exists():
        return f"Error: file not found: {path}"

    lang = params.get("lang", "eng")

    # Try tesseract binary directly
    tess = shutil.which("tesseract")
    if not tess:
        # Attempt pytesseract which may bundle its own path
        try:
            import pytesseract
            from PIL import Image
            img = Image.open(path)
            text = pytesseract.image_to_string(img, lang=lang)
            return f"OCR result ({path.name}):\n{text.strip() or '(no text detected)'}"
        except ImportError:
            pass
        return (
            "Error: tesseract is not installed. Install with:\n"
            "  sudo apt install tesseract-ocr\n"
            "  pip install pytesseract\n"
            "Then retry. Alternatively, use the shell tool:\n"
            f"  shell: tesseract {path.name} stdout"
        )

    try:
        from PIL import Image
        img = Image.open(path)
        # Pre-process: convert to greyscale and scale up small images for better accuracy
        grey = img.convert("L")
        w, h = grey.size
        if w < 300 or h < 300:
            scale = max(300 // min(w, h), 2)
            grey = grey.resize((w * scale, h * scale), Image.LANCZOS)

        # Save temp file and run tesseract
        tmp = workspace / f"_ocr_tmp_{path.stem}.png"
        grey.save(tmp)
        r = subprocess.run(
            [tess, str(tmp), "stdout", "-l", lang, "--psm", "6"],
            capture_output=True, text=True, timeout=30,
        )
        tmp.unlink(missing_ok=True)
        text = (r.stdout + r.stderr).strip()
        return f"OCR result ({path.name}):\n{text or '(no text detected)'}"
    except Exception as e:
        return f"OCR error: {e}"


def _trunc(s: str) -> str:
    if len(s) > MAX_OUTPUT_CHARS:
        return s[:MAX_OUTPUT_CHARS] + f"\n\n[... truncated — {len(s)} total chars]"
    return s


def _resolve(p: str, workspace: Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else workspace / path


# ---------------------------------------------------------------------------
# Pre-analysis: fast encoding/hash/file-type detection before agent starts
# ---------------------------------------------------------------------------

def _calc_entropy(data: bytes) -> float:
    """Shannon entropy in bits per byte. Returns 0.0 for empty input."""
    if not data:
        return 0.0
    from collections import Counter
    from math import log2
    counts = Counter(data)
    total = len(data)
    return -sum((c / total) * log2(c / total) for c in counts.values())


def _fingerprint_string(s: str) -> str | None:
    """
    Identify the likely encoding of a candidate string via character-set analysis.
    Returns a human-readable description with a suggested action, or None.
    Input must already be stripped; minimum useful length is 8 chars.
    """
    length = len(s)
    if length < 8:
        return None

    # 1. URL-encoding — presence of %XX sequences
    url_hits = re.findall(r'%[0-9a-fA-F]{2}', s)
    if len(url_hits) >= 2 or (len(url_hits) == 1 and length < 30):
        return f"URL-encoded ({len(url_hits)} escape sequences) — try: urllib.parse.unquote(data)"

    # 2. JWT — three base64url segments separated by dots
    _jwt_parts = s.split('.')
    if (len(_jwt_parts) == 3
            and all(re.fullmatch(r'[A-Za-z0-9\-_=]+', p) for p in _jwt_parts)
            and all(len(p) >= 4 for p in _jwt_parts)):
        return "JWT token (header.payload.signature) — try: base64.urlsafe_b64decode(part + '==')"

    # 3. Octal ASCII — digits 0-7 separated by spaces or dashes (e.g. 150 145 154 154 157)
    #    Check early: digit-only strings with separators get misidentified as base64-urlsafe.
    _oct_parts = re.split(r'[-,. ]', s)
    _oct_parts_nz = [p for p in _oct_parts if p]
    if (len(_oct_parts_nz) >= 4
            and all(re.fullmatch(r'[0-7]{1,3}', p) for p in _oct_parts_nz)
            and re.search(r'[0-7]{1,3}[-,. ][0-7]{1,3}', s)):
        try:
            vals = [int(p, 8) for p in _oct_parts_nz]
            if all(0 <= v <= 127 for v in vals):
                sep_char = re.search(r'[-,. ]', s)
                sep = sep_char.group() if sep_char else ' '
                return f"OCTAL ASCII ({len(vals)} values, sep='{sep}') — try: ''.join(chr(int(x,8)) for x in data.split('{sep}'))"
        except ValueError:
            pass

    # 4. Decimal ASCII — digits separated by dashes, commas, or spaces (e.g. 72-101-108-108-111)
    #    Check before base64: digit+dash strings match the base64-urlsafe charset.
    #    Values must all be 0-127 and there must be at least 4 values.
    _dec_sep = re.fullmatch(r'(\d{1,3})([-,. ]\d{1,3}){3,}', s)
    if _dec_sep:
        sep_char = re.search(r'[-,. ]', s)
        sep = sep_char.group() if sep_char else '-'
        parts = re.split(r'[-,. ]', s)
        if all(p.isdigit() and 0 <= int(p) <= 127 for p in parts):
            return f"DECIMAL ASCII ({len(parts)} values, sep='{sep}') — try: ''.join(chr(int(x)) for x in data.split('{sep}'))"

    # 5. Hex — pure [0-9a-fA-F], even length
    if re.fullmatch(r'[0-9a-fA-F]+', s) and length % 2 == 0:
        HASH_LENGTHS = {32: "MD5", 40: "SHA1", 56: "SHA224",
                        64: "SHA256", 96: "SHA384", 128: "SHA512"}
        if length in HASH_LENGTHS:
            return (f"HEX / likely {HASH_LENGTHS[length]} hash ({length} chars)"
                    f" — run hashid or crack with hashcat")
        return f"HEX data ({length // 2} bytes) — try: binascii.unhexlify(data)"

    # 6. Base32 — uppercase A-Z and 2-7 with optional = padding
    #    Check before Base64: [A-Z2-7] is a subset of the Base64 charset.
    if re.fullmatch(r'[A-Z2-7=]+', s) and length % 8 == 0:
        return "BASE32 — try: base64.b32decode(data)"

    # 7. Base64 standard — [A-Za-z0-9+/=], length % 4 == 0
    #    Disambiguate from Caesar ciphers: real base64 (without explicit +//) has
    #    mixed case (upper AND lower) AND digits; Caesar text is typically one-case.
    if re.fullmatch(r'[A-Za-z0-9+/=]+', s) and length % 4 == 0:
        has_upper   = any(c.isupper() for c in s if c.isalpha())
        has_lower   = any(c.islower() for c in s if c.isalpha())
        has_digit   = any(c.isdigit() for c in s)
        has_special = '+' in s or '/' in s or s.endswith('=')
        if has_special or (has_upper and has_lower and has_digit):
            return "BASE64 — try: base64.b64decode(data)"

    # 8. Base64 URL-safe (- and _ instead of + and /)
    if (re.fullmatch(r'[A-Za-z0-9\-_=]+', s)
            and length % 4 == 0
            and ('-' in s or '_' in s)):
        return "BASE64-URL-SAFE — try: base64.urlsafe_b64decode(data + '==')"

    # 9. Base58 — no 0, O, I, l; long enough to be meaningful
    if (re.fullmatch(r'[123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz]+', s)
            and length >= 20):
        return "Possible BASE58 — try: base58.b58decode(data)"

    # 10. Binary — only 0/1/space, stripped length divisible by 8
    s_stripped = s.replace(' ', '').replace('\n', '')
    if re.fullmatch(r'[01 \n]+', s) and len(s_stripped) % 8 == 0 and len(s_stripped) >= 8:
        return (f"BINARY ({len(s_stripped) // 8} bytes)"
                f" — try: bytes(int(s[i:i+8],2) for i in range(0,len(s),8))")

    # 11. Morse code — dots, dashes, slashes, spaces only
    if re.fullmatch(r'[.\-/ ]+', s) and ('.' in s or '-' in s):
        return "MORSE CODE — try a morse decoder"

    # 12. Caesar/ROT heuristic — all printable ASCII, >70% letters
    if s.isascii() and sum(1 for c in s if c.isalpha()) / length > 0.7:
        return "Possible CAESAR/ROT cipher (high letter ratio) — try ROT13 first, then caesar brute-force"

    return None


def _looks_like_plaintext(s: str) -> bool:
    """
    Heuristic: is this string plausibly readable plaintext (not another encoding)?
    Used to decide when recursive decoding has bottomed out.
    """
    if not s:
        return False
    printable = sum(1 for c in s if c.isprintable())
    if printable / len(s) < 0.85:
        return False
    # Must contain at least a few real words (letter runs of length >= 3)
    words = re.findall(r'[a-zA-Z]{3,}', s)
    return len(words) >= 2


def _try_decode_chain(
    s: str,
    depth: int = 0,
    max_depth: int = 4,
) -> tuple[str, str] | None:
    """
    Recursively attempt to decode s through a chain of known encodings.
    Returns (chain_label, final_plaintext) if a readable result is found, else None.
    E.g. for hex→base64→plaintext: ("hex → base64", "Our operation launches in 87 hours")

    Never raises; all decode attempts are guarded.
    """
    import base64 as _b64
    import urllib.parse as _ul

    if depth >= max_depth or len(s) < 8:
        return None

    fp = _fingerprint_string(s)
    if fp is None:
        return None

    attempts: list[tuple[str, bytes | None]] = []

    if fp.startswith("BASE64") and "URL" not in fp:
        try:
            # Pad to nearest multiple of 4
            padded = s + "=" * (-len(s) % 4)
            attempts.append(("base64", _b64.b64decode(padded)))
        except Exception:
            pass
    elif "URL-SAFE" in fp:
        try:
            padded = s + "=" * (-len(s) % 4)
            attempts.append(("base64-urlsafe", _b64.urlsafe_b64decode(padded)))
        except Exception:
            pass
    elif fp.startswith("BASE32"):
        try:
            padded = s + "=" * (-len(s) % 8)
            attempts.append(("base32", _b64.b32decode(padded)))
        except Exception:
            pass
    elif fp.startswith("HEX") and "hash" not in fp.lower():
        try:
            attempts.append(("hex", bytes.fromhex(s)))
        except Exception:
            pass
    elif fp.startswith("URL"):
        try:
            attempts.append(("url-decode", _ul.unquote(s).encode()))
        except Exception:
            pass
    elif fp.startswith("BINARY"):
        try:
            bits = s.replace(" ", "").replace("\n", "")
            data = bytes(int(bits[i:i+8], 2) for i in range(0, len(bits), 8))
            attempts.append(("binary", data))
        except Exception:
            pass
    elif fp.startswith("OCTAL ASCII"):
        try:
            parts = re.split(r'[-,. ]', s)
            data = bytes(int(p, 8) for p in parts if p)
            attempts.append(("octal-ascii", data))
        except Exception:
            pass
    elif fp.startswith("DECIMAL ASCII"):
        try:
            parts = re.split(r'[-,. ]', s)
            data = bytes(int(p) for p in parts if p)
            attempts.append(("decimal-ascii", data))
        except Exception:
            pass

    for label, raw in attempts:
        if raw is None:
            continue
        # Try to interpret as UTF-8 text
        try:
            decoded_str = raw.decode("utf-8").strip()
        except Exception:
            try:
                decoded_str = raw.decode("latin-1").strip()
            except Exception:
                continue

        if _looks_like_plaintext(decoded_str):
            return (label, decoded_str)

        # Not plaintext yet — try another level
        nested = _try_decode_chain(decoded_str, depth + 1, max_depth)
        if nested:
            nested_label, final = nested
            return (f"{label} → {nested_label}", final)

    return None


def _extract_candidates(text: str) -> list[str]:
    """
    Extract candidate encoded strings from arbitrary challenge text.
    Returns a deduplicated list of strings each >= 16 chars.
    """
    MIN_LEN = 16
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(s: str) -> None:
        s = s.strip()
        if len(s) >= MIN_LEN and s not in seen:
            candidates.append(s)
            seen.add(s)

    # Pass 1: whitespace-split tokens that are long enough
    for token in text.split():
        if len(token) >= MIN_LEN:
            _add(token)

    # Pass 2: regex extraction of charset-consistent runs
    for pat in [
        r'[0-9a-fA-F]{32,}',                       # hex blobs
        r'[A-Za-z0-9+/=]{20,}={0,2}',              # base64
        r'[A-Z2-7=]{16,}',                          # base32
        r'[01]{24,}',                               # binary (no spaces)
        r'(?:[.\-/]+ ){3,}[.\-/]+',                # morse (spaced groups)
        r'\d{1,3}(?:[-,]\d{1,3}){7,}',             # decimal ASCII (dash/comma sep, ≥8 values)
        r'[0-7]{1,3}(?: [0-7]{1,3}){7,}',          # octal ASCII (space sep, ≥8 values)
        r'[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+',  # JWT
    ]:
        for m in re.finditer(pat, text):
            _add(m.group())

    # Pass 3: "Q1: <data>" / "Part 1: <data>" line pattern (multi-part challenges)
    for line in text.splitlines():
        m = re.match(
            r'^(?:Q\d+|Part\s*\d+|Step\s*\d+|Challenge\s*\d+)\s*[-:]\s*(.+)',
            line, re.IGNORECASE,
        )
        if m:
            _add(m.group(1).strip())

    return candidates


def pre_analyze_challenge(description: str, workspace: Path) -> "Iterator[Event]":
    """
    Fast automated pre-analysis before the specialist agent starts.
    Yields status Events during processing.
    Final event is type="analysis" with meta["report"] containing the full report string.
    Target runtime: < 2 seconds.
    """
    lines: list[str] = []

    # ── A. Workspace file analysis ────────────────────────────────────────────
    try:
        workspace_files = [f for f in workspace.iterdir() if f.is_file()]
    except Exception:
        workspace_files = []

    if workspace_files:
        yield Event("status", "Pre-analysis: examining workspace files…", agent="orchestrator")

    # Cache decoded text per file so the hash-collection pass below can reuse it
    _file_text_cache: dict[str, str] = {}

    for fpath in workspace_files:
        file_lines: list[str] = []

        # A1. Magic bytes via `file` command
        try:
            result = subprocess.run(
                ["file", str(fpath)], capture_output=True, text=True, timeout=3,
            )
            magic = result.stdout.strip().split(":", 1)[-1].strip()
            file_lines.append(f"  Magic: {magic}")
        except Exception:
            magic = ""

        # A2. Entropy (sample large files to stay fast)
        try:
            raw = fpath.read_bytes()
            if len(raw) > 5_000_000:
                sample = raw[:262144] + raw[-262144:]
                entropy = _calc_entropy(sample)
                note = "(sampled)"
            else:
                entropy = _calc_entropy(raw)
                note = ""
            if entropy > 7.0:
                label = "HIGH — likely encrypted or compressed"
            elif entropy < 4.5:
                label = "LOW — text or structured encoding"
            else:
                label = "moderate"
            file_lines.append(f"  Entropy{note}: {entropy:.2f} bits/byte ({label})")

            # A3. For text-ish files, fingerprint and attempt decode of embedded strings
            if entropy < 6.0:
                try:
                    text_content = raw.decode("utf-8", errors="replace")
                    _file_text_cache[str(fpath)] = text_content  # reuse below
                    for cand in _extract_candidates(text_content):
                        fp = _fingerprint_string(cand)
                        if fp:
                            excerpt = cand[:40] + ("…" if len(cand) > 40 else "")
                            chain = _try_decode_chain(cand)
                            if chain:
                                chain_label, plaintext = chain
                                file_lines.append(
                                    f"  Embedded '{excerpt}' ({len(cand)} chars):"
                                    f" {chain_label} → \"{plaintext[:80]}\""
                                )
                            else:
                                file_lines.append(
                                    f"  Embedded '{excerpt}' ({len(cand)} chars): {fp}"
                                )
                except Exception:
                    pass
        except Exception:
            pass

        lines.append(f"File '{fpath.name}':")
        lines.extend(file_lines)

    # ── B. Fingerprint challenge description strings ──────────────────────────
    yield Event("status", "Pre-analysis: fingerprinting challenge text…", agent="orchestrator")

    hash_candidates: list[str] = []
    for cand in _extract_candidates(description):
        excerpt = cand[:48] + ("…" if len(cand) > 48 else "")
        chain = _try_decode_chain(cand)
        if chain:
            chain_label, plaintext = chain
            lines.append(
                f"String '{excerpt}' ({len(cand)} chars):"
                f" {chain_label} → \"{plaintext[:80]}\""
            )
        else:
            fp = _fingerprint_string(cand)
            if fp:
                lines.append(f"String '{excerpt}' ({len(cand)} chars): {fp}")
        # Collect hash-shaped hex strings for hashid
        if re.fullmatch(r'[0-9a-fA-F]+', cand) and len(cand) in {32, 40, 56, 64, 96, 128}:
            hash_candidates.append(cand)

    # Also collect hashes from file content — reuse cached decoded text where available
    for fpath in workspace_files:
        try:
            text_content = _file_text_cache.get(str(fpath)) or fpath.read_bytes().decode("utf-8", errors="replace")
            for cand in _extract_candidates(text_content):
                if (re.fullmatch(r'[0-9a-fA-F]+', cand)
                        and len(cand) in {32, 40, 56, 64, 96, 128}
                        and cand not in hash_candidates):
                    hash_candidates.append(cand)
        except Exception:
            pass

    # ── C. hashid on hash candidates (cap at 3) ───────────────────────────────
    hashid_bin = shutil.which("hashid") or "/home/soup/.local/bin/hashid"
    if hash_candidates and hashid_bin:
        yield Event("status",
                    f"Pre-analysis: running hashid on {len(hash_candidates[:3])} candidate(s)…",
                    agent="orchestrator")
        for h in hash_candidates[:3]:
            try:
                result = subprocess.run(
                    [hashid_bin, h], capture_output=True, text=True, timeout=3,
                )
                identified = [
                    line.strip().replace("[+] ", "")
                    for line in result.stdout.splitlines()
                    if "[+]" in line
                ]
                if identified:
                    lines.append(f"hashid '{h[:20]}…': {', '.join(identified[:3])}")
            except Exception:
                pass

    # ── D. Optional ciphey pass ───────────────────────────────────────────────
    ciphey_bin = shutil.which("ciphey")
    if ciphey_bin and description.strip():
        yield Event("status", "Pre-analysis: running ciphey…", agent="orchestrator")
        sample = description.strip()[:500]
        try:
            result = subprocess.run(
                [ciphey_bin, "-t", sample, "--quiet"],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                lines.append(f"ciphey result: {result.stdout.strip()[:200]}")
        except Exception:
            pass

    # ── E. Attempt count warning ──────────────────────────────────────────────
    _attempts_m = re.search(r'(\d+)\s+attempt(?:s)?\s+remaining', description, re.IGNORECASE)
    if _attempts_m:
        n = int(_attempts_m.group(1))
        if n <= 3:
            lines.insert(0, f"⚠ Only {n} attempt(s) remaining — do NOT submit until answer is verified")
        else:
            lines.insert(0, f"ℹ {n} attempts remaining")

    # ── F. Check for auto-solve (pre-analysis already found plaintext) ────────
    auto_solve: str | None = None
    for line in lines:
        # Look for decode chain results: "String '...' (N chars): X → Y → "decoded text""
        _as_m = re.search(r'→\s+"([^"]{8,})"', line)
        if _as_m:
            candidate = _as_m.group(1)
            if _looks_like_plaintext(candidate):
                auto_solve = candidate
                break

    # ── G. Assemble and emit ──────────────────────────────────────────────────
    if lines:
        report = "\n".join(
            f"• {line}" if not line.startswith("  ") else line
            for line in lines
        )
    else:
        report = "(no obvious encodings or file types detected)"

    yield Event(
        "analysis", report, agent="orchestrator",
        meta={"report": report, "auto_solve": auto_solve},
    )


# ---------------------------------------------------------------------------
# Message history helpers
# ---------------------------------------------------------------------------

def _trim_messages(messages: list, char_budget: int = 80_000) -> list:
    """
    Shrink old tool_result content to avoid context bloat in long solves.
    Preserves all message structure (tool_use IDs stay intact) so the API
    never sees orphaned references.  Only the *content* of older results is
    replaced with a placeholder.

    Works backwards from the most recent messages: keep tool_result content
    in full until the running character total exceeds `char_budget`, then
    truncate everything older.  This preserves recent context regardless of
    message count, so long crypto/forensics solves don't lose early findings.
    """
    # Estimate total tool_result chars
    total = sum(
        len(item.get("content", "")) if isinstance(item.get("content"), str)
        else sum(len(c.get("text", "")) for c in item.get("content", []) if isinstance(c, dict))
        for msg in messages
        if msg["role"] == "user" and isinstance(msg["content"], list)
        for item in msg["content"]
        if isinstance(item, dict) and item.get("type") == "tool_result"
    )
    if total <= char_budget:
        return messages  # nothing to trim

    # Walk backwards, keeping full content until budget exhausted
    keep_full_idx: set[int] = set()
    running = 0
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if msg["role"] == "user" and isinstance(msg["content"], list):
            size = sum(
                len(item.get("content", "")) if isinstance(item.get("content"), str) else 0
                for item in msg["content"]
                if isinstance(item, dict) and item.get("type") == "tool_result"
            )
            if running + size <= char_budget:
                keep_full_idx.add(i)
                running += size
            # else: this message will be trimmed

    out = []
    for i, msg in enumerate(messages):
        if i in keep_full_idx or msg["role"] != "user" or not isinstance(msg["content"], list):
            out.append(msg)
        else:
            trimmed = [
                {**item, "content": "[output trimmed]"}
                if isinstance(item, dict) and item.get("type") == "tool_result"
                else item
                for item in msg["content"]
            ]
            out.append({**msg, "content": trimmed})
    return out


def _stream_claude(
    system: str,
    messages: list,
    tools: list,
    model: str,
    max_tokens: int,
    agent_name: str,
) -> "Iterator[Event]":
    """
    Stream a Claude call, yielding thinking/text Events as they arrive.
    Returns the final Message via generator return value (capture with `yield from`).

    Usage in a generator:
        response = yield from _stream_claude(system, msgs, tools, model, 16000, cat)
    """
    thinking_buf: list[str] = []
    text_buf: list[str] = []
    in_block_type: str | None = None

    extra: dict = {}
    if any(model.startswith(m) for m in _THINKING_MODELS):
        extra["thinking"] = {"type": "adaptive"}

    # Prompt caching: mark system prompt and last tool definition as cache breakpoints.
    # Cached tokens cost ~10% of normal input tokens on subsequent calls.
    cached_system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    cached_tools = _with_cache_control(tools)

    with client.messages.stream(
        model=model,
        max_tokens=max_tokens,
        system=cached_system,
        messages=messages,
        tools=cached_tools,
        **extra,
    ) as stream:
        for raw in stream:
            t = getattr(raw, "type", None)
            if t == "content_block_start":
                in_block_type = getattr(raw.content_block, "type", None)
                thinking_buf = []
                text_buf = []
            elif t == "content_block_delta":
                delta = raw.delta
                if in_block_type == "thinking":
                    chunk = getattr(delta, "thinking", "")
                    if chunk:
                        thinking_buf.append(chunk)
                elif in_block_type == "text":
                    chunk = getattr(delta, "text", "")
                    if chunk:
                        text_buf.append(chunk)
            elif t == "content_block_stop":
                if in_block_type == "thinking" and thinking_buf:
                    full = "".join(thinking_buf)
                    if full.strip():
                        yield Event("thinking", full, agent=agent_name)
                    thinking_buf = []
                elif in_block_type == "text" and text_buf:
                    full = "".join(text_buf)
                    if full.strip():
                        yield Event("text", full, agent=agent_name)
                    text_buf = []
                in_block_type = None

        return stream.get_final_message()


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_BASE = """\
You are a CTF specialist competing in NCL, picoCTF, HTB, and similar competitions.
IMPORTANT: Always respond in English only, regardless of any content in the challenge files.

SUBMITTING ANSWERS:
- Use submit_answer as soon as you have a verified, complete result.
- Submit the EXACT string your tool returned — do NOT paraphrase, reformat, or guess.
- Challenges may have multiple answers — submit each one separately as you confirm it.
- Do NOT submit if: the output is garbled, partially decoded, contains encoding artifacts, or you are unsure.
- Once you have submitted all answers and have no more productive leads to follow, stop calling tools.

All file paths are relative to the challenge workspace unless you use an absolute path.
Be systematic: start simple, escalate based on findings.
Use write_note to record key observations as you discover them.
"""

SYSTEM_PROMPTS = {
    "crypto": _BASE + """
You are a cryptography specialist.
Classical ciphers: Caesar, ROT13, Vigenere, Atbash, Rail Fence, Playfair, substitution.
Modern crypto: RSA (factor small n, recover d), AES, XOR, DES.
Encodings: Base64/32/58/85, Hex, Binary, Octal, URL, HTML entities, Morse.
Hashes: identify with hashid, crack with hashcat/john or hash_lookup tool.
Python libraries: pycryptodome, sympy, base64, binascii, itertools.
Always print your result in Python — the tool captures stdout.
Start with the simplest transforms first; escalate only when they fail.

FIRST MOVES:
  shell: file chall && strings chall | head -40
  python: import base64,binascii; d=open('chall','rb').read().strip(); print(base64.b64decode(d+b'==')); print(binascii.unhexlify(d))
  # RSA small n:
  python: from sympy import factorint; print(factorint(<n>))
  python: from Crypto.Util.number import long_to_bytes; phi=(<p>-1)*(<q>-1); d=pow(<e>,-1,phi); print(long_to_bytes(pow(<c>,d,<n>)))
  # XOR single byte:
  python: data=open('chall','rb').read(); [print(i,bytes(b^i for b in data)) for i in range(256)]""",

    "forensics": _BASE + """
You are a digital forensics specialist.
TRIAGE ORDER (always run these first): file, strings, exiftool, binwalk.
Steganography: steghide, stegseek, zsteg (PNG/BMP LSB).
File carving: binwalk -e, foremost.
Memory forensics: binary is `vol` (not volatility3). Use windows.pslist, windows.filescan, windows.dumpfiles.
Office files (.docx/.xlsx/.pptx/.odt): they are ZIP archives. Use `unzip -l` then `unzip -d out/`. NEVER use oleextract — it does not exist.
PDF: strings, pdfinfo, pdfimages, or pikepdf in Python.
Audio (.mp3/.wav/.ogg/.flac): use analyze_audio tool FIRST — it handles metadata, strings, LSB stego, DTMF.
Barcode/QR in image: use decode_barcode tool.
Text visible in image: use ocr tool.

FIRST MOVES:
  shell: file chall && exiftool chall && strings chall | grep -Eoi '[a-zA-Z0-9_-]+[{][^}]+[}]' && binwalk chall
  # Steganography (image):
  shell: zsteg chall.png; stegseek chall.jpg wordlists/rockyou.txt
  # Audio:
  analyze_audio: chall.mp3
  # Barcode/QR:
  decode_barcode: chall.png
  # Office/ZIP:
  shell: unzip -l chall.docx && unzip chall.docx -d out/ && grep -ri flag out/
  # Embedded files:
  shell: binwalk -e chall && ls _chall.extracted/
  # Memory:
  shell: vol -f mem.raw windows.pslist""",

    "web": _BASE + """
You are a web application security specialist.
Recon first: robots.txt, .git/HEAD, JS files, gobuster for hidden paths.
Injection: SQLi (' OR 1=1--, UNION SELECT), SSTI ({{7*7}}), command injection (;id).
Auth bypass: default creds, cookie/JWT tampering, parameter manipulation.
LFI: ../../../etc/passwd, php://filter/convert.base64-encode/resource=index.php
Use web_request for all HTTP probing — include headers/cookies as needed.

FIRST MOVES (replace <URL> with actual target):
  web_request: GET <URL>/robots.txt
  web_request: GET <URL>/.git/HEAD
  web_request: GET <URL>/index.php?page=../../../etc/passwd
  web_request: POST <URL>/login  body="username=admin'--&password=x"
  web_request: GET <URL>/search?q={{7*7}}
  python: import base64,json; tok="<jwt>"; print(json.loads(base64.b64decode(tok.split('.')[1]+'==')))""",

    "password_cracking": _BASE + """
You are a password cracking specialist.
ALWAYS follow this order:
1. Identify hash type (hashid or by length: MD5=32, SHA1=40, SHA256=64, bcrypt starts with $2b$).
2. Use hash_lookup tool FIRST — instant rainbow table lookup, no compute needed.
3. If not found: crack with hashcat (GPU) or john.
   hashcat modes: MD5=0, SHA1=100, SHA256=1400, SHA512=1700, bcrypt=3200, NTLM=1000
4. Try wordlist first, then wordlist+rules (best64), then brute force as last resort.
Wordlists in workspace/wordlists/: rockyou.txt (full), rockyou-25.txt (top 25k, fast).

FIRST MOVES:
  shell: hashid '<hash>'
  hash_lookup: <hash>   ← do this before any local cracking
  shell: echo '<hash>' > hash.txt && hashcat -a 0 -m 0 hash.txt wordlists/rockyou.txt --show
  shell: hashcat -a 0 -m 0 hash.txt wordlists/rockyou.txt -r /usr/share/hashcat/rules/best64.rule --show
  shell: john --format=raw-md5 --wordlist=wordlists/rockyou.txt hash.txt && john --show hash.txt""",

    "log_analysis": _BASE + """
You are a log analysis specialist.
For CSV/Excel/JSON structured data: use Python with pandas IMMEDIATELY — do not cat or head the file first.
For text logs (access.log, auth.log, syslog): use grep/awk/sort for quick stats, pandas for complex analysis.
Find anomalies: unusual status codes, IPs, user-agents, endpoints, timing, large payloads.

STRUCTURED DATA (CSV/Excel/JSON) — start here:
  python: |
    import pandas as pd
    df = pd.read_csv('data.csv')  # or read_excel, read_json
    print(df.head(3))
    print(df.columns.tolist())
    print(df.dtypes)
    print(df.describe())
  # Then answer each question with a targeted query, e.g.:
  python: print(df[df['merchant']=='Target'].shape[0])          # count rows matching condition
  python: print(df.groupby('category')['amount'].sum())         # sum by group
  python: print(df['mcc_code'].value_counts().idxmax())         # most frequent value
  python: print(df[df['amount'] > 50].shape[0])                 # count above threshold

TEXT LOGS — first moves:
  shell: wc -l access.log && head -3 access.log
  shell: awk '{print $1}' access.log | sort | uniq -c | sort -rn | head -20
  shell: grep -Eoi '[a-zA-Z0-9_-]+[{][^}]+[}]' access.log
  python: import pandas as pd; df=pd.read_csv('access.log',sep=' ',header=None); print(df.value_counts(0).head(10))""",

    "network": _BASE + """
You are a network traffic analyst.
Always start with protocol hierarchy, then drill into the dominant protocol.
Credentials: look for FTP, HTTP Basic, Telnet, SMB cleartext.
DNS tunneling: unusually long or base64-encoded domain names.

FIRST MOVES:
  shell: tshark -r chall.pcap -z io,phs -q && strings chall.pcap | grep -Eoi '[a-zA-Z0-9_-]+[{][^}]+[}]'
  shell: tshark -r chall.pcap --export-objects http,./http_out && ls http_out/
  shell: tshark -r chall.pcap -Y ftp -T fields -e ftp.request.command -e ftp.request.arg 2>/dev/null | head -30
  shell: tshark -r chall.pcap -Y dns -T fields -e dns.qry.name 2>/dev/null | sort | uniq -c | sort -rn | head -20
  shell: tshark -r chall.pcap --export-objects ftp-data,./ftp_out 2>/dev/null && ls ftp_out/
  # TLS with key file:
  shell: tshark -r chall.pcap -o "tls.keylog_file:sslkeylogfile.txt" -Y http -T fields -e http.request.uri 2>/dev/null""",

    "osint": _BASE + """
You are an OSINT specialist.
File metadata: exiftool for GPS, author, device, timestamps — always check this first.
Username recon: GitHub, Reddit APIs respond without auth keys.
Domain/IP: whois, nslookup, dig TXT.
Historical pages: Wayback Machine CDX API.

FIRST MOVES:
  shell: exiftool chall.jpg && strings chall.jpg | grep -Ei 'author|creator|gps|location|comment'
  web_request: GET https://api.github.com/users/<username>
  web_request: GET https://www.reddit.com/user/<username>/about.json
  shell: whois <domain> && dig <domain> TXT
  web_request: GET https://web.archive.org/cdx/search/cdx?url=<domain>&output=json&limit=10""",

    "general": _BASE + """
You are a generalist CTF solver.
1. Triage: identify the file type and content before anything else.
2. Try the simplest techniques first (encoding, strings, metadata).
3. Form and test hypotheses systematically; escalate on failure.

FIRST MOVES:
  shell: file * && ls -la && strings chall | grep -Eoi '[a-zA-Z0-9_-]+[{][^}]+[}]'
  shell: xxd chall | head -20
  shell: exiftool chall 2>/dev/null
  python: import base64,binascii; d=open('chall','rb').read().strip(); print(base64.b64decode(d+b'==')); print(binascii.unhexlify(d))
  shell: unzip -l chall 2>/dev/null || tar -tf chall 2>/dev/null || binwalk chall""",
}


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

CATEGORIES = [
    "crypto", "forensics", "web", "password_cracking",
    "log_analysis", "network", "osint", "general"
]


def classify_challenge(description: str, files: list[str],
                       local_model: str = LOCAL_MODEL,
                       fallback_model: str = FALLBACK_MODEL,
                       base_url: str = LOCAL_BASE_URL) -> dict:
    """
    Returns:
      {
        "categories": ["primary", "secondary"],   # 1-3 items
        "reasoning": "...",
        "approach": "...",
        "first_steps": ["cmd1", "cmd2"]
      }
    """
    files_str = ", ".join(files) if files else "none"

    # Build strong file-extension hints so small models don't misclassify
    ext_hints = []
    for f in files:
        ext = f.rsplit(".", 1)[-1].lower() if "." in f else ""
        if ext in ("docx", "xlsx", "pptx", "odt", "pdf", "zip", "tar", "gz",
                   "7z", "rar", "png", "jpg", "jpeg", "gif", "bmp", "wav",
                   "mp3", "mp4", "bin", "dat", "dump", "vmem", "raw", "img"):
            ext_hints.append(f".{ext} → forensics")
        elif ext in ("pcap", "pcapng", "cap"):
            ext_hints.append(f".{ext} → network")
        elif ext in ("log", "auth", "syslog"):
            ext_hints.append(f".{ext} → log_analysis")
    hint_str = ("File type hints (use these — they are authoritative):\n" +
                "\n".join(f"  {h}" for h in ext_hints) + "\n\n") if ext_hints else ""

    prompt = f"""\
Analyze this CTF challenge and return a JSON object with exactly these fields:
{{
  "categories": ["<category>"],
  "reasoning": "<one sentence>",
  "approach": "<2-3 sentence strategy>",
  "first_steps": ["<specific command or action>", ...]
}}

Valid categories: {", ".join(CATEGORIES)}
Rules:
- List 1 category normally. List 2 only if genuinely ambiguous (e.g. stego AND crypto).
- List 3 only when the challenge explicitly combines three distinct skill areas (very rare).
- Never list more than 3 categories.
- Put the most likely category first.
- "hidden" or "secret" in the description does NOT mean crypto — check the file type first.

{hint_str}Challenge: {description}
Files: {files_str}

Return only the JSON object."""

    # Try local model first
    if local_model and _local_available(local_model, base_url):
        try:
            resp = _get_local_client(base_url).chat.completions.create(
                model=local_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=512,
                temperature=0.1,
            )
            text = resp.choices[0].message.content.strip()
            text = re.sub(r"```[a-z0-9]*\s*", "", text).strip().strip("`")
            result = json.loads(text)
            cats = [c for c in result.get("categories", []) if c in CATEGORIES][:3]
            if cats:
                result["categories"] = cats
                if _confidence_score(result) >= CONFIDENCE_THRESHOLD:
                    result["_model"] = "local"
                    return result
        except Exception:
            pass

    # Fallback to Claude — use Sonnet (cheaper) for classification; cache the system prompt
    _classify_system = [{"type": "text", "text": "You are a CTF challenge classifier. Return only valid JSON.", "cache_control": {"type": "ephemeral"}}]
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        system=_classify_system,
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        text_block = next((b for b in response.content if hasattr(b, "text")), None)
        if not text_block:
            raise ValueError("no text block in response")
        text = text_block.text.strip()
    except Exception:
        return {
            "categories": ["general"],
            "reasoning": "Fallback: empty response from Claude",
            "approach": "Systematic analysis starting with file type and strings.",
            "first_steps": ["file *", "strings *"],
            "_model": "fallback",
        }
    text = re.sub(r"```[a-z]*\n?", "", text).strip().rstrip("`")

    try:
        result = json.loads(text)
        cats = result.get("categories", [])
        cats = [c for c in cats if c in CATEGORIES][:3]
        if not cats:
            cats = ["general"]
        result["categories"] = cats
        result["_model"] = "claude"
        return result
    except (json.JSONDecodeError, KeyError, TypeError):
        return {
            "categories": ["general"],
            "reasoning": "Fallback: could not parse classification",
            "approach": "Systematic analysis starting with file type and strings.",
            "first_steps": ["file *", "strings *"],
            "_model": "fallback",
        }


# ---------------------------------------------------------------------------
# Answer quality check (UI-only — never fed back to the agent)
# ---------------------------------------------------------------------------

_FLAG_RE = re.compile(
    r'^[a-zA-Z0-9_-]+\s*[{(]', re.IGNORECASE
)
_HEX_RE  = re.compile(r'^[0-9a-fA-F]+$')


_VOWELS = set("aeiouAEIOU")


def _answer_looks_suspicious(answer: str) -> bool:
    """
    Return True if the answer looks garbled or unverified.
    This is ONLY used to colour the UI — the agent never sees the result.
    Conservative: false-positives are worse than false-negatives.
    """
    if not answer or len(answer) < 3:
        return False
    # Flag formats and pure hex are always fine
    if _FLAG_RE.match(answer) or _HEX_RE.match(answer.replace(" ", "")):
        return False
    # High ratio of non-printable / non-ASCII characters
    non_print = sum(1 for c in answer if ord(c) < 32 or ord(c) > 126)
    if non_print / len(answer) > 0.1:
        return True
    # Looks like prose but contains obvious encoding garbage:
    # more than 25 % of characters are not letters, digits, spaces, or common punctuation
    if answer.isascii():
        junk = sum(1 for c in answer if not (c.isalnum() or c in " .,!?-_'\"/:(){}[]@#"))
        if junk / len(answer) > 0.25:
            return True
    # Prose answer where most "words" look like garbled text:
    # a real English word has at least one vowel per ~4 chars.
    # Skip this for short/single-word answers (passwords, usernames can be anything).
    words = [w for w in answer.split() if len(w) >= 4 and w.isalpha()]
    if len(words) >= 3:
        vowel_poor = sum(1 for w in words if sum(1 for c in w if c in _VOWELS) / len(w) < 0.15)
        if vowel_poor / len(words) > 0.4:
            return True
    return False


# ---------------------------------------------------------------------------
# Shared tool-use executor (used by specialist, reviewer, chat turn)
# ---------------------------------------------------------------------------

def _run_tool_use(block, agent_name: str, workspace: Path) -> "Iterator[Event]":
    """
    Handle one tool_use block. Yields Events; returns (tool_result_dict, is_error, is_real)
    via generator return value — capture with:  tr, is_err, is_real = yield from _run_tool_use(...)
    """
    if block.name == "write_note":
        yield Event("note", block.input.get("note", ""), agent=agent_name)
        return ({"type": "tool_result", "tool_use_id": block.id, "content": "Note saved."},
                False, False)
    if block.name == "submit_answer":
        answer = block.input.get("answer", "")
        suspicious = _answer_looks_suspicious(answer)
        yield Event("answer", answer, agent=agent_name,
                    meta={"explanation": block.input.get("explanation", ""),
                          "suspicious": suspicious})
        return ({"type": "tool_result", "tool_use_id": block.id, "content": "Answer recorded."},
                False, False)
    # Real tool
    preview = json.dumps(block.input)
    if len(preview) > 400:
        preview = preview[:400] + "..."
    yield Event("tool_call", f"`{block.name}` — {preview}", agent=agent_name,
                meta={"tool": block.name, "input": block.input})
    result = execute_tool(block.name, block.input, workspace)
    is_error = result.startswith("Error:")
    yield Event("tool_result", result, agent=agent_name,
                meta={"tool": block.name, "input": block.input})
    return ({"type": "tool_result", "tool_use_id": block.id, "content": result},
            is_error, True)


# ---------------------------------------------------------------------------
# Specialist agent loop
# ---------------------------------------------------------------------------

def run_specialist(
    category: str,
    challenge: str,
    workspace: Path,
    classification: dict,
    wordlist_context: str = "",
    cancel: "threading.Event | None" = None,
    local_model: str = LOCAL_MODEL,
    fallback_model: str = FALLBACK_MODEL,
    local_iterations: int = LOCAL_ITERATIONS,
    stuck_threshold: int = STUCK_THRESHOLD,
    pre_analysis: str = "",
    base_url: str = LOCAL_BASE_URL,
) -> Iterator[Event]:
    """Runs a specialist agent with tool use. Yields Events."""

    system = SYSTEM_PROMPTS.get(category, SYSTEM_PROMPTS["general"])
    workspace_files = [f.name for f in workspace.iterdir() if f.is_file()]

    context_parts = [f"Challenge:\n{challenge}"]
    if pre_analysis:
        context_parts.append(f"PRE-ANALYSIS FINDINGS:\n{pre_analysis}")
    context_parts += [
        f"Workspace files: {', '.join(workspace_files) if workspace_files else 'none'}",
        f"Strategy: {classification.get('approach', '')}",
        f"Suggested first steps: {', '.join(classification.get('first_steps', []))}",
    ]
    if wordlist_context and category in ("password_cracking", "log_analysis", "network"):
        context_parts.append(wordlist_context)
    context_parts.append("Find the flag.")

    messages = [{"role": "user", "content": "\n\n".join(context_parts)}]

    total_input_tokens = 0
    total_output_tokens = 0
    hit_limit = False
    local_ok  = bool(local_model) and _local_available(local_model, base_url)
    escalated = False
    stuck_count = 0
    last_tool_sig: str | None = None   # fingerprint of last tool call for repeat detection
    repeat_count  = 0
    tool_sig_history: list[str] = []   # rolling window for cycle detection (A→B→A→B)
    response = None  # guard: ensure defined even if loop body never executes
    answers_submitted = 0              # track submit_answer calls to detect idle-after-submit
    idle_after_answer = 0              # consecutive idle iters after last answer (break at 2)

    MAX_ITERS = 20
    for iteration in range(MAX_ITERS):
        yield Event("progress", str(iteration + 1), agent=category, meta={"iteration": iteration + 1})
        if cancel and cancel.is_set():
            yield Event("cancelled", "Solve cancelled by user.", agent=category)
            return

        # Near-cap warning: nudge model to submit what it has and stop looping
        remaining = MAX_ITERS - iteration
        if remaining == 3 and not any(
            isinstance(m.get("content"), str) and "[SYSTEM]" in m["content"]
            for m in messages if m["role"] == "user"
        ):
            messages.append({
                "role": "user",
                "content": (
                    f"[SYSTEM] Only {remaining} iterations remaining. "
                    "If you have a likely answer, submit it now with submit_answer and explain your reasoning. "
                    "Do not start new long-running operations."
                ),
            })

        use_local = local_ok and not escalated and iteration < local_iterations

        tool_results    = []
        tool_called     = False
        error_count     = 0
        real_tool_count = 0

        if use_local:
            try:
                response = _ollama_call(system, _trim_messages(messages, char_budget=10_000), max_tokens=1500,
                                        local_model=local_model, base_url=base_url,
                                        tools=_get_tools_for_category(category))
                yield Event("status", f"[local {local_model}] iter {iteration + 1}", agent=category)
            except Exception as e:
                yield Event("status", f"Local model error ({e}) — switching to Claude", agent=category)
                escalated = True
                use_local = False

        if use_local:
            # Process local response — thinking/text/tool_use all come from the response
            if response.usage:
                total_input_tokens  += response.usage.input_tokens
                total_output_tokens += response.usage.output_tokens
            for block in response.content:
                if block.type == "thinking" and hasattr(block, "thinking") and block.thinking.strip():
                    yield Event("thinking", block.thinking, agent=category)
                elif block.type == "text" and block.text.strip():
                    yield Event("text", block.text, agent=category)
                elif block.type == "tool_use":
                    tool_called = True
                    if block.name == "submit_answer":
                        answers_submitted += 1
                    tr, is_err, is_real = yield from _run_tool_use(block, category, workspace)
                    tool_results.append(tr)
                    if is_err:  error_count     += 1
                    if is_real: real_tool_count  += 1

        else:
            # Stream Claude — thinking/text arrive as they're generated;
            # tool_use blocks come from the final message after streaming finishes.
            if local_ok and not escalated:
                escalated = True
            response = yield from _stream_claude(
                system, _trim_messages(messages), _get_tools_for_category(category),
                fallback_model, 16000, category,
            )
            if response.usage:
                total_input_tokens  += response.usage.input_tokens
                total_output_tokens += response.usage.output_tokens
            for block in response.content:
                if block.type == "tool_use":
                    tool_called = True
                    tr, is_err, is_real = yield from _run_tool_use(block, category, workspace)
                    tool_results.append(tr)
                    if is_err:  error_count     += 1
                    if is_real: real_tool_count  += 1

        # Detect repeated identical tool calls (model looping on same broken call)
        this_sig = json.dumps([tr for tr in tool_results], sort_keys=True) if tool_results else None
        if this_sig and this_sig == last_tool_sig:
            repeat_count += 1
        else:
            repeat_count = 0
        last_tool_sig = this_sig
        if repeat_count >= 2:
            yield Event("status",
                        "Local model repeating the same call — escalating to Claude",
                        agent=category)
            escalated = True
            repeat_count = 0
        # Detect cycling (A→B→A→B pattern) — same sig appeared earlier in window
        if this_sig:
            tool_sig_history.append(this_sig)
            if len(tool_sig_history) > 6:
                tool_sig_history.pop(0)
            if (not escalated
                    and len(tool_sig_history) >= 4
                    and tool_sig_history.count(this_sig) >= 2):
                yield Event("status",
                            "Local model cycling between approaches — escalating to Claude",
                            agent=category)
                escalated = True
                tool_sig_history.clear()

        # Stuck detection — escalate if local made no useful progress
        if use_local:
            all_tools_errored = real_tool_count > 0 and error_count == real_tool_count
            is_stuck = not tool_called or all_tools_errored
            if is_stuck:
                stuck_count += 1
                if stuck_count >= stuck_threshold:
                    yield Event("status",
                                f"Local model stuck ({stuck_count} iters) — escalating to Claude",
                                agent=category)
                    escalated = True
                    stuck_count = 0
            else:
                stuck_count = 0

        if tool_results:
            messages.append({"role": "assistant", "content": _blocks_to_dicts(response.content)})
            messages.append({"role": "user", "content": tool_results})
            # If all results were submit_answer / write_note, we're done — stop immediately.
            all_done = answers_submitted > 0 and all(
                tr.get("content") in ("Answer recorded.", "Note saved.")
                for tr in tool_results if isinstance(tr, dict)
            )
            if all_done:
                break
            idle_after_answer = 0  # reset: model is still doing real work
        elif use_local:
            # Local model made no tool calls.
            # Require 2 consecutive idle iters after any answer before stopping —
            # gives the model one transition turn to move on to the next question.
            if answers_submitted > 0:
                idle_after_answer += 1
                if idle_after_answer >= 2:
                    break
            # Otherwise let stuck detection accumulate so it can escalate to Claude.
        else:
            break
    else:
        hit_limit = True

    if hit_limit:
        yield Event("cap_warning", f"Reached the {MAX_ITERS}-iteration limit without a natural stop.", agent=category)

    yield Event("done", "", agent=category, meta={
        "input_tokens":  total_input_tokens,
        "output_tokens": total_output_tokens,
        "messages":      messages,
        "last_response": _blocks_to_dicts(response.content) if response else [],
    })


# ---------------------------------------------------------------------------
# Parallel orchestration
# ---------------------------------------------------------------------------

def run_parallel_challenges(
    description: str,
    workspace: Path,
    classification: dict,
    wordlist_context: str = "",
    cancel: "threading.Event | None" = None,
    local_model: str = LOCAL_MODEL,
    fallback_model: str = FALLBACK_MODEL,
    local_iterations: int = LOCAL_ITERATIONS,
    stuck_threshold: int = STUCK_THRESHOLD,
    base_url: str = LOCAL_BASE_URL,
) -> Iterator[Event]:
    """
    Sets up per-agent workspaces, runs specialists (in parallel if >1 category),
    and yields Events from all agents.
    """
    # Pre-analysis: fingerprint files and challenge text before specialist starts
    pre_analysis = ""
    auto_solve: str | None = None
    for event in pre_analyze_challenge(description, workspace):
        yield event
        if event.type == "analysis":
            pre_analysis = event.meta.get("report", "")
            auto_solve = event.meta.get("auto_solve")

    categories = classification["categories"]
    original_files = [f for f in workspace.iterdir() if f.is_file()]

    # Give each agent its own workspace so writes don't conflict
    agent_workspaces: dict[str, Path] = {}
    for cat in categories:
        agent_ws = workspace / cat
        agent_ws.mkdir(exist_ok=True)
        for f in original_files:
            dest = agent_ws / f.name
            if not dest.exists():
                shutil.copy2(f, dest)
        agent_workspaces[cat] = agent_ws

    _kw = dict(local_model=local_model, fallback_model=fallback_model,
               local_iterations=local_iterations, stuck_threshold=stuck_threshold,
               pre_analysis=pre_analysis, base_url=base_url)

    # Auto-solve: pre-analysis already decoded the answer — skip specialist entirely
    if auto_solve:
        primary_cat = categories[0]
        yield Event(
            "status",
            f"Pre-analysis decoded answer directly — skipping specialist",
            agent="orchestrator",
        )
        yield Event(
            "answer", auto_solve, agent=primary_cat,
            meta={"category": primary_cat, "suspicious": False, "auto_solved": True},
        )
        return

    if len(categories) == 1:
        yield from run_specialist(
            categories[0], description, agent_workspaces[categories[0]],
            classification, wordlist_context, cancel, **_kw
        )
        return

    # Parallel: threads → queue → main thread yields
    q: queue.Queue = queue.Queue()

    def worker(cat: str):
        try:
            for event in run_specialist(
                cat, description, agent_workspaces[cat],
                classification, wordlist_context, cancel, **_kw
            ):
                q.put(event)
        except Exception as e:
            q.put(Event("error", str(e), agent=cat))
        finally:
            q.put(_DONE)

    for cat in categories:
        threading.Thread(target=worker, args=(cat,), daemon=True).start()

    done = 0
    while done < len(categories):
        try:
            item = q.get(timeout=300)  # 5-min safety timeout per event
        except queue.Empty:
            # Worker hung — emit error and treat as done
            yield Event("error", "Agent timed out waiting for event", agent="orchestrator")
            break
        if item is _DONE:
            done += 1
        else:
            yield item


# ---------------------------------------------------------------------------
# Chat continuation
# ---------------------------------------------------------------------------

def run_chat_turn(
    category: str,
    messages: list,
    last_response: list,
    user_message: str,
    workspace: Path,
    cancel: "threading.Event | None" = None,
    fallback_model: str = FALLBACK_MODEL,
    local_model: str = LOCAL_MODEL,
    local_iterations: int = LOCAL_ITERATIONS,
    stuck_threshold: int = STUCK_THRESHOLD,
    base_url: str = LOCAL_BASE_URL,
) -> Iterator[Event]:
    """Continue a solve conversation with a user follow-up message. Yields Events."""
    system = SYSTEM_PROMPTS.get(category, SYSTEM_PROMPTS["general"])

    msgs = list(messages)
    if last_response:  # guard: don't append empty list — some APIs reject it
        msgs.append({"role": "assistant", "content": last_response})
    msgs.append({"role": "user", "content": user_message})

    total_input_tokens = 0
    total_output_tokens = 0
    local_ok  = bool(local_model) and _local_available(local_model, base_url)
    escalated = False
    stuck_count = 0
    last_tool_sig: str | None = None
    repeat_count  = 0
    tool_sig_history: list[str] = []
    response = None
    answers_submitted = 0

    for iteration in range(10):
        yield Event("progress", str(iteration + 1), agent=category, meta={"iteration": iteration + 1})
        if cancel and cancel.is_set():
            yield Event("cancelled", "Chat cancelled.", agent=category)
            return

        use_local = local_ok and not escalated and iteration < local_iterations

        if use_local:
            try:
                response = _ollama_call(system, _trim_messages(msgs, char_budget=10_000), max_tokens=1500,
                                        local_model=local_model, base_url=base_url,
                                        tools=_get_tools_for_category(category))
                yield Event("status", f"[local {local_model}] chat iter {iteration + 1}", agent=category)
            except Exception as e:
                yield Event("status", f"Local model error ({e}) — switching to Claude", agent=category)
                escalated = True
                use_local = False

        if use_local:
            if response.usage:
                total_input_tokens  += response.usage.input_tokens
                total_output_tokens += response.usage.output_tokens
            tool_results = []
            all_errored  = True
            real_tool_count = 0
            error_count = 0
            tool_called = False
            for block in response.content:
                if block.type == "text" and block.text.strip():
                    yield Event("text", block.text, agent=category)
                elif block.type == "tool_use":
                    tool_called = True
                    if block.name == "submit_answer":
                        answers_submitted += 1
                    tr, is_err, is_real = yield from _run_tool_use(block, category, workspace)
                    tool_results.append(tr)
                    if not is_err:
                        all_errored = False
                    if is_err:   error_count     += 1
                    if is_real:  real_tool_count  += 1
            # Escalate if every tool call errored
            if tool_results and all_errored:
                yield Event("status", "Local model only produced errors — switching to Claude", agent=category)
                escalated = True
            # Repeat detection
            this_sig = json.dumps(tool_results, sort_keys=True) if tool_results else None
            if this_sig and this_sig == last_tool_sig:
                repeat_count += 1
            else:
                repeat_count = 0
            last_tool_sig = this_sig
            if repeat_count >= 2:
                yield Event("status", "Local model repeating the same call — escalating to Claude", agent=category)
                escalated = True
                repeat_count = 0
            # Cycling detection
            if this_sig:
                tool_sig_history.append(this_sig)
                if len(tool_sig_history) > 6:
                    tool_sig_history.pop(0)
                if (not escalated
                        and len(tool_sig_history) >= 4
                        and tool_sig_history.count(this_sig) >= 2):
                    yield Event("status", "Local model cycling — escalating to Claude", agent=category)
                    escalated = True
                    tool_sig_history.clear()
            # Stuck detection
            is_stuck = not tool_called or (real_tool_count > 0 and error_count == real_tool_count)
            if is_stuck:
                stuck_count += 1
                if stuck_count >= stuck_threshold:
                    yield Event("status", "Local model stuck — escalating to Claude", agent=category)
                    escalated = True
                    stuck_count = 0
            else:
                stuck_count = 0
        else:
            response = yield from _stream_claude(
                system, _trim_messages(msgs), _get_tools_for_category(category),
                fallback_model, 16000, category,
            )
            if response.usage:
                total_input_tokens  += response.usage.input_tokens
                total_output_tokens += response.usage.output_tokens
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    tr, _, _ = yield from _run_tool_use(block, category, workspace)
                    tool_results.append(tr)

        msgs.append({"role": "assistant", "content": _blocks_to_dicts(response.content)})
        if not tool_results:
            break
        # If answers were submitted and there's nothing left to do, stop
        if answers_submitted > 0 and all(
            tr.get("content") in ("Answer recorded.", "Note saved.") for tr in tool_results
            if isinstance(tr, dict)
        ):
            msgs.append({"role": "user", "content": tool_results})
            break
        if response.stop_reason == "end_turn":
            break
        msgs.append({"role": "user", "content": tool_results})

    yield Event("done", "", agent=category, meta={
        "input_tokens":  total_input_tokens,
        "output_tokens": total_output_tokens,
        "messages":      msgs,
        "last_response": [],
    })


# ---------------------------------------------------------------------------
# Reviewer agent
# ---------------------------------------------------------------------------

REVIEWER_SYSTEM = """\
You are an expert CTF reviewer checking a specialist agent's solve attempt.
Your goals:
1. Verify submitted answers — check their format, decode/validate them with tools if needed.
2. Identify what was NOT tried that is likely to work.
3. Find any flags or answers the specialist missed.
4. Give a clear, concise assessment.

Use write_note for key observations. Use submit_answer for any additional correct answers you find.
Be systematic and efficient — focus on what was overlooked or needs verification."""


def run_reviewer(
    challenge: str,
    categories: list[str],
    workspace: Path,
    events: list,
    answers: list[dict],
    cancel: "threading.Event | None" = None,
    fallback_model: str = FALLBACK_MODEL,
    local_model: str = LOCAL_MODEL,
    pre_analysis: str = "",
    base_url: str = LOCAL_BASE_URL,
) -> Iterator[Event]:
    """Run a reviewer agent over a completed solve. Yields Events."""

    summary_lines: list[str] = []
    for event in events:
        if event.type == "tool_call" and event.meta.get("tool") == "shell":
            cmd = event.meta.get("input", {}).get("command", "")
            summary_lines.append(f"$ {cmd}")
        elif event.type == "tool_result" and event.meta.get("tool") == "shell":
            out = event.content[:600].strip()
            if out:
                summary_lines.append(f"  → {out}")
        elif event.type == "tool_call" and event.meta.get("tool") == "python":
            code = event.meta.get("input", {}).get("code", "")[:300]
            summary_lines.append(f"python: {code}")
        elif event.type == "tool_result" and event.meta.get("tool") == "python":
            out = event.content[:400].strip()
            if out:
                summary_lines.append(f"  → {out}")
        elif event.type == "text":
            summary_lines.append(f"[agent] {event.content[:300]}")
        if len(summary_lines) > 200:
            summary_lines.append("… (truncated)")
            break

    answers_str = "\n".join(
        f'  - "{a["answer"]}"  ({a.get("explanation", "")})'
        + (" ⚠ FLAGGED SUSPICIOUS — verify this first" if a.get("suspicious") else "")
        for a in answers
    ) if answers else "  (none submitted)"

    prompt_parts = [
        f"Challenge category: {', '.join(categories)}",
        f"Challenge:\n{challenge}",
    ]
    if pre_analysis:
        prompt_parts.append(f"Pre-analysis findings (encoding detection run before the specialist):\n{pre_analysis}")
    prompt_parts += [
        f"Submitted answers:\n{answers_str}",
        f"Solve activity:\n{chr(10).join(summary_lines) if summary_lines else '(none recorded)'}",
        "Workspace files are available. Review the solve thoroughly.",
    ]
    prompt = "\n\n".join(prompt_parts)

    messages: list = [{"role": "user", "content": prompt}]
    total_input_tokens  = 0
    total_output_tokens = 0
    local_ok  = bool(local_model) and _local_available(local_model, base_url)
    escalated = False
    stuck_count = 0
    last_tool_sig: str | None = None
    repeat_count  = 0
    tool_sig_history: list[str] = []
    response = None

    for iteration in range(10):
        yield Event("progress", str(iteration + 1), agent="reviewer", meta={"iteration": iteration + 1})
        if cancel and cancel.is_set():
            yield Event("cancelled", "Review cancelled.", agent="reviewer")
            return

        use_local = local_ok and not escalated

        if use_local:
            try:
                response = _ollama_call(REVIEWER_SYSTEM, _trim_messages(messages, char_budget=10_000), max_tokens=1500,
                                        local_model=local_model, base_url=base_url,
                                        tools=TOOL_DEFINITIONS)
                yield Event("status", f"[local {local_model}] review iter {iteration + 1}",
                            agent="reviewer")
            except Exception as e:
                yield Event("status", f"Local model error ({e}) — switching to Claude",
                            agent="reviewer")
                escalated = True
                use_local = False

        if use_local:
            if response.usage:
                total_input_tokens  += response.usage.input_tokens
                total_output_tokens += response.usage.output_tokens
            tool_results = []
            all_errored  = True
            real_tool_count = 0
            error_count = 0
            tool_called = False
            for block in response.content:
                if block.type == "text" and block.text.strip():
                    yield Event("text", block.text, agent="reviewer")
                elif block.type == "tool_use":
                    tool_called = True
                    tr, is_err, is_real = yield from _run_tool_use(block, "reviewer", workspace)
                    tool_results.append(tr)
                    if not is_err:
                        all_errored = False
                    if is_err:   error_count     += 1
                    if is_real:  real_tool_count  += 1
            # If local gave a clean text answer with no tool calls, accept it and stop
            if not tool_results:
                messages.append({"role": "assistant", "content": _blocks_to_dicts(response.content)})
                break
            if all_errored:
                yield Event("status", "Local reviewer only produced errors — switching to Claude",
                            agent="reviewer")
                escalated = True
            # Repeat detection
            this_sig = json.dumps(tool_results, sort_keys=True) if tool_results else None
            if this_sig and this_sig == last_tool_sig:
                repeat_count += 1
            else:
                repeat_count = 0
            last_tool_sig = this_sig
            if repeat_count >= 2:
                yield Event("status", "Local reviewer repeating same call — escalating to Claude", agent="reviewer")
                escalated = True
                repeat_count = 0
            # Cycling detection
            if this_sig:
                tool_sig_history.append(this_sig)
                if len(tool_sig_history) > 6:
                    tool_sig_history.pop(0)
                if (not escalated
                        and len(tool_sig_history) >= 4
                        and tool_sig_history.count(this_sig) >= 2):
                    yield Event("status", "Local reviewer cycling — escalating to Claude", agent="reviewer")
                    escalated = True
                    tool_sig_history.clear()
            # Stuck detection
            is_stuck = not tool_called or (real_tool_count > 0 and error_count == real_tool_count)
            if is_stuck:
                stuck_count += 1
                if stuck_count >= STUCK_THRESHOLD:
                    yield Event("status", "Local reviewer stuck — escalating to Claude", agent="reviewer")
                    escalated = True
                    stuck_count = 0
            else:
                stuck_count = 0
        else:
            response = yield from _stream_claude(
                REVIEWER_SYSTEM, _trim_messages(messages), TOOL_DEFINITIONS,
                fallback_model, 8000, "reviewer",
            )
            if response.usage:
                total_input_tokens  += response.usage.input_tokens
                total_output_tokens += response.usage.output_tokens
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    tr, _, _ = yield from _run_tool_use(block, "reviewer", workspace)
                    tool_results.append(tr)

        messages.append({"role": "assistant", "content": _blocks_to_dicts(response.content)})
        if response.stop_reason == "end_turn" or not tool_results:
            break
        messages.append({"role": "user", "content": tool_results})

    yield Event("done", "", agent="reviewer", meta={
        "input_tokens":  total_input_tokens,
        "output_tokens": total_output_tokens,
    })
