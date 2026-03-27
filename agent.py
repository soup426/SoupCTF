"""
CTF Agent — tool definitions, executor, specialist agents, parallel orchestration.
"""

import json
import queue
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import anthropic
import requests
from openai import OpenAI as _OpenAI
from dataclasses import dataclass as _dc, field as _field

client = anthropic.Anthropic()
MODEL = "claude-opus-4-6"
MAX_OUTPUT_CHARS = 6000

# Local LLM settings
LOCAL_MODEL        = "qwen2.5:14b"
LOCAL_BASE_URL     = "http://localhost:11434/v1"
LOCAL_ITERATIONS   = 8    # use local for first N iterations, then escalate
STUCK_THRESHOLD    = 3    # consecutive stuck iterations before escalating
CONFIDENCE_THRESHOLD = 0.6

_local_client = _OpenAI(base_url=LOCAL_BASE_URL, api_key="ollama")

# Sentinel for parallel worker completion
_DONE = object()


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

def _local_available() -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        return any(LOCAL_MODEL in m.get("name", "") for m in r.json().get("models", []))
    except Exception:
        return False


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


def _ollama_call(system: str, messages: list, max_tokens: int = 8000) -> _FakeResp:
    """Call Ollama via OpenAI-compatible API; return mock Anthropic-shaped response."""
    openai_tools = [
        {"type": "function", "function": {
            "name": t["name"], "description": t["description"],
            "parameters": t["input_schema"],
        }}
        for t in TOOL_DEFINITIONS
    ]
    resp = _local_client.chat.completions.create(
        model=LOCAL_MODEL,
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
            "volatility, foremost, zsteg, stegseek, etc."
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
            "Submit a discovered answer or flag. Call this every time you find an answer — "
            "challenges may have multiple. Don't wait until the end; submit each one as you find it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "The answer, flag, password, or value you found"
                },
                "explanation": {
                    "type": "string",
                    "description": "One sentence: what this answer is and how you found it"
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
    }
]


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
            result = subprocess.run(
                ["python3", "-c", params["code"]],
                capture_output=True, text=True, timeout=60, cwd=workspace
            )
            return _trunc(result.stdout + result.stderr or "(no output)")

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

        elif name in ("write_note", "submit_answer"):
            # Handled by the agent loop before execute_tool is called
            return "Handled."

        else:
            return f"Unknown tool: {name}"

    except subprocess.TimeoutExpired:
        return "Error: command timed out"
    except requests.RequestException as e:
        return f"Request error: {e}"
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def _trunc(s: str) -> str:
    if len(s) > MAX_OUTPUT_CHARS:
        return s[:MAX_OUTPUT_CHARS] + f"\n\n[... truncated — {len(s)} total chars]"
    return s


def _resolve(p: str, workspace: Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else workspace / path


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_BASE = """\
You are a CTF specialist competing in NCL, picoCTF, HTB, and similar competitions.

IMPORTANT: Use the submit_answer tool every time you find an answer — call it immediately, \
don't wait. Challenges often have multiple answers (e.g. a username AND a password, or several \
flags). Submit each one separately as you discover it.
Answers may or may not follow a flag format — submit whatever the answer is.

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
Hashes: identify type with the python tool (import hashlib or run hashid via shell), crack with hashcat/john.
Python libraries available: pycryptodome (from Crypto.Cipher import AES), sympy, base64, binascii, itertools.
Start with the simplest transforms (base64, rot13, hex) before complex attacks.
When writing Python, always print your result — the tool returns stdout.""",

    "forensics": _BASE + """
You are a digital forensics specialist.
Always start with: file <name> && strings <name> | head -50 && binwalk <name> && exiftool <name>
Steganography: steghide, stegseek, zsteg (PNG/BMP LSB), stegsolve patterns.
File carving: binwalk -e, foremost.
Metadata: exiftool for EXIF, document properties.
Memory: vol pslist/filescan/dumpfiles (volatility3 binary is called `vol`).
Office/document files (.docx, .xlsx, .pptx, .odt): these are ZIP archives — use `unzip -l <file>` to list contents and `unzip <file> -d out/` to extract. Look for hidden XML, embedded files, or unusual entries. Never use `oleextract` — it doesn't exist; use `unzip` instead.
PDF files: use `strings`, `pdfinfo`, `pdfimages`, or Python's `pikepdf`/`PyMuPDF` to extract embedded content.""",

    "web": _BASE + """
You are a web application security specialist.
Recon first: view-source, robots.txt, /sitemap.xml, JS files, hidden paths (gobuster).
Injection: SQLi (UNION, blind, ' OR 1=1--), SSTI ({{7*7}}), command injection (;id).
Auth bypass: default creds, cookie/JWT tampering, parameter manipulation.
File inclusion: ../../../etc/passwd, php://filter/convert.base64-encode/resource=index.php
Use web_request extensively to probe and test payloads.""",

    "password_cracking": _BASE + """
You are a password cracking specialist.
Step 1: Identify hash type with hashid or hash-identifier.
Step 2: Choose mode and wordlist.
  hashcat modes: MD5=0, SHA1=100, SHA256=1400, SHA512=1700, bcrypt=3200, NTLM=1000
  john --format=raw-md5 / --format=bcrypt etc.
Step 3: Crack with dictionary then rules.
  hashcat -a 0 -m <mode> hash.txt <wordlist>
  hashcat -a 0 -m <mode> hash.txt <wordlist> -r /usr/share/hashcat/rules/best64.rule
For online lookup, use web_request to check hash databases.""",

    "log_analysis": _BASE + """
You are a log analysis specialist.
Shell tools: grep, awk, sort | uniq -c | sort -rn, cut, head/tail.
Find anomalies: unusual status codes, IPs, user-agents, endpoints, timing.
Common targets: brute force (many 401s), exfiltration (large POSTs), injection (unusual URI chars).
Use python/pandas for complex multi-field analysis or large files.""",

    "network": _BASE + """
You are a network traffic analyst.
Start: tshark -r file.pcap -z io,phs (protocol hierarchy)
Filter: tshark -r file.pcap -Y "http" / "ftp" / "dns" / "smtp"
Extract: tshark -r file.pcap -T fields -e http.request.uri -e http.file_data
Objects: tshark -r file.pcap --export-objects http,./http_objects
Credentials: look for FTP, HTTP Basic, Telnet, SMB cleartext.
DNS tunneling: look for unusually long or encoded domain names.""",

    "osint": _BASE + """
You are an OSINT specialist.
Username search: check major platforms with web_request.
Domain/IP: whois, nslookup, reverse DNS, Shodan (if available).
Archive.org: https://web.archive.org/web/*/URL
File metadata: exiftool for embedded GPS, author, timestamps.
Search for leaked credentials: GitHub, Pastebin, etc.""",

    "general": _BASE + """
You are a generalist CTF solver.
1. Identify challenge type: file type analysis, strings, metadata.
2. Form hypotheses and test them systematically.
3. Escalate to more complex techniques if basics fail.
Use all available tools. Think creatively.""",
}


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

CATEGORIES = [
    "crypto", "forensics", "web", "password_cracking",
    "log_analysis", "network", "osint", "general"
]


def classify_challenge(description: str, files: list[str]) -> dict:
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
- List 1 category normally. List 2 only if genuinely ambiguous (e.g. file could be stego OR crypto).
- Never list more than 2 categories.
- Put the most likely category first.
- "hidden" or "secret" in the description does NOT mean crypto — check the file type first.

{hint_str}Challenge: {description}
Files: {files_str}

Return only the JSON object."""

    # Try local model first
    if _local_available():
        try:
            resp = _local_client.chat.completions.create(
                model=LOCAL_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=512,
                temperature=0.1,
            )
            text = resp.choices[0].message.content.strip()
            text = re.sub(r"```[a-z0-9]*\s*", "", text).strip().strip("`")
            result = json.loads(text)
            cats = [c for c in result.get("categories", []) if c in CATEGORIES][:2]
            if cats:
                result["categories"] = cats
                if _confidence_score(result) >= CONFIDENCE_THRESHOLD:
                    result["_model"] = "local"
                    return result
        except Exception:
            pass

    # Fallback to Claude
    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )

    text = response.content[0].text.strip()
    text = re.sub(r"```[a-z]*\n?", "", text).strip().rstrip("`")

    try:
        result = json.loads(text)
        cats = result.get("categories", [])
        cats = [c for c in cats if c in CATEGORIES][:2]
        if not cats:
            cats = ["general"]
        result["categories"] = cats
        result["_model"] = "claude"
        return result
    except (json.JSONDecodeError, KeyError):
        return {
            "categories": ["general"],
            "reasoning": "Fallback: could not parse classification",
            "approach": "Systematic analysis starting with file type and strings.",
            "first_steps": ["file *", "strings *"],
            "_model": "fallback",
        }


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
) -> Iterator[Event]:
    """Runs a specialist agent with tool use. Yields Events."""

    system = SYSTEM_PROMPTS.get(category, SYSTEM_PROMPTS["general"])
    workspace_files = [f.name for f in workspace.iterdir() if f.is_file()]

    context_parts = [
        f"Challenge:\n{challenge}",
        f"Workspace files: {', '.join(workspace_files) if workspace_files else 'none'}",
        f"Strategy: {classification.get('approach', '')}",
        f"Suggested first steps: {', '.join(classification.get('first_steps', []))}",
    ]
    if wordlist_context and category == "password_cracking":
        context_parts.append(wordlist_context)
    context_parts.append("Find the flag.")

    messages = [{"role": "user", "content": "\n\n".join(context_parts)}]

    total_input_tokens = 0
    total_output_tokens = 0
    hit_limit = False
    local_ok  = _local_available()
    escalated = False
    stuck_count = 0

    for iteration in range(20):
        yield Event("progress", str(iteration + 1), agent=category, meta={"iteration": iteration + 1})
        if cancel and cancel.is_set():
            yield Event("cancelled", "Solve cancelled by user.", agent=category)
            return

        use_local = local_ok and not escalated and iteration < LOCAL_ITERATIONS

        if use_local:
            try:
                response = _ollama_call(system, messages, max_tokens=8000)
                yield Event("status", f"[local {LOCAL_MODEL}] iter {iteration + 1}", agent=category)
            except Exception as e:
                yield Event("status", f"Local model error ({e}) — switching to Claude", agent=category)
                escalated = True
                use_local = False

        if not use_local:
            if local_ok and not escalated:
                escalated = True
            response = client.messages.create(
                model=MODEL,
                max_tokens=16000,
                thinking={"type": "adaptive"},
                system=system,
                messages=messages,
                tools=TOOL_DEFINITIONS,
            )

        if response.usage:
            total_input_tokens += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens

        tool_results  = []
        tool_called   = False
        error_count   = 0
        real_tool_count = 0  # tools that actually ran (not write_note/submit_answer)

        for block in response.content:
            if block.type == "thinking" and hasattr(block, "thinking") and block.thinking.strip():
                yield Event("thinking", block.thinking, agent=category)

            elif block.type == "text" and block.text.strip():
                yield Event("text", block.text, agent=category)

            elif block.type == "tool_use":
                tool_called = True
                if block.name == "write_note":
                    yield Event("note", block.input.get("note", ""), agent=category)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": "Note saved.",
                    })
                elif block.name == "submit_answer":
                    yield Event(
                        "answer",
                        block.input.get("answer", ""),
                        agent=category,
                        meta={"explanation": block.input.get("explanation", "")}
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": "Answer recorded.",
                    })
                else:
                    real_tool_count += 1
                    preview = json.dumps(block.input)
                    if len(preview) > 400:
                        preview = preview[:400] + "..."
                    yield Event(
                        "tool_call",
                        f"`{block.name}` — {preview}",
                        agent=category,
                        meta={"tool": block.name, "input": block.input}
                    )
                    result = execute_tool(block.name, block.input, workspace)
                    if result.startswith("Error:"):
                        error_count += 1
                    yield Event("tool_result", result, agent=category, meta={"tool": block.name, "input": block.input})
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

        # Stuck detection — only escalate if local model made no useful progress:
        # - called no tools at all, OR
        # - every real tool it ran returned an error
        if use_local:
            all_tools_errored = real_tool_count > 0 and error_count == real_tool_count
            is_stuck = not tool_called or all_tools_errored
            if is_stuck:
                stuck_count += 1
                if stuck_count >= STUCK_THRESHOLD:
                    yield Event("status", f"Local model stuck ({stuck_count} iters) — escalating to Claude", agent=category)
                    escalated = True
                    stuck_count = 0
            else:
                stuck_count = 0

        if tool_results:
            messages.append({"role": "assistant", "content": _blocks_to_dicts(response.content)})
            messages.append({"role": "user", "content": tool_results})
        else:
            break
    else:
        hit_limit = True

    if hit_limit:
        yield Event("cap_warning", "Reached the 20-iteration limit without a natural stop.", agent=category)

    yield Event("done", "", agent=category, meta={
        "input_tokens":  total_input_tokens,
        "output_tokens": total_output_tokens,
        "messages":      messages,
        "last_response": _blocks_to_dicts(response.content),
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
) -> Iterator[Event]:
    """
    Sets up per-agent workspaces, runs specialists (in parallel if >1 category),
    and yields Events from all agents.
    """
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

    if len(categories) == 1:
        yield from run_specialist(
            categories[0], description, agent_workspaces[categories[0]],
            classification, wordlist_context, cancel
        )
        return

    # Parallel: threads → queue → main thread yields
    q: queue.Queue = queue.Queue()

    def worker(cat: str):
        try:
            for event in run_specialist(
                cat, description, agent_workspaces[cat],
                classification, wordlist_context, cancel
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
        item = q.get()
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
) -> Iterator[Event]:
    """Continue a solve conversation with a user follow-up message. Yields Events."""
    system = SYSTEM_PROMPTS.get(category, SYSTEM_PROMPTS["general"])

    msgs = list(messages)
    if last_response:
        msgs.append({"role": "assistant", "content": last_response})
    msgs.append({"role": "user", "content": user_message})

    total_input_tokens  = 0
    total_output_tokens = 0

    for iteration in range(10):
        yield Event("progress", str(iteration + 1), agent=category, meta={"iteration": iteration + 1})
        if cancel and cancel.is_set():
            yield Event("cancelled", "Chat cancelled.", agent=category)
            return

        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            system=system,
            messages=msgs,
            tools=TOOL_DEFINITIONS,
        )

        if response.usage:
            total_input_tokens  += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens

        tool_results = []
        for block in response.content:
            if block.type == "thinking" and hasattr(block, "thinking") and block.thinking.strip():
                yield Event("thinking", block.thinking, agent=category)
            elif block.type == "text" and block.text.strip():
                yield Event("text", block.text, agent=category)
            elif block.type == "tool_use":
                if block.name == "write_note":
                    yield Event("note", block.input.get("note", ""), agent=category)
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": "Note saved."})
                elif block.name == "submit_answer":
                    yield Event("answer", block.input.get("answer", ""), agent=category,
                                meta={"explanation": block.input.get("explanation", "")})
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": "Answer recorded."})
                else:
                    preview = json.dumps(block.input)
                    if len(preview) > 400:
                        preview = preview[:400] + "..."
                    yield Event("tool_call", f"`{block.name}` — {preview}", agent=category,
                                meta={"tool": block.name, "input": block.input})
                    result = execute_tool(block.name, block.input, workspace)
                    yield Event("tool_result", result, agent=category,
                                meta={"tool": block.name, "input": block.input})
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

        msgs.append({"role": "assistant", "content": _blocks_to_dicts(response.content)})
        if response.stop_reason == "end_turn" or not tool_results:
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
) -> Iterator[Event]:
    """Run a reviewer agent over a completed solve. Yields Events."""

    summary_lines: list[str] = []
    for event in events:
        if event.type == "tool_call" and event.meta.get("tool") == "shell":
            cmd = event.meta.get("input", {}).get("command", "")
            summary_lines.append(f"$ {cmd}")
        elif event.type == "tool_result" and event.meta.get("tool") == "shell":
            out = event.content[:300].strip()
            if out:
                summary_lines.append(f"  → {out}")
        elif event.type == "tool_call" and event.meta.get("tool") == "python":
            code = event.meta.get("input", {}).get("code", "")[:200]
            summary_lines.append(f"python: {code}")
        elif event.type == "text":
            summary_lines.append(f"[agent] {event.content[:200]}")
        if len(summary_lines) > 80:
            summary_lines.append("… (truncated)")
            break

    answers_str = "\n".join(
        f'  - "{a["answer"]}"  ({a.get("explanation", "")})'
        for a in answers
    ) if answers else "  (none submitted)"

    prompt = (
        f"Challenge category: {', '.join(categories)}\n\n"
        f"Challenge:\n{challenge}\n\n"
        f"Submitted answers:\n{answers_str}\n\n"
        f"Solve activity:\n{chr(10).join(summary_lines) if summary_lines else '(none recorded)'}\n\n"
        "Workspace files are available. Review the solve thoroughly."
    )

    messages: list = [{"role": "user", "content": prompt}]
    total_input_tokens  = 0
    total_output_tokens = 0

    for iteration in range(10):
        yield Event("progress", str(iteration + 1), agent="reviewer", meta={"iteration": iteration + 1})
        if cancel and cancel.is_set():
            yield Event("cancelled", "Review cancelled.", agent="reviewer")
            return

        response = client.messages.create(
            model=MODEL,
            max_tokens=8000,
            thinking={"type": "adaptive"},
            system=REVIEWER_SYSTEM,
            messages=messages,
            tools=TOOL_DEFINITIONS,
        )

        if response.usage:
            total_input_tokens  += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens

        tool_results = []
        for block in response.content:
            if block.type == "thinking" and hasattr(block, "thinking") and block.thinking.strip():
                yield Event("thinking", block.thinking, agent="reviewer")
            elif block.type == "text" and block.text.strip():
                yield Event("text", block.text, agent="reviewer")
            elif block.type == "tool_use":
                if block.name == "write_note":
                    yield Event("note", block.input.get("note", ""), agent="reviewer")
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": "Note saved."})
                elif block.name == "submit_answer":
                    yield Event("answer", block.input.get("answer", ""), agent="reviewer",
                                meta={"explanation": block.input.get("explanation", "")})
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": "Answer recorded."})
                else:
                    preview = json.dumps(block.input)
                    if len(preview) > 400:
                        preview = preview[:400] + "..."
                    yield Event("tool_call", f"`{block.name}` — {preview}", agent="reviewer",
                                meta={"tool": block.name, "input": block.input})
                    result = execute_tool(block.name, block.input, workspace)
                    yield Event("tool_result", result, agent="reviewer",
                                meta={"tool": block.name, "input": block.input})
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})

        messages.append({"role": "assistant", "content": _blocks_to_dicts(response.content)})
        if response.stop_reason == "end_turn" or not tool_results:
            break
        messages.append({"role": "user", "content": tool_results})

    yield Event("done", "", agent="reviewer", meta={
        "input_tokens":  total_input_tokens,
        "output_tokens": total_output_tokens,
    })
