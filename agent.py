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

client = anthropic.Anthropic()

MODEL = "claude-opus-4-6"
MAX_OUTPUT_CHARS = 6000

# Sentinel for parallel worker completion
_DONE = object()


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
                lines, preview = [], min(len(data), 512)
                for i in range(0, preview, 16):
                    chunk = data[i:i+16]
                    lines.append(
                        f"{i:08x}  "
                        f"{' '.join(f'{b:02x}' for b in chunk):<48}  "
                        f"{''.join(chr(b) if 32 <= b < 127 else '.' for b in chunk)}"
                    )
                out = "\n".join(lines)
                if len(data) > 512:
                    out += f"\n... ({len(data)} bytes total, showing first 512)"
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
Memory: volatility pslist/filescan/dumpfiles.""",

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

Challenge: {description}
Files: {files_str}

Return only the JSON object."""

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
        # Validate and sanitize
        cats = [c for c in cats if c in CATEGORIES][:2]
        if not cats:
            cats = ["general"]
        result["categories"] = cats
        return result
    except (json.JSONDecodeError, KeyError):
        return {
            "categories": ["general"],
            "reasoning": "Fallback: could not parse classification",
            "approach": "Systematic analysis starting with file type and strings.",
            "first_steps": ["file *", "strings *"]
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

    for iteration in range(20):
        yield Event("progress", str(iteration + 1), agent=category, meta={"iteration": iteration + 1})
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            system=system,
            messages=messages,
            tools=TOOL_DEFINITIONS,
        )

        tool_results = []

        for block in response.content:
            if block.type == "thinking" and block.thinking.strip():
                yield Event("thinking", block.thinking, agent=category)

            elif block.type == "text" and block.text.strip():
                yield Event("text", block.text, agent=category)

            elif block.type == "tool_use":
                if block.name == "write_note":
                    yield Event("note", block.input.get("note", ""), agent=category)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": "Note saved.",
                    })
                elif block.name == "submit_answer":
                    # Emit answer event — handled separately in UI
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
                    preview = json.dumps(block.input)
                    if len(preview) > 400:
                        preview = preview[:400] + "..."
                    yield Event(
                        "tool_call",
                        f"`{block.name}` — {preview}",
                        agent=category,
                        meta={"tool": block.name}
                    )
                    result = execute_tool(block.name, block.input, workspace)
                    yield Event("tool_result", result, agent=category, meta={"tool": block.name})
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

        if response.stop_reason == "end_turn":
            break

        if tool_results:
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})
        else:
            break

    yield Event("done", "", agent=category)


# ---------------------------------------------------------------------------
# Parallel orchestration
# ---------------------------------------------------------------------------

def run_parallel_challenges(
    description: str,
    workspace: Path,
    classification: dict,
    wordlist_context: str = "",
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
            classification, wordlist_context
        )
        return

    # Parallel: threads → queue → main thread yields
    q: queue.Queue = queue.Queue()

    def worker(cat: str):
        try:
            for event in run_specialist(
                cat, description, agent_workspaces[cat],
                classification, wordlist_context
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
