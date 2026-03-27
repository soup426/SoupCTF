# CTF Agent

An AI-powered CTF solver built with [Claude](https://anthropic.com) and [Streamlit](https://streamlit.io). Paste a challenge description, upload any files, and watch a specialized agent work through it — running real tools, reasoning about the output, and submitting answers as it finds them.

Built primarily for [NCL (National Cyber League)](https://nationalcyberleague.org/) but works with picoCTF, HTB, CTFd, and similar competitions.

---

## Features

- **Local-first solving** — uses a local Ollama model (default: `qwen2.5:14b`) for the first 8 iterations; automatically escalates to Claude when stuck or confidence is low
- **Specialist agents** — dedicated agents for crypto, forensics, web, password cracking, log analysis, network traffic, OSINT, and general challenges
- **Parallel agents** — when a challenge is ambiguous, two specialists run simultaneously in separate tabs
- **Multi-answer support** — agents submit each answer as they find it; challenges with multiple flags are handled naturally
- **Live activity log** — see the agent's reasoning and every shell command it runs as they happen
- **Notes panel** — agents record key observations in a dedicated tab as they work
- **Batch mode** — queue an entire competition's worth of challenges and run them sequentially
- **Session history** — every run is saved; browse past challenges and their answers in the sidebar
- **Wordlist manager** — upload custom wordlists or link system `rockyou.txt` for password challenges
- **Tool health check** — see which CTF tools are installed and get the install command for anything missing
- **File preview** — images render inline, PCAPs show a protocol summary, text files show a code preview before solving

---

## How It Works

### Architecture

```
┌─────────────────────────────────────┐
│           Orchestrator              │
│  (classify_challenge)               │
│  Local model first, Claude fallback │
│  Returns 1-2 categories +           │
│  strategy + first steps             │
└──────────────┬──────────────────────┘
               │
      ┌────────┴────────┐
      ▼                 ▼  (parallel when 2 categories)
  ┌────────┐      ┌──────────┐
  │ Crypto │      │ Forensics│  ← specialist agents
  └────┬───┘      └────┬─────┘
       │               │
       ▼               ▼
┌─────────────────────────────────┐
│           Tool Layer            │
│  shell · python · read_file     │
│  write_file · web_request       │
│  submit_answer · write_note     │
└─────────────────────────────────┘
```

### Agent Loop

Each specialist runs a hybrid tool-use loop:

1. The challenge description, workspace file list, strategy, and available wordlists are assembled
2. **Local model** (`qwen2.5:14b` via Ollama) handles the first 8 iterations — fast and free
3. The agent reasons and decides which tool to call
4. The tool runs locally as a subprocess in an isolated workspace directory
5. Output returns to the model; it reasons again, calls more tools, or calls `submit_answer`
6. If the local model gets stuck (3 consecutive iterations with no useful progress) or exhausts its 8 iterations, it **escalates to Claude** (`claude-opus-4-6` with adaptive thinking) automatically
7. The loop continues for up to 20 total iterations

When two categories are selected, both specialists run in parallel threads feeding into a shared event queue. The main thread reads from the queue and routes events to the correct UI tab.

### Local Model Fallback

The local model escalates to Claude when:
- It calls no tools for 3 consecutive iterations
- Every tool it calls returns an error for 3 consecutive iterations
- It exceeds `LOCAL_ITERATIONS` (default: 8)
- Ollama is unavailable

Classification also uses the local model first. If the model's confidence score (based on uncertainty language in its reasoning) is below 0.6, Claude classifies instead.

---

## Setup

### Requirements

- Python 3.12+
- An [Anthropic API key](https://console.anthropic.com/)
- [Ollama](https://ollama.com/) (optional but recommended — enables local-first solving)

### Install

```bash
git clone https://github.com/soup426/SoupCTF
cd SoupCTF
pip install -r requirements.txt
```

### Run

```bash
export ANTHROPIC_API_KEY=sk-ant-...
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### Ollama Setup (optional)

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull the default local model
ollama pull qwen2.5:14b
```

The agent detects Ollama automatically. If it's not running or the model isn't available, all solving falls back to Claude.

To use a different local model, change `LOCAL_MODEL` at the top of `agent.py`:
```python
LOCAL_MODEL = "qwen2.5:14b"   # or mistral-nemo:12b, deepseek-r1:14b, etc.
```

---

## CTF Tool Dependencies

The agent uses real system tools when they're available. Check the **Tools** panel in the sidebar to see what's installed. For a fully equipped setup on Debian/Ubuntu:

```bash
# Forensics
sudo apt install binwalk libimage-exiftool-perl steghide foremost xxd binutils file

# Steganography extras
sudo apt install stegseek          # or from https://github.com/RickdeJager/stegseek
sudo gem install zsteg

# Network
sudo apt install tshark nmap

# Password cracking
sudo apt install john hashcat
pip install hashid

# Web / Recon
sudo apt install gobuster ffuf

# Memory forensics
pip install volatility3            # binary is `vol`, not `volatility3`

# Crypto / exploitation
pip install pwntools z3-solver
```

None of these are required — the agent will work with whatever is available and fall back to Python-based approaches when shell tools are missing.

---

## Usage

### Single Challenge

1. Paste the challenge description in the left panel
2. Upload any provided files (binaries, images, PCAPs, ZIPs, `.docx`, etc.)
3. Optionally add a **hint** if you have one, or force a **category** if the auto-detect is wrong
4. Click **Solve**

The agent classifies the challenge, spins up the appropriate specialist, and streams its work live. Answers appear in the green panel at the top of the activity area as they're found. The header shows whether the local model or Claude handled classification.

**Example — crypto challenge:**
```
Challenge: We intercepted this message: "Gur synt vf fxl-NOPQ-12345678"
           Can you decode it?
```
The agent identifies this as ROT13, decodes it with Python, and submits the answer.

**Example — forensics challenge:**
```
Challenge: Something is hidden in this document. Find it.
[upload: SuperAwesomeDoc.docx]
```
The agent recognizes `.docx` as a ZIP archive, extracts it, finds the hidden file, and submits the flag.

**Example with hint:**
```
Challenge: The flag is somewhere in this binary.
Hint: try the blue channel
```
The hint is prepended to the agent's strategy, steering it toward LSB steganography in the blue channel.

### Batch Mode

Use the **Batch** tab to queue multiple challenges at once — useful during an active competition.

1. Switch to the Batch tab
2. Add each challenge: title, description, files, optional hint, optional category override
3. Click **Run All Pending**

Challenges run sequentially. Each one gets a full solve UI with answers displayed inline.

### Wordlists

For password cracking challenges, upload wordlists in the **Wordlists** sidebar panel. If you have `rockyou.txt` at `/usr/share/wordlists/rockyou.txt` (standard on Kali), click **Link system rockyou.txt** to make it available without copying it.

The agent automatically receives wordlist paths when solving a `password_cracking` challenge.

### Session History

Every completed run is saved to `~/.ctf-agent/history/` as JSON. Browse past challenges in the **History** sidebar panel. Each entry shows the timestamp, category, and all submitted answers.

---

## Project Structure

```
ctf-agent/
├── app.py            # Streamlit UI — single challenge, batch, sidebar
├── agent.py          # Agents — local LLM + Claude loop, tool definitions, orchestration
├── history.py        # Session persistence (~/.ctf-agent/history/)
├── wordlists.py      # Wordlist management (wordlists/ directory)
├── tools_check.py    # System tool availability checker
└── requirements.txt
```

### `agent.py`

**`classify_challenge(description, files)`** — Tries the local model first; falls back to Claude if confidence is low. Returns a category, reasoning, approach, and suggested first steps. File extensions (`.docx`, `.pcap`, `.log`, etc.) are injected as authoritative hints to prevent misclassification.

**`run_specialist(category, challenge, workspace, classification, wordlist_context)`** — The main agent loop. Uses the local Ollama model for the first `LOCAL_ITERATIONS` iterations, then escalates to `claude-opus-4-6` with adaptive thinking. Stuck detection escalates early if the local model makes no useful progress. Yields `Event` objects consumed by the UI.

**`run_parallel_challenges(description, workspace, classification, wordlist_context)`** — Gives each specialist its own workspace subdirectory (to prevent write conflicts), then runs them in parallel threads if there are multiple categories.

### Agent Tools

| Tool | Description |
|---|---|
| `shell` | Run any shell command in the workspace (binwalk, tshark, hashcat, unzip, etc.) |
| `python` | Execute Python 3 code (pycryptodome, sympy, z3, pwntools, and stdlib available) |
| `read_file` | Read a workspace file; hex dump mode for binary files (shows first 4096 bytes) |
| `write_file` | Write text to a workspace file |
| `web_request` | Make HTTP requests for web challenges |
| `submit_answer` | Submit a found answer with a brief explanation |
| `write_note` | Save an observation to the Notes tab |

### Specialist Categories

| Category | Focus |
|---|---|
| `crypto` | Classical ciphers, modern crypto (RSA/AES/XOR), encodings, hash cracking |
| `forensics` | File carving, steganography, metadata, Office/ZIP containers, memory forensics |
| `web` | SQLi, XSS, SSRF, LFI, auth bypass, JWT manipulation |
| `password_cracking` | Hash identification, hashcat/john dictionary attacks |
| `log_analysis` | Web server logs, anomaly detection, timeline reconstruction |
| `network` | PCAP analysis, protocol extraction, credential sniffing |
| `osint` | Username enumeration, domain research, archive.org, metadata |
| `general` | Fallback for uncategorized challenges |

---

## Cost

Classification and the first 8 iterations use the local model — free. Claude is only used when the local model escalates. A typical challenge:

- **Solved locally** (local model finds the answer): ~$0.00–0.01
- **Simple escalation** (1–3 Claude tool calls): ~$0.05–0.15
- **Medium** (5–10 Claude tool calls): ~$0.20–0.50
- **Complex** (15–20 Claude tool calls): ~$0.50–1.50

---

## Tips

- **Stuck agent**: add a hint and re-run. Even a vague hint like "it's not just base64" can unstick it.
- **Wrong category**: use the category override dropdown in Options.
- **Multi-part challenges**: the agent submits each answer as it finds it — nothing special needed.
- **Large files**: shell output is truncated at 6000 chars. For large logs or PCAPs, the agent should filter output to a new file and read that — it usually figures this out.
- **Password challenges**: add `rockyou.txt` or a competition wordlist before running. The agent uses it automatically.
- **Office files** (`.docx`, `.xlsx`, `.pptx`): treated as ZIP archives — the agent uses `unzip` to extract and inspect contents.
