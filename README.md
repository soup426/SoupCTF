# CTF Agent

An AI-powered CTF solver built with [Claude](https://anthropic.com) and [Streamlit](https://streamlit.io). Paste a challenge description, upload any files, and watch a specialized agent work through it — running real tools, reasoning about the output, and submitting answers as it finds them.

Built primarily for [NCL (National Cyber League)](https://nationalcyberleague.org/) but works with picoCTF, HTB, CTFd, and similar competitions.

---

## Features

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
┌─────────────────────────────────┐
│         Orchestrator            │
│  (classify_challenge)           │
│  Fast single Claude call —      │
│  returns 1-2 categories +       │
│  strategy + first steps         │
└────────────┬────────────────────┘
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

Each specialist runs a tool-use loop powered by `claude-opus-4-6` with adaptive thinking:

1. Claude receives the challenge description, workspace file list, strategy from the orchestrator, and any available wordlists
2. Claude reasons (thinking block, shown collapsed in the UI) and decides which tool to call
3. The tool runs locally as a subprocess in an isolated workspace directory
4. Output returns to Claude; it reasons again, calls more tools, or calls `submit_answer`
5. The loop continues for up to 20 iterations or until `end_turn`

When two categories are selected, both specialists run in parallel threads feeding into a shared event queue. The main thread reads from the queue and routes events to the correct UI tab.

### Display Filter

The activity log only shows three things to keep it readable:
- **Agent reasoning** — Claude's narration as it works
- **Shell commands** — shown as `$ command`
- **Shell output** — shown in a collapsible code block

Python execution, file reads, and web requests are intentionally hidden. All answers appear in the prominent answer panel regardless of how they were found.

---

## Setup

### Requirements

- Python 3.12+
- An [Anthropic API key](https://console.anthropic.com/)

### Install

```bash
git clone https://github.com/yourusername/ctf-agent
cd ctf-agent
pip install -r requirements.txt
```

### Run

```bash
export ANTHROPIC_API_KEY=sk-ant-...
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## CTF Tool Dependencies

The agent uses real system tools when they're available. Check the **🔧 Tools** panel in the sidebar to see what's installed. For a fully equipped setup on Debian/Ubuntu:

```bash
# Forensics
sudo apt install binwalk exiftool steghide foremost xxd binutils file

# Network
sudo apt install tshark

# Password cracking
sudo apt install john hashcat
pip install hashid

# Web / Recon
sudo apt install nmap gobuster

# Steganography extras
gem install zsteg
# stegseek: https://github.com/RickdeJager/stegseek/releases

# Memory forensics
pip install volatility3
```

None of these are required — the agent will work with whatever is available and fall back to Python-based approaches when shell tools are missing.

---

## Usage

### Single Challenge

1. Paste the challenge description in the left panel
2. Upload any provided files (binaries, images, PCAPs, ZIPs, etc.)
3. Optionally add a **hint** if you have one, or force a **category** if the auto-detect is wrong
4. Click **Solve Challenge**

The agent classifies the challenge, spins up the appropriate specialist, and streams its work live. Answers appear in the green panel at the top of the activity area as they're found.

**Example — crypto challenge:**
```
Challenge: We intercepted this message: "Gur synt vf fxl-NOPQ-12345678"
           Can you decode it?
```
The agent identifies this as a Caesar/ROT13 cipher, decodes it with Python, and submits the answer.

**Example — forensics challenge:**
```
Challenge: Something is hidden in this image. Find it.
[upload: suspicious.png]
```
The agent runs `file`, `strings`, `binwalk`, and `exiftool`, identifies steganography, extracts the hidden data, and submits the flag.

**Example with hint:**
```
Challenge: The flag is somewhere in this binary.
Hint: try the blue channel
```
The hint is prepended to the agent's strategy, steering it toward LSB steganography in the blue channel.

### Batch Mode

Use the **📋 Batch Mode** tab to queue multiple challenges at once — useful during an active competition.

1. Switch to the Batch Mode tab
2. Add each challenge: title, description, files, optional hint, optional category override
3. Click **▶ Run All Pending**

Challenges run sequentially. Each one gets a full solve UI with answers displayed inline. Results persist in the session.

### Wordlists

For password cracking challenges, upload wordlists in the **📚 Wordlists** sidebar panel. If you have `rockyou.txt` installed at `/usr/share/wordlists/rockyou.txt` (standard on Kali), click **🔗 Link system rockyou.txt** to make it available without copying it.

The agent automatically receives the paths to available wordlists when solving a `password_cracking` challenge.

### Session History

Every completed run is saved to `~/.ctf-agent/history/` as JSON. Browse past challenges in the **🕐 History** sidebar panel. Each entry shows the timestamp, category, and all submitted answers.

---

## Project Structure

```
ctf-agent/
├── app.py            # Streamlit UI — single challenge tab, batch tab, sidebar
├── agent.py          # Claude agents — tool definitions, specialist loop, parallel orchestration
├── history.py        # Session persistence (~/.ctf-agent/history/)
├── wordlists.py      # Wordlist management (wordlists/ directory)
├── tools_check.py    # System tool availability checker
└── requirements.txt
```

### `agent.py`

**`classify_challenge(description, files)`** — Single fast Claude call (no tools) that returns a category, reasoning, approach, and suggested first steps. Returns 1–2 categories when the challenge is genuinely ambiguous.

**`run_specialist(category, challenge, workspace, classification, wordlist_context)`** — The main agent loop. Runs `claude-opus-4-6` with adaptive thinking in a tool-use loop for up to 20 iterations. Yields `Event` objects that the UI consumes.

**`run_parallel_challenges(description, workspace, classification, wordlist_context)`** — Gives each specialist its own workspace subdirectory (to prevent write conflicts), then runs them in parallel threads if there are multiple categories. Events from all agents flow through a single `queue.Queue` back to the main thread.

### Agent Tools

| Tool | Description |
|---|---|
| `shell` | Run any shell command in the workspace (binwalk, tshark, hashcat, etc.) |
| `python` | Execute Python 3 code (pycryptodome, sympy, and stdlib available) |
| `read_file` | Read a workspace file; optional hex dump mode for binary files |
| `write_file` | Write text to a workspace file |
| `web_request` | Make HTTP requests for web challenges |
| `submit_answer` | Submit a found answer with a brief explanation |
| `write_note` | Save an observation to the Notes tab |

### Specialist Categories

| Category | Focus |
|---|---|
| `crypto` | Classical ciphers, modern crypto (RSA/AES/XOR), encodings, hash cracking |
| `forensics` | File carving, steganography, metadata, memory forensics |
| `web` | SQLi, XSS, SSRF, LFI, auth bypass, JWT manipulation |
| `password_cracking` | Hash identification, hashcat/john dictionary attacks |
| `log_analysis` | Web server logs, anomaly detection, timeline reconstruction |
| `network` | PCAP analysis, protocol extraction, credential sniffing |
| `osint` | Username enumeration, domain research, archive.org, metadata |
| `general` | Fallback for uncategorized challenges |

---

## Cost

Each challenge run uses `claude-opus-4-6` for both classification and the specialist loop. A typical challenge costs roughly:

- **Simple** (1–3 tool calls): ~$0.05–0.15
- **Medium** (5–10 tool calls): ~$0.20–0.50
- **Complex** (15–20 tool calls): ~$0.50–1.50

Parallel runs (two specialists) cost roughly double. The classification step is cheap (<$0.01) regardless.

---

## Tips

- **Stuck agent**: add a hint in the Options section and re-run. Even a vague hint like "it's not just base64" can unstick it.
- **Wrong category**: use the category override dropdown. The orchestrator occasionally misclassifies challenges with minimal description.
- **Multi-part challenges**: the agent submits each answer as it finds it — you don't need to do anything special.
- **Large files**: the shell tool truncates output at 6000 chars. For very large log files or PCAPs, the agent should write filtered output to a new file and read that instead. It usually figures this out on its own.
- **Password challenges**: add `rockyou.txt` or a competition-specific wordlist before running. The agent will use it automatically.
