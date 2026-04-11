"""
CTF Agent — Streamlit UI
Run: streamlit run app.py
"""

import queue
import re
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

import streamlit as st

import json as _json

from agent import (
    classify_challenge, run_parallel_challenges, run_chat_turn,
    run_reviewer, Event, CATEGORIES,
    LOCAL_MODEL, FALLBACK_MODEL, CLAUDE_MODELS, LOCAL_ITERATIONS, STUCK_THRESHOLD,
    LOCAL_BASE_URL, _list_local_models,
)
from history import save_session, load_sessions, clear_history
from tools_check import check_tools, tool_summary
from wordlists import (
    list_wordlists, save_wordlist, delete_wordlist,
    link_system_rockyou, get_context_string, SYSTEM_ROCKYOU, _fmt,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="CTF Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
/* Global */
[data-testid="stAppViewContainer"] { background: #0d1117; }
[data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #21262d; }
section.main > div { padding-top: 1.5rem; }

/* Typography */
h1 { font-size: 1.4rem !important; font-weight: 600 !important; color: #e6edf3 !important; margin-bottom: 0 !important; }
h2 { font-size: 1.1rem !important; font-weight: 600 !important; color: #c9d1d9 !important; }
h3 { font-size: .95rem !important; font-weight: 600 !important; color: #8b949e !important; text-transform: uppercase; letter-spacing: .06em; }
p, label, .stMarkdown { color: #c9d1d9; }

/* Answer card */
.answer-card {
    background: #0f2a0f;
    border: 1px solid #238636;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 6px 0;
}
.answer-card.suspicious {
    background: #2a1f00;
    border-color: #9e6a03;
}
.answer-index { font-size: .7rem; color: #3fb950; font-family: monospace; margin-bottom: 2px; }
.answer-index.suspicious { color: #e3b341; }
.answer-value {
    font-family: 'Courier New', monospace;
    font-size: 1.25rem;
    color: #3fb950;
    font-weight: 700;
    word-break: break-all;
}
.answer-value.suspicious { color: #e3b341; }
.answer-expl { font-size: .75rem; color: #7ee787; margin-top: 3px; }
.answer-expl.suspicious { color: #b08800; }

/* Category badge */
.cat-badge {
    display: inline-block;
    padding: 1px 8px;
    border-radius: 4px;
    font-size: .72rem;
    font-weight: 600;
    font-family: monospace;
    margin-right: 4px;
    letter-spacing: .04em;
}

/* Activity lines */
.cmd-line {
    font-family: 'Courier New', monospace;
    font-size: .82rem;
    color: #79c0ff;
    padding: 2px 8px;
    border-left: 2px solid #1f6feb;
    margin: 2px 0;
}
.note-line {
    font-size: .82rem;
    color: #e3b341;
    padding: 2px 8px;
    border-left: 2px solid #9e6a03;
    margin: 2px 0;
}
.agent-label {
    font-size: .7rem;
    font-family: monospace;
    padding: 1px 6px;
    border-radius: 3px;
    margin-right: 5px;
    vertical-align: middle;
}
.status-line { font-size: .75rem; color: #6e7681; font-style: italic; margin: 1px 0; }

/* Sidebar */
.sidebar-section { font-size: .78rem; color: #8b949e; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; margin: 12px 0 4px; }
.tool-ok  { color: #3fb950; font-size: .8rem; }
.tool-mis { color: #f85149; font-size: .8rem; }

/* Inputs */
.stTextArea textarea, .stTextInput input {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    color: #e6edf3 !important;
    border-radius: 6px !important;
}
.stButton button[kind="primary"] {
    background: #238636 !important;
    border: 1px solid #2ea043 !important;
    color: #fff !important;
    font-weight: 600 !important;
}
.stButton button[kind="primary"]:hover { background: #2ea043 !important; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AGENT_COLORS = {
    "orchestrator":      "#58a6ff",
    "crypto":            "#f0883e",
    "forensics":         "#bc8cff",
    "web":               "#ff7b72",
    "password_cracking": "#f778ba",
    "log_analysis":      "#56d364",
    "network":           "#58a6ff",
    "osint":             "#e3b341",
    "general":           "#8b949e",
    "reviewer":          "#3fb950",
}

_INPUT_PRICE  = 15.0  / 1_000_000
_OUTPUT_PRICE = 75.0  / 1_000_000


def _fmt_cost(inp: int, out: int) -> str:
    cost = inp * _INPUT_PRICE + out * _OUTPUT_PRICE
    return f"${cost:.3f}  ({inp:,} in / {out:,} out tokens)"


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _detect_flag_fmt(answer: str) -> str:
    for pat, label in [
        (r"^flag\{",    "flag{}"),
        (r"^ncl\{",     "NCL{}"),
        (r"^picoctf\{", "picoCTF{}"),
        (r"^htb\{",     "HTB{}"),
        (r"^ctf\{",     "CTF{}"),
        (r"^sky-[a-z0-9]+-[a-z0-9]+-[a-z0-9]+$", "NCL"),
    ]:
        if re.search(pat, answer, re.IGNORECASE):
            return label
    return ""


def agent_badge(agent: str) -> str:
    c = AGENT_COLORS.get(agent, "#8b949e")
    return (f'<span class="agent-label" style="background:{c}22;color:{c};border:1px solid {c}44">'
            f'{agent}</span>')


def cat_badge(cat: str) -> str:
    c = AGENT_COLORS.get(cat, "#8b949e")
    return (f'<span class="cat-badge" style="background:{c}1a;color:{c};border:1px solid {c}44">'
            f'{cat}</span>')


# ---------------------------------------------------------------------------
# Event renderer
# ---------------------------------------------------------------------------

def render_event(container, event: Event):
    tool = event.meta.get("tool", "")
    inp  = event.meta.get("input", {})
    b    = agent_badge(event.agent)

    if event.type == "thinking" and event.content.strip():
        container.expander("reasoning", expanded=False).markdown(
            f'<span style="font-size:.83rem;color:#8b949e;white-space:pre-wrap">{event.content}</span>',
            unsafe_allow_html=True,
        )
    elif event.type == "text":
        container.markdown(
            f'{b}<span style="font-size:.9rem">{event.content}</span>',
            unsafe_allow_html=True,
        )
    elif event.type == "status":
        container.markdown(f'<p class="status-line">{event.content}</p>', unsafe_allow_html=True)
    elif event.type == "analysis":
        container.markdown(
            '<div style="background:#0d2137;border:1px solid #1f6feb;border-radius:6px;'
            'padding:8px 12px;margin:4px 0;font-family:monospace;font-size:.8rem;'
            'color:#79c0ff;white-space:pre-wrap">'
            '<span style="color:#58a6ff;font-weight:700">PRE-ANALYSIS</span><br>'
            + event.content + '</div>',
            unsafe_allow_html=True,
        )
    elif event.type == "tool_call" and tool == "shell":
        cmd = inp.get("command", event.content)
        container.markdown(f'<p class="cmd-line">$ {cmd}</p>', unsafe_allow_html=True)
    elif event.type == "tool_result" and tool == "shell":
        container.expander("output", expanded=True).code(event.content, language=None)
    elif event.type == "tool_call" and tool == "python":
        first_line = inp.get("code", "").split("\n")[0][:80]
        container.markdown(
            f'<p class="cmd-line" style="color:#bc8cff;border-color:#6e40c9">python — {first_line}</p>',
            unsafe_allow_html=True,
        )
    elif event.type == "tool_result" and tool == "python":
        if event.content.strip() and event.content != "(no output)":
            container.expander("python output", expanded=False).code(event.content, language=None)
    elif event.type == "tool_call" and tool in ("read_file", "write_file"):
        op  = "read" if tool == "read_file" else "write"
        container.markdown(
            f'<p class="cmd-line" style="color:#6e7681;border-color:#30363d">{op} {inp.get("path", "?")}</p>',
            unsafe_allow_html=True,
        )
    elif event.type == "tool_call" and tool == "web_request":
        container.markdown(
            f'<p class="cmd-line" style="color:#58a6ff;border-color:#1f6feb">'
            f'{inp.get("method","GET")} {inp.get("url","?")}</p>',
            unsafe_allow_html=True,
        )
    elif event.type == "tool_result" and tool == "web_request":
        container.expander("response", expanded=False).code(event.content, language=None)
    elif event.type == "cap_warning":
        container.warning(f"{event.agent}: {event.content}")
    elif event.type == "cancelled":
        container.markdown(
            f'<p style="font-size:.8rem;color:#f0883e;margin-top:4px">{event.agent} — stopped</p>',
            unsafe_allow_html=True,
        )
    elif event.type == "done":
        meta = event.meta
        inp_tok, out_tok = meta.get("input_tokens", 0), meta.get("output_tokens", 0)
        cost_str = f"  ·  {_fmt_cost(inp_tok, out_tok)}" if inp_tok or out_tok else ""
        container.markdown(
            f'<p style="font-size:.8rem;color:#3fb950;margin-top:4px">{event.agent} done{cost_str}</p>',
            unsafe_allow_html=True,
        )
    elif event.type == "error":
        container.error(f"{event.agent}: {event.content}")


def render_file_preview(name: str, data: bytes):
    ext = Path(name).suffix.lower()
    if ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"):
        st.image(data, caption=name, use_container_width=True)
    elif ext in (".txt", ".md", ".py", ".log", ".csv", ".json", ".xml", ".html", ".c", ".h"):
        text = data.decode("utf-8", errors="replace")
        st.code(text[:2000] + ("…" if len(text) > 2000 else ""), language=None)
    elif ext in (".pcap", ".pcapng"):
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
            f.write(data)
            tmp_path = f.name
        result = subprocess.run(
            f"tshark -r {tmp_path} -z io,phs -q 2>/dev/null | head -25",
            shell=True, capture_output=True, text=True, timeout=10,
        )
        Path(tmp_path).unlink(missing_ok=True)
        st.code(result.stdout or f"{name} ({len(data):,} bytes)", language=None)
    else:
        st.caption(f"{name} — {len(data):,} bytes")


# ---------------------------------------------------------------------------
# Answers panel
# ---------------------------------------------------------------------------

def render_answers(answers: list[dict], slot=None):
    if not answers:
        return
    html = f'<p style="font-size:.72rem;color:#3fb950;font-weight:700;letter-spacing:.08em;text-transform:uppercase;margin:8px 0 4px">Answers — {len(answers)}</p>'
    for i, a in enumerate(answers):
        susp = a.get("suspicious", False)
        auto = a.get("auto_solved", False)
        s    = " suspicious" if susp else ""
        fmt  = _detect_flag_fmt(a["answer"])
        fmt_span  = f'<span style="font-size:.65rem;color:#e3b341;font-family:monospace;margin-left:6px">{fmt}</span>' if fmt else ""
        warn_span = '<span style="font-size:.65rem;color:#e3b341;margin-left:6px">⚠ verify</span>' if susp else ""
        auto_span = '<span style="font-size:.65rem;color:#58a6ff;margin-left:6px">⚡ auto</span>' if auto else ""
        expl = f'<p class="answer-expl{s}">{a["explanation"]}</p>' if a.get("explanation") else ""
        html += (f'<div class="answer-card{s}">'
                 f'<p class="answer-index{s}">#{i+1} · {a["agent"]}{fmt_span}{warn_span}{auto_span}</p>'
                 f'<p class="answer-value{s}">{a["answer"]}</p>{expl}</div>')
    if slot:
        slot.markdown(html, unsafe_allow_html=True)
    else:
        st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Core solve UI (single + batch)
# ---------------------------------------------------------------------------

def run_solve_ui(
    description: str,
    file_data: dict[str, bytes],
    force_category: str | None = None,
    hint: str | None = None,
    solve_state: dict | None = None,
) -> tuple[list[dict], list[str]]:
    import time as _time

    def _rerun():
        """Rerun at fragment scope when possible; fall back to full app rerun."""
        try:
            st.rerun(scope="fragment")
        except Exception:
            st.rerun()

    # ── Async mode ───────────────────────────────────────────────────────────
    if solve_state is not None:
        s = solve_state
        categories     = s["categories"]
        classification = s["classification"]
        answers        = s["answers"]
        notes          = s["notes"]

        # Drain solve queue
        _was_done = s["done"]
        if not s["done"]:
            sq = s["queue"]
            while True:
                try:
                    event = sq.get_nowait()
                except queue.Empty:
                    break
                if event is None:
                    s["done"] = True
                    ws = Path.home() / ".ctf-agent" / "workspaces" / s["id"]
                    if ws.exists() and any(ws.rglob("*")):
                        s["workspace_path"] = str(ws)
                    save_session(
                        s["description"], s.get("orig_files", []), categories,
                        [a["answer"] for a in answers],
                        [e.content[:200] for e in s["events"] if e.type == "text"][:10],
                    )
                    break
                if event.type == "answer":
                    if not any(a["answer"] == event.content for a in answers):
                        answers.append({"answer": event.content,
                                        "explanation": event.meta.get("explanation", ""),
                                        "agent": event.agent,
                                        "suspicious": event.meta.get("suspicious", False),
                                        "auto_solved": event.meta.get("auto_solved", False)})
                elif event.type == "analysis":
                    s["pre_analysis"] = event.meta.get("report", "")
                elif event.type == "note":
                    notes.append({"note": event.content, "agent": event.agent})
                elif event.type == "done":
                    s["total_input_tokens"]  += event.meta.get("input_tokens", 0)
                    s["total_output_tokens"] += event.meta.get("output_tokens", 0)
                    s["agent_messages"][event.agent]      = event.meta.get("messages", [])
                    s["agent_last_response"][event.agent] = event.meta.get("last_response", [])
                s["events"].append(event)

        # Drain reviewer queue
        if s.get("reviewer_active") and not s.get("reviewer_done"):
            rq = s["reviewer_queue"]
            while True:
                try:
                    event = rq.get_nowait()
                except queue.Empty:
                    break
                if event is None:
                    s["reviewer_active"] = False
                    s["reviewer_done"]   = True
                    break
                if event.type == "answer":
                    if not any(a["answer"] == event.content for a in answers):
                        answers.append({"answer": event.content,
                                        "explanation": event.meta.get("explanation", ""),
                                        "agent": event.agent,
                                        "suspicious": event.meta.get("suspicious", False),
                                        "auto_solved": event.meta.get("auto_solved", False)})
                elif event.type == "note":
                    notes.append({"note": event.content, "agent": event.agent})
                elif event.type == "done":
                    s["total_input_tokens"]  += event.meta.get("input_tokens", 0)
                    s["total_output_tokens"] += event.meta.get("output_tokens", 0)
                s["reviewer_events"].append(event)

        # Drain chat queue
        if s.get("chat_active") and not s.get("chat_done"):
            cq = s["chat_queue"]
            while True:
                try:
                    event = cq.get_nowait()
                except queue.Empty:
                    break
                if event is None:
                    s["chat_active"] = False
                    s["chat_done"]   = True
                    text_parts = [e.content for e in s["chat_events"] if e.type == "text"]
                    if text_parts:
                        s["chat_display"].append({"role": "assistant",
                                                   "content": "\n\n".join(text_parts)})
                    s["chat_events_display"].extend(
                        e for e in s["chat_events"]
                        if e.type not in ("text", "thinking", "done", "progress", "cancelled")
                    )
                    s["chat_events"] = []
                    break
                if event.type == "answer":
                    if not any(a["answer"] == event.content for a in answers):
                        answers.append({"answer": event.content,
                                        "explanation": event.meta.get("explanation", ""),
                                        "agent": event.agent,
                                        "suspicious": event.meta.get("suspicious", False),
                                        "auto_solved": event.meta.get("auto_solved", False)})
                elif event.type == "note":
                    notes.append({"note": event.content, "agent": event.agent})
                elif event.type == "done":
                    s["total_input_tokens"]  += event.meta.get("input_tokens", 0)
                    s["total_output_tokens"] += event.meta.get("output_tokens", 0)
                    cat = categories[0]
                    new_msgs = event.meta.get("messages", [])
                    if new_msgs:
                        s["agent_messages"][cat]      = new_msgs
                        s["agent_last_response"][cat] = []
                s["chat_events"].append(event)

        # Header row: categories + model + stop button
        model_used = classification.get("_model", "claude")
        model_label = LOCAL_MODEL if model_used == "local" else "claude"
        cat_html = "".join(cat_badge(c) for c in categories)
        parallel = '<span style="font-size:.72rem;color:#6e7681"> parallel</span>' if len(categories) > 1 else ""
        model_span = f'<span style="font-size:.72rem;color:#6e7681;margin-left:8px">via {model_label}</span>'

        col_hdr, col_stop = st.columns([5, 1])
        col_hdr.markdown(f'<p style="margin-bottom:2px">{cat_html}{parallel}{model_span}</p>',
                         unsafe_allow_html=True)
        col_hdr.caption(classification.get("reasoning", ""))

        if not s["done"]:
            if col_stop.button("Stop", key=f"stop_{s['id']}"):
                s["cancel"].set()
            st.info("Solving… results appear below as they arrive.", icon="⏳")

        # Per-agent status
        _mc_disp = s.get("model_config", st.session_state.model_config)
        _max_iters = 20  # run_specialist always caps at 20 total
        agent_status: dict[str, str] = {}
        agent_model: dict[str, str] = {}   # last model used per agent
        for event in s["events"]:
            if event.type == "progress":
                agent_status[event.agent] = str(event.meta.get("iteration", "?"))
            elif event.type == "status" and event.agent in categories:
                lbl = "local" if "[local" in event.content else "claude"
                agent_model[event.agent] = lbl
            elif event.type in ("done", "cancelled"):
                agent_status[event.agent] = "done" if event.type == "done" else "stopped"

        is_done = s["done"]
        cols = st.columns(len(categories))
        for i, cat in enumerate(categories):
            c        = AGENT_COLORS.get(cat, "#8b949e")
            iter_str = agent_status.get(cat, "")
            mdl      = agent_model.get(cat, "")
            final    = iter_str in ("done", "stopped", "")

            if final:
                label = iter_str or ("done" if is_done else "waiting…")
                cols[i].markdown(
                    f'<p style="font-size:.8rem;color:{c};margin:0">'
                    f'<b>{cat.replace("_"," ")}</b> — {label}</p>',
                    unsafe_allow_html=True,
                )
            else:
                mdl_tag = f' <span style="color:#6e7681">via {mdl}</span>' if mdl else ""
                cols[i].markdown(
                    f'<p style="font-size:.8rem;color:{c};margin:0">'
                    f'<b>{cat.replace("_"," ")}</b> — ⏳ iter {iter_str} / {_max_iters}{mdl_tag}</p>',
                    unsafe_allow_html=True,
                )

        # Answers
        answers_slot = st.empty()
        render_answers(answers, slot=answers_slot)

        # Tabs
        H = 460
        has_workspace = bool(s.get("workspace_path"))

        if len(categories) > 1:
            tab_labels = (["All"] + [c.replace("_", " ").title() for c in categories] +
                          ["Notes", "Review"] + (["Files"] if has_workspace else []) + ["Export"])
        else:
            tab_labels = (["Activity", "Notes", "Review"] +
                          (["Files"] if has_workspace else []) + ["Export"])

        tabs    = st.tabs(tab_labels)
        tab_idx = 0

        if len(categories) > 1:
            all_c    = tabs[tab_idx].container(height=H, border=False); tab_idx += 1
            agent_cs = {}
            for cat in categories:
                agent_cs[cat] = tabs[tab_idx].container(height=H, border=False); tab_idx += 1
        else:
            all_c    = tabs[tab_idx].container(height=H, border=False); tab_idx += 1
            agent_cs = {categories[0]: all_c}

        notes_tab  = tabs[tab_idx]; tab_idx += 1
        review_tab = tabs[tab_idx]; tab_idx += 1

        files_tab = None
        if has_workspace:
            files_tab = tabs[tab_idx]; tab_idx += 1
        export_tab = tabs[tab_idx]

        # Render events
        for event in s["events"]:
            if event.type in ("answer", "note", "progress"):
                continue
            target = agent_cs.get(event.agent, all_c)
            render_event(target, event)
            if len(categories) > 1 and target is not all_c:
                render_event(all_c, event)

        for n in notes:
            notes_tab.markdown(f'<p class="note-line">{agent_badge(n["agent"])} {n["note"]}</p>',
                               unsafe_allow_html=True)

        # Review tab
        if not s["done"] and not s.get("reviewer_active") and not s.get("reviewer_done"):
            review_tab.caption("Waiting for solve to complete…")
        elif s.get("reviewer_active") or s.get("reviewer_done"):
            rev_c = review_tab.container(height=H, border=False)
            for event in s["reviewer_events"]:
                if event.type not in ("answer", "note", "progress", "status"):
                    render_event(rev_c, event)
            for event in s["reviewer_events"]:
                if event.type == "note":
                    review_tab.markdown(
                        f'<p class="note-line">{agent_badge("reviewer")} {event.content}</p>',
                        unsafe_allow_html=True)
            if s.get("reviewer_active"):
                review_tab.caption("Reviewing…")
        else:
            review_tab.caption("Run a reviewer agent to verify answers and find missed approaches.")
            if review_tab.button("Run Review", type="secondary",
                                  use_container_width=True, key=f"rev_{s['id']}"):
                ws_path    = Path(s["workspace_path"]) if s.get("workspace_path") else Path(tempfile.mkdtemp())
                rev_cancel = threading.Event()
                rev_q      = queue.Queue()
                s["reviewer_cancel"] = rev_cancel
                s["reviewer_queue"]  = rev_q
                s["reviewer_active"] = True
                s["reviewer_done"]   = False

                def _rev_run(
                    _ch=s["description"], _cats=list(categories),
                    _ws=ws_path, _evts=list(s["events"]), _ans=list(answers),
                    _q=rev_q, _cancel=rev_cancel,
                    _mc=s.get("model_config", st.session_state.model_config),
                    _pa=s.get("pre_analysis", ""),
                ):
                    try:
                        for ev in run_reviewer(_ch, _cats, _ws, _evts, _ans, _cancel,
                                               fallback_model=_mc["fallback_model"],
                                               local_model=_mc["local_model"],
                                               pre_analysis=_pa,
                                               base_url=_mc.get("base_url", LOCAL_BASE_URL)):
                            _q.put(ev)
                    except Exception as exc:
                        _q.put(Event("error", str(exc), agent="reviewer"))
                    finally:
                        _q.put(None)

                threading.Thread(target=_rev_run, daemon=True).start()
                _rerun()

        # Files tab — build list once after solve completes; avoid rglob on every poll
        if files_tab and has_workspace:
            ws_path = Path(s["workspace_path"])
            if "_cached_file_list" not in s:
                safe_files = []
                for f in ws_path.rglob("*"):
                    try:
                        if f.is_file() and f.exists():
                            f.stat()  # verify accessible
                            safe_files.append(f)
                    except (OSError, PermissionError):
                        pass
                s["_cached_file_list"] = sorted(safe_files)
            file_list = s["_cached_file_list"]
            if file_list:
                for f in file_list:
                    rel  = str(f.relative_to(ws_path))
                    c1, c2 = files_tab.columns([4, 1])
                    c1.caption(f"`{rel}` — {_fmt_size(f.stat().st_size)}")
                    c2.download_button("Download", f.read_bytes(), file_name=f.name,
                                       key=f"dl_{s['id']}_{rel}")
            else:
                files_tab.caption("No files in workspace.")

        # Export tab
        if answers:
            lines = ["CTF ANSWERS", f"Challenge: {description[:200]}",
                     f"Category:  {', '.join(categories)}", ""]
            for i, a in enumerate(answers, 1):
                lines.append(f"#{i}: {a['answer']}")
                if a.get("explanation"):
                    lines.append(f"    {a['explanation']}")
                lines.append("")
            inp_tok = s.get("total_input_tokens", 0)
            out_tok = s.get("total_output_tokens", 0)
            if inp_tok or out_tok:
                lines.append(f"Cost: {_fmt_cost(inp_tok, out_tok)}")
            export_tab.code("\n".join(lines))
        else:
            export_tab.caption("No answers to export.")

        # Chat (after solve completes)
        if s["done"]:
            st.divider()
            st.markdown("#### Follow-up")

            # Agent selector — only shown when multiple specialists ran
            if len(categories) > 1:
                chat_cat = st.selectbox(
                    "Chat with agent",
                    options=categories,
                    format_func=lambda c: c.replace("_", " ").title(),
                    key=f"chat_agent_{s['id']}",
                )
            else:
                chat_cat = categories[0]

            for msg in s.get("chat_display", []):
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            if s.get("chat_events_display"):
                chat_hist_c = st.container()
                for event in s["chat_events_display"]:
                    render_event(chat_hist_c, event)

            if s.get("chat_active") and s.get("chat_events"):
                with st.chat_message("assistant"):
                    cur_c = st.container()
                    for event in s["chat_events"]:
                        if event.type not in ("answer", "note", "progress", "status", "done"):
                            render_event(cur_c, event)

            if not s.get("chat_active"):
                user_msg = st.chat_input(
                    "Ask a follow-up or give a new instruction…",
                    key=f"chat_{s['id']}",
                )
                if user_msg:
                    s["chat_display"].append({"role": "user", "content": user_msg})
                    s["chat_events"] = []
                    cat         = chat_cat
                    msgs        = s["agent_messages"].get(cat, [])
                    last_resp   = s["agent_last_response"].get(cat, [])
                    ws_path     = (Path(s["workspace_path"]) / cat
                                   if s.get("workspace_path") and len(categories) > 1
                                   else Path(s["workspace_path"]) if s.get("workspace_path")
                                   else Path(tempfile.mkdtemp()))
                    chat_cancel = threading.Event()
                    chat_q      = queue.Queue()
                    s["chat_cancel"] = chat_cancel
                    s["chat_queue"]  = chat_q
                    s["chat_active"] = True
                    s["chat_done"]   = False

                    def _chat_run(
                        _cat=cat, _msgs=msgs, _lr=last_resp, _msg=user_msg,
                        _ws=ws_path, _q=chat_q, _cancel=chat_cancel,
                        _mc=s.get("model_config", st.session_state.model_config),
                    ):
                        try:
                            for ev in run_chat_turn(_cat, _msgs, _lr, _msg, _ws, _cancel,
                                                    fallback_model=_mc["fallback_model"],
                                                    local_model=_mc["local_model"],
                                                    local_iterations=_mc["local_iterations"],
                                                    base_url=_mc.get("base_url", LOCAL_BASE_URL)):
                                _q.put(ev)
                        except Exception as exc:
                            _q.put(Event("error", str(exc), agent=_cat))
                        finally:
                            _q.put(None)

                    threading.Thread(target=_chat_run, daemon=True).start()
                    _rerun()

        # Auto-poll
        still_running = (
            not s["done"] or
            s.get("reviewer_active") or
            (s.get("chat_active") and not s.get("chat_done"))
        )
        if still_running:
            _time.sleep(0.15)
            _rerun()
        elif not _was_done and s["done"]:
            # Solve just completed — full page rerun so the Solve button re-enables
            st.rerun()

        return answers, categories

    # ── Synchronous (batch) ──────────────────────────────────────────────────
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        for name, data in file_data.items():
            (workspace / name).write_bytes(data)

        classifying = st.empty()
        classifying.caption("Classifying…")

        if force_category:
            classification = {
                "categories": [force_category],
                "reasoning": f"Forced to {force_category}",
                "approach": f"Solve this as a {force_category} challenge.",
                "first_steps": [],
            }
        else:
            _mc_b = st.session_state.model_config
            classification = classify_challenge(
                description, list(file_data.keys()),
                local_model=_mc_b["local_model"] or "",
                fallback_model=_mc_b["fallback_model"],
                base_url=_mc_b.get("base_url", LOCAL_BASE_URL),
            )

        classifying.empty()

        if hint:
            classification = {**classification,
                              "approach": f"[HINT]: {hint}\n\n{classification.get('approach','')}"}

        categories   = classification["categories"]
        wordlist_ctx = get_context_string() if "password_cracking" in categories else ""

        cat_html = "".join(cat_badge(c) for c in categories)
        parallel = '<span style="font-size:.72rem;color:#6e7681"> parallel</span>' if len(categories) > 1 else ""
        st.markdown(f'<p style="margin-bottom:2px">{cat_html}{parallel}</p>', unsafe_allow_html=True)
        st.caption(classification.get("reasoning", ""))

        status_slots: dict[str, object] = {}
        cols = st.columns(len(categories))
        for i, cat in enumerate(categories):
            c = AGENT_COLORS.get(cat, "#8b949e")
            status_slots[cat] = cols[i].empty()
            status_slots[cat].markdown(
                f'<p style="font-size:.75rem;color:{c}">{cat} — waiting</p>',
                unsafe_allow_html=True,
            )

        answers_slot = st.empty()

        H = 460
        if len(categories) > 1:
            tab_labels = ["All"] + [c.replace("_", " ").title() for c in categories] + ["Notes", "Export"]
        else:
            tab_labels = ["Activity", "Notes", "Export"]

        tabs = st.tabs(tab_labels)

        if len(categories) > 1:
            all_c    = tabs[0].container(height=H, border=False)
            agent_cs = {cat: tabs[i + 1].container(height=H, border=False) for i, cat in enumerate(categories)}
            notes_c  = tabs[len(categories) + 1].container()
            export_c = tabs[len(categories) + 2].container()
        else:
            all_c    = tabs[0].container(height=H, border=False)
            agent_cs = {categories[0]: all_c}
            notes_c  = tabs[1].container()
            export_c = tabs[2].container()

        answers:     list[dict] = []
        notes:       list[dict] = []
        text_events: list[str]  = []
        total_input_tokens  = 0
        total_output_tokens = 0

        _mc = st.session_state.model_config
        for event in run_parallel_challenges(
            description, workspace, classification, wordlist_ctx,
            local_model=_mc["local_model"] or "",
            fallback_model=_mc["fallback_model"],
            local_iterations=_mc["local_iterations"],
            stuck_threshold=_mc["stuck_threshold"],
            base_url=_mc.get("base_url", LOCAL_BASE_URL),
        ):
            if event.agent in status_slots:
                c = AGENT_COLORS.get(event.agent, "#8b949e")
                if event.type == "progress":
                    n = event.meta.get("iteration", "?")
                    status_slots[event.agent].markdown(
                        f'<p style="font-size:.75rem;color:{c}">{event.agent} — iter {n}/20</p>',
                        unsafe_allow_html=True,
                    )
                elif event.type in ("done", "cancelled"):
                    label = "done" if event.type == "done" else "stopped"
                    status_slots[event.agent].markdown(
                        f'<p style="font-size:.75rem;color:{c}">{event.agent} — {label}</p>',
                        unsafe_allow_html=True,
                    )

            if event.type == "done":
                total_input_tokens  += event.meta.get("input_tokens", 0)
                total_output_tokens += event.meta.get("output_tokens", 0)

            if event.type == "answer":
                if not any(a["answer"] == event.content for a in answers):
                    answers.append({
                        "answer":      event.content,
                        "explanation": event.meta.get("explanation", ""),
                        "agent":       event.agent,
                        "suspicious":  event.meta.get("suspicious", False),
                    })
                    render_answers(answers, slot=answers_slot)
                continue

            if event.type == "note":
                notes.append({"note": event.content, "agent": event.agent})
                notes_c.markdown(
                    f'<p class="note-line">{agent_badge(event.agent)} {event.content}</p>',
                    unsafe_allow_html=True,
                )
                continue

            if event.type in ("progress", "status"):
                continue

            if event.type == "text":
                text_events.append(event.content[:200])

            target = agent_cs.get(event.agent, all_c)
            render_event(target, event)
            if len(categories) > 1 and target is not all_c:
                render_event(all_c, event)

        lines = ["CTF ANSWERS", f"Challenge: {description[:200]}",
                 f"Category:  {', '.join(categories)}", ""]
        if answers:
            for i, a in enumerate(answers, 1):
                lines.append(f"#{i}: {a['answer']}")
                if a.get("explanation"):
                    lines.append(f"    {a['explanation']}")
                lines.append("")
        if total_input_tokens or total_output_tokens:
            lines.append(f"Cost: {_fmt_cost(total_input_tokens, total_output_tokens)}")
        if answers:
            export_c.code("\n".join(lines))
        else:
            export_c.caption("No answers to export.")

        save_session(
            description, list(file_data.keys()), categories,
            [a["answer"] for a in answers], text_events,
        )
        return answers, categories


# ---------------------------------------------------------------------------
# Activity panel fragment — isolates polling reruns from the rest of the page
# ---------------------------------------------------------------------------

@st.fragment
def _activity_panel():
    s = st.session_state._solve
    if s:
        answers, _ = run_solve_ui(s["description"], {}, solve_state=s)
        if s["done"] and not answers:
            st.warning("No answers submitted. Try adding a hint, forcing a different category, or solving manually.")
    else:
        st.caption("Enter a challenge description and click Solve.")


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

_CONFIG_FILE = Path.home() / ".ctf-agent" / "config.json"


def _load_config() -> dict:
    try:
        return _json.loads(_CONFIG_FILE.read_text())
    except Exception:
        return {}


def _save_config(cfg: dict):
    _CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    _CONFIG_FILE.write_text(_json.dumps(cfg, indent=2))


if "batch_queue" not in st.session_state:
    st.session_state.batch_queue = []
if "_solve" not in st.session_state:
    st.session_state._solve = None
if "model_config" not in st.session_state:
    _saved = _load_config()
    st.session_state.model_config = {
        "local_model":      _saved.get("local_model", LOCAL_MODEL),
        "fallback_model":   _saved.get("fallback_model", FALLBACK_MODEL),
        "local_iterations": _saved.get("local_iterations", LOCAL_ITERATIONS),
        "stuck_threshold":  _saved.get("stuck_threshold", STUCK_THRESHOLD),
        "base_url":         _saved.get("base_url", LOCAL_BASE_URL),
    }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## CTF Agent")

    # Tool health
    avail, total = tool_summary()
    with st.expander(f"Tools — {avail}/{total} available", expanded=avail < total):
        tools = check_tools()
        by_cat: dict[str, list] = {}
        for t in tools:
            by_cat.setdefault(t["category"], []).append(t)
        for cat, group in sorted(by_cat.items()):
            st.markdown(f"**{cat}**")
            for t in group:
                cls  = "tool-ok" if t["available"] else "tool-mis"
                mark = "+" if t["available"] else "-"
                inst = f"  `{t['install']}`" if not t["available"] else ""
                st.markdown(
                    f'<span class="{cls}">[{mark}] {t["name"]}{inst}</span>',
                    unsafe_allow_html=True,
                )

    # Models
    with st.expander("Models", expanded=True):
        sel_url = st.text_input(
            "Ollama URL",
            value=st.session_state.model_config.get("base_url", LOCAL_BASE_URL),
            help="Base URL for the Ollama OpenAI-compatible API (e.g. http://10.0.0.161:11434/v1)",
        )
        _ollama_models = _list_local_models(sel_url)
        _local_opts    = ["none (Claude only)"] + _ollama_models
        _cur_local     = st.session_state.model_config["local_model"] or "none (Claude only)"
        _local_idx     = _local_opts.index(_cur_local) if _cur_local in _local_opts else 0

        sel_local = st.selectbox(
            "Local model (first)", _local_opts, index=_local_idx,
            help="Ollama model used for early iterations. Set to 'none' to always use Claude.",
        )
        sel_claude = st.selectbox(
            "Claude fallback (last resort)", CLAUDE_MODELS,
            index=CLAUDE_MODELS.index(st.session_state.model_config["fallback_model"])
                  if st.session_state.model_config["fallback_model"] in CLAUDE_MODELS else 0,
            help="Claude model used when local model is unavailable or stuck.",
        )
        sel_iters = st.slider(
            "Local iterations", 0, 20,
            value=st.session_state.model_config["local_iterations"],
            help="How many iterations to try locally before allowing escalation.",
        )
        sel_stuck = st.slider(
            "Escalate after N stuck iters", 1, 10,
            value=st.session_state.model_config["stuck_threshold"],
            help="Consecutive stuck iterations before escalating to Claude.",
        )
        _new_mc = {
            "local_model":      None if sel_local == "none (Claude only)" else sel_local,
            "fallback_model":   sel_claude,
            "local_iterations": sel_iters,
            "stuck_threshold":  sel_stuck,
            "base_url":         sel_url or LOCAL_BASE_URL,
        }
        if _new_mc != st.session_state.model_config:
            st.session_state.model_config = _new_mc
            _save_config(_new_mc)
        mc = st.session_state.model_config
        if mc["local_model"]:
            st.caption(f"**{mc['local_model']}** → stuck ×{mc['stuck_threshold']} → **{mc['fallback_model']}**")
        else:
            st.caption(f"Claude only: **{mc['fallback_model']}**")

    # Wordlists
    with st.expander("Wordlists", expanded=False):
        wls = list_wordlists()
        if wls:
            for wl in wls:
                ca, cb = st.columns([3, 1])
                ca.caption(f"**{wl['name']}**  \n{wl['lines']:,} lines · {_fmt(wl['size'])}")
                if cb.button("x", key=f"del_{wl['name']}", help="Delete"):
                    delete_wordlist(wl["name"])
                    st.rerun()
        else:
            st.caption("No wordlists yet.")
        st.divider()
        uploaded_wl = st.file_uploader("Upload .txt wordlist", type=["txt"], key="wl_upload",
                                        label_visibility="collapsed")
        if uploaded_wl:
            save_wordlist(uploaded_wl.name, uploaded_wl.read())
            st.success(f"Saved {uploaded_wl.name}")
            st.rerun()
        if SYSTEM_ROCKYOU.exists():
            if st.button("Link system rockyou.txt", use_container_width=True):
                if link_system_rockyou():
                    st.success("Linked!")
                    st.rerun()
        else:
            st.caption("rockyou.txt not found at /usr/share/wordlists/")

    # History
    st.markdown("### History")
    sessions = load_sessions()
    if not sessions:
        st.caption("No sessions yet.")
    else:
        if st.button("Clear history", use_container_width=True):
            clear_history()
            st.rerun()
        for s_idx, s in enumerate(sessions[:20]):
            ts      = s.get("timestamp", "")[:16].replace("T", " ")
            has_ans = bool(s.get("answers") or s.get("flag"))
            cats    = ", ".join(s.get("categories", []))
            desc    = s.get("description", "")[:50] + ("…" if len(s.get("description", "")) > 50 else "")
            label   = f"{'*' if has_ans else ' '} {ts}  {cats}"
            with st.expander(label, expanded=False):
                st.caption(desc)
                for ans in (s.get("answers") or ([s["flag"]] if s.get("flag") else [])):
                    st.code(ans)
                if s.get("summary"):
                    st.markdown(
                        f'<p style="font-size:.75rem;color:#8b949e">{s["summary"][:300]}</p>',
                        unsafe_allow_html=True,
                    )
                if s.get("description"):
                    if st.button("Re-run", key=f"rerun_{s_idx}_{ts}", use_container_width=True):
                        st.session_state["challenge_desc"]     = s["description"]
                        st.session_state["challenge_question"] = ""
                        st.session_state._solve = None
                        st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

st.markdown("# CTF Agent")
st.caption("NCL · picoCTF · HTB · and more")

tab_single, tab_batch = st.tabs(["Solve", "Batch"])

# ===========================================================================
# Single challenge tab
# ===========================================================================

with tab_single:
    left, right = st.columns([1, 2], gap="large")

    with left:
        st.markdown("### Challenge")
        description = st.text_area(
            "Description",
            height=140,
            placeholder="Paste the challenge description, story, or context here…",
            key="challenge_desc",
        )
        question = st.text_area(
            "Question",
            height=80,
            placeholder="What specifically are you trying to find? (optional)",
            key="challenge_question",
        )

        # Combine into full prompt sent to the agent
        if question.strip():
            full_description = f"{description.strip()}\n\nQuestion: {question.strip()}"
        else:
            full_description = description.strip()

        uploaded_files = st.file_uploader(
            "files", accept_multiple_files=True, label_visibility="collapsed",
        )

        if uploaded_files:
            with st.expander(f"{len(uploaded_files)} file(s)", expanded=True):
                for uf in uploaded_files:
                    data = uf.read(); uf.seek(0)
                    st.markdown(f"**{uf.name}**")
                    render_file_preview(uf.name, data)

        st.markdown("### Options")
        hint = st.text_input("Hint", placeholder="Optional — e.g. 'try the blue channel LSB'")
        force_cat = st.selectbox(
            "Category override",
            ["(auto-detect)"] + CATEGORIES,
            label_visibility="collapsed",
        )
        force_category = None if force_cat == "(auto-detect)" else force_cat

        s = st.session_state._solve
        is_running = s is not None and not s["done"]
        solve_btn = st.button(
            "Solve", type="primary",
            use_container_width=True,
            disabled=not description.strip() or is_running,
        )

    with right:
        st.markdown("### Activity")

        if solve_btn and description.strip():
            file_data: dict[str, bytes] = {}
            for uf in (uploaded_files or []):
                uf.seek(0)
                file_data[uf.name] = uf.read()

            cl_slot = st.empty()
            cl_slot.caption("Classifying…")

            if force_category:
                classification = {
                    "categories": [force_category],
                    "reasoning": f"Forced to {force_category}",
                    "approach": f"Solve this as a {force_category} challenge.",
                    "first_steps": [],
                }
            else:
                mc = st.session_state.model_config
                classification = classify_challenge(
                    full_description, list(file_data.keys()),
                    local_model=mc["local_model"] or "",
                    fallback_model=mc["fallback_model"],
                    base_url=mc.get("base_url", LOCAL_BASE_URL),
                )

            if hint:
                classification = {**classification,
                                   "approach": f"[HINT]: {hint}\n\n{classification.get('approach','')}"}

            cl_slot.empty()
            categories   = classification["categories"]
            wordlist_ctx = get_context_string() if "password_cracking" in categories else ""
            solve_id     = str(uuid.uuid4())[:8]
            cancel       = threading.Event()
            q: queue.Queue = queue.Queue()
            mc = st.session_state.model_config

            def _bg_run(
                _desc=full_description, _fd=file_data, _cls=classification,
                _wl=wordlist_ctx, _q=q, _cancel=cancel, _sid=solve_id,
                _mc=mc,
            ):
                import shutil as _shutil
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        workspace = Path(tmp)
                        for name, data in _fd.items():
                            (workspace / name).write_bytes(data)
                        for event in run_parallel_challenges(
                            _desc, workspace, _cls, _wl, _cancel,
                            local_model=_mc["local_model"] or "",
                            fallback_model=_mc["fallback_model"],
                            local_iterations=_mc["local_iterations"],
                            stuck_threshold=_mc["stuck_threshold"],
                            base_url=_mc.get("base_url", LOCAL_BASE_URL),
                        ):
                            _q.put(event)
                        ws_dest = Path.home() / ".ctf-agent" / "workspaces" / _sid
                        ws_dest.mkdir(parents=True, exist_ok=True)
                        for f in workspace.rglob("*"):
                            if f.is_file():
                                rel  = f.relative_to(workspace)
                                dest = ws_dest / rel
                                dest.parent.mkdir(parents=True, exist_ok=True)
                                _shutil.copy2(f, dest)
                except Exception as exc:
                    _q.put(Event("error", str(exc), agent="orchestrator"))
                finally:
                    _q.put(None)

            import threading as _threading
            _threading.Thread(target=_bg_run, daemon=True).start()

            st.session_state._solve = {
                "id":                  solve_id,
                "description":         full_description,
                "orig_files":          list(file_data.keys()),
                "queue":               q,
                "cancel":              cancel,
                "events":              [],
                "answers":             [],
                "notes":               [],
                "categories":          categories,
                "classification":      classification,
                "wordlist_ctx":        wordlist_ctx,
                "done":                False,
                "workspace_path":      None,
                "total_input_tokens":  0,
                "total_output_tokens": 0,
                "agent_messages":      {},
                "agent_last_response": {},
                "reviewer_events":     [],
                "reviewer_active":     False,
                "reviewer_done":       False,
                "reviewer_queue":      None,
                "reviewer_cancel":     None,
                "chat_display":        [],
                "chat_events":         [],
                "chat_events_display": [],
                "chat_active":         False,
                "chat_done":           True,
                "chat_queue":          None,
                "chat_cancel":         None,
                "model_config":        mc,
                "pre_analysis":        "",
            }
            st.rerun()

        _activity_panel()


# ===========================================================================
# Batch mode tab
# ===========================================================================

with tab_batch:
    add_col, queue_col = st.columns([1, 2], gap="large")

    with add_col:
        st.markdown("### Add Challenge")
        b_title = st.text_input("Title", placeholder="e.g. Hidden in Plain Sight")
        b_desc  = st.text_area("Description", height=140, label_visibility="collapsed",
                                placeholder="Challenge description…")
        b_files = st.file_uploader("Files", accept_multiple_files=True, key="batch_upload",
                                    label_visibility="collapsed")
        b_hint  = st.text_input("Hint", key="batch_hint", placeholder="Optional hint")
        b_cat   = st.selectbox("Category override", ["(auto-detect)"] + CATEGORIES,
                                key="batch_cat", label_visibility="collapsed")

        if st.button("Add to Queue", use_container_width=True, disabled=not b_desc.strip()):
            st.session_state.batch_queue.append({
                "id":          str(uuid.uuid4())[:8],
                "title":       b_title or f"Challenge {len(st.session_state.batch_queue) + 1}",
                "description": b_desc,
                "files":       {uf.name: uf.read() for uf in (b_files or [])},
                "hint":        b_hint or None,
                "force_cat":   None if b_cat == "(auto-detect)" else b_cat,
                "status":      "pending",
                "answers":     [],
                "categories":  [],
            })
            st.rerun()

    with queue_col:
        st.markdown("### Queue")
        q = st.session_state.batch_queue

        if not q:
            st.caption("No challenges queued.")
        else:
            pending = [c for c in q if c["status"] == "pending"]
            done    = [c for c in q if c["status"] == "done"]
            st.caption(f"{len(q)} total · {len(pending)} pending · {len(done)} done")

            btn_col1, btn_col2 = st.columns(2)
            run_all   = btn_col1.button("Run All Pending", type="primary",
                                         use_container_width=True, disabled=not pending)
            clear_all = btn_col2.button("Clear Queue", use_container_width=True)

            if clear_all:
                st.session_state.batch_queue = []
                st.rerun()

            st.divider()

            for i, ch in enumerate(q):
                status_labels = {"pending": "pending", "running": "running", "done": "done", "failed": "failed"}
                n_ans = len(ch["answers"])
                cats  = ", ".join(ch["categories"]) or "—"
                ca, cb = st.columns([4, 1])
                ca.markdown(
                    f"**{ch['title']}**  "
                    f"<span style='font-size:.75rem;color:#8b949e'>{status_labels.get(ch['status'],'?')} · {cats} · {n_ans} answer(s)</span>",
                    unsafe_allow_html=True,
                )
                if cb.button("x", key=f"rm_{ch['id']}"):
                    st.session_state.batch_queue.pop(i)
                    st.rerun()

                if ch["answers"]:
                    for a in ch["answers"]:
                        st.code(a["answer"])

            if run_all:
                st.divider()
                st.markdown("### Results")
                for ch in st.session_state.batch_queue:
                    if ch["status"] != "pending":
                        continue
                    ch["status"] = "running"
                    st.markdown(f"#### {ch['title']}")
                    answers, run_cats = run_solve_ui(
                        ch["description"], ch["files"],
                        force_category=ch.get("force_cat"),
                        hint=ch.get("hint"),
                    )
                    ch["answers"]    = answers
                    ch["status"]     = "done" if answers else "failed"
                    ch["categories"] = run_cats
