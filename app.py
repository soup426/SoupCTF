"""
CTF Agent — Streamlit UI
Run: streamlit run app.py
"""

import subprocess
import tempfile
import uuid
from pathlib import Path

import streamlit as st

from agent import classify_challenge, run_parallel_challenges, Event, CATEGORIES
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
    page_icon="🚩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
.answers-header {
    font-size:.78em; color:#22c55e; font-weight:700;
    letter-spacing:1px; text-transform:uppercase; margin:10px 0 4px;
}
.answer-box {
    background:linear-gradient(135deg,#0d2b0d,#0f3d0f);
    border:2px solid #00ff41; border-radius:8px;
    padding:12px 18px; margin:6px 0;
    box-shadow:0 0 12px rgba(0,255,65,.2);
}
.answer-num  { font-size:.7em; color:#4ade80; font-family:monospace; margin-bottom:2px; }
.answer-value {
    font-family:'Courier New',monospace; font-size:1.45em;
    color:#00ff41; font-weight:bold; letter-spacing:1.5px; word-break:break-all;
}
.answer-expl { font-size:.77em; color:#6ee77b; margin-top:4px; font-style:italic; }
.badge {
    display:inline-block; padding:1px 7px; border-radius:4px;
    font-size:.72em; font-weight:700; margin-right:5px;
    vertical-align:middle; font-family:monospace; letter-spacing:.5px;
}
.tool-line {
    font-family:'Courier New',monospace; font-size:.87em; color:#58a6ff;
    padding:3px 8px; border-left:3px solid #58a6ff40; margin:2px 0;
}
.note-line {
    font-size:.85em; color:#fbbf24;
    padding:4px 8px; border-left:3px solid #fbbf2440; margin:3px 0;
}
.tool-ok  { color:#22c55e; font-size:.82em; }
.tool-mis { color:#ef4444; font-size:.82em; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COLORS = {
    "orchestrator":      "#22c55e",
    "crypto":            "#f97316",
    "forensics":         "#a78bfa",
    "web":               "#ef4444",
    "password_cracking": "#ec4899",
    "log_analysis":      "#14b8a6",
    "network":           "#3b82f6",
    "osint":             "#eab308",
    "general":           "#94a3b8",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def badge(agent: str) -> str:
    c = COLORS.get(agent, "#94a3b8")
    return (f'<span class="badge" style="background:{c}22;color:{c};'
            f'border:1px solid {c}40">{agent}</span>')


def render_event(container, event: Event):
    """Render reasoning, shell commands, shell output, done, errors only."""
    tool = event.meta.get("tool", "")
    b = badge(event.agent)

    if event.type == "text":
        container.markdown(
            f'{b}<span style="font-size:.93em">{event.content}</span>',
            unsafe_allow_html=True,
        )
    elif event.type == "tool_call" and tool == "shell":
        try:
            import json as _j
            cmd = _j.loads(event.content.split("— ", 1)[1]).get("command", event.content)
        except Exception:
            cmd = event.content
        container.markdown(f'<p class="tool-line">$ {cmd}</p>', unsafe_allow_html=True)
    elif event.type == "tool_result" and tool == "shell":
        container.expander("output", expanded=True).code(event.content, language=None)
    elif event.type == "done":
        container.markdown(
            f'<p style="font-size:.82em;color:#4ade80;margin-top:6px">✅ {event.agent} — finished</p>',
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
# Core solve function (shared by single + batch modes)
# ---------------------------------------------------------------------------

def run_solve_ui(
    description: str,
    file_data: dict[str, bytes],
    force_category: str | None = None,
    hint: str | None = None,
) -> list[dict]:
    """
    Runs the full solve flow, rendering output into the current Streamlit context.
    Returns list of answer dicts: [{answer, explanation, agent}]
    """
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        for name, data in file_data.items():
            (workspace / name).write_bytes(data)

        # ── Classify ────────────────────────────────────────────────────
        classifying = st.empty()
        classifying.info("🔍 Classifying…")

        if force_category:
            classification = {
                "categories": [force_category],
                "reasoning": f"Manually forced to {force_category}",
                "approach": f"Solve this as a {force_category} challenge.",
                "first_steps": [],
            }
        else:
            classification = classify_challenge(description, list(file_data.keys()))

        classifying.empty()

        if hint:
            classification = {**classification,
                              "approach": f"[USER HINT]: {hint}\n\n{classification.get('approach','')}"}

        categories = classification["categories"]
        wordlist_ctx = get_context_string() if "password_cracking" in categories else ""

        # ── Category label ───────────────────────────────────────────────
        cat_html = " ".join(
            f'<span class="badge" style="background:{COLORS.get(c,"#94a3b8")}22;'
            f'color:{COLORS.get(c,"#94a3b8")};border:1px solid {COLORS.get(c,"#94a3b8")}40">'
            f'{c}</span>'
            for c in categories
        )
        parallel = " <span style='font-size:.78em;color:#64748b'>parallel</span>" if len(categories) > 1 else ""
        st.markdown(f'<p style="font-size:.84em;margin-bottom:2px">{cat_html}{parallel}</p>',
                    unsafe_allow_html=True)
        st.caption(classification.get("reasoning", ""))

        # ── Per-agent status bar ─────────────────────────────────────────
        status_slots: dict[str, object] = {}
        cols = st.columns(len(categories))
        for i, cat in enumerate(categories):
            c = COLORS.get(cat, "#94a3b8")
            status_slots[cat] = cols[i].empty()
            status_slots[cat].markdown(
                f'<p style="font-size:.78em;color:{c}">⏳ {cat} — waiting</p>',
                unsafe_allow_html=True,
            )

        # ── Answers panel ────────────────────────────────────────────────
        answers_slot = st.empty()

        # ── Tabs: Activity | Notes | Export ──────────────────────────────
        H = 460
        if len(categories) > 1:
            tab_labels = ["🔀 All"] + [f"🔬 {c.replace('_',' ').title()}" for c in categories] + ["📝 Notes", "📤 Export"]
        else:
            tab_labels = ["💬 Activity", "📝 Notes", "📤 Export"]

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

        # ── Event loop ───────────────────────────────────────────────────
        answers:     list[dict] = []
        notes:       list[dict] = []
        text_events: list[str]  = []

        def redraw_answers():
            if not answers:
                return
            html = f'<p class="answers-header">🚩 Answers found — {len(answers)}</p>'
            for i, a in enumerate(answers):
                expl = f'<p class="answer-expl">{a["explanation"]}</p>' if a.get("explanation") else ""
                html += (
                    f'<div class="answer-box">'
                    f'<p class="answer-num">#{i+1} · {a["agent"]}</p>'
                    f'<p class="answer-value">{a["answer"]}</p>'
                    f'{expl}</div>'
                )
            answers_slot.markdown(html, unsafe_allow_html=True)

        for event in run_parallel_challenges(description, workspace, classification, wordlist_ctx):

            # Status bar updates
            if event.agent in status_slots:
                c = COLORS.get(event.agent, "#94a3b8")
                if event.type == "progress":
                    n = event.meta.get("iteration", "?")
                    status_slots[event.agent].markdown(
                        f'<p style="font-size:.78em;color:{c}">🔄 {event.agent} — call {n}/20</p>',
                        unsafe_allow_html=True,
                    )
                elif event.type == "done":
                    status_slots[event.agent].markdown(
                        f'<p style="font-size:.78em;color:{c}">✅ {event.agent} — done</p>',
                        unsafe_allow_html=True,
                    )

            # Answer submitted
            if event.type == "answer":
                answers.append({
                    "answer":      event.content,
                    "explanation": event.meta.get("explanation", ""),
                    "agent":       event.agent,
                })
                redraw_answers()
                continue

            # Note written
            if event.type == "note":
                notes.append({"note": event.content, "agent": event.agent})
                notes_c.markdown(
                    f'<p class="note-line">{badge(event.agent)} {event.content}</p>',
                    unsafe_allow_html=True,
                )
                continue

            # Skip non-display events
            if event.type in ("progress", "status"):
                continue

            if event.type == "text":
                text_events.append(event.content[:200])

            # Route to agent tab + "All" tab
            target = agent_cs.get(event.agent, all_c)
            render_event(target, event)
            if len(categories) > 1 and target is not all_c:
                render_event(all_c, event)

        # ── Export tab ───────────────────────────────────────────────────
        if answers:
            lines = [
                "=== CTF ANSWERS ===",
                f"Challenge: {description[:200]}",
                f"Category:  {', '.join(categories)}",
                "",
            ]
            for i, a in enumerate(answers, 1):
                lines.append(f"#{i}: {a['answer']}")
                if a.get("explanation"):
                    lines.append(f"    {a['explanation']}")
                lines.append("")
            export_c.code("\n".join(lines))
        else:
            export_c.info("No answers to export.")

        # ── Save history ─────────────────────────────────────────────────
        save_session(
            description,
            list(file_data.keys()),
            categories,
            [a["answer"] for a in answers],
            text_events,
        )

        return answers


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "batch_queue" not in st.session_state:
    st.session_state.batch_queue = []

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🚩 CTF Agent")

    # ── Tool health ────────────────────────────────────────────────────────
    avail, total = tool_summary()
    with st.expander(f"🔧 Tools — {avail}/{total} available", expanded=avail < total):
        tools = check_tools()
        by_cat: dict[str, list] = {}
        for t in tools:
            by_cat.setdefault(t["category"], []).append(t)
        for cat, group in sorted(by_cat.items()):
            st.markdown(f"**{cat}**")
            for t in group:
                icon = "✅" if t["available"] else "❌"
                install = f" — `{t['install']}`" if not t["available"] else ""
                cls = "tool-ok" if t["available"] else "tool-mis"
                st.markdown(
                    f'<span class="{cls}">{icon} {t["name"]}{install}</span>',
                    unsafe_allow_html=True,
                )

    # ── Wordlists ──────────────────────────────────────────────────────────
    with st.expander("📚 Wordlists", expanded=False):
        wls = list_wordlists()
        if wls:
            for wl in wls:
                ca, cb = st.columns([3, 1])
                ca.caption(f"**{wl['name']}**  \n{wl['lines']:,} lines · {_fmt(wl['size'])}")
                if cb.button("🗑", key=f"del_{wl['name']}", help="Delete"):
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
            if st.button("🔗 Link system rockyou.txt", use_container_width=True):
                if link_system_rockyou():
                    st.success("Linked!")
                    st.rerun()
        else:
            st.caption("rockyou.txt not found at /usr/share/wordlists/")

    # ── History ────────────────────────────────────────────────────────────
    st.markdown("### 🕐 History")
    sessions = load_sessions()
    if not sessions:
        st.caption("No sessions yet.")
    else:
        if st.button("🗑 Clear history", use_container_width=True):
            clear_history()
            st.rerun()
        for s in sessions[:20]:
            ts = s.get("timestamp", "")[:16].replace("T", " ")
            has_ans = bool(s.get("answers") or s.get("flag"))
            icon = "🚩" if has_ans else "·"
            cats = ", ".join(s.get("categories", []))
            desc = s.get("description", "")[:50] + ("…" if len(s.get("description","")) > 50 else "")
            with st.expander(f"{icon} {ts}  `{cats}`", expanded=False):
                st.caption(desc)
                for ans in (s.get("answers") or ([s["flag"]] if s.get("flag") else [])):
                    st.code(ans)
                if s.get("summary"):
                    st.markdown(
                        f'<p style="font-size:.78em;color:#8b949e">{s["summary"][:300]}</p>',
                        unsafe_allow_html=True,
                    )

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

st.markdown("# 🚩 CTF Agent")
st.caption("AI-powered solver — NCL · picoCTF · HTB · and more")

tab_single, tab_batch = st.tabs(["🎯 Single Challenge", "📋 Batch Mode"])

# ===========================================================================
# Single challenge tab
# ===========================================================================

with tab_single:
    left, right = st.columns([1, 2], gap="large")

    with left:
        st.markdown("### Challenge")
        description = st.text_area(
            "desc", height=180, label_visibility="collapsed",
            placeholder="Paste the full challenge description here…",
        )

        uploaded_files = st.file_uploader(
            "files", accept_multiple_files=True, label_visibility="collapsed",
        )

        # File preview
        if uploaded_files:
            with st.expander(f"📁 {len(uploaded_files)} file(s)", expanded=True):
                for uf in uploaded_files:
                    data = uf.read()
                    uf.seek(0)
                    st.markdown(f"**{uf.name}**")
                    render_file_preview(uf.name, data)

        st.markdown("#### Options")
        hint = st.text_input(
            "💡 Hint",
            placeholder="e.g. 'try the blue channel LSB'",
            label_visibility="visible",
        )
        force_cat = st.selectbox(
            "Category override",
            ["(auto-detect)"] + CATEGORIES,
            label_visibility="collapsed",
        )
        force_category = None if force_cat == "(auto-detect)" else force_cat

        solve_btn = st.button(
            "🚀 Solve Challenge", type="primary",
            use_container_width=True,
            disabled=not description.strip(),
        )

    with right:
        st.markdown("### Activity")
        if solve_btn and description.strip():
            file_data = {}
            for uf in (uploaded_files or []):
                uf.seek(0)
                file_data[uf.name] = uf.read()

            answers = run_solve_ui(
                description, file_data,
                force_category=force_category,
                hint=hint or None,
            )

            if not answers:
                st.warning(
                    "No answers submitted. Try adding a hint, forcing a different category, or solving manually."
                )
        else:
            st.info("Enter a challenge description and click **Solve Challenge**.")

# ===========================================================================
# Batch mode tab
# ===========================================================================

with tab_batch:
    add_col, queue_col = st.columns([1, 2], gap="large")

    # ── Add challenge form ─────────────────────────────────────────────────
    with add_col:
        st.markdown("### Add Challenge")
        b_title = st.text_input("Title", placeholder="e.g. 'Hidden in Plain Sight'")
        b_desc  = st.text_area("Description", height=140, label_visibility="collapsed",
                                placeholder="Challenge description…")
        b_files = st.file_uploader("Files", accept_multiple_files=True, key="batch_upload",
                                    label_visibility="collapsed")
        b_hint  = st.text_input("Hint (optional)", key="batch_hint",
                                 placeholder="Optional hint for this challenge")
        b_cat   = st.selectbox("Category override", ["(auto-detect)"] + CATEGORIES,
                                key="batch_cat", label_visibility="collapsed")

        if st.button("➕ Add to Queue", use_container_width=True, disabled=not b_desc.strip()):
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

    # ── Queue + run ────────────────────────────────────────────────────────
    with queue_col:
        st.markdown("### Queue")
        q = st.session_state.batch_queue

        if not q:
            st.info("No challenges queued. Add some on the left.")
        else:
            pending = [c for c in q if c["status"] == "pending"]
            done    = [c for c in q if c["status"] == "done"]
            st.caption(f"{len(q)} total · {len(pending)} pending · {len(done)} done")

            btn_col1, btn_col2 = st.columns(2)
            run_all   = btn_col1.button("▶ Run All Pending", type="primary",
                                         use_container_width=True, disabled=not pending)
            clear_all = btn_col2.button("🗑 Clear Queue", use_container_width=True)

            if clear_all:
                st.session_state.batch_queue = []
                st.rerun()

            st.divider()

            # Compact queue status list
            for i, ch in enumerate(q):
                icons = {"pending": "⏳", "running": "🔄", "done": "✅", "failed": "❌"}
                icon  = icons.get(ch["status"], "?")
                n_ans = len(ch["answers"])
                cats  = ", ".join(ch["categories"]) or "—"
                ca, cb = st.columns([4, 1])
                ca.markdown(
                    f"{icon} **{ch['title']}**  "
                    f"<span style='font-size:.78em;color:#8b949e'>{cats} · {n_ans} answer(s)</span>",
                    unsafe_allow_html=True,
                )
                if cb.button("✕", key=f"rm_{ch['id']}"):
                    st.session_state.batch_queue.pop(i)
                    st.rerun()

                if ch["answers"]:
                    for a in ch["answers"]:
                        st.code(a["answer"])

            # ── Run all pending ─────────────────────────────────────────
            if run_all:
                st.divider()
                st.markdown("### Results")
                for ch in st.session_state.batch_queue:
                    if ch["status"] != "pending":
                        continue

                    ch["status"] = "running"
                    st.markdown(f"#### {ch['title']}")

                    answers = run_solve_ui(
                        ch["description"],
                        ch["files"],
                        force_category=ch.get("force_cat"),
                        hint=ch.get("hint"),
                    )

                    ch["answers"]    = answers
                    ch["status"]     = "done" if answers else "failed"
                    ch["categories"] = [a["agent"] for a in answers] if answers else []

                    st.divider()
