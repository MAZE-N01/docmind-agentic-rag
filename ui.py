import html
import json
import threading
import uuid
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import streamlit as st

from app import config
from app.ingest import delete_document, index_documents
from app.rag import ask, get_collection, has_arabic, overview

st.set_page_config(page_title="DocMind", page_icon="📚", layout="wide")
DOCS = Path(config.DOCS_DIR)
CHATS_FILE = DOCS.parent / "chats.json"
ALL = "All documents"
LANGS = ["Auto", "English", "العربية"]
DEPTHS = ["Quick", "Balanced", "Thorough"]
SIZES = {"Small": 14, "Medium": 16, "Large": 18}
WIDTHS = {"Narrow": 720, "Normal": 860, "Wide": 1100}
HINT = "💡 Try a more specific question, or ask for a summary of the document."
SUGGESTIONS = [
    "✨ What are all my files about?",
    "📝 Summarize each file in one sentence",
    "🔑 What are the key points in my documents?",
    "🧒 Explain the main ideas in simple words",
    "❓ Make 5 quiz questions from my files",
    "🇸🇦 لخص ملفاتي بالعربي",
]

ss = st.session_state
for key, default in (("dc", 0), ("s_lang", "Auto"), ("s_depth", "Balanced"), ("s_scope", ALL), ("s_guess", True),
                     ("s_trace", False), ("s_size", "Medium"), ("s_width", "Normal"), ("rail_open", True),
                     ("preview", None)):
    ss.setdefault(key, default)

# ---------------- ChatGPT-style look ----------------
OPEN = ss.rail_open
W = 270 if OPEN else 64
CHAT_W = "96%" if ss.preview else f"{WIDTHS[ss.s_width]}px"
st.markdown(f"""<style>
html {{font-size: {SIZES[ss.s_size]}px;}}
.stApp, header[data-testid="stHeader"], [data-testid="stBottom"], [data-testid="stBottom"] > div {{background: #000 !important; color: #ececec;}}
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {{width: {W}px !important; min-width: {W}px !important;
    background: #000; border-right: 1px solid #262626;}}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{padding: 0.8rem 0.5rem;}}
section[data-testid="stSidebar"] button {{border: none; background: transparent; padding: 0.45rem 0.6rem; width: 100%;
    border-radius: 10px; justify-content: {"flex-start" if OPEN else "center"}; color: #ececec;}}
section[data-testid="stSidebar"] button p {{overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}}
section[data-testid="stSidebar"] button:hover {{background: #1c1c1c;}}
section[data-testid="stSidebar"] button[kind="primary"], section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]
    {{background: #212121;}}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] button {{padding: 0.4rem 0.2rem;}}
section[data-testid="stSidebar"] [data-testid="stPopover"] [data-testid="stIconMaterial"] {{display: none;}}
.side-h {{font-size: .78rem; color: #8e8e8e; margin: 1rem 0 .3rem .5rem;}}
[data-testid="stSidebarCollapseButton"], [data-testid="stToolbar"], footer {{display: none !important;}}
.block-container {{max-width: {CHAT_W}; padding-top: 2rem;}}
[data-testid="stChatInput"] {{border-radius: 28px; background: #212121; border: 1px solid #2f2f2f;}}
[data-testid="stChatInput"]:focus-within {{border-color: #4a4a4a !important; box-shadow: none !important;}}
[data-testid="stChatInput"] textarea {{background: transparent;}}
[data-testid="stChatMessage"] {{background: transparent;}}
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {{display: none;}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{background: #2f2f2f; border-radius: 18px;
    width: fit-content; max-width: 75%; margin-left: auto;}}
</style>""", unsafe_allow_html=True)


# ---------------- chats (saved to data/chats.json) ----------------
def save_chats():
    try:
        CHATS_FILE.parent.mkdir(parents=True, exist_ok=True)
        CHATS_FILE.write_text(json.dumps({"active": ss.active, "chats": ss.chats}, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def new_chat():
    cid = uuid.uuid4().hex[:8]
    ss.chats[cid] = {"title": "New chat", "messages": [], "pinned": False}
    ss.active = cid


def delete_chat(cid):
    ss.chats.pop(cid, None)
    if cid == ss.active:
        ss.active = next(reversed(ss.chats), None)
        if ss.active is None:
            new_chat()
    save_chats()


def chat_md(c):
    return "\n\n---\n\n".join(f"**{'You' if m['role'] == 'user' else 'DocMind'}:** {m['content']}" for m in c["messages"])


if "chats" not in ss:
    try:
        data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    ss.chats, ss.active = data.get("chats", {}), data.get("active")
    if ss.active not in ss.chats:
        new_chat()
chat = ss.chats[ss.active]
messages = chat["messages"]


@st.cache_resource
def _warmup():
    """Load the embedding model in the background so the page opens instantly."""
    threading.Thread(target=get_collection, daemon=True).start()
    return True


_warmup()

if "toast" in ss:
    for text, icon in ss.pop("toast"):
        st.toast(text, icon=icon)


@st.cache_data(show_spinner=False)
def page_png(path: str, page: int, dpi: int = 90) -> bytes:
    with fitz.open(path) as d:
        return d[page - 1].get_pixmap(dpi=dpi).tobytes("png")


def show(text: str):
    if has_arabic(text):
        safe = html.escape(text).replace("\n", "<br>")
        st.markdown(f'<div dir="rtl" style="text-align:right">{safe}</div>', unsafe_allow_html=True)
    else:
        st.markdown(text)


def show_extras(m: dict, idx: int):
    mode = (m.get("trace") or [{}])[0].get("mode")
    if mode == "broad":
        st.caption("🗺️ Overview mode: read passages sampled across your documents")
    elif mode == "translate":
        st.caption("🌐 Translated the previous answer (no search needed)")
    elif mode == "rewrite":
        st.caption("✏️ Rewrote the previous answer (no search needed)")
    if m.get("refused") or m.get("low_confidence"):
        st.caption(HINT)
    srcs = m.get("sources") or []
    for row in range(0, len(srcs), 3):  # source chips: click one to open it in the side panel
        for col, s in zip(st.columns(3), srcs[row:row + 3]):
            name = s.get("source", "")
            label = f"📄 {name[:14]}{'…' if len(name) > 14 else ''} · p.{s.get('page', '')}"
            if col.button(label, key=f"src{idx}_{s['id']}", help=s.get("text", "")[:200]):
                ss.preview = {"source": name, "page": s.get("page", 1), "text": s.get("text", "")}
                st.rerun()
    if ss.s_trace and m.get("trace"):
        with st.expander("Agent trace"):
            st.json(m["trace"])


def render_preview(pv: dict):
    path = DOCS / pv["source"]
    with st.container(border=True):
        head, close = st.columns([8, 1])
        head.markdown(f"**{pv['source']}**")
        if close.button("", icon=":material/close:", key="pv_close", help="Close preview"):
            ss.preview = None
            st.rerun()
        if path.suffix.lower() == ".pdf" and path.exists():
            with fitz.open(path) as d:
                total = len(d)
            page = st.number_input("Page", 1, total, min(int(pv["page"]), total), key=f"pvp_{pv['source']}_{pv['page']}")
            st.image(page_png(str(path), int(page), 140))
        elif path.exists():
            st.text(path.read_text(encoding="utf-8", errors="ignore")[:3000])
        if pv.get("text"):
            st.caption("Passage used for the answer")
            st.caption(pv["text"])


def add_files(files) -> list:
    """Save files attached in the chat bar and index them. Returns toast messages."""
    DOCS.mkdir(parents=True, exist_ok=True)
    for f in files:
        (DOCS / f.name).write_bytes(f.getbuffer())
    with st.spinner("Indexing your files…"):
        counts = index_documents()
    toasts = [(f"Added {len(files)} file(s) · {sum(counts.values())} chunks indexed", "✅")]
    weak = [n for n, c in counts.items() if c < 3]
    if weak:
        toasts.append(("Little or no readable text: " + ", ".join(weak), "⚠️"))
    return toasts


docs = sorted(p.name for p in DOCS.glob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"})


# ---------------- Dialogs ----------------
@st.dialog("Manage files")
def files_dialog():
    if not docs:
        st.caption("No files yet. Use the + in the chat bar to add some.")
        return
    to_del = st.multiselect("Files to delete", docs, key=f"del{ss.dc}")
    sure = st.checkbox("Yes, delete them permanently", key=f"sure{ss.dc}")
    if st.button("Delete selected", disabled=not (to_del and sure)):
        for n in to_del:
            delete_document(n)
        if ss.preview and ss.preview["source"] in to_del:
            ss.preview = None
        ss.pop("ov", None)
        ss.toast = [(f"Deleted {len(to_del)} file(s)", "🗑️")]
        ss.dc += 1
        st.rerun()


@st.dialog("Settings")
def settings_dialog():
    ss.s_lang = st.radio("Answer language", LANGS, index=LANGS.index(ss.s_lang), horizontal=True)
    ss.s_depth = st.select_slider("Search depth", DEPTHS, value=ss.s_depth,
                                  help="Thorough reads more of your documents: slower, a bit more accurate.")
    scopes = [ALL] + docs
    ss.s_scope = st.selectbox("Search in", scopes, index=scopes.index(ss.s_scope) if ss.s_scope in scopes else 0)
    ss.s_guess = st.toggle("General-knowledge fallback (marked ⚠️)", value=ss.s_guess)
    ss.s_trace = st.toggle("Show agent trace", value=ss.s_trace)
    st.divider()
    ss.s_size = st.select_slider("Interface size", list(SIZES), value=ss.s_size)
    ss.s_width = st.select_slider("Chat width", list(WIDTHS), value=ss.s_width)
    if st.button("Done"):
        st.rerun()


# ---------------- Sidebar ----------------
def lbl(text: str) -> str:
    return text if OPEN else ""


with st.sidebar:
    if OPEN:
        t1, t2 = st.columns([5, 1])
        t1.markdown("<div style='font-size:1.4rem; font-weight:700; padding:.15rem .5rem'>DocMind</div>",
                    unsafe_allow_html=True)
        toggle = t2.button("", icon=":material/left_panel_close:", key="b_tog", help="Close sidebar")
    else:
        toggle = st.button("", icon=":material/left_panel_open:", key="b_tog", help="Open sidebar")
    if toggle:
        ss.rail_open = not OPEN
        st.rerun()
    if st.button(lbl("New chat"), icon=":material/edit_square:", help="New chat", key="b_new"):
        if messages:
            new_chat()
            save_chats()
        ss.preview = None
        st.rerun()
    if st.button(lbl("Manage files"), icon=":material/folder_open:", help="Delete files", key="b_files"):
        files_dialog()
    if st.button(lbl("Settings"), icon=":material/tune:", help="Settings", key="b_set"):
        settings_dialog()

    if OPEN:
        def chat_row(cid, c):
            a, b = st.columns([6, 1])
            if a.button(c["title"][:28] or "New chat", key=f"c_{cid}", help=c["title"],
                        type="primary" if cid == ss.active else "secondary") and cid != ss.active:
                old = ss.active
                ss.active = cid
                if not ss.chats[old]["messages"]:
                    ss.chats.pop(old)
                ss.preview = None
                save_chats()
                st.rerun()
            with b.popover("⋯"):
                if st.button("Unpin" if c.get("pinned") else "Pin", key=f"pin_{cid}", icon=":material/push_pin:"):
                    c["pinned"] = not c.get("pinned")
                    save_chats()
                    st.rerun()
                new_name = st.text_input("Rename", c["title"], key=f"rn_{cid}", label_visibility="collapsed")
                if st.button("Save name", key=f"sv_{cid}", icon=":material/edit:"):
                    c["title"] = new_name.strip()[:60] or c["title"]
                    save_chats()
                    st.rerun()
                st.download_button("Download", chat_md(c), file_name="docmind_chat.md", key=f"dl_{cid}",
                                   icon=":material/download:")
                if st.button("Delete", key=f"rm_{cid}", icon=":material/delete:"):
                    delete_chat(cid)
                    st.rerun()

        shown = [(cid, c) for cid, c in reversed(list(ss.chats.items())) if c["messages"] or cid == ss.active]
        pinned = [x for x in shown if x[1].get("pinned")]
        if pinned:
            st.markdown("<div class='side-h'>Pinned</div>", unsafe_allow_html=True)
            for cid, c in pinned:
                chat_row(cid, c)
        st.markdown("<div class='side-h'>Chats</div>", unsafe_allow_html=True)
        for cid, c in shown:
            if not c.get("pinned"):
                chat_row(cid, c)
        if docs:
            st.markdown("<div class='side-h'>Library</div>", unsafe_allow_html=True)
            for n in docs:
                if st.button(n[:30], icon=":material/description:", key=f"f_{n}", help=f"Preview {n}"):
                    ss.preview = {"source": n, "page": 1, "text": ""}
                    st.rerun()

lang = {"Auto": "auto", "English": "en", "العربية": "ar"}[ss.s_lang]
k = {"Quick": 2, "Balanced": 4, "Thorough": 6}[ss.s_depth]
allow_guess = ss.s_guess
source = ss.s_scope if ss.s_scope in docs else None


# ---------------- Chat input (the + attaches files) ----------------
def chat_box():
    try:
        return st.chat_input("Ask anything about your documents", accept_file="multiple",
                             file_type=["pdf", "txt", "md"], key="chat_in")
    except TypeError:
        return st.chat_input("Ask anything about your documents", key="chat_in")


if not messages:  # empty state: greeting + input in the middle of the page, like ChatGPT
    st.markdown("<h2 style='text-align:center; margin-top:16vh'>Where should we begin?</h2>", unsafe_allow_html=True)
    with st.container():
        prompt = chat_box()
    if docs:
        c1, c2 = st.columns(2)
        for i, text in enumerate(SUGGESTIONS):
            if (c1 if i % 2 == 0 else c2).button(text, key=f"sg{i}"):
                ss.pending = text.split(" ", 1)[1]
else:
    prompt = chat_box()

q = None
if prompt:
    text = getattr(prompt, "text", prompt) or ""
    files = list(getattr(prompt, "files", []) or [])
    if files:
        toasts = add_files(files)
        if text:
            for t, i in toasts:
                st.toast(t, icon=i)
        else:
            ss.toast = toasts
            st.rerun()
    q = text or None
elif "pending" in ss:
    q = ss.pop("pending")

# ---------------- Conversation (+ side preview panel) ----------------
if ss.preview:
    chat_col, side_col = st.columns([5, 4], gap="large")
else:
    chat_col, side_col = st.container(), None

with chat_col:
    if source:
        st.caption(f"🔎 Searching only in {source}")
    for i, m in enumerate(messages):
        with st.chat_message(m["role"]):
            show(m["content"])
            if m["role"] == "assistant":
                show_extras(m, i)

    if q:
        history = [{"role": m["role"], "content": m["content"], "sources": m.get("sources", []),
                    "mode": (m.get("trace") or [{}])[0].get("mode")} for m in messages[-4:]]
        messages.append({"role": "user", "content": q})
        if chat["title"] == "New chat":
            chat["title"] = q.strip()[:40]
        with st.chat_message("user"):
            show(q)
        with st.chat_message("assistant"):
            status = st.empty()
            status.caption("⏳ Thinking…")
            try:
                r = ask(q, k, lang, history, source, allow_guess, on_status=lambda msg: status.caption("⏳ " + msg))
            except Exception as e:
                r = {"answer": f"Error: {e}", "sources": [], "trace": [], "refused": False, "low_confidence": False}
            status.empty()
            show(r["answer"])
            show_extras(r, len(messages))
        messages.append({"role": "assistant", "content": r["answer"], "sources": r["sources"],
                         "trace": r["trace"], "refused": r.get("refused", False),
                         "low_confidence": r.get("low_confidence", False)})
        save_chats()

if side_col is not None:
    with side_col:
        render_preview(ss.preview)
