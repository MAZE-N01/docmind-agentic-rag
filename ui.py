import html
import json
import threading
import uuid
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import streamlit as st
from openai import RateLimitError

import os

try:  # Streamlit Cloud secrets -> environment variables (must happen before app.config is imported)
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass

from app import config
from app.ingest import add_uploaded, delete_document, index_documents
from app import chats as chatlib
from app import embed
from app.demo import allow_global, allow_visitor, ensure_demo_docs
from app.rag import ask, get_collection, overview
from app.utils import arabic_ratio, parse_retry_after

st.set_page_config(page_title="DocMind", page_icon="📚", layout="wide")
DOCS = Path(config.DOCS_DIR)
CHATS_FILE = DOCS.parent / "chats.json"
ALL = "All documents"
DEMO = config.DEMO_MODE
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
                     ("preview", None), ("up", 0)):
    ss.setdefault(key, default)

# ---------------- ChatGPT-style look ----------------
OPEN = ss.rail_open
W = 270 if OPEN else 64
PANEL_W = "min(560px, 42vw)"  # width of the source preview panel
if ss.preview:  # leave room on the right for the fixed preview panel
    # padding (not margin): the block is already 100% wide, so margins would push it past the screen edge
    CHAT_CSS = (f".block-container {{max-width: none !important; padding-top: 4.5rem; padding-left: 1.5rem !important;\n"
                f"    padding-right: calc({PANEL_W} + 2.5rem) !important;}}\n"
                f'[data-testid="stBottom"] {{padding-right: calc({PANEL_W} + 2.5rem);}}')
else:
    CHAT_CSS = f".block-container {{max-width: {WIDTHS[ss.s_width]}px; padding-top: 4.5rem;}}"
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
{CHAT_CSS}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{display: none !important;}}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{padding-top: 0 !important;}}
.brand {{font-family: Georgia, "Times New Roman", serif; font-size: 2.3rem; font-weight: 500; line-height: 1.1;
    letter-spacing: -0.01em; color: #f5f5f5; padding: .1rem .5rem .7rem;}}
.brand span {{color: #8ab4ff;}}
section[data-testid="stSidebar"] [class*="st-key-activechat_"] {{background: #2b2b30; border-radius: 10px;
    box-shadow: inset 3px 0 0 #8ab4ff;}}
section[data-testid="stSidebar"] [class*="st-key-activechat_"] button {{font-weight: 600; color: #fff;}}
.st-key-pv_panel {{position: fixed; top: 3.6rem; right: 1.2rem; width: {PANEL_W}; max-height: calc(100vh - 5rem);
    overflow-y: auto; z-index: 1000; background: #0c0c0c; border-radius: 14px;}}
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
    if DEMO:  # demo visitors never share or persist chats
        return
    try:
        CHATS_FILE.parent.mkdir(parents=True, exist_ok=True)
        CHATS_FILE.write_text(json.dumps({"active": ss.active, "chats": ss.chats}, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def new_chat():
    ss.active = chatlib.new_chat(ss.chats)


def delete_chat(cid):
    ss.active = chatlib.delete_chat(ss.chats, ss.active, cid)
    save_chats()


def chat_md(c):
    return "\n\n---\n\n".join(f"**{'You' if m['role'] == 'user' else 'DocMind'}:** {m['content']}" for m in c["messages"])


if "chats" not in ss:
    try:
        data = {} if DEMO else json.loads(CHATS_FILE.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    ss.chats, ss.active = data.get("chats", {}), data.get("active")
    if ss.active not in ss.chats:
        new_chat()
chat = ss.chats[ss.active]
messages = chat["messages"]


@st.cache_resource
def _warmup():
    """Load the search models in the background so the page opens instantly."""
    def _load():
        get_collection()
        embed.warm()
    threading.Thread(target=_load, daemon=True).start()
    return True


_warmup()


@st.cache_resource(show_spinner="Preparing the demo (the first start takes a minute)…")
def _demo_boot():
    ensure_demo_docs()
    index_documents()
    return True


if DEMO:
    _demo_boot()

if "toast" in ss:
    for text, icon in ss.pop("toast"):
        st.toast(text, icon=icon)


@st.cache_data(show_spinner=False)
def page_png(path: str, page: int, dpi: int = 90) -> bytes:
    with fitz.open(path) as d:
        return d[page - 1].get_pixmap(dpi=dpi).tobytes("png")


def show(text: str):
    # right-to-left only when the text is mostly Arabic (an English answer quoting one Arabic word stays LTR);
    # the blank lines let Streamlit still render markdown (bold, bullets) inside the RTL box
    if arabic_ratio(text) > 0.5:
        safe = html.escape(text, quote=False)
        st.markdown(f'<div dir="rtl" style="text-align:right">\n\n{safe}\n\n</div>', unsafe_allow_html=True)
    else:
        st.markdown(text)


def visitor_key() -> str:
    """Client IP behind the proxy (used for the per-visitor demo limit). Empty when unknown, e.g. locally."""
    try:
        h = st.context.headers
        return (h.get("X-Forwarded-For", "").split(",")[0].strip() or h.get("X-Real-Ip", "")).strip()
    except Exception:
        return ""


def show_extras(m: dict, idx: int):
    mode = (m.get("trace") or [{}])[0].get("mode")
    if mode == "broad":
        st.caption("🗺️ Overview mode: read passages sampled across your documents")
    elif mode == "translate":
        st.caption("🌐 Translated the previous answer (no search needed)")
    elif mode == "rewrite":
        st.caption("✏️ Rewrote the previous answer (no search needed)")
    elif mode == "quiz":
        st.caption("❓ Wrote new questions from passages sampled across your documents (say “now answer them”)")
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
    if ss.s_trace and (m.get("trace") or m.get("timings")):
        with st.expander("Agent trace"):
            st.json(m.get("trace") or [])
            if m.get("timings"):
                st.caption(f"⏱️ {m['timings'].get('total_s')} s total")
                st.json(m["timings"].get("steps", []))


def render_preview(pv: dict):
    path = DOCS / pv["source"]
    with st.container(border=True, key="pv_panel"):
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


def upload_files(files) -> list:
    """Save + index uploaded files (skips duplicates, replaces changed files). Returns toast messages."""
    with st.spinner("Indexing your files…"):
        res = add_uploaded(files)
    toasts = []
    changed = res["new"] + res["replaced"]
    if changed:
        toasts.append((f"Added {len(res['new'])} new, updated {len(res['replaced'])} · "
                       f"{sum(res['counts'].values())} chunks indexed", "✅"))
        weak = [n for n, c in res["counts"].items() if c == 0]
        if weak:
            toasts.append(("No readable text (scanned?): " + ", ".join(weak), "⚠️"))
    if res["same"]:
        toasts.append(("Already in your library, skipped: " + ", ".join(res["same"]), "ℹ️"))
    return toasts


docs = sorted(p.name for p in DOCS.glob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"})

if docs and not DEMO and "idx_checked" not in ss:  # e.g. after switching the embedding model
    ss.idx_checked = True
    if not get_collection().count():
        with st.spinner("Building the search index (first run with these models)…"):
            index_documents()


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


@st.dialog("Upload files")
def upload_dialog():
    files = st.file_uploader("Drag and drop PDF / TXT / MD files here", type=["pdf", "txt", "md"],
                             accept_multiple_files=True, key=f"upl{ss.up}")
    if st.button("Add to library", disabled=not files):
        ss.toast = upload_files(files)
        ss.up += 1
        st.rerun()


@st.dialog("Chat options")
def chat_menu(cid):
    c = ss.chats.get(cid)
    if c is None:
        st.caption("This chat no longer exists.")
        return
    st.caption(c["title"])
    if st.button("Unpin" if c.get("pinned") else "Pin", key=f"dpin_{cid}", icon=":material/push_pin:"):
        c["pinned"] = not c.get("pinned")
        save_chats()
        st.rerun()
    new_name = st.text_input("Rename", c["title"], key=f"drn_{cid}")
    if st.button("Save name", key=f"dsv_{cid}", icon=":material/edit:"):
        c["title"] = new_name.strip()[:60] or c["title"]
        save_chats()
        st.rerun()
    st.download_button("Download chat", chat_md(c), file_name="docmind_chat.md", key=f"ddl_{cid}",
                       icon=":material/download:")
    if st.button("Delete chat", key=f"drm_{cid}", icon=":material/delete:"):
        delete_chat(cid)
        ss.preview = None
        st.rerun()


# ---------------- Sidebar ----------------
def lbl(text: str) -> str:
    return text if OPEN else ""


with st.sidebar:
    if OPEN:
        t1, t2 = st.columns([5, 1])
        t1.markdown("<div class='brand'>Doc<span>Mind</span></div>", unsafe_allow_html=True)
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
    if not DEMO and st.button(lbl("Upload files"), icon=":material/upload_file:", help="Upload files (drag and drop)", key="b_up"):
        upload_dialog()
    if not DEMO and st.button(lbl("Manage files"), icon=":material/folder_open:", help="Delete files", key="b_files"):
        files_dialog()
    if st.button(lbl("Settings"), icon=":material/tune:", help="Settings", key="b_set"):
        settings_dialog()

    if OPEN:
        def chat_row(cid, c):
            on = cid == ss.active  # the open chat gets its own keyed container, styled in the CSS above
            with st.container(key=f"{'activechat' if on else 'chat'}_{cid}"):
                a, b = st.columns([6, 1])
                if a.button(c["title"][:28] or "New chat", key=f"c_{cid}", help=c["title"],
                            type="primary" if on else "secondary") and not on:
                    old = ss.active
                    ss.active = cid
                    if old in ss.chats and not ss.chats[old]["messages"]:
                        ss.chats.pop(old)
                    ss.preview = None
                    save_chats()
                    st.rerun()
                if b.button("", icon=":material/more_horiz:", key=f"m_{cid}", help="Chat options"):
                    chat_menu(cid)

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
                a, b = st.columns([6, 1])
                if a.button(n[:30], icon=":material/description:", key=f"f_{n}", help=f"Preview {n}"):
                    ss.preview = {"source": n, "page": 1, "text": ""}
                    st.rerun()
                if not DEMO and b.button("", icon=":material/delete:", key=f"fd_{n}", help=f"Delete {n}"):
                    ss.confirm_del = n
                    st.rerun()
                if ss.get("confirm_del") == n:
                    st.caption(f"Delete {n[:24]}?")
                    y, c = st.columns(2)
                    if y.button("Delete", key=f"fy_{n}"):
                        delete_document(n)
                        ss.confirm_del = None
                        if ss.preview and ss.preview["source"] == n:
                            ss.preview = None
                        if ss.s_scope == n:
                            ss.s_scope = ALL
                        ss.pop("ov", None)
                        ss.toast = [(f"Deleted {n}", "🗑️")]
                        st.rerun()
                    if c.button("Cancel", key=f"fc_{n}"):
                        ss.confirm_del = None
                        st.rerun()

lang = {"Auto": "auto", "English": "en", "العربية": "ar"}[ss.s_lang]
k = {"Quick": 2, "Balanced": 4, "Thorough": 6}[ss.s_depth]
allow_guess = ss.s_guess
source = ss.s_scope if ss.s_scope in docs else None


# ---------------- Chat input (the + attaches files) ----------------
def chat_box():
    if DEMO:  # no uploads in the public demo
        return st.chat_input("Ask anything about the sample documents", key="chat_in")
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
        ss.toast = upload_files(files)
        if text:  # answer after the rerun: the library is refreshed and the question targets the new file
            ss.pending = text
            ss.scope_once = [f.name for f in files]
        st.rerun()
    q = text or None
elif "pending" in ss:
    q = ss.pop("pending")

# ---------------- Conversation (+ side preview panel) ----------------
chat_col = st.container()

with chat_col:
    if DEMO:
        st.caption(f"🧪 Live demo with sample documents · {config.DEMO_SESSION_LIMIT} questions per session · "
                   "[run it locally](https://github.com/MAZE-N01/docmind-agentic-rag) with your own files")
    if source:
        st.caption(f"🔎 Searching only in {source}")
    for i, m in enumerate(messages):
        with st.chat_message(m["role"]):
            show(m["content"])
            if m["role"] == "assistant":
                show_extras(m, i)

    if q:
        was_empty = not messages
        scope_once = ss.pop("scope_once", None)
        q_source = scope_once[0] if scope_once and len(scope_once) == 1 else source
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
                if DEMO and (ss.get("q_count", 0) >= config.DEMO_SESSION_LIMIT
                             or not allow_visitor(visitor_key()) or not allow_global()):
                    r = {"answer": "You've reached the demo limit for now. To keep going, run DocMind locally with "
                                   "your own files and API key (about 5 minutes, see the README).",
                         "sources": [], "trace": [], "refused": False, "low_confidence": False}
                else:
                    ss.q_count = ss.get("q_count", 0) + 1
                    r = ask(q, k, lang, history, q_source, allow_guess, on_status=lambda msg: status.caption("⏳ " + msg))
            except RateLimitError as e:
                wait = parse_retry_after(str(e))
                when = ("in a few seconds" if wait is None or wait < 60 else
                        f"in about {round(wait / 60)} min" if wait < 3600 else f"in about {wait / 3600:.1f} h")
                r = {"answer": f"⏳ The language model hit its free-tier limit. It should work again {when}. "
                               "You can also set a different LLM_MODEL / LLM_BASE_URL in your .env to switch provider.",
                     "sources": [], "trace": [], "refused": False, "low_confidence": False}
            except Exception as e:
                r = {"answer": f"Error: {e}", "sources": [], "trace": [], "refused": False, "low_confidence": False}
            status.empty()
            show(r["answer"])
            show_extras(r, len(messages))
        messages.append({"role": "assistant", "content": r["answer"], "sources": r["sources"],
                         "trace": r["trace"], "refused": r.get("refused", False),
                         "low_confidence": r.get("low_confidence", False), "timings": r.get("timings")})
        save_chats()
        if was_empty:  # redraw in chat layout: greeting and suggestions gone, input bar at the bottom
            st.rerun()

if ss.preview:  # a fixed panel on the right: stays on screen however far you have scrolled
    render_preview(ss.preview)
