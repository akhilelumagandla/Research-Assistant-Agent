"""Streamlit frontend for the research agent (Day 11).

Start the API first:    uvicorn app.api.main:app --reload
Then, in another terminal:    streamlit run frontend/app.py

What it does (everything goes through the HTTP API; this file never imports the agent):
  * sidebar: your name (X-User header), the thread list, rename / delete, and your long-term memory
  * main area: the chat history of the selected thread (questions and reports)
  * a new question streams live: step by step progress and the writer's draft as it is typed
  * "ask me to approve" runs pause: the draft is shown with Approve / Send back buttons
  * a run that stopped half-way shows a Continue / Discard panel

Streamlit re-runs this whole script on every click. State that must survive lives in
st.session_state:
    thread_id          the selected thread (None = a new chat)
    username           the X-User header value
    require_approval   ask for approval before a report is final
    action             set by a button, handled on the next run: ("chat", question, require_approval)
                       or ("resume", decision | None)
    flash              an error message to show once after a run
Set API_URL to point at another host (default http://127.0.0.1:8000).
"""
import sys
from pathlib import Path

# `streamlit run frontend/app.py` puts frontend/ on the path, not the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from frontend.api_client import DEFAULT_API_URL, ApiClient, ApiError, describe_step  # noqa: E402

st.set_page_config(page_title="Research Assistant", page_icon="🔎", layout="wide")

EXAMPLES = [
    "What is the difference between bagging and boosting?",
    "Compare LangGraph and CrewAI for building agents.",
    "What are the latest developments in the Model Context Protocol?",
]

ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("username", "default")
ss.setdefault("require_approval", False)


# ------------------------------------------------------------------ callbacks
def _select_thread(thread_id: str | None) -> None:
    ss.thread_id = thread_id


def _ask(question: str) -> None:
    ss.action = ("chat", question, ss.require_approval)


# -------------------------------------------------------------------- sidebar
def render_settings() -> None:
    with st.sidebar:
        st.title("🔎 Research Assistant")
        st.text_input(
            "User",
            key="username",
            on_change=_select_thread,
            args=(None,),
            help="Sent as the X-User header. Each user has their own chats and memory. This is not a login.",
        )
        st.checkbox(
            "Ask me to approve reports",
            key="require_approval",
            help="The run pauses before the report is final, so you can approve it or send it back with feedback.",
        )
        st.button("➕ New chat", on_click=_select_thread, args=(None,), width="stretch")


def render_manage(client: ApiClient, current: dict) -> None:
    thread_id = current["id"]
    with st.expander("✏️ Rename or delete this chat"):
        new_title = st.text_input("Title", value=current["title"], max_chars=120, key=f"rename_{thread_id}")
        if st.button("Save title", key=f"save_title_{thread_id}"):
            if new_title.strip():
                try:
                    client.rename_thread(thread_id, new_title.strip())
                    st.rerun()
                except ApiError as exc:
                    st.error(exc.detail)
        confirm = st.checkbox("Delete it, with its saved run and remembered findings", key=f"confirm_{thread_id}")
        if st.button("🗑 Delete chat", disabled=not confirm, key=f"delete_{thread_id}"):
            try:
                client.delete_thread(thread_id)
                ss.thread_id = None
                st.rerun()
            except ApiError as exc:
                st.error(exc.detail)


def render_threads(client: ApiClient) -> None:
    with st.sidebar:
        st.subheader("Chats")
        try:
            threads = client.list_threads()
        except ApiError as exc:
            st.error(exc.detail)
            return
        if not threads:
            st.caption("No chats yet. Ask your first question!")
        for thread in threads:
            st.button(
                thread["title"],
                key=f"thread_{thread['id']}",
                on_click=_select_thread,
                args=(thread["id"],),
                type="primary" if thread["id"] == ss.thread_id else "secondary",
                help=f"{thread['message_count']} messages",
                width="stretch",
            )
        current = next((t for t in threads if t["id"] == ss.thread_id), None)
        if current:
            render_manage(client, current)


def render_memory(client: ApiClient) -> None:
    with st.sidebar:
        with st.expander("🧠 What I remember"):
            with st.form("memory_search", border=False):
                query = st.text_input("Search by meaning", placeholder="e.g. boosting")
                searched = st.form_submit_button("Search")
            if searched:
                ss.memory_hits = None
                if len(query.strip()) >= 3:
                    try:
                        ss.memory_hits = client.search_memories(query.strip(), limit=10)
                    except ApiError as exc:
                        st.info(exc.detail)
                else:
                    st.caption("Type at least 3 characters.")
            try:
                items = ss.get("memory_hits") or client.list_memories(limit=20)
            except ApiError as exc:
                st.error(exc.detail)
                return
            if not items:
                st.caption("Nothing remembered yet. Finished reports add their cited sources here.")
            for m in items:
                score = f" · similarity {m['score']:.2f}" if m.get("score") is not None else ""
                st.markdown(f"**[{m['title']}]({m['url']})**")
                st.caption(f"from: {m['question']}{score}")
                if st.button("Forget", key=f"forget_{m['id']}"):
                    try:
                        client.delete_memory(m["id"])
                    except ApiError as exc:
                        st.error(exc.detail)
                    ss.memory_hits = None
                    st.rerun()
            if items:
                sure = st.checkbox("I want to forget everything", key="confirm_clear_memories")
                if st.button("Forget everything", disabled=not sure):
                    try:
                        client.clear_memories()
                    except ApiError as exc:
                        st.error(exc.detail)
                    ss.memory_hits = None
                    st.rerun()


# ------------------------------------------------------------------- history
def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] != "assistant":
            return
        bits = []
        if message.get("sources"):
            bits.append(f"{len(message['sources'])} sources")
        if message.get("revision_count"):
            bits.append(f"{message['revision_count']} critic rounds")
        if message.get("elapsed_seconds") is not None:
            bits.append(f"{message['elapsed_seconds']:.0f}s")
        if bits:
            st.caption(" · ".join(bits))
        if message.get("sub_questions"):
            with st.expander("Research plan"):
                for question in message["sub_questions"]:
                    st.markdown(f"- {question}")
        st.download_button(
            "⬇ Download as Markdown",
            message["content"],
            file_name=f"report-{message['id']}.md",
            mime="text/markdown",
            key=f"download_{message['id']}",
        )


# ------------------------------------------------------------ unfinished runs
def render_approval(client: ApiClient, run: dict) -> None:
    st.warning("This report is a **draft**. Nothing is saved to the chat until you approve it.")
    with st.container(border=True):
        st.markdown(run.get("draft") or "_(no draft yet)_")
    with st.form(f"approval_{run['thread_id']}"):
        feedback = st.text_area(
            "What should the writer fix? (only used when you send the draft back)", max_chars=1000
        )
        left, right = st.columns(2)
        approve = left.form_submit_button("✅ Approve", type="primary")
        reject = right.form_submit_button("↩️ Send back")
    if approve:
        ss.action = ("resume", {"approved": True})
        st.rerun()
    if reject:
        ss.action = ("resume", {"approved": False, "feedback": feedback.strip() or None})
        st.rerun()
    render_discard(client, run["thread_id"])


def render_interrupted(client: ApiClient, run: dict) -> None:
    step = (run.get("next") or ["?"])[0]
    st.info(f"A previous run stopped before it finished (next step: **{step}**). Its progress is saved.")
    if st.button("▶ Continue the run", type="primary"):
        ss.action = ("resume", None)
        st.rerun()
    render_discard(client, run["thread_id"])


def render_discard(client: ApiClient, thread_id: str) -> None:
    if st.button("🗑 Discard this run", key=f"discard_{thread_id}"):
        try:
            client.discard_run(thread_id)
        except ApiError as exc:
            st.error(exc.detail)
        st.rerun()


# ------------------------------------------------------------------ streaming
def stream_events(events) -> None:
    """Show a live run, then re-run the script so the saved history (or the approval panel) takes over."""
    box = st.status("Starting...", expanded=True)
    preview = st.empty()
    draft = ""
    finished = False
    try:
        for event, data in events:
            if event == "start":
                ss.thread_id = data["thread_id"]
            elif event == "step_start":
                round_no = f" (round {data['round']})" if "round" in data else ""
                box.update(label=f"{data['label']}{round_no}...")
                if data["node"] == "writer":
                    draft = ""  # a rewrite starts: drop the old preview
                    preview.empty()
            elif event == "token":
                draft += data["text"]
                preview.markdown(draft + " ▌")
            elif event == "step_done":
                detail = describe_step(data)
                box.write(f"✅ {data['label']} ({data['seconds']}s)" + (f": {detail}" if detail else ""))
            elif event == "approval_required":
                box.update(label="Draft ready: waiting for your approval", state="complete", expanded=False)
                finished = True
            elif event == "report":
                box.update(label="Done", state="complete", expanded=False)
                finished = True
            elif event == "error":
                box.update(label="The run failed", state="error")
                ss.flash = data["detail"]
                finished = True
    except ApiError as exc:
        box.update(label="The run failed", state="error")
        ss.flash = exc.detail
        finished = True
    if not finished:
        box.update(label="The connection closed early", state="error")
        ss.flash = "The connection closed before the run finished. If it was saved, you can continue it."
    st.rerun()


def run_action(client: ApiClient, action: tuple) -> None:
    if action[0] == "chat":
        _, question, require_approval = action
        with st.chat_message("user"):
            st.markdown(question)
        events = client.chat_stream(question, ss.thread_id, require_approval)
    else:
        decision = action[1]
        if decision is not None:
            with st.chat_message("user"):
                if decision.get("approved"):
                    st.markdown("✅ Approved.")
                else:
                    st.markdown(f"↩️ Sent back for a rewrite: {decision.get('feedback') or '(no feedback)'}")
        events = client.resume_stream(ss.thread_id, decision)
    with st.chat_message("assistant"):
        stream_events(events)


# ------------------------------------------------------------------------ main
def render_main(client: ApiClient) -> None:
    flash = ss.pop("flash", None)
    action = ss.pop("action", None)
    if flash:
        st.error(flash)

    thread = None
    if ss.thread_id:
        try:
            thread = client.get_thread(ss.thread_id)
        except ApiError as exc:
            if exc.status == 404:  # deleted elsewhere
                ss.thread_id = None
                st.rerun()
            st.error(exc.detail)
            st.stop()

    run = {"status": "idle"}
    if thread:
        try:
            run = client.run_status(thread["id"])
        except ApiError as exc:
            st.error(exc.detail)
            st.stop()

    st.header(thread["title"] if thread else "New research chat")
    if thread is None and action is None:
        st.markdown("Ask a research question and get a cited report. Or try one of these:")
        for i, example in enumerate(EXAMPLES):
            st.button(example, key=f"example_{i}", on_click=_ask, args=(example,))
    for message in (thread or {}).get("messages", []):
        render_message(message)

    if action is None:
        if run["status"] == "awaiting_approval":
            render_approval(client, run)
        elif run["status"] == "interrupted":
            render_interrupted(client, run)

    unfinished = run["status"] != "idle"
    prompt = st.chat_input(
        "Finish or discard the unfinished run first" if unfinished else "Ask a research question...",
        disabled=unfinished or action is not None,
        max_chars=500,
    )
    if prompt:
        if len(prompt.strip()) < 3:
            st.toast("A question needs at least 3 characters.")
        else:
            ss.action = ("chat", prompt.strip(), ss.require_approval)
            st.rerun()

    if action is not None:
        run_action(client, action)


# ------------------------------------------------------------------------- app
render_settings()
api = ApiClient(DEFAULT_API_URL, ss.username.strip() or None)
try:
    api.health()
except ApiError as exc:
    st.error(f"{exc.detail}\n\nStart the API with `uvicorn app.api.main:app --reload`, then reload this page.")
    st.stop()

with st.sidebar:
    st.caption(f"API: {DEFAULT_API_URL}")
render_threads(api)
render_memory(api)
render_main(api)
