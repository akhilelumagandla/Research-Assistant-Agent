"""Watch the agent work, live, from the terminal (Day 7 client; threads Day 8; approval and resume Day 9; memory Day 10).

Start the API first:   uvicorn app.api.main:app --reload
Then, in another terminal:

    python scripts/stream_cli.py "What is the difference between bagging and boosting?"
    python scripts/stream_cli.py --approve "..."          # pause for your approval before the report is final
    python scripts/stream_cli.py --thread <thread_id> "And what about stacking?"   # continue a chat
    python scripts/stream_cli.py --resume <thread_id>     # continue a paused or interrupted run
    python scripts/stream_cli.py --user akhil "..."       # act as another user (own history and own memory)
    python scripts/stream_cli.py --memories               # list what the agent remembers for you
    python scripts/stream_cli.py --search-memory "boosting"   # search your memory by meaning

Set API_URL to point at another host (default http://127.0.0.1:8000).

It reads the Server-Sent Events from POST /chat/stream and prints:
  - one line when each step starts and finishes (including how many earlier findings were recalled),
  - the writer's draft as it is being generated (live preview),
  - when the run pauses for approval: the draft, and a prompt to approve it or send feedback,
  - the final report (with cleaned citations and the Sources list) at the end,
  - the thread id, so you can continue the conversation or read it at GET /threads/<id>.
"""
import argparse
import json
import os
import sys

import httpx

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


def parse_sse(lines):
    """Turn an iterator of text lines into (event_name, data_dict) pairs."""
    event, data = None, []
    for line in lines:
        if line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data.append(line[len("data:"):].strip())
        elif line == "" and event:  # a blank line ends one event
            yield event, json.loads("\n".join(data))
            event, data = None, []


def _detail(data: dict) -> str:
    node = data["node"]
    if node == "recall":
        return f"{data['recalled']} earlier findings"
    if node == "planner":
        return f"{len(data['sub_questions'])} sub-questions"
    if node == "searcher":
        return f"{data['hits']} hits, {data['failed_searches']} failed searches"
    if node == "reader":
        return f"{len(data['sources'])} sources ({data.get('recalled', 0)} from memory)"
    if node == "writer":
        return f"{data['draft_chars']} characters"
    if node == "critic":
        return "needs revision" if data["needs_revision"] else "approved"
    if node == "approval":
        return data["approval"]
    return ""


def run_stream(client: httpx.Client, path: str, payload: dict | None) -> tuple[str, dict]:
    """Stream one request and print it. Returns (outcome, data): outcome is 'done', 'paused' or 'error'.
    For 'paused', data is the approval_required event (it includes thread_id)."""
    with client.stream("POST", f"{API_URL}{path}", json=payload) as resp:
        if resp.status_code != 200:
            resp.read()
            print(f"Request failed ({resp.status_code}): {resp.text}")
            return "error", {}
        for event, data in parse_sse(resp.iter_lines()):
            if event == "start":
                print(f"Thread: {data['thread_id']}\n")
            elif event == "step_start":
                suffix = f" (round {data['round']})" if "round" in data else ""
                print(f"> {data['label']}{suffix}...")
            elif event == "token":
                print(data["text"], end="", flush=True)
            elif event == "step_done":
                print(f"\n  done in {data['seconds']}s: {_detail(data)}")
            elif event == "approval_required":
                print("\n" + "=" * 70 + "\nDRAFT WAITING FOR YOUR APPROVAL\n" + "=" * 70)
                print(data["draft"])
                print(f"\n({data['revision_count']} critic rounds so far, {data['human_rounds']} rejections by you)")
                return "paused", data
            elif event == "report":
                print("\n" + "=" * 70 + "\nFINAL REPORT\n" + "=" * 70)
                print(data["report"])
                print(f"\n({data['revision_count']} critic rounds, {data['elapsed_seconds']}s total)")
                saved = "saved" if data.get("message_id") else "NOT saved"
                print(f"Report {saved} in thread {data['thread_id']}")
                return "done", data
            elif event == "error":
                print(f"\nERROR: {data['detail']}")
                return "error", data
    return "error", {}


def ask_decision() -> dict:
    """Ask the person at the terminal to approve the draft or send it back with feedback."""
    while True:
        answer = input("\nApprove this report? [y = approve / n = send back with feedback]: ").strip().lower()
        if answer in ("y", "yes"):
            return {"approved": True}
        if answer in ("n", "no"):
            feedback = input("What should the writer fix? (Enter to skip): ").strip()
            return {"approved": False, "feedback": feedback or None}


def show_memories(client: httpx.Client, query: str | None) -> int:
    """Print the remembered findings (all of them, or the best matches for `query`)."""
    if query:
        resp = client.get(f"{API_URL}/memories/search", params={"q": query})
    else:
        resp = client.get(f"{API_URL}/memories", params={"limit": 100})
    if resp.status_code != 200:
        print(f"Request failed ({resp.status_code}): {resp.text}")
        return 1
    items = resp.json()
    if not items:
        print("Nothing remembered yet.")
    for m in items:
        score = f" [{m['score']:.2f}]" if m.get("score") is not None else ""
        print(f"#{m['id']}{score} {m['title']}\n   {m['url']}\n   from: {m['question']}")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

    parser = argparse.ArgumentParser(description="Stream a research run from the API.")
    parser.add_argument("question", nargs="*", help="the research question")
    parser.add_argument("--thread", help="continue this thread id instead of starting a new one")
    parser.add_argument("--user", help="username sent as the X-User header")
    parser.add_argument("--approve", action="store_true", help="pause for your approval before the report is final")
    parser.add_argument("--resume", metavar="THREAD_ID", help="continue this thread's paused or interrupted run")
    parser.add_argument("--memories", action="store_true", help="list what the agent remembers for you, then exit")
    parser.add_argument("--search-memory", metavar="TEXT", help="search your memory by meaning, then exit")
    args = parser.parse_args()

    headers = {"X-User": args.user} if args.user else {}
    timeout = httpx.Timeout(None, connect=10)  # steps can be silent for a while: no read timeout

    if args.memories or args.search_memory:
        try:
            with httpx.Client(timeout=30, headers=headers) as client:
                return show_memories(client, args.search_memory)
        except httpx.ConnectError:
            print(f"Could not connect to {API_URL}. Is the API running? (uvicorn app.api.main:app --reload)")
            return 1

    if args.resume:
        thread_id = args.resume
        path, payload = f"/threads/{thread_id}/resume/stream", None
        print(f"Resuming thread {thread_id}\n")
    else:
        question = " ".join(args.question) or "What is the difference between bagging and boosting?"
        thread_id = args.thread
        path, payload = "/chat/stream", {"question": question, "require_approval": args.approve}
        if args.thread:
            payload["thread_id"] = args.thread
        print(f"Question: {question}\n")

    try:
        with httpx.Client(timeout=timeout, headers=headers) as client:
            while True:
                outcome, data = run_stream(client, path, payload)
                if outcome == "error":
                    return 1
                if outcome == "done":
                    return 0
                # paused: ask the person, then continue the same run
                thread_id = data["thread_id"]
                path, payload = f"/threads/{thread_id}/resume/stream", ask_decision()
                print()
    except httpx.ConnectError:
        print(f"Could not connect to {API_URL}. Is the API running? (uvicorn app.api.main:app --reload)")
        return 1
    except KeyboardInterrupt:
        if thread_id:
            print(f"\nStopped. The run is saved: python scripts/stream_cli.py --resume {thread_id}")
        return 130


if __name__ == "__main__":
    sys.exit(main())
