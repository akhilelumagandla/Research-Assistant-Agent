"""Watch the agent work, live, from the terminal (Day 7 client).

Start the API first:   uvicorn app.api.main:app --reload
Then, in another terminal:

    python scripts/stream_cli.py "What is the difference between bagging and boosting?"

Set API_URL to point at another host (default http://127.0.0.1:8000).

It reads the Server-Sent Events from POST /chat/stream and prints:
  - one line when each step starts and finishes,
  - the writer's draft as it is being generated (live preview),
  - the final report (with cleaned citations and the Sources list) at the end.
"""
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
    if node == "planner":
        return f"{len(data['sub_questions'])} sub-questions"
    if node == "searcher":
        return f"{data['hits']} hits, {data['failed_searches']} failed searches"
    if node == "reader":
        return f"{len(data['sources'])} sources"
    if node == "writer":
        return f"{data['draft_chars']} characters"
    if node == "critic":
        return "needs revision" if data["needs_revision"] else "approved"
    return ""


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    question = " ".join(sys.argv[1:]) or "What is the difference between bagging and boosting?"
    print(f"Question: {question}\n")

    timeout = httpx.Timeout(None, connect=10)  # steps can be silent for a while: no read timeout
    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", f"{API_URL}/chat/stream", json={"question": question}) as resp:
                if resp.status_code != 200:
                    resp.read()
                    print(f"Request failed ({resp.status_code}): {resp.text}")
                    return 1
                for event, data in parse_sse(resp.iter_lines()):
                    if event == "step_start":
                        suffix = f" (round {data['round']})" if "round" in data else ""
                        print(f"> {data['label']}{suffix}...")
                    elif event == "token":
                        print(data["text"], end="", flush=True)
                    elif event == "step_done":
                        print(f"\n  done in {data['seconds']}s: {_detail(data)}")
                    elif event == "report":
                        print("\n" + "=" * 70 + "\nFINAL REPORT\n" + "=" * 70)
                        print(data["report"])
                        print(f"\n({data['revision_count']} critic rounds, {data['elapsed_seconds']}s total)")
                    elif event == "error":
                        print(f"\nERROR: {data['detail']}")
                        return 1
    except httpx.ConnectError:
        print(f"Could not connect to {API_URL}. Is the API running? (uvicorn app.api.main:app --reload)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
