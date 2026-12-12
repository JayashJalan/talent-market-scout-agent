import argparse
import json
import logging
import time
import uuid
from collections import Counter
from pathlib import Path

from langgraph.types import Command

from src.agent.graph import build_graph

logging.basicConfig(level=logging.INFO, format="%(message)s")
for _noisy in ("httpx", "httpcore", "groq"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request", nargs="*")
    ap.add_argument("--save", help="folder jahan brief.json, brief.md aur questions.json save hongi")
    args = ap.parse_args()
    request = " ".join(args.request) or input("Hiring request: ")

    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}

    t0 = time.perf_counter()
    graph.invoke({"raw_request": request}, cfg)
    while True:
        snap = graph.get_state(cfg)
        if not snap.next:
            break
        questions = snap.tasks[0].interrupts[0].value["questions"]
        print("\nAgent needs clarification:")
        answers = [input(f"  {i}. {q}\n     > ") for i, q in enumerate(questions, 1)]
        graph.invoke(Command(resume=answers), cfg)
    elapsed = time.perf_counter() - t0

    final = graph.get_state(cfg).values
    posts = final.get("postings", [])
    verdicts = final.get("relevance", {})
    kept = [p for p in posts if verdicts.get(p.id) is True]
    dropped = [p for p in posts if verdicts.get(p.id) is False]
    unjudged = [p for p in posts if p.id not in verdicts]

    print(f"\nPostings: {len(posts)} fetched | {len(kept)} relevant | {len(dropped)} dropped | {len(unjudged)} unverified")
    print("Dropped titles:", Counter(p.title for p in dropped).most_common(6))

    if final.get("brief_markdown"):
        print("\n" + "=" * 70 + "\n" + final["brief_markdown"])
    else:
        print("\n--- RUN NOTES ---")
        for n in final.get("run_notes", []):
            print("-", n)
    for e in final.get("fetch_errors", []):
        print("! FETCH:", e)
    print(f"Elapsed: {elapsed:.0f}s")

    if args.save and final.get("brief"):
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(json.dumps(final["brief"], indent=2, ensure_ascii=False))
        (out / "brief.md").write_text(final["brief_markdown"])
        (out / "questions.json").write_text(json.dumps(final.get("user_answers", {}), indent=2, ensure_ascii=False))
        print(f"Saved to {out}/")


if __name__ == "__main__":
    main()