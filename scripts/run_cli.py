import sys
import time
import uuid
import logging
from collections import Counter

from langgraph.types import Command

from src.agent.graph import build_graph

logging.basicConfig(level=logging.INFO, format="%(message)s")
for _noisy in ("httpx", "httpcore", "groq"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


def main() -> None:
    request = " ".join(sys.argv[1:]) or input("Hiring request: ")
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
    print("Kept titles   :", Counter(p.title for p in kept).most_common(8))
    print("Dropped titles:", Counter(p.title for p in dropped).most_common(8))
    print("Salary disclosed (relevant):", sum(p.salary_disclosed for p in kept), "/", len(kept))

    print("\n--- RUN NOTES ---")
    for n in final.get("run_notes", []):
        print("-", n)
    for e in final.get("fetch_errors", []):
        print("! FETCH:", e)
    print("\nFINAL PLAN:", final.get("search_plan"))
    print(f"Elapsed: {elapsed:.0f}s")


if __name__ == "__main__":
    main()