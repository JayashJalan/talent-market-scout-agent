import sys
import uuid

from langgraph.types import Command

from src.agent.graph import build_graph


def main() -> None:
    request = " ".join(sys.argv[1:]) or input("Hiring request: ")
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}

    graph.invoke({"raw_request": request}, cfg)
    while True:
        snap = graph.get_state(cfg)
        if not snap.next:
            break
        questions = snap.tasks[0].interrupts[0].value["questions"]
        print("\nAgent needs clarification:")
        answers = [input(f"  {i}. {q}\n     > ") for i, q in enumerate(questions, 1)]
        graph.invoke(Command(resume=answers), cfg)

    final = graph.get_state(cfg).values
    print("\n--- RUN NOTES ---")
    for n in final.get("run_notes", []):
        print("-", n)
    print("\nSEARCH PLAN:", final.get("search_plan"))


if __name__ == "__main__":
    main()