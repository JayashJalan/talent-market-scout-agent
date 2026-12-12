import httpx
from langchain_groq import ChatGroq
from pydantic import BaseModel

from src.agent.config import get_settings


class Ping(BaseModel):
    ok: bool
    note: str


def main() -> None:
    s = get_settings()
    r = httpx.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {s.groq_api_key}"},
        timeout=20,
    )
    print("Models available to your key:")
    for mid in sorted(m["id"] for m in r.json().get("data", [])):
        print("  ", mid)

    print("\nStructured-output check:")
    for label, model in [("planner", s.model_planner), ("extractor", s.model_extractor), ("fallback", s.model_fallback)]:
        for method in ("json_schema", "function_calling"):
            try:
                llm = ChatGroq(model=model, temperature=0).with_structured_output(Ping, method=method)
                out = llm.invoke("Return ok=true and note='hi'")
                print(f"{label:10} {model:42} {method:17} OK   {out}")
            except Exception as e:
                print(f"{label:10} {model:42} {method:17} FAIL {type(e).__name__}: {str(e)[:70]}")


if __name__ == "__main__":
    main()