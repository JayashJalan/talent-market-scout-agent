import os, httpx, yaml
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.tools import tool

load_dotenv()

# 1) Groq: structured output
class Ping(BaseModel):
    ok: bool
    note: str

llm = ChatGroq(model=os.environ["MODEL_PLANNER"], temperature=0)
print("structured:", llm.with_structured_output(Ping).invoke("Return ok=true and note='hi'"))

# 2) Groq: tool calling
@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

resp = llm.bind_tools([add]).invoke("What is 2+3? Use the tool.")
print("tool_calls:", resp.tool_calls)

# 3) Adzuna: India + US
for c in ["in", "us"]:
    r = httpx.get(
        f"https://api.adzuna.com/v1/api/jobs/{c}/search/1",
        params={"app_id": os.environ["ADZUNA_APP_ID"],
                "app_key": os.environ["ADZUNA_APP_KEY"],
                "what": "data analyst", "results_per_page": 5},
        timeout=20)
    d = r.json()
    print(c, r.status_code, "count:", d.get("count"),
          "salary_is_predicted sample:", [j.get("salary_is_predicted") for j in d.get("results", [])])