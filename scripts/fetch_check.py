from langchain_groq import ChatGroq

from src.agent.config import get_settings
from src.agent.tools import search_jobs


def call(args):
    return search_jobs.invoke({"name": "search_jobs", "args": args, "id": "t", "type": "tool_call"})


m = call({"title": "data analyst", "country": "in", "where": "bangalore"})
print(m.content)
posts = m.artifact
print("disclosed salary:", sum(p["salary_disclosed"] for p in posts), "/", len(posts))
print("sample:", [(p["title"], p["company"]) for p in posts[:3]])

# model khud tool call decide kare
s = get_settings()
llm = ChatGroq(model=s.model_planner, temperature=0).bind_tools([search_jobs])
r = llm.invoke("Find recent Data Analyst and Business Analyst jobs in Bangalore, India.")
for tc in r.tool_calls:
    print("MODEL CALLED:", tc["name"], tc["args"])