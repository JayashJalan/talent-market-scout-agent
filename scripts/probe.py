# probe.py
import os, json, httpx
from dotenv import load_dotenv
load_dotenv()
r = httpx.get("https://api.adzuna.com/v1/api/jobs/in/search/1",
    params={"app_id": os.environ["ADZUNA_APP_ID"], "app_key": os.environ["ADZUNA_APP_KEY"],
            "what": "data analyst", "where": "bangalore", "results_per_page": 50}, timeout=20)
jobs = r.json()["results"]
print(json.dumps(jobs[0], indent=2)[:2500])
print("with salary_min:", sum(1 for j in jobs if j.get("salary_min")))
print("description lengths:", sorted(len(j.get("description","")) for j in jobs)[:5], "...")
print("location sample:", jobs[0]["location"])
