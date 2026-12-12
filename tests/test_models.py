from src.agent.models import Posting

BASE = {"id": 1, "title": "Data Analyst", "company": {"display_name": "X"},
        "description": "snippet", "created": "2026-11-06T08:53:55Z",
        "location": {"area": ["India", "Karnataka", "Bangalore"]},
        "salary_min": 800000, "salary_max": 1000000}


def test_real_salary_is_disclosed():
    p = Posting.from_adzuna({**BASE, "salary_is_predicted": "0"})
    assert p.salary_disclosed and not p.salary_predicted
    assert p.created.year == 2026


def test_predicted_salary_not_disclosed():
    p = Posting.from_adzuna({**BASE, "salary_is_predicted": "1"})
    assert p.salary_predicted and not p.salary_disclosed


def test_no_salary():
    raw = {k: v for k, v in BASE.items() if not k.startswith("salary")}
    p = Posting.from_adzuna({**raw, "salary_is_predicted": "0"})
    assert not p.salary_disclosed