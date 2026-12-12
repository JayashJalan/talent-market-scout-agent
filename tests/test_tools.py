from src.agent import tools
from src.agent.models import Posting


def _p(id, title="Data Analyst", company="X", city="Bangalore"):
    return Posting(id=id, title=title, company=company, location_area=["India", "Karnataka", city])


def _call(args):
    return tools.search_jobs.invoke({"name": "search_jobs", "args": args, "id": "t", "type": "tool_call"})


def test_dedupe_by_id_and_content():
    out = tools.dedupe_postings([_p("1"), _p("1"), _p("2"), _p("3", company="Y")])
    assert [p.id for p in out] == ["1", "3"]


def test_unsupported_country_no_network():
    m = _call({"title": "x", "country": "zz"})
    assert m.artifact == [] and "supported" in m.content.lower()


def test_pagination_stops_on_short_page(monkeypatch):
    calls = []

    def fake(client, country, page, params):
        calls.append(page)
        n = 50 if page == 1 else 10
        return {"count": 60, "results": [{"id": f"{page}-{i}", "title": "T", "description": "d"} for i in range(n)]}

    monkeypatch.setattr(tools, "_get_page", fake)
    postings, total, errs = tools.fetch_postings("t", "in")
    assert len(postings) == 60 and calls == [1, 2] and total == 60 and not errs