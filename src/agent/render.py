from __future__ import annotations

from .models import Brief


def brief_to_markdown(b: Brief) -> str:
    where = f", {b.location}" if b.location else ""
    r, ho, rn = b.recommendations, b.hiring_outlook, b.run_notes
    lines = [
        f"# Talent Market Brief: {b.role}{where}",
        f"_Generated {b.generated_on}_",
        "",
        "## Summary",
        b.summary,
        "",
        "## Hiring outlook",
        f"**{ho.label}** ({ho.confidence} confidence; demand-side proxy): {ho.reason}",
        "",
        "## Insights",
    ]
    for i in b.insights:
        lines.append(f"- **[{i.confidence} confidence · {i.n_postings} postings]** {i.finding}")

    lines += ["", "## Recommendations", f"- **Suggested job title:** {r.job_title}"]
    if r.salary_band:
        sb = r.salary_band
        caveat = f"{sb.confidence} confidence" + ("; directional only" if sb.confidence == "Low" else "")
        lines.append(
            f"- **Salary band (middle 50%):** {sb.currency} {sb.low:,.0f} to {sb.currency} {sb.high:,.0f} per {sb.period} "
            f"(median {sb.currency} {sb.median:,.0f}; {sb.n} postings with disclosed pay; {caveat})"
        )
    else:
        lines.append("- **Salary band:** not enough disclosed pay data to recommend a band")
    if r.top_skills:
        basis = (
            f" ({r.skills_confidence} confidence, based on {r.skills_n} postings with extractable skills)"
            if r.skills_confidence else ""
        )
        lines.append("- **Skills to lead the job description with:** " + ", ".join(r.top_skills) + basis)
    else:
        lines.append("- **Skills to lead the job description with:** not enough data")

    lines += ["", "## Run notes"]
    if rn.questions_answers:
        for q, a in rn.questions_answers.items():
            lines.append(f"- Asked: {q} → Answered: {a}")
    else:
        lines.append("- No clarifying questions were needed")
    lines.append(
        f"- Postings: {rn.postings_fetched} fetched, {rn.postings_relevant} relevant, "
        f"{rn.postings_analysed} analysed for skills"
    )
    lines += [f"- {n}" for n in rn.notes]
    return "\n".join(lines) + "\n"