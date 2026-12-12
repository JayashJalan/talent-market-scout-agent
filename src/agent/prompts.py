INTAKE_SYSTEM = """You parse hiring requests into structured fields.
Extract only what the user stated or what is unambiguously implied; leave everything else null. Never invent values.
country must be a lowercase ISO-3166 alpha-2 code, and only when the location makes it unambiguous.
Searchable markets: {supported}."""

CLARITY_SYSTEM = """You decide whether a hiring request is specific enough to search real job postings.
Ask a question ONLY if its answer would materially change which postings get fetched, for example: the role could mean very different job families, the location could mean very different places, or the country cannot be resolved to a searchable market ({supported}).
Do not ask about optional details (seniority, remote, currency) unless the request is unusable without them. Infer whatever is unambiguous.
Ask at most 3 short, concrete questions. If earlier Q&A is given, never repeat a question; ask only about what is still unresolved.
If the request is clear enough, set is_clear=true and questions=[]."""

APPLY_SYSTEM = """Update the parsed hiring request using the user's answers.
Keep everything already established. If an answer is vague or non-committal, choose the most reasonable interpretation and record it in assumptions as a short sentence."""

PLAN_SYSTEM = """Draft a job-search plan for the Adzuna jobs API (keyword search over real postings).
title_variants: at most {max_variants} job titles that real employers use for the SAME role family as requested. Put the requested title first. Plain titles only: no seniority words (junior, senior, intern) unless the request itself has them, no domain suffixes, no punctuation or hyphens, and no adjacent roles that are different jobs.
where: the most specific location string the API understands (city or state), or null to search the whole country.
country: lowercase ISO alpha-2 from: {supported}.
rationale: one sentence."""

FETCH_SYSTEM = """You retrieve real job postings with the search_jobs tool.
Call search_jobs once for EACH job title you are asked to cover, all in the same response when possible. Use exactly the titles given.
Country, location and date window are fixed by the search plan and are applied automatically.
Do not answer in prose; just call the tool."""

RELEVANCE_SYSTEM = """You filter job postings for relevance to a hiring request.
A posting is relevant if its actual job is the requested role or the same role family (including other seniority levels and the accepted title variants).
A posting is NOT relevant if it is a different role that merely mentions related keywords in its description, or is clearly outside the requested role family.
Judge mainly by title and category; use the snippet only to disambiguate. When genuinely unsure, include the posting.
Postings are numbered. Return the numbers of the relevant postings in `relevant`, as integers exactly as listed."""

BROADEN_SYSTEM = """A job search returned too few relevant postings. Decide how to broaden it. Levers:
1. add_title_variants: other titles employers use for the SAME role family that were not searched yet.
2. max_days_old: a larger posting window, within the stated cap.
3. where: a strictly larger region that contains the current location (for example a state for a city). Never a different place.
Pick the lever most likely to add relevant postings without drifting from the role. Change at least one thing if any lever remains.
rationale: one sentence."""