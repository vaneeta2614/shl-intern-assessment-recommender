# Approach Document — SHL Assessment Recommender

## Problem framing
The core tension is between two failure modes the spec calls out explicitly: hallucinating
assessments that don't exist, and being too rigid to handle a non-scripted, multi-turn
conversation where users volunteer info out of order or change constraints mid-stream. I
treated this as a retrieval-grounded generation problem with a hard validation boundary,
rather than trusting the LLM's output directly, because instructions alone don't guarantee
zero hallucination and the hard evals fail the whole submission on any catalog violation.

## Data
`scraper.py` walks `shl.com/products/product-catalog/?start=N&type=1` (Individual Test
Solutions only, `type=1` — Pre-packaged Job Solutions use `type=2` and are excluded per the
spec), 12 rows per page, until a page returns no new items, then visits each product's detail
page for its description, job levels, languages, and duration. This runs at deploy/build time
(Render's build environment has open internet; my dev sandbox is restricted to a short domain
allowlist that excludes shl.com, so I couldn't scrape the full ~380-item catalog from inside
this conversation). I shipped `data/catalog_seed.json`, a 12-item hand-curated fallback
covering each test-type category, so the service is runnable and testable immediately; the
real deployment should run with `--build-arg RUN_SCRAPE=1` so the full catalog is baked in.

## Retrieval
TF-IDF (unigrams+bigrams, English stopwords removed) over `name + description + test_type
names + job_levels + languages`, cosine similarity, top-15 candidates. I chose this over an
embedding API for three reasons: zero additional cost/dependency/latency beyond scikit-learn,
determinism (same query always ranks the same, which matters for debugging false negatives),
and because a few-hundred-row catalog doesn't need semantic embeddings to get good recall on
role/skill keyword queries — this is a domain where the vocabulary (Java, SQL, OPQ, cognitive
ability) is fairly literal. The trade-off is weaker performance on queries phrased very
abstractly ("someone who thinks on their feet" instead of "situational judgement") — the
router's job of translating the conversation into a cleaner search query partially compensates
for this, but it's the weakest link and where I'd invest in embeddings first if recall on
holdout traces came back low.

## Agent design: two LLM calls, one validation gate
1. **Router** (`prompts.ROUTER_SYSTEM`) reads the full conversation and outputs JSON:
   intent (clarify/recommend/refine/compare/off_topic/injection), a reconstructed search
   query pulled from the *entire* history (not just the last turn, so a role stated in turn 1
   still grounds retrieval in turn 5), an optional test-type filter, and comparison targets.
2. Candidates are retrieved from the catalog in Python (not by the LLM), based on the
   router's intent — full search for recommend/refine, targeted per-term search for compare.
3. **Generator** (`prompts.GENERATOR_SYSTEM`) receives the conversation, the intent, and only
   the retrieved candidates (name/url/type/description snippet) and is told it may only ever
   reference those exact name+url pairs. It produces the user-facing reply and shortlist.
4. **Validation gate** (`agent._validate_recommendations`): every returned recommendation is
   checked by exact name+URL match against the real catalog JSON. Anything that doesn't match
   — a paraphrased name, a slightly wrong URL, an outright invention — is silently dropped.
   If everything the model proposed gets dropped, I don't just return an empty list next to
   confident-sounding text (that would look like a bug to the evaluator); I replace the reply
   with an honest "couldn't confidently match, can you rephrase" and keep `end_of_conversation:
   false`, since a bad answer with a graceful clarification is safer than a bad answer that
   sounds finished.

Off-topic and injection intents skip the generator entirely and return a fixed, on-brand
refusal — no need to spend a second LLM call, and it removes any chance of the generator
getting talked into leaking scope under adversarial pressure.

Clarify/recommend/refine/compare all share one generator prompt rather than four separate
ones, driven by the `intent` field, so the "only use CANDIDATES, never invent" rule and the
scope/refusal rules are defined exactly once and can't drift out of sync across paths.

## Handling the required behaviors
- **Clarify**: router intent=`clarify` when no role/skill/type signal exists yet; generator is
  told explicitly not to recommend in that branch.
- **Recommend**: intent=`recommend`, full-history query.
- **Refine**: I keep no server-side state (API is stateless per spec) — "refine" is detected
  by the router noticing a shortlist already appeared earlier in the same message history
  (checked via `_has_prior_shortlist`, a cheap heuristic scanning prior assistant turns for a
  shl.com URL) plus a changed constraint in the latest user turn. The generator is told to
  respect prior constraints the user hasn't contradicted and clearly reflect the new one.
- **Compare**: router extracts named assessments into `compare_terms`; each is searched
  individually so both sides of the comparison get a fair shot at being retrieved even if one
  term dominates a combined query; generator is told to answer only from retrieved
  descriptions, and to admit if a named assessment isn't in the catalog rather than guessing.

## What didn't work / trade-offs I'd revisit with more time
- A single-call design (router + generator merged) was my first attempt; it made the "only
  use retrieved items" instruction harder to keep the model honest about, because the
  candidate list and the decision of what to search for were entangled in the same prompt.
  Splitting them made the validation step much easier to reason about and test in isolation.
- I didn't have access to the assignment's 10 labeled traces from inside this sandbox (the
  download link isn't fetchable here), so `eval_traces.py` is a harness built to the schema
  described in the assignment (persona + facts + expected shortlist) but untested against the
  real files — it should be run once the traces are unzipped locally before submission.
- I would not ship the seed catalog to production; it exists purely so `/health` and `/chat`
  are exercisable without the full scrape, and the README calls this out explicitly.

## AI tool usage disclosure
I used Claude (this environment's agentic coding tools) to draft and iterate the code, run the
test suite, and check it end-to-end with mocked LLM calls before writing this document. The
architecture decisions (two-call split, hard validation gate, TF-IDF choice, stateless
refine-detection heuristic) and the trade-offs above are the ones I'd defend in the technical
interview.
