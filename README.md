# Wealth Advisor Copilot

An advisor-in-the-loop tool for drafting investment recommendations. A language
model produces a draft; a human advisor reviews, revises and signs it off; only
then can a client-facing PDF be exported. Every step is recorded.

The design goal is not to automate advice. It is to make sure the document a
client receives is exactly the document a qualified human approved — and to be
able to prove it afterwards.

---

## Contents

- [Why the audit trail is the product](#why-the-audit-trail-is-the-product)
- [Architecture](#architecture)
- [Setup](#setup)
- [Running it](#running-it)
- [The advisor workflow](#the-advisor-workflow)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Testing](#testing)
- [Known limitations](#known-limitations)

---

## Why the audit trail is the product

In a regulated advice workflow, "the model suggested this" is not a defence.
What matters is which human approved what, when, and on what basis.

That shapes three decisions in this codebase:

**A recommendation is generated once and persisted immediately.** Every derived
artefact — explanation, compliance review, client report — is stored as a column
on that same row. They cannot drift from the advice they describe.

**Revisions never overwrite.** Advisor feedback creates a *new* record linked to
its parent via `parent_id`; the parent is marked `superseded`. The full lineage
of what was advised and why it changed stays intact.

**Gates are enforced server-side.** Approval requires a report to exist. PDF
export requires approval. These are checked in the API, not hidden in the UI, so
they cannot be bypassed by calling the endpoint directly.

---

## Architecture

```
┌──────────────────┐        HTTP        ┌──────────────────────┐
│  Streamlit UI    │ ─────────────────► │   FastAPI backend    │
│  frontend/app.py │ ◄───────────────── │   backend/main.py    │
└──────────────────┘                    └──────────┬───────────┘
                                                   │
                        ┌──────────────────────────┼──────────────────┐
                        ▼                          ▼                  ▼
                ┌───────────────┐        ┌─────────────────┐  ┌─────────────┐
                │  backend/     │        │  SQLAlchemy     │  │  reportlab  │
                │  llm.py       │        │  models.py      │  │  pdf_gen.py │
                │  (1 provider  │        │  ─────────────  │  │             │
                │   boundary)   │        │  SQLite         │  │             │
                └───────┬───────┘        └─────────────────┘  └─────────────┘
                        │
              Gemini  ◄─┴─►  Anthropic        (selected by LLM_PROVIDER)
```

### Files

```
backend/
  main.py                   FastAPI app: 12 endpoints, central error mapping
  models.py                 Recommendation model — the audit record
  database.py               Engine, session factory, get_db dependency
  llm.py                    Single provider boundary: retries, timeouts, config
  recommendation.py         ─┐
  explanation_generator.py   │
  compliance_checker.py      ├─ prompt builders; all call llm.generate()
  report_generator.py        │
  revision_generator.py     ─┘
  compliance_rules.py       Deterministic policy checks (no model involved)
  pdf_generator.py          Markdown → PDF, hardened against untrusted input
  sample_data.py            Demo client profiles
  test_flow.py              End-to-end workflow and gate enforcement
  test_compliance_rules.py  Policy rules, parsing, determinism
  test_llm.py               Provider selection, retries, credential handling
  test_pdf.py               PDF escaping, markdown rendering, fuzzing

frontend/
  app.py                    Streamlit advisor dashboard

database/
  wealth.db                 SQLite (created on first run; git-ignored)
```

### The single LLM boundary

Every model call goes through `llm.generate(prompt)`. Nothing else in the
codebase knows which provider is behind it, holds an API key, or handles a
retry. Adding a provider means editing one file; so does changing the timeout
policy.

---

## Setup

Requires **Python 3.10+** (tested on 3.12 and 3.14).

```bash
git clone <your-repo-url>
cd wealth-advisor-copilot

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### API key

```bash
copy .env.example .env         # Windows
# cp .env.example .env         # macOS / Linux
```

Then edit `.env` and add a key. A free Gemini key is available at
[aistudio.google.com/apikey](https://aistudio.google.com/apikey):

```
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-key-here
```

`.env` is git-ignored. Never commit it.

---

## Running it

Two processes, two terminals. Both from the **project root**.

```bash
# Terminal 1 — API
uvicorn backend.main:app --reload

# Terminal 2 — UI
streamlit run frontend/app.py
```

| What | Where |
|---|---|
| Advisor dashboard | http://localhost:8501 |
| API docs (Swagger) | http://127.0.0.1:8000/docs |
| Config check | http://127.0.0.1:8000/health |

If something looks misconfigured, hit `/health` first — it reports the active
provider, the model name, and whether a key was found. It never returns the key
itself.

---

## The advisor workflow

```
   ┌─────────────────────┐
   │ Select client       │
   └──────────┬──────────┘
              ▼
   ┌─────────────────────┐   ← the ONLY point where advice is generated;
   │ Generate            │     persisted immediately as status=draft
   └──────────┬──────────┘
              ▼
   ┌─────────────────────┐
   │ Explain             │   ← both read the STORED advice and cache
   │ Compliance check    │     their output against the same row
   └──────────┬──────────┘
              ▼
   ┌─────────────────────┐
   │ Generate report     │
   └──────────┬──────────┘
              │
      ┌───────┴────────┐
      ▼                ▼
┌───────────┐   ┌──────────────────┐
│  Approve  │   │ Request revision │ → new record, parent superseded,
└─────┬─────┘   └──────────────────┘   artefacts deliberately NOT carried over
      ▼
┌─────────────────────┐
│ Download PDF        │   ← rendered from the stored, approved report.
└─────────────────────┘     Nothing is regenerated here.
```

Four model calls per session. Re-clicking any button returns the cached
artefact rather than spending another call, so a second click cannot produce a
second, divergent answer. Pass `?refresh=true` to regenerate deliberately.

### Record lifecycle

| Status | Meaning |
|---|---|
| `draft` | Generated, awaiting advisor review |
| `approved` | Signed off; PDF export unlocked; further revision blocked |
| `superseded` | Replaced by a revision; retained for the audit trail |

Independently, each record carries a `rule_status` of `pass`, `warn` or `fail`
from the deterministic checks. A `fail` blocks approval unless overridden with
a recorded justification.

---

## Compliance: two layers

The word "compliance" covers two different things here, and the codebase keeps
them apart deliberately.

### 1. Deterministic rules — `backend/compliance_rules.py`

Arithmetic checks against firm policy, evaluated in Python. No model call, no
network, same answer every time. These run automatically on every generation
and revision, because they are free.

| Rule | Check |
|---|---|
| `allocation_parsed` | An allocation could be machine-read at all |
| `allocation_total` | Weights sum to 100% within tolerance |
| `equity_band` | Equity exposure fits the risk profile's band |
| `concentration` | No single asset class exceeds the cap |
| `cash_floor` | Minimum liquidity buffer maintained |
| `alternatives_cap` | Speculative exposure within the profile's ceiling |
| `unclassified_holdings` | Every holding mapped to a policy category |

Each finding cites the numbers that produced it — *"Equity is 85%, 50
percentage points above the Conservative band of 0–35%"*, not *"appears
non-compliant"*. Asset names are aggregated by category first, so three equity
lines of 40/35/15% correctly register as 90% equity rather than passing
individually.

A `FAIL` **blocks sign-off.** A `WARN` does not — a formatting problem or a thin
cash buffer is not a suitability judgement.

### 2. Model review — `backend/compliance_checker.py`

A prose review by the language model, covering things rules cannot express. It
runs alongside the rules and is stored in a separate column, because the two
make different kinds of claim and conflating them would hide which is which.

### The override path

Real compliance always has an override. The difference is whether it is
recorded.

When rules return `FAIL`, approval returns `409` until the advisor supplies
`override_reason`. That justification is stored permanently on the record,
timestamped, and displayed in the audit trail — so the question "who overrode
which finding, and why" always has an answer.

The evaluation also stores the POLICY snapshot that produced it, meaning a
finding from six months ago stays interpretable after thresholds change.

---

## API reference

| Method | Path | Notes |
|---|---|---|
| `GET` | `/` | Liveness |
| `GET` | `/health` | Provider, model, whether a key is configured |
| `GET` | `/clients` | Demo client profiles |
| `POST` | `/recommendations` | Generate + persist. The only generation point |
| `GET` | `/recommendations/{id}` | Fetch a record with all artefacts |
| `POST` | `/recommendations/{id}/explain` | Cached |
| `POST` | `/recommendations/{id}/compliance` | Cached, timestamped |
| `POST` | `/recommendations/{id}/report` | Cached |
| `POST` | `/recommendations/{id}/rules` | Re-evaluate policy rules; no model call |
| `POST` | `/recommendations/{id}/revise` | New record; parent superseded |
| `POST` | `/recommendations/{id}/approve` | 409 unless a report exists, and unless `override_reason` is supplied when rules failed |
| `GET` | `/recommendations/{id}/report/pdf` | 409 unless approved |
| `GET` | `/history` | Full audit trail, newest first |

### Error codes

| Code | Meaning | Advisor action |
|---|---|---|
| `404` | Client or record not found | — |
| `409` | Workflow gate violated, or blocked by a rule failure | Complete the prior step, or supply an override justification |
| `422` | Malformed request body | — |
| `500` | Misconfiguration (missing key, bad model name) | Fix `.env`, restart |
| `503` | Provider transiently unavailable, retries exhausted | Retry the step |

`503` and `500` are produced by central `@app.exception_handler` registrations,
so no endpoint carries its own `try/except`.

---

## Configuration

All optional except the API key. Set in `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` or `anthropic` |
| `GEMINI_API_KEY` | — | Required when provider is `gemini` |
| `ANTHROPIC_API_KEY` | — | Required when provider is `anthropic` |
| `GEMINI_MODEL` | `gemini-flash-latest` | Model override |
| `ANTHROPIC_MODEL` | `claude-sonnet-5` | Model override |
| `LLM_TIMEOUT_SECONDS` | `60` | Per-attempt wall clock limit |
| `LLM_MAX_ATTEMPTS` | `2` | Total attempts including the first |
| `LLM_RETRY_BACKOFF` | `1.0` | Base seconds for exponential backoff |

Provider model strings change over time. If a call fails with an unknown-model
error, check the provider's current model list and set the override.

### Switching provider

```
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-key
```

Then `pip install anthropic`. No application code changes.

Only transient failures are retried — `429` and `503`, plus connection-level
errors that never received a response. A `400` or `401` fails identically on a
second attempt, so retrying it would only delay the error message.

---

## Testing

```bash
pip install -r requirements-dev.txt

python -m pytest backend/ -q              # 170 tests
python -m pyright backend/ frontend/      # static type check
```

No API key or network access is required. Every model call is stubbed.

| File | Tests | Covers |
|---|---|---|
| `test_flow.py` | 31 | Workflow integrity, gates, override path, error mapping |
| `test_compliance_rules.py` | 62 | Allocation parsing, every policy rule, determinism |
| `test_llm.py` | 27 | Provider selection, retry policy, credentials |
| `test_pdf.py` | 51 | Escaping, markdown rendering, fuzzing |

Three tests are worth knowing about, because they pin the properties that
matter rather than just exercising code:

- **`test_all_artefacts_describe_the_same_advice`** — the stubs return a
  *different* string on every call by design. If any endpoint ever re-derives
  the advice instead of reading the stored row, the artefacts cite different
  versions and this fails.
- **`test_pdf_matches_the_approved_report`** — asserts no generator runs during
  PDF export, so the deliverable provably matches what was approved.
- **`test_fuzz_random_markup`** — 300 seeded random adversarial strings through
  the PDF renderer. Model output is untrusted input.
- **`test_evaluation_makes_no_model_call`** — monkeypatches `llm.generate` to
  raise. If the rule layer ever reaches for the model, the independence it
  provides is gone, so this asserts it never does.

---

## Known limitations

Stated plainly, because they affect how far the output should be trusted.

**Policy thresholds are illustrative.** The numbers in
`compliance_rules.POLICY` are placeholder defaults, not regulatory guidance.
A real deployment replaces them with the firm's own suitability policy. They
are collected in one dict specifically so that is a one-file change.

**The model's compliance narrative is not a control.** The deterministic rules
below *are* one. The LLM review runs alongside them and can catch things
arithmetic cannot express, but it is reviewing its own work and will tend to
approve. Treat it as a prompt for human attention.

**No authentication.** Every endpoint is open. Fine for a local demo; not
deployable as-is.

**Client data is hardcoded.** `sample_data.py` holds three fictional profiles.
There is no client CRUD and no real data source.

**Recommendations are not investment advice.** Output is a draft for review by a
qualified human. Nothing here is suitable for use with real client money.

**No numeric confidence score, deliberately.** An earlier version asked the
model for one and displayed it. That figure was uncalibrated — a
plausible-looking number sitting next to real money. It was replaced with Key
Assumptions and Limitations sections, which an advisor can verify or dispute.

**Single-process SQLite.** Adequate for one advisor on a laptop. Concurrent
writes would need Postgres.