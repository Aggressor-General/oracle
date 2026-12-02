
PRD — Two-Person Execution Plan
Product: Oracle — Cross-Domain Event Prediction Engine
Document: Two-Person Execution Plan (companion to PRD v2.1)
Version: 1.0
Date: 2 December 2026
Team: 2 engineers (Architect + Developer), 25 hrs/week each

0. Purpose of this document
PRD v2.1 defined a 4-developer plan. The team now has 2 engineers. This document re-splits the same product scope across 2 people, defines which files each person owns, sets integration checkpoints, and prescribes a Git workflow that avoids file-level conflicts.

Product decisions are unchanged. This is an execution plan, not a product revision.

1. The two workstreams
The split is along the frozen interface in models/base.py. Stream A produces data and hands it to Stream B through the FixtureContext dataclass. Stream B consumes it and produces predictions. Neither touches the other's files.

Stream A — Data & Ingestion
Owner: Developer
Scope: Everything under data/ plus the league configuration file.
Deliverable: A clean, validated historical DataFrame that Stream B can fit models on, plus a FixtureContext factory for upcoming fixtures.

Stream B — Modeling, Registry, API & Ops
Owner: Architect (you)
Scope: Everything under models/, backtest/, app/, scripts/, tests/, plus repo-level tooling.
Deliverable: The full prediction pipeline — fit, predict, backtest, gate, serve.

Why this split is conflict-free
Concern	Where it lives	Owned by
Data ingestion, scraping, validation	data/	Stream A
Feature store, coverage computation	data/	Stream A
League config	configs/leagues.yaml	Stream A
Frozen interfaces	models/base.py	Frozen — neither edits
Goal process model	models/processes/	Stream B
Backtest metrics & harness	backtest/	Stream B
Registry & promotion gate	models/registry.py	Stream B
API & schemas	app/	Stream B
Smoke tests & integration tests	scripts/, tests/	Each owns their own tests
The only file both streams need to understand is models/base.py. It is already frozen and merged. Neither stream edits it without Architect sign-off.

2. Task reassignment
Every task from PRD v2.1 is reassigned below. Tasks dropped from MVP are marked with a reason.

Stream A — Developer
Original ID	Task	Notes
A1	Source audit — event-level data	Which leagues have corners/cards/throws data. Produce configs/leagues.yaml.
A2	Historical ingestion pipeline	Python connectors for at least 2 sources. Idempotent, provenance-logged.
A3	Validation & normalization	Pydantic schemas for raw rows, team-name canonicalization, timezone normalization.
A4	Offline feature store	Parquet tables: match_results, match_events, team_form_rolling, head_to_head_stats.
A5	Coverage computation	Per (fixture, market) FULL/PARTIAL/INSUFFICIENT flags.
A6	Online feature store (Redis)	Deferred to V1. MVP uses Parquet lookups directly.
A7	Feature definition registry	configs/features.yaml — names, windows, leakage guards.
A8	Data quality monitoring	Logging-based checks for MVP (no Slack/PagerDuty until V1).
A2b	FBref scraper	Folded into A2.
A3b	Availability matrix	Part of A1 deliverable.
A5b	Coverage flag tests	Part of A5.
Stream A MVP deliverable: By end of Week 4, data/ contains a working pipeline that produces a validated history.parquet for one league (≥ 5 seasons of results, ≥ 3 seasons of corners/cards), and a fixtures_upcoming.parquet for scheduled matches.

Stream B — Architect
Original ID	Task	Notes
B0	pespila validation	✅ Done
B1	Frozen interfaces	✅ Done
B1a	Library wrapper layer	✅ Done
B2	Goals process	✅ Done
B3	Corners process	Week 5–6
B4	Throw-ins process	Deferred to V1. Coverage too sparse for MVP.
B5	Goal kicks process	Deferred to V1. Same reason.
B6	Cards process	Week 5–6
B7	Joint simulation engine	Week 6–7
B8	Outcome derivation engine (MVP markets)	Week 7
B9	Walk-forward harness	✅ Done
B10	Calibration layer	Week 7
B11	Model registry & gate	In progress (this session)
B12	Feature-augmented model	Deferred to V1.
B13	Second league validation	Deferred to V1.
C1	Prediction API contract	Week 5
C2	API implementation	Week 6
C3	Fixture scheduler	Week 7
C4	Refit scheduler	Week 8
C5	Monitoring & alerting	Week 8 (basic logging only for MVP)
C6	CI/CD pipeline	Week 2 (basic), Week 8 (with backtest gate)
C7	React dashboard	Deferred to V1.
C8	Deployment & runbook	Week 8
Stream B MVP deliverable: By end of Week 8, models/ handles goals + corners + cards with a joint simulation engine and outcome derivation; backtest/ enforces the promotion gate; app/ serves predictions via REST API; scripts/ provides end-to-end runs.

What got cut from MVP (and why)
Task	Reason
Throw-ins, goal kicks processes	Event data too sparse. Would fail coverage gate in most leagues.
Feature-augmented model (B12)	Requires stable baseline first. V1.
Second league validation (B13)	V1.
Redis online store (A6)	Parquet lookups are fast enough for MVP. V1.
React dashboard (C7)	API is the product at MVP. Dashboard is V1.
Full monitoring stack (C5)	Basic logging at MVP. Prometheus/Grafana at V1.
The MVP scope is now: goals, corners, cards, and result markets. That is still a genuinely useful product. It is not the full 200+ market vision — that comes in V1 once the pipeline is proven.

3. Week-by-week schedule
Week 1 (already in progress)
Stream	Task
A	A1 — Source audit. Decide which 1–2 leagues to target. Write configs/leagues.yaml. Check FBref/football-data.co.uk availability for corners and cards.
B	B11 — Registry & gate. Finish the current file-lock issue, run smoke test, merge.
Week 1 checkpoint (Friday): configs/leagues.yaml committed by A. Registry PR merged by B.

Week 2
Stream	Task
A	A2 — Ingestion pipeline. First connector (start with football-data.co.uk — easiest, CSV-based). Produce data/raw/matches.csv.
B	C6 (basic) — CI/CD. GitHub Actions: lint + test on every PR. Also: plan the corners/cards process interfaces.
Week 2 checkpoint: data/raw/matches.csv with 5 seasons of results. CI runs on all PRs.

Week 3
Stream	Task
A	A2 continued — FBref connector. Corners and cards per match. Also A3 — Validation. Pydantic schemas, canonical team names.
B	B3 — Corners process. sklearn.linear_model.PoissonRegressor per team. Feature requirements defined (documented in docstring for A to fill).
Week 3 checkpoint: data/processed/history.parquet — one row per match with home_goals, away_goals, home_corners, away_corners, home_cards, away_cards. This is the data handoff. Stream B is now unblocked.

Week 4
Stream	Task
A	A4 — Feature store. team_form_rolling (last N matches per team per process), head_to_head_stats. A5 — Coverage flags. Per-league, per-market classification.
B	B6 — Cards process. Similar structure to corners. Run backtest on real data — first honest metric against real history.
Week 4 checkpoint: First real backtest run. Corners and cards models producing predictions. Metrics reported against baseline.

Week 5
Stream	Task
A	A8 — Data quality. Matchday fixture counts, null rates per event type. A7 — Feature registry. configs/features.yaml.
B	C1 — API contract. OpenAPI spec for /fixtures/upcoming, /predictions/{fixture_id}. Freeze the response schema (including coverage flags).
Week 5 checkpoint: API contract signed off. Data quality dashboard logging.

Week 6
Stream	Task
A	Ongoing data ops. Weekly ingestion run, validate new data. Start on the second league (if A1 recommended two).
B	B7 — Joint simulation engine. Copula-based correlation across goals, corners, cards processes. C2 — API implementation. FastAPI routes wired to the registry.
Week 6 checkpoint: Joint predictions available. API serving them.

Week 7
Stream	Task
A	Second league ingestion. Prove the pipeline generalizes.
B	B8 — Outcome derivation. From joint samples, compute all MVP markets (result, O/U, BTTS, corners, cards). B10 — Calibration layer. Post-hoc calibration on validation folds. C3 — Fixture scheduler. Daily job to generate predictions for upcoming fixtures.
Week 7 checkpoint: 200+ markets derived. Calibration verified. Scheduler running.

Week 8 — MVP LAUNCH
Stream	Task
A	Data QA + documentation. Write data/README.md describing the pipeline, data provenance, update cadence.
B	C8 — Deployment & runbook. Deploy to staging. C4 — Refit scheduler. Weekly refit with gate enforcement. Final E2E test.
Week 8 checkpoint: All PRD §9 Definition-of-Done criteria met. API is live. Predictions serve with coverage flags.

4. Git workflow for two people
The single biggest risk with a 2-person team is merge conflicts. These rules prevent them:

Branch naming
text
main                               ← always protected, PR-only
feat/stream-a-<topic>              ← Developer's branches
feat/stream-b-<topic>              ← Architect's branches
fix/<topic>                        ← both streams, for hotfixes
The discipline
Never commit to main directly. Every change is a PR.

One PR per task. Small PRs (≤ 400 lines diff) merge faster and break less.

Pull main before starting a branch. Always branch from the latest main.

Rebase, don't merge, when syncing. git pull --rebase origin main keeps history linear.

Before pushing, run pytest and ruff check .. Both must pass.

PR title format: feat(stream-X): <task-id> — <short description>

Example: feat(stream-a): A2 — football-data.co.uk ingestion

PR template
Put this in .github/pull_request_template.md so it auto-populates:

markdown
## Stream
- [ ] Stream A (data)
- [ ] Stream B (modeling/API)

## Tasks (from PRD-2PERSON)
<!-- e.g. A2, A3 -->

## What this PR does
<!-- 2-3 sentences -->

## Files touched
<!-- List top-level directories only, to make conflicts visible at a glance -->

## Verification
- [ ] `ruff check .` passes
- [ ] `pytest` passes
- [ ] Smoke test (if applicable) passes

## Data dependency (Stream B only)
<!-- Which Stream A deliverable does this PR assume exists? -->
Weekly sync (Friday, 30 min)
Even with two people, do a 30-minute Friday call:

A: what landed this week, what's next

B: what landed this week, what's next

Integration check: does this week's checkpoint still hold?

Blocker check: is either stream waiting on the other?

The two streams must never be more than 1 week out of sync. If Stream B is blocked waiting for data, that's a scheduling failure, not a modelling failure.

5. Integration contract (the only file both streams care about)
models/base.py is the seam. Stream A hands Stream B a DataFrame. Stream B fits models on it. The contract:

What Stream A must produce — history.parquet
Column	Type	Required for	Notes
date	datetime64[UTC]	All processes	Kickoff date
league	string	All	Canonical league code, from configs/leagues.yaml
season	string	All	e.g. 2023-24
home_team	string	All	Canonical team name
away_team	string	All	Canonical team name
home_goals	int	Goals	Final score
away_goals	int	Goals	Final score
home_corners	int or null	Corners	Null if data unavailable
away_corners	int or null	Corners	Null if data unavailable
home_cards	int or null	Cards	Yellow + red, or configurable
away_cards	int or null	Cards	Same
referee	string or null	Cards	Canonical referee name
Nullable columns are permitted. Stream B uses the coverage_for method to decide whether to fit (FULL) or degrade to priors (INSUFFICIENT).

What Stream B produces — DistributionResult samples
Already defined in models/base.py. No change. Stream A does not need to know about this format — it's internal to Stream B.

Upcoming fixtures — fixtures_upcoming.parquet
Same columns as history, minus home_goals etc. This is what predict_distribution is called on. Stream A produces this on a daily schedule.

6. What each of you does tomorrow
Developer (Stream A) — tomorrow
Read docs/PRD.md (v2.1) — sections 1, 3, 5, 6, 7.

Read docs/PRD-2PERSON.md (this document) — sections 1, 2, 3, 5.

Read models/base.py — this is the interface you're feeding. Pay attention to FixtureContext.

Read configs/ (currently empty) and data/ (currently scaffolded).

Start task A1 — Source audit. Open configs/leagues.yaml and draft it:

yaml
leagues:
  EPL:
    name: "English Premier League"
    country: "England"
    primary_source: "football-data.co.uk"
    seasons_available: 10
    corners_available: true
    cards_available: true
    throw_ins_available: false
    goal_kicks_available: false
  # Add 1-2 more candidates:
  # LA_LIGA:
  #   ...
Commit via PR. Branch: feat/stream-a-a1-source-audit. PR title: feat(stream-a): A1 — source audit and league config.

Architect (Stream B) — tomorrow
Fix the file lock on models/registry.py (the VS Code issue from earlier).

Complete B11 — run the registry smoke test, verify all three attempts pass.

Commit via PR. Branch: feat/stream-b-b11-registry. PR title: feat(stream-b): B11 — model registry and promotion gate.

After B11 merges, start feat/stream-b-c6-ci — basic GitHub Actions CI that runs pytest and ruff check . on every PR. This is what keeps the developer's PRs honest.

7. Definition of done for the two-person MVP
Week 4 checkpoint (data pipeline live)
□ data/processed/history.parquet exists with ≥ 5 seasons of results for one league
□ ≥ 3 seasons of corners and cards data (allowing nulls where unavailable)
□ Coverage flags computed per (match, market)
□ Corners and cards models producing predictions
Week 8 checkpoint (MVP launch)
□ API serves /fixtures/upcoming and /predictions/{fixture_id}
□ Every prediction response includes data_coverage flag per market
□ Backtest harness passes on real data (model beats baseline on Brier for FULL-coverage markets)
□ Model registry enforces promotion gate — no champion without backtest proof
□ Daily fixture scheduler runs without manual intervention
□ Weekly refit scheduler runs without manual intervention
□ Documented in README.md and docs/
8. What we are NOT promising
To be honest with each other upfront:

MVP will not produce "accurate predictions" on day one. It will produce calibrated probabilities with confidence intervals, measured against a baseline. Whether those probabilities are useful depends on the data quality and the leagues chosen — that's what the backtest harness will tell us.

Not all 200+ markets ship at MVP. Goals, corners, cards, result. Throw-ins, goal kicks, shots, saves are V1.

No React dashboard at MVP. API-only. Downstream consumers can build their own UI.

No automated deployment at MVP. Manual deploy per release. V1 adds CD.

Two-person timelines are tight. The 8-week plan assumes both people hit 25 hrs/week consistently. If either slips, we re-plan — we do not cut corners on the backtest gate.