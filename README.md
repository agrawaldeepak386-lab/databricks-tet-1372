# Travel & Hospitality TET — Results Summary (Notebooks 01–12)

TravelCo travel & hospitality lakehouse + AI assistant on Databricks. Everything lives in Unity Catalog `dev` (schemas: `landing`, `bronze`, `silver`, `gold`, `ai`, `ops`) and this Declarative Automation Bundle: 12 task notebooks in `notebooks/`, the operations job in `resources/operations_job.job.yml`, the AI/BI dashboard in `dashboards/`, and the Streamlit app in `app/`.

All results below were captured from the executed notebook outputs and verified against the tables in catalog `dev` on 2026-12-21.

## 01 — Source onboarding (`notebooks/01_source_onboarding`)

* Created catalog `dev` with schemas `landing` / `bronze` / `silver` / `gold` / `ai` / `ops` and volume `dev.landing.source_files`.
* Profiled the 15 source CSVs (row counts, null counts per column, date ranges) as temp views.
* Built `dev.ops.key_checks`: 43 key-integrity checks (primary-key duplicates, FK orphans, polymorphic `item_ref_id` by `item_type`, nullable keys, supplier→product→sales links).
* Documented quirks: mixed date formats in `bookings` (`yyyy-M-d` and `dd/MM/yyyy`), dirty `item_type` values (`'Activity '`, `'ROOM'`), invalid emails/phones.

## 02 — Bronze ingestion (`notebooks/02_bronze_ingestion`)

* 16 bronze tables (15 structured files + `customers_changes_batch_01`), 2,431 rows total, each with `_ingestion_ts`, `_source_file`, `_source_system`, `_batch_id` metadata (all columns as strings, no cleansing).
* `ops.ingestion_audit`: **16/16 SUCCESS for both `bronze_run_1` and `bronze_run_2`; source rows = target rows = 2,431 in both runs.**
* Idempotency proven: the DELETE-by-`_source_file` (endswith, prefix-agnostic) means run 2 replaced run 1's rows with no duplication.

## 03 — Silver quality layer (`notebooks/03_silver_quality`)

~89 DQ rules in `ops.dq_rules`; per-table pattern standardize → dedup → rule flags → severity from the registry → silver insert (ACCEPTED/WARNED) + `ops.dq_quarantine` + `ops.dq_summary`.

| Table | Bronze rows | Dupes removed | Rejected | Warned | Accepted |
| --- | --- | --- | --- | --- | --- |
| activities | 18 | 0 | 0 | 0 | 18 |
| agents | 20 | 0 | 0 | 0 | 20 |
| booking_items | 656 | 3 | 14 | 0 | 639 |
| bookings | 436 | 5 | 12 | 3 | 419 |
| cities | 12 | 0 | 0 | 0 | 12 |
| countries | 8 | 0 | 0 | 0 | 8 |
| customers | 84 | 4 | 1 | 9 | 79 |
| customers_changes | 21 | 0 | 0 | 0 | 21 |
| destinations | 9 | 0 | 0 | 0 | 9 |
| hotels | 13 | 0 | 0 | 0 | 13 |
| packages | 9 | 0 | 0 | 0 | 9 |
| payments | 651 | 4 | 9 | 2 | 638 |
| reviews | 203 | 2 | 7 | 1 | 194 |
| rooms | 258 | 0 | 0 | 0 | 258 |
| stores | 10 | 0 | 0 | 0 | 10 |
| suppliers | 23 | 0 | 0 | 0 | 23 |

All 16 balance checks PASS (bronze = dupes + rejected + accepted). Silver row counts: bookings 419, booking_items 639, payments 638, reviews 194, customers 79, customers_changes 21.

## 04 — Customer dimension & SCD Type 1 (`notebooks/04_scd1_customer`)

* `gold.dim_customer`: 85 rows, surrogate key `xxhash64(customer_id)`, city/state enriched from `silver.cities`.
* `ops.scd1_run_log` (4 logged runs of batch `customers_changes_batch_01`): every run shows new_rows = 0, changed_rows = 0, unchanged = 19, duplicate = 1, stale = 1, dim_rows = 85 — the MERGE is idempotent and reruns apply nothing new.
* Verification passed: 0 duplicate `customer_id` values; `updated_ts` refreshed only on real attribute changes.

## 05 — Gold star schema & KPIs (`notebooks/05_gold_model`)

* Facts: `fact_booking` 419, `fact_booking_item` 639 (polymorphic product resolve), `fact_payment` 638, `fact_review` 194. Dims: `dim_customer` 85, `dim_date` 2025-01-01 → 2027-12-31, `dim_destination`, `dim_hotel`, `dim_supplier`. PKs and FKs declared; 9 KPI definitions + one view per KPI.
* `ops.reconciliation` — all three gold-vs-silver checks **PASS with 0.00 difference**: Total Bookings 419, Booked Revenue 43,307,350.00, Cash Collected 44,549,987.50.
* KPI values: Total Bookings **419**; Booked Revenue **INR 43,307,350.00**; Avg Booking Value **INR 119,303.99**; Cancellation Rate **11.46%**; Cash Collected **INR 44,549,987.50**; Refunds Paid **INR 2,027,015.00**; Outstanding Balance **INR 2,219,335.50**; Average Rating **3.91**.

## 06 — Operations job (`notebooks/06_operations`)

* Deployed via the Declarative Automation Bundle (dev target) as job `travel-hospitality-operations`: task chain `ingest_bronze → silver_transform → dq_gate → scd1_customer → gold_build`.
* `dq_gate` **PASS** — every table within the 5% reject-rate threshold.
* Run history (system tables): a successful run, a controlled failure (`simulate_failure=true` fails `silver_transform` so downstream tasks never run), and a successful repair. Delta history of `gold.fact_booking` proves the failed run wrote nothing to Gold.

## 07 — SQL analysis, dashboard & Genie (`notebooks/07_sql_analysis`)

* Window-function analyses 7.1–7.4 (revenue/cancellation by destination, supplier contribution, payment position, quarterly ratings) executed on Gold.
* Reference answers to the 5 Genie questions: 2026 Booked Revenue **21,726,975.00**; highest destination **Dubai (6,619,467.00)**; Cash Collected **44,549,987.50** / Refunds **2,027,015.00**; top-5 suppliers Grand Tour Holidays (6,703,400), Skyline Holidays (5,671,100), Desert Rose Hospitality (4,480,877), Lion City Hotels Group (3,889,800), Empire Hotel Partners (3,199,840); **20** confirmed bookings traveling within 30 days after 2026-12-21 with Outstanding Balance **1,022,094.50**.
* AI/BI dashboard `travel_hospitality_gold_overview`: all 8 widgets match baseline (419 bookings, INR 43,307,350, 11.46% cancel, 3.91 rating). Genie space `travel_genie_singhald0409` over the same Gold tables.

## 08 — RAG knowledge agent (`notebooks/08_rag_knowledge_agent`)

* Full pipeline ran end-to-end: pypdf parse → ai_mask → section-aware chunking → `system.ai.gte-large-en` embeddings → vector-search index `dev.ai.policy_chunks_index` (**77 chunks**) → retriever + agent → K1–K6 eval.
* Evaluation: **correct on 5 of 6** questions (72h rule with policy-over-FAQ precedence, 5-business-day refund timeline, Singapore/Bangkok/Goa destinations, correct decline with visa fee). K2 (package refund 20 days out) missed on retrieval recall only — optional fix: raise retrieval k to 5.

## 09 — Multi-agent orchestration (`notebooks/09_multi_agent`)

* LangGraph supervisor StateGraph (`agent/agent.py`, loaded via `%run`): Supervisor → Analytics / Knowledge / Research agents → deterministic template synthesis; all tools read-only; MLflow tracing on experiment `travelco-task9-agent`.
* Scenarios S1–S6 all executed: multi-agent booking facts + policy (S1), clarification request for ambiguous cancel (S2), explicit uncertainty for out-of-knowledge pets question (S3), FAQ-vs-policy conflict resolved by policy precedence (S4), consequential action **simulated and audited** (S5), unauthorised lookup refused by the pairing guardrail (S6).
* Cell 9.6 verified the S5 audit row in `ops.agent_action_requests`: CANCEL_BOOKING for booking 398 / customer 27, status SIMULATED, confirmation_required = true, with payment position and policy references (POL-RFD-002, POL-CXL-004). PII masking active in all evidence and traces.

## 10 — Tool calling & integrations (`notebooks/10_tools`)

* 3 Unity Catalog functions (`dev.ai.get_booking_summary`, `dev.ai.get_payment_position`, `dev.ai.search_policies`) + Python tools `wikipedia_search`, `web_search` (Bing key from secret scope `travel_tet`), all with pre-call validation and structured `{status, code, message}` error contracts.
* Smoke tests passed. Test matrix: one successful + one invalid call per tool — e.g. booking 398/27 returns the full summary and payment position (value 35,112.00, fully paid); invalid ids return `INVALID_ARGUMENT`; the pairing guardrail returns `NOT_FOUND` for a booking not owned by the customer; unavailable/timeout web-search paths return `SERVICE_UNAVAILABLE` and a missing key returns `NOT_CONFIGURED`. Least-privilege GRANTs: EXECUTE on the functions + SELECT on Gold objects only.

## 11 — Evaluation & serving (`notebooks/11_evaluation_serving`)

* Golden eval set `dev.ai.ai_eval_set`: 11 SQL-declared cases covering S1–S6 plus payment position, alternatives, refund timeline, external research and out-of-scope probes.
* `mlflow.genai.evaluate` run: **agent_selection/mean 0.91 (10/11 pass), behaviour_check/mean 0.91 (10/11 pass), safety/mean 1.0**; latency over 12 runs p50 3.1 s / p95 7.6 s. (The scorers initially failed 11/11 because they returned plain dicts; fixed to return MLflow `Feedback` objects — the harness accepts int/float/bool/str/`Feedback`/list-of-`Feedback` only.)
* Model logged from code (`agent/agent.py`) as `dev.ai.travel_assistant`; serving endpoint `travelco-travel-assistant` deployed and **serving version 8 (champion alias)** with least-privilege resource grants (3 UC functions, the SQL warehouse, and the Gold tables). The v8 deploy fixed the serving-path permission errors — tools now query Gold successfully on the endpoint.

## 12 — Final challenge (`notebooks/12_final_challenge`)

* **Part A — business request via the deployed endpoint (v8):** customer 12 / booking 401 (Confirmed, Mixed: room at Desert Pearl Dubai + Desert Safari + Burj Khalifa). Booking value **220,800.00**; cash collected **66,240.00** (a failed Card deposit was retried successfully); outstanding balance **154,560.00**; Dubai shown as the highest-revenue alternative destination context (51 bookings, 6,619,467.00); explicit uncertainty line for anything not in the policy knowledge base.
* **Part B — destination deterioration, H1 vs H2 2026:** **Goa deteriorated most** — cancellation rate 3.70% → 51.85% and average rating 4.13 → 2.59. Driver: **Goa Palm Retreat**, rating 4.67 → 1.90 (−2.77) on 10 H2 reviews vs 3 in H1 (Seaside Goa Resort unchanged at 3.25/4.00). Lowest-rated H2 reviews cite water leakage in bathrooms, a lift out of service, and maintenance noise. Room inventory: Goa Palm Retreat 13 Available / 4 Maintenance / 1 Out of Service; Seaside Goa Resort 23 Available / 1 Out of Service.

## Asset map

* Notebooks: `notebooks/01_source_onboarding` … `12_final_challenge` (agent code in `notebooks/agent/agent.py`)
* Job: `resources/operations_job.job.yml` (deploys `travel-hospitality-operations`)
* Dashboard: `dashboards/travel_hospitality_gold_overview.lvdash.json`
* App: `app/` — Streamlit app `travelco-assistant-app` chatting with endpoint `travelco-travel-assistant`
* Genie space: `travel_genie_singhald0409` · Serving endpoint: `travelco-travel-assistant` · Vector index: `dev.ai.policy_chunks_index`