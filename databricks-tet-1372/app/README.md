# TravelCo Travel & Hospitality Intelligence Assistant — Databricks App (Task 12)

A Streamlit chat interface over the deployed **Model Serving endpoint
`travelco-travel-assistant`** (which serves UC model `dev.ai.travel_assistant`,
the Task 9 multi-agent LangGraph workflow wrapped in Task 11). The app never
runs the agent itself — it is a thin client, so notebook code and endpoint code
stay untouched.

## Files

- `app.py` — Streamlit chat UI + endpoint client.
- `app.yaml` — app configuration; carries the **endpoint name** via the
  `SERVING_ENDPOINT_NAME` environment variable.
- `requirements.txt` — `streamlit`, `databricks-sdk`.

## Configuration & security (no tokens in code)

- **Endpoint name comes from app configuration**: `app.yaml` sets
  `SERVING_ENDPOINT_NAME=travelco-travel-assistant`; `app.py` reads it via
  `os.environ`. To point the app at a different endpoint, edit `app.yaml` only.
- **No tokens in code**: `WorkspaceClient()` uses the OAuth credentials that
  the Apps runtime injects for the app's **service principal**. Authorization
  on the endpoint is enforced by that service principal's `CAN_QUERY` grant —
  nothing is embedded in the source.

## What every response shows

1. **The answer** (assembled by the agent from retrieved evidence only).
2. **Sources grouped by evidence type** — parsed from the labeled sections the
   agent guarantees in every answer:
   - *Internal data (TravelCo systems)* — booking/payment facts from read-only
     UC functions and `dev.gold` tables;
   - *Internal policy documents* — RAG passages (`POL-*` / `FAQ-*` documents);
   - *External research (public web)* — Wikipedia / web search results.
3. **Agents & tools used** — the specialist agents (Analytics / Knowledge /
   Research) and their tools, mapped from the evidence sections present.
4. **Clear status and error messages** — endpoint timeout, endpoint not found,
   permission denied, rate limiting, and empty responses are surfaced with
   actionable messages; the agent's own uncertainty and tool-error statements
   pass through to the user verbatim.

## Permissions model (per the task requirements)

| Grant | Object | Principal |
| --- | --- | --- |
| `CAN_USE` | the app | the author and the evaluator only |
| `CAN_QUERY` | serving endpoint `travelco-travel-assistant` | the app's service principal |

## Run / deploy

```bash
databricks apps deploy travelco-assistant-app \
  --source-code-path /Workspace/Users/singhald0409@gmail.com/databricks-tet-1372/databricks-tet-1372/app
```

The app must be **running** at submission time: check
`Compute → Apps → travelco-assistant-app`, or `databricks apps get
travelco-assistant-app` and confirm `app_status.state == RUNNING`.
