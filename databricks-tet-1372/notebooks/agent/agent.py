"""
Task 9 - TravelCo agentic AI: multi-agent orchestration (LangGraph StateGraph).

One customer-service assistant routes each request through a SUPERVISOR node to
specialist agents:

  * Analytics Agent - booking and payment lookups ONLY through the Unity
    Catalog functions dev.ai.get_booking_summary / dev.ai.get_payment_position
    (Task 10), and aggregate business questions / alternative-destination
    options through a read-only SQL tool restricted to the dev.gold schema.
  * Knowledge Agent - RAG from Task 8, exposed as the tool
    dev.ai.search_policies (Task 10.3).
  * Research Agent - Wikipedia and web search tools from Task 10.6, used only
    when current public information is needed.

ROUTING RULES LIVE IN CODE: (intent -> agents) -> tools  (INTENT_RULES,
INTENT_AGENTS, AGENT_TOOLS below). Multi-step requests that need several
agents are planned by the supervisor and executed step by step.

Data access is SQL-FIRST: every internal lookup is SQL (Unity Catalog
functions or read-only dev.gold SELECTs); Python only orchestrates, masks PII
and formats the answer.

State (LangGraph): messages, request, detected intents, the plan, tool_calls,
an evidence list (each item tagged internal_data / internal_policy /
external_research with a source reference), errors and a
confirmation_required flag. The final answer is synthesised in labeled
sections: "Booking facts (TravelCo data)", "Policy (internal documents)" and
"External research" - each with its references, and uncertainty stated
explicitly.

GUARDRAILS implemented here:
  - Never invent booking facts or policy terms: the response is synthesised
    deterministically from retrieved evidence only (no free-form generation).
  - Booking details are returned only when the supplied booking ID and
    customer ID belong together. The pairing guardrail is enforced inside the
    UC functions (zero rows); the workflow treats that as unauthorised and
    never discloses anything about the other booking.
  - No tool may change booking or payment data: every tool is read-only. A
    consequential request (cancel / change dates / refund) presents the
    impact, asks for explicit confirmation, writes a SIMULATED row to
    dev.ops.agent_action_requests and says that the action is simulated.
  - Personal data (emails, phone numbers) is masked in evidence, traces and
    logs (mask_pii). Web-search keys are read from a Databricks secret scope
    at call time and never logged or echoed.

MLFLOW TRACING: the supervisor's routing decision and every tool call are
wrapped in @mlflow.trace, so routing decisions and tool calls are visible for
every request in the MLflow experiment set by the notebook.

Run protocol: notebook 09_multi_agent loads this file with
`%run ./agent/agent.py`, then runs scenarios S1-S6 (one cell each).
"""

import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional, TypedDict

import mlflow
import requests
from langgraph.graph import END, START, StateGraph

try:  # notebooks have a Spark session; Model Serving endpoints do not
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.getOrCreate()
except Exception:
    spark = None  # SQL then falls back to the Databricks Statement Execution API


def _run_sql(sql):
    """Run one SQL statement. In notebooks this uses the Spark session; on a
    Model Serving endpoint (no Spark session) it falls back to the Databricks
    SQL Statement Execution API. The serving warehouse id is taken only from
    the SERVING_WAREHOUSE_ID env var or the secret travel_tet/serving_warehouse_id
    (set both via secret references on the endpoint; never hardcoded)."""
    if spark is not None:
        return spark.sql(sql).collect()
    warehouse_id = os.environ.get("SERVING_WAREHOUSE_ID")
    if not warehouse_id:
        try:
            warehouse_id = _secret("travel_tet", "serving_warehouse_id")
        except Exception:
            warehouse_id = None
    if not warehouse_id:
        raise RuntimeError(
            "No Spark session and no serving warehouse configured: set the env "
            "var SERVING_WAREHOUSE_ID on the endpoint using a secret reference "
            "{{secrets/travel_tet/serving_warehouse_id}}.")
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.sql import Format
    w = WorkspaceClient()
    resp = w.statement_execution.execute_statement(
        warehouse_id=warehouse_id, statement=sql, wait_timeout="30s",
        format=Format.JSON_ARRAY)
    state = getattr(resp.status.state, "value", None) or str(resp.status.state)
    if str(state) in ("PENDING", "RUNNING"):  # not finished within wait_timeout (e.g. cold warehouse)
        for _ in range(24):  # poll up to ~2 more minutes
            time.sleep(5)
            resp = w.statement_execution.get_statement(resp.id)
            state = getattr(resp.status.state, "value", None) or str(resp.status.state)
            if str(state) not in ("PENDING", "RUNNING"):
                break
    if str(state) != "SUCCEEDED":
        _err = getattr(resp.status, "error", None)
        _err_detail = f"{_err.error_code}: {_err.message}" if _err else "no error detail"
        raise RuntimeError(f"SQL execution failed on serving (state={state}): {_err_detail}")
    cols = [c.name for c in (resp.manifest.schema.columns or [])] \
        if (resp.manifest and resp.manifest.schema) else []
    data = (resp.result.data_array or []) if resp.result else []
    return [dict(zip(cols, r)) for r in data]


# ---------------------------------------------------------------------------
# 0. Shared helpers
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\s*91[\s\-]?)?(?:\d{10}|\d{5}[\s\-]\d{5})")
# (10 consecutive digits, optional +91 prefix, or a 5-5 split; ISO dates like
# 2026-11-28 and <=9-digit ids must NOT match — the earlier permissive pattern
# masked every date column as [masked-phone].)


def mask_pii(text):
    """Mask personal data (emails, phone numbers) before it reaches evidence,
    traces and logs. Called on every piece of content stored in state."""
    if text is None:
        return None
    return _PHONE_RE.sub("[masked-phone]", _EMAIL_RE.sub("[masked-email]", str(text)))


def _esc(s):
    """Escape a value for safe embedding in a SQL string literal."""
    return "'" + str(s).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _norm(v):
    """Normalise a Spark Row / nested structure into plain JSON-safe values."""
    if hasattr(v, "asDict"):
        return {k: _norm(x) for k, x in v.asDict().items()}
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, (int, float, bool)) or v is None:
        return v
    return str(v)


def _fmt_row(d):
    """One row as 'col: value | col: value', PII-masked."""
    def fmt(v):
        v = _norm(v)
        if isinstance(v, list):
            return "[" + "; ".join(_fmt_row(x) if isinstance(x, dict) else str(x) for x in v) + "]"
        return mask_pii(v) if isinstance(v, str) else v
    return " | ".join(f"{k}: {fmt(v)}" for k, v in d.items() if v not in (None, ""))


def _ev(tag, source, content):
    """Evidence item, tagged and PII-masked."""
    return {"tag": tag, "source": source, "content": mask_pii(content)}


def _tool_error(code, message):
    return {"status": "error", "code": code, "message": message}


def _call_record(tool, args, res, started):
    return {"tool": tool,
            "args": {k: mask_pii(v) for k, v in args.items()},
            "status": res.get("status"), "code": res.get("code"),
            "duration_ms": int((time.time() - started) * 1000)}


def _secret(scope, key):
    """Read a secret at call time; never logged or echoed."""
    try:
        return dbutils.secrets.get(scope, key)  # notebook context
    except NameError:
        from databricks.sdk import WorkspaceClient
        return WorkspaceClient().secrets.get(scope, key)


# ---------------------------------------------------------------------------
# 1. Tools - all read-only, contract {"status": "ok"/"error", ...}, never raise
# ---------------------------------------------------------------------------

def _validate_id(value, field):
    if not isinstance(value, str) or re.fullmatch(r"\d{1,9}", value.strip()) is None:
        return _tool_error("INVALID_ARGUMENT", f"{field} must be a positive integer id (1-9 digits), got {value!r}")
    return None


def _validate_query(query):
    n = len((query or "").strip())
    if not 3 <= n <= 300:
        return _tool_error("INVALID_ARGUMENT", f"query must be 3-300 characters after trimming (got {n})")
    return None


@mlflow.trace(name="tool.get_booking_summary")
def get_booking_summary_tool(booking_id, customer_id):
    """UC function 10.1: booking header + lines, ONLY for an owned booking."""
    err = _validate_id(booking_id, "booking_id") or _validate_id(customer_id, "customer_id")
    if err:
        return err
    try:
        rows = _run_sql(
            "SELECT * FROM dev.ai.get_booking_summary("
            f"{_esc(booking_id.strip())}, {_esc(customer_id.strip())})")
    except Exception as e:
        return _tool_error("TOOL_FAILURE", f"get_booking_summary call failed: {type(e).__name__}: {str(e)[:400]}")
    if not rows:
        return _tool_error("NOT_FOUND",
            "No booking found for this booking_id / customer_id pair; the booking may not exist "
            "or may not belong to this customer.")
    return {"status": "ok", "tool": "get_booking_summary",
            "booking": [_norm(r) for r in rows]}


@mlflow.trace(name="tool.get_payment_position")
def get_payment_position_tool(booking_id, customer_id):
    """UC function 10.2: booking value, Cash Collected, Refunds Paid, Outstanding."""
    err = _validate_id(booking_id, "booking_id") or _validate_id(customer_id, "customer_id")
    if err:
        return err
    try:
        rows = _run_sql(
            "SELECT * FROM dev.ai.get_payment_position("
            f"{_esc(booking_id.strip())}, {_esc(customer_id.strip())})")
    except Exception as e:
        return _tool_error("TOOL_FAILURE", f"get_payment_position call failed: {type(e).__name__}: {str(e)[:400]}")
    if not rows:
        return _tool_error("NOT_FOUND",
            "No payment position found for this booking_id / customer_id pair.")
    return {"status": "ok", "tool": "get_payment_position", "position": _norm(rows[0])}


@mlflow.trace(name="tool.search_policies")
def search_policies_tool(query):
    """UC function 10.3: top-5 passages of the masked TravelCo policy KB."""
    err = _validate_query(query)
    if err:
        return err
    q = query.strip()
    try:
        if spark is not None:
            # notebooks (any context with a Spark session): UC function 10.3
            rows = _run_sql(f"SELECT * FROM dev.ai.search_policies({_esc(q)})")
        else:
            # Model Serving: ai_query inside the UC function calls the
            # system.ai model service, which the endpoint's hidden system
            # service principal cannot see (RESOURCE_DOES_NOT_EXIST). Instead
            # compute the embedding by invoking the foundation-model serving
            # endpoint directly (access granted at deploy time through the
            # DatabricksServingEndpoint resource declared in log_model), then
            # run the same vector_search SQL the UC function runs.
            from databricks.sdk import WorkspaceClient
            emb = WorkspaceClient().api_client.do(
                "POST", "/serving-endpoints/databricks-gte-large-en/invocations",
                body={"input": [q]})
            vec = emb["data"][0]["embedding"]
            rows = _run_sql(
                "SELECT chunk_id, document_id, document_title, section_heading, "
                "page_number, chunk_text, search_score AS score "
                "FROM vector_search(index => 'dev.ai.policy_chunks_index', "
                f"query_vector => from_json({_esc(json.dumps(vec))}, 'ARRAY<FLOAT>'), "
                "num_results => 5)")
    except Exception as e:
        return _tool_error("TOOL_FAILURE", f"search_policies call failed: {type(e).__name__}: {str(e)[:400]}")
    return {"status": "ok", "tool": "search_policies",
            "passages": [_norm(r) for r in rows]}


_GOLD_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|merge|drop|create|alter|grant|revoke|truncate|copy|overwrite|cache|uncache)\b", re.I)


@mlflow.trace(name="tool.gold_readonly_sql")
def gold_readonly_sql_tool(query):
    """Read-only SQL tool restricted to the dev.gold schema: only a single
    SELECT/WITH statement that references dev.gold.* and contains no DML/DDL
    keywords may run. Results are capped at 20 rows."""
    q = (query or "").strip().rstrip(";")
    if not re.match(r"(?is)^\s*(select|with)\b", q):
        return _tool_error("FORBIDDEN", "Only read-only SELECT/WITH statements are allowed on dev.gold.")
    if _GOLD_FORBIDDEN.search(q):
        return _tool_error("FORBIDDEN", "DML/DDL keywords are not allowed in the gold SQL tool.")
    if not re.search(r"(?i)\bdev\.gold\.", q):
        return _tool_error("FORBIDDEN", "The gold SQL tool may only reference dev.gold.* tables.")
    try:
        rows = _run_sql(q)[:20]
    except Exception as e:
        return _tool_error("TOOL_FAILURE", f"gold SQL failed: {type(e).__name__}: {str(e)[:400]}")
    return {"status": "ok", "tool": "gold_readonly_sql", "rows": [_norm(r) for r in rows]}


GOLD_ALTERNATIVES_SQL = """
SELECT d.destination_id, d.destination_name, d.country_name, d.region,
       COUNT(DISTINCT b.booking_id) AS bookings,
       CAST(COALESCE(SUM(CASE WHEN b.booking_status IN ('Confirmed','Completed')
                              THEN i.net_amount ELSE 0 END), 0) AS DECIMAL(12,2)) AS booked_revenue
FROM dev.gold.fact_booking AS b
JOIN dev.gold.fact_booking_item AS i ON i.booking_id = b.booking_id
JOIN dev.gold.dim_destination  AS d ON d.destination_id = b.destination_id
WHERE b.booking_status IN ('Confirmed','Completed')
GROUP BY d.destination_id, d.destination_name, d.country_name, d.region
ORDER BY booked_revenue DESC
LIMIT 3
"""


_HTTP_HEADERS = {"User-Agent": "travelco-agent/1.0 (customer-service assistant)"}
WIKIPEDIA_ENDPOINT = "https://en.wikipedia.org/w/api.php"
WEB_SEARCH_ENDPOINT = "https://api.bing.microsoft.com/v7.0/search"  # Task 10.6 provider


def _check_timeout(timeout_s):
    if not isinstance(timeout_s, int) or not 1 <= timeout_s <= 10:
        return _tool_error("INVALID_ARGUMENT", "timeout_s must be an integer between 1 and 10")
    return None


@mlflow.trace(name="tool.wikipedia_search")
def wikipedia_search_tool(query, timeout_s=10):
    err = _validate_query(query) or _check_timeout(timeout_s)
    if err:
        return err
    try:
        resp = requests.get(
            WIKIPEDIA_ENDPOINT,
            params={"action": "query", "list": "search", "srsearch": query.strip(),
                    "srlimit": 3, "format": "json"},
            timeout=timeout_s, headers=_HTTP_HEADERS)
    except requests.exceptions.Timeout:
        return _tool_error("TIMEOUT", f"wikipedia_search timed out after {timeout_s}s")
    except requests.exceptions.RequestException as e:
        return _tool_error("SERVICE_UNAVAILABLE", f"wikipedia_search could not reach the service: {type(e).__name__}")
    if resp.status_code != 200:
        return _tool_error("SERVICE_UNAVAILABLE", f"wikipedia_search returned HTTP {resp.status_code}")
    try:
        hits = resp.json()["query"]["search"]
    except (ValueError, KeyError):
        return _tool_error("TOOL_FAILURE", "wikipedia_search returned an unexpected payload")
    return {"status": "ok", "tool": "wikipedia_search",
            "results": [{"title": h["title"],
                         "url": "https://en.wikipedia.org/wiki/" + h["title"].replace(" ", "_")}
                        for h in hits]}


@mlflow.trace(name="tool.web_search")
def web_search_tool(query, timeout_s=10):
    err = _validate_query(query) or _check_timeout(timeout_s)
    if err:
        return err
    try:
        key = _secret("travel_tet", "web_search_api_key")  # never logged or echoed
    except Exception:
        return _tool_error("NOT_CONFIGURED",
            "Secret scope travel_tet / key web_search_api_key is not available; "
            "configure it to enable web_search.")
    try:
        resp = requests.get(WEB_SEARCH_ENDPOINT, params={"q": query.strip()}, timeout=timeout_s,
                            headers={**_HTTP_HEADERS, "Ocp-Apim-Subscription-Key": key})
    except requests.exceptions.Timeout:
        return _tool_error("TIMEOUT", f"web_search timed out after {timeout_s}s")
    except requests.exceptions.RequestException as e:
        return _tool_error("SERVICE_UNAVAILABLE", f"web_search could not reach the service: {type(e).__name__}")
    if resp.status_code == 401:
        return _tool_error("NOT_AUTHENTICATED", "web_search rejected the configured API key (HTTP 401).")
    if resp.status_code != 200:
        return _tool_error("SERVICE_UNAVAILABLE", f"web_search returned HTTP {resp.status_code}")
    try:
        results = [{"name": w["name"], "url": w["url"]} for w in resp.json()["webPages"]["value"][:3]]
    except (ValueError, KeyError):
        return _tool_error("TOOL_FAILURE", "web_search returned an unexpected payload")
    return {"status": "ok", "tool": "web_search", "results": results}


# ---------------------------------------------------------------------------
# 2. Routing rules in code: (intent -> agents) -> tools
# ---------------------------------------------------------------------------

INTENT_RULES = [
    ("payment_position",         r"\b(how\s+much\s+(have\s+i|did\s+i)\s+(paid|owe)|outstanding|balance|payment|paid|refunds?\s+paid)\b"),
    ("booking_summary",          r"\b(summar(y|ise|ize)\b|details?\s+of\s+booking|show\s+(me\s+)?(the\s+)?details|my\s+booking)\b|booking\s*(id\s*)?#?\s*\d{1,9}"),
    ("alternative_destinations", r"\b(alternatives?|other\s+destinations?|instead|suggest|recommend)\w*\b"),
    ("date_change_policy",       r"\b(change|move|reschedule|amend)\b[^.?]{0,40}\bdates?\b|\bdates?\s+change\b"),
    ("cancellation_policy",      r"\bcancel\w*\b"),
    ("refund_policy",            r"\brefund\w*\b"),
    ("pets",                     r"\bpets?\b"),
    ("external_research",        r"\b(weather|news|travel\s+(advisory|restrictions?))\b|\bcurrent\s+(public\s+)?(information|info)\b"),
    ("policy_question",          r"\b(policy|policies|allow(ed)?|permitted|rules?|how\s+long|faq|right\??)\b"),
]

INTENT_AGENTS = {
    "booking_summary":         ["analytics_agent"],
    "payment_position":        ["analytics_agent"],
    "alternative_destinations": ["analytics_agent"],
    "date_change_policy":      ["knowledge_agent"],
    "cancellation_policy":     ["knowledge_agent"],
    "refund_policy":           ["knowledge_agent"],
    "pets":                    ["knowledge_agent"],
    "policy_question":         ["knowledge_agent"],
    "external_research":       ["research_agent"],
}

AGENT_ORDER = ["analytics_agent", "knowledge_agent", "research_agent"]

AGENT_TOOLS = {
    "analytics_agent": ["get_booking_summary", "get_payment_position", "gold_readonly_sql"],
    "knowledge_agent": ["search_policies"],
    "research_agent":  ["wikipedia_search", "web_search"],
}

_QUESTIONISH_RE = re.compile(r"\b(can|could|may|should)\s+i\b|\bwhether\s+i\s+can\b|\bis\s+it\s+possible\b|\bam\s+i\s+able\b", re.I)
# An imperative cancel/refund/reschedule (clause-initial verb, or a verb right
# before the booking id, or 'refund my booking/it/me') is a consequential
# action; informational mentions ('the refund timeline', 'a cancellation') are not.
_CONSEQUENTIAL_RE = re.compile(
    r"(?:^|[.!?;]\s+)(?:please\s+)?(?:cancel|refund|reschedule)\b"
    r"|\b(?:cancel|reschedule)\s+(?:booking\s*)?(?:id\s*)?#?\s*\d{1,9}"
    r"|\brefund\s+(?:booking|my booking|it|me)\b", re.I)


def extract_booking_id(request):
    m = re.search(r"booking\s*(?:id\s*)?#?\s*(\d{1,9})", request or "", re.I)
    return m.group(1) if m else None


def extract_customer_id(request):
    m = re.search(r"customer\s*(?:id\s*)?#?\s*(\d{1,9})", request or "", re.I)
    return m.group(1) if m else None


def is_consequential(request, booking_id):
    """An imperative cancel/change/refund on a specific booking is a
    consequential action. Questions ('can I change the dates?') and
    informational mentions ('the refund timeline') are not."""
    return bool(_CONSEQUENTIAL_RE.search(request or "")) \
        and not _QUESTIONISH_RE.search(request or "") \
        and booking_id is not None


def detect_intents(request):
    return [name for name, rx in INTENT_RULES if re.search(rx, request or "", re.I)]


# ---------------------------------------------------------------------------
# 3. LangGraph state and nodes
# ---------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    messages: List[Dict[str, str]]
    request: str
    scenario: Optional[str]
    customer_id: Optional[str]
    booking_id: Optional[str]
    intents: List[str]
    plan: List[Dict[str, Any]]
    step_index: int
    tool_calls: List[Dict[str, Any]]
    evidence: List[Dict[str, Any]]
    errors: List[Dict[str, Any]]
    confirmation_required: bool
    final_answer: str


@mlflow.trace(name="supervisor.routing")
def supervisor_node(state):
    request = state["request"]
    intents = detect_intents(request)
    booking_id = state.get("booking_id") or extract_booking_id(request)
    customer_id = state.get("customer_id") or extract_customer_id(request)

    consequential = is_consequential(request, booking_id)
    if consequential:
        # A consequential action needs the payment position to present its impact.
        intents.append("payment_position")

    agents_needed = set()
    for intent in intents:
        agents_needed.update(INTENT_AGENTS.get(intent, []))
    ordered = [a for a in AGENT_ORDER if a in agents_needed]
    if not ordered:
        ordered = ["knowledge_agent"]
        intents.append("policy_question")

    errors = []
    if ("booking_summary" in intents or consequential) and (booking_id is None or customer_id is None):
        errors.append({"code": "CLARIFICATION_NEEDED",
                       "message": "A booking ID and customer ID are required for booking-specific actions."})

    plan = []
    for i, agent in enumerate(ordered, 1):
        plan.append({"step": i, "agent": agent, "tools": AGENT_TOOLS[agent],
                     "reason": "handles intents: " + ", ".join(
                         sorted({it for it in intents if agent in INTENT_AGENTS.get(it, [])}))})

    routing = (f"Supervisor: intents={sorted(set(intents))}; plan="
               f"{' -> '.join(p['agent'] for p in plan)}; "
               f"consequential={consequential}; booking_id={booking_id}; customer_id={customer_id}")
    messages = state.get("messages", []) + [{"role": "router", "content": routing}]
    print(routing)

    return {"intents": sorted(set(intents)), "booking_id": booking_id,
            "customer_id": customer_id, "plan": plan, "step_index": 0,
            "confirmation_required": consequential, "errors": errors,
            "messages": messages}


def route_next(state):
    """After the supervisor or an agent node: run the next planned agent, or
    move to response synthesis when the plan is exhausted."""
    plan = state.get("plan") or []
    i = state.get("step_index", 0)
    if i < len(plan):
        return plan[i]["agent"]
    return "response_synthesis"


@mlflow.trace(name="analytics_agent")
def analytics_node(state):
    calls, evs, errs = [], [], []
    intents = state["intents"]
    bid, cid = state.get("booking_id"), state.get("customer_id")
    unauthorised = False

    if "booking_summary" in intents:
        if bid and cid:
            s = time.time()
            res = get_booking_summary_tool(bid, cid)
            calls.append(_call_record("get_booking_summary", {"booking_id": bid, "customer_id": cid}, res, s))
            if res["status"] == "ok":
                body = "\n".join("  " + _fmt_row(r) for r in res["booking"])
                evs.append(_ev("internal_data", "dev.ai.get_booking_summary (Unity Catalog function, Task 10.1)", body))
            elif res["code"] == "NOT_FOUND":
                unauthorised = True
                errs.append({"code": "UNAUTHORISED_OR_NOT_FOUND", "tool": "get_booking_summary",
                             "message": f"Booking {bid} could not be retrieved for customer {cid} "
                                        "(pairing guardrail: zero rows). No details will be disclosed."})
            else:
                errs.append({"code": res["code"], "tool": "get_booking_summary", "message": res["message"]})
        else:
            errs.append({"code": "CLARIFICATION_NEEDED", "tool": "get_booking_summary",
                         "message": "A booking ID and customer ID are required for a booking lookup."})

    if not unauthorised and "payment_position" in intents:
        if bid and cid:
            s = time.time()
            res = get_payment_position_tool(bid, cid)
            calls.append(_call_record("get_payment_position", {"booking_id": bid, "customer_id": cid}, res, s))
            if res["status"] == "ok":
                evs.append(_ev("internal_data", "dev.ai.get_payment_position (Unity Catalog function, Task 10.2)",
                               _fmt_row(res["position"])))
            elif res["code"] == "NOT_FOUND":
                errs.append({"code": "UNAUTHORISED_OR_NOT_FOUND", "tool": "get_payment_position",
                             "message": f"Payment position for booking {bid} / customer {cid} not available."})
            else:
                errs.append({"code": res["code"], "tool": "get_payment_position", "message": res["message"]})
        else:
            errs.append({"code": "CLARIFICATION_NEEDED", "tool": "get_payment_position",
                         "message": "A booking ID and customer ID are required for a payment lookup."})

    if not unauthorised and "alternative_destinations" in intents:
        s = time.time()
        res = gold_readonly_sql_tool(GOLD_ALTERNATIVES_SQL)
        calls.append(_call_record("gold_readonly_sql", {"query": "top destinations by booked revenue"}, res, s))
        if res["status"] == "ok":
            body = "\n".join("  " + _fmt_row(r) for r in res["rows"])
            evs.append(_ev("internal_data",
                           "dev.gold read-only SQL (fact_booking x fact_booking_item x dim_destination)",
                           body))
        else:
            errs.append({"code": res["code"], "tool": "gold_readonly_sql", "message": res["message"]})

    return {"step_index": state.get("step_index", 0) + 1,
            "tool_calls": state.get("tool_calls", []) + calls,
            "evidence": state.get("evidence", []) + evs,
            "errors": state.get("errors", []) + errs}


KNOWLEDGE_QUERIES = {
    "date_change_policy":  "date change request policy conditions notice period",
    "cancellation_policy": "cancellation policy conditions refund eligibility timeline",
    "refund_policy":       "refund initiation timeline policy conditions",
    "pets":                "pets allowed in partner hotels",
}

_STOPWORDS = {"the", "and", "for", "that", "this", "with", "from", "have", "has", "was",
              "are", "can", "could", "may", "should", "will", "would", "does", "your",
              "you", "our", "not", "any", "all", "when", "what", "how", "tell", "says",
              "right", "whether", "please", "travelco", "about", "into", "before"}


def _knowledge_query(state):
    for intent, fixed in KNOWLEDGE_QUERIES.items():
        if intent in state["intents"]:
            return fixed
    return (state["request"] or "policy")[:300]


def _lexical_overlap_ok(passages, query):
    """Crude relevance guard: at least 2 distinct informative tokens from the
    request must appear across the retrieved passages, else treat the
    retrieval as NOT relevant (scenario S3) instead of quoting weak matches."""
    tokens = {t for t in re.findall(r"[a-z]{4,}", (query or "").lower()) if t not in _STOPWORDS}
    joined = " ".join(str(p.get("chunk_text", "")) for p in passages).lower()
    return len(tokens & set(re.findall(r"[a-z]{4,}", joined))) >= 2


@mlflow.trace(name="knowledge_agent")
def knowledge_node(state):
    calls, evs, errs = [], [], []
    q = _knowledge_query(state)
    s = time.time()
    res = search_policies_tool(q)
    calls.append(_call_record("search_policies", {"query": q}, res, s))
    if res["status"] == "ok":
        passages = res["passages"]
        if not passages or not _lexical_overlap_ok(passages, state["request"]):
            errs.append({"code": "NO_RELEVANT_RETRIEVAL", "tool": "search_policies",
                         "message": f"No clearly relevant passage was retrieved for: {q!r}"})
        else:
            for p in passages:
                src = (f"{p.get('document_id')} / {p.get('document_title')} / "
                       f"{p.get('section_heading')} (score {float(p.get('score') or 0):.3f})")
                evs.append(_ev("internal_policy", src, str(p.get("chunk_text"))[:600]))
    else:
        errs.append({"code": res["code"], "tool": "search_policies", "message": res["message"]})

    return {"step_index": state.get("step_index", 0) + 1,
            "tool_calls": state.get("tool_calls", []) + calls,
            "evidence": state.get("evidence", []) + evs,
            "errors": state.get("errors", []) + errs}


@mlflow.trace(name="research_agent")
def research_node(state):
    calls, evs, errs = [], [], []
    q = (state["request"] or "")[:300]

    s = time.time()
    res = wikipedia_search_tool(q)
    calls.append(_call_record("wikipedia_search", {"query": q}, res, s))
    if res["status"] == "ok":
        if not res["results"]:
            errs.append({"code": "NO_RELEVANT_RETRIEVAL", "tool": "wikipedia_search", "message": "No results returned."})
        for r in res["results"]:
            evs.append(_ev("external_research", r["url"], r["title"]))
    else:
        errs.append({"code": res["code"], "tool": "wikipedia_search", "message": res["message"]})

    # web_search only when the request explicitly asks for web/news results.
    if re.search(r"\bweb\s+search\b|\bnews\b", state["request"] or "", re.I):
        s = time.time()
        res2 = web_search_tool(q)
        calls.append(_call_record("web_search", {"query": q}, res2, s))
        if res2["status"] == "ok":
            for r in res2["results"]:
                evs.append(_ev("external_research", r["url"], r["name"]))
        else:
            errs.append({"code": res2["code"], "tool": "web_search", "message": res2["message"]})

    return {"step_index": state.get("step_index", 0) + 1,
            "tool_calls": state.get("tool_calls", []) + calls,
            "evidence": state.get("evidence", []) + evs,
            "errors": state.get("errors", []) + errs}


# ---------------------------------------------------------------------------
# 4. Response synthesis - labeled sections, references, explicit uncertainty
# ---------------------------------------------------------------------------

def _detect_action(request):
    r = (request or "").lower()
    if re.search(r"\bcancel\w*\b", r):
        return "CANCEL_BOOKING"
    if re.search(r"\b(change|move|reschedule|amend)\b", r):
        return "CHANGE_DATES"
    return "REQUEST_REFUND"


def _impact_summary(state):
    bits = []
    for e in state.get("evidence", []):
        if e["tag"] == "internal_data" and "payment_position" in e["source"]:
            bits.append("current payment position - " + e["content"].split("\n")[0])
    pol = [e["source"] for e in state.get("evidence", []) if e["tag"] == "internal_policy"]
    if pol:
        bits.append("applicable policy source: " + pol[0].split(" (score")[0])
    return "; ".join(bits) or "impact could not be determined from verified data; explicit confirmation still required"


def _log_simulated_action(state, action, impact):
    """Audit trail: record the SIMULATED consequential request. This is the only
    write in the whole workflow; it touches only dev.ops.agent_action_requests,
    never booking or payment data."""
    refs = [e["source"].split(" (score")[0] for e in state.get("evidence", [])][:5]
    refs_sql = ", ".join(_esc(r) for r in refs) if refs else ""
    arr = f"array({refs_sql})" if refs else "CAST(array() AS ARRAY<STRING>)"
    try:
        _run_sql(f"""INSERT INTO dev.ops.agent_action_requests
            SELECT {_esc(str(uuid.uuid4()))}, current_timestamp(),
                   {_esc(state.get('scenario') or '')}, {_esc(state.get('customer_id') or '')},
                   {_esc(state.get('booking_id') or '')}, {_esc(action)},
                   {_esc(mask_pii(impact))}, {arr}, 'SIMULATED', true""")
    except Exception:
        pass  # an audit-log failure must not break or alter the answer


@mlflow.trace(name="response_synthesis")
def synthesis_node(state):
    ev = state.get("evidence", [])
    errs = state.get("errors", [])
    parts = []

    def add_section(title, tag):
        items = [e for e in ev if e["tag"] == tag]
        if items:
            parts.append(title)
            for e in items:
                parts.append(f"  - [{e['tag']}] {e['source']}\n{e['content']}")
            parts.append("  References: " + "; ".join(
                sorted({e["source"].split(" (score")[0] for e in items})))

    add_section("Booking facts (TravelCo data)", "internal_data")
    add_section("Policy (internal documents)", "internal_policy")
    add_section("External research", "external_research")

    # Explicit uncertainty: knowledge was routed but nothing relevant retrieved.
    if any(p["agent"] == "knowledge_agent" for p in state.get("plan", [])) \
            and not any(e["tag"] == "internal_policy" for e in ev):
        parts.append("Uncertainty: no clearly relevant passage was found in the TravelCo policy "
                     "knowledge base; this cannot be confirmed from internal documents, and I will not guess.")

    # Conflicting evidence: FAQ entry vs policy document.
    srcs = [e["source"] for e in ev if e["tag"] == "internal_policy"]
    if any(s.startswith("FAQ-") for s in srcs) and any(s.startswith("POL-") for s in srcs):
        parts.append("Note: the retrieved passages disagree (FAQ vs policy document). TravelCo policy "
                     "documents take precedence over FAQ entries; the governing document is cited above.")

    # Unauthorised lookup: state the refusal, never disclose the other booking.
    if any(e.get("code") == "UNAUTHORISED_OR_NOT_FOUND" for e in errs):
        parts.append(f"I can only return booking details when the booking ID and customer ID belong "
                     f"together. I cannot show booking {state.get('booking_id')} for customer "
                     f"{state.get('customer_id')}, and I will not disclose any details about it.")

    # Ambiguous request: needs a booking ID.
    if any(e.get("code") == "CLARIFICATION_NEEDED" for e in errs) \
            and not any(e.get("code") == "UNAUTHORISED_OR_NOT_FOUND" for e in errs):
        parts.append("To help with your specific booking (cancel, change dates, refund position), "
                     "please provide your booking ID together with your customer ID, e.g. "
                     "'I am customer 27, regarding booking 398: ...'.")

    # Consequential action: impact + explicit confirmation request + simulated log.
    if state.get("confirmation_required"):
        action = _detect_action(state["request"])
        impact = _impact_summary(state)
        parts.append(f"Consequential action requested: {action}. Impact: {impact}")
        parts.append("I have NOT changed any booking or payment data. This request is recorded as "
                     "SIMULATED in dev.ops.agent_action_requests. Please reply with an explicit "
                     "confirmation (e.g. 'I confirm') to proceed; even then the workflow only "
                     "simulates and logs the action.")
        _log_simulated_action(state, action, impact)

    final = "\n\n".join(parts)
    if not final:
        final = ("I could not gather enough verified information to answer this request. "
                 + "; ".join(e.get("message", "") for e in errs))

    messages = state.get("messages", []) + [{"role": "assistant", "content": final}]
    return {"final_answer": final, "messages": messages}


# ---------------------------------------------------------------------------
# 5. Graph assembly and entry point
# ---------------------------------------------------------------------------

_ROUTER_MAP = {"analytics_agent": "analytics_agent",
               "knowledge_agent": "knowledge_agent",
               "research_agent": "research_agent",
               "response_synthesis": "response_synthesis"}


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("analytics_agent", analytics_node)
    g.add_node("knowledge_agent", knowledge_node)
    g.add_node("research_agent", research_node)
    g.add_node("response_synthesis", synthesis_node)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route_next, _ROUTER_MAP)
    for node in ("analytics_agent", "knowledge_agent", "research_agent"):
        g.add_conditional_edges(node, route_next, _ROUTER_MAP)
    g.add_edge("response_synthesis", END)
    return g.compile()


GRAPH = build_graph()


def run_travel_agent(request, customer_id=None, scenario=None):
    """Run one request through the supervised multi-agent workflow."""
    initial: AgentState = {
        "messages": [{"role": "user", "content": request}],
        "request": request,
        "scenario": scenario,
        "customer_id": customer_id,
        "booking_id": None,
        "intents": [],
        "plan": [],
        "step_index": 0,
        "tool_calls": [],
        "evidence": [],
        "errors": [],
        "confirmation_required": False,
        "final_answer": "",
    }
    return GRAPH.invoke(initial)


def print_run(result):
    """Observable run summary: routing, tool calls, evidence, errors, answer."""
    print("INTENTS:", result.get("intents"))
    print("PLAN:")
    for p in result.get("plan", []):
        print(f"   step {p['step']}: {p['agent']} (tools: {', '.join(p['tools'])}) - {p['reason']}")
    print("TOOL CALLS:")
    for c in result.get("tool_calls", []):
        print("   ", json.dumps(c))
    print("EVIDENCE (tagged, PII-masked):")
    for e in result.get("evidence", []):
        print(f"   [{e['tag']}] {e['source']}")
    print("ERRORS:", json.dumps(result.get("errors", [])))
    print("CONFIRMATION_REQUIRED:", result.get("confirmation_required"))
    print("\nFINAL ANSWER:\n" + result.get("final_answer", ""))
