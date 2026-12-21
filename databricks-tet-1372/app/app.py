"""
Task 12 - TravelCo Travel & Hospitality Intelligence Assistant (Databricks App).

A Streamlit chat interface over the deployed Model Serving endpoint
(travelco-travel-assistant, serving dev.ai.travel_assistant). The endpoint runs
the Task 9 multi-agent LangGraph workflow, so this app never runs the agent
itself - it is a thin, careful client.

CONFIGURATION, NOT CODE
  * The endpoint name is read from the app configuration (app.yaml env var
    SERVING_ENDPOINT_NAME). Changing the endpoint never touches the code.
  * No tokens in code: authentication is the app runtime's own service
    principal. WorkspaceClient() picks up the OAuth credentials the Apps
    runtime injects, so the endpoint call is authorised by the CAN_QUERY
    grant on the endpoint given to this app's service principal.

FOR EVERY RESPONSE THE APP SHOWS
  * the answer,
  * its sources grouped by evidence type - Booking facts (TravelCo data),
    Policy (internal documents), External research - parsed from the labeled
    sections the agent puts in every answer,
  * the agents and tools used (mapped from those sections),
  * clear status and error messages: endpoint timeout, endpoint unavailable,
    missing permission, and the agent's own tool-error lines are surfaced
    instead of failing silently.
"""

import os
import re
import threading
import time

import streamlit as st
from databricks.sdk import WorkspaceClient

# ---------------------------------------------------------------------------
# Configuration from the app configuration (app.yaml env section)
# ---------------------------------------------------------------------------

ENDPOINT_NAME = (os.environ.get("SERVING_ENDPOINT_NAME") or "").strip()
QUERY_TIMEOUT_S = 90

SECTION_TITLES = [
    ("internal_data", "Booking facts (TravelCo data)"),
    ("internal_policy", "Policy (internal documents)"),
    ("external_research", "External research"),
]

# Which specialist agent (Task 9) and which tools produce each evidence type.
SECTION_AGENTS = {
    "internal_data": (
        "Analytics Agent",
        "get_booking_summary / get_payment_position (Task 10 UC functions) "
        "and the read-only dev.gold SQL tool",
    ),
    "internal_policy": (
        "Knowledge Agent",
        "search_policies (Task 10.3 RAG over the TravelCo policy knowledge base)",
    ),
    "external_research": (
        "Research Agent",
        "wikipedia_search, web_search (only when current public information is needed)",
    ),
}

_EVIDENCE_LABEL = {
    "internal_data": "Internal data (TravelCo systems)",
    "internal_policy": "Internal policy documents",
    "external_research": "External research (public web)",
}


# ---------------------------------------------------------------------------
# Endpoint client - one call, with a wall-clock timeout and clear errors
# ---------------------------------------------------------------------------


def _query_worker(endpoint, messages, result):
    try:
        client = WorkspaceClient()  # app service principal credentials, injected
        resp = client.serving_endpoints.query(name=endpoint, inputs={"messages": messages})
        result["payload"] = resp.as_dict() if hasattr(resp, "as_dict") else {"raw": str(resp)}
    except Exception as exc:  # never raise into the UI thread
        result["error"] = (type(exc).__name__, str(exc))


def query_endpoint(prompt):
    """Query the serving endpoint. Returns (payload, error) where error is
    (code, message) or None. The worker thread bounds the wait so a hung
    endpoint becomes a clear TIMEOUT message, not a frozen app."""
    messages = [{"role": "user", "content": prompt}]
    result = {}
    worker = threading.Thread(
        target=_query_worker, args=(ENDPOINT_NAME, messages, result), daemon=True)
    worker.start()
    worker.join(QUERY_TIMEOUT_S)
    if worker.is_alive():
        return None, ("TIMEOUT",
                      f"The endpoint '{ENDPOINT_NAME}' did not answer within "
                      f"{QUERY_TIMEOUT_S}s. It may be starting up (first request after a "
                      f"deploy can take a few minutes) or overloaded - try again shortly.")
    if "error" in result:
        code, message = result["error"]
        return None, _translate_error(code, message)
    return result["payload"], None


def _translate_error(code, message):
    low = (code + " " + message).lower()
    if "permission" in low or "403" in low or "accessdenied" in low:
        return ("PERMISSION_DENIED",
                "The app's service principal does not have CAN_QUERY on the endpoint "
                f"'{ENDPOINT_NAME}'. An administrator must grant it.")
    if "does not exist" in low or "404" in low or "not_found" in low or "notfound" in low:
        return ("ENDPOINT_NOT_FOUND",
                f"The endpoint '{ENDPOINT_NAME}' was not found. Check SERVING_ENDPOINT_NAME "
                "in the app configuration (app.yaml).")
    if "rate" in low or "429" in low or "throttl" in low:
        return ("RATE_LIMITED",
                "The endpoint is rate limiting requests (HTTP 429). Wait a moment and try again.")
    return (code or "ENDPOINT_ERROR", message[:500])


def extract_answer(payload):
    """Pull the assistant text out of the endpoint payload. The deployed model
    returns StringResponse ({"predictions": [{"content": ...}]}); legacy
    ChatCompletionResponse shapes are handled as fallbacks."""
    preds = payload.get("predictions") or []
    pred = preds[0] if preds and isinstance(preds[0], dict) else {}
    if pred.get("content"):
        return str(pred["content"])
    for choice in pred.get("choices") or []:
        if isinstance(choice, dict):
            text = (choice.get("message") or {}).get("content")
            if text:
                return str(text)
    if isinstance(pred.get("messages"), list):
        return " ".join(str(m.get("content", "")) for m in pred["messages"]
                        if isinstance(m, dict))
    return ""


# ---------------------------------------------------------------------------
# Response presentation: sources grouped by evidence type + agents/tools used
# ---------------------------------------------------------------------------


def parse_sources(answer):
    """Parse the agent's labeled sections into sources grouped by evidence type.
    Each section looks like:
        Policy (internal documents)
          - [internal_policy] POL-CXL-002 / title / heading (score 0.12)
            <excerpt...>
          References: POL-CXL-002; FAQ-001
    """
    lines = answer.splitlines()
    headers = []
    for tag, title in SECTION_TITLES:
        idx = next((i for i, ln in enumerate(lines) if ln.strip() == title), None)
        if idx is not None:
            headers.append((idx, tag, title))

    bullet_re = re.compile(r"^\s*-\s*\[(\w+)\]\s*(.*)$")
    groups = []
    for n, (idx, tag, title) in enumerate(headers):
        end = headers[n + 1][0] if n + 1 < len(headers) else len(lines)
        sources, refs = [], []
        for ln in lines[idx + 1:end]:
            m = bullet_re.match(ln)
            if m:
                sources.append({"tag": m.group(1), "source": m.group(2).strip(), "excerpt": []})
            elif "References:" in ln:
                refs.extend(r.strip() for r in
                            ln.split("References:", 1)[1].split(";") if r.strip())
            elif sources and ln.strip():
                sources[-1]["excerpt"].append(ln.strip())
        groups.append({"tag": tag, "title": title, "sources": sources, "references": refs})
    return groups


def agents_and_tools(answer, groups):
    """Map the evidence sections present in the answer to the agents and tools
    that produced them (Task 9 routing: section tags <-> specialist agents)."""
    used, seen = [], set()
    for group in groups:
        if group["sources"] and group["tag"] in SECTION_AGENTS:
            agent, tools = SECTION_AGENTS[group["tag"]]
            if agent not in seen:
                seen.add(agent)
                used.append({"agent": agent, "tools": tools})
    if "Uncertainty:" in answer or "no clearly relevant passage" in answer:
        used.append({"agent": "Knowledge Agent (no usable result)",
                     "tools": "search_policies ran but retrieved no clearly relevant passage; "
                              "the answer states the uncertainty explicitly instead of guessing"})
    return used


def endpoint_status():
    """(label, detail) for the sidebar readiness badge."""
    if not ENDPOINT_NAME:
        return ("NOT CONFIGURED",
                "Set SERVING_ENDPOINT_NAME in the app configuration (app.yaml).")
    try:
        client = WorkspaceClient()
        ep = client.serving_endpoints.get(name=ENDPOINT_NAME)
        ready = getattr(ep.state.ready, "value", ep.state.ready) if ep.state else None
        updating = getattr(ep.state.config_update, "value",
                           ep.state.config_update) if ep.state else None
        if ready == "READY" and updating == "NOT_UPDATING":
            return ("READY", f"'{ENDPOINT_NAME}' is serving traffic.")
        if ready == "READY":
            return ("UPDATING", f"'{ENDPOINT_NAME}' is serving while a config update applies.")
        return ("STARTING", f"'{ENDPOINT_NAME}' is not READY yet (state: {ready}); "
                            "the first request may time out - try again in a few minutes.")
    except Exception as exc:
        return ("UNAVAILABLE", _translate_error(type(exc).__name__, str(exc))[1])


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="TravelCo Travel & Hospitality Intelligence Assistant",
                   page_icon="\u2708\ufe0f", layout="centered")

st.title("\u2708\ufe0f TravelCo Travel & Hospitality Intelligence Assistant")
st.caption("One assistant for bookings, payments, TravelCo policies and public research. "
           "Answers are assembled from retrieved evidence only - booking facts come from "
           "read-only TravelCo data, and consequential actions (cancel / change dates / "
           "refund) are always presented as SIMULATED for confirmation.")

with st.sidebar:
    st.header("Configuration")
    status_label, status_detail = endpoint_status()
    badge = {"READY": "\U0001F7E2", "UPDATING": "\U0001F7E1", "STARTING": "\U0001F7E1"}.get(status_label, "\U0001F534")
    st.markdown(f"**Endpoint:** `{ENDPOINT_NAME or 'not configured'}`")
    st.markdown(f"{badge} **Status:** {status_label}")
    st.caption(status_detail)
    st.markdown("---")
    st.markdown(
        "**How answers are built**\n"
        "\n- *Booking facts (TravelCo data)* - read-only UC functions and gold tables\n"
        "- *Policy (internal documents)* - RAG over the TravelCo policy knowledge base\n"
        "- *External research* - Wikipedia / web search, only when public info is needed")
    st.markdown("---")
    st.markdown("**Try asking**\n"
                "\n- I am customer 27. Summarise booking 398.\n"
                "- I am customer 27. What is the payment position on booking 398?\n"
                "- What is the cancellation policy?\n"
                "- Can I bring a pet to the hotel?\n"
                "- Suggest alternative destinations similar to Goa.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def _render_assistant(msg):
    if msg.get("error"):
        code, detail = msg["error"]
        st.error(f"**{code}** \u2014 {detail}")
        return
    st.markdown(msg["content"])
    groups = msg.get("groups") or []
    if groups:
        with st.expander("\U0001F4DA Sources by evidence type"):
            for group in groups:
                st.markdown(f"**{_EVIDENCE_LABEL.get(group['tag'], group['tag'])}**")
                for src in group["sources"]:
                    st.markdown(f"- `{src['source']}`")
                    if src["excerpt"]:
                        st.caption(" ".join(src["excerpt"])[:400])
                if group["references"]:
                    st.caption("References: " + ", ".join(group["references"]))
    tools_used = msg.get("agents") or []
    if tools_used:
        with st.expander("\U0001F916 Agents & tools used"):
            for item in tools_used:
                st.markdown(f"- **{item['agent']}** \u2014 {item['tools']}")
    if msg.get("status"):
        st.caption(f"\u2139\ufe0f {msg['status']}")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            _render_assistant(msg)
        else:
            st.markdown(msg["content"])

prompt = st.chat_input("Ask a policy question, or your booking and payment question…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Asking the TravelCo assistant…"):
            payload, error = query_endpoint(prompt)
        if error:
            st.session_state.messages.append({"role": "assistant", "error": error})
            code, detail = error
            st.error(f"**{code}** \u2014 {detail}")
        else:
            answer = extract_answer(payload)
            served = (payload or {}).get("served-model-name") or "unknown model version"
            if not answer:
                err = ("EMPTY_RESPONSE",
                       "The endpoint returned no answer content. Raw payload: "
                       + str(payload)[:300])
                st.session_state.messages.append({"role": "assistant", "error": err})
                code, detail = err
                st.error(f"**{code}** \u2014 {detail}")
            else:
                groups = parse_sources(answer)
                agents_used = agents_and_tools(answer, groups)
                st.markdown(answer)
                if groups:
                    with st.expander("\U0001F4DA Sources by evidence type"):
                        for group in groups:
                            st.markdown(f"**{_EVIDENCE_LABEL.get(group['tag'], group['tag'])}**")
                            for src in group["sources"]:
                                st.markdown(f"- `{src['source']}`")
                                if src["excerpt"]:
                                    st.caption(" ".join(src["excerpt"])[:400])
                            if group["references"]:
                                st.caption("References: " + ", ".join(group["references"]))
                if agents_used:
                    with st.expander("\U0001F916 Agents & tools used"):
                        for item in agents_used:
                            st.markdown(f"- **{item['agent']}** \u2014 {item['tools']}")
                st.caption(f"\u2139\ufe0f Status: OK \u00b7 served by {served}")
                st.session_state.messages.append({
                    "role": "assistant", "content": answer, "groups": groups,
                    "agents": agents_used, "status": f"Status: OK \u00b7 served by {served}"})
