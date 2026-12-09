"""A deterministic offline wire exerciser. It sees only the current agent's public messages."""
import json


def _call(name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "mock_call", "type": "function", "function": {"name": name, "arguments": arguments}}]}


def _report(row=None, cite=None):
    service = row.get("service") if row else None
    observation = f"{row['metric']} appears in the ranked anomalies." if service else None
    return _call("submit_report", payload={
        "status": "diagnosed" if service else "insufficient_evidence",
        "root_cause": {"service": service, "fault_type": None, "confidence": 0.5 if service else 0.0},
        "backup_candidates": [], "evidence_refs": [
            {"tool_call_id": cite, "service": service, "signal": "metric", "observation": observation}
        ] if service else [], "observed_facts": [observation] if service else [],
        "next_readonly_checks": [] if service else ["Inspect additional telemetry."],
        "suggested_remediation": ""})


def mock_turn(messages, tools):
    names = {t["function"]["name"] for t in tools}
    replies = [m for m in messages if m["role"] == "tool"]
    if "submit_report" in names and len(names) > 1:  # single agent, training wire protocol
        if not replies:
            return _call("detect_anomalies", top_k=3)
        last = replies[-1]
        rows = json.loads(last["content"]).get("anomalies", [])
        return _report(next(iter(rows), None), last["tool_call_id"])

    packet = json.loads(messages[1]["content"])
    evidence = next((e for e in packet.get("evidence", []) if e["name"] == "detect_anomalies"), {})
    ranked = evidence.get("result", {}).get("anomalies", [])
    if "select_suspects" in names:
        return _call("select_suspects", suspects=list(dict.fromkeys(r["service"] for r in ranked))[:3],
                     hypotheses=["Check whether the ranked metric changes have supporting telemetry."])
    if "submit_report" in names:
        if "triage" in packet:
            row = next(iter(packet["triage"]["ranked_metrics"]), None)
            return _report(row, row["tool_call_id"] if row else None)
        return _report(next(iter(ranked), None), evidence.get("tool_call_id"))

    # For a specialist, exercise one grounded query, then return a compact finding.
    if replies:
        last = replies[-1]
        return {"role": "assistant", "content": f"{last['tool_call_id']} returned "
                f"{json.loads(last['content']).get('status')} for the requested observation."}
    row = next(iter(packet.get("ranked_metrics", [])), None)
    if "query_metrics" in names and row:
        return _call("query_metrics", service=row["service"], metric=row["metric"])
    if "detect_anomalies" in names:
        return _call("detect_anomalies", top_k=3)
    if "query_traces" in names:
        return _call("query_traces", top_k=3)
    if "search_logs" in names and packet["suspects"]:
        return _call("search_logs", service=packet["suspects"][0], top_k=2)
    return {"role": "assistant", "content": "No observed suspect is available for a scoped query."}
