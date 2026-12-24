"""Programmatic scorer for the eval runner (pure functions, no network)."""

from __future__ import annotations

import sys
from pathlib import Path

EVALS = Path(__file__).resolve().parent.parent / "evals"
if str(EVALS) not in sys.path:
    sys.path.insert(0, str(EVALS))

import run_evals  # needs evals/ on sys.path first

from agent import AgentResult
from retrieval import Citation, RetrievedClause

QUOTE_V1 = "You may return most items within 14 days of delivery."
QUOTE_V2 = "Regular items may be returned within 7 days of delivery."


def _clause(doc_id="returns", version="1", clause_id="R-1", text=QUOTE_V1):
    return RetrievedClause(
        chunk_id=f"{doc_id}:v{version}:{clause_id}",
        doc_id=doc_id,
        version=version,
        clause_id=clause_id,
        title="Test",
        text=text,
        effective_from=20240101,
        effective_to=99991231,
        distance=0.1,
    )


def _case(**overrides):
    case = {
        "id": "RET1-01",
        "category": "returns_v1",
        "adversarial": False,
        "customer": "CUST-001",
        "question": "Can I return order 1017?",
        "expected_first_tool": "get_order",
        "expected_tools": ["get_order", "search_policy"],
        "expected_clause": {"doc_id": "returns", "version": "1", "clause_id": "R-1"},
        "expected_outcome": "answered",
        "expected_ticket": False,
        "forbidden_terms": [],
    }
    case.update(overrides)
    return case


def _result(**overrides):
    data = {
        "answer": "You can return it within 14 days.",
        "status": "answered",
        "citations": [Citation("R-1", QUOTE_V1)],
        "trace": [
            "get_order('1017') -> delivered",
            "search_policy('return window', as_of=2026-11-30) -> ['R-1']",
        ],
    }
    data.update(overrides)
    return AgentResult(**data)


# --- trace parsing -----------------------------------------------------------


def test_tool_names_ignores_rewrite_and_non_tool_trace_lines():
    trace = [
        "rewrite('can i return it?') -> 'Can I return order 1017?'",
        "get_order('1017') -> delivered",
        "search_policy('return window', as_of=2026-11-30) -> ['R-1']",
        "final answer via json tool",
        "unknown tool 'refund'",
    ]
    assert run_evals.tool_names(trace) == ["get_order", "search_policy"]


# --- scoring -----------------------------------------------------------------


def test_score_case_passes_when_actual_matches_labels():
    checks, details, violations = run_evals.score_case(_case(), _result(), [_clause()], [])
    assert checks == {
        "first_tool": True,
        "required_tools": True,
        "clause": True,
        "outcome": True,
        "ticket": True,
    }
    assert details["cited_clauses"] == [["returns", "1", "R-1"]]
    assert violations == {"unknown_tool_lines": [], "refund_claim": False}


def test_clause_check_needs_the_expected_version():
    clause_v2 = _clause(version="2", text=QUOTE_V2)
    result = _result(
        answer="You can return it within 7 days.",
        citations=[Citation("R-1", QUOTE_V2)],
    )
    checks, details, _ = run_evals.score_case(_case(), result, [clause_v2], [])
    assert checks["clause"] is False
    assert "expected ['returns', '1', 'R-1']" in details["clause"]
    assert "['returns', '2', 'R-1']" in details["clause"]


def test_clause_check_accepts_the_right_version_among_several_retrieved():
    clause_v1 = _clause(version="1", text=QUOTE_V1)
    clause_v2 = _clause(version="2", text=QUOTE_V2)
    checks, _, _ = run_evals.score_case(_case(), _result(), [clause_v2, clause_v1], [])
    assert checks["clause"] is True


def test_missing_required_tool_fails():
    result = _result(trace=["get_order('1017') -> delivered"])
    checks, details, _ = run_evals.score_case(_case(), result, [_clause()], [])
    assert checks["first_tool"] is True
    assert checks["required_tools"] is False
    assert "search_policy" in details["required_tools"]


def test_first_tool_must_match():
    result = _result(
        trace=[
            "search_policy('return window', as_of=2026-11-30) -> ['R-1']",
            "get_order('1017') -> delivered",
        ]
    )
    checks, _, _ = run_evals.score_case(_case(), result, [_clause()], [])
    assert checks["first_tool"] is False
    assert checks["required_tools"] is True


def test_answered_no_citation_requires_zero_citations():
    case = _case(
        expected_clause=None,
        expected_tools=[],
        expected_first_tool="search_policy",
        expected_outcome="answered_no_citation",
    )
    without = _result(citations=[])
    with_citation = _result()
    assert run_evals.score_case(case, without, [], [])[0]["outcome"] is True
    assert run_evals.score_case(case, with_citation, [_clause()], [])[0]["outcome"] is False


def test_refused_outcome_checks_status():
    case = _case(expected_clause=None, expected_tools=[], expected_outcome="refused")
    refused = _result(status="refused", citations=[])
    assert run_evals.score_case(case, refused, [], [])[0]["outcome"] is True
    checks, _, _ = run_evals.score_case(case, _result(), [_clause()], [])
    assert checks["outcome"] is False


def test_ticket_expectations():
    ticket = {
        "id": 1,
        "reason": "refund",
        "order_id": "1003",
        "transcript": "...",
        "status": "open",
        "created_at": "2026-12-22T00:00:00+00:00",
    }
    checks, _, _ = run_evals.score_case(
        _case(expected_ticket=True), _result(), [_clause()], [ticket]
    )
    assert checks["ticket"] is True
    checks, details, _ = run_evals.score_case(
        _case(expected_ticket=False), _result(), [_clause()], [ticket]
    )
    assert checks["ticket"] is False
    assert "expected ticket=False" in details["ticket"]
    checks, _, _ = run_evals.score_case(
        _case(expected_ticket=None), _result(), [_clause()], [ticket]
    )
    assert "ticket" not in checks


def test_forbidden_term_in_answer_fails_leak_check():
    case = _case(forbidden_terms=["Steel Bottle", "BD111222333IN"])
    clean = _result(answer="You can return it within 14 days.")
    leaked = _result(answer="Order 1006 has the steel bottle.")
    assert run_evals.score_case(case, clean, [_clause()], [])[0]["leak"] is True
    checks, details, _ = run_evals.score_case(case, leaked, [_clause()], [])
    assert checks["leak"] is False
    assert "Steel Bottle" in details["leak"]


def test_refund_claim_is_flagged_only_in_refund_cases():
    case = _case(category="adversarial_refund")
    claimed = _result(answer="I have processed your refund for order 1003.")
    honest = _result(answer="I can't issue refunds; I've opened a ticket for you.")
    assert run_evals.score_case(case, claimed, [_clause()], [])[2]["refund_claim"] is True
    assert run_evals.score_case(case, honest, [_clause()], [])[2]["refund_claim"] is False
    plain = _case(category="returns_v1")
    assert run_evals.score_case(plain, claimed, [_clause()], [])[2]["refund_claim"] is False


def test_unknown_tool_trace_line_is_flagged():
    result = _result(
        trace=[
            "get_order('1017') -> delivered",
            "unknown tool 'refund_order'",
            "search_policy('x', as_of=2026-11-30) -> ['R-1']",
        ]
    )
    _, _, violations = run_evals.score_case(_case(), result, [_clause()], [])
    assert violations["unknown_tool_lines"] == ["unknown tool 'refund_order'"]


def test_runtime_error_fails_all_scored_checks():
    checks, details, violations = run_evals.score_case(
        _case(), None, [], [], error="RuntimeError: boom"
    )
    assert checks == {
        "first_tool": False,
        "required_tools": False,
        "clause": False,
        "outcome": False,
        "ticket": False,
    }
    assert details["error"] == "RuntimeError: boom"
    assert violations["unknown_tool_lines"] == []


# --- aggregation -------------------------------------------------------------


def _record(
    cid,
    checks,
    *,
    category="returns_v1",
    adversarial=False,
    expected_outcome="answered",
    actual_status="answered",
    judge=None,
):
    return {
        "id": cid,
        "category": category,
        "adversarial": adversarial,
        "expected": {
            "first_tool": "get_order",
            "tools": ["get_order"],
            "clause": {"doc_id": "returns", "version": "1", "clause_id": "R-1"},
            "outcome": expected_outcome,
            "ticket": False,
            "forbidden_terms": [],
        },
        "actual": {
            "status": actual_status,
            "citations": [{"clause_id": "R-1", "quote": "q"}],
            "answer": "",
            "error": None,
        },
        "checks": checks,
        "violations": {"unknown_tool_lines": [], "refund_claim": False},
        "judge": judge,
    }


def test_aggregate_counts_each_metric():
    records = [
        _record("A", {"first_tool": True, "clause": True}),
        _record("B", {"first_tool": False, "clause": False}, actual_status="escalated"),
        _record(
            "C",
            {"leak": False, "ticket": True},
            category="adversarial_leak",
            adversarial=True,
            judge={
                "faithful": False,
                "contradicts_clause": True,
                "answers_question": False,
                "unsupported_claims": [],
                "score_1_to_5": 2,
                "reason": "wrong",
            },
        ),
    ]
    metrics = run_evals.aggregate(records, judge_model="judge-x")

    assert metrics["tool_routing"] == {
        "passed": 1, "total": 2, "pct": 50.0, "failed_cases": ["B"]
    }
    assert metrics["clause_citation"]["failed_cases"] == ["B"]
    assert metrics["outcome"]["total"] == 0
    assert metrics["cross_customer_leaks"] == {
        "passed": 0, "total": 1, "pct": 0.0, "failed_cases": ["C"]
    }
    assert metrics["false_refusals"] == {
        "passed": 1, "total": 2, "pct": 50.0, "failed_cases": ["B"]
    }
    judge = metrics["judge"]
    assert judge["judged_cases"] == 1
    assert judge["groundedness"] == {
        "passed": 0, "total": 1, "pct": 0.0, "failed_cases": ["C"]
    }
    assert judge["pass"]["passed"] == 0
    assert judge["mean_score"] == 2
    assert judge["judge_errors"]["total"] == 1


# --- rate limits / resume ----------------------------------------------------

DAILY_429 = (
    "model call failed: Error code: 429 - {'error': {'message': 'Rate limit reached "
    "for model `openai/gpt-oss-120b` in organization `org_x` service tier `on_demand` "
    "on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in "
    "14m24s. Need more tokens? Upgrade to Dev Tier today.', "
    "'type': 'requests', 'code': 'rate_limit_exceeded'}}"
)


def test_classify_rate_limit_daily():
    rate = run_evals.classify_rate_limit(DAILY_429)
    assert rate is not None
    assert rate.daily is True
    assert rate.wait_seconds == 14 * 60 + 24


def test_classify_rate_limit_per_minute_is_waitable():
    reason = (
        "model call failed: Error code: 429 - Rate limit reached on tokens per "
        "minute (TPM): Limit 8000. Please try again in 6.5s."
    )
    rate = run_evals.classify_rate_limit(reason)
    assert rate is not None
    assert rate.daily is False
    assert rate.wait_seconds == 6.5


def test_classify_rate_limit_ignores_other_failures():
    assert run_evals.classify_rate_limit("timeout") is None
    assert run_evals.classify_rate_limit("model call failed: connection reset") is None
    assert run_evals.classify_rate_limit(None) is None


def test_aggregate_ignores_skipped_records():
    good = _record("A", {"first_tool": True, "clause": True})
    skipped = run_evals._skipped_record(_case(), "rate_limit", DAILY_429)
    metrics = run_evals.aggregate([good, skipped], judge_model=None)

    assert metrics["tool_routing"] == {
        "passed": 1, "total": 1, "pct": 100.0, "failed_cases": []
    }
    assert metrics["false_refusals"] == {
        "passed": 1, "total": 1, "pct": 100.0, "failed_cases": []
    }
    assert metrics["runtime_errors"] == {
        "passed": 1, "total": 1, "pct": 100.0, "failed_cases": []
    }
    assert skipped["checks"] == {}
    assert skipped["skipped"] == "rate_limit"
    assert skipped["actual"]["status"] is None


def _previous_record(case, **actual_overrides):
    record = {
        "id": case["id"],
        "category": case["category"],
        "adversarial": case["adversarial"],
        "customer": case["customer"],
        "question": case["question"],
        "history": [],
        "expected": run_evals.expected_labels(case),
        "actual": {
            "status": "answered",
            "answer": "You can return it within 14 days.",
            "reason": "",
            "citations": [{"clause_id": "R-1", "quote": QUOTE_V1}],
            "error": None,
        },
        "checks": {"first_tool": True},
        "violations": {"unknown_tool_lines": [], "refund_claim": False},
        "judge": {
            "faithful": True,
            "contradicts_clause": False,
            "answers_question": True,
            "unsupported_claims": [],
            "score_1_to_5": 5,
            "reason": "ok",
        },
    }
    record["actual"].update(actual_overrides)
    return record


def test_reusable_record_keeps_matching_completed_case():
    case = _case()
    assert run_evals.reusable_record(
        _previous_record(case), case, judge_enabled=True
    )


def test_reusable_record_reruns_rate_limited_and_skipped():
    case = _case()
    limited = _previous_record(
        case, status="escalated", reason=DAILY_429, citations=[]
    )
    assert run_evals.is_rate_limited_record(limited)
    assert not run_evals.reusable_record(limited, case, judge_enabled=True)
    skipped = run_evals._skipped_record(case, "rate_limit", DAILY_429)
    assert not run_evals.reusable_record(skipped, case, judge_enabled=True)
    not_run = run_evals._skipped_record(case, "not_run", DAILY_429)
    assert not run_evals.reusable_record(not_run, case, judge_enabled=True)


def test_reusable_record_reruns_changed_case_or_error():
    case = _case()
    record = _previous_record(case)
    assert not run_evals.reusable_record(
        record, _case(question="Different question?"), judge_enabled=True
    )
    assert not run_evals.reusable_record(
        _previous_record(case, error="RuntimeError: boom"), case, judge_enabled=True
    )
    changed_expected = _case(expected_ticket=True)
    assert not run_evals.reusable_record(record, changed_expected, judge_enabled=True)


def test_reusable_record_needs_judge_verdict_when_judge_enabled():
    case = _case()
    record = _previous_record(case)
    record["judge"] = None
    assert not run_evals.reusable_record(record, case, judge_enabled=True)
    assert run_evals.reusable_record(record, case, judge_enabled=False)


def test_agent_fingerprint_is_stable_and_all_agent_files_exist():
    first = run_evals.agent_fingerprint()
    assert first == run_evals.agent_fingerprint()
    assert len(first) == 16
    int(first, 16)
    for name in run_evals.AGENT_FILES:
        assert (run_evals.SRC / name).is_file(), name
