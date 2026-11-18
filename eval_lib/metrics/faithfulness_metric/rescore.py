"""Re-score a logged FaithfulnessMetric evaluation without calling the judge.

``rescore_faithfulness(evaluation_log)`` takes the ``evaluation_log`` a
FaithfulnessMetric run returned and

* for logs written by 0.8.5+ (``log_version >= 2``) re-runs the code checks
  from the judge's own labels (``judge_type`` / ``judge_verdict``) with the
  current code, and returns the exact score, success, reason and log the
  current version would produce for the same judge output;
* for older logs (0.7.30–0.8.4) only *triages* the row. Those versions
  overwrote the judge's verdict when the quote check reset it, so the original
  level (fully / mostly / partial / minor) is gone and cannot be restored
  without the judge. The score and reason are returned unchanged, and
  ``rescore.needs_rejudge`` tells whether the current version could judge the
  row differently (then re-run the row through the judge).

The result has the usual metric keys plus a ``rescore`` block::

    {"mode": "exact" | "legacy" | "skipped",
     "changed": bool,             # score, success or a verdict differs
     "previous_score": float | None,
     "needs_rejudge": bool,       # legacy only: re-run this row with the judge
     "rejudge_statements": [int], # indices of the affected verdicts
     "notes": [{"statement": int | None, "issue": str}]}

Legacy issues: ``quote_now_grounded`` (a "none" verdict whose quote the old
ASCII-only check rejected but the current check accepts: the judge's level was
lost), ``quote_check_stricter`` (a kept verdict the current check would reset),
``non_claim_now_recognised`` (a sentence the old English-only patterns did not
recognise as a pleasantry, so a non_claim label may have been demoted) and
``statement_split_changed`` (the current sentence splitter splits the answer
differently, e.g. on 。！？ or ।).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

from eval_lib.languages import detect_language
from eval_lib.metrics.faithfulness_metric.faithfulness import (
    LOG_VERSION,
    POSITIVE_VERDICTS,
    FaithfulnessMetric,
    _is_scored,
    _legacy_looks_like_non_claim,
    _legacy_support_grounded,
    _looks_like_non_claim,
    _statement_type,
    _support_grounded,
    _support_text,
    _verdict_label,
    apply_checks,
    build_evaluation_log,
    build_reason,
    score_verdicts,
)
from eval_lib.utils import split_into_statements

DEFAULT_TEMPERATURE = 0.5

# Sentence terminators the splitter learnt in 0.8.5 (CJK, Devanagari, Arabic script).
_NEW_TERMINATORS = set("。！？!?।॥؟۔")


def _judge_view(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild the judge's raw verdict from a v2 log entry."""
    raw = {
        k: copy.deepcopy(v)
        for k, v in entry.items()
        if k not in ("judge_type", "judge_verdict", "check")
    }
    if "judge_type" in entry:
        if entry["judge_type"] is None:
            raw.pop("type", None)
        else:
            raw["type"] = entry["judge_type"]
    if "judge_verdict" in entry:
        raw["verdict"] = entry["judge_verdict"]
    return raw


def _context(log: Dict[str, Any]) -> str:
    ctx = log.get("retrieval_context") or []
    if isinstance(ctx, str):
        return ctx
    return "\n".join(str(c) for c in ctx)


def _result(score, success, reason, log, rescore) -> Dict[str, Any]:
    return {
        "name": FaithfulnessMetric.name,
        "score": score,
        "success": success,
        "reason": reason,
        "evaluation_cost": 0.0,
        "evaluation_log": log,
        "rescore": rescore,
    }


def _rescore_exact(log: Dict[str, Any], temperature: Optional[float]) -> Dict[str, Any]:
    statements: List[str] = list(log.get("statements") or [])
    logged = [v for v in (log.get("verdicts") or [])]
    temp = temperature if temperature is not None else log.get("temperature", DEFAULT_TEMPERATURE)
    threshold = log.get("threshold", 0.7)
    answer = log.get("answer") or ""

    final = apply_checks(
        statements, [_judge_view(v) if isinstance(v, dict) else v for v in logged], _context(log)
    )
    score = score_verdicts(final, temp)
    success = score >= threshold
    language = detect_language(answer) or "en"
    reason = build_reason(statements, final, score, threshold, language)
    new_log = build_evaluation_log(
        question=log.get("input_question"),
        retrieval_context=log.get("retrieval_context"),
        answer=log.get("answer"),
        statements=statements,
        final_verdicts=final,
        score=score,
        threshold=threshold,
        success=success,
        reason=reason,
        temperature=temp,
        language=language,
    )
    previous = log.get("final_score")
    old_labels = [v.get("verdict") if isinstance(v, dict) else None for v in logged]
    changed = (
        previous != score
        or log.get("success") != success
        or old_labels != [v.get("verdict") for v in final]
    )
    return _result(
        score,
        success,
        reason,
        new_log,
        {
            "mode": "exact",
            "changed": changed,
            "previous_score": previous,
            "needs_rejudge": False,
            "rejudge_statements": [],
            "notes": [],
        },
    )


def _triage_legacy(log: Dict[str, Any]) -> Dict[str, Any]:
    statements: List[str] = list(log.get("statements") or [])
    verdicts = log.get("verdicts") or []
    context = _context(log)
    answer = log.get("answer") or ""
    aligned = len(verdicts) == len(statements)
    notes: List[Dict[str, Any]] = []
    affected: List[int] = []

    for i, v in enumerate(verdicts):
        if not isinstance(v, dict) or not _is_scored(v):
            continue
        label = _verdict_label(v)
        support = _support_text(v)
        has_quote = support.lower() not in ("", "none")
        if label == "none" and has_quote:
            if not _legacy_support_grounded(support, context) and _support_grounded(
                support, context
            ):
                notes.append({"statement": i, "issue": "quote_now_grounded"})
                affected.append(i)
                continue
        if label in POSITIVE_VERDICTS and has_quote:
            if _legacy_support_grounded(support, context) and not _support_grounded(
                support, context
            ):
                notes.append({"statement": i, "issue": "quote_check_stricter"})
                affected.append(i)
                continue
        if (
            aligned
            and label == "none"
            and not has_quote
            and _statement_type(v) == "fact"
            and _looks_like_non_claim(statements[i])
            and not _legacy_looks_like_non_claim(statements[i])
        ):
            notes.append({"statement": i, "issue": "non_claim_now_recognised"})
            affected.append(i)

    split_changed = (
        bool(set(answer) & _NEW_TERMINATORS) and split_into_statements(answer) != statements
    )
    if split_changed:
        notes.append({"statement": None, "issue": "statement_split_changed"})

    return _result(
        log.get("final_score"),
        log.get("success"),
        log.get("final_reason"),
        log,
        {
            "mode": "legacy",
            "changed": False,
            "previous_score": log.get("final_score"),
            "needs_rejudge": bool(affected) or split_changed,
            "rejudge_statements": sorted(set(affected)),
            "notes": notes,
        },
    )


def rescore_faithfulness(
    evaluation_log: Dict[str, Any], *, temperature: Optional[float] = None
) -> Dict[str, Any]:
    """Re-score a FaithfulnessMetric ``evaluation_log`` without calling the judge.

    Args:
        evaluation_log: the ``evaluation_log`` dict of a FaithfulnessMetric result.
        temperature: TCVA temperature for an exact re-score. Defaults to the
            temperature stored in the log (0.8.5+), else 0.5.

    Returns:
        ``{name, score, success, reason, evaluation_cost, evaluation_log, rescore}``
        (see the module docstring). The input dict is never modified.
    """
    log = copy.deepcopy(evaluation_log or {})
    if log.get("skipped"):
        return _result(
            log.get("final_score", 0.0),
            log.get("success", False),
            log.get("final_reason"),
            log,
            {
                "mode": "skipped",
                "changed": False,
                "previous_score": log.get("final_score"),
                "needs_rejudge": False,
                "rejudge_statements": [],
                "notes": [],
            },
        )
    version = log.get("log_version")
    if isinstance(version, int) and version >= LOG_VERSION:
        return _rescore_exact(log, temperature)
    return _triage_legacy(log)
