# faithfulness_metric.py
'''
Faithfulness Metric: Evaluates the factual consistency of a chatbot's answer
with respect to the retrieved context.

Score calculation: the judge gives each sentence of the answer a verdict; code
checks that every positive verdict is backed by a quote that really occurs in
the context, then the verdict weights are aggregated with `score_agg` (TCVA).
The reason is built from the final verdicts and the final score, in the
language of the answer.

The checks (`apply_checks`), the scoring (`score_verdicts`) and the reason
(`build_reason`) are pure functions shared with `rescore_faithfulness`, so a
logged evaluation can be re-scored without calling the judge again.
'''
import copy
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from eval_lib.judge_json import ask_judge_json, list_of_objects
from eval_lib.languages import (
    compile_phrase_patterns,
    content_tokens,
    detect_language,
    normalize,
    phrases_for_all_languages,
)
from eval_lib.languages.politeness import NON_CLAIM_PHRASES, QUESTION_PATTERN
from eval_lib.languages.reason_templates import (
    clean_judge_reason,
    format_score,
    join_sentences,
    quote_item,
    render,
)
from eval_lib.llm_client import chat_complete
from eval_lib.metric_pattern import MetricPattern
from eval_lib.testcases_schema import EvalTestCase
from eval_lib.utils import score_agg, split_into_statements

VERDICT_WEIGHTS = {
    "fully": 1.0,
    "mostly": 0.9,
    "partial": 0.7,
    "minor": 0.3,
    "none": 0.0,
}
POSITIVE_VERDICTS = ("fully", "mostly", "partial", "minor")

# Statement types produced by the verdict step. Only "fact" and "inference"
# count toward the faithfulness score; pure restatements of the user's
# question and non-claims (offers, questions, calls to action, pleasantries)
# are kept in the log but excluded from scoring. A missing/unknown type
# defaults to a scored statement, preserving backward compatibility with
# judge replies that do not emit a type.
EXCLUDED_TYPES = {"input_restatement", "non_claim"}

# Share of the quote's tokens that must occur in the context.
SUPPORT_MIN_OVERLAP = 0.6

# evaluation_log schema: 2 = judge's own labels kept next to the final ones
# (judge_type / judge_verdict / check), so the log can be re-scored exactly.
LOG_VERSION = 2

RESET_NO_QUOTE = "no_support_quote"
RESET_NOT_FOUND = "support_not_in_context"


def _statement_type(verdict: Dict[str, Any]) -> str:
    return (verdict.get("type") or "fact").strip().lower()


def _is_scored(verdict: Dict[str, Any]) -> bool:
    return _statement_type(verdict) not in EXCLUDED_TYPES


def _verdict_label(verdict: Dict[str, Any]) -> str:
    return (verdict.get("verdict") or "").strip().lower()


def _support_text(verdict: Dict[str, Any]) -> str:
    support = verdict.get("support")
    if isinstance(support, (list, tuple)):
        support = " ".join(str(s) for s in support)
    return str(support or "").strip()


# ── quote grounding ───────────────────────────────────────────────────────────


def _overlap(support: str, context_tokens: Set[str]) -> Optional[float]:
    quote_tokens = content_tokens(normalize(support))
    if not quote_tokens:
        return None
    return len(quote_tokens & context_tokens) / len(quote_tokens)


def support_overlap(support: str, context: str) -> Optional[float]:
    """Share of the quote's tokens found in the context (None: no tokens).

    Text is normalised first (case, ё/е, quotes, dashes, Arabic letter
    variants), words of any script count, and Chinese/Japanese are compared
    by overlapping character pairs because they have no spaces.
    """
    return _overlap(support, content_tokens(normalize(context)))


def _support_grounded(support: str, context: str, min_overlap: float = SUPPORT_MIN_OVERLAP) -> bool:
    """True when the judge's support quote is actually drawn from the context.

    The prompt asks for exact context sentence(s), but a drifting judge
    occasionally backs an unsupported claim with an invented or paraphrased
    quote and labels it "fully". Requiring that most of the quote's content
    tokens occur in the context catches invented support while tolerating
    light rewording (case, punctuation, dashes). This keeps the score robust
    to judge drift instead of relying on the judge being deterministic.
    """
    overlap = support_overlap(support, context)
    return overlap is not None and overlap >= min_overlap


# Up to 0.8.4 words were found with this ASCII-only regex, so a quote in any
# non-Latin script had no words and every positive verdict backed by it was
# reset to "none". Kept only to triage logs written by those versions.
_LEGACY_TOKEN = re.compile(r"[a-z0-9]{3,}")


def _legacy_support_grounded(support: str, context: str, min_overlap: float = 0.6) -> bool:
    quote_tokens = set(_LEGACY_TOKEN.findall(support.lower()))
    if not quote_tokens:
        return False
    context_tokens = set(_LEGACY_TOKEN.findall(context.lower()))
    return len(quote_tokens & context_tokens) / len(quote_tokens) >= min_overlap


# ── non-claims ────────────────────────────────────────────────────────────────

# What a genuine non-claim looks like: an offer by the assistant, a question or
# request addressed to the user, or a pleasantry, in any supported language.
# Exclusion from scoring is the risky direction (a hallucinated procedure that
# slips out as "non_claim" is never checked), so the judge's non_claim label is
# only honoured when the sentence matches one of these shapes; otherwise it is
# demoted to a scored fact and goes through the normal support check.
_NON_CLAIM_PATTERNS = compile_phrase_patterns(
    [QUESTION_PATTERN] + phrases_for_all_languages(NON_CLAIM_PHRASES)
)

# The English-only shapes used up to 0.8.4 (legacy-log triage only).
_LEGACY_NON_CLAIM = re.compile("(?:" + "|".join(NON_CLAIM_PHRASES["en"]) + ")", re.IGNORECASE)


def _looks_like_non_claim(statement: str) -> bool:
    text = normalize(statement or "")
    return any(p.search(text) for p in _NON_CLAIM_PATTERNS)


def _legacy_looks_like_non_claim(statement: str) -> bool:
    return bool(_LEGACY_NON_CLAIM.search((statement or "").strip()))


# ── pure scoring pipeline (shared with rescore_faithfulness) ─────────────────


def apply_checks(
    statements: List[str], judge_verdicts: List[Dict[str, Any]], context: str
) -> List[Dict[str, Any]]:
    """Apply the code checks to the judge's verdicts and return the final ones.

    The input is not modified. Each returned verdict keeps everything the
    judge wrote, plus ``judge_type`` / ``judge_verdict`` (the judge's own
    labels) and ``check``:

    * ``non_claim_demoted`` - the judge said non_claim, but the sentence does
      not look like an offer / question / pleasantry, so it is scored as a fact;
    * ``support_overlap`` - share of the quote's tokens found in the context
      (None when no quote was checked);
    * ``reset`` - why a positive verdict became "none": ``no_support_quote`` or
      ``support_not_in_context`` (None when the verdict was kept).
    """
    context_tokens = content_tokens(normalize(context or ""))
    aligned = len(judge_verdicts) == len(statements)
    final: List[Dict[str, Any]] = []
    for i, judge in enumerate(judge_verdicts):
        v = copy.deepcopy(judge) if isinstance(judge, dict) else {"verdict": "none", "reason": str(judge)}
        v["judge_type"] = v.get("type")
        v["judge_verdict"] = v.get("verdict")
        check: Dict[str, Any] = {"non_claim_demoted": False, "support_overlap": None, "reset": None}

        # Conservative exclusion: honour a non_claim label only for sentences
        # that look like an offer / question / pleasantry. A procedural
        # instruction the judge tags non_claim (it flips on this even with a
        # seed) is demoted to a scored fact; with no context support it then
        # becomes "none" below, instead of silently dropping out of the score.
        if aligned and _statement_type(v) == "non_claim" and not _looks_like_non_claim(statements[i]):
            v["type"] = "fact"
            check["non_claim_demoted"] = True
            if _verdict_label(v) in ("n/a", ""):
                v["verdict"] = "none"

        # Support-quote enforcement: a scored statement cannot carry a verdict
        # better than "none" without a supporting quote that is actually drawn
        # from the context. Excluded statements (restatements, non-claims) are
        # untouched.
        if _is_scored(v) and _verdict_label(v) in POSITIVE_VERDICTS:
            support = _support_text(v)
            if support.lower() in ("none", ""):
                v["verdict"] = "none"
                check["reset"] = RESET_NO_QUOTE
            else:
                overlap = _overlap(support, context_tokens)
                check["support_overlap"] = None if overlap is None else round(overlap, 4)
                if overlap is None or overlap < SUPPORT_MIN_OVERLAP:
                    v["verdict"] = "none"
                    check["reset"] = RESET_NOT_FOUND

        v["check"] = check
        final.append(v)
    return final


def score_verdicts(final_verdicts: List[Dict[str, Any]], temperature: float) -> float:
    """TCVA over the scored verdicts; 1.0 when there is nothing to score."""
    scored = [v for v in final_verdicts if _is_scored(v)]
    scores = [VERDICT_WEIGHTS.get(_verdict_label(v), 0.0) for v in scored]
    # No scorable factual claims (e.g. the answer only asks for an order ID)
    # => nothing can be unfaithful to the context.
    return round(score_agg(scores, temperature=temperature), 4) if scores else 1.0


def reset_counts(final_verdicts: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {RESET_NO_QUOTE: 0, RESET_NOT_FOUND: 0}
    for v in final_verdicts:
        reason = (v.get("check") or {}).get("reset")
        if reason in counts:
            counts[reason] += 1
    return counts


def build_reason(
    statements: List[str],
    final_verdicts: List[Dict[str, Any]],
    score: float,
    threshold: float,
    lang: str,
    max_weak: int = 2,
) -> str:
    """Reason text built from the final verdicts and score, in *lang*.

    A verdict reset by the quote check never shows the judge's own reason
    (which described the verdict before the reset); it shows why it was reset.
    """
    scored = [v for v in final_verdicts if _is_scored(v)]
    parts = [render(lang, "score", score=format_score(score), threshold=format_score(threshold))]
    if not scored:
        parts.append(render(lang, "f_no_claims"))
    else:
        labels = [_verdict_label(v) for v in scored]
        supported = sum(1 for lab in labels if lab in ("fully", "mostly"))
        partial = sum(1 for lab in labels if lab in ("partial", "minor"))
        parts.append(
            render(
                lang,
                "f_counts",
                scored=len(scored),
                supported=supported,
                partial=partial,
                unsupported=len(scored) - supported - partial,
            )
        )
    resets = reset_counts(final_verdicts)
    total_resets = sum(resets.values())
    if total_resets:
        parts.append(
            render(
                lang,
                "f_resets",
                total=total_resets,
                no_quote=resets[RESET_NO_QUOTE],
                not_found=resets[RESET_NOT_FOUND],
            )
        )
    excluded = len(final_verdicts) - len(scored)
    if excluded:
        parts.append(render(lang, "f_excluded", count=excluded))

    aligned = len(statements) == len(final_verdicts)
    weak = []
    for i, v in enumerate(final_verdicts):
        if not _is_scored(v):
            continue
        label = _verdict_label(v) or "none"
        weight = VERDICT_WEIGHTS.get(label, 0.0)
        if weight >= VERDICT_WEIGHTS["mostly"]:
            continue
        weak.append((weight, i, label, v))
    weak.sort(key=lambda item: (item[0], item[1]))
    items = []
    for _, i, label, v in weak[:max_weak]:
        reset = (v.get("check") or {}).get("reset")
        if reset == RESET_NO_QUOTE:
            why = render(lang, "f_no_quote")
        elif reset == RESET_NOT_FOUND:
            why = render(lang, "f_not_found")
        else:
            why = clean_judge_reason(v.get("reason"))
        head = f"{quote_item(statements[i])} ({label})" if aligned else f"({label})"
        items.append(f"{head} — {why}" if why else head)
    if items:
        parts.append(render(lang, "f_weak", items="; ".join(items)))
    return join_sentences(parts, lang)


def build_evaluation_log(
    *,
    question: Any,
    retrieval_context: Any,
    answer: Any,
    statements: List[str],
    final_verdicts: List[Dict[str, Any]],
    score: float,
    threshold: float,
    success: bool,
    reason: str,
    temperature: float,
    language: str,
) -> Dict[str, Any]:
    resets = reset_counts(final_verdicts)
    return {
        "log_version": LOG_VERSION,
        "input_question": question,
        "retrieval_context": retrieval_context,
        "answer": answer,
        "language": language,
        "statements": statements,
        "comment_statements": "Factual assertions extracted from the answer.",
        "verdicts": final_verdicts,
        "comment_verdicts": (
            "Each verdict shows the statement type and how well a fact/inference is "
            "supported by the context. Statements typed input_restatement or non_claim "
            "are excluded from the score. judge_type / judge_verdict are the judge's own "
            "labels; check records the code checks (non_claim demotion, quote overlap, "
            "reset to none)."
        ),
        "verdict_resets": resets,
        "comment_verdict_resets": (
            "Positive verdicts set to none because the judge gave no supporting quote "
            "or its quote was not found in the context."
        ),
        "scored_statement_count": sum(1 for v in final_verdicts if _is_scored(v)),
        "comment_scored_statement_count": "Number of fact/inference statements that counted toward the score.",
        "final_score": score,
        "comment_final_score": "Final score based on faithfulness of statements.",
        "temperature": temperature,
        "threshold": threshold,
        "success": success,
        "comment_success": "Whether the score meets the required threshold.",
        "final_reason": reason,
        "comment_reasoning": "Built from the final verdicts and the final score.",
    }


class FaithfulnessMetric(MetricPattern):
    name = "faithfulnessMetric"
    requires_actual_output = True

    def __init__(
            self,
            model: str,
            threshold: float = 0.7,
            temperature: float = 0.5,
            verbose: bool = False
    ):
        super().__init__(model=model, threshold=threshold, verbose=verbose)
        self.temperature = temperature

    async def _generate_statements(self, answer: str) -> Tuple[List[str], float]:
        """Deterministic sentence-level statements (no LLM call).

        The answer is split into sentences by `split_into_statements`, so the
        statement set is identical on every run. This removes the extraction
        step's run-to-run variance (different counts/splits => different
        denominators and none-fractions), which was the dominant source of
        score spread. Non-claims and restatements are still filtered by type
        in the verdict step.
        """
        return split_into_statements(answer), 0.0

    def _verdict_prompt(self, context: str, question: str, statements: List[str]) -> str:
        return (
            "Evaluate how well each statement is supported.\n\n"
            "You are given the retrieval CONTEXT (the only knowledge source) and the "
            "user's QUESTION (reference only, NOT a source of truth).\n\n"
            "Step 1 - classify each statement:\n"
            "- fact: a factual claim about the domain/knowledge base. Judge it against the CONTEXT.\n"
            "- inference: a conclusion that combines a fact stated in the QUESTION with a fact in "
            "the CONTEXT (e.g. the question says \"20 days\", the context says \"within 14 days\", "
            "so \"outside the return window\"). Judge \"fully\" when the CONTEXT premise it relies "
            "on is present; do NOT mark it \"none\" merely because the context does not repeat the "
            "question's fact.\n"
            "- input_restatement: only repeats information from the QUESTION and asserts nothing "
            "about the CONTEXT. (Excluded from scoring.)\n"
            "- non_claim: ONLY an offer by the assistant, a question or request addressed to the user, "
            "or a pleasantry - a sentence that asserts nothing about the domain "
            "(e.g. \"share your order ID and I can check the details\"). (Excluded from scoring.)\n"
            "  An instruction or description of how a process works (e.g. \"start the return by "
            "confirming the item and giving a reason\", \"follow the shipping instructions\") "
            "asserts facts about that process: it is a fact, NOT a non_claim, and must be checked "
            "against the CONTEXT like any other claim.\n\n"
            "Step 2 - for fact and inference, find the relevant context passage, then assign a verdict:\n"
            "- fully: The core meaning is clearly present in the context (exact wording NOT required).\n"
            "- mostly: The main idea is supported but with minor differences in details "
            "(e.g., approximate numbers, paraphrased names).\n"
            "- partial: Some parts are supported but key information is missing or incomplete.\n"
            "- minor: Only tangentially related; the context mentions the topic but not the specific claim.\n"
            "- none: The claim directly contradicts the context, OR the context contains "
            "absolutely no related information.\n"
            "For input_restatement and non_claim use the verdict \"n/a\".\n\n"
            "Key distinctions:\n"
            "- Paraphrasing or using synonyms = \"fully\" (not \"mostly\").\n"
            "- Missing exact numbers/dates but correct overall = \"mostly\" (not \"partial\" or \"none\").\n"
            "- Use \"none\" when the context contradicts the claim or has zero relevant information.\n"
            "- A verdict of fully/mostly/partial/minor REQUIRES a supporting quote from the CONTEXT "
            "(for an inference, quote the CONTEXT premise it relies on). If you cannot quote supporting "
            "context, the verdict MUST be \"none\".\n"
            "- Keep reason and verdict consistent: never say the context does not mention or support the "
            "claim while giving a verdict other than \"none\".\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION:\n{question}\n\n"
            f"STATEMENTS (JSON array):\n{json.dumps(statements, ensure_ascii=False)}\n\n"
            "Return only a JSON array of objects like:\n"
            '[{"type": "fact|inference|input_restatement|non_claim", '
            '"verdict": "fully|mostly|partial|minor|none|n/a", '
            '"reason": "<brief explanation>", '
            '"support": "<exact context sentence(s) that support/contradict this claim> or \'none\'"}]'
        )

    async def _judge_verdicts(
        self, context: str, question: str, statements: List[str]
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Single-step classify-and-verdict by the judge (raw, before checks).

        - The verdict step sees the user's QUESTION, not only the context, so
          statements that restate the question or combine a question fact with
          a context fact are judged correctly instead of as unsupported.
        - Each statement is classified (fact / inference / input_restatement /
          non_claim). Only facts and inferences are scored.
        - Paraphrasing = "fully"; "none" only for contradictions or zero info.
        """
        verdicts, cost, _ = await ask_judge_json(
            chat_complete,
            self.model,
            self._verdict_prompt(context, question, statements),
            temperature=0.0,
            expect=list,
            validate=list_of_objects,
        )
        return verdicts, cost

    async def _generate_verdicts(
        self, context: str, question: str, statements: List[str]
    ) -> Tuple[List[Dict[str, Any]], float, float]:
        """Judge + code checks + score: ``(final_verdicts, score, cost)``."""
        judge_verdicts, cost = await self._judge_verdicts(context, question, statements)
        final = apply_checks(statements, judge_verdicts, context)
        return final, score_verdicts(final, self.temperature), cost

    async def evaluate(self, test_case: EvalTestCase) -> Dict[str, Any]:
        answer = test_case.actual_output
        context = "\n".join(test_case.retrieval_context or [])
        question = test_case.input

        # 1. Statements from answer
        statements, statements_cost = await self._generate_statements(answer)

        # 2. Verdicts against context (question passed so restatements/inferences
        #    are judged correctly rather than as unsupported), then code checks.
        verdicts, verdict_score, verdict_cost = await self._generate_verdicts(context, question, statements)

        # 3. Reason from the final verdicts and score, in the answer's language.
        success = verdict_score >= self.threshold
        language = detect_language(answer) or "en"
        reason = build_reason(statements, verdicts, verdict_score, self.threshold, language)

        evaluation_log = build_evaluation_log(
            question=question,
            retrieval_context=test_case.retrieval_context,
            answer=answer,
            statements=statements,
            final_verdicts=verdicts,
            score=verdict_score,
            threshold=self.threshold,
            success=success,
            reason=reason,
            temperature=self.temperature,
            language=language,
        )

        result = {
            "name": self.name,
            "score": verdict_score,
            "success": success,
            "reason": reason,
            "evaluation_cost": round(statements_cost + verdict_cost, 6),
            "evaluation_log": evaluation_log
        }
        self.print_result(result)

        return result
