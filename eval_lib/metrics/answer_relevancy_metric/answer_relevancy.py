# answer_relevancy.py
'''
AnswerRelevancyMetric: Evaluates how well a chatbot's answer addresses the user's intent by extracting 
factual statements from the answer and assessing their relevance to the inferred intent using an LLM.

Score is based on the proportion of relevant statements, with detailed verdicts and reasoning provided.
'''

from typing import List, Dict, Any, Tuple
import json
from math import exp
from eval_lib.testcases_schema import EvalTestCase
from eval_lib.metric_pattern import MetricPattern
from eval_lib.llm_client import chat_complete
from eval_lib.judge_json import ask_judge_json, list_of_objects
from eval_lib.utils import score_agg, split_into_statements

# Constants for verdict weights
VERDICT_WEIGHTS = {
    "fully": 1.0,    # Fully related
    "mostly": 0.9,   # Mostly related
    "partial": 0.7,  # Partially related
    "minor": 0.3,    # Weekly related
    "none": 0.0      # Not related
}

# Statement types produced by the verdict step, kept in the log but excluded
# from the score:
#   non_claim    - pure pleasantries / meta-comments with no content about the
#                  user's goal ("Sure!", "Happy to help!"). Requests to the
#                  user, clarifying questions, verification steps and offers to
#                  perform the requested action are scored claims, floored at
#                  "partial" in the verdict prompt: a reasonable step toward
#                  the goal is relevant, and excluding them left
#                  clarification-type answers with nothing to score.
#   not_in_answer - a statement not actually present in the answer.
# A missing/unknown type defaults to a scored claim, preserving backward
# compatibility with judge replies that do not emit a type.
EXCLUDED_TYPES = {"non_claim", "not_in_answer"}


def _is_scored(verdict: Dict[str, Any]) -> bool:
    return (verdict.get("type") or "claim").strip().lower() not in EXCLUDED_TYPES


class AnswerRelevancyMetric(MetricPattern):
    name = "answerRelevancyMetric"
    requires_actual_output = True

    def __init__(
        self,
        model: str,
        threshold: float = 0.6,
        temperature: float = 0.5,
        verbose: bool = False
    ):
        super().__init__(model=model, threshold=threshold, verbose=verbose)
        self.temperature = temperature

    async def _infer_user_intent(self, question: str) -> str:
        prompt = (
            "Determine the user's intent behind the following question.\n"
            "Answer in ONE concise sentence without adding extra details.\n\n"
            f"Question: {question}"
        )
        response, cost = await chat_complete(self.model, [{"role": "user", "content": prompt}], temperature=0.0)
        return response.strip(), cost or 0.0

    async def _generate_statements(self, intent: str, answer: str) -> Tuple[List[str], float]:
        """Deterministic sentence-level statements (no LLM call).

        The answer is split into sentences by `split_into_statements`, so the
        statement set is identical on every run and structurally parallel
        across near-identical answers. This removes the extraction step's
        run-to-run variance (different counts/splits => different denominators
        and none-fractions). Non-claims and statements not in the answer are
        still filtered by type in the verdict step. `intent` is kept for
        signature compatibility.
        """
        return split_into_statements(answer), 0.0

    async def _generate_verdicts(self, question: str, intent: str, answer: str, statements: List[str]) -> Tuple[List[Dict[str, str]], float, float]:
        """Single-step classify-and-verdict for relevancy."""
        prompt = (
            "You are an impartial evaluator.\n\n"
            "Step 1 - classify each statement:\n"
            "- not_in_answer: the statement is NOT actually asserted in the ANSWER below "
            "(it was invented or over-generalized). Use the verdict \"n/a\"; excluded from scoring.\n"
            "- non_claim: a pure pleasantry or meta-comment with no content about the user's goal "
            "(\"Sure!\", \"Happy to help!\", \"Let me know if you need anything else\"). "
            "Use the verdict \"n/a\"; excluded from scoring.\n"
            "- claim: anything else actually present in the answer, INCLUDING a request for "
            "information, a clarifying question, a verification step, or an offer to perform the "
            "requested action. Give it a verdict below.\n\n"
            "Step 2 - for each claim, decide how directly it fulfils the user intent "
            "using the 5-level scale:\n"
            "- fully: Explicitly answers the intent with concrete information (examples count as fully).\n"
            "- mostly: Clearly supports the intent; small details may be missing.\n"
            "- partial: Related to the topic but only partially addresses the intent.\n"
            "- minor: Weak or tangential relation.\n"
            "- none: Irrelevant or completely off-topic.\n\n"
            "Key distinctions:\n"
            "- Examples and concrete details that illustrate the answer = \"fully\" (not \"mostly\").\n"
            "- Background context that helps understand the answer = \"mostly\" (not \"partial\").\n"
            "- A request for information, a clarifying question, a verification step, or an offer to "
            "perform the requested action that is a reasonable step toward the user's goal "
            "(e.g. asking for the account email in order to apply a discount code) is at least "
            "\"partial\" - never \"minor\" or \"none\".\n"
            "- A true, on-topic detail about the SAME entity the user asked about "
            "(e.g. the specific order's items, total, or note when the user asked about that order) "
            "is at least \"minor\" - never \"none\" - even if it does not address the exact aspect asked.\n"
            "- Use \"none\" ONLY for statements about a DIFFERENT entity or completely unrelated to the question.\n\n"
            f"USER INTENT: {intent}\n\n"
            f"USER QUESTION:\n{question}\n\n"
            f"ANSWER:\n{answer}\n\n"
            f"STATEMENTS (JSON array):\n{json.dumps(statements, ensure_ascii=False)}\n\n"
            "Return only a JSON array of objects:\n"
            '[{"type": "claim|non_claim|not_in_answer", "verdict": "fully|mostly|partial|minor|none|n/a", "reason": "<one sentence>"}]'
        )
        verdicts, cost, _ = await ask_judge_json(
            chat_complete, self.model, prompt,
            temperature=0.0, expect=list, validate=list_of_objects,
        )

        scored = [v for v in verdicts if _is_scored(v)]
        scores = [VERDICT_WEIGHTS.get((v.get("verdict") or "").strip().lower(), 0.0) for v in scored]
        # No scorable claims (e.g. the answer is only an offer to help)
        # => nothing substantive addressed the question.
        verdict_score = round(score_agg(scores, temperature=self.temperature), 4) if scores else 0.0
        return verdicts, verdict_score, cost or 0.0

    async def _summarize_reasons_via_llm(
        self,
        verdicts: List[Dict[str, str]],
    ) -> Tuple[str, float]:

        grouped: Dict[str, List[str]] = {}
        for v in verdicts:
            grouped.setdefault(v.get("verdict", ""), []).append(v.get("reason", ""))

        bullets: List[str] = []
        for tag in ("fully", "mostly", "partial", "minor", "none"):
            if tag in grouped:
                examples = grouped[tag][:2]
                bullets.extend(f"- {r}" for r in examples)

        reasons_block = "\n".join(bullets)

        prompt = (
            "You are an expert evaluator who writes crisp 1-2-sentence summaries."
            "Below are bulleted findings from an answer-relevancy check. "
            "Write a single concise explanation (max two sentences) that sums up "
            "how well the answer met the user's request, mentioning the main strengths "
            "and the biggest gap. Do not enumerate bullets, just a unified summary.\n\n"
            f"{reasons_block}\n\n"
            "Unified explanation:"
        )

        text, cost = await chat_complete(
            self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        return text.strip(), cost or 0.0

    async def evaluate(self, test_case: EvalTestCase) -> Dict[str, Any]:
        llm_cost = 0.0
        question = test_case.input
        answer = test_case.actual_output

        # Step 1: Infer the user's intent from the question
        intent, cost = await self._infer_user_intent(question)
        llm_cost += cost

        # Step 2: Generate statements that the answer would fully address
        statements, cost = await self._generate_statements(intent, answer)
        llm_cost += cost

        # Step 3: Generate verdicts for each statement. The answer is passed so
        #         statements absent from it are flagged; non-claims (offers,
        #         requests to the user, clarifying/verification steps) are
        #         excluded, and on-topic entity details are floored at "minor".
        verdicts, verdict_score, cost = await self._generate_verdicts(question, intent, answer, statements)
        llm_cost += cost

        # Step 4: Summarize the verdict reasons
        summary_reason, cost = await self._summarize_reasons_via_llm(verdicts)
        llm_cost += cost

        # Step 5: Count final score based on verdicts
        final_score = verdict_score
        success = final_score >= self.threshold

        # Step 6: Verbose log
        evaluation_log = {
            "input_question": question,
            "answer": answer,
            "user_intent": intent,
            "comment_user_intent": "Inferred goal of the question.",
            "statements": statements,
            "comment_statements": "Atomic facts extracted from the answer.",
            "verdicts": verdicts,
            "comment_verdicts": (
                "Each verdict gives the statement type and its relevance to the question. "
                "Statements typed non_claim (pure pleasantries) or not_in_answer (not actually "
                "stated in the answer) are excluded from the score. Requests to the user, "
                "clarifying questions and verification steps are scored and floored at 'partial'; "
                "on-topic details about the asked-about entity are floored at 'minor'."
            ),
            "scored_statement_count": sum(1 for v in verdicts if _is_scored(v)),
            "comment_scored_statement_count": "Number of claim statements that counted toward the score.",
            "verdict_score": verdict_score,
            "comment_verdict_score": "Proportion of relevant statements in the answer.",
            "final_score": final_score,
            "comment_final_score": "Score based on the proportion of relevant statements.",
            "threshold": self.threshold,
            "temperature": self.temperature,
            "success": success,
            "comment_success": "Whether the score exceeds the pass threshold.",
            "final_reason": summary_reason,
            "comment_reasoning": "Compressed explanation of the key verdict rationales."
        }

        result = {
            "name": self.name,
            "score": final_score,
            "success": success,
            "reason": summary_reason,
            "evaluation_cost": round(llm_cost, 6),
            "evaluation_log": evaluation_log
        }
        self.print_result(result)

        return result
