# task_success_rate.py
"""
Task Success Rate Metric: Evaluates whether the AI assistant successfully helped
the user achieve their goal in a conversation.

Score calculation: power-mean (TCVA) aggregation of success criteria verdicts.
The reason is built from the verdicts and the score (met / unmet criteria), in
the language of the assistant's replies.
"""
import json
from typing import List, Dict, Any, Optional, Tuple, Union
from eval_lib.testcases_schema import ConversationalEvalTestCase, EvalTestCase
from eval_lib.metric_pattern import ConversationalMetricPattern, MetricPattern
from eval_lib.llm_client import chat_complete
from eval_lib.judge_json import ask_judge_json, list_of_objects
from eval_lib.languages import detect_language
from eval_lib.languages.reason_templates import (
    clean_judge_reason,
    format_score,
    join_sentences,
    quote_item,
    render,
)
from eval_lib.utils import score_agg


# Verdict weights for task completion levels
VERDICT_WEIGHTS = {
    "fully": 1.0,      # Criterion completely satisfied
    "mostly": 0.9,     # Criterion largely satisfied with minor gaps
    "partial": 0.7,    # Criterion partially satisfied
    "minor": 0.3,      # Criterion minimally addressed
    "none": 0.0        # Criterion not satisfied at all
}

# A criterion counts as met from "mostly" upwards.
MET_WEIGHT = VERDICT_WEIGHTS["mostly"]


def _verdict_weight(verdict: Dict[str, Any]) -> float:
    # Same lookup as the score, so the reason can never disagree with it.
    return VERDICT_WEIGHTS.get(verdict.get("verdict", "none"), 0.0)


def build_task_reason(
    criteria: List[Any],
    verdicts: List[Dict[str, Any]],
    score: float,
    threshold: float,
    lang: str,
) -> str:
    """Reason built from the criterion verdicts and the final score, in *lang*.

    Lists every criterion that is not met (verdict below "mostly") with the
    judge's reason for it.
    """
    success = score >= threshold
    weights = [_verdict_weight(v) for v in verdicts]
    if success:
        status = "t_done"
    elif any(w > 0 for w in weights):
        status = "t_partial"
    else:
        status = "t_failed"
    parts = [
        render(lang, status),
        render(lang, "score", score=format_score(score), threshold=format_score(threshold)),
    ]
    if not criteria:
        parts.append(render(lang, "t_no_criteria"))
        return join_sentences(parts, lang)
    met = sum(1 for w in weights if w >= MET_WEIGHT)
    parts.append(render(lang, "t_counts", met=met, total=len(criteria)))
    unmet = []
    for criterion, verdict, weight in zip(criteria, verdicts, weights):
        if weight >= MET_WEIGHT:
            continue
        label = verdict.get("verdict")
        label = label if isinstance(label, str) and label else "none"
        why = clean_judge_reason(verdict.get("reason"))
        item = f"{quote_item(str(criterion))} ({label})"
        unmet.append(f"{item} — {why}" if why else item)
    if unmet:
        parts.append(render(lang, "t_unmet", items="; ".join(unmet)))
    return join_sentences(parts, lang)


def _dialogue_language(turns) -> str:
    """Language of the assistant's replies, else of the user's, else English."""
    assistant = " ".join(str(t.actual_output or "") for t in turns)
    user = " ".join(str(t.input or "") for t in turns)
    return detect_language(assistant) or detect_language(user) or "en"


class TaskSuccessRateMetric(MetricPattern, ConversationalMetricPattern):
    """
    Evaluates whether an AI assistant successfully helped the user complete
    their intended task across a multi-turn conversation.
    """

    name = "taskSuccessRateMetric"

    def __init__(
        self,
        model: str,
        threshold: float = 0.7,
        temperature: float = 0.5,
        verbose: bool = False,
        task_description: Optional[str] = None,
        success_criteria: Optional[List[str]] = None,
    ):
        """
        Initialize Task Success Rate metric.

        Args:
            model: LLM model name
            threshold: Success threshold (0.0-1.0)
            temperature: Score aggregation temperature for softmax
            task_description: Optional user-provided description of the task/goal.
                When set, skips the goal-inference LLM call and uses this value directly.
            success_criteria: Optional user-provided list of success criteria.
                When set, skips the criteria-generation LLM call and uses this list directly.
        """
        super().__init__(model=model, threshold=threshold, verbose=verbose)
        self.temperature = temperature

        MetricPattern.__init__(
            self, model=model, threshold=threshold, verbose=verbose)
        ConversationalMetricPattern.__init__(
            self, model=model, threshold=threshold, verbose=verbose)
        self.temperature = temperature
        self.task_description = task_description
        self.success_criteria = success_criteria

    # ==================== HELPER METHODS ====================
    @staticmethod
    def _convert_to_conversational(test_case: EvalTestCase) -> ConversationalEvalTestCase:
        """
        Convert regular EvalTestCase to ConversationalEvalTestCase.
        """
        return ConversationalEvalTestCase(
            chatbot_role="You are an AI assistant helping users accomplish their goals.",
            turns=[test_case]
        )

    @staticmethod
    def _render_dialogue(turns) -> str:
        """Convert conversation turns into readable format"""
        return "\n".join(
            f"{i+1}. User: {t.input}\n   Assistant: {t.actual_output}"
            for i, t in enumerate(turns)
        )

    @staticmethod
    def _prompt_label_help() -> str:
        """Explanation of task success verdict levels"""
        return """Rate task success criteria satisfaction (worst → best):

none    – criterion not satisfied at all
minor   – criterion minimally addressed
partial – criterion partially satisfied
mostly  – criterion largely satisfied with minor gaps
fully   – criterion completely satisfied"""

    @staticmethod
    def _prompt_criteria_few_shot() -> str:
        """Few-shot examples for criteria generation"""
        return """Example 1:
User goal: Order a pizza online
Criteria: [
  "The assistant provided available pizza options."
]

Example 2:
User goal: Reset an email password
Criteria: [
  "The assistant gave a working password-reset link.",
  "The assistant explained the password reset steps clearly."
]"""

    # ==================== CORE EVALUATION STEPS ====================

    async def _infer_user_goal(self, dialogue: str) -> Tuple[str, float]:
        """
        Infer the user's primary goal from the conversation.

        Args:
            dialogue: Formatted conversation text

        Returns:
            Tuple of (user_goal_description, llm_cost)
        """
        prompt = (
            "You will be shown an ENTIRE conversation between a user and an assistant.\n"
            "Write ONE concise sentence describing the user's PRIMARY GOAL in this conversation.\n\n"
            f"CONVERSATION:\n{dialogue}\n\n"
            "User goal:"
        )

        text, cost = await chat_complete(
            self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )

        return text.strip(), cost or 0.0

    async def _generate_success_criteria(self, goal: str, dialogue: str) -> Tuple[List[str], float]:
        """
        Generate concrete success criteria for the user's goal.

        Args:
            goal: The inferred user goal
            dialogue: Full conversation text (needed to check for links)
        """
        prompt = (
            "You will be shown a USER GOAL describing what the user wanted to achieve.\n\n"
            f"User goal: {goal}\n\n"
            "Generate the MINIMUM number of SUCCESS CRITERIA needed to verify if the goal was achieved.\n"
            "Start with 1 criterion. Add a 2nd ONLY if there are two CLEARLY DISTINCT aspects.\n\n"
            "Rules:\n"
            "- Each criterion evaluates what the ASSISTANT provided (not user actions)\n"
            "- Be specific and observable from the conversation\n"
            "- Avoid redundant criteria that check the same thing\n\n"
            f"{self._prompt_criteria_few_shot()}\n\n"
            "Return only a JSON array of strings."
        )

        criteria, cost, _ = await ask_judge_json(
            chat_complete, self.model, prompt, temperature=0.0, expect=list
        )
        return criteria, cost

    async def _generate_verdicts(
        self,
        goal: str,
        criteria: List[str],
        dialogue: str
    ) -> Tuple[List[Dict[str, str]], float, float]:
        """
        Generate verdicts for each success criterion.

        Args:
            goal: The user's goal
            criteria: List of success criteria
            dialogue: Formatted conversation text

        Returns:
            Tuple of (verdicts_list, aggregated_score, llm_cost)
        """
        prompt = (
            f"{self._prompt_label_help()}\n\n"
            f"USER GOAL: {goal}\n\n"
            f"FULL DIALOGUE:\n{dialogue}\n\n"
            f"SUCCESS CRITERIA (as JSON array):\n{json.dumps(criteria, ensure_ascii=False)}\n\n"
            "For **each** criterion, decide how well it is satisfied at the END of the dialogue.\n"
            "Use exactly one of: fully, mostly, partial, minor, none.\n\n"
            "Return JSON array with **exactly the same length and order** as the criteria list:\n"
            "[{\"verdict\":\"fully|mostly|partial|minor|none\",\"reason\":\"<one sentence>\"}, …]\n\n"
            "No extra text."
        )

        verdicts, cost, _ = await ask_judge_json(
            chat_complete,
            self.model,
            prompt,
            temperature=0.0,
            expect=list,
            validate=list_of_objects,
        )

        # Ensure verdicts match criteria length: pad or truncate.
        if len(verdicts) < len(criteria):
            verdicts.extend(
                {"verdict": "none", "reason": "Missing evaluation"}
                for _ in range(len(criteria) - len(verdicts))
            )
        elif len(verdicts) > len(criteria):
            verdicts = verdicts[:len(criteria)]

        # Calculate aggregated score from verdicts
        weights = [_verdict_weight(v) for v in verdicts]
        score = round(score_agg(weights, temperature=self.temperature), 4)
        return verdicts, score, cost

    # ==================== MAIN EVALUATION ====================

    async def _evaluate_conversational(self, test_case: ConversationalEvalTestCase) -> Dict[str, Any]:
        """
        Internal method to evaluate conversational test case.

        Args:
            test_case: Conversational test case with multiple turns

        Returns:
            Evaluation results
        """
        total_cost = 0.0

        # Step 1: Format dialogue
        dialogue_text = self._render_dialogue(test_case.turns)

        # Step 2: Resolve user goal — user-provided short-circuits LLM inference
        if self.task_description:
            user_goal = self.task_description
            task_description_source = "user_provided"
        else:
            user_goal, cost = await self._infer_user_goal(dialogue_text)
            total_cost += cost
            task_description_source = "llm_inferred"

        # Step 3: Resolve success criteria — user-provided short-circuits LLM generation
        if self.success_criteria is not None:
            success_criteria = list(self.success_criteria)
            success_criteria_source = "user_provided"
        else:
            success_criteria, cost = await self._generate_success_criteria(user_goal, dialogue_text)
            total_cost += cost
            success_criteria_source = "llm_inferred"

        # Step 4: Generate verdicts for each criterion
        verdicts, verdict_score, cost = await self._generate_verdicts(
            user_goal,
            success_criteria,
            dialogue_text
        )
        total_cost += cost

        # Step 5: Determine success
        final_score = verdict_score
        success = final_score >= self.threshold

        # Step 6: Reason from the verdicts and the score (no extra LLM call),
        # in the language of the assistant's replies.
        language = _dialogue_language(test_case.turns)
        summary = build_task_reason(
            success_criteria, verdicts, final_score, self.threshold, language
        )

        # Step 7: Build evaluation log
        evaluation_log = {
            "dialogue": dialogue_text,
            "comment_dialogue": "Full conversation text used for task success evaluation.",
            "number_of_turns": len(test_case.turns),
            "comment_number_of_turns": "Total conversation turns analyzed.",
            "user_goal": user_goal,
            "comment_user_goal": "Primary goal the user wanted to achieve (user-provided or LLM-inferred).",
            "task_description_source": task_description_source,
            "comment_task_description_source": "Whether user_goal came from the caller (user_provided) or LLM inference (llm_inferred).",
            "success_criteria": success_criteria,
            "comment_success_criteria": f"Checklist of {len(success_criteria)} observable criteria for task completion (user-provided or LLM-generated).",
            "success_criteria_source": success_criteria_source,
            "comment_success_criteria_source": "Whether success_criteria came from the caller (user_provided) or LLM generation (llm_inferred).",
            "verdicts": verdicts,
            "comment_verdicts": "LLM-generated verdicts assessing each criterion (fully/mostly/partial/minor/none).",
            "verdict_weights": {i: _verdict_weight(v) for i, v in enumerate(verdicts)},
            "comment_verdict_weights": "Numeric weights assigned to each verdict for score calculation.",
            "final_score": final_score,
            "comment_final_score": f"Weighted average of verdict scores using softmax aggregation (temperature={self.temperature}).",
            "threshold": self.threshold,
            "temperature": self.temperature,
            "success": success,
            "comment_success": "Whether the task success score meets the required threshold.",
            "language": language,
            "final_reason": summary,
            "comment_reasoning": "Built from the criterion verdicts and the final score: met and unmet criteria."
        }

        result = {
            "name": self.name,
            "score": final_score,
            "success": success,
            "reason": summary,
            "evaluation_cost": round(total_cost, 6),
            "evaluation_log": evaluation_log
        }

        self.print_result(result)
        return result

    async def evaluate(self, test_case: Union[EvalTestCase, ConversationalEvalTestCase]) -> Dict[str, Any]:
        """
        Evaluate task success rate for either single or multi-turn conversation.

        This method automatically detects the test case type:
        - If EvalTestCase: wraps it into a single-turn conversation
        - If ConversationalEvalTestCase: processes directly

        Args:
            test_case: Either EvalTestCase or ConversationalEvalTestCase

        Returns:
            Evaluation results with score, success, reason, cost, and detailed log
        """
        # Auto-detect and convert if needed
        if isinstance(test_case, EvalTestCase):
            # Convert single-turn to conversational format
            conv_test_case = self._convert_to_conversational(test_case)
            return await self._evaluate_conversational(conv_test_case)
        elif isinstance(test_case, ConversationalEvalTestCase):
            # Already conversational, process directly
            return await self._evaluate_conversational(test_case)
        else:
            raise TypeError(
                f"Expected EvalTestCase or ConversationalEvalTestCase, got {type(test_case)}"
            )
