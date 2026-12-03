"""End-to-end check of the forecasting path with fake models. No API key, no network.

It feeds canned forecaster rationales through the real prompt builders, the real answer parser
(forecasting-tools' structure_output) and the real distribution builder, and checks the results.

  uv run python offline_check.py
"""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("METACULUS_TOKEN", "offline-check")

from forecasting_tools import BinaryQuestion, GeneralLlm, NumericDistribution, NumericQuestion, Percentile
from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse

from claude_agent_llm import ClaudeAgentLlm
from main import ClaudeAgentBot, pull_in_far_tails

PERCENTILES = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99]
NUMERIC_VALUES = [88, 92, 95, 98, 100, 102, 104, 106, 108, 111, 115, 119, 126]


class FakeForecaster(ClaudeAgentLlm):
    """Stands in for the Claude request: records the prompt and returns a canned rationale."""

    def __init__(self, answer: str) -> None:
        super().__init__(client=SimpleNamespace(), allowed_tries=1)
        self.answer = answer
        self.prompts: list[str] = []

    async def _mockable_direct_call_to_model(self, prompt: Any) -> TextTokenCostResponse:
        self.prompts.append(prompt)
        return TextTokenCostResponse(
            data=self.answer, prompt_tokens_used=0, completion_tokens_used=0,
            total_tokens_used=0, model=self.model, cost=0.0,
        )


class FakeParser(GeneralLlm):
    """Stands in for the small parser model: answers with the JSON a careful parser would give."""

    def __init__(self) -> None:
        super().__init__(model="anthropic/claude-haiku-5-5", allowed_tries=1)

    async def _mockable_direct_call_to_model(self, prompt: Any) -> TextTokenCostResponse:
        text = str(prompt)
        if "BinaryPrediction" in text:
            data = json.dumps({"prediction_in_decimal": 0.995})
        else:
            data = json.dumps(
                [{"percentile": p / 100, "value": v} for p, v in zip(PERCENTILES, NUMERIC_VALUES)]
            )
        return TextTokenCostResponse(
            data=data, prompt_tokens_used=0, completion_tokens_used=0,
            total_tokens_used=0, model=self.model, cost=0.0,
        )


def make_bot(answer: str) -> tuple[ClaudeAgentBot, FakeForecaster]:
    forecaster = FakeForecaster(answer)
    parser = FakeParser()
    bot = ClaudeAgentBot(
        research_reports_per_question=1,
        predictions_per_research_report=1,
        enable_summarize_research=False,
        llms={"default": forecaster, "summarizer": parser, "parser": parser, "researcher": "no_research"},
    )
    return bot, forecaster


async def main() -> None:
    # Binary: the prompt carries the research steps and today's date; 99.5% is clipped to 98%.
    bot, forecaster = make_bot("Rationale...\nProbability: 99.5%")
    question = BinaryQuestion(
        question_text="Will X happen before 2027-01-01?",
        background_info="Background.",
        resolution_criteria="Resolves Yes if X happens.",
        fine_print="",
        id_of_post=1,
        page_url="https://example.com/q/1",
    )
    research = await bot.run_research(question)
    prediction = await bot._run_forecast_on_binary(question, research)
    assert prediction.prediction_value == 0.98, prediction.prediction_value
    prompt = forecaster.prompts[0]
    for needle in ("Research the question with your web search", "Never state a current value from memory",
                   "Today is 20", "Probability: ZZ%", "Will X happen before 2027-01-01?"):
        assert needle in prompt, f"missing in binary prompt: {needle}"
    assert "Your research assistant says" not in prompt

    # Numeric: 13 percentiles become a 201-point distribution inside the question's bounds.
    lines = "\n".join(f"Percentile {p}: {v}" for p, v in zip(PERCENTILES, NUMERIC_VALUES))
    bot, forecaster = make_bot("Rationale in index points...\n" + lines)
    question = NumericQuestion(
        question_text="What will the index be on 2026-12-31?",
        background_info="Background.",
        resolution_criteria="Resolves to the closing value.",
        fine_print="",
        id_of_post=2,
        page_url="https://example.com/q/2",
        upper_bound=150.0,
        lower_bound=50.0,
        open_upper_bound=True,
        open_lower_bound=False,
        unit_of_measure="index points",
        zero_point=None,
    )
    prediction = await bot._run_forecast_on_numeric(question, research)
    declared = prediction.prediction_value.declared_percentiles
    assert len(declared) == 13, len(declared)
    cdf = prediction.prediction_value.get_cdf()
    assert len(cdf) == 201, len(cdf)
    heights = [point.percentile for point in cdf]
    assert all(b >= a for a, b in zip(heights, heights[1:])), "CDF must not decrease"
    prompt = forecaster.prompts[0]
    for needle in ("Percentile 1: XX", "Percentile 99: XX", "Units for answer: index points",
                   "A units mistake is the most expensive error", "The outcome can not be lower than 50.0"):
        assert needle in prompt, f"missing in numeric prompt: {needle}"

    # A long tail must not void the forecast. This is the answer that failed in the first test run
    # (a discrete question, range 0.095 to 0.805, both ends open): the 99th percentile sat more
    # than twice the range above the upper bound and forecasting-tools rejected everything.
    long_tail = [0.05, 0.1, 0.15, 0.22, 0.29, 0.35, 0.41, 0.48, 0.57, 0.7, 0.95, 1.3, 3.5]
    declared = [Percentile(percentile=p / 100, value=v) for p, v in zip(PERCENTILES, long_tail)]
    box = dict(open_upper_bound=True, open_lower_bound=True, upper_bound=0.805, lower_bound=0.095,
               zero_point=None, cdf_size=72)
    try:
        NumericDistribution(declared_percentiles=declared, **box)
    except ValueError:
        pass
    else:
        raise AssertionError("the library accepted the tail, so pull_in_far_tails is no longer needed")
    pulled = pull_in_far_tails(declared, 0.095, 0.805)
    assert [p.value for p in pulled[:12]] == long_tail[:12], "values within reach must not change"
    assert pulled[12].value < 0.805 + 2 * 0.71 and pulled[12].value > pulled[11].value
    heights = [point.percentile for point in NumericDistribution(declared_percentiles=pulled, **box).get_cdf()]
    assert len(heights) == 72 and all(b >= a for a, b in zip(heights, heights[1:]))
    # ... and a forecast that is off-scale as a whole (a units mistake) is still rejected
    off_scale = pull_in_far_tails([Percentile(percentile=p.percentile, value=p.value * 100) for p in declared], 0.095, 0.805)
    try:
        NumericDistribution(declared_percentiles=off_scale, **box)
    except ValueError:
        pass
    else:
        raise AssertionError("a units mistake must still fail")

    # Nothing secret reaches the comment: the bot's settings are posted with each forecast and
    # those comments become public later.
    secret = "sk-ant-LEAKCHECK-0000"
    os.environ["ANTHROPIC_API_KEY"] = secret
    os.environ["METACULUS_TOKEN"] = "metac-LEAKCHECK-0000"
    leak_llm = ClaudeAgentLlm(client=SimpleNamespace(api_key=secret), allowed_tries=1)
    leak_bot = ClaudeAgentBot(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        enable_summarize_research=False,
        extra_metadata_in_explanation=True,
        llms={"default": leak_llm, "summarizer": FakeParser(), "parser": FakeParser(), "researcher": "no_research"},
    )
    shown = json.dumps(leak_bot.get_config(), default=str) + str(leak_bot.make_llm_dict())
    assert "LEAKCHECK" not in shown, "a secret would be posted in the comment"
    assert "claude-opus-5-5" in shown and "effort" in shown

    print("offline check passed: binary clip, prompts, 13-percentile numeric distribution, long tail, no secrets in comment settings")


if __name__ == "__main__":
    asyncio.run(main())
