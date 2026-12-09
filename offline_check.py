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

from forecasting_tools import (
    BinaryQuestion, GeneralLlm, MultipleChoiceQuestion, NumericDistribution, NumericQuestion, Percentile,
)
from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse

from claude_agent_llm import ClaudeAgentLlm
from main import ClaudeAgentBot, parse_final_option_lines, pull_in_far_tails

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
        self.mc_answer: list[tuple[str, float]] = []  # what it reads from a multiple choice text
        self.mc_calls = 0

    async def _mockable_direct_call_to_model(self, prompt: Any) -> TextTokenCostResponse:
        text = str(prompt)
        if "BinaryPrediction" in text:
            data = json.dumps({"prediction_in_decimal": 0.995})
        elif "PredictedOption" in text:
            self.mc_calls += 1
            data = json.dumps({"predicted_options": [{"option_name": n, "probability": p} for n, p in self.mc_answer]})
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

    # Multiple choice: the closing block is read by rule; anything unclear goes back to the parser LLM
    # (2026-12-09: the parser LLM labelled one run's options 'Other' and failed a whole question).
    opts = ["Anthropic", "Google", "OpenAI", "Other"]
    two = ["Anthropic", "Google"]
    P = parse_final_option_lines
    got = P("Reasoning, with a colon: here.\nGoogle: 45%\n**Anthropic**: 47%\n- OpenAI: 5%\nOther: 3%\n", opts)
    assert got is not None and [o.option_name for o in got] == opts, "read in the question's order"
    assert abs(got[0].probability - 0.47) < 1e-9 and abs(sum(o.probability for o in got) - 1) < 1e-9
    assert P("Anthropic: 0.5\nGoogle: 0.5\nOpenAI: 0\nOther: 0", opts) is not None  # fractions, zeros
    prose = ("I put Anthropic at 47% and Google at 45%.\n**Anthropic 47%, Google 45%**.\n"
             "Polymarket has \"Google\" at 55%, followed by \"Anthropic\" at 40%\n"
             "Anthropic vs Google is close to a coin flip, with Anthropic slightly ahead (47% vs 45%).\n\n")
    assert P(prose + "Option_A: 0.47\nOption_B: 0.45\nOption_C: 0.05\nOption_D: 0.03", opts), "prose is not a list"
    # The forecaster writes the prompt's 'Option_A' labels literally: positions in the question's order
    pos = P("Text.\n\nOption_A: 0.47\n**Option_B:** 0.45\n\nOption_C: 0.05\nOption_D: 0.03\n", opts)
    assert pos is not None and [(o.option_name, o.probability) for o in pos][1] == ("Google", 0.45)
    assert P("Option_1: 47%\nOption_2: 45%\nOption_3: 5%\nOption_4: 3%", opts) is not None
    many = [f"Choice {i}" for i in range(20)]  # 'Options: 18' is a header, not Option_S
    wide = P("Options: 18\n" + "\n".join(f"Option_{chr(65 + i)}: 0.05" for i in range(20)), many)
    assert wide is not None and wide[18].probability == 0.05
    # Unclear -> None (the parser LLM decides, as before)
    assert P("Anthropic: 50%\nGoogle: 50%", opts) is None  # options missing
    assert P("Anthropic: 40%\nAnthropic: 50%\nGoogle: 5%\nOpenAI: 3%\nOther: 2%", opts) is None  # repeated
    assert P("Anthropic: 60%\nGoogle: 45%\nOpenAI: 5%\nOther: 3%", opts) is None  # sum 1.13
    assert P("Option_A: 0.5\nOption_B: 0.2\nOption_C: 0.2\nOption_E: 0.1", opts) is None  # no 5th option
    assert P("Anthropic: 47%\nGoogle: 45%\nOpenAI: 5%\nOther: 3%\nThat is my final answer.", opts) is None  # text after
    odds = "Market odds:\nAnthropic: 40%\nGoogle: 35%\nOpenAI: 20%\nOther: 5%\n\n"
    for last in ("1. Anthropic - 47%\n2. Google - 45%\n3. OpenAI - 5%\n4. Other - 3%",
                 "Option_A (Anthropic): 47%\nOption_B (Google): 45%\nOption_C (OpenAI): 5%\nOption_D (Other): 3%",
                 "| Anthropic | 47% |\n| Google | 45% |\n| OpenAI | 5% |\n| Other | 3% |",
                 "Option_A: 47%\nOption_B: 45%\nOption_C: 5%\nOption_D: 3%"):
        assert P(odds + last, opts) is None, "an earlier odds list must not be read as the answer"
    assert P("Option_A: 0.47\nOption_B: 0.45\nOption_C: 0.05\nOption_D: 0.03\nCommunity:\nAnthropic: 30%\n"
             "Google: 50%\nOpenAI: 15%\nOther: 5%", opts) is None  # a second list after the answer
    assert P("Option_A (Anthropic): 80%\nOption_B (Google): 20%\nMarket:\nAnthropic: 30%\nGoogle: 70%", two) is None
    assert P("| Anthropic | 80% |\n| Google | 20% |\nMarket:\nAnthropic: 30%\nGoogle: 70%", two) is None
    for bad in ("Anthropic: 40% -> 47%\nGoogle: 45%\nOpenAI: 5%\nOther: 3%",  # two numbers
                "Anthropic: 40-50%\nGoogle: 35-45%\nOpenAI: 15-20%\nOther: 10%",  # ranges
                "Anthropic: 47,5%\nGoogle: 45%\nOpenAI: 5%\nOther: 2,5%",  # decimal comma
                "Anthropic: 100.5%\nGoogle: 0%\nOpenAI: 0%\nOther: 0%"):  # above 1
        assert P(bad, opts) is None, bad
    for bad in ("Anthropic: .01%\nGoogle: 99.99%", "Anthropic: .99\nGoogle: 0.01",  # no leading digit
                "Anthropic: 100%\nGoogle: -1%", "Anthropic: 99.99%\nGoogle: 1 bp",  # sign, units
                "Anthropic: 99%\nGoogle: 0.01", "Anthropic: 99.99\nGoogle: 0.01"):  # unclear scale
        assert P(bad, two) is None, bad
    pct = P("Anthropic: 97\nGoogle: 1\nOpenAI: 1\nOther: 1", opts)  # percents written without '%'
    assert pct is not None and [o.probability for o in pct] == [0.97, 0.01, 0.01, 0.01]
    nums = ["3", "2", "1"]  # options named by numbers: 'Option_3' is not read as a position
    assert P("Option_3: 0.2\nOption_2: 0.3\nOption_1: 0.5", nums) is None
    assert [o.probability for o in P("3: 0.2\n2: 0.3\n1: 0.5", nums)] == [0.2, 0.3, 0.5]
    labels = ["Option B", "Option A"]  # options named like labels: no positional reading
    assert P("Option_B: 0.8\nOption_A: 0.2", labels) is None
    assert [o.probability for o in P("Option B: 0.8\nOption A: 0.2", labels)] == [0.8, 0.2]
    assert P("Yes: 0.5\nyes: 0.5", ["Yes", "yes"]) is None  # names that differ only in case

    # The same through the real caller. Options in 46827's order: xAI comes before Meta.
    labs = ["Anthropic", "Google", "OpenAI", "xAI", "Meta", "Other"]
    mc = MultipleChoiceQuestion(
        question_text="Which lab will lead the board?", background_info="Background.",
        resolution_criteria="Resolves to the leading lab.", fine_print="", id_of_post=3,
        page_url="https://example.com/q/3", options=labs,
    )
    block = "Option_A: 0.40\nOption_B: 0.30\nOption_C: 0.10\nOption_D: 0.08\nOption_E: 0.07\nOption_F: 0.05"
    bot, forecaster = make_bot("Rationale.\n\n" + block)
    parser = bot.get_llm("parser", "llm")
    research = await bot.run_research(mc)
    got = (await bot._run_forecast_on_multiple_choice(mc, research)).prediction_value
    assert abs({o.option_name: o.probability for o in got.predicted_options}["xAI"] - 0.08) < 1e-9, "Option_D is xAI"
    assert parser.mc_calls == 0, "a clear block does not need the parser LLM"
    assert f"in this order {labs}" in forecaster.prompts[0]
    # Unclear text goes to the parser LLM; an answer with the wrong names fails only this run
    bot, _ = make_bot("Rationale.\n\n1. Anthropic - 40%\n2. Google - 30%\n3. OpenAI - 10%\n4. xAI - 8%\n5. Meta - 7%\n6. Other - 5%")
    parser = bot.get_llm("parser", "llm")
    parser.mc_answer = list(zip(labs, [0.40, 0.30, 0.10, 0.08, 0.07, 0.05]))
    got = (await bot._run_forecast_on_multiple_choice(mc, research)).prediction_value
    assert parser.mc_calls > 0 and sorted(o.option_name for o in got.predicted_options) == sorted(labs)
    parser.mc_answer = [("Anthropic", 0.40), ("Google", 0.30)] + [("Other", 0.075)] * 4  # as on 2026-12-09
    try:
        await bot._run_forecast_on_multiple_choice(mc, research)
    except ValueError as e:
        assert "not the question's options" in str(e), e
    else:
        raise AssertionError("a parser answer with the wrong option names must fail this run")

    print("offline check passed: binary clip, prompts, 13-percentile numeric distribution, long tail, no secrets in comment settings, multiple choice lines")


if __name__ == "__main__":
    asyncio.run(main())
