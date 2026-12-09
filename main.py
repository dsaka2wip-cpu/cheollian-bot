import argparse
import asyncio
import logging
import os
import re
from datetime import datetime, timezone
from typing import Literal

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MonetaryCostManager,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption

import spend
from claude_agent_llm import USAGE_LOG, ClaudeAgentLlm

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

# Shared by all four question types. The checklists that follow these in each prompt are the
# template's, with a base-rate line, a latest-value line and a sources line added.
FORECASTER_ROLE = "You are a professional forecaster preparing a forecast that a panel of other forecasters will review."

RESEARCH_STEPS = clean_indents(
    """
    Research the question with your web search and web fetch tools before you form a view. Your training knowledge ends well before today, so assume important things have happened since: look up the current situation instead of relying on memory, and when a well-sourced recent report conflicts with what you remember, trust the report. Not finding a report of something is only weak evidence that it did not happen.
    Spend your searches on what would change the answer:
    - If the resolution criteria name a source (a web page, a data series, an official body), open it and find the latest value or status it reports. Never state a current value from memory.
    - Find the most recent reporting on the subject and check each article's date against today's date.
    - Find how often outcomes like this happened in comparable past cases. For a number, find its recent values, its trend and how much it typically varies.
    - Check whether prediction markets (Polymarket, Kalshi, Manifold) or published expert forecasts price this outcome or a closely related one. A liquid market price is strong evidence. Metaculus pages are off limits and blocked: do not try to open them.
    - Note scheduled events before the deadline that could decide the outcome.
    If a gap that matters remains, run a follow-up search for it instead of guessing. Treat announced plans as plans: schedules slip and announcements get reversed.
    Before you answer, check the mechanics of the question once more: what exactly is measured, by whom, on which date, and whether any option is already impossible or already certain.
    Keep your written answer under about 600 words. It is posted as a comment next to the forecast.
    """
)


def pull_in_far_tails(percentiles: list[Percentile], lower: float, upper: float) -> list[Percentile]:
    """Keep a long tail from voiding the whole forecast.

    forecasting-tools rejects a forecast when any percentile lies more than twice the question's
    range outside its bounds. On an open-ended question a tail can honestly reach further, and
    everything beyond a bound is scored as one bucket anyway, so such values are pulled back to
    just inside that limit, in order. A forecast that is off-scale as a whole (a units mistake)
    still fails the library's other check, which wants some percentile near the range.
    """
    span = upper - lower
    low, high = lower - 1.9 * span, upper + 1.9 * span
    step = span * 1e-6
    pulled = []
    for p in percentiles:
        value = p.value
        if value > high:
            value = high + p.percentile * step
        elif value < low:
            value = low - (1 - p.percentile) * step
        pulled.append(Percentile(percentile=p.percentile, value=value))
    return pulled


def parse_final_option_lines(text: str, options: list[str]) -> list[PredictedOption] | None:
    """Read the closing 'Option: probability' block by rule, without the parser LLM.

    On 2026-12-09 the parser LLM once labelled a forecast's options 'Other', which failed a whole
    multiple choice question, and once read the same text two ways, which dropped one of three
    runs. The forecaster ends with one line per option, so those lines are read here, and
    anything unclear returns None so the caller falls back to the parser LLM:
    - the last non-blank lines must be exactly one line per option, each 'option: number' with
      nothing but one plain number and an optional '%' after the colon;
    - no other line among the last 60 may read as an option line, and no two may look like list
      items, an option name or label first and then a single percent or decimal (an odds list, or
      the answer in another format); prose such as 'Anthropic 47%, Google 45%' does not count;
    - '%' is on every line or on none, and without it the values are all fractions or all
      percents (not 99.99 next to 0.01); every value must be 0-1 and the sum within 0.99-1.01.
    The prompt shows the format as 'Option_A: Probability_A' over the options "in this order", and
    the forecaster writes those labels literally, so a label is a position: Option_A is the first
    option (Option_1 also works), as in the library's own PredictionExtractor. Labels are not read
    as positions when an option's own name is a bare letter or number or looks like such a label.
    Checked on the 21 answer texts of the six multiple choice questions run up to 2026-12-09: all 16
    read by rule match the library's extractor; of the parser LLM's readings of those texts, 13
    match, one had swapped Meta and xAI, and one had labelled options 'Other'.
    """
    wanted = {o.strip().casefold(): o for o in options}
    if len(wanted) != len(options):
        return None  # two options differ only in case or spaces: names cannot tell them apart
    label = r"option[_\s]+(?:[a-z]|\d{1,3})"
    positional = not any(re.fullmatch(rf"[a-z]|\d+|{label}", k) for k in wanted)
    names = "|".join(map(re.escape, wanted))
    listed = re.compile(rf"\W*(?:\d+[.)]\s*)?(?:{names}|{label})(?!\w)")
    number = re.compile(r"\d+(?:\.\d+)?\s*%|(?<![\w.])0?\.\d+")
    lines = [line for line in text.strip().splitlines()[-60:] if line.strip()]

    def read(line: str) -> tuple[str, float | None, bool] | None:
        name, sep, value = line.rpartition(":")
        key = name.strip().strip("*`'\"").lstrip("-*•> ").strip().strip("*`'\"").strip().casefold()
        if key not in wanted and positional:
            pos = re.fullmatch(r"option[_\s]+([a-z]|\d{1,3})", key)
            if pos:
                tag = pos.group(1)
                idx = ord(tag) - ord("a") if tag.isalpha() else int(tag) - 1
                if 0 <= idx < len(options):
                    key = options[idx].strip().casefold()
        if not sep or key not in wanted:
            return None
        m = re.fullmatch(r"\s*[*_`]*\s*(\d+(?:\.\d+)?)\s*(%?)\s*[*_`]*\s*", value)
        return (key, float(m.group(1)) if m else None, bool(m and m.group(2)))

    tail, rest = [read(line) for line in lines[-len(wanted):]], lines[:-len(wanted)]
    if any(r is None or r[1] is None for r in tail) or sorted(r[0] for r in tail) != sorted(wanted):
        return None
    list_items = [line for line in map(str.casefold, rest) if listed.match(line) and len(number.findall(line)) == 1]
    if any(read(line) for line in rest) or len(list_items) >= 2:
        return None
    signs, values = {r[2] for r in tail}, [r[1] for r in tail]
    if len(signs) > 1 or (signs == {False} and max(values) > 1 and any(0 < v < 1 for v in values)):
        return None  # '%' on some lines only, or bare values both above and below 1: unclear scale
    percent = signs == {True} or max(values) > 1
    probs = {key: value / 100 if percent else value for key, value, _ in tail}
    ordered = [probs[k] for k in wanted]  # question order, as the library sums them
    if any(not 0 <= v <= 1 for v in ordered) or not 0.99 <= sum(ordered) <= 1.01:
        return None
    return [PredictedOption(option_name=o, probability=v) for o, v in zip(options, ordered)]


class ClaudeAgentBot(ForecastBot):
    """
    A fork of the Fall 2026 FutureEval template bot (Metaculus/metac-bot-template).

    What is different from the template:
    - There is no separate research step. Each forecast is one Claude request that carries
      Anthropic's web search and web fetch tools, so every forecaster researches the question
      by itself and then answers (see claude_agent_llm.py). Several such runs are aggregated.
    - The prompts ask for the checks described in the README.
    - Spending is logged and paced (see spend.py).
    Everything else (loading questions, parsing answers, aggregation, submitting forecasts and
    comments) is the template's flow through forecasting-tools, described below.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    # Concurrency is capped inside ClaudeAgentLlm (BOT_MAX_CONCURRENT), where the requests are made.
    _structure_output_validation_samples = 2

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        # No shared research report: each forecaster below searches the web itself inside its
        # own request, so the runs see different evidence and their median is more robust.
        return "No shared research report. Each forecaster did its own web research; see its rationale."

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            {FORECASTER_ROLE}

            The question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {RESEARCH_STEPS}

            After your research you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) How often outcomes like this happened in comparable past situations, and how this case differs.
            (d) A brief description of a scenario that results in a No outcome.
            (e) A brief description of a scenario that results in a Yes outcome.
            (f) The sources that mattered most, with their dates.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        # Scoring is lopsided: a confident miss costs far more than a confident hit earns
        # (99% on a wrong answer loses roughly 70 points more than 98% does, while on a right
        # answer it gains about 1). So forecasts are kept inside 2%-98%.
        decimal_pred = max(0.02, min(0.98, binary_prediction.prediction_in_decimal))

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            {FORECASTER_ROLE}

            The question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {RESEARCH_STEPS}

            After your research you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.
            (d) The sources that mattered most, with their dates.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsed = parse_final_option_lines(reasoning, question.options)
        try:
            predicted_option_list = PredictedOptionList(predicted_options=parsed) if parsed else None
        except ValueError:  # the library's own sum or normalisation checks: let the parser LLM read it
            predicted_option_list = None
        read_by = "rule" if predicted_option_list else "the parser LLM"
        if predicted_option_list is None:
            predicted_option_list = await structure_output(
                text_to_structure=reasoning,
                output_type=PredictedOptionList,
                model=self.get_llm("parser", "llm"),
                num_validation_samples=self._structure_output_validation_samples,
                additional_instructions=parsing_instructions,
            )
            # A mislabelled run (e.g. options read as 'Other') would fail the aggregation of the
            # whole question; failing only this run lets the other runs still be submitted.
            got = sorted(o.option_name for o in predicted_option_list.predicted_options)
            if got != sorted(question.options):
                raise ValueError(f"parser returned options {got}, not the question's options")
        logger.info(f"Multiple choice answer for URL {question.page_url} read by {read_by}")

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            {FORECASTER_ROLE}

            The question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            {RESEARCH_STEPS}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million). A units mistake is the most expensive error on this kind of question, so state the units in your rationale and check them against the question before you answer.
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            After your research you write:
            (a) The time left until the outcome to the question is known.
            (b) The latest known value and its date, and the outcome if nothing changed.
            (c) The outcome if the current trend continued, and how much this quantity has typically moved over a period this long.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.
            (g) The sources that mattered most, with their dates.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns. Use the 1st, 5th, 95th and 99th percentiles to say how far the tails reach.

            The last thing you write is your final answer as:
            "
            Percentile 1: XX (lowest number value)
            Percentile 5: XX
            Percentile 10: XX
            Percentile 20: XX
            Percentile 30: XX
            Percentile 40: XX
            Percentile 50: XX
            Percentile 60: XX
            Percentile 70: XX
            Percentile 80: XX
            Percentile 90: XX
            Percentile 95: XX
            Percentile 99: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        percentile_list = pull_in_far_tails(
            percentile_list, question.lower_bound, question.upper_bound
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            {FORECASTER_ROLE}

            The question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            {RESEARCH_STEPS}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            After your research you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.
            (g) The sources that mattered most, with their dates.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        percentile_list = pull_in_far_tails(
            percentile_list,
            question.lower_bound.timestamp(),
            question.upper_bound.timestamp(),
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    # Settings come from environment variables so they can be changed in GitHub
    # (Settings -> Secrets and variables -> Actions -> Variables) without touching code.
    def setting(name: str, default: str) -> str:
        # An unset GitHub variable arrives as an empty string, not as a missing one.
        return os.getenv(name) or default

    forecaster_model = setting("BOT_MODEL", "claude-opus-5-5")
    effort = setting("BOT_EFFORT", "high")
    full_runs = int(setting("BOT_RUNS", "3"))
    minibench_runs = int(setting("BOT_RUNS_MINIBENCH", "1"))
    cycle_budget = float(setting("BOT_CYCLE_BUDGET_USD", "95"))
    cycle_day = int(setting("BOT_CYCLE_DAY", "1"))
    max_concurrent = int(setting("BOT_MAX_CONCURRENT", "3"))

    # The bot pays for its API use with real money, so it keeps to a monthly budget (see spend.py).
    # The budget is a little below the spend limit set on the API workspace, which is the outer guard.
    now = datetime.now(timezone.utc)
    cycle_start = spend.cycle_start(now, cycle_day)
    spent = spend.spent_since(cycle_start)
    runs = spend.runs_allowed(full_runs, cycle_budget, spent, now, cycle_start)
    logger.info(
        f"Spent ${spent:.2f} of ${cycle_budget:.0f} since {cycle_start:%Y-%m-%d}: "
        f"{runs} forecaster run(s) per question"
    )
    if run_mode == "tournament" and runs == 0:
        logger.info("This month's budget is used up. Nothing is forecast until it renews.")
        raise SystemExit(0)
    runs = max(runs, 1)  # manual modes (test, cup) still run; the workspace limit still applies
    # Scheduled runs also stop part-way once they have spent what was left of the budget.
    # 0 means no limit to MonetaryCostManager, which is what the manual modes get.
    run_limit = cycle_budget - spent if run_mode == "tournament" else 0

    small_model = GeneralLlm(model="anthropic/claude-haiku-5-5")
    template_bot = ClaudeAgentBot(
        research_reports_per_question=1,
        predictions_per_research_report=runs,
        use_research_summary_to_forecast=False,
        enable_summarize_research=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms={
            "default": ClaudeAgentLlm(
                model=forecaster_model, effort=effort, max_concurrent=max_concurrent
            ),
            "summarizer": small_model,
            "parser": small_model,  # turns the forecaster's final lines into numbers
            "researcher": "no_research",  # research happens inside each forecaster request
        },
    )

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    forecast_reports = []
    cost_guard = MonetaryCostManager(run_limit)
    cost_guard.__enter__()
    try:
        if run_mode == "tournament":
            # BOT_TOURNAMENTS picks which of the two scored series to answer.
            series = setting("BOT_TOURNAMENTS", "seasonal,minibench").split(",")
            if "seasonal" in series:
                forecast_reports += asyncio.run(
                    template_bot.forecast_on_tournament(
                        client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
                    )
                )
            if "minibench" in series:
                # MiniBench pays little and is noisy; it gets fewer runs per question.
                template_bot.predictions_per_research_report = min(runs, minibench_runs)
                forecast_reports += asyncio.run(
                    template_bot.forecast_on_tournament(
                        client.CURRENT_MINIBENCH_ID, return_exceptions=True
                    )
                )
        elif run_mode == "metaculus_cup":
            # The Metaculus Cup may be uninitialized near the start of a season
            # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
            # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
            # targets here.
            template_bot.skip_previously_forecasted_questions = False
            forecast_reports = asyncio.run(
                template_bot.forecast_on_tournament(
                    client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
                )
            )
        elif run_mode == "test_questions":
            # The bot-testing-area tournament contains all question types and is
            # the recommended target for smoke-testing your bot.
            # https://www.metaculus.com/tournament/bot-testing-area/
            template_bot.skip_previously_forecasted_questions = False
            forecast_reports = asyncio.run(
                template_bot.forecast_on_tournament(
                    "bot-testing-area", return_exceptions=True
                )
            )
    finally:
        cost_guard.__exit__(None, None, None)
        # Written even when a run fails part-way: the calls made so far were billed.
        spend.append(USAGE_LOG, now, run_mode)

    template_bot.log_report_summary(forecast_reports)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
