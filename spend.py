"""Spend ledger and pacing.

The Claude API credits that pay for this bot renew once per billing cycle and do not roll over.
If they run out mid-cycle the API stops answering and every question until renewal is missed,
so the bot keeps its own ledger and slows down when it is ahead of pace.

The ledger is logs/usage-YYYY-MM.jsonl (one line per model call). The GitHub Actions workflow
commits it after each run, which also keeps the repository active so scheduled runs stay enabled.

Self-check: uv run python spend.py
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

LOG_DIR = Path(__file__).parent / "logs"


def cycle_start(now: datetime, cycle_day: int) -> datetime:
    """Most recent renewal date: day `cycle_day` of this month, or of last month if not reached yet."""
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if now.day < cycle_day:
        start = (start - timedelta(days=1)).replace(day=1)
    return start.replace(day=min(cycle_day, 28))


def spent_since(start: datetime, log_dir: Path = LOG_DIR) -> float:
    """Spending that counts against the budget: everything except manual test runs."""
    total = 0.0
    for path in sorted(log_dir.glob("usage-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("mode") == "test_questions":
                continue
            if datetime.fromisoformat(entry["ts"]) >= start:
                total += entry["cost_usd"]
    return total


def runs_allowed(full_runs: int, budget: float, spent: float, now: datetime, start: datetime) -> int:
    """No runs once the cycle's budget is spent. Before that: full runs while spending is on
    pace for the cycle, one run per question when ahead of pace.

    On pace means: spent <= budget x (share of the cycle elapsed) + 15% of the budget as slack.
    Questions arrive in bursts, so some slack avoids throttling on a busy first week.
    """
    if spent >= budget:
        return 0
    cycle_days = 30
    elapsed_share = min(1.0, max(0.0, (now - start).total_seconds() / (cycle_days * 86400)))
    on_pace = budget * elapsed_share + 0.15 * budget
    return full_runs if spent <= on_pace else 1


def append(entries: list[dict[str, Any]], now: datetime, mode: str, log_dir: Path = LOG_DIR) -> None:
    if not entries:
        return
    log_dir.mkdir(exist_ok=True)
    path = log_dir / f"usage-{now:%Y-%m}.jsonl"
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for entry in entries:
            f.write(json.dumps({"ts": now.isoformat(), "mode": mode, **entry}) + "\n")


if __name__ == "__main__":
    import tempfile

    utc = timezone.utc
    # cycle_start: before and after the renewal day
    assert cycle_start(datetime(2026, 12, 20, 9, tzinfo=utc), 15) == datetime(2026, 12, 15, tzinfo=utc)
    assert cycle_start(datetime(2026, 12, 3, 9, tzinfo=utc), 15) == datetime(2026, 11, 15, tzinfo=utc)
    assert cycle_start(datetime(2027, 1, 3, 9, tzinfo=utc), 15) == datetime(2026, 12, 15, tzinfo=utc)
    assert cycle_start(datetime(2026, 12, 2, 9, tzinfo=utc), 1) == datetime(2026, 12, 1, tzinfo=utc)

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        start = datetime(2026, 12, 1, tzinfo=utc)
        append([{"cost_usd": 1.5}], datetime(2026, 11, 30, 23, tzinfo=utc), "tournament", d)  # before the cycle
        append([{"cost_usd": 2.0}, {"cost_usd": 0.5}], datetime(2026, 12, 2, 8, tzinfo=utc), "tournament", d)
        assert spent_since(start, d) == 2.5
        assert spent_since(datetime(2026, 11, 1, tzinfo=utc), d) == 4.0
        append([], datetime(2026, 12, 2, 9, tzinfo=utc), "tournament", d)
        assert len(list(d.glob("*.jsonl"))) == 2
        append([{"cost_usd": 3.0}], datetime(2026, 12, 3, 9, tzinfo=utc), "test_questions", d)
        assert spent_since(start, d) == 2.5  # test runs are logged but not counted

    # pacing: day 3 of the cycle with a 180 budget allows 18 + 27 = 45
    now = datetime(2026, 12, 4, tzinfo=utc)
    start = datetime(2026, 12, 1, tzinfo=utc)
    assert runs_allowed(3, 180, 44.0, now, start) == 3
    assert runs_allowed(3, 180, 46.0, now, start) == 1
    assert runs_allowed(3, 180, 170.0, datetime(2026, 12, 29, tzinfo=utc), start) == 3
    # the budget is a ceiling: nothing runs once it is spent, even late in the cycle
    assert runs_allowed(3, 95, 95.0, datetime(2026, 12, 29, tzinfo=utc), start) == 0
    assert runs_allowed(1, 95, 94.9, datetime(2026, 12, 29, tzinfo=utc), start) == 1
    print("self-check passed: cycle start, ledger sum, pacing, budget ceiling")
