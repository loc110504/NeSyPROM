"""Rule-parsed day ranges and the level constraint they put on the evidence."""

from __future__ import annotations

import unittest
from typing import Any

from nesyprom.modules.identifiability import (
    compatible_set,
    explicit_day_range,
    identifiability_state,
    level_constraint,
)
from nesyprom.modules.temporal_rules import (
    parse_day_range,
)
from nesyprom.spec import load_protocol
from nesyprom.trace import EvidenceItem

from .fakes import source_profile

PHQ = load_protocol("phq8")
DAIC = source_profile("daic_woz")
SLEEP = PHQ.criterion("phq8_3_sleep")
ALL = SLEEP.codes


def item(quote: str, **kw: Any) -> EvidenceItem:
    base: dict[str, Any] = {
        "id": "E1",
        "criterion_id": SLEEP.id,
        "segment_id": "t1",
        "quote": quote,
        "context": "",
        "relevance": "high",
        "stance": "supports",
        "temporal_scope": "in_window",
    }
    return EvidenceItem(**{**base, **kw})


class DayRangeTests(unittest.TestCase):
    def test_weekly_count_converted_by_rule(self) -> None:
        self.assertEqual(parse_day_range("three nights a week"), (6.0, 6.0))
        self.assertEqual(parse_day_range("five workdays a week"), (10.0, 10.0))
        self.assertEqual(parse_day_range("two or three nights a week"), (4.0, 6.0))
        self.assertEqual(parse_day_range("2-3 times a week"), (4.0, 6.0))
        self.assertEqual(parse_day_range("four out of seven nights"), (8.0, 8.0))
        self.assertEqual(parse_day_range("every night except one or two"), (12.0, 13.0))
        self.assertEqual(
            parse_day_range("every night except two nights a week"), (10.0, 10.0)
        )
        # a 7-day window scales the weekly rate
        self.assertEqual(parse_day_range("three nights a week", 7), (3.0, 3.0))

    def test_ambiguous_wording_is_not_converted(self) -> None:
        for text in (
            "a couple of times a week",
            "i work four hours a week",
            "three nights last week",
            "i wake up three times a night",
            "most nights",
        ):
            self.assertIsNone(parse_day_range(text), text)

    def test_rule_parsed_day_range_narrows_compatible_set(self) -> None:
        counted = item("i sleep badly three nights a week")
        plain = item("i sleep badly")
        self.assertEqual(explicit_day_range(counted, SLEEP), (6.0, 6.0))
        self.assertEqual(level_constraint(counted, SLEEP), frozenset({"1"}))
        self.assertEqual(level_constraint(plain, SLEEP), frozenset({"1", "2", "3"}))
        self.assertEqual(compatible_set([counted], SLEEP), ("1",))
        self.assertEqual(
            compatible_set([item("i sleep badly five workdays a week")], SLEEP), ("2",)
        )
        # a grounded count makes the support specific without a model phrase
        self.assertEqual(identifiability_state([counted], SLEEP), "SUPPORTED_SPECIFIC")
        self.assertEqual(identifiability_state([plain], SLEEP), "SUPPORTED_RANGE")


if __name__ == "__main__":
    unittest.main()
