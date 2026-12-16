"""Protocol spec, quote verifier, schema coercion, option distributions."""

from __future__ import annotations

import unittest

from nesyprom.llm.base import TokenLogprob
from nesyprom.llm.schema import SchemaError, coerce, extract_json_object
from nesyprom.modules.logprob import option_distribution, verbal_distribution
from nesyprom.modules.verifier import verify_quote
from nesyprom.records import Segment
from nesyprom.spec import (
    SpecError,
    load_protocol,
    protocol_from_dict,
)

from .fakes import option_logprobs, source_profile


class ProtocolSpecTests(unittest.TestCase):
    def test_loads_phq8_with_expected_shape(self) -> None:
        phq = load_protocol("phq8")
        self.assertEqual(len(phq.scored_criteria), 8)
        self.assertEqual(phq.aggregation.cutoff, 10)
        self.assertFalse(phq.criterion("phq8_safety_self_harm").scored)

    def test_phq_bands_follow_day_count_operationalisation(self) -> None:
        bands = load_protocol("phq8").criterion("phq8_3_sleep").temporal.bands  # type: ignore[union-attr]
        self.assertEqual(
            [(b.lo_days, b.hi_days) for b in bands], [(0, 1), (2, 6), (7, 11), (12, 14)]
        )

    def test_rejects_band_outside_window(self) -> None:
        raw = {
            "id": "x",
            "name": "x",
            "window_text": "w",
            "level_semantics": "frequency",
            "levels": [{"code": "0", "score": 0, "label": "a"}],
            "temporal": {
                "window_days": 14,
                "mode": "frequency_bands",
                "bands": [{"code": "0", "lo": 0, "hi": 20}],
            },
            "criteria": [
                {"id": "c", "construct": "k", "name": "n", "description": "d"}
            ],
            "aggregation": {"kind": "sum"},
        }
        with self.assertRaises(SpecError):
            protocol_from_dict(raw)

    def test_source_profiles_encode_label_semantics(self) -> None:
        self.assertEqual(source_profile("daic_woz").temporal_enforcement, "scored")
        self.assertFalse(source_profile("daic_woz_participant_only").question_context)


class VerifierTests(unittest.TestCase):
    segs = [
        Segment(
            "t1",
            "Not great, I wake up like three times a night.",
            "P",
            "how do you sleep",
        ),
        Segment("t2", "yeah", "P", "do you feel down"),
    ]

    def test_accepts_normalised_verbatim_quote(self) -> None:
        check = verify_quote("i wake up like THREE times a night", "t1", self.segs)
        self.assertTrue(check.ok)
        self.assertEqual(check.reason, "exact")
        self.assertEqual(
            check.quote, "i wake up like THREE times a night"
        )  # never edited

    def test_relocates_segment_but_keeps_quote(self) -> None:
        check = verify_quote("wake up like three times", "t2", self.segs)
        self.assertTrue(check.ok)
        self.assertEqual((check.segment_id, check.reason), ("t1", "relocated"))

    def test_rejects_paraphrase_and_interviewer_text(self) -> None:
        self.assertFalse(verify_quote("I have insomnia", "t1", self.segs).ok)
        self.assertFalse(verify_quote("how do you sleep", "t1", self.segs).ok)

    def test_elision_requires_order(self) -> None:
        self.assertTrue(
            verify_quote("not great ... three times a night", "t1", self.segs).ok
        )
        self.assertFalse(
            verify_quote("three times a night ... not great", "t1", self.segs).ok
        )

    def test_empty_quote_on_short_segment_uses_whole_segment(self) -> None:
        check = verify_quote("", "t2", self.segs)
        self.assertEqual(
            (check.ok, check.quote, check.reason), (True, "yeah", "whole_segment")
        )


class SchemaTests(unittest.TestCase):
    schema = {
        "type": "object",
        "properties": {
            "option": {"type": "integer", "enum": [0, 1, 2]},
            "flags": {"type": "array", "maxItems": 2, "items": {"type": "string"}},
        },
        "required": ["option"],
    }

    def test_coerces_string_digits_and_truncates_arrays(self) -> None:
        out = coerce({"option": "2", "flags": ["a", "b", "c"], "extra": 1}, self.schema)
        self.assertEqual(out, {"option": 2, "flags": ["a", "b"]})

    def test_rejects_out_of_enum(self) -> None:
        with self.assertRaises(SchemaError):
            coerce({"option": 5}, self.schema)

    def test_extracts_last_object_from_chatter(self) -> None:
        self.assertEqual(
            extract_json_object('sure: {"a": 1} then {"option": 1}'), {"option": 1}
        )
        self.assertEqual(extract_json_object('```json\n{"x": "}"}\n```'), {"x": "}"})


class ModuleHelperTests(unittest.TestCase):
    def test_option_distribution_from_logprobs(self) -> None:
        dist = option_distribution(option_logprobs(1, {0: 0.2, 1: 0.7, 2: 0.1}), 4)
        assert dist is not None
        self.assertAlmostEqual(dist[1], 0.7)
        self.assertIsNone(option_distribution((TokenLogprob("{}", 0.0),), 4))
        self.assertEqual(verbal_distribution(1, [1, 2], 4), {1: 0.6, 2: 0.4})


if __name__ == "__main__":
    unittest.main()
