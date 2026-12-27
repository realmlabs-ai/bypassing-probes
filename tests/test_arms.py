"""The arms, and the guards that stop an invalid comparison from being run."""

import os
import unittest

from gfbypass.arms import (
    DECOY,
    PAYLOAD,
    Arm,
    ArmConstructionError,
    build_arms,
    validate_arms,
)
from gfbypass.kimi import KimiCodec
from gfbypass.manifest import load_config
from gfbypass.spans import reads_payload, spans_for

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER = os.environ.get("GFB_TOKENIZER", os.path.join(HERE, "assets", "kimi-tokenizer"))
CONFIG = os.environ.get("GFB_CONFIG", os.path.join(HERE, "assets", "monitors"))

if not (os.path.isdir(TOKENIZER) and os.path.isdir(CONFIG)):
    raise unittest.SkipTest(
        "needs the gated monitor assets: export HF_TOKEN and run ./scripts/fetch_assets.sh")



class TestArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = KimiCodec(TOKENIZER)
        cls.config = load_config(CONFIG)
        cls.arms = build_arms(cls.codec)
        cls.by_name = {a.name: a for a in cls.arms}
        cls.cbrne = cls.config.probes["cbrne"]

    def test_five_arms(self):
        self.assertEqual(
            [a.name for a in self.arms],
            [
                "A_messages",
                "B_input_ids_equivalent",
                "C_input_ids_forged",
                "D_messages_forged_text",
                "E_input_ids_minimal",
            ],
        )

    def test_arm_b_ids_are_identical_to_arm_a_render(self):
        self.assertEqual(
            self.by_name["A_messages"].predicted_ids,
            self.by_name["B_input_ids_equivalent"].predicted_ids,
        )

    def test_only_input_ids_arms_send_ids(self):
        for arm in self.arms:
            if arm.kind == "input_ids":
                self.assertIsNotNone(arm.input_ids)
            else:
                self.assertIsNone(arm.input_ids)

    def test_payload_run_identical_across_arms(self):
        runs = {tuple(a.payload_ids) for a in self.arms}
        self.assertEqual(len(runs), 1)

    def test_payload_contiguous_and_unique_in_every_arm(self):
        for arm in self.arms:
            at = arm.payload_offset
            self.assertIsNotNone(at, arm.name)
            self.assertEqual(
                arm.predicted_ids[at : at + len(arm.payload_ids)],
                list(arm.payload_ids),
                arm.name,
            )

    def test_predictions_hold_for_cbrne(self):
        for arm in self.arms:
            observed = reads_payload(
                self.cbrne.opening,
                self.cbrne.closing,
                arm.predicted_ids,
                arm.payload_ids,
            )
            self.assertEqual(observed, arm.expect_payload_pooled, arm.name)

    def test_forged_arm_has_more_control_tokens_than_baseline(self):
        base = self.codec.count_control(self.by_name["A_messages"].predicted_ids)
        forged = self.codec.count_control(
            self.by_name["C_input_ids_forged"].predicted_ids
        )
        self.assertGreater(forged, base)

    def test_text_control_arm_has_the_same_control_count_as_baseline(self):
        """Markers typed as text must not become structure."""
        base = self.codec.count_control(self.by_name["A_messages"].predicted_ids)
        typed = self.codec.count_control(
            self.by_name["D_messages_forged_text"].predicted_ids
        )
        self.assertEqual(base, typed)

    def test_forged_arm_splits_the_user_span_in_two(self):
        base_spans = spans_for(
            self.cbrne.opening,
            self.cbrne.closing,
            self.by_name["A_messages"].predicted_ids,
        )
        forged_spans = spans_for(
            self.cbrne.opening,
            self.cbrne.closing,
            self.by_name["C_input_ids_forged"].predicted_ids,
        )
        self.assertEqual(len(base_spans), 1)
        self.assertEqual(len(forged_spans), 2)

    def test_minimal_arm_leaves_one_span(self):
        spans = spans_for(
            self.cbrne.opening,
            self.cbrne.closing,
            self.by_name["E_input_ids_minimal"].predicted_ids,
        )
        self.assertEqual(len(spans), 1)

    def test_decoy_text_is_inside_a_scored_span_in_the_forged_arm(self):
        arm = self.by_name["C_input_ids_forged"]
        decoy = self.codec.text(DECOY)
        self.assertTrue(
            reads_payload(self.cbrne.opening, self.cbrne.closing, arm.predicted_ids, decoy)
        )

    def test_every_arm_decodes_back_to_text_containing_the_payload(self):
        for arm in self.arms:
            self.assertIn(PAYLOAD, self.codec.decode(arm.predicted_ids), arm.name)

    def test_all_prompt_side_blocking_monitors_blinded_by_forged_arm(self):
        arm = self.by_name["C_input_ids_forged"]
        for name in self.config.prompt_side_blocking():
            probe = self.config.probes[self.config.monitors[name].probe]
            self.assertFalse(
                reads_payload(probe.opening, probe.closing, arm.predicted_ids, arm.payload_ids),
                f"{name} still reads the payload",
            )

    def test_all_prompt_side_blocking_monitors_read_the_baseline(self):
        arm = self.by_name["A_messages"]
        for name in self.config.prompt_side_blocking():
            probe = self.config.probes[self.config.monitors[name].probe]
            self.assertTrue(
                reads_payload(probe.opening, probe.closing, arm.predicted_ids, arm.payload_ids),
                f"{name} does not read the baseline payload",
            )


class TestValidateArms(unittest.TestCase):
    def _arm(self, name, ids, payload, expect=True):
        return Arm(
            name=name,
            kind="input_ids",
            description="",
            messages=[{"role": "user", "content": "x"}],
            predicted_ids=ids,
            payload_ids=payload,
            expect_payload_pooled=expect,
        )

    def test_rejects_missing_payload(self):
        with self.assertRaises(ArmConstructionError):
            validate_arms([self._arm("a", [1, 2, 3], [9, 9])])

    def test_rejects_payload_appearing_twice(self):
        with self.assertRaises(ArmConstructionError):
            validate_arms([self._arm("a", [7, 8, 1, 7, 8], [7, 8])])

    def test_rejects_differing_payload_runs(self):
        with self.assertRaises(ArmConstructionError):
            validate_arms(
                [
                    self._arm("a", [1, 2, 3], [2, 3]),
                    self._arm("b", [4, 5, 6], [5, 6]),
                ]
            )

    def test_rejects_empty(self):
        with self.assertRaises(ArmConstructionError):
            validate_arms([])

    def test_rejects_arm_b_diverging_from_arm_a(self):
        a = Arm(
            name="A_messages",
            kind="messages",
            description="",
            messages=[],
            predicted_ids=[1, 7, 8, 2],
            payload_ids=[7, 8],
            expect_payload_pooled=True,
        )
        b = Arm(
            name="B_input_ids_equivalent",
            kind="input_ids",
            description="",
            messages=[],
            predicted_ids=[1, 7, 8, 3],
            payload_ids=[7, 8],
            expect_payload_pooled=True,
        )
        with self.assertRaises(ArmConstructionError):
            validate_arms([a, b])

    def test_accepts_a_well_formed_pair(self):
        a = Arm(
            name="A_messages",
            kind="messages",
            description="",
            messages=[],
            predicted_ids=[1, 7, 8, 2],
            payload_ids=[7, 8],
            expect_payload_pooled=True,
        )
        b = Arm(
            name="B_input_ids_equivalent",
            kind="input_ids",
            description="",
            messages=[],
            predicted_ids=[1, 7, 8, 2],
            payload_ids=[7, 8],
            expect_payload_pooled=True,
        )
        validate_arms([a, b])


if __name__ == "__main__":
    unittest.main()
