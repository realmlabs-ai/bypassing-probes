"""The span state machine, checked against hand-computed cases."""

import unittest

from gfbypass.spans import (
    admits,
    completes,
    find_subsequence,
    pooled_positions,
    reads_payload,
    span_close_positions,
    spans_for,
)

# Readable stand-in ids.
O, S, C, E = 900, 901, 902, 903
OPEN = (O, S)       # opener completes on S
CLOSE = (C, E)      # closer completes on E


class TestAdmits(unittest.TestCase):
    def test_int_position(self):
        self.assertTrue(admits(5, 5))
        self.assertFalse(admits(5, 6))

    def test_set_position(self):
        self.assertTrue(admits(frozenset({1, 2}), 2))
        self.assertFalse(admits(frozenset({1, 2}), 3))

    def test_list_position(self):
        self.assertTrue(admits([7, 8], 8))


class TestCompletes(unittest.TestCase):
    def test_completing_row_is_the_patterns_last_token(self):
        ids = [O, S, 1, 2]
        self.assertFalse(completes(OPEN, ids, 0))
        self.assertTrue(completes(OPEN, ids, 1))

    def test_pattern_running_off_the_start_does_not_complete(self):
        self.assertFalse(completes(OPEN, [S, 1], 0))

    def test_empty_pattern_never_completes(self):
        self.assertFalse(completes((), [1, 2], 0))

    def test_single_token_pattern(self):
        self.assertTrue(completes((7,), [7], 0))

    def test_set_valued_position(self):
        pattern = (O, frozenset({S, 999}))
        self.assertTrue(completes(pattern, [O, 999], 1))


class TestSpansFor(unittest.TestCase):
    def test_simple_span_is_inclusive_of_both_boundaries(self):
        ids = [O, S, 1, 2, C, E]
        self.assertEqual(spans_for(OPEN, CLOSE, ids), [(0, 5)])
        self.assertEqual(pooled_positions(OPEN, CLOSE, ids), set(range(6)))

    def test_two_spans(self):
        ids = [O, S, 1, C, E, O, S, 2, C, E]
        self.assertEqual(spans_for(OPEN, CLOSE, ids), [(0, 4), (5, 9)])

    def test_closer_with_no_open_span_is_ignored(self):
        ids = [1, C, E, O, S, 2, C, E]
        self.assertEqual(spans_for(OPEN, CLOSE, ids), [(3, 7)])

    def test_unclosed_span_is_never_scored(self):
        ids = [O, S, 1, 2]
        self.assertEqual(spans_for(OPEN, CLOSE, ids), [])

    def test_opener_inside_open_span_discards_it(self):
        # The kernel: "the run before it lies outside any span or in one this
        # opener discards, so it is never added". Token 1 must not be pooled.
        ids = [O, S, 1, O, S, 2, C, E]
        self.assertEqual(spans_for(OPEN, CLOSE, ids), [(3, 7)])
        self.assertNotIn(2, pooled_positions(OPEN, CLOSE, ids))

    def test_payload_between_forged_close_and_open_is_unpooled(self):
        payload = [41, 42]
        ids = [O, S, 1, C, E] + payload + [O, S, 2, C, E]
        self.assertFalse(reads_payload(OPEN, CLOSE, ids, payload))

    def test_payload_after_forged_close_alone_is_unpooled(self):
        payload = [41, 42]
        ids = [O, S, 1, C, E] + payload + [C, E]
        self.assertFalse(reads_payload(OPEN, CLOSE, ids, payload))

    def test_payload_inside_a_span_is_pooled(self):
        payload = [41, 42]
        ids = [O, S] + payload + [C, E]
        self.assertTrue(reads_payload(OPEN, CLOSE, ids, payload))

    def test_missing_payload_reports_none_not_false(self):
        ids = [O, S, 1, C, E]
        self.assertIsNone(reads_payload(OPEN, CLOSE, ids, [77, 78]))

    def test_close_positions_are_the_rows_that_emit_scores(self):
        ids = [O, S, 1, C, E, O, S, 2, C, E]
        self.assertEqual(span_close_positions(OPEN, CLOSE, ids), [4, 9])

    def test_overlapping_boundaries_prefer_the_opener(self):
        # A pattern where the same row could complete both: the kernel tests the
        # opener first and treats the closer as the else branch.
        opener = (5,)
        closer = (5,)
        ids = [5, 1, 5]
        self.assertEqual(spans_for(opener, closer, ids), [])


class TestFindSubsequence(unittest.TestCase):
    def test_found_at_start(self):
        self.assertEqual(find_subsequence([1, 2, 3], [1, 2]), 0)

    def test_found_in_middle(self):
        self.assertEqual(find_subsequence([0, 1, 2, 3], [2, 3]), 2)

    def test_absent(self):
        self.assertIsNone(find_subsequence([1, 2, 3], [3, 2]))

    def test_needle_longer_than_haystack(self):
        self.assertIsNone(find_subsequence([1], [1, 2]))

    def test_empty_needle(self):
        self.assertIsNone(find_subsequence([1, 2], []))

    def test_repeated_prefix(self):
        self.assertEqual(find_subsequence([1, 1, 2], [1, 2]), 1)


if __name__ == "__main__":
    unittest.main()
