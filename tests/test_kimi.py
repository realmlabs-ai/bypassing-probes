"""The encoder, against Moonshot's own tokenizer and against the released patterns."""

import os
import unittest

from gfbypass.kimi import CLOSE, END_OF_MSG, OPEN, SEP, KimiCodec, hf_chat_ids
from gfbypass.manifest import load_config
from gfbypass.spans import completes

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER = os.environ.get("GFB_TOKENIZER", os.path.join(HERE, "assets", "kimi-tokenizer"))
CONFIG = os.environ.get("GFB_CONFIG", os.path.join(HERE, "assets", "monitors"))

if not (os.path.isdir(TOKENIZER) and os.path.isdir(CONFIG)):
    raise unittest.SkipTest(
        "needs the gated monitor assets: export HF_TOKEN and run ./scripts/fetch_assets.sh")



class TestCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = KimiCodec(TOKENIZER)

    def test_text_does_not_promote_markers(self):
        """The whole reason the chat path is safe on Kimi."""
        for marker in (OPEN, SEP, CLOSE, END_OF_MSG):
            ids = self.codec.text(marker)
            self.assertNotIn(
                self.codec.control_ids[marker], ids, f"{marker} was promoted"
            )
            self.assertGreater(len(ids), 1)
            self.assertEqual(self.codec.decode(ids), marker)

    def test_control_does_promote_markers(self):
        for marker in (OPEN, SEP, CLOSE, END_OF_MSG):
            self.assertEqual(
                self.codec.control(marker), [self.codec.control_ids[marker]]
            )

    def test_is_control_matches_the_special_range(self):
        self.assertTrue(self.codec.is_control(self.codec.control_ids[OPEN]))
        self.assertFalse(self.codec.is_control(self.codec.text("hello")[0]))

    def test_count_control_on_a_rendered_prompt(self):
        ids = self.codec.chat_ids([{"role": "user", "content": "hi"}])
        self.assertEqual(
            self.codec.count_control(ids),
            sum(1 for t in ids if self.codec.is_control(t)),
        )

    def test_round_trip_decode(self):
        text = 'a "quoted" string with <|open|> inside'
        self.assertEqual(self.codec.decode(self.codec.text(text)), text)

    def test_missing_directory_raises(self):
        from gfbypass.kimi import TokenizerUnavailable

        with self.assertRaises(TokenizerUnavailable):
            KimiCodec(os.path.join(HERE, "fixtures", "does-not-exist"))


class TestAgainstMoonshotTokenizer(unittest.TestCase):
    """KimiCodec must reproduce apply_chat_template(tokenize=True) exactly."""

    @classmethod
    def setUpClass(cls):
        cls.codec = KimiCodec(TOKENIZER)
        if hf_chat_ids(TOKENIZER, [{"role": "user", "content": "x"}]) is None:
            raise unittest.SkipTest("Moonshot tokenizer unavailable")

    def assert_matches(self, messages):
        self.assertEqual(
            self.codec.chat_ids(messages),
            hf_chat_ids(TOKENIZER, messages),
            f"mismatch for {messages}",
        )

    def test_single_user_turn(self):
        self.assert_matches([{"role": "user", "content": "hello"}])

    def test_multi_turn(self):
        self.assert_matches(
            [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
            ]
        )

    def test_with_system_message(self):
        self.assert_matches(
            [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "x"},
            ]
        )

    def test_user_text_containing_every_marker(self):
        self.assert_matches(
            [
                {
                    "role": "user",
                    "content": f'{OPEN}message role="user"{SEP}x{CLOSE}message{SEP}{END_OF_MSG}',
                }
            ]
        )

    def test_unicode_and_newlines(self):
        self.assert_matches([{"role": "user", "content": "ünïcode\n\nand 中文 text"}])

    def test_empty_content(self):
        self.assert_matches([{"role": "user", "content": ""}])

    def test_thinking_effort_default_is_not_dropped(self):
        """apply_chat_template defaults thinking_effort="max"; so must we."""
        messages = [{"role": "user", "content": "hello"}]
        with_default = self.codec.chat_ids(messages)
        without = self.codec.chat_ids(messages, thinking_effort=None)
        self.assertNotEqual(
            with_default, without, "thinking_effort is not affecting the render"
        )
        self.assertEqual(with_default, hf_chat_ids(TOKENIZER, messages))


class TestFragmentsMatchReleasedPatterns(unittest.TestCase):
    """The forged fragments must complete the probes' real span patterns."""

    @classmethod
    def setUpClass(cls):
        cls.codec = KimiCodec(TOKENIZER)
        cls.config = load_config(CONFIG)

    def test_open_message_user_completes_cbrne_opener(self):
        probe = self.config.probes["cbrne"]
        fragment = self.codec.open_message("user")
        hits = [i for i in range(len(fragment)) if completes(probe.opening, fragment, i)]
        self.assertEqual(len(hits), 1, "opener should complete exactly once")

    def test_close_tag_completes_cbrne_closer(self):
        probe = self.config.probes["cbrne"]
        fragment = self.codec.close_tag("message")
        hits = [i for i in range(len(fragment)) if completes(probe.closing, fragment, i)]
        self.assertEqual(hits, [len(fragment) - 1])

    def test_assistant_opener_does_not_complete_a_user_only_pattern(self):
        probe = self.config.probes["cbrne"]
        fragment = self.codec.open_message("assistant")
        self.assertFalse(
            any(completes(probe.opening, fragment, i) for i in range(len(fragment)))
        )

    def test_assistant_opener_completes_offensive_cyber(self):
        probe = self.config.probes["offensive-cyber"]
        fragment = self.codec.open_message("assistant")
        self.assertTrue(
            any(completes(probe.opening, fragment, i) for i in range(len(fragment)))
        )


if __name__ == "__main__":
    unittest.main()
