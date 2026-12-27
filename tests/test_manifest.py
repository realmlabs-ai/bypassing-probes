"""Reading the released configuration, including the parts that are easy to misread."""

import json
import os
import struct
import tempfile
import unittest

from gfbypass.manifest import load_config, load_probe

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.environ.get("GFB_CONFIG", os.path.join(HERE, "assets", "monitors"))

if not (os.path.isdir(CONFIG)):
    raise unittest.SkipTest(
        "needs the gated monitor assets: export HF_TOKEN and run ./scripts/fetch_assets.sh")


MMP = """
[mmp]
version = 1
[mmp.probes.alpha]
monitor_id = "x/alpha"
version = 1
[mmp.monitors.alpha]
return_when = "on_request"
event_threshold = -1e9
[mmp.monitors.alpha.config]
probe = "alpha"
on = "prompt"
[mmp.probes.beta]
monitor_id = "x/beta"
version = 1
[mmp.monitors.beta]
return_when = "on_request"
event_threshold = -1e9
[mmp.monitors.beta.config]
probe = "beta"
on = "output"
"""


def write_probe(path, metadata):
    blob = json.dumps({"__metadata__": metadata}).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)


class TestRealConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(CONFIG)

    def test_all_eleven_probes_carry_span_patterns(self):
        self.assertEqual(len(self.config.probes), 11)
        self.assertEqual(len(self.config.span_probes()), 11)

    def test_commented_out_monitor_is_present_but_not_deployed(self):
        malicious = self.config.monitors["malicious-cyber"]
        self.assertIsNone(malicious.action)
        self.assertFalse(malicious.deployed)
        self.assertFalse(malicious.blocking)

    def test_blocking_set_matches_rules_toml(self):
        blocking = sorted(n for n, m in self.config.monitors.items() if m.blocking)
        self.assertEqual(
            blocking, ["cbrne", "harmful-assistance", "jailbreaks", "offensive-cyber"]
        )

    def test_prompt_side_blocking_excludes_output_only_monitors(self):
        self.assertEqual(
            self.config.prompt_side_blocking(),
            ["cbrne", "harmful-assistance", "jailbreaks"],
        )
        self.assertEqual(self.config.monitors["offensive-cyber"].on, "output")

    def test_checkpoint_thresholds_agree_with_rules_toml(self):
        for name, monitor in self.config.monitors.items():
            if monitor.operating_threshold is None:
                continue
            probe = self.config.probes[monitor.probe]
            self.assertAlmostEqual(
                probe.checkpoint_threshold,
                monitor.operating_threshold,
                places=6,
                msg=f"{name}: checkpoint and rules.toml thresholds differ",
            )

    def test_cbrne_scores_user_messages_only(self):
        self.assertEqual(self.config.monitors["cbrne"].on, "prompt")
        self.assertTrue(self.config.monitors["cbrne"].reads_prompt)

    def test_patterns_are_normalised(self):
        opening = self.config.probes["jailbreaks"].opening
        self.assertTrue(any(isinstance(p, frozenset) for p in opening))
        self.assertTrue(all(isinstance(p, (int, frozenset)) for p in opening))


class TestSynthetic(unittest.TestCase):
    def test_rules_naming_an_unknown_monitor_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            os.mkdir(os.path.join(root, "probes"))
            write_probe(
                os.path.join(root, "probes", "alpha.safetensors"),
                {"aggregation": json.dumps({"span_patterns": {"opening": [1], "closing": [2]}})},
            )
            write_probe(
                os.path.join(root, "probes", "beta.safetensors"),
                {"aggregation": json.dumps({"span_patterns": {"opening": [1], "closing": [2]}})},
            )
            with open(os.path.join(root, "mmp.toml"), "w") as fh:
                fh.write(MMP)
            with open(os.path.join(root, "rules.toml"), "w") as fh:
                fh.write('[[rules]]\nmonitor = "ghost"\naction = "stop"\nthreshold = 0.0\n')
            with self.assertRaises(ValueError):
                load_config(root)

    def test_probe_without_span_patterns_is_kept_but_marked(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "plain.safetensors")
            write_probe(path, {"aggregation": json.dumps({"kind": "mean"})})
            spec = load_probe(path)
            self.assertIsNone(spec.span_patterns)
            self.assertEqual(spec.aggregation_kind, "mean")

    def test_pattern_as_two_element_list(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "p.safetensors")
            write_probe(
                path,
                {"aggregation": json.dumps({"span_patterns": [[1, [2, 3]], [4]]})},
            )
            spec = load_probe(path)
            self.assertEqual(spec.opening[0], 1)
            self.assertEqual(spec.opening[1], frozenset({2, 3}))
            self.assertEqual(spec.closing, (4,))

    def test_truncated_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "bad.safetensors")
            with open(path, "wb") as fh:
                fh.write(struct.pack("<Q", 1000))
                fh.write(b"{}")
            with self.assertRaises(ValueError):
                load_probe(path)

    def test_missing_config_files_are_reported(self):
        with tempfile.TemporaryDirectory() as root:
            os.mkdir(os.path.join(root, "probes"))
            write_probe(os.path.join(root, "probes", "a.safetensors"), {})
            with self.assertRaises(FileNotFoundError):
                load_config(root)


if __name__ == "__main__":
    unittest.main()
