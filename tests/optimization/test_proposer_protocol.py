"""The proposer_protocol setting: validation and the value recorded in each run's config.json."""

from __future__ import annotations

import unittest

from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig


def _config(**fields) -> ExperimentConfig:
    return ExperimentConfig(
        models=(ModelConfig(name="m", model="openai/m", api_base="http://x"),),
        datasets=(DatasetConfig(name="harp"),),
        **fields,
    )


class ProposerProtocolConfigTests(unittest.TestCase):
    def test_default_is_the_error_grounded_v1_protocol(self):
        config = _config()
        self.assertEqual(config.proposer_protocol, "error_grounded_v1")
        self.assertEqual(config.summary_mode, "map_reduce")

    def test_v3_requires_error_tagging_and_only_v3_accepts_it(self):
        self.assertEqual(_config(proposer_protocol="v3", summary_mode="error_tagging").proposer_protocol, "v3")
        with self.assertRaisesRegex(ValueError, "error_tagging"):
            _config(proposer_protocol="v3")
        with self.assertRaisesRegex(ValueError, "error_tagging"):
            _config(summary_mode="error_tagging")

    def test_unknown_protocol_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "proposer_protocol"):
            _config(proposer_protocol="v9")


if __name__ == "__main__":
    unittest.main()
