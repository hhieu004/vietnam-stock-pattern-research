"""Synthetic checks for the public walk-through. No market data needed."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from examples.pit_walkthrough import observation_demo, publication_demo


class TestWalkthrough(unittest.TestCase):
    def test_inclusive_cutoff_and_no_later_rows(self):
        self.assertEqual(observation_demo()[0], ["2018-06-04"])

    def test_changed_file_rejected(self):
        self.assertTrue(observation_demo()[1])

    def test_existing_paths_untouched(self):
        with TemporaryDirectory() as root:
            log = Path(root) / "do-not-write"
            env = {"HOSE_DATA_DIR": root, "HOSE_ACCESS_LOG": str(log)}
            with patch.dict(os.environ, env):
                observation_demo()
                self.assertEqual(os.environ["HOSE_ACCESS_LOG"], str(log))
                self.assertEqual(list(Path(root).iterdir()), [])

    def test_rule_hidden_until_publication(self):
        frame = publication_demo()
        self.assertEqual(frame.state.tolist(), ["UNKNOWN_NO_RULE", "OK"])
        self.assertTrue(pd.isna(frame.limit_pct.iloc[0]))
        self.assertEqual(frame.limit_pct.iloc[1], 5)
        self.assertEqual(frame.date.nunique(), 1)

    def test_earlier_publication_changes_first_lookup(self):
        frame = publication_demo("2018-06-04")
        self.assertEqual(frame.limit_pct.tolist(), [5, 5])

    def test_later_publication_hides_both(self):
        frame = publication_demo("2018-06-07")
        self.assertEqual(frame.state.tolist(), ["UNKNOWN_NO_RULE"] * 2)
        self.assertTrue(frame.limit_pct.isna().all())
