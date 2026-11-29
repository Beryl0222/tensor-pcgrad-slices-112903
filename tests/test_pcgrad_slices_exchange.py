from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        before, after = [bundle[k] for k in ["partitions", "revised_partitions"]]
        self.assertIn(2, before["cooperate"])
        self.assertIn(2, after["frozen"])
        self.assertNotEqual(bundle["events"][0]["visible"], bundle["events"][1]["visible"])
        routes = [item for item in bundle["parts"] if item["target"] == "route"]
        refs = [{bundle["views"][item["view"]][i] for i, _ in item["pairs"]} for item in routes]
        self.assertTrue(set(before["cooperate"]) & refs[0] & refs[1])
