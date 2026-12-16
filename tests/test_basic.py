"""Light checks that need no trained models: python -m unittest discover -s tests"""
import math
import re
import unittest

import numpy as np
import pandas as pd

from src.data import clean_orders, read_orders, read_tickets
from src.features import build_features
from src.text import clean_text, tfidf_manual


class PartA(unittest.TestCase):
    def test_clean(self):
        c = clean_orders(read_orders(), save_stats=False)
        self.assertEqual(len(c), 4000)
        self.assertEqual(int(c.isna().sum().sum()), 0)
        self.assertFalse(c.order_id.duplicated().any())

    def test_features(self):
        f = build_features(clean_orders(read_orders(), save_stats=False))
        self.assertFalse(f.distance_band.isna().any() or (f.distance_band == "nan").any())
        self.assertTrue((f[f.membership_level == "Gold"].membership_level_code == 2).all())
        self.assertTrue((f[f.membership_level == "Basic"].membership_level_code == 0).all())


class PartC(unittest.TestCase):
    def test_clean_text_all_tickets(self):
        for s in read_tickets().ticket_text:
            out = " ".join(clean_text(s))
            self.assertIsNone(re.search(r"(http|www|@|#|\d|[^a-z\s])", out), s)

    def test_tfidf_manual(self):
        corpus = [["a", "b", "b"], ["a", "c"], ["c", "d"]]
        self.assertAlmostEqual(tfidf_manual(corpus, 0, "b"), (2 / 3) * math.log(3 / 1), places=9)


if __name__ == "__main__":
    unittest.main()
