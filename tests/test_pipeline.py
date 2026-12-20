import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline import DataAnalyzer


class SmallExamples(unittest.TestCase):
    def setUp(self):
        self.a = DataAnalyzer(".")

    def test_imputation(self):
        self.a.products = pd.DataFrame({
            "category": list("AAAAB"), "brand": [None] * 5,
            "name": ["A", "ABC", "ABCDEFGHI", None, None],
        })
        p = self.a.handle_missing_values()
        self.assertEqual(p.name_length.tolist(), [1, 3, 9, 3, 3])
        self.assertFalse(p.isna().any().any())
        p = self.a.handle_missing_values("mean")
        self.assertAlmostEqual(p.name_length.iloc[3], 13 / 3)
        with self.assertRaises(ValueError):
            self.a.handle_missing_values("sum")

    def test_iqr_inclusive_fences(self):
        # Q1=2, Q3=4, 배수 1이면 경계는 0과 6이다.
        self.a.products = pd.DataFrame({"x": [-1, 0, 2, 2, 3, 4, 4, 6, 7]})
        self.assertEqual(self.a.detect_outliers("x", 1).x.tolist(), [-1, 7])
        self.assertTrue(self.a.detect_outliers("x", 1.5).empty)
        with self.assertRaises(ValueError):
            self.a.detect_outliers("x", -1)

    def test_pixels_and_unsigned_subtraction(self):
        self.a.images = np.array([[[255, 0], [255, 0]], [[7, 7], [7, 7]]], dtype="uint8")
        self.a.labels = [1, 2]
        features = self.a.image_features()
        np.testing.assert_allclose(features.brightness, [127.5, 7])
        np.testing.assert_allclose(features.contrast, [127.5, 0])
        np.testing.assert_allclose(features.edge, [127.5, 0])

    def test_rfm_boundaries_and_priority(self):
        date = pd.Timestamp("2024-12-31")
        self.a.sales = pd.DataFrame({
            "customer_id": [1, 1, 1, 2, 3, 4, 4, 5, 5],
            "order_id": [1, 1, 2, 3, 4, 5, 6, 7, 8],
            "amount": [40, 60, 50, 49.99, 50, 120, 30, 120, 30],
            "order_date": date - pd.to_timedelta([180, 180, 90, 0, 91, 400, 365, 400, 366], unit="D"),
        })
        r = self.a.calculate_rfm()
        self.assertEqual(r.segment.tolist(), ["VIP", "New", "One-time", "Loyal", "Dormant"])
        self.assertEqual(r.loc[1, ["R", "F", "M"]].tolist(), [3, 2, 3])
        self.assertEqual(r.M.tolist(), [3, 1, 2, 3, 3])
        self.assertEqual(self.a.calculate_rfm("2025-01-01").loc[1, "recency"], 91)
        with self.assertRaises(ValueError):
            self.a.calculate_rfm("2024-12-30")

    def test_signup_denominator_and_unobserved_month(self):
        self.a.customers = pd.DataFrame({
            "customer_id": [1, 2, 3], "signup_date": pd.to_datetime(["2024-01-01"] * 2 + ["2024-02-01"]),
        })
        self.a.sales = pd.DataFrame({
            "customer_id": [1, 1, 1, 1, 3],
            "order_id": [1, 1, 2, 3, 4],
            "order_date": pd.to_datetime(["2024-01-02"] * 2 + ["2024-02-01", "2024-02-02", "2024-03-01"]),
        })
        result = self.a.cohort_retention(2)
        np.testing.assert_allclose(result, [[0, 0.5], [0, np.nan]])


class SourceData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = DataAnalyzer(Path(__file__).resolve().parents[1] / "data")
        cls.a.load_data()
        cls.a.handle_missing_values()

    def test_catalog(self):
        self.assertEqual(self.a.products.shape, (29120, 10))
        self.assertEqual(self.a.products.name_missing.sum(), 2)
        self.assertEqual(len(self.a.detect_outliers()), 2449)
        self.assertEqual(self.a.images.shape, (10000, 28, 28))
        sample = self.a.sample_catalog()
        self.assertEqual(len(sample), 4955)
        self.assertTrue(sample.image_id.is_unique and sample.product_id.is_unique)
        self.assertFalse(sample.isna().any().any())

    def test_integrity(self):
        s = self.a.sales
        self.assertEqual(len(s), 45010)
        self.assertTrue(s.product_id.isin(self.a.products.product_id).all())
        signup = self.a.customers.set_index("customer_id").signup_date
        self.assertTrue((s.order_date >= s.customer_id.map(signup)).all())
        self.assertTrue((s.groupby("order_id").customer_id.nunique() == 1).all())
        r = self.a.calculate_rfm()
        self.assertEqual(r.frequency.sum(), s.order_id.nunique())
        self.assertAlmostEqual(r.monetary.sum(), 2674091.08)
        self.assertEqual(r.segment.value_counts().to_dict(), {
            "VIP": 669, "Loyal": 2059, "New": 6593, "One-time": 9391, "Dormant": 8625,
        })
        self.assertEqual(r.loc[157, ["recency", "frequency", "monetary"]].tolist(), [74, 2, 310.48])

    def test_cohort(self):
        rates = self.a.cohort_retention()
        self.assertEqual(rates.isna().sum().sum(), 66)
        self.assertAlmostEqual(rates.iloc[-2, 1], 52 / 2275)
