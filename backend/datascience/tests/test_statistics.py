"""Reference tests for the statistical services.

Expected values come from SciPy directly or from the textbook definitions, so
a regression in the service layer is visible even if the API shape stays the
same.
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd
from scipy import stats

from django.test import SimpleTestCase

from datascience.services.correlation import correlation_matrix, partial_correlation
from datascience.services.descriptive import describe_dataframe
from datascience.services.distributions import evaluate
from datascience.services.hypothesis import (
    adjust_pvalues,
    power_analysis,
    run_hypothesis_test,
    StatisticsError,
)


class DescriptiveTests(SimpleTestCase):
    def test_numeric_summary_matches_pandas(self):
        values = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
        frame = pd.DataFrame({"x": values})
        result = describe_dataframe(frame)["numeric"][0]
        self.assertAlmostEqual(result["mean"], 5.0)
        self.assertAlmostEqual(result["median"], 4.5)
        self.assertAlmostEqual(result["variance"], float(values.var(ddof=1)))
        self.assertAlmostEqual(result["std"], float(values.std(ddof=1)))
        self.assertAlmostEqual(result["q1"], 4.0)
        self.assertAlmostEqual(result["q3"], 5.5)
        self.assertAlmostEqual(result["iqr"], 1.5)
        self.assertAlmostEqual(result["percentiles"]["50.0"], 4.5)

    def test_missing_values_are_counted_not_imputed(self):
        frame = pd.DataFrame({"x": [1.0, None, 3.0, 4.0]})
        result = describe_dataframe(frame)["numeric"][0]
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["missing"], 1)
        self.assertAlmostEqual(result["mean"], 8 / 3)

    def test_categorical_mode_and_frequency(self):
        frame = pd.DataFrame({"c": ["a", "a", "b", None]})
        result = describe_dataframe(frame)["categorical"][0]
        self.assertEqual(result["mode"], "a")
        self.assertEqual(result["mode_count"], 2)
        self.assertEqual(result["unique"], 2)


class HypothesisTests(SimpleTestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "group": ["a"] * 30 + ["b"] * 30,
                "value": list(np.arange(30, dtype=float)) + list(np.arange(30, dtype=float) + 5),
                "before": np.arange(60, dtype=float),
                "after": np.arange(60, dtype=float) + 1.5,
            }
        )

    def test_one_sample_t_matches_scipy(self):
        sample = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        frame = pd.DataFrame({"x": sample})
        result = run_hypothesis_test("one_sample_t", frame, {"column": "x", "popmean": 3.5})
        expected = stats.ttest_1samp(sample, 3.5)
        self.assertAlmostEqual(result["result"]["statistic"], float(expected.statistic))
        self.assertAlmostEqual(result["result"]["p_value"], float(expected.pvalue))
        self.assertEqual(result["result"]["df"], 5.0)
        self.assertIsNotNone(result["effect_size"]["value"])

    def test_welch_t_matches_scipy(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        b = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        frame = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 5, "x": np.concatenate([a, b])})
        result = run_hypothesis_test("welch_t", frame, {"value_column": "x", "group_column": "g"})
        expected = stats.ttest_ind(a, b, equal_var=False)
        self.assertAlmostEqual(result["result"]["statistic"], float(expected.statistic))
        self.assertAlmostEqual(result["result"]["p_value"], float(expected.pvalue))
        self.assertIn("lower", result["confidence_interval"])

    def test_paired_t_matches_scipy(self):
        a = np.array([1.0, 2.0, 4.0, 7.0, 8.0])
        b = np.array([0.5, 1.5, 3.0, 6.0, 7.5])
        frame = pd.DataFrame({"a": a, "b": b})
        result = run_hypothesis_test("paired_t", frame, {"column_a": "a", "column_b": "b"})
        expected = stats.ttest_rel(a, b)
        self.assertAlmostEqual(result["result"]["statistic"], float(expected.statistic))
        self.assertAlmostEqual(result["result"]["p_value"], float(expected.pvalue))

    def test_chi_square_matches_scipy(self):
        frame = pd.DataFrame(
            {
                "sex": ["m"] * 60 + ["f"] * 60,
                "outcome": (["yes"] * 30 + ["no"] * 30) + (["yes"] * 20 + ["no"] * 40),
            }
        )
        result = run_hypothesis_test("chi_square", frame, {"column_a": "sex", "column_b": "outcome"})
        table = pd.crosstab(frame["sex"], frame["outcome"])
        expected = stats.chi2_contingency(table, correction=False)
        self.assertAlmostEqual(result["result"]["statistic"], float(expected[0]))
        self.assertAlmostEqual(result["result"]["p_value"], float(expected[1]))
        self.assertIsNotNone(result["effect_size"]["value"])

    def test_anova_matches_scipy(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = np.array([2.0, 4.0, 6.0, 8.0])
        c = np.array([5.0, 6.0, 7.0, 8.0])
        frame = pd.DataFrame(
            {"g": ["a"] * 4 + ["b"] * 4 + ["c"] * 4, "x": np.concatenate([a, b, c])}
        )
        result = run_hypothesis_test("anova", frame, {"value_column": "x", "group_column": "g"})
        expected = stats.f_oneway(a, b, c)
        self.assertAlmostEqual(result["result"]["statistic"], float(expected.statistic))
        self.assertAlmostEqual(result["result"]["p_value"], float(expected.pvalue))
        self.assertEqual(result["result"]["df_between"], 2)

    def test_mann_whitney_and_wilcoxon(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = np.array([5.0, 6.0, 7.0, 8.0])
        frame = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 4, "x": np.concatenate([a, b])})
        result = run_hypothesis_test("mann_whitney", frame, {"value_column": "x", "group_column": "g"})
        expected = stats.mannwhitneyu(a, b)
        self.assertAlmostEqual(result["result"]["statistic"], float(expected.statistic))
        paired = pd.DataFrame({"a": a, "b": b})
        paired_result = run_hypothesis_test("wilcoxon", paired, {"column_a": "a", "column_b": "b"})
        self.assertIn("p_value", paired_result["result"])

    def test_shapiro_and_levene(self):
        frame = pd.DataFrame({"x": np.linspace(0, 1, 50)})
        shapiro = run_hypothesis_test("shapiro", frame, {"column": "x"})
        self.assertIn("statistic", shapiro["result"])
        groups = pd.DataFrame({"g": ["a"] * 20 + ["b"] * 20, "x": list(range(20)) + list(range(20, 40))})
        levene = run_hypothesis_test("levene", groups, {"value_column": "x", "group_column": "g"})
        self.assertIn("p_value", levene["result"])

    def test_z_test_proportion(self):
        result = run_hypothesis_test(
            "z_test", pd.DataFrame(), {"kind": "one_proportion", "successes": 60, "trials": 100, "p0": 0.5}
        )
        self.assertAlmostEqual(result["result"]["statistic"], 2.0)
        self.assertLess(result["result"]["p_value"], 0.05)

    def test_bootstrap_and_permutation_are_seeded(self):
        frame = pd.DataFrame({"x": np.arange(50, dtype=float)})
        first = run_hypothesis_test(
            "bootstrap_ci", frame, {"column": "x", "n_resamples": 200, "seed": 7}
        )
        second = run_hypothesis_test(
            "bootstrap_ci", frame, {"column": "x", "n_resamples": 200, "seed": 7}
        )
        self.assertEqual(first["confidence_interval"], second["confidence_interval"])
        groups = pd.DataFrame({"g": ["a"] * 20 + ["b"] * 20, "x": list(range(20)) + list(range(5, 25))})
        permutation = run_hypothesis_test(
            "permutation", groups, {"value_column": "x", "group_column": "g", "n_permutations": 200, "seed": 3}
        )
        self.assertGreater(permutation["result"]["p_value"], 0)

    def test_invalid_input_is_explained(self):
        with self.assertRaises(StatisticsError):
            run_hypothesis_test("one_sample_t", pd.DataFrame({"x": [1, 2]}), {"column": "missing"})
        with self.assertRaises(StatisticsError):
            run_hypothesis_test("not_a_test", pd.DataFrame(), {})


class PowerTests(SimpleTestCase):
    def test_required_sample_size_increases_with_power(self):
        low = power_analysis(None, {"design": "two_sample_t", "target": "sample_size", "effect_size": 0.5, "power": 0.8})
        high = power_analysis(None, {"design": "two_sample_t", "target": "sample_size", "effect_size": 0.5, "power": 0.95})
        self.assertGreater(high["n_per_group"], low["n_per_group"])
        self.assertAlmostEqual(low["achieved_power"], 0.8, delta=0.01)

    def test_smaller_effect_needs_more_people(self):
        small = power_analysis(None, {"design": "two_sample_t", "target": "sample_size", "effect_size": 0.2})
        large = power_analysis(None, {"design": "two_sample_t", "target": "sample_size", "effect_size": 0.8})
        self.assertGreater(small["n_per_group"], large["n_per_group"])


class CorrectionTests(SimpleTestCase):
    def test_bonferroni_and_holm(self):
        values = [0.01, 0.04, 0.03]
        bonferroni = adjust_pvalues(values, "bonferroni")
        self.assertAlmostEqual(bonferroni[0]["adjusted"], 0.03)
        holm = adjust_pvalues(values, "holm")
        self.assertAlmostEqual(holm[0]["adjusted"], 0.03)
        self.assertLessEqual(holm[1]["adjusted"], 1.0)
        fdr = adjust_pvalues(values, "fdr_bh")
        self.assertTrue(all(0 <= entry["adjusted"] <= 1 for entry in fdr))


class CorrelationTests(SimpleTestCase):
    def test_pearson_matches_scipy(self):
        x = np.arange(20, dtype=float)
        y = x * 2 + 1
        frame = pd.DataFrame({"x": x, "y": y})
        result = correlation_matrix(frame, method="pearson")
        expected = stats.pearsonr(x, y)
        self.assertAlmostEqual(result["matrix"][0][1], float(expected.statistic))
        self.assertAlmostEqual(result["p_values"][0][1], float(expected.pvalue))
        self.assertEqual(result["strongest"]["x"], "x")

    def test_partial_correlation_removes_linear_control(self):
        rng = np.random.default_rng(2)
        control = rng.normal(size=200)
        x = control + rng.normal(scale=0.1, size=200)
        y = control + rng.normal(scale=0.1, size=200)
        frame = pd.DataFrame({"x": x, "y": y, "z": control})
        raw = correlation_matrix(frame, columns=["x", "y"])["matrix"][0][1]
        partial = partial_correlation(frame, x="x", y="y", controls=["z"])
        self.assertLess(abs(partial["coefficient"]), abs(raw))
        self.assertLess(abs(partial["coefficient"]), 0.3)


class DistributionTests(SimpleTestCase):
    def test_normal_pdf_and_cdf(self):
        result = evaluate("normal", action="pdf", points=[0.0, 1.0])
        self.assertAlmostEqual(result["values"][0], 1 / math.sqrt(2 * math.pi))
        cdf = evaluate("normal", action="cdf", points=[0.0])
        self.assertAlmostEqual(cdf["values"][0], 0.5)

    def test_binomial_pmf_matches_scipy(self):
        result = evaluate("binomial", parameters={"n": 10, "p": 0.5}, action="pmf", points=[0, 1, 2])
        expected = stats.binom(10, 0.5).pmf([0, 1, 2])
        for actual, wanted in zip(result["values"], expected):
            self.assertAlmostEqual(actual, float(wanted))

    def test_interval_and_sampling(self):
        interval = evaluate("normal", action="interval", probability={"lower": 0.025, "upper": 0.975})
        self.assertAlmostEqual(interval["interval"]["lower"], -1.959963984540054)
        sample = evaluate("normal", action="sample", sample_size=500, seed=11)
        self.assertEqual(len(sample["sample"]["values_preview"]), 500)
        repeated = evaluate("normal", action="sample", sample_size=10, seed=11)
        self.assertAlmostEqual(repeated["sample"]["mean"], evaluate("normal", action="sample", sample_size=10, seed=11)["sample"]["mean"])

    def test_goodness_of_fit(self):
        data = stats.norm.rvs(size=300, random_state=1).tolist()
        result = evaluate("normal", parameters={"loc": 0, "scale": 1}, action="goodness_of_fit", data=data)
        self.assertIsNotNone(result["goodness_of_fit"]["p_value"])
        self.assertGreaterEqual(result["goodness_of_fit"]["p_value"], 0)
        self.assertLessEqual(result["goodness_of_fit"]["p_value"], 1)