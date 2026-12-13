"""Tests for profiling, quality checks and the transformation pipeline."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from datascience.services.profiling import build_profile
from datascience.services.wrangling import (
    WranglingError,
    apply_pipeline,
    evaluate_expression,
    operation_catalogue,
)


class ProfilingTests(SimpleTestCase):
    def test_profile_reports_missing_duplicates_and_identifiers(self):
        frame = pd.DataFrame(
            {
                "order_id": [f"o-{index}" for index in range(20)],
                "amount": [1.0] * 10 + [None] * 5 + [3.0] * 5,
                "city": [" Leeds ", "leeds", "LEEDS", "York"] * 5,
                "unknowns": ["?"] * 5 + [1] * 15,
            }
        )
        frame = pd.concat([frame, frame.head(2)], ignore_index=True)
        profile = build_profile(frame)
        warnings = profile["quality_report"]["warnings"]
        codes = {warning["code"] for warning in warnings}
        self.assertIn("duplicate_rows", codes)
        self.assertIn("missing_values", codes)
        self.assertIn("possible_identifier", codes)
        self.assertIn("placeholder_values", codes)
        columns = {column["name"]: column for column in profile["column_statistics"]}
        self.assertTrue(columns["order_id"]["possible_identifier"])
        self.assertFalse(columns["amount"]["possible_identifier"])
        self.assertEqual(columns["amount"]["missing"], 5)
        self.assertEqual(profile["quality_report"]["summary"]["total_rows"], 22)

    def test_profile_marks_dates_stored_as_text(self):
        frame = pd.DataFrame({"created": [f"2024-01-{day:02d}" for day in range(1, 21)]})
        columns = {column["name"]: column for column in build_profile(frame)["column_statistics"]}
        self.assertTrue(columns["created"]["looks_like_date"])

    def test_large_frame_is_sampled_and_says_so(self):
        frame = pd.DataFrame({"x": np.arange(120_000, dtype=float)})
        profile = build_profile(frame, sample_rows=10_000)
        summary = profile["quality_report"]["summary"]
        self.assertTrue(summary["sampled"])
        self.assertEqual(summary["sample_rows"], 10_000)
        self.assertEqual(summary["total_rows"], 120_000)


class PipelineTests(SimpleTestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "name": [" Alice ", "Bob", "bob", "Cara", None],
                "group": ["a", "a", "b", "b", "a"],
                "score": [1.0, 2.0, None, 4.0, 5.0],
                "when": ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01"],
            }
        )

    def test_trim_then_deduplicate(self):
        result, log, warnings = apply_pipeline(
            self.frame,
            [
                {"operation": "string_op", "parameters": {"columns": ["name"], "operation": "lower"}},
                {"operation": "string_op", "parameters": {"columns": ["name"], "operation": "trim"}},
                {"operation": "drop_duplicates", "parameters": {"subset": ["name"]}},
            ],
        )
        self.assertEqual(len(result), 4)
        names = result["name"].tolist()
        self.assertEqual(names[:3], ["alice", "bob", "cara"])
        self.assertTrue(pd.isna(names[3]))
        self.assertEqual(len(log), 3)
        self.assertEqual(log[-1]["rows_before"], 5)
        self.assertEqual(log[-1]["rows_after"], 4)
        self.assertEqual(warnings, [])

    def test_fill_missing_by_group(self):
        result, _log, _warnings = apply_pipeline(
            self.frame,
            [
                {
                    "operation": "fill_missing",
                    "parameters": {"columns": ["score"], "strategy": "mean", "group_by": "group"},
                }
            ],
        )
        self.assertAlmostEqual(result.loc[2, "score"], 4.0)
        self.assertEqual(int(result["score"].isna().sum()), 0)

    def test_formula_and_filter(self):
        result, _log, _warnings = apply_pipeline(
            self.frame,
            [
                {"operation": "formula", "parameters": {"name": "double", "expression": "score * 2"}},
                {"operation": "filter_rows", "parameters": {"expression": "double >= 4"}},
            ],
        )
        self.assertEqual(result["double"].tolist(), [4.0, 8.0, 10.0])
        self.assertEqual(len(result), 3)

    def test_group_aggregate_and_pivot(self):
        result, _log, _warnings = apply_pipeline(
            self.frame,
            [
                {
                    "operation": "group_aggregate",
                    "parameters": {
                        "group_by": ["group"],
                        "aggregations": [{"column": "score", "function": "mean", "output": "avg_score"}],
                    },
                }
            ],
        )
        self.assertEqual(set(result["group"]), {"a", "b"})
        self.assertEqual(len(result), 2)

    def test_expression_cannot_escape_the_sandbox(self):
        for expression in (
            "__import__('os').system('true')",
            "open('/etc/passwd').read()",
            "df.__class__",
        ):
            with self.assertRaises(WranglingError):
                evaluate_expression(self.frame, expression)

    def test_unknown_operation_is_named(self):
        with self.assertRaises(WranglingError):
            apply_pipeline(self.frame, [{"operation": "explode", "parameters": {}}])

    def test_operation_catalogue_is_complete(self):
        names = {entry["name"] for entry in operation_catalogue()}
        for required in {
            "drop_duplicates",
            "fill_missing",
            "datetime_op",
            "group_aggregate",
            "pivot",
            "melt",
            "join",
            "formula",
        }:
            self.assertIn(required, names)

    def test_added_then_sorted_pipeline(self):
        result, _log, _warnings = apply_pipeline(
            self.frame,
            [
                {"operation": "sort_values", "parameters": {"columns": ["score"], "ascending": False}},
            ],
        )
        self.assertEqual(result["score"].tolist()[0], 5.0)
        self.assertTrue(pd.isna(result["score"].tolist()[-1]))