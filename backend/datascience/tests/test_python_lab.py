"""Python Lab validation and sandbox tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from django.test import SimpleTestCase

from datascience.services.python_lab import (
    PythonLabError,
    available_sandbox,
    execute_python,
    validate_code,
)


class PythonLabValidationTests(SimpleTestCase):
    def test_dangerous_import_is_rejected(self):
        with self.assertRaises(PythonLabError):
            validate_code("import os\nos.listdir('/')")

    def test_dunder_access_is_rejected(self):
        with self.assertRaises(PythonLabError):
            validate_code("x = (1).__class__")

    def test_open_and_eval_are_rejected(self):
        for source in ("open('/etc/passwd')", "eval('1 + 1')", "__import__('os')"):
            with self.assertRaises(PythonLabError):
                validate_code(source)

    def test_allowed_scientific_import_passes(self):
        validate_code("import numpy as np\nimport pandas as pd\nnp.mean([1, 2, 3])")

    def test_syntax_error_is_reported(self):
        with self.assertRaises(PythonLabError):
            validate_code("def broken(:\n    pass")


class PythonLabExecutionTests(SimpleTestCase):
    @unittest.skipUnless(available_sandbox() != "unavailable", "no Python Lab sandbox on this host")
    def test_executes_and_loads_dataset(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as handle:
            handle.write("a,b\n1,2\n3,4\n")
            path = Path(handle.name)
        try:
            result = execute_python(
                "print(df.shape)\nint(df['a'].sum())",
                dataset_path=str(path),
                timeout=20,
            )
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["dataset_loaded"])
        self.assertIn("(2, 2)", result["stdout"])
        self.assertEqual(result["result"], "4")

    @unittest.skipUnless(available_sandbox() != "unavailable", "no Python Lab sandbox on this host")
    def test_network_is_blocked(self):
        result = execute_python(
            "import pandas as pd\npd.read_csv('https://example.com/data.csv')",
            timeout=20,
        )
        self.assertEqual(result["status"], "failed")
        self.assertIsNotNone(result["error"])

    @unittest.skipUnless(available_sandbox() == "bubblewrap", "bubblewrap is required")
    def test_filesystem_outside_the_workspace_is_not_visible(self):
        result = execute_python(
            "import pandas as pd\npd.read_csv('/etc/passwd')",
            timeout=20,
        )
        self.assertEqual(result["status"], "failed")
        self.assertIsNotNone(result["error"])