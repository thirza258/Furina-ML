"""Import-format and archive-safety tests for the Data Science Studio."""

from __future__ import annotations

import io
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase

from core.ml.io import DataError
from datascience.services.ingest import ingest_upload


def upload(name: str, payload: bytes) -> SimpleUploadedFile:
    return SimpleUploadedFile(name, payload, content_type="application/octet-stream")


class IngestTests(SimpleTestCase):
    def test_csv_with_semicolons_is_detected(self):
        frame, name, source_format, _notes = ingest_upload(
            upload("data.csv", b"a;b\n1;2\n3;4\n")
        )
        self.assertEqual(name, "data.csv")
        self.assertEqual(source_format, "csv")
        self.assertEqual(list(frame.columns), ["a", "b"])
        self.assertEqual(frame.shape, (2, 2))

    def test_json_records(self):
        frame, _name, source_format, _notes = ingest_upload(
            upload("data.json", b'[{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]')
        )
        self.assertEqual(source_format, "json")
        self.assertEqual(frame.shape, (2, 2))
        self.assertEqual(frame["a"].tolist(), [1, 2])

    def test_jsonl(self):
        frame, _name, source_format, _notes = ingest_upload(
            upload("data.jsonl", b'{"a": 1}\n{"a": 2}\n')
        )
        self.assertEqual(source_format, "jsonl")
        self.assertEqual(frame.shape, (2, 1))

    def test_parquet(self):
        buffer = io.BytesIO()
        pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_parquet(buffer, index=False)
        frame, _name, source_format, _notes = ingest_upload(
            upload("data.parquet", buffer.getvalue())
        )
        self.assertEqual(source_format, "parquet")
        self.assertEqual(frame.shape, (2, 2))

    def test_sqlite_table_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.sqlite"
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE people (name TEXT, age INTEGER)")
            connection.executemany("INSERT INTO people VALUES (?, ?)", [("Ada", 36), ("Lin", 41)])
            connection.commit()
            connection.close()
            frame, _name, source_format, _notes = ingest_upload(
                upload("data.sqlite", path.read_bytes()), table="people"
            )
        self.assertEqual(source_format, "sqlite")
        self.assertEqual(frame["name"].tolist(), ["Ada", "Lin"])

    def test_zip_containing_csv(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("nested/data.csv", "a,b\n1,2\n3,4\n")
        frame, _name, source_format, notes = ingest_upload(
            upload("bundle.zip", buffer.getvalue())
        )
        self.assertEqual(source_format, "csv")
        self.assertEqual(frame.shape, (2, 2))
        self.assertTrue(any("nested/data.csv" in note for note in notes))

    def test_zip_path_traversal_is_rejected(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("../evil.csv", "a\n1\n")
        with self.assertRaises(DataError):
            ingest_upload(upload("bundle.zip", buffer.getvalue()))

    def test_unsupported_extension(self):
        with self.assertRaises(DataError):
            ingest_upload(upload("data.pdf", b"%PDF-1.7"))

    def test_filename_is_reduced_to_its_basename(self):
        _frame, name, _source_format, _notes = ingest_upload(
            upload("../../etc/passwd.csv", b"a,b\n1,2\n")
        )
        self.assertEqual(name, "passwd.csv")

    def test_binary_csv_is_rejected(self):
        with self.assertRaises(DataError):
            ingest_upload(upload("data.csv", b"\x00\x01\x02\x03"))

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("openpyxl") is not None,
        "openpyxl is not installed in this environment",
    )
    def test_excel(self):  # pragma: no cover - depends on optional reader
        buffer = io.BytesIO()
        pd.DataFrame({"a": [1, 2]}).to_excel(buffer, index=False)
        frame, _name, source_format, _notes = ingest_upload(
            upload("data.xlsx", buffer.getvalue())
        )
        self.assertEqual(source_format, "xlsx")
        self.assertEqual(frame.shape, (2, 1))