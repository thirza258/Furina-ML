from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from app.services.datasets import (
    DatasetError,
    DatasetService,
    create_sample_csv,
    read_frame,
)
from app.services.experiments import ExperimentStore
from app.services.projects import ProjectError, ProjectStore

try:
    import yaml  # noqa: F401
    HAS_YAML = True
except ImportError:  # pragma: no cover
    HAS_YAML = False


def _has_pandas() -> bool:
    try:
        import pandas  # noqa: F401

        return True
    except ImportError:
        return False


class ProjectTests(unittest.TestCase):
    @unittest.skipUnless(HAS_YAML, "PyYAML is required")
    def test_create_list_get_delete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ProjectStore(Path(directory))
            project = store.create(
                "My Test Project",
                description="A demo",
                project_type="classical",
            )
            self.assertTrue((project.root / "project.yaml").is_file())
            self.assertTrue(project.datasets_dir.is_dir())
            self.assertTrue(project.experiments_dir.is_dir())
            self.assertEqual(len(store.list()), 1)
            loaded = store.get(project.id)
            self.assertEqual(loaded.name, "My Test Project")
            loaded = store.rename(loaded, "Renamed")
            self.assertEqual(store.get(project.id).name, "Renamed")
            trash = store.delete(loaded, confirmed=True)
            self.assertTrue(trash.is_dir())
            self.assertEqual(store.list(), [])

    @unittest.skipUnless(HAS_YAML, "PyYAML is required")
    def test_delete_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ProjectStore(Path(directory))
            project = store.create("Confirm")
            with self.assertRaises(ProjectError):
                store.delete(project)

    def test_invalid_project_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ProjectStore(Path(directory))
            for bad in ("../escape", "a/b", "", ".hidden"):
                with self.assertRaises(ProjectError):
                    store.get(bad)

    @unittest.skipUnless(HAS_YAML, "PyYAML is required")
    def test_duplicate_names_get_distinct_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ProjectStore(Path(directory))
            first = store.create("Same")
            second = store.create("Same")
            self.assertNotEqual(first.id, second.id)


class DatasetTests(unittest.TestCase):
    def test_import_without_profiling(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            store = ProjectStore(workspace) if HAS_YAML else None
            if store is None:
                self.skipTest("PyYAML is required")
            project = store.create("Data")
            source = workspace / "input.csv"
            create_sample_csv(source, rows=30)
            service = DatasetService(project)
            record = service.import_file(source, profile=False)
            self.assertTrue(record.path.is_file())
            self.assertEqual(record.size_bytes, record.path.stat().st_size)
            self.assertEqual(len(record.sha256), 64)
            self.assertEqual(len(service.list()), 1)
            reloaded = service.get(record.id)
            self.assertEqual(reloaded.name, "input")
            self.assertFalse(reloaded.profiled)

    def test_unsupported_media_is_rejected(self) -> None:
        if not HAS_YAML:
            self.skipTest("PyYAML is required")
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            project = ProjectStore(workspace).create("Images")
            image = workspace / "photo.png"
            image.write_bytes(b"not really a png")
            with self.assertRaises(DatasetError) as context:
                DatasetService(project).import_file(image)
            self.assertIn("image", str(context.exception).lower())

    def test_referenced_dataset_cannot_be_deleted(self) -> None:
        if not HAS_YAML:
            self.skipTest("PyYAML is required")
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            project = ProjectStore(workspace).create("Refs")
            source = workspace / "data.csv"
            create_sample_csv(source, rows=10)
            service = DatasetService(project)
            record = service.import_file(source, profile=False)
            store = ExperimentStore(project)
            store.create(name="Job", config={}, dataset_id=record.id)
            with self.assertRaises(DatasetError):
                service.delete(record, confirmed=True)
            service.delete(record, confirmed=True, force=True)
            self.assertEqual(service.list(), [])

    def test_path_traversal_dataset_id(self) -> None:
        if not HAS_YAML:
            self.skipTest("PyYAML is required")
        with tempfile.TemporaryDirectory() as directory:
            project = ProjectStore(Path(directory)).create("Safe")
            with self.assertRaises(DatasetError):
                DatasetService(project).get("../project")

    @unittest.skipUnless(_has_pandas(), "pandas is not installed")
    def test_parquet_import_and_profile(self) -> None:
        if not HAS_YAML:
            self.skipTest("PyYAML is required")
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("pyarrow is not installed")
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            project = ProjectStore(workspace).create("Parquet")
            source = workspace / "table.parquet"
            pd.DataFrame(
                {"feature": list(range(40)), "label": ["yes", "no"] * 20}
            ).to_parquet(source)
            service = DatasetService(project)
            record = service.import_file(source, name="parquet table")
            self.assertEqual(record.format, "parquet")
            self.assertTrue(record.profiled)
            self.assertEqual(record.rows, 40)
            service.set_target(record, "label")
            self.assertEqual(record.target, "label")

    @unittest.skipUnless(_has_pandas(), "pandas is not installed")
    def test_profile_and_split(self) -> None:
        if not HAS_YAML:
            self.skipTest("PyYAML is required")
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            project = ProjectStore(workspace).create("Profile")
            source = workspace / "iris.csv"
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["a", "b", "label"])
                for index in range(60):
                    writer.writerow([index, index * 2, "cat" if index % 2 else "dog"])
            service = DatasetService(project)
            record = service.import_file(source, name="iris")
            self.assertTrue(record.profiled)
            self.assertEqual(record.rows, 60)
            self.assertEqual(len(record.columns), 3)
            service.set_target(record, "label")
            manifest = service.split(record, target="label")
            self.assertEqual({item["name"] for item in manifest}, {"train", "validation", "test"})
            total = sum(int(item["rows"]) for item in manifest)
            self.assertEqual(total, 60)
            frame = read_frame(record.path)
            self.assertEqual(len(frame), 60)


if __name__ == "__main__":
    unittest.main()