from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.local.estimate import (
    BLOCKED,
    READY,
    estimate_training,
    recommend_provider,
)
from app.local.gpu import detect_gpus, parse_nvidia_smi


class NvidiaParseTests(unittest.TestCase):
    def test_parse_standard_rows(self) -> None:
        output = (
            "0, NVIDIA GeForce RTX 4070, 12282, 1024, 37, 550.54, 61, 80.5\n"
            "1, NVIDIA RTX A6000, 49140, 2048, 4, 550.54, N/A, N/A\n"
        )
        gpus = parse_nvidia_smi(output)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0].name, "NVIDIA GeForce RTX 4070")
        self.assertEqual(gpus[0].memory_total_mb, 12282)
        self.assertEqual(gpus[0].memory_used_mb, 1024)
        self.assertEqual(gpus[0].utilization_percent, 37)
        self.assertEqual(gpus[0].driver_version, "550.54")
        self.assertIsNone(gpus[1].temperature_c)
        self.assertIsNone(gpus[1].power_watts)

    def test_parse_rejects_junk(self) -> None:
        self.assertEqual(parse_nvidia_smi("NVIDIA-SMI has failed"), [])
        self.assertEqual(parse_nvidia_smi(""), [])
        self.assertEqual(parse_nvidia_smi("0, GPU without memory"), [])

    def test_detect_uses_argument_list(self) -> None:
        calls = []

        def runner(command):
            calls.append(list(command))
            return SimpleNamespace(
                returncode=0,
                stdout="0, Test GPU, 8192, 1024, 50, 555.1, 40, 60\n",
            )

        with patch("app.local.gpu.shutil.which", return_value="/usr/bin/nvidia-smi"):
            gpus = detect_gpus(runner=runner)
        self.assertEqual(len(gpus), 1)
        self.assertTrue(calls)
        self.assertIsInstance(calls[0], list)
        self.assertEqual(calls[0][0], "/usr/bin/nvidia-smi")
        self.assertIn("--query-gpu", calls[0][1])

    def test_runner_failure_is_empty(self) -> None:
        def runner(command):
            raise OSError("boom")

        with patch("app.local.gpu.shutil.which", return_value="/usr/bin/nvidia-smi"):
            self.assertEqual(detect_gpus(runner=runner), [])


class EstimateTests(unittest.TestCase):
    def test_small_fit_is_ready(self) -> None:
        estimate = estimate_training(
            500, 10, algorithm="random_forest", available_ram_mb=8000, cpu_cores=8
        )
        self.assertEqual(estimate.level, READY)
        self.assertGreater(estimate.estimated_ram_mb, 0)
        self.assertGreater(estimate.estimated_seconds, 0)

    def test_memory_pressure_blocks(self) -> None:
        estimate = estimate_training(
            1_000_000,
            200,
            algorithm="mlp",
            cv_folds=5,
            available_ram_mb=2048,
            cpu_cores=4,
        )
        self.assertEqual(estimate.level, BLOCKED)
        self.assertTrue(estimate.suggestions)

    def test_remote_recommendation_when_local_blocked(self) -> None:
        estimate = estimate_training(
            500_000, 100, algorithm="mlp", available_ram_mb=1024, cpu_cores=4
        )
        recommendation = recommend_provider(
            estimate,
            remote_servers=["GPU box"],
            available_ram_mb=1024,
            platform_mode="hybrid",
        )
        self.assertEqual(recommendation.provider, "remote")
        self.assertIn("memory", recommendation.reason.lower())

    def test_local_only_never_recommends_remote(self) -> None:
        estimate = estimate_training(100, 5, available_ram_mb=4096)
        recommendation = recommend_provider(
            estimate, remote_servers=["GPU box"], platform_mode="local"
        )
        self.assertEqual(recommendation.provider, "local")


if __name__ == "__main__":
    unittest.main()