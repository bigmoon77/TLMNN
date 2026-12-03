import unittest

import torch

from training_telemetry import format_device_memory_metrics, reset_peak_device_memory


class TrainingTelemetryTests(unittest.TestCase):
    def test_cpu_device_reports_cuda_metrics_unavailable(self):
        metrics = format_device_memory_metrics(torch.device("cpu"))
        self.assertIn("gpu_utilization_percent=-1", metrics)
        self.assertIn("gpu_allocated_mb=0", metrics)

    def test_reset_peak_memory_is_safe_for_cpu(self):
        reset_peak_device_memory(torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
