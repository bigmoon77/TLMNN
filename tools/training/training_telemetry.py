"""Low-overhead device memory and utilization diagnostics for training logs."""
from __future__ import annotations

import torch


def reset_peak_device_memory(device: torch.device) -> None:
    """Reset CUDA peak allocator counters before a training stage."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def format_device_memory_metrics(device: torch.device) -> str:
    """Return best-effort CUDA utilization and allocator metrics for one log line."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return (
            "gpu_utilization_percent=-1 gpu_memory_used_mb=-1 gpu_memory_total_mb=-1 "
            "gpu_allocated_mb=0 gpu_reserved_mb=0 gpu_peak_allocated_mb=0 gpu_peak_reserved_mb=0"
        )

    utilization_percent = -1
    memory_used_mb = -1.0
    memory_total_mb = -1.0
    try:
        utilization_percent = int(torch.cuda.utilization(device))
    except Exception:
        pass

    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        memory_used_mb = (total_bytes - free_bytes) / (1024.0 * 1024.0)
        memory_total_mb = total_bytes / (1024.0 * 1024.0)
    except Exception:
        pass

    megabyte = 1024.0 * 1024.0
    device_name = torch.cuda.get_device_name(device).replace(" ", "_")
    return (
        f"gpu_name={device_name} gpu_utilization_percent={utilization_percent} "
        f"gpu_memory_used_mb={memory_used_mb:.1f} gpu_memory_total_mb={memory_total_mb:.1f} "
        f"gpu_allocated_mb={torch.cuda.memory_allocated(device) / megabyte:.1f} "
        f"gpu_reserved_mb={torch.cuda.memory_reserved(device) / megabyte:.1f} "
        f"gpu_peak_allocated_mb={torch.cuda.max_memory_allocated(device) / megabyte:.1f} "
        f"gpu_peak_reserved_mb={torch.cuda.max_memory_reserved(device) / megabyte:.1f}"
    )



def format_host_memory_metrics() -> str:
    """Return best-effort process RSS metrics without requiring psutil."""
    try:
        import os
        import psutil

        process = psutil.Process(os.getpid())
        memory = process.memory_info()
        return (
            f"host_rss_mb={memory.rss / (1024.0 * 1024.0):.1f} "
            f"host_vms_mb={memory.vms / (1024.0 * 1024.0):.1f}"
        )
    except (ImportError, OSError, AttributeError):
        return "host_rss_mb=-1 host_vms_mb=-1"
