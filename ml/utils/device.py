"""
MedVision AI - Phase 3: Hardware & Device Utilities
Location: ml/utils/device.py

Handles automatic device detection, CPU resource allocation, and thread configuration.
Strictly enforces CPU-only execution without CUDA/GPU dependencies.
"""

import os
import torch
import psutil

def get_device() -> torch.device:
    """
    Returns the execution device.
    Explicitly forces torch.device('cpu') on this development environment.
    """
    if torch.cuda.is_available():
        print("[DEVICE WARNING] CUDA is detected but Phase 3 is configured strictly for CPU.")
    device = torch.device("cpu")
    return device

def configure_cpu_threads(num_threads: int = 4) -> int:
    """
    Configures PyTorch CPU intra-op parallelism threads.
    Restricts threads to prevent system starvation on 12-core CPU.
    """
    total_logical = os.cpu_count() or 4
    if num_threads > total_logical:
        num_threads = total_logical

    torch.set_num_threads(num_threads)
    actual_threads = torch.get_num_threads()
    return actual_threads

def get_system_resources() -> dict:
    """
    Inspects and returns current RAM and CPU statistics.
    """
    vm = psutil.virtual_memory()
    return {
        "device": "cpu",
        "logical_cpus": os.cpu_count(),
        "pytorch_threads": torch.get_num_threads(),
        "total_ram_gb": round(vm.total / (1024 ** 3), 2),
        "available_ram_gb": round(vm.available / (1024 ** 3), 2),
        "used_ram_pct": vm.percent,
        "process_ram_mb": round(psutil.Process().memory_info().rss / (1024 ** 2), 2)
    }

if __name__ == "__main__":
    dev = get_device()
    threads = configure_cpu_threads(4)
    res = get_system_resources()
    print(f"Device: {dev} | Configured Threads: {threads}")
    print("System Resources:", res)

