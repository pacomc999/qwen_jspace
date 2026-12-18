"""Report how much memory this process has used (peak), on Linux and Windows.

Qwen 4 in bfloat16 is about 111 GB and our cluster jobs had 128 GiB,
so we print the peak after each big step to see how close we are.
"""

import sys


def peak_gb():
    """Peak memory of this process in GB (None if unknown)."""
    if sys.platform.startswith("linux"):
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)  # KB -> GB
    try:
        import psutil

        return round(psutil.Process().memory_info().peak_wset / 1e9, 1)
    except (ImportError, AttributeError):
        return None


def disk_waits():
    """Major page faults so far: times the program had to wait for data from disk
    (Linux only). A fast-growing number means the model does not fit in RAM."""
    if sys.platform.startswith("linux"):
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    return None


def report(label):
    print(f"[memory] peak {peak_gb()} GB, disk waits {disk_waits()} {label}", flush=True)
