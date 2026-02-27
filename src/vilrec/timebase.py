import time

def monotonic_ns() -> int:
    return time.monotonic_ns()

def wall_us() -> int:
    return int(time.time() * 1e6)
