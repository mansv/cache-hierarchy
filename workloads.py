"""
workloads.py — Synthetic Memory Trace Generators
Simulates realistic workloads for cache performance benchmarking.
Each generator yields (address, AccessType) tuples.
"""

import random
import numpy as np
from typing import Generator, Tuple, List
from cache_core import AccessType

# Seed for reproducibility
SEED = 42


# ──────────────────────────────────────────────
#  Type alias
# ──────────────────────────────────────────────

Trace = List[Tuple[int, AccessType]]


# ──────────────────────────────────────────────
#  Helper
# ──────────────────────────────────────────────

def _rng(seed=SEED) -> random.Random:
    return random.Random(seed)


# ──────────────────────────────────────────────
#  1. Sequential / Streaming (e.g. memcpy, video encode)
# ──────────────────────────────────────────────

def sequential_workload(
    num_accesses: int = 10_000,
    base_addr: int = 0x1000,
    stride: int = 8,
    write_ratio: float = 0.2,
    seed: int = SEED,
) -> Trace:
    """
    Pure sequential stride access — best-case for prefetchers.
    Models memcpy, stream-processing, matrix row traversal.
    """
    rng   = _rng(seed)
    trace = []
    addr  = base_addr
    for _ in range(num_accesses):
        atype = AccessType.WRITE if rng.random() < write_ratio else AccessType.READ
        trace.append((addr, atype))
        addr += stride
    return trace


# ──────────────────────────────────────────────
#  2. Looping / Temporal Locality (e.g. inner-loop hot data)
# ──────────────────────────────────────────────

def looping_workload(
    num_accesses: int = 10_000,
    working_set_kb: int = 8,
    base_addr: int = 0x4000,
    write_ratio: float = 0.25,
    seed: int = SEED,
) -> Trace:
    """
    Repeatedly accesses a small working set — heavy temporal locality.
    Models tight computation kernels, loop-carried data.
    """
    rng      = _rng(seed)
    ws_bytes = working_set_kb * 1024
    trace    = []
    for _ in range(num_accesses):
        offset = rng.randint(0, ws_bytes - 1) & ~0x7   # 8-byte aligned
        addr   = base_addr + offset
        atype  = AccessType.WRITE if rng.random() < write_ratio else AccessType.READ
        trace.append((addr, atype))
    return trace


# ──────────────────────────────────────────────
#  3. Random / Pointer-Chase (e.g. linked-list traversal, hash tables)
# ──────────────────────────────────────────────

def random_workload(
    num_accesses: int = 10_000,
    addr_space_kb: int = 512,
    write_ratio: float = 0.3,
    seed: int = SEED,
) -> Trace:
    """
    Uniformly random addresses over a large address space.
    Worst-case locality — stress-tests miss handling.
    """
    rng       = _rng(seed)
    space     = addr_space_kb * 1024
    base_addr = 0x10_0000
    trace     = []
    for _ in range(num_accesses):
        addr  = base_addr + (rng.randint(0, space - 1) & ~0x3F)  # 64-byte aligned
        atype = AccessType.WRITE if rng.random() < write_ratio else AccessType.READ
        trace.append((addr, atype))
    return trace


# ──────────────────────────────────────────────
#  4. Matrix Multiply (spatial + temporal mix)
# ──────────────────────────────────────────────

def matrix_multiply_workload(
    N: int = 64,          # NxN matrices of float32 (4 bytes)
    base_A: int = 0x20_0000,
    base_B: int = 0x30_0000,
    base_C: int = 0x40_0000,
) -> Trace:
    """
    Naive O(N³) matrix multiply access pattern.
    A is row-major (good locality), B is column-major (bad locality).
    Models GEMM, neural-net linear layers.
    """
    ELEM = 4  # float32
    trace = []
    for i in range(N):
        for j in range(N):
            for k in range(N):
                # Read A[i][k], B[k][j], Write C[i][j]
                trace.append((base_A + (i * N + k) * ELEM, AccessType.READ))
                trace.append((base_B + (k * N + j) * ELEM, AccessType.READ))
                trace.append((base_C + (i * N + j) * ELEM, AccessType.WRITE))
    return trace


# ──────────────────────────────────────────────
#  5. Mixed / Realistic (Zipfian — hot pages + cold tail)
# ──────────────────────────────────────────────

def zipfian_workload(
    num_accesses: int = 10_000,
    num_pages: int = 256,
    page_size: int = 4096,
    alpha: float = 1.2,
    write_ratio: float = 0.2,
    base_addr: int = 0x50_0000,
    seed: int = SEED,
) -> Trace:
    """
    Zipfian distribution over page IDs — models typical application hot-spot
    behavior (e.g. database buffer pool, OS page cache).
    ~80% of accesses hit ~20% of pages.
    """
    rng = np.random.default_rng(seed)
    # Build Zipf weights
    ranks = np.arange(1, num_pages + 1, dtype=float)
    probs = ranks ** (-alpha)
    probs /= probs.sum()

    r  = _rng(seed)
    pages = rng.choice(num_pages, size=num_accesses, p=probs)
    trace = []
    for pg in pages:
        offset = r.randint(0, page_size - 1) & ~0x3F
        addr   = base_addr + pg * page_size + offset
        atype  = AccessType.WRITE if r.random() < write_ratio else AccessType.READ
        trace.append((addr, atype))
    return trace


# ──────────────────────────────────────────────
#  Registry — easy lookup by name
# ──────────────────────────────────────────────

WORKLOADS = {
    "sequential":      lambda n: sequential_workload(num_accesses=n),
    "looping":         lambda n: looping_workload(num_accesses=n),
    "random":          lambda n: random_workload(num_accesses=n),
    "matrix_multiply": lambda _: matrix_multiply_workload(N=48),
    "zipfian":         lambda n: zipfian_workload(num_accesses=n),
}


def get_workload(name: str, num_accesses: int = 10_000) -> Trace:
    if name not in WORKLOADS:
        raise ValueError(f"Unknown workload '{name}'. Choose from: {list(WORKLOADS)}")
    return WORKLOADS[name](num_accesses)
