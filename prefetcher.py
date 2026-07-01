"""
prefetcher.py — Stride Prefetcher Simulator
Detects stride patterns in memory accesses and issues prefetch requests
ahead of time to hide DRAM latency. Models what AMD's L2 hardware prefetcher does.

Architecture:
  - RPT (Reference Prediction Table): PC-indexed table tracking stride per load
  - On stride detection: issue N prefetches ahead into the cache
  - Prefetches populate L1 as READ hits; reduce effective miss rate
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, List, Tuple
from cache_core import Cache, AccessType
from simulator import SimResult, CacheConfig, compute_ipc, CacheStats
import time


# ──────────────────────────────────────────────
#  Reference Prediction Table Entry
# ──────────────────────────────────────────────

@dataclass
class RPTEntry:
    last_addr:  int  = 0
    stride:     int  = 0
    state:      str  = "initial"   # initial → transient → steady → no-pred
    confidence: int  = 0           # 0–3; prefetch only when >= 2


# ──────────────────────────────────────────────
#  Stride Prefetcher
# ──────────────────────────────────────────────

class StridePrefetcher:
    """
    Wraps a Cache hierarchy and intercepts every access.
    On stride detection, issues `degree` prefetches ahead.

    Parameters
    ----------
    cache       : L1 Cache (with L2 chained as next_level)
    degree      : how many cache lines to prefetch ahead (1–8)
    rpt_size    : number of entries in the Reference Prediction Table
    """

    def __init__(self, cache: Cache, degree: int = 4, rpt_size: int = 64):
        self.cache    = cache
        self.degree   = degree
        self.rpt_size = rpt_size
        self._rpt:  Dict[int, RPTEntry] = {}

        # Stats
        self.prefetch_issued   = 0
        self.prefetch_useful   = 0    # prefetched line was later accessed
        self.prefetch_useless  = 0    # prefetched line evicted before use
        self._prefetched_addrs = set()

    # ── Main access point ────────────────────────

    def access(self, addr: int, atype: AccessType, pc: int = 0) -> int:
        """
        Process one memory access. Returns latency (cycles).
        pc: simulated program counter (used as RPT index). If 0, use addr as key.
        """
        # Group by 4KB page region — gives stable stride detection
        # without needing a real PC. Each "stream" gets its own RPT slot.
        rpt_key = (addr >> 12) & (self.rpt_size - 1)

        # Check if this was a useful prefetch
        block_addr = addr & ~0x3F   # 64-byte aligned
        if block_addr in self._prefetched_addrs:
            self.prefetch_useful += 1
            self._prefetched_addrs.discard(block_addr)

        # Actual access
        latency = self.cache.access(addr, atype)

        # Update RPT and issue prefetches
        self._update_rpt_and_prefetch(rpt_key, addr)

        return latency

    # ── RPT State Machine ────────────────────────

    def _update_rpt_and_prefetch(self, key: int, addr: int):
        if key not in self._rpt:
            if len(self._rpt) >= self.rpt_size:
                # Evict oldest entry (FIFO)
                self._rpt.pop(next(iter(self._rpt)))
            self._rpt[key] = RPTEntry(last_addr=addr, stride=0, state="initial")
            return

        entry  = self._rpt[key]
        stride = addr - entry.last_addr
        entry.last_addr = addr

        if stride == 0:
            return   # no movement

        # State transitions
        if entry.state == "initial":
            entry.stride = stride
            entry.state  = "transient"
            entry.confidence = 0

        elif entry.state == "transient":
            if stride == entry.stride:
                entry.state      = "steady"
                entry.confidence = 2
            else:
                entry.stride     = stride
                entry.confidence = 0

        elif entry.state == "steady":
            if stride == entry.stride:
                entry.confidence = min(3, entry.confidence + 1)
            else:
                entry.state      = "no-pred"
                entry.confidence = 0
                entry.stride     = stride

        elif entry.state == "no-pred":
            if stride == entry.stride:
                entry.state      = "transient"
                entry.confidence = 1
            else:
                entry.stride = stride

        # Issue prefetches if confident enough
        if entry.confidence >= 2 and entry.stride != 0:
            self._issue_prefetches(addr, entry.stride)

    def _issue_prefetches(self, base_addr: int, stride: int):
        for i in range(1, self.degree + 1):
            pf_addr = base_addr + stride * i
            if pf_addr < 0:
                continue
            block_addr = pf_addr & ~0x3F
            if block_addr not in self._prefetched_addrs:
                # Issue prefetch as a silent READ into cache
                self.cache.access(pf_addr, AccessType.READ)
                self._prefetched_addrs.add(block_addr)
                self.prefetch_issued += 1

    def prefetch_accuracy(self) -> float:
        total = self.prefetch_useful + self.prefetch_useless + \
                max(0, self.prefetch_issued - self.prefetch_useful)
        return self.prefetch_useful / total if total else 0.0

    def prefetch_coverage(self, total_misses: int) -> float:
        return self.prefetch_useful / total_misses if total_misses else 0.0


# ──────────────────────────────────────────────
#  Prefetch Simulation Runner
# ──────────────────────────────────────────────

@dataclass
class PrefetchResult:
    workload:          str
    degree:            int
    with_prefetch:     SimResult
    without_prefetch:  SimResult
    prefetch_issued:   int
    prefetch_useful:   int
    amat_reduction_pct: float
    ipc_improvement_pct: float

    def print_report(self):
        print(f"\n{'═'*60}")
        print(f"  Workload : {self.workload}  |  Prefetch Degree: {self.degree}")
        print(f"{'═'*60}")
        print(f"  {'Metric':<22} {'No Prefetch':>14} {'With Prefetch':>14} {'Δ':>8}")
        print(f"  {'─'*58}")
        wp = self.with_prefetch
        wo = self.without_prefetch
        rows = [
            ("L1 Hit Rate",   f"{wo.l1_stats.hit_rate*100:.2f}%",  f"{wp.l1_stats.hit_rate*100:.2f}%",  ""),
            ("L1 Miss Rate",  f"{wo.l1_stats.miss_rate*100:.2f}%", f"{wp.l1_stats.miss_rate*100:.2f}%", ""),
            ("AMAT (cycles)", f"{wo.amat:.3f}",                    f"{wp.amat:.3f}",
             f"{self.amat_reduction_pct:+.1f}%"),
            ("IPC",           f"{wo.ipc:.3f}",                     f"{wp.ipc:.3f}",
             f"{self.ipc_improvement_pct:+.1f}%"),
        ]
        for label, before, after, delta in rows:
            print(f"  {label:<22} {before:>14} {after:>14} {delta:>8}")
        print(f"\n  Prefetches Issued  : {self.prefetch_issued:,}")
        print(f"  Prefetches Useful  : {self.prefetch_useful:,}")
        acc = self.prefetch_useful / max(1, self.prefetch_issued) * 100
        print(f"  Prefetch Accuracy  : {acc:.1f}%")
        print(f"{'═'*60}")


def run_prefetch_simulation(
    workload_name:  str,
    l1_cfg:         CacheConfig,
    l2_cfg:         CacheConfig,
    degree:         int   = 4,
    num_accesses:   int   = 10_000,
) -> PrefetchResult:
    from workloads import get_workload
    from cache_core import build_hierarchy
    from simulator  import run_simulation

    trace = get_workload(workload_name, num_accesses)

    # ── Without prefetch ──
    result_no_pf = run_simulation(workload_name, l1_cfg, l2_cfg,
                                  num_accesses, trace=trace)

    # ── With prefetch ──
    l1 = build_hierarchy(l1_cfg, l2_cfg)
    pf = StridePrefetcher(l1, degree=degree)

    t0 = time.perf_counter()
    for i, (addr, atype) in enumerate(trace):
        pf.access(addr, atype, pc=i % 256)   # simulate 256 unique PCs
    wall_ms = (time.perf_counter() - t0) * 1000

    amat = l1.amat()
    ipc  = compute_ipc(amat)

    # Build a SimResult for the prefetch run
    from simulator import SimResult as SR
    result_pf = SR(
        workload      = workload_name + "_prefetch",
        l1_cfg        = l1_cfg,
        l2_cfg        = l2_cfg,
        l1_stats      = l1.stats,
        l2_stats      = l1.next_level.stats,
        amat          = amat,
        ipc           = ipc,
        wall_ms       = wall_ms,
        num_accesses  = len(trace),
    )

    amat_delta = (result_no_pf.amat - amat) / result_no_pf.amat * 100
    ipc_delta  = (ipc - result_no_pf.ipc)   / result_no_pf.ipc  * 100

    return PrefetchResult(
        workload             = workload_name,
        degree               = degree,
        with_prefetch        = result_pf,
        without_prefetch     = result_no_pf,
        prefetch_issued      = pf.prefetch_issued,
        prefetch_useful      = pf.prefetch_useful,
        amat_reduction_pct   = amat_delta,
        ipc_improvement_pct  = ipc_delta,
    )
