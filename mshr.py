"""
mshr.py — Miss Status Holding Register (MSHR) Simulator

MSHRs allow a cache to track multiple outstanding misses simultaneously,
enabling memory-level parallelism (MLP). Without MSHRs, the cache stalls
on every miss until the block returns (blocking cache). With N MSHRs,
up to N misses can be in-flight at once (non-blocking cache).

Model:
  - Simulate a time-stepped execution window
  - Each cycle: attempt to issue new memory accesses
  - Misses consume one MSHR slot; slot freed when data returns
  - Measure: effective throughput (accesses/cycle) vs MSHR count

This models what AMD calls "non-blocking cache" or "lockup-free cache."
Zen4 L1D has 16 MSHRs; L2 has 32.
"""

from dataclasses import dataclass, field
from typing import List, Deque, Optional
from collections import deque
import math

from cache_core import CacheConfig, AccessType
from workloads  import get_workload, Trace


# ──────────────────────────────────────────────
#  MSHR Entry
# ──────────────────────────────────────────────

@dataclass
class MSHREntry:
    addr:          int
    issue_cycle:   int
    return_cycle:  int   # when data arrives back from next level
    merged_count:  int = 1   # how many accesses merged onto this miss


# ──────────────────────────────────────────────
#  MSHR-aware Cache Simulator
# ──────────────────────────────────────────────

class MSHRCache:
    """
    Simulates a non-blocking cache with a fixed number of MSHRs.
    Tracks cycle-by-cycle execution to measure MLP and throughput.

    Parameters
    ----------
    l1_cfg       : L1 cache config
    num_mshrs    : number of MSHR slots (1 = blocking cache)
    miss_penalty : cycles to service a miss (round-trip to next level)
    issue_width  : how many accesses the CPU can issue per cycle (OoO width)
    """

    def __init__(
        self,
        l1_cfg:       CacheConfig,
        num_mshrs:    int = 4,
        miss_penalty: int = 100,   # L1 miss → L2 + partial DRAM
        issue_width:  int = 4,
    ):
        self.cfg          = l1_cfg
        self.num_mshrs    = num_mshrs
        self.miss_penalty = miss_penalty
        self.issue_width  = issue_width

        # Simple LRU tag store
        import math as _m
        nb = (l1_cfg.size_kb * 1024) // l1_cfg.block_size_b
        ways = l1_cfg.associativity
        self.num_sets = max(1, nb // ways)
        self.ways     = ways
        from collections import OrderedDict
        self._sets = [OrderedDict() for _ in range(self.num_sets)]

        # MSHR table: block_addr → MSHREntry
        self._mshrs: dict = {}

        # Stats
        self.total_accesses    = 0
        self.hits              = 0
        self.misses            = 0
        self.stall_cycles      = 0   # cycles spent waiting for MSHR slot
        self.total_cycles      = 0
        self.mshr_merges       = 0   # misses merged into existing MSHR
        self.max_mlp_observed  = 0   # max simultaneous outstanding misses
        self._mlp_samples: List[int] = []

    def _decompose(self, addr: int):
        ob = int(math.log2(self.cfg.block_size_b))
        ib = int(math.log2(self.num_sets)) if self.num_sets > 1 else 0
        idx = (addr >> ob) & ((1 << ib) - 1) if ib else 0
        tag = addr >> (ob + ib)
        return idx, tag

    def _block_addr(self, addr: int) -> int:
        return addr & ~(self.cfg.block_size_b - 1)

    def _cache_lookup(self, addr: int) -> bool:
        idx, tag = self._decompose(addr)
        s = self._sets[idx]
        if tag in s:
            s.move_to_end(tag)
            return True
        return False

    def _cache_insert(self, addr: int):
        idx, tag = self._decompose(addr)
        s = self._sets[idx]
        if len(s) >= self.ways:
            s.popitem(last=False)
        s[tag] = True

    def _retire_completed_mshrs(self, current_cycle: int):
        """Free MSHRs whose data has returned and install blocks."""
        done = [ba for ba, e in self._mshrs.items()
                if e.return_cycle <= current_cycle]
        for ba in done:
            self._cache_insert(ba)
            del self._mshrs[ba]

    def simulate(self, trace: Trace) -> None:
        """
        Cycle-accurate simulation of trace through MSHR cache.
        Uses a sliding window: each cycle issues up to `issue_width` accesses.
        """
        pending: Deque = deque(trace)
        cycle = 0

        while pending or self._mshrs:
            self._retire_completed_mshrs(cycle)

            issued_this_cycle = 0
            stalled = False

            while issued_this_cycle < self.issue_width and pending:
                addr, atype = pending[0]
                self.total_accesses += 1
                ba = self._block_addr(addr)

                if self._cache_lookup(addr):
                    self.hits += 1
                    pending.popleft()
                    issued_this_cycle += 1

                elif ba in self._mshrs:
                    # Miss to same block — merge into existing MSHR
                    self._mshrs[ba].merged_count += 1
                    self.mshr_merges += 1
                    self.misses += 1
                    pending.popleft()
                    issued_this_cycle += 1

                else:
                    # Need a new MSHR slot
                    if len(self._mshrs) >= self.num_mshrs:
                        # All MSHRs full — stall
                        self.stall_cycles += 1
                        stalled = True
                        break
                    else:
                        self.misses += 1
                        self._mshrs[ba] = MSHREntry(
                            addr         = addr,
                            issue_cycle  = cycle,
                            return_cycle = cycle + self.miss_penalty,
                        )
                        pending.popleft()
                        issued_this_cycle += 1

            # Track MLP (outstanding misses this cycle)
            mlp = len(self._mshrs)
            self._mlp_samples.append(mlp)
            if mlp > self.max_mlp_observed:
                self.max_mlp_observed = mlp

            cycle += 1

        self.total_cycles = cycle

    @property
    def hit_rate(self):
        return self.hits / max(1, self.total_accesses)

    @property
    def throughput(self) -> float:
        """Accesses completed per cycle."""
        return self.total_accesses / max(1, self.total_cycles)

    @property
    def avg_mlp(self) -> float:
        return sum(self._mlp_samples) / max(1, len(self._mlp_samples))

    @property
    def effective_ipc(self) -> float:
        """Approximate IPC: throughput × issue_width (memory-bound model)."""
        return min(self.issue_width, self.throughput * self.issue_width)


# ──────────────────────────────────────────────
#  Result + Sweep
# ──────────────────────────────────────────────

@dataclass
class MSHRResult:
    workload:      str
    num_mshrs:     int
    throughput:    float   # accesses / cycle
    avg_mlp:       float
    max_mlp:       int
    stall_cycles:  int
    total_cycles:  int
    hit_rate:      float
    mshr_merges:   int
    effective_ipc: float


def sweep_mshrs(
    mshr_counts:    List[int],
    workload_name:  str,
    l1_cfg:         CacheConfig,
    miss_penalty:   int = 100,
    num_accesses:   int = 10_000,
) -> List[MSHRResult]:
    """Sweep MSHR count and measure throughput + MLP per config."""
    trace   = get_workload(workload_name, num_accesses)
    results = []

    for n in mshr_counts:
        sim = MSHRCache(l1_cfg, num_mshrs=n, miss_penalty=miss_penalty)
        sim.simulate(list(trace))   # pass copy so each run is independent
        results.append(MSHRResult(
            workload      = workload_name,
            num_mshrs     = n,
            throughput    = sim.throughput,
            avg_mlp       = sim.avg_mlp,
            max_mlp       = sim.max_mlp_observed,
            stall_cycles  = sim.stall_cycles,
            total_cycles  = sim.total_cycles,
            hit_rate      = sim.hit_rate,
            mshr_merges   = sim.mshr_merges,
            effective_ipc = sim.effective_ipc,
        ))

    return results


def sweep_mshrs_multi_workload(
    mshr_counts:    List[int],
    workload_names: List[str],
    l1_cfg:         CacheConfig,
    miss_penalty:   int = 100,
    num_accesses:   int = 10_000,
) -> dict:
    """Returns {workload: [MSHRResult per mshr_count]}"""
    return {
        wl: sweep_mshrs(mshr_counts, wl, l1_cfg, miss_penalty, num_accesses)
        for wl in workload_names
    }
