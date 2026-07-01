"""
inclusion_policy.py — Inclusive vs Exclusive L2 Simulator

Inclusive L2:  every block in L1 MUST also be in L2.
               → L2 effective capacity = L2_size - L1_size (L1 shadow)
               → On L1 eviction: block stays in L2 (no action)
               → On L2 eviction: must also invalidate from L1 (back-invalidation)

Exclusive L2:  L1 and L2 hold DISJOINT sets of blocks.
               → Effective combined capacity = L1_size + L2_size
               → On L1 eviction: block is installed in L2 (victim cache)
               → On L2 hit: block swapped back to L1
               → AMD Zen uses exclusive L2 — doubles useful capacity

This module simulates both policies and compares effective capacity,
hit rates, and AMAT across workloads.
"""

from dataclasses import dataclass
from typing import List, Optional, Dict
from collections import OrderedDict
import time

from cache_core import CacheConfig, AccessType, ReplacementPolicy, WritePolicy
from workloads  import get_workload, Trace


# ──────────────────────────────────────────────
#  Simple tag-store (used for both policies)
# ──────────────────────────────────────────────

class _SimpleCache:
    """Lightweight LRU tag store — no chaining, just hit/miss tracking."""

    def __init__(self, size_kb: int, block_b: int, ways: int):
        num_blocks = (size_kb * 1024) // block_b
        self.ways      = ways
        self.num_sets  = max(1, num_blocks // ways)
        self.block_b   = block_b
        # sets: list of OrderedDicts {tag: dirty_bool}
        self._sets: List[OrderedDict] = [OrderedDict() for _ in range(self.num_sets)]

        self.hits      = 0
        self.misses    = 0
        self.evictions = 0
        self.writebacks= 0
        self.invalidations = 0   # back-invalidations (inclusive only)

    def _idx_tag(self, addr: int):
        import math
        ob = int(math.log2(self.block_b))
        ib = int(math.log2(self.num_sets)) if self.num_sets > 1 else 0
        idx = (addr >> ob) & ((1 << ib) - 1) if ib else 0
        tag = addr >> (ob + ib)
        return idx, tag

    def lookup(self, addr: int) -> bool:
        idx, tag = self._idx_tag(addr)
        s = self._sets[idx]
        if tag in s:
            s.move_to_end(tag)
            self.hits += 1
            return True
        self.misses += 1
        return False

    def insert(self, addr: int, dirty: bool = False) -> Optional[int]:
        """Insert block; return evicted block addr (or None)."""
        idx, tag = self._idx_tag(addr)
        s = self._sets[idx]
        if tag in s:
            s.move_to_end(tag)
            s[tag] = dirty
            return None
        evicted_addr = None
        if len(s) >= self.ways:
            ev_tag, ev_dirty = next(iter(s.items()))
            del s[ev_tag]
            self.evictions += 1
            if ev_dirty:
                self.writebacks += 1
            # reconstruct evicted address (approximate — tag + idx)
            import math
            ob = int(math.log2(self.block_b))
            ib = int(math.log2(self.num_sets)) if self.num_sets > 1 else 0
            evicted_addr = (ev_tag << (ob + ib)) | (idx << ob)
        s[tag] = dirty
        return evicted_addr

    def invalidate(self, addr: int) -> bool:
        """Remove block if present (back-invalidation). Returns True if found."""
        idx, tag = self._idx_tag(addr)
        s = self._sets[idx]
        if tag in s:
            del s[tag]
            self.invalidations += 1
            return True
        return False

    def contains(self, addr: int) -> bool:
        idx, tag = self._idx_tag(addr)
        return tag in self._sets[idx]

    @property
    def hit_rate(self):
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    @property
    def miss_rate(self):
        return 1.0 - self.hit_rate

    @property
    def accesses(self):
        return self.hits + self.misses


# ──────────────────────────────────────────────
#  Inclusion Policy Simulator
# ──────────────────────────────────────────────

@dataclass
class InclusionResult:
    workload:         str
    policy:           str          # "inclusive" or "exclusive"
    l1_hit_rate:      float
    l2_hit_rate:      float
    amat:             float
    total_accesses:   int
    l2_invalidations: int          # back-invalidations (inclusive only)
    effective_cap_kb: float        # usable combined capacity

    def summary(self):
        return {
            "workload":         self.workload,
            "policy":           self.policy,
            "l1_hit_rate_%":    round(self.l1_hit_rate  * 100, 2),
            "l2_hit_rate_%":    round(self.l2_hit_rate  * 100, 2),
            "amat":             round(self.amat, 3),
            "effective_cap_kb": round(self.effective_cap_kb, 1),
            "l2_invalidations": self.l2_invalidations,
        }


class InclusionPolicySimulator:
    """
    Simulates inclusive and exclusive L2 policies side by side.
    Uses _SimpleCache internally so we can control inter-level behavior.
    """

    def __init__(self, l1_cfg: CacheConfig, l2_cfg: CacheConfig):
        self.l1_cfg = l1_cfg
        self.l2_cfg = l2_cfg

    def _run_inclusive(self, trace: Trace) -> tuple:
        """
        Inclusive: L2 always has a superset of L1.
        Effective L2 capacity = L2_size (but L1_size worth of it is 'shadow').
        On L2 eviction → back-invalidate from L1.
        """
        l1 = _SimpleCache(self.l1_cfg.size_kb, self.l1_cfg.block_size_b,
                          self.l1_cfg.associativity)
        l2 = _SimpleCache(self.l2_cfg.size_kb, self.l2_cfg.block_size_b,
                          self.l2_cfg.associativity)

        total_cycles = 0
        for addr, atype in trace:
            dirty = (atype == AccessType.WRITE)

            if l1.lookup(addr):
                total_cycles += self.l1_cfg.hit_latency
                if dirty:
                    pass  # write-back: mark dirty, stays in L1
            else:
                # L1 miss → check L2
                if l2.lookup(addr):
                    total_cycles += self.l1_cfg.hit_latency + self.l2_cfg.hit_latency
                else:
                    total_cycles += self.l1_cfg.hit_latency + self.l2_cfg.hit_latency + self.l2_cfg.miss_penalty

                # Install in L2 first (inclusive: L2 always has it)
                ev_l2 = l2.insert(addr, dirty=dirty)
                if ev_l2 is not None:
                    l1.invalidate(ev_l2)   # back-invalidation

                # Install in L1
                l1.insert(addr, dirty=dirty)

        amat = total_cycles / max(1, len(trace))
        # Effective capacity: L2 holds L1 shadow too, so usable extra = L2 - L1
        eff_cap = self.l1_cfg.size_kb + max(0, self.l2_cfg.size_kb - self.l1_cfg.size_kb)
        return l1, l2, amat, eff_cap

    def _run_exclusive(self, trace: Trace) -> tuple:
        """
        Exclusive: L1 and L2 are disjoint.
        On L1 eviction → victim goes to L2 (victim cache behavior).
        On L2 hit → swap back to L1.
        Effective capacity = L1_size + L2_size.
        """
        l1 = _SimpleCache(self.l1_cfg.size_kb, self.l1_cfg.block_size_b,
                          self.l1_cfg.associativity)
        l2 = _SimpleCache(self.l2_cfg.size_kb, self.l2_cfg.block_size_b,
                          self.l2_cfg.associativity)

        total_cycles = 0
        for addr, atype in trace:
            dirty = (atype == AccessType.WRITE)

            if l1.lookup(addr):
                total_cycles += self.l1_cfg.hit_latency
            else:
                if l2.lookup(addr):
                    # L2 hit → move block to L1 (swap)
                    total_cycles += self.l1_cfg.hit_latency + self.l2_cfg.hit_latency
                    l2.invalidate(addr)        # remove from L2 (exclusive)
                    ev = l1.insert(addr, dirty=dirty)
                    if ev is not None:
                        l2.insert(ev)          # evicted L1 block → L2
                else:
                    # Full miss → fetch from DRAM
                    total_cycles += (self.l1_cfg.hit_latency +
                                     self.l2_cfg.hit_latency +
                                     self.l2_cfg.miss_penalty)
                    ev = l1.insert(addr, dirty=dirty)
                    if ev is not None:
                        l2.insert(ev)          # evicted L1 block → L2

        amat = total_cycles / max(1, len(trace))
        eff_cap = self.l1_cfg.size_kb + self.l2_cfg.size_kb   # full combined
        return l1, l2, amat, eff_cap

    def run(self, workload_name: str, num_accesses: int = 10_000) -> List[InclusionResult]:
        trace   = get_workload(workload_name, num_accesses)
        results = []

        for policy, runner in [("inclusive", self._run_inclusive),
                                ("exclusive", self._run_exclusive)]:
            l1, l2, amat, eff_cap = runner(trace)
            results.append(InclusionResult(
                workload         = workload_name,
                policy           = policy,
                l1_hit_rate      = l1.hit_rate,
                l2_hit_rate      = l2.hit_rate,
                amat             = amat,
                total_accesses   = l1.accesses,
                l2_invalidations = l2.invalidations,
                effective_cap_kb = eff_cap,
            ))

        return results


def run_inclusion_sweep(
    workload_names: List[str],
    l1_cfg:         CacheConfig,
    l2_cfg:         CacheConfig,
    num_accesses:   int = 10_000,
) -> Dict[str, List[InclusionResult]]:
    """Returns {workload_name: [inclusive_result, exclusive_result]}"""
    sim = InclusionPolicySimulator(l1_cfg, l2_cfg)
    return {wl: sim.run(wl, num_accesses) for wl in workload_names}
