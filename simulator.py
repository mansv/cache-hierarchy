"""
simulator.py — Simulation Runner + IPC Model
Runs traces through the cache hierarchy and computes AMAT, IPC, and full stats.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict
import time

from cache_core import Cache, CacheConfig, CacheStats, AccessType, build_hierarchy, ReplacementPolicy, WritePolicy
from workloads import get_workload, Trace


# ──────────────────────────────────────────────
#  IPC Model
# ──────────────────────────────────────────────
#
#  Simplified in-order / OoO pipeline model:
#
#    Base IPC (no stalls)        = IPC_BASE
#    Memory stall cycles/inst    = MPI × (AMAT − 1)   [subtract 1 ideal cycle]
#    Effective CPI               = (1/IPC_BASE) + mem_stall_cpi
#    Effective IPC               = 1 / Effective_CPI
#
#  MPI  = Memory accesses Per Instruction (workload characteristic)
#  AMAT is from the cache hierarchy.
# ──────────────────────────────────────────────

IPC_BASE = 4.0     # ideal OoO IPC (no memory stalls)
MPI      = 0.35    # ~35% of instructions touch memory (typical mixed workload)


def compute_ipc(amat: float) -> float:
    """Return effective IPC given AMAT."""
    ideal_cpi   = 1.0 / IPC_BASE
    mem_stall   = MPI * max(0, amat - 1)
    eff_cpi     = ideal_cpi + mem_stall
    return 1.0 / eff_cpi


# ──────────────────────────────────────────────
#  Result Container
# ──────────────────────────────────────────────

@dataclass
class SimResult:
    workload:    str
    l1_cfg:      CacheConfig
    l2_cfg:      CacheConfig
    l1_stats:    CacheStats
    l2_stats:    CacheStats
    amat:        float
    ipc:         float
    wall_ms:     float       # real elapsed time for benchmarking
    num_accesses: int

    # ── Convenience ──────────────────────────────

    def print_report(self):
        SEP = "─" * 60
        print(f"\n{'═'*60}")
        print(f"  Workload : {self.workload}")
        print(f"  L1       : {self.l1_cfg.size_kb}KB  {self.l1_cfg.associativity}-way  "
              f"({self.l1_cfg.replacement.value})")
        print(f"  L2       : {self.l2_cfg.size_kb}KB  {self.l2_cfg.associativity}-way  "
              f"({self.l2_cfg.replacement.value})")
        print(f"{'═'*60}")
        for stats in [self.l1_stats, self.l2_stats]:
            s = stats.summary()
            print(f"\n  [{s['name']}]")
            print(f"  Accesses : {s['accesses']:>10,}")
            print(f"  Hits     : {s['hits']:>10,}  ({s['hit_rate_%']:.2f}%)")
            print(f"  Misses   : {s['misses']:>10,}  ({s['miss_rate_%']:.2f}%)")
            print(f"  Evictions: {s['evictions']:>10,}  |  Writebacks: {s['writebacks']:>10,}")
        print(f"\n{SEP}")
        print(f"  AMAT     : {self.amat:.3f}  cycles")
        print(f"  IPC      : {self.ipc:.3f}")
        print(f"  Runtime  : {self.wall_ms:.1f} ms  ({self.num_accesses:,} accesses)")
        print(SEP)

    def to_dict(self) -> dict:
        return {
            "workload":        self.workload,
            "l1_size_kb":      self.l1_cfg.size_kb,
            "l1_ways":         self.l1_cfg.associativity,
            "l2_size_kb":      self.l2_cfg.size_kb,
            "l2_ways":         self.l2_cfg.associativity,
            "l1_hit_rate":     self.l1_stats.hit_rate,
            "l2_hit_rate":     self.l2_stats.hit_rate,
            "l1_miss_rate":    self.l1_stats.miss_rate,
            "l2_miss_rate":    self.l2_stats.miss_rate,
            "amat":            self.amat,
            "ipc":             self.ipc,
            "l1_accesses":     self.l1_stats.accesses,
            "l2_accesses":     self.l2_stats.accesses,
            "l1_evictions":    self.l1_stats.evictions,
            "l2_evictions":    self.l2_stats.evictions,
        }


# ──────────────────────────────────────────────
#  Core Runner
# ──────────────────────────────────────────────

def run_simulation(
    workload_name:  str,
    l1_cfg:         CacheConfig,
    l2_cfg:         CacheConfig,
    num_accesses:   int = 10_000,
    trace:          Optional[Trace] = None,
) -> SimResult:
    """
    Run one simulation and return a SimResult.
    Pass an explicit `trace` to skip generation, or leave None to auto-generate.
    """
    if trace is None:
        trace = get_workload(workload_name, num_accesses)

    l1 = build_hierarchy(l1_cfg, l2_cfg)
    l2 = l1.next_level

    t0 = time.perf_counter()
    for addr, atype in trace:
        l1.access(addr, atype)
    wall_ms = (time.perf_counter() - t0) * 1000

    amat = l1.amat()
    ipc  = compute_ipc(amat)

    return SimResult(
        workload      = workload_name,
        l1_cfg        = l1_cfg,
        l2_cfg        = l2_cfg,
        l1_stats      = l1.stats,
        l2_stats      = l2.stats,
        amat          = amat,
        ipc           = ipc,
        wall_ms       = wall_ms,
        num_accesses  = len(trace),
    )


# ──────────────────────────────────────────────
#  Sweep Experiments
# ──────────────────────────────────────────────

def sweep_l1_size(
    sizes_kb:       List[int],
    workload_name:  str,
    base_l1:        CacheConfig,
    l2_cfg:         CacheConfig,
    num_accesses:   int = 10_000,
) -> List[SimResult]:
    """Vary L1 size, keep everything else constant."""
    results = []
    trace   = get_workload(workload_name, num_accesses)
    for kb in sizes_kb:
        cfg = CacheConfig(
            name          = f"L1_{kb}KB",
            size_kb       = kb,
            block_size_b  = base_l1.block_size_b,
            associativity = base_l1.associativity,
            hit_latency   = base_l1.hit_latency,
            miss_penalty  = base_l1.miss_penalty,
            replacement   = base_l1.replacement,
            write_policy  = base_l1.write_policy,
        )
        results.append(run_simulation(workload_name, cfg, l2_cfg,
                                      num_accesses, trace=trace))
    return results


def sweep_associativity(
    ways_list:      List[int],
    workload_name:  str,
    base_l1:        CacheConfig,
    l2_cfg:         CacheConfig,
    num_accesses:   int = 10_000,
) -> List[SimResult]:
    """Vary L1 associativity (1=DM, 2, 4, 8, 16...)."""
    results = []
    trace   = get_workload(workload_name, num_accesses)
    for ways in ways_list:
        cfg = CacheConfig(
            name          = f"L1_{ways}way",
            size_kb       = base_l1.size_kb,
            block_size_b  = base_l1.block_size_b,
            associativity = ways,
            hit_latency   = base_l1.hit_latency,
            miss_penalty  = base_l1.miss_penalty,
            replacement   = base_l1.replacement,
            write_policy  = base_l1.write_policy,
        )
        results.append(run_simulation(workload_name, cfg, l2_cfg,
                                      num_accesses, trace=trace))
    return results


def sweep_replacement_policies(
    policies:       List[ReplacementPolicy],
    workload_names: List[str],
    base_l1:        CacheConfig,
    l2_cfg:         CacheConfig,
    num_accesses:   int = 10_000,
) -> dict:
    """
    For each (policy, workload) pair, run a simulation.
    Returns dict: { policy_name: [SimResult, ...] } one result per workload.
    """

    results = {}
    for policy in policies:
        cfg = CacheConfig(
            name          = f"L1_{policy.value}",
            size_kb       = base_l1.size_kb,
            block_size_b  = base_l1.block_size_b,
            associativity = base_l1.associativity,
            hit_latency   = base_l1.hit_latency,
            miss_penalty  = base_l1.miss_penalty,
            replacement   = policy,
            write_policy  = base_l1.write_policy,
        )
        results[policy.value] = [
            run_simulation(wl, cfg, l2_cfg, num_accesses)
            for wl in workload_names
        ]
    return results


def sweep_workloads(
    workload_names: List[str],
    l1_cfg:         CacheConfig,
    l2_cfg:         CacheConfig,
    num_accesses:   int = 10_000,
) -> List[SimResult]:
    """Run the same cache config across multiple workloads."""
    return [
        run_simulation(wl, l1_cfg, l2_cfg, num_accesses)
        for wl in workload_names
    ]


# ──────────────────────────────────────────────
#  Write Policy Bandwidth Stats Container
# ──────────────────────────────────────────────

@dataclass
class WritePolicyResult:
    workload:       str
    policy:         str
    sim:            SimResult
    wb_traffic:     int   # bytes written back to next level
    wt_traffic:     int   # bytes written through on every store hit
    total_writes:   int
    write_hits:     int
    write_misses:   int

    @property
    def bandwidth_bytes(self) -> int:
        return self.wb_traffic + self.wt_traffic

    def summary_row(self) -> dict:
        return {
            "workload":       self.workload,
            "policy":         self.policy,
            "write_hits":     self.write_hits,
            "write_misses":   self.write_misses,
            "writebacks":     self.sim.l1_stats.writebacks,
            "bandwidth_KB":   round(self.bandwidth_bytes / 1024, 2),
            "amat":           round(self.sim.amat, 3),
            "ipc":            round(self.sim.ipc, 3),
        }


def sweep_write_policies(
    workload_names: List[str],
    base_l1:        CacheConfig,
    l2_cfg:         CacheConfig,
    num_accesses:   int = 10_000,
) -> List[WritePolicyResult]:
    """
    Run each workload under both write-back and write-through.
    Computes memory bus bandwidth consumed by each policy.
    """
    from workloads import get_workload
    results = []
    BLOCK   = base_l1.block_size_b

    for wl in workload_names:
        trace = get_workload(wl, num_accesses)
        for policy in [WritePolicy.WRITE_BACK, WritePolicy.WRITE_THROUGH]:
            cfg = CacheConfig(
                name          = f"L1_{policy.value}",
                size_kb       = base_l1.size_kb,
                block_size_b  = base_l1.block_size_b,
                associativity = base_l1.associativity,
                hit_latency   = base_l1.hit_latency,
                miss_penalty  = base_l1.miss_penalty,
                replacement   = base_l1.replacement,
                write_policy  = policy,
            )
            sim = run_simulation(wl, cfg, l2_cfg, num_accesses, trace=trace)

            # Write-back: traffic = writebacks × block_size (dirty evictions only)
            wb_traffic = sim.l1_stats.writebacks * BLOCK if policy == WritePolicy.WRITE_BACK else 0

            # Write-through: traffic = every write hit propagates a full block
            wt_traffic = sim.l1_stats.write_hits * BLOCK if policy == WritePolicy.WRITE_THROUGH else 0

            results.append(WritePolicyResult(
                workload     = wl,
                policy       = policy.value,
                sim          = sim,
                wb_traffic   = wb_traffic,
                wt_traffic   = wt_traffic,
                total_writes = sim.l1_stats.writes,
                write_hits   = sim.l1_stats.write_hits,
                write_misses = sim.l1_stats.write_misses,
            ))
    return results
