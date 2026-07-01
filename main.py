"""
main.py — Cache Hierarchy Performance Simulator
Entry point: runs all experiments and generates all output charts.

Usage:
    python main.py

Output (in ./results/):
    workload_comparison.png  — 4-panel dashboard across 5 workloads
    size_sweep.png           — AMAT/IPC/hit-rate vs L1 size
    assoc_sweep.png          — AMAT/IPC/hit-rate vs associativity
    amat_breakdown.png       — AMAT waterfall for the worst-case workload
    ipc_heatmap.png          — IPC over size × associativity grid
"""

from pathlib import Path
import json

from cache_core import CacheConfig, ReplacementPolicy, WritePolicy
from simulator  import (
    run_simulation, sweep_l1_size, sweep_associativity, sweep_workloads,
    sweep_replacement_policies, sweep_write_policies,
)
from visualizer import (
    plot_workload_comparison, plot_size_sweep,
    plot_assoc_sweep, plot_amat_breakdown, plot_ipc_heatmap,
    plot_replacement_comparison, plot_prefetch_impact,
    plot_write_policy, plot_inclusion_policy, plot_mshr_sweep,
)
from prefetcher       import run_prefetch_simulation
from inclusion_policy import run_inclusion_sweep
from mshr             import sweep_mshrs_multi_workload

# ──────────────────────────────────────────────
#  Output directory
# ──────────────────────────────────────────────

OUT = Path("results")
OUT.mkdir(exist_ok=True)


# ──────────────────────────────────────────────
#  Default Cache Configs (AMD Zen-inspired baselines)
# ──────────────────────────────────────────────

DEFAULT_L1 = CacheConfig(
    name          = "L1",
    size_kb       = 32,
    block_size_b  = 64,
    associativity = 8,          # Zen4 L1D is 8-way
    hit_latency   = 4,          # cycles
    miss_penalty  = 12,         # L1 miss → L2 penalty
    replacement   = ReplacementPolicy.LRU,
    write_policy  = WritePolicy.WRITE_BACK,
)

DEFAULT_L2 = CacheConfig(
    name          = "L2",
    size_kb       = 512,
    block_size_b  = 64,
    associativity = 8,          # Zen4 L2 is 8-way
    hit_latency   = 12,
    miss_penalty  = 200,        # L2 miss → DRAM (~200 cycles)
    replacement   = ReplacementPolicy.LRU,
    write_policy  = WritePolicy.WRITE_BACK,
)

ALL_WORKLOADS = ["sequential", "looping", "random", "matrix_multiply", "zipfian"]
NUM_ACCESSES  = 15_000


# ──────────────────────────────────────────────
#  Experiment 1 — Workload Comparison
# ──────────────────────────────────────────────

print("\n[1/5] Running workload comparison...")
wl_results = sweep_workloads(ALL_WORKLOADS, DEFAULT_L1, DEFAULT_L2, NUM_ACCESSES)
for r in wl_results:
    r.print_report()

plot_workload_comparison(wl_results, out_path=str(OUT / "workload_comparison.png"))


# ──────────────────────────────────────────────
#  Experiment 2 — L1 Size Sweep (on worst workload)
# ──────────────────────────────────────────────

print("\n[2/5] Running L1 size sweep (random workload)...")
SIZE_SWEEP = [4, 8, 16, 32, 64, 128, 256]
size_results = sweep_l1_size(SIZE_SWEEP, "random", DEFAULT_L1, DEFAULT_L2, NUM_ACCESSES)
plot_size_sweep(size_results, out_path=str(OUT / "size_sweep.png"))


# ──────────────────────────────────────────────
#  Experiment 3 — Associativity Sweep
# ──────────────────────────────────────────────

print("\n[3/5] Running associativity sweep (zipfian workload)...")
WAYS_SWEEP = [1, 2, 4, 8, 16]
assoc_results = sweep_associativity(WAYS_SWEEP, "zipfian", DEFAULT_L1, DEFAULT_L2, NUM_ACCESSES)
plot_assoc_sweep(assoc_results, out_path=str(OUT / "assoc_sweep.png"))


# ──────────────────────────────────────────────
#  Experiment 4 — AMAT Breakdown (worst workload)
# ──────────────────────────────────────────────

print("\n[4/5] Computing AMAT breakdown (random workload)...")
worst = next(r for r in wl_results if r.workload == "random")
plot_amat_breakdown(worst, out_path=str(OUT / "amat_breakdown.png"))


# ──────────────────────────────────────────────
#  Experiment 5 — IPC Heatmap (size × associativity)
# ──────────────────────────────────────────────

print("\n[5/5] Building IPC heatmap (matrix_multiply)...")
SIZES_HM = [8, 16, 32, 64]
WAYS_HM  = [1, 2, 4, 8]

grid = []
for kb in SIZES_HM:
    row = []
    for ways in WAYS_HM:
        cfg = CacheConfig(
            name=f"L1_{kb}KB_{ways}w", size_kb=kb, block_size_b=64,
            associativity=ways, hit_latency=4, miss_penalty=12,
        )
        row.append(run_simulation("matrix_multiply", cfg, DEFAULT_L2, NUM_ACCESSES))
    grid.append(row)

plot_ipc_heatmap(
    grid,
    size_labels=[f"{kb}KB" for kb in SIZES_HM],
    way_labels =[f"{w}-way" for w in WAYS_HM],
    workload   ="matrix_multiply",
    out_path   =str(OUT / "ipc_heatmap.png"),
)


# ──────────────────────────────────────────────
#  Experiment 6 — Replacement Policy Comparison
# ──────────────────────────────────────────────

print("\n[6/7] Running replacement policy comparison...")
from cache_core import ReplacementPolicy
POLICIES = [ReplacementPolicy.LRU, ReplacementPolicy.FIFO, ReplacementPolicy.RAND]

policy_results = sweep_replacement_policies(
    policies       = POLICIES,
    workload_names = ALL_WORKLOADS,
    base_l1        = DEFAULT_L1,
    l2_cfg         = DEFAULT_L2,
    num_accesses   = NUM_ACCESSES,
)
plot_replacement_comparison(
    policy_results,
    workload_names = ALL_WORKLOADS,
    out_path       = str(OUT / "replacement_comparison.png"),
)


# ──────────────────────────────────────────────
#  Experiment 7 — Prefetch Simulator
# ──────────────────────────────────────────────

print("\n[7/7] Running stride prefetcher experiments...")
# Run prefetch on workloads where stride detection makes sense
PF_WORKLOADS = ["sequential", "looping", "matrix_multiply", "zipfian", "random"]
pf_results = []
for wl in PF_WORKLOADS:
    r = run_prefetch_simulation(wl, DEFAULT_L1, DEFAULT_L2,
                                degree=4, num_accesses=NUM_ACCESSES)
    r.print_report()
    pf_results.append(r)

plot_prefetch_impact(pf_results, out_path=str(OUT / "prefetch_impact.png"))


# ──────────────────────────────────────────────
#  Experiment 8 — Write Policy Comparison
# ──────────────────────────────────────────────

print("\n[8/10] Running write policy comparison...")
wp_results = sweep_write_policies(
    workload_names = ALL_WORKLOADS,
    base_l1        = DEFAULT_L1,
    l2_cfg         = DEFAULT_L2,
    num_accesses   = NUM_ACCESSES,
)
plot_write_policy(
    wp_results,
    workload_names = ALL_WORKLOADS,
    out_path       = str(OUT / "write_policy.png"),
)


# ──────────────────────────────────────────────
#  Experiment 9 — Inclusive vs Exclusive L2
# ──────────────────────────────────────────────

print("\n[9/10] Running inclusive vs exclusive L2...")
inclusion_results = run_inclusion_sweep(
    workload_names = ALL_WORKLOADS,
    l1_cfg         = DEFAULT_L1,
    l2_cfg         = DEFAULT_L2,
    num_accesses   = NUM_ACCESSES,
)
plot_inclusion_policy(
    inclusion_results,
    workload_names = ALL_WORKLOADS,
    out_path       = str(OUT / "inclusion_policy.png"),
)


# ──────────────────────────────────────────────
#  Experiment 10 — MSHR Sweep
# ──────────────────────────────────────────────

print("\n[10/10] Running MSHR sweep...")
MSHR_COUNTS  = [1, 2, 4, 8, 16, 32]
MSHR_WL      = ["sequential", "random", "looping", "zipfian"]

mshr_data = sweep_mshrs_multi_workload(
    mshr_counts    = MSHR_COUNTS,
    workload_names = MSHR_WL,
    l1_cfg         = DEFAULT_L1,
    miss_penalty   = 100,
    num_accesses   = NUM_ACCESSES,
)
plot_mshr_sweep(
    mshr_data,
    mshr_counts = MSHR_COUNTS,
    out_path    = str(OUT / "mshr_sweep.png"),
)


# ──────────────────────────────────────────────
#  Summary JSON
# ──────────────────────────────────────────────

summary = [r.to_dict() for r in wl_results]
with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n{'═'*60}")
print(f"  All experiments complete. Charts saved to: {OUT.resolve()}/")
print(f"{'═'*60}\n")
