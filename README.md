# Cache Hierarchy Performance Simulator

A cycle-accurate cache hierarchy simulator written in Python, modelling a two-level (L1/L2) cache system with configurable size, associativity, replacement policy, and write policy. Measures AMAT, hit/miss rates, IPC impact, memory-level parallelism, and prefetch effectiveness across five synthetic workloads. Produces ten publication-quality charts covering every major cache design axis.

Built as a CPU Performance Architecture project targeting AMD Zen-class microarchitecture design points.

---

## Why This Project Exists

Cache hierarchy design is one of the highest-leverage decisions in CPU microarchitecture. A poorly sized L1 can cost 10× in effective IPC; a wrong inclusion policy wastes capacity; too few MSHRs stall the pipeline even when bandwidth is available. This simulator makes those tradeoffs visible and measurable.

Every design point in the default configuration is modelled after **AMD Zen4**:
- L1D: 32 KB, 8-way set-associative, 4-cycle hit latency, write-back
- L2: 512 KB, 8-way, 12-cycle hit latency, exclusive policy
- L1 MSHRs: 16 (swept from 1→32 in the MSHR experiment)

---

## Architecture

```
cache-hierarchy/
├── cache_core.py        # CacheBlock, CacheSet, Cache, CacheConfig — core physics
├── workloads.py         # 5 synthetic trace generators
├── simulator.py         # Run engine, IPC model, all sweep functions
├── prefetcher.py        # RPT-based stride prefetcher
├── inclusion_policy.py  # Inclusive vs exclusive L2 simulator
├── mshr.py              # Non-blocking cache / MSHR cycle model
├── visualizer.py        # 10 matplotlib chart functions
├── main.py              # Orchestrates all 10 experiments
└── results/             # Output PNG charts (generated on run)
```

### Core Design

**Address decomposition** (`cache_core.py`):
```
| TAG | INDEX | BLOCK OFFSET |
```
- Block offset bits = log2(block_size)
- Index bits = log2(num_sets)
- Tag = remaining upper bits

**Set-associative LRU** is implemented using Python's `OrderedDict` — move-to-end on hit gives O(1) LRU update, popitem(last=False) gives O(1) eviction. FIFO and Random replacement are also supported.

**AMAT formula** (applied recursively across levels):
```
AMAT = Hit_Time + Miss_Rate × (Miss_Penalty + AMAT_next_level)
```

**IPC model**:
```
Effective_CPI = (1 / IPC_base) + MPI × max(0, AMAT − 1)
Effective_IPC = 1 / Effective_CPI
```
Where `IPC_base = 4.0` (OoO superscalar baseline) and `MPI = 0.35` (memory accesses per instruction, typical mixed workload).

---

## Workloads

| Workload | Access Pattern | Models |
|---|---|---|
| `sequential` | Stride-8 linear scan | memcpy, video encode, stream processing |
| `looping` | Random within 8 KB working set | Inner-loop hot data, tight kernels |
| `random` | Uniform random over 512 KB | Linked-list traversal, hash tables |
| `matrix_multiply` | Naive O(N³) GEMM (N=48) | Neural-net linear layers, BLAS |
| `zipfian` | Zipf α=1.2 over 256 pages | Database buffer pool, OS page cache |

The Zipfian workload is the most realistic — roughly 80% of accesses hit 20% of pages, matching typical application hot-spot behavior.

---

## Experiments & Results

### 1. Workload Comparison (`workload_comparison.png`)

**What it shows:** 4-panel dashboard — L1/L2 hit rates, AMAT, IPC, miss rate breakdown — for all five workloads on the baseline Zen4-equivalent config.

**Key findings:**

| Workload | L1 Hit Rate | AMAT (cycles) | IPC |
|---|---|---|---|
| matrix_multiply | 99.87% | 4.54 | 0.672 |
| looping | 99.15% | 7.62 | 0.390 |
| sequential | 87.50% | 38.0 | 0.076 |
| zipfian | 42.28% | 111.8 | 0.026 |
| random | 6.03% | 167.5 | 0.017 |

The **37× AMAT gap** between matrix_multiply (4.54 cycles) and random (167.5 cycles) illustrates the roofline: once the working set exceeds L2 capacity, IPC collapses toward the DRAM latency wall regardless of cache size. The architectural response is prefetching and deeper OoO windows, not larger caches.

---

### 2. L1 Size Sweep (`size_sweep.png`)

**What it shows:** AMAT, IPC, and L1/L2 hit rates as L1 size sweeps from 4 KB → 256 KB on the random workload.

**Key finding:** There is a clear knee in the AMAT and IPC curves around 32–64 KB. Beyond 64 KB, gains are marginal relative to the area and power cost of a larger L1. This reproduces the classical cache sizing result and validates why AMD's Zen4 chose 32 KB — it sits right at the inflection point of the area-efficiency curve.

Note: L2 hit rate slightly *decreases* as L1 grows — a larger L1 handles more hits itself, so fewer requests reach L2, giving L2 less opportunity to warm up.

---

### 3. Associativity Sweep (`assoc_sweep.png`)

**What it shows:** AMAT, IPC, and L1 hit rate as associativity sweeps 1-way (direct-mapped) → 2 → 4 → 8 → 16-way on the Zipfian workload.

**Key finding:** The biggest jump is from 1-way → 2-way → 4-way, where conflict misses are eliminated. Beyond 8-way, returns are diminishing — the hot pages in the Zipfian distribution no longer alias to the same set. This validates the industry consensus that **4–8 way is the sweet spot** for L1. Zen4 uses 8-way L1D; going to 16-way would cost tag-comparison logic for near-zero hit rate improvement.

---

### 4. AMAT Breakdown (`amat_breakdown.png`)

**What it shows:** Waterfall chart decomposing total AMAT into four contributions — L1 hit contribution, L1→L2 miss penalty, L2 hit contribution, and DRAM penalty — for the random workload.

**Key finding:** DRAM penalty dominates the waterfall. With only 6% L1 hit rate and 62% L2 hit rate on random, 37% of all accesses reach DRAM at 200 cycles each. The L1 hit contribution is nearly invisible. This is the visual argument for hardware prefetching — the goal is to make the DRAM bar shrink by issuing fetches before the CPU needs the data.

---

### 5. IPC Heatmap (`ipc_heatmap.png`)

**What it shows:** 2D heatmap of IPC over a grid of L1 sizes (8/16/32/64 KB) × associativity (1/2/4/8-way) on the matrix_multiply workload.

**Key finding:** Size has more impact than associativity for matrix_multiply. Going from 8 KB → 64 KB at fixed associativity gives a larger IPC gain than going from 1-way → 8-way at fixed size. The bottom-right corner (64 KB, 8-way) is the optimal design point in this sweep. This is exactly the kind of design-space exploration done during pre-silicon microarchitecture studies.

---

### 6. Replacement Policy Comparison (`replacement_comparison.png`)

**What it shows:** AMAT, L1 hit rate, and IPC for LRU vs FIFO vs Random replacement across all five workloads.

**Key finding:** For most workloads on an 8-way cache, the three policies are close — enough associativity means conflict misses are rare regardless of policy. The gap opens on **zipfian and random**, where LRU outperforms Random by retaining hot pages. This justifies why hardware implements pseudo-LRU (tree-PLRU) rather than true LRU — it's cheaper in silicon and captures most of LRU's benefit. True random replacement is never used in practice.

---

### 7. Prefetch Impact (`prefetch_impact.png`)

**What it shows:** AMAT and IPC before vs after enabling a stride prefetcher (degree=4), plus prefetch accuracy per workload.

**The prefetcher** uses a Reference Prediction Table (RPT) with a 4-state confidence FSM (initial → transient → steady → no-pred). Prefetches are only issued when confidence ≥ 2 (steady state), which prevents speculative pollution on irregular access streams.

**Key findings:**

| Workload | AMAT Before | AMAT After | IPC Improvement | Accuracy |
|---|---|---|---|---|
| sequential | 38.0 | 21.1 | **+81.7%** | 100% |
| matrix_multiply | 4.54 | 4.57 | −0.7% | 99.8% |
| looping | 7.62 | 7.78 | −2.2% | 76.9% |
| zipfian | 111.8 | 111.4 | +0.4% | 74.6% |
| random | 167.5 | 167.1 | +0.2% | ~0% |

The prefetcher is **surgical** — near-perfect on sequential, zero benefit on random (no stride to detect). The slight regression on matrix_multiply is **cache pollution**: the prefetcher floods L1 with B-matrix column elements that aren't reused before eviction. This is exactly why Zen4's prefetcher includes a confidence-based throttle and pollution detector to disable prefetching when it causes net harm.

---

### 8. Write Policy (`write_policy.png`)

**What it shows:** Memory bus write traffic (KB), writeback/propagation event counts, and AMAT for write-back vs write-through across all five workloads.

**Key finding:** Write-through generates up to **8× more bus traffic** on write-heavy workloads. Every store hit under write-through immediately propagates a full 64-byte block downstream. Write-back defers this to eviction time, so only dirty evictions generate traffic. Write-through also provides no AMAT benefit since the CPU doesn't stall on the propagation (it's fire-and-forget), but the bandwidth cost on the L1→L2 bus is severe. This is why every modern out-of-order CPU L1D is write-back. Write-through is only used in embedded cores where cache coherence simplicity matters more than bandwidth.

---

### 9. Inclusion Policy (`inclusion_policy.png`)

**What it shows:** L2 hit rate, AMAT, and effective usable cache capacity for inclusive vs exclusive L2.

**How they differ:**
- **Inclusive L2:** every block in L1 must also exist in L2 (superset). L2 wastes `L1_size` worth of capacity as a shadow copy. On L2 eviction, must back-invalidate from L1.
- **Exclusive L2:** L1 and L2 hold disjoint sets. L1 evictions go to L2 as victims. Effective combined capacity = L1_size + L2_size.

**Key finding:** Inclusive L2 with a 32 KB L1 and 512 KB L2 wastes ~6% of L2 as shadow. Exclusive L2 provides full 544 KB of usable capacity. On workloads with working sets between 32 KB and 544 KB (zipfian, matrix_multiply), exclusive shows meaningfully higher L2 hit rates and lower AMAT. **AMD chose exclusive L2 in Zen for exactly this reason** — maximizing effective capacity without increasing die area.

---

### 10. MSHR Sweep (`mshr_sweep.png`)

**What it shows:** Cache throughput (accesses/cycle), average Memory-Level Parallelism (MLP = average outstanding misses), and stall cycles — all as MSHR count sweeps from 1 → 2 → 4 → 8 → 16 → 32.

**What MSHRs do:** A blocking cache (1 MSHR) stalls the entire pipeline on every miss until data returns. A non-blocking cache with N MSHRs can track N simultaneous outstanding misses, allowing the CPU to continue issuing subsequent accesses — this is Memory-Level Parallelism (MLP).

**Key findings:**
- Stall cycles drop sharply from 1→4 MSHRs, then flatten. The knee is at 8–16.
- Throughput and MLP mirror this — massive gains in the 1→8 range.
- Random workload (highest miss rate) benefits most; looping barely changes (rarely misses).
- Beyond 16 MSHRs, returns are negligible — the bottleneck shifts from MSHR availability to memory bandwidth.

This validates **Zen4's choice of 16 L1D MSHRs** — sitting exactly at the diminishing-returns knee. Adding more MSHRs beyond 16 would cost significant CAM (content-addressable memory) area for near-zero throughput improvement.

---

## Setup & Run

**Requirements:** Python 3.11 or 3.12 recommended. Python 3.14 has known matplotlib compatibility issues.

```bash
# Clone
git clone https://github.com/<your-username>/cache-hierarchy.git
cd cache-hierarchy

# Install dependencies
pip install matplotlib numpy

# Run all 10 experiments (generates results/ folder with all charts)
python main.py
```

Output charts are saved to `results/`. Runtime is approximately 30–60 seconds depending on hardware.

**Run a single experiment:**
```python
from cache_core import CacheConfig, ReplacementPolicy
from simulator  import run_simulation

l1 = CacheConfig(name="L1", size_kb=32, associativity=8, hit_latency=4, miss_penalty=12)
l2 = CacheConfig(name="L2", size_kb=512, associativity=8, hit_latency=12, miss_penalty=200)

result = run_simulation("random", l1, l2, num_accesses=10_000)
result.print_report()
```

---

## Design Decisions & Tradeoffs

**Why Python over C/SystemVerilog?** The goal is design-space exploration and visualization, not gate-level accuracy. Python's `OrderedDict` gives O(1) LRU with zero boilerplate, and matplotlib makes the results immediately presentable. A C implementation would be 100× faster but produce the same architectural conclusions.

**Why synthetic traces instead of real PIN/Valgrind traces?** Synthetic traces give full control over locality characteristics — you can precisely dial in the working set size, stride, and hot-spot distribution. This makes the cause-effect relationship between access pattern and cache behavior transparent, which is the pedagogical point.

**AMAT model limitation:** The recursive AMAT formula assumes serial miss handling. In a real OoO processor with MSHRs, parallel misses reduce effective AMAT. The MSHR experiment in `mshr.py` models this separately with a cycle-accurate stall model.

---

## Skills Demonstrated

- Set-associative cache modelling (tag/index/offset decomposition, LRU/FIFO/Random replacement)
- AMAT computation across a two-level hierarchy
- IPC degradation modelling under memory pressure
- Stride prefetcher design (RPT state machine, confidence-based throttle)
- Inclusive vs exclusive cache inclusion policy simulation
- Non-blocking cache / MSHR modelling with cycle-accurate MLP measurement
- Write-back vs write-through bandwidth analysis
- Python dataclasses, OrderedDict, numpy, matplotlib

---

## References

- Hennessy & Patterson, *Computer Architecture: A Quantitative Approach*, 6th ed. — Chapter 2 (Memory Hierarchy)
- AMD, *Software Optimization Guide for AMD EPYC 9004 Series Processors* (Zen4 microarchitecture details)
- Jouppi, N.P. (1990). *Improving direct-mapped cache performance by the addition of a small fully-associative cache and prefetch buffers.* ISCA '90.
- Chen & Baer (1995). *Effective hardware-based data prefetching for high-performance processors.* IEEE TC.
