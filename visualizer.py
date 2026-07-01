"""
visualizer.py — Cache Simulator Results Visualizer
Publication-quality matplotlib charts for AMAT, IPC, hit rates, and sweeps.
"""

import matplotlib
matplotlib.use("Agg")   # headless – safe for all environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import numpy as np
from typing import List, Optional
from pathlib import Path

from simulator import SimResult


# ──────────────────────────────────────────────
#  Theme
# ──────────────────────────────────────────────

PALETTE = {
    "bg":       "#0D1117",
    "panel":    "#161B22",
    "border":   "#30363D",
    "text":     "#E6EDF3",
    "muted":    "#8B949E",
    "accent1":  "#58A6FF",   # blue  — L1 / read
    "accent2":  "#3FB950",   # green — L2 / write
    "accent3":  "#F78166",   # red   — AMAT
    "accent4":  "#D2A8FF",   # purple — IPC
    "accent5":  "#FFA657",   # orange — misc
    "grid":     "#21262D",
}

WORKLOAD_COLORS = {
    "sequential":      PALETTE["accent1"],
    "looping":         PALETTE["accent2"],
    "random":          PALETTE["accent3"],
    "matrix_multiply": PALETTE["accent4"],
    "zipfian":         PALETTE["accent5"],
}


def _apply_theme(fig, axes):
    fig.patch.set_facecolor(PALETTE["bg"])
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        ax.set_facecolor(PALETTE["panel"])
        ax.tick_params(colors=PALETTE["text"], labelsize=9)
        ax.xaxis.label.set_color(PALETTE["text"])
        ax.yaxis.label.set_color(PALETTE["text"])
        ax.title.set_color(PALETTE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["border"])
        ax.grid(color=PALETTE["grid"], linewidth=0.6, linestyle="--", alpha=0.8)
        ax.set_axisbelow(True)


# ──────────────────────────────────────────────
#  1. Workload Comparison Dashboard
# ──────────────────────────────────────────────

def plot_workload_comparison(results: List[SimResult], out_path: str = "workload_comparison.png"):
    """
    4-panel dashboard comparing multiple workloads:
      • L1 / L2 Hit Rate  • AMAT  • IPC  • Miss Rate breakdown
    """
    names   = [r.workload for r in results]
    colors  = [WORKLOAD_COLORS.get(n, PALETTE["accent1"]) for n in names]
    x       = np.arange(len(names))
    w       = 0.38

    fig = plt.figure(figsize=(16, 10), facecolor=PALETTE["bg"])
    fig.suptitle("Cache Hierarchy Performance — Workload Comparison",
                 color=PALETTE["text"], fontsize=15, fontweight="bold", y=0.97)

    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.32,
                             left=0.07, right=0.97, top=0.92, bottom=0.08)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    _apply_theme(fig, axes)

    # ── Panel 1: L1 & L2 Hit Rates ──
    ax = axes[0]
    l1_hr = [r.l1_stats.hit_rate * 100 for r in results]
    l2_hr = [r.l2_stats.hit_rate * 100 for r in results]
    b1 = ax.bar(x - w/2, l1_hr, w, label="L1 Hit Rate", color=PALETTE["accent1"], alpha=0.9)
    b2 = ax.bar(x + w/2, l2_hr, w, label="L2 Hit Rate", color=PALETTE["accent2"], alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Hit Rate (%)"); ax.set_title("L1 / L2 Hit Rates")
    ax.set_ylim(0, 110); ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    _bar_labels(ax, b1, fmt="{:.1f}%", color=PALETTE["accent1"])
    _bar_labels(ax, b2, fmt="{:.1f}%", color=PALETTE["accent2"])
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    # ── Panel 2: AMAT ──
    ax = axes[1]
    amats = [r.amat for r in results]
    bars  = ax.bar(x, amats, width=0.55, color=colors, alpha=0.9, edgecolor=PALETTE["border"])
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("AMAT (cycles)"); ax.set_title("Average Memory Access Time")
    _bar_labels(ax, bars, fmt="{:.2f}", color=PALETTE["text"])

    # ── Panel 3: IPC ──
    ax = axes[2]
    ipcs = [r.ipc for r in results]
    bars = ax.bar(x, ipcs, width=0.55, color=colors, alpha=0.9, edgecolor=PALETTE["border"])
    ax.axhline(y=4.0, color=PALETTE["accent3"], linestyle="--", linewidth=1.2,
               label="Ideal IPC (4.0)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("IPC"); ax.set_title("Effective IPC (with Memory Stalls)")
    ax.set_ylim(0, 5.0)
    _bar_labels(ax, bars, fmt="{:.2f}", color=PALETTE["text"])
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    # ── Panel 4: Miss Rate Stacked ──
    ax = axes[3]
    l1_mr = [r.l1_stats.miss_rate * 100 for r in results]
    l2_mr = [r.l2_stats.miss_rate * 100 for r in results]
    ax.bar(x, l1_mr, 0.55, label="L1 Miss Rate", color=PALETTE["accent3"], alpha=0.9)
    ax.bar(x, l2_mr, 0.55, bottom=l1_mr, label="L2 Miss Rate",
           color=PALETTE["accent5"], alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Miss Rate (%)"); ax.set_title("Miss Rate Breakdown (L1 + L2)")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Saved: {out_path}")


# ──────────────────────────────────────────────
#  2. L1 Size Sweep
# ──────────────────────────────────────────────

def plot_size_sweep(results: List[SimResult], out_path: str = "size_sweep.png"):
    """Line plots of AMAT + IPC + L1 hit rate vs L1 cache size."""
    sizes  = [r.l1_cfg.size_kb for r in results]
    amats  = [r.amat            for r in results]
    ipcs   = [r.ipc             for r in results]
    hr_l1  = [r.l1_stats.hit_rate * 100 for r in results]
    hr_l2  = [r.l2_stats.hit_rate * 100 for r in results]
    wl     = results[0].workload if results else ""

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=PALETTE["bg"])
    fig.suptitle(f"L1 Size Sweep  |  Workload: {wl}",
                 color=PALETTE["text"], fontsize=13, fontweight="bold")
    _apply_theme(fig, axes)

    _line_plot(axes[0], sizes, amats,  "L1 Size (KB)", "AMAT (cycles)",
               "AMAT vs L1 Size", PALETTE["accent3"], marker="o")

    _line_plot(axes[1], sizes, ipcs,   "L1 Size (KB)", "IPC",
               "IPC vs L1 Size",  PALETTE["accent4"], marker="s")

    # Hit rates for both levels
    axes[2].plot(sizes, hr_l1, color=PALETTE["accent1"], marker="o", linewidth=2,
                 markersize=7, label="L1")
    axes[2].plot(sizes, hr_l2, color=PALETTE["accent2"], marker="s", linewidth=2,
                 markersize=7, linestyle="--", label="L2")
    axes[2].set_xlabel("L1 Size (KB)", color=PALETTE["text"])
    axes[2].set_ylabel("Hit Rate (%)",  color=PALETTE["text"])
    axes[2].set_title("Hit Rate vs L1 Size", color=PALETTE["text"])
    axes[2].yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    axes[2].legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
                   labelcolor=PALETTE["text"], fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Saved: {out_path}")


# ──────────────────────────────────────────────
#  3. Associativity Sweep
# ──────────────────────────────────────────────

def plot_assoc_sweep(results: List[SimResult], out_path: str = "assoc_sweep.png"):
    """Bar plots of AMAT + IPC vs associativity (1/2/4/8/16 ways)."""
    ways  = [r.l1_cfg.associativity for r in results]
    labels = [f"{w}-way\n({'DM' if w==1 else 'SA'})" for w in ways]
    amats  = [r.amat                for r in results]
    ipcs   = [r.ipc                 for r in results]
    hr     = [r.l1_stats.hit_rate * 100 for r in results]
    wl     = results[0].workload if results else ""

    x = np.arange(len(ways))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=PALETTE["bg"])
    fig.suptitle(f"Associativity Sweep  |  Workload: {wl}",
                 color=PALETTE["text"], fontsize=13, fontweight="bold")
    _apply_theme(fig, axes)

    cmap   = plt.cm.plasma
    colors = [cmap(i / max(1, len(ways)-1)) for i in range(len(ways))]

    for ax, data, ylabel, title in zip(
        axes,
        [amats, ipcs, hr],
        ["AMAT (cycles)", "IPC", "L1 Hit Rate (%)"],
        ["AMAT vs Associativity", "IPC vs Associativity", "L1 Hit Rate vs Associativity"]
    ):
        bars = ax.bar(x, data, width=0.6, color=colors, edgecolor=PALETTE["border"], alpha=0.9)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(ylabel); ax.set_title(title)
        fmt = "{:.2f}%" if "%" in ylabel else "{:.2f}"
        _bar_labels(ax, bars, fmt=fmt, color=PALETTE["text"])

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Saved: {out_path}")


# ──────────────────────────────────────────────
#  4. AMAT Breakdown (waterfall)
# ──────────────────────────────────────────────

def plot_amat_breakdown(result: SimResult, out_path: str = "amat_breakdown.png"):
    """
    Waterfall chart decomposing AMAT into:
      L1 hit time | L1 miss penalty share | L2 hit time | L2 miss penalty
    """
    l1 = result.l1_cfg
    l2 = result.l2_cfg
    mr1 = result.l1_stats.miss_rate
    mr2 = result.l2_stats.miss_rate

    l1_hit_contrib     = l1.hit_latency * (1 - mr1)
    l1_miss_overhead   = l1.miss_penalty * mr1
    l2_hit_contrib     = l2.hit_latency * mr1 * (1 - mr2)
    dram_contrib       = l2.miss_penalty * mr1 * mr2

    components = ["L1 Hit\nContrib", "L1→L2\nPenalty", "L2 Hit\nContrib", "DRAM\nPenalty"]
    values     = [l1_hit_contrib, l1_miss_overhead, l2_hit_contrib, dram_contrib]
    colors_wf  = [PALETTE["accent2"], PALETTE["accent5"], PALETTE["accent1"], PALETTE["accent3"]]

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=PALETTE["bg"])
    fig.suptitle(f"AMAT Breakdown  |  {result.workload}  |  AMAT={result.amat:.3f} cycles",
                 color=PALETTE["text"], fontsize=12, fontweight="bold")
    _apply_theme(fig, [ax])

    running = 0
    for i, (comp, val, col) in enumerate(zip(components, values, colors_wf)):
        ax.bar(i, val, bottom=running, color=col, width=0.5,
               edgecolor=PALETTE["border"], alpha=0.9)
        ax.text(i, running + val / 2, f"{val:.3f}", ha="center", va="center",
                fontsize=10, fontweight="bold", color="white")
        running += val

    ax.set_xticks(range(len(components)))
    ax.set_xticklabels(components, fontsize=10)
    ax.set_ylabel("Cycles (contribution to AMAT)")
    ax.set_title(f"Total AMAT: {result.amat:.3f} cycles", color=PALETTE["muted"], fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Saved: {out_path}")


# ──────────────────────────────────────────────
#  5. IPC Heatmap (size × associativity)
# ──────────────────────────────────────────────

def plot_ipc_heatmap(
    results_grid: List[List[SimResult]],
    size_labels:  List[str],
    way_labels:   List[str],
    workload:     str,
    out_path:     str = "ipc_heatmap.png",
):
    """Heatmap of IPC over a 2D grid of (L1 size) × (associativity)."""
    data = np.array([[r.ipc for r in row] for row in results_grid])

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=PALETTE["bg"])
    fig.suptitle(f"IPC Heatmap (L1 Size × Associativity)  |  {workload}",
                 color=PALETTE["text"], fontsize=13, fontweight="bold")
    _apply_theme(fig, [ax])

    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=data.min(), vmax=data.max())
    ax.set_xticks(range(len(way_labels))); ax.set_xticklabels(way_labels)
    ax.set_yticks(range(len(size_labels))); ax.set_yticklabels(size_labels)
    ax.set_xlabel("Associativity (ways)"); ax.set_ylabel("L1 Cache Size")

    for i in range(len(size_labels)):
        for j in range(len(way_labels)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="black" if data[i, j] > (data.max()*0.6) else "white")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("IPC", color=PALETTE["text"])
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text"])
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=PALETTE["text"])

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Saved: {out_path}")


# ──────────────────────────────────────────────
#  6. Replacement Policy Comparison
# ──────────────────────────────────────────────

def plot_replacement_comparison(
    policy_results: dict,          # { "LRU": [SimResult,...], "FIFO": [...], ... }
    workload_names: List[str],
    out_path: str = "replacement_comparison.png",
):
    """
    Grouped bar chart: for each workload, show AMAT side-by-side per policy.
    Second panel: L1 hit rate per policy per workload.
    Third panel: IPC per policy per workload.
    """
    policies   = list(policy_results.keys())
    n_wl       = len(workload_names)
    n_pol      = len(policies)
    x          = np.arange(n_wl)
    bar_w      = 0.25
    pol_colors = [PALETTE["accent1"], PALETTE["accent3"], PALETTE["accent5"]]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=PALETTE["bg"])
    fig.suptitle("Replacement Policy Comparison  (LRU vs FIFO vs Random)",
                 color=PALETTE["text"], fontsize=14, fontweight="bold")
    _apply_theme(fig, axes)

    metrics = [
        ([r.amat                   for r in policy_results[p]] for p in policies),
        ([r.l1_stats.hit_rate*100  for r in policy_results[p]] for p in policies),
        ([r.ipc                    for r in policy_results[p]] for p in policies),
    ]
    ylabels = ["AMAT (cycles)", "L1 Hit Rate (%)", "IPC"]
    titles  = ["AMAT by Replacement Policy",
                "L1 Hit Rate by Replacement Policy",
                "IPC by Replacement Policy"]

    for ax, (ylabel, title) in zip(axes, zip(ylabels, titles)):
        for i, (policy, color) in enumerate(zip(policies, pol_colors)):
            if ylabel == "AMAT (cycles)":
                vals = [r.amat for r in policy_results[policy]]
            elif "Hit" in ylabel:
                vals = [r.l1_stats.hit_rate * 100 for r in policy_results[policy]]
            else:
                vals = [r.ipc for r in policy_results[policy]]

            offset = (i - n_pol / 2 + 0.5) * bar_w
            bars = ax.bar(x + offset, vals, bar_w, label=policy,
                          color=color, alpha=0.88, edgecolor=PALETTE["border"])
            _bar_labels(ax, bars,
                        fmt="{:.1f}%" if "%" in ylabel else "{:.2f}",
                        color=color, fontsize=7)

        ax.set_xticks(x)
        ax.set_xticklabels(workload_names, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if "%" in ylabel:
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
                  labelcolor=PALETTE["text"], fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Saved: {out_path}")


# ──────────────────────────────────────────────
#  7. Prefetcher Impact Chart
# ──────────────────────────────────────────────

def plot_prefetch_impact(prefetch_results: list, out_path: str = "prefetch_impact.png"):
    """
    Side-by-side: AMAT and IPC before/after prefetch, per workload.
    Third panel: prefetch accuracy per workload.
    """
    workloads  = [r.workload for r in prefetch_results]
    x          = np.arange(len(workloads))
    w          = 0.35

    amat_before = [r.without_prefetch.amat          for r in prefetch_results]
    amat_after  = [r.with_prefetch.amat             for r in prefetch_results]
    ipc_before  = [r.without_prefetch.ipc           for r in prefetch_results]
    ipc_after   = [r.with_prefetch.ipc              for r in prefetch_results]
    accuracy    = [r.prefetch_useful / max(1, r.prefetch_issued) * 100
                   for r in prefetch_results]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=PALETTE["bg"])
    fig.suptitle("Stride Prefetcher Impact — AMAT & IPC Before vs After",
                 color=PALETTE["text"], fontsize=14, fontweight="bold")
    _apply_theme(fig, axes)

    # Panel 1 — AMAT
    ax = axes[0]
    b1 = ax.bar(x - w/2, amat_before, w, label="No Prefetch",
                color=PALETTE["accent3"], alpha=0.85, edgecolor=PALETTE["border"])
    b2 = ax.bar(x + w/2, amat_after,  w, label="With Prefetch",
                color=PALETTE["accent2"], alpha=0.85, edgecolor=PALETTE["border"])
    ax.set_xticks(x); ax.set_xticklabels(workloads, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("AMAT (cycles)"); ax.set_title("AMAT: Before vs After Prefetch")
    _bar_labels(ax, b1, fmt="{:.1f}", color=PALETTE["accent3"], fontsize=7)
    _bar_labels(ax, b2, fmt="{:.1f}", color=PALETTE["accent2"], fontsize=7)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    # Panel 2 — IPC
    ax = axes[1]
    b1 = ax.bar(x - w/2, ipc_before, w, label="No Prefetch",
                color=PALETTE["accent3"], alpha=0.85, edgecolor=PALETTE["border"])
    b2 = ax.bar(x + w/2, ipc_after,  w, label="With Prefetch",
                color=PALETTE["accent2"], alpha=0.85, edgecolor=PALETTE["border"])
    ax.set_xticks(x); ax.set_xticklabels(workloads, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("IPC"); ax.set_title("IPC: Before vs After Prefetch")
    _bar_labels(ax, b1, fmt="{:.3f}", color=PALETTE["accent3"], fontsize=7)
    _bar_labels(ax, b2, fmt="{:.3f}", color=PALETTE["accent2"], fontsize=7)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    # Panel 3 — Prefetch Accuracy
    ax = axes[2]
    colors = [PALETTE["accent2"] if a >= 50 else PALETTE["accent5"] if a >= 25
              else PALETTE["accent3"] for a in accuracy]
    bars = ax.bar(x, accuracy, 0.55, color=colors, alpha=0.88,
                  edgecolor=PALETTE["border"])
    ax.axhline(50, color=PALETTE["muted"], linestyle="--", linewidth=1,
               label="50% accuracy line")
    ax.set_xticks(x); ax.set_xticklabels(workloads, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Prefetch Accuracy (%)"); ax.set_title("Prefetch Accuracy per Workload")
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    _bar_labels(ax, bars, fmt="{:.1f}%", color=PALETTE["text"], fontsize=8)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Saved: {out_path}")


# ──────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────

def _bar_labels(ax, bars, fmt="{:.2f}", color="white", fontsize=8):
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01 * ax.get_ylim()[1],
                fmt.format(h), ha="center", va="bottom",
                color=color, fontsize=fontsize, fontweight="bold",
            )


def _line_plot(ax, x, y, xlabel, ylabel, title, color, marker="o"):
    ax.plot(x, y, color=color, marker=marker, linewidth=2.2,
            markersize=8, markerfacecolor="white", markeredgecolor=color, markeredgewidth=2)
    ax.fill_between(x, y, alpha=0.12, color=color)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)


# ──────────────────────────────────────────────
#  8. Write Policy Comparison
# ──────────────────────────────────────────────

def plot_write_policy(write_results: list, workload_names: list,
                      out_path: str = "write_policy.png"):
    """
    3-panel chart: bandwidth consumed, writebacks, and AMAT
    for write-back vs write-through across workloads.
    """
    wb_bw   = [r.bandwidth_bytes / 1024 for r in write_results if r.policy == "write_back"]
    wt_bw   = [r.bandwidth_bytes / 1024 for r in write_results if r.policy == "write_through"]
    wb_amat = [r.sim.amat              for r in write_results if r.policy == "write_back"]
    wt_amat = [r.sim.amat              for r in write_results if r.policy == "write_through"]
    wb_backs= [r.sim.l1_stats.writebacks for r in write_results if r.policy == "write_back"]
    wt_hits = [r.write_hits            for r in write_results if r.policy == "write_through"]

    x = np.arange(len(workload_names))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=PALETTE["bg"])
    fig.suptitle("Write Policy: Write-Back vs Write-Through",
                 color=PALETTE["text"], fontsize=14, fontweight="bold")
    _apply_theme(fig, axes)

    # Panel 1 — Memory Bus Bandwidth
    ax = axes[0]
    b1 = ax.bar(x - w/2, wb_bw, w, label="Write-Back",
                color=PALETTE["accent1"], alpha=0.88, edgecolor=PALETTE["border"])
    b2 = ax.bar(x + w/2, wt_bw, w, label="Write-Through",
                color=PALETTE["accent3"], alpha=0.88, edgecolor=PALETTE["border"])
    ax.set_xticks(x); ax.set_xticklabels(workload_names, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Bandwidth (KB)"); ax.set_title("Memory Bus Write Traffic")
    _bar_labels(ax, b1, fmt="{:.1f}", color=PALETTE["accent1"], fontsize=7)
    _bar_labels(ax, b2, fmt="{:.1f}", color=PALETTE["accent3"], fontsize=7)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    # Panel 2 — Writebacks vs Write-Through propagations
    ax = axes[1]
    b1 = ax.bar(x - w/2, wb_backs, w, label="WB: Dirty Evictions",
                color=PALETTE["accent1"], alpha=0.88, edgecolor=PALETTE["border"])
    b2 = ax.bar(x + w/2, wt_hits,  w, label="WT: Store Propagations",
                color=PALETTE["accent3"], alpha=0.88, edgecolor=PALETTE["border"])
    ax.set_xticks(x); ax.set_xticklabels(workload_names, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Count"); ax.set_title("Writeback / Propagation Events")
    _bar_labels(ax, b1, fmt="{:.0f}", color=PALETTE["accent1"], fontsize=7)
    _bar_labels(ax, b2, fmt="{:.0f}", color=PALETTE["accent3"], fontsize=7)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    # Panel 3 — AMAT comparison
    ax = axes[2]
    b1 = ax.bar(x - w/2, wb_amat, w, label="Write-Back",
                color=PALETTE["accent1"], alpha=0.88, edgecolor=PALETTE["border"])
    b2 = ax.bar(x + w/2, wt_amat, w, label="Write-Through",
                color=PALETTE["accent3"], alpha=0.88, edgecolor=PALETTE["border"])
    ax.set_xticks(x); ax.set_xticklabels(workload_names, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("AMAT (cycles)"); ax.set_title("AMAT: Write-Back vs Write-Through")
    _bar_labels(ax, b1, fmt="{:.1f}", color=PALETTE["accent1"], fontsize=7)
    _bar_labels(ax, b2, fmt="{:.1f}", color=PALETTE["accent3"], fontsize=7)
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Saved: {out_path}")


# ──────────────────────────────────────────────
#  9. Inclusion Policy Comparison
# ──────────────────────────────────────────────

def plot_inclusion_policy(inclusion_results: dict, workload_names: list,
                          out_path: str = "inclusion_policy.png"):
    """
    3-panel: L2 hit rate, AMAT, and effective capacity for inclusive vs exclusive.
    """
    inc_l2hr  = [inclusion_results[wl][0].l2_hit_rate * 100 for wl in workload_names]
    exc_l2hr  = [inclusion_results[wl][1].l2_hit_rate * 100 for wl in workload_names]
    inc_amat  = [inclusion_results[wl][0].amat             for wl in workload_names]
    exc_amat  = [inclusion_results[wl][1].amat             for wl in workload_names]
    inc_cap   = [inclusion_results[wl][0].effective_cap_kb for wl in workload_names]
    exc_cap   = [inclusion_results[wl][1].effective_cap_kb for wl in workload_names]

    x = np.arange(len(workload_names))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=PALETTE["bg"])
    fig.suptitle("Inclusion Policy: Inclusive vs Exclusive L2  (AMD Zen uses Exclusive)",
                 color=PALETTE["text"], fontsize=13, fontweight="bold")
    _apply_theme(fig, axes)

    panels = [
        (inc_l2hr, exc_l2hr, "L2 Hit Rate (%)",      "L2 Hit Rate", True),
        (inc_amat, exc_amat, "AMAT (cycles)",         "AMAT",        False),
        (inc_cap,  exc_cap,  "Effective Capacity (KB)","Usable Cache Capacity", False),
    ]

    for ax, (inc_vals, exc_vals, ylabel, title, is_pct) in zip(axes, panels):
        b1 = ax.bar(x - w/2, inc_vals, w, label="Inclusive",
                    color=PALETTE["accent5"], alpha=0.88, edgecolor=PALETTE["border"])
        b2 = ax.bar(x + w/2, exc_vals, w, label="Exclusive",
                    color=PALETTE["accent2"], alpha=0.88, edgecolor=PALETTE["border"])
        ax.set_xticks(x); ax.set_xticklabels(workload_names, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel(ylabel); ax.set_title(title)
        if is_pct:
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        fmt = "{:.1f}%" if is_pct else "{:.1f}"
        _bar_labels(ax, b1, fmt=fmt, color=PALETTE["accent5"], fontsize=7)
        _bar_labels(ax, b2, fmt=fmt, color=PALETTE["accent2"], fontsize=7)
        ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
                  labelcolor=PALETTE["text"], fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Saved: {out_path}")


# ──────────────────────────────────────────────
#  10. MSHR Throughput & MLP
# ──────────────────────────────────────────────

def plot_mshr_sweep(mshr_data: dict, mshr_counts: list,
                    out_path: str = "mshr_sweep.png"):
    """
    3-panel: throughput vs MSHR count (per workload), avg MLP, stall cycles.
    mshr_data: {workload: [MSHRResult per mshr_count]}
    """
    workloads = list(mshr_data.keys())
    colors    = [PALETTE["accent1"], PALETTE["accent2"],
                 PALETTE["accent3"], PALETTE["accent4"], PALETTE["accent5"]]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=PALETTE["bg"])
    fig.suptitle("MSHR Count vs Performance  (Non-Blocking Cache / Memory-Level Parallelism)",
                 color=PALETTE["text"], fontsize=12, fontweight="bold")
    _apply_theme(fig, axes)

    # Panel 1 — Throughput (accesses/cycle)
    ax = axes[0]
    for wl, col in zip(workloads, colors):
        ys = [r.throughput for r in mshr_data[wl]]
        ax.plot(mshr_counts, ys, color=col, marker="o", linewidth=2,
                markersize=7, label=wl)
        ax.fill_between(mshr_counts, ys, alpha=0.07, color=col)
    ax.set_xlabel("MSHR Count"); ax.set_ylabel("Throughput (accesses/cycle)")
    ax.set_title("Cache Throughput vs MSHR Count")
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=7)

    # Panel 2 — Average MLP
    ax = axes[1]
    for wl, col in zip(workloads, colors):
        ys = [r.avg_mlp for r in mshr_data[wl]]
        ax.plot(mshr_counts, ys, color=col, marker="s", linewidth=2,
                markersize=7, label=wl, linestyle="--")
        ax.fill_between(mshr_counts, ys, alpha=0.07, color=col)
    ax.set_xlabel("MSHR Count"); ax.set_ylabel("Avg Outstanding Misses")
    ax.set_title("Memory-Level Parallelism (MLP)")
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=7)

    # Panel 3 — Stall cycles (diminishing with more MSHRs)
    ax = axes[2]
    for wl, col in zip(workloads, colors):
        ys = [r.stall_cycles for r in mshr_data[wl]]
        ax.plot(mshr_counts, ys, color=col, marker="^", linewidth=2,
                markersize=7, label=wl)
        ax.fill_between(mshr_counts, ys, alpha=0.07, color=col)
    ax.set_xlabel("MSHR Count"); ax.set_ylabel("Stall Cycles")
    ax.set_title("Stall Cycles vs MSHR Count")
    ax.legend(facecolor=PALETTE["panel"], edgecolor=PALETTE["border"],
              labelcolor=PALETTE["text"], fontsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Saved: {out_path}")
