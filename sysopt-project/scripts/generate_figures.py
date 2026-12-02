#!/usr/bin/env python3
"""Render four publication figures from Phase 1–3 archives."""

import argparse
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from evidence import (CASES, CASE_LABELS, Evidence, FA2_SPLITS, KINDS, LLAMA, MODULE_LABELS,
                      MODULES, PROFILE_CASES, PROFILE_STAGES, QWEN, ROOT, STAGES, change)


BLUE = "#146E90"
ORANGE = "#AB4C21"
GREEN = "#35745A"
PURPLE = "#75548E"
INK = "#172C3A"
GREY = "#536570"
PALE = "#DFE8EC"
COLORS = (BLUE, ORANGE, GREEN)
FA_NAMES = ("Auto", *FA2_SPLITS[1:])
PROFILE_NAMES = ("Qwen W2", "Qwen W3", "Llama W3")
FORMAT_THOUSANDS = FuncFormatter(lambda value, _: f"{value:,.0f}")


def theme():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": PALE, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.color": GREY, "ytick.color": GREY, "xtick.major.size": 0,
                         "ytick.major.size": 0, "axes.axisbelow": True, "axes.grid": True,
                         "axes.grid.axis": "y", "grid.color": PALE, "grid.linewidth": 0.7,
                         "legend.frameon": False, "pdf.fonttype": 42})


def panels(title, left, right, size=(13.2, 4.7)):
    fig, axes = plt.subplots(1, 2, figsize=size, layout="constrained")
    fig.suptitle(title, fontsize=15, fontweight="bold", x=0.02, ha="left")
    for axis, label, name in zip(axes, ("A", "B"), (left, right)):
        axis.set_title(f"{label}   {name}", loc="left", pad=10, fontsize=11.5)
    return fig, axes


def fig1(data):
    fig, axes = panels("End-to-end offline throughput on one H800", "Qwen3-0.6B", "Llama-3.1-8B")
    for ax, model, workloads in zip(axes, ("qwen", "llama"), (QWEN, LLAMA)):
        labels = [f"S{i}" for i in range(len(STAGES))] + ["vLLM\n0.30.0"]
        prep = model == "qwen"
        if prep:
            labels.insert(0, "Eager")
        for j, (w, color) in enumerate(zip(workloads, COLORS)):
            t = [data.throughput((model, w), stage) for stage in (*STAGES, "vllm")]
            from_baseline = change(t[0], t[-2])
            from_vllm = change(t[-1], t[-2])
            if prep:
                t.insert(0, data.baseline["nano", "eager", w[:2]])
            x = np.arange(len(t)) + (j - (len(workloads) - 1) / 2) * 0.24
            bars = ax.bar(x, t, width=0.21, color=color, label=f"{w[:2]}")
            bars[-1].set_alpha(0.38)
            bars[-2].set_edgecolor(INK)
            bars[-2].set_linewidth(0.8)
            ax.text(0.015, 0.96 - j * 0.072,
                    f"{w[:2]}    {from_baseline:+.1f}% vs S0    |    {from_vllm:+.1f}% vs vLLM",
                    color=color, transform=ax.transAxes, fontsize=9, va="top", weight="bold")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.29)
        ax.yaxis.set_major_formatter(FORMAT_THOUSANDS)
        ax.set_ylabel("Output tokens/s")
        ax.legend(loc="lower left", bbox_to_anchor=(0, -0.25), ncols=3, borderaxespad=0)
    return fig


def fig2(data):
    fig, (ax, side) = panels("GPU activity before and after optimization",
                             "S4 to S6 kernel time", "Phase 1 to S4 timeline")
    width = 0.32
    x = np.arange(len(PROFILE_CASES))
    for i, stage in enumerate(PROFILE_STAGES):
        before = [data.profile(case, PROFILE_STAGES[0]) for case in PROFILE_CASES]
        rows = [data.profile(case, stage) for case in PROFILE_CASES]
        location = x + (i - 0.5) * (width + 0.025)
        bottom = np.zeros(len(PROFILE_CASES))
        for key, name, color in (("decode", "Decode attention", BLUE),
                                 ("norm_rope_activation_store", "Norm / RoPE / SiLU / KV store", ORANGE)):
            values = [row[key]["time_ns"] / 1e6 for row in rows]
            ax.bar(location, values, width=width, bottom=bottom, color=color,
                   alpha=(0.44, 1)[i], label=name if i else None)
            if i:
                for pos, base, val, prev in zip(location, bottom, values, before):
                    ax.text(pos, base + val / 2, f"{change(prev[key]['time_ns'] / 1e6, val):+.1f}%",
                            ha="center", va="center", color="white", fontsize=8.5, weight="bold")
            bottom += values
        for pos, upper in zip(location, bottom):
            ax.text(pos, upper + 32, ("S4", "S6")[i], ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.06)
    ax.set_xticks(x, PROFILE_NAMES)
    ax.set_ylabel("Summed GPU kernel time (ms)")
    ax.yaxis.set_major_formatter(FORMAT_THOUSANDS)
    ax.legend(loc="lower left", bbox_to_anchor=(0, -0.2), ncols=2, borderaxespad=0)
    right = side.twinx()
    right.grid(False)
    right.spines["right"].set_visible(True)
    for j, w in enumerate(QWEN[1:]):
        idle, copies = zip(*(data.timeline(w, stage) for stage in ("Phase 1", "S4")))
        xx = np.arange(2) + 2.7 * j
        side.plot(xx, idle, color=BLUE, marker="o", lw=2, label="GPU idle" if j == 0 else None)
        right.plot(xx, copies, color=ORANGE, marker="s", lw=2, ls="--",
                   label="H2D copies" if j == 0 else None)
        for at, (pct, count) in enumerate(zip(idle, copies)):
            w3_before = j == 1 and at == 0
            idle_offset, idle_align = ((-8, -4), "right") if w3_before else ((8, 9), "left")
            copy_y = 8 if w3_before else -14
            side.annotate(f"{pct:.1f}%", (xx[at], pct), xytext=idle_offset, ha=idle_align,
                          textcoords="offset points", color=BLUE, fontsize=9)
            right.annotate(f"{count:,}", (xx[at], count), xytext=(8, copy_y),
                           textcoords="offset points", color=ORANGE, fontsize=9)
    side.set_xlim(-0.36, 4.42)
    side.set_ylim(0, 27)
    right.set_ylim(0, 2050)
    side.set_ylabel("Idle share of profiled window (%)", color=BLUE)
    right.set_ylabel("H2D copies", color=ORANGE)
    right.yaxis.set_major_formatter(FORMAT_THOUSANDS)
    side.set_xticks((0, 1, 2.7, 3.7), ("W2\nPhase 1", "W2\nS4", "W3\nPhase 1", "W3\nS4"))
    side.legend(side.lines[:1] + right.lines[:1], ["GPU idle", "H2D copies"],
                loc="lower left", bbox_to_anchor=(0, -0.2), ncols=2, borderaxespad=0)
    return fig


def fig3(data):
    fig, (ax, fa) = panels("AI-assisted Split-KV decode search on W3",
                            "Triton search trajectory", "FlashAttention-2 split-count sweep")
    for model, color, marker, name, shift in zip(
            ("qwen", "llama"), COLORS, ("o", "s"), ("Qwen3-0.6B", "Llama-3.1-8B"), (11, -18)):
        rounds = [data.tune_round(model, n) for n in range(1, 5)]
        rates = [float(row["effective_gbs"]) for row in rounds]
        ax.plot(range(1, 5), rates, color=color, marker=marker, lw=2, label=name)
        for x, (row, rate) in enumerate(zip(rounds, rates), 1):
            label = f"{rate:,.0f}"
            if x == 4:
                label += f" ({float(row['peak_percent']):.1f}%)"
            ax.annotate(label, (x, rate), xytext=(0, shift), textcoords="offset points",
                        ha="center", color=color, fontsize=8.5)
        fa_values = [float(data.tune(model, "fa2", n, "w3")["effective_gbs"]) for n in FA2_SPLITS]
        fa.plot(FA_NAMES, fa_values, marker=marker, color=color, lw=2, label=name)
        fa.axhline(rates[-1], color=color, linestyle="--", linewidth=1.2, alpha=0.72)
    ax.set_xticks(range(1, 5), ("R1\nSIMT", "R2\nMMA", "R3\nSplit sweep", "R4\nSelected"))
    ax.set_xlim(0.72, 4.44)
    fa.set_xlabel("FA2 split count")
    fa.text(0.97, 0.1, "Dashed lines: selected Triton", transform=fa.transAxes, ha="right", color=GREY)
    for panel in (ax, fa):
        panel.set_ylim(0, max(float(data.tune_round(m, 4)["effective_gbs"])
                             for m in ("qwen", "llama")) * 1.25)
        panel.set_ylabel("Effective logical KV bandwidth (GB/s)")
        panel.yaxis.set_major_formatter(FORMAT_THOUSANDS)
    ax.legend(loc="lower right")
    ax.text(0.0, -0.2, "R1–R3: original round timing. R4 and FA2: complete replay.",
            transform=ax.transAxes, color=GREY, fontsize=9)
    return fig


def fig4(data):
    tp_rows = list(data.tp_rows())
    pair = "pair omitted"
    if tp_rows:
        gpu0, gpu1, link = data.gpu_pair()
        pair = f"GPU {gpu0} + {gpu1}, {link} link"
    fig, (ax, zax) = panels("Tensor parallelism and formal verification",
                             f"Qwen3-0.6B TP=2 on H800 ({pair})", "Z3 checks by module")
    x = np.arange(len(tp_rows))
    for j, (name, color) in enumerate(zip(("S0", "S6 + FastIPC + NUMA (NCCL)", "vLLM 0.30.0"),
                                          (GREY, BLUE, "#A1B8C4"))):
        if tp_rows:
            values = [row[j] for row in tp_rows]
            bars = ax.bar(x + (j - 1) * 0.22, values, width=0.2, color=color, label=name)
            labels = [f"{value:,.0f}\n({change(row[0], value):+.1f}%)" if j == 1 else f"{value:,.0f}"
                      for row, value in zip(tp_rows, values)]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=8.5)
    if tp_rows:
        ax.set_xticks(x, ("W2", "W3"))
        ax.set_ylabel("Output tokens/s")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        ax.yaxis.set_major_formatter(FORMAT_THOUSANDS)
        ax.legend(loc="upper right")
    else:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "TP=2 was not selected for this run.", ha="center", transform=ax.transAxes)
    gains = [change(data.throughput(case, STAGES[3]), data.throughput(case, "S6_stochastic"))
             for case in CASES]
    ax.text(0.01, -0.16, f"Single-GPU stochastic S3 to S3 + Triton: {min(gains):+.1f}% to {max(gains):+.1f}%",
            transform=ax.transAxes, color=GREY, fontsize=9)
    left = np.zeros(len(MODULES))
    all_labels = ("UNSAT proofs", "SAT mutations (minimal)", "SAT FIFO diagnostics", "SAT allocator trace")
    for kind, color, label in zip(KINDS, (BLUE, ORANGE, PURPLE, GREEN), all_labels):
        values = [data.z3_counts[module, kind] for module in MODULES]
        bars = zax.barh(MODULE_LABELS, values, left=left, color=color, height=0.56,
                        label=f"{sum(values)} {label}")
        zax.bar_label(bars, labels=[str(v) if v else "" for v in values],
                      label_type="center", color="white", fontsize=9, weight="bold")
        left += values
    zax.grid(False)
    zax.grid(axis="x")
    zax.invert_yaxis()
    zax.set_xlim(0, max(left) + 1)
    zax.xaxis.set_major_locator(MaxNLocator(integer=True))
    zax.set_xlabel("Check count")
    zax.legend(loc="lower left", bbox_to_anchor=(0, -0.32), ncols=2, fontsize=8.5, borderaxespad=0)
    if data.replay:
        zax.text(1.0, 1.025, f"{data.replay['passed']}/{data.replay['total']} CLI replays",
                 ha="right", transform=zax.transAxes, color=GREY, fontsize=9)
    return fig


FIGURES = {
    "fig1_e2e_ablation_vs_vllm": fig1,
    "fig2_nsys_bottleneck_shift": fig2,
    "fig3_ai_tuner_trajectory": fig3,
    "fig4_tp2_and_z3_overview": fig4,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures")
    args = parser.parse_args()
    warnings.filterwarnings("error", message=r"Glyph .* missing from .*")
    data = Evidence(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    theme()
    for stem, draw in FIGURES.items():
        fig = draw(data)
        for ext in ("png", "pdf"):
            file = args.output / f"{stem}.{ext}"
            fig.savefig(file, dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
            print(f"Rendered {file}")
        plt.close(fig)


if __name__ == "__main__":
    main()
