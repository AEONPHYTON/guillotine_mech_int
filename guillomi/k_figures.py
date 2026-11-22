"""A7 figures (matplotlib). Thin plotting layer over the tables built by `k_analysis`; no statistics are computed here
except plain means of columns that already exist.

Palette: five categorical slots validated with the dataviz skill (blue, orange, aqua, yellow, magenta) in the fixed
order small, medium, large, xl, gemma. Contrast of aqua/yellow/magenta against white is below 3:1, so every series also
has its own marker and a direct label at the end of the line (the 'relief' required by the palette rules).
Sequential magnitude (heatmap) uses one hue, light to dark.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from guillomi.k_analysis import K_SERIES, MODELS

COLORS = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
MARKERS = dict(zip(MODELS, ["o", "s", "^", "D", "v"]))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SURFACE = "#fcfcfb"


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")


def _fig(w=7.6, h=4.6, **kw):
    fig, axes = plt.subplots(figsize=(w, h), **kw)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def _label_end(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", color=INK, fontsize=8.5, va="center",
                annotation_clip=False)


def _end_labels(ax, x, ys: dict, min_gap_pt: float = 11.0):
    """Direct labels at the right end of the lines, pushed apart (in points) so close line ends stay readable."""
    ax.figure.canvas.draw()
    scale = 72.0 / ax.figure.dpi
    disp = {m: ax.transData.transform((x, y))[1] * scale for m, y in ys.items()}
    placed = {}
    last = -1e9
    for m in sorted(disp, key=disp.get):
        placed[m] = max(disp[m], last + min_gap_pt)
        last = placed[m]
    for m in ys:
        off = placed[m] - disp[m]
        ax.annotate(m, (x, ys[m]), xytext=(7, off), textcoords="offset points", color=INK, fontsize=8.5,
                    va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="#b9b8b2", lw=0.7, shrinkA=0, shrinkB=0) if abs(off) > 1 else None)


def _save(fig, path: Path):
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def fig_pass_majority(model_k_curve: pd.DataFrame, out: Path):
    """F1: reachability (pass@K) next to findability (majority@K), items out of 30, blocks reading."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, name, title in [(axes[0], "pass_first_token", "pass@K: la soluzione compare almeno una volta"),
                            (axes[1], "majority_win", "majority@K: la soluzione è la risposta più frequente")]:
        for m in MODELS:
            g = model_k_curve[model_k_curve.model == m].sort_values("K")
            ax.fill_between(g.K, g[f"{name}_lo"], g[f"{name}_hi"], color=COLORS[m], alpha=0.15, lw=0)
            ax.plot(g.K, g[f"{name}_items"], color=COLORS[m], lw=1.8, marker=MARKERS[m], ms=4.5, markevery=3, label=m)
        _style(ax, "K (numero di campionamenti)", None, title)
        ax.set_xscale("log")
        ax.set_ylim(-0.5, 31.5)
    axes[0].set_ylabel("item su 30 (media su blocchi, IC 95% bootstrap sugli item)", color=INK2, fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    ends = model_k_curve[model_k_curve.K == model_k_curve.K.max()].set_index("model")
    _end_labels(axes[1], model_k_curve.K.max(),
                {m: ends.loc[m, "majority_win_items"] for m in MODELS})
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    _save(fig, out)


def fig_distinct(item_k: pd.DataFrame, out: Path, ks=None):
    """F2: how many different answers the first K draws contain (mean over items, log-log)."""
    d = item_k.groupby(["model", "K"], as_index=False)["distinct_answers"].mean()
    fig, ax = _fig()
    for m in MODELS:
        g = d[d.model == m].sort_values("K")
        ax.plot(g.K, g.distinct_answers, color=COLORS[m], lw=1.8, marker=MARKERS[m], ms=4.5, markevery=3)
    ax.plot([1, 1e5], [1, 1e5], color=INK2, lw=0.9, ls=":")
    ax.text(30, 55, "ogni risposta diversa", color=INK2, fontsize=8, rotation=33)
    ax.set_xscale("log"), ax.set_yscale("log")
    _style(ax, "K (numero di campionamenti)", "risposte distinte (media sui 30 item)",
           "Quante risposte diverse produce il modello al crescere di K")
    fig.subplots_adjust(right=0.82)
    last = d[d.K == d.K.max()].set_index("model")["distinct_answers"]
    _end_labels(ax, d.K.max(), {m: last[m] for m in MODELS})
    _save(fig, out)


def fig_entropy(item_k: pd.DataFrame, analytic: pd.DataFrame, out: Path):
    """F3: plug-in entropy of the first token estimated from K draws against the analytic value (dashed)."""
    d = item_k.groupby(["model", "K"], as_index=False)["H_first_token_bits"].mean()
    a = analytic.groupby("model")["entropy_bits"].mean()
    fig, ax = _fig()
    for m in MODELS:
        g = d[d.model == m].sort_values("K")
        ax.plot(g.K, g.H_first_token_bits, color=COLORS[m], lw=1.8, marker=MARKERS[m], ms=4.5, markevery=3)
        ax.axhline(a[m], color=COLORS[m], lw=1.0, ls="--", alpha=0.8)
    ax.set_xscale("log")
    _style(ax, "K (numero di campionamenti)", "entropia del primo token (bit, media sui 30 item)",
           "L'entropia stimata dai campioni converge al valore analitico (tratteggio)")
    fig.subplots_adjust(right=0.82)
    _end_labels(ax, d.K.max(), {m: a[m] for m in MODELS})
    _save(fig, out)


def fig_first_hit(analytic: pd.DataFrame, out: Path):
    """F4: draws until the first first-token hit against 1/p (geometric process: they should scatter around y = x)."""
    fig, ax = _fig(6.4, 5.4)
    a = analytic.dropna(subset=["draws_to_first_hit_ft"])
    for m in MODELS:
        g = a[a.model == m]
        ax.scatter(g.expected_draws_to_first_hit, g.draws_to_first_hit_ft, s=34, marker=MARKERS[m], color=COLORS[m],
                   edgecolor=SURFACE, linewidth=0.8, label=m, zorder=3)
    lim = [0.8, 2e5]
    ax.plot(lim, lim, color=INK2, lw=0.9, ls=":")
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(lim), ax.set_ylim(lim)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style(ax, "attesi 1/p (campionamenti)", "campionamenti fino al primo successo (osservati)",
           "Campionamenti fino alla prima soluzione")
    _save(fig, out)


def fig_perplexity_ce(analytic: pd.DataFrame, out: Path):
    """F5: how undecided the model is on the first token (H) against how surprised it is by the solution (-log2 p)."""
    fig, ax = _fig(6.4, 5.4)
    for m in MODELS:
        g = analytic[analytic.model == m]
        ax.scatter(g.entropy_bits, g.cross_entropy_solution_bits, s=34, marker=MARKERS[m], color=COLORS[m],
                   edgecolor=SURFACE, linewidth=0.8, label=m, zorder=3)
    xh, yh = analytic.entropy_bits.max() + 0.8, analytic.cross_entropy_solution_bits.max() + 1
    ax.plot([0, xh], [0, xh], color=INK2, lw=0.9, ls=":")
    ax.set_xlim(0, xh), ax.set_ylim(0, yh)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style(ax, "entropia del primo token H (bit); perplessità = 2^H", "cross-entropy della soluzione, -log2 p (bit)",
           "Incertezza del modello e sorpresa davanti alla soluzione (tratteggio: sorpresa = entropia)")
    _save(fig, out)


def fig_heatmaps(item_k: pd.DataFrame, out: Path, ks=K_SERIES):
    """F6: for every model, item x K, share of blocks in which the solution wins the vote (one hue, light to dark)."""
    items = sorted(item_k.prompt_id.unique())
    fig, axes = plt.subplots(1, 5, figsize=(13, 7.2), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    im = None
    for ax, m in zip(axes, MODELS):
        g = item_k[(item_k.model == m) & item_k.K.isin(ks)].pivot(index="prompt_id", columns="K", values="blk_majority_win")
        g = g.reindex(items)[list(ks)]
        im = ax.imshow(g.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(ks)), [f"{k:,}".replace(",", ".") if k >= 10000 else str(k) for k in ks],
                      rotation=60, fontsize=8, color=INK2)
        ax.set_title(m, fontsize=10, color=INK, loc="left")
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(items)), [i.replace("guillo_", "") for i in items], fontsize=8, color=INK2)
    fig.supxlabel("K", color=INK2, fontsize=10)
    cb = fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01)
    cb.set_label("quota di blocchi in cui la soluzione vince il voto", color=INK2, fontsize=9)
    _save(fig, out)
