"""
Standalone curve plotter — re-reads logs/metrics.jsonl and regenerates
high-resolution plots without needing to re-run training.

Usage:
    python -X utf8 scripts/plot_curves.py
    python -X utf8 scripts/plot_curves.py --out logs/my_run.png
"""

from __future__ import annotations
import os, sys, json, argparse
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def smooth_ema(values: list[float], alpha: float = 0.95) -> list[float]:
    out, ema = [], None
    for v in values:
        ema = v if ema is None else alpha * ema + (1 - alpha) * v
        out.append(ema)
    return out


def load_metrics(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def plot(metrics: list[dict], out_path: Path, title: str = "GPT Training"):
    steps      = [r["step"]        for r in metrics]
    val_losses = [r["val_loss"]    for r in metrics]
    lrs        = [r["lr"]          for r in metrics]
    tps        = [r["tok_per_sec"] for r in metrics]

    # train loss from separate per-step log if available (only eval rows here)
    train_losses = [r.get("train_loss") for r in metrics]
    has_train    = any(v is not None for v in train_losses)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(title, fontsize=14, y=1.01)

    # ── 1: Loss comparison ────────────────────────────────────────────────────
    ax = axes[0, 0]
    if has_train:
        t = [v for v in train_losses if v is not None]
        s = [steps[i] for i, v in enumerate(train_losses) if v is not None]
        ax.plot(s, t,  alpha=0.4,  color="steelblue", linewidth=1, label="train (raw)")
        ax.plot(s, smooth_ema(t), color="steelblue", linewidth=2, label="train (EMA)")
    ax.plot(steps, val_losses, "o--", color="tomato", linewidth=2, markersize=5, label="val")
    best_val = min(val_losses)
    best_step = steps[val_losses.index(best_val)]
    ax.axvline(best_step, color="green", linestyle=":", linewidth=1.5,
               label=f"best step={best_step}")
    ax.axhline(best_val, color="green",  linestyle=":", linewidth=1.5,
               label=f"best val={best_val:.4f}")
    ax.set_xlabel("Optimizer step");  ax.set_ylabel("Loss (cross-entropy)")
    ax.set_title("Train / Validation Loss");  ax.legend(fontsize=8);  ax.grid(alpha=0.3)

    # ── 2: Val loss zoomed ────────────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(steps, val_losses, "o-", color="tomato", linewidth=2, markersize=6)
    ax.fill_between(steps, val_losses, alpha=0.1, color="tomato")
    lo = min(val_losses); hi = max(val_losses)
    margin = (hi - lo) * 0.1 or 0.05
    ax.set_ylim(lo - margin, hi + margin)
    ax.annotate(
        f"best\n{lo:.4f}",
        xy=(best_step, lo),
        xytext=(best_step, lo + margin * 2),
        ha="center", fontsize=8,
        arrowprops=dict(arrowstyle="->", color="green"),
        color="green",
    )
    ax.set_xlabel("Optimizer step");  ax.set_ylabel("Val loss")
    ax.set_title("Validation Loss (zoomed)");  ax.grid(alpha=0.3)

    # ── 3: Learning rate ──────────────────────────────────────────────────────
    ax = axes[1, 0]
    ax.plot(steps, lrs, color="mediumpurple", linewidth=2)
    ax.fill_between(steps, lrs, alpha=0.15, color="mediumpurple")
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2e"))
    ax.set_xlabel("Optimizer step");  ax.set_ylabel("Learning rate")
    ax.set_title("LR Schedule");  ax.grid(alpha=0.3)

    # ── 4: Throughput ─────────────────────────────────────────────────────────
    ax = axes[1, 1]
    tps_arr = np.array(tps, dtype=float)
    ax.plot(steps, tps_arr, color="darkorange", linewidth=1, alpha=0.5)
    # rolling mean
    win = max(1, len(tps_arr) // 10)
    rolled = np.convolve(tps_arr, np.ones(win) / win, mode="valid")
    ax.plot(steps[:len(rolled)], rolled, color="darkorange", linewidth=2,
            label=f"rolling mean (w={win})")
    ax.set_xlabel("Optimizer step");  ax.set_ylabel("Tokens / second")
    ax.set_title("Training Throughput");  ax.legend(fontsize=8);  ax.grid(alpha=0.3)

    # ── Summary box ───────────────────────────────────────────────────────────
    summary = (
        f"Steps: {steps[-1]:,}  |  Best val: {best_val:.4f} @ step {best_step:,}\n"
        f"Final val: {val_losses[-1]:.4f}  |  "
        f"Avg tok/s: {float(np.mean(tps_arr)):.0f}"
    )
    fig.text(0.5, -0.01, summary, ha="center", fontsize=10,
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.4))

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", default=str(ROOT / "logs" / "metrics.jsonl"))
    p.add_argument("--out",     default=str(ROOT / "logs" / "curves_final.png"))
    p.add_argument("--title",   default="GPT Training — wikitext-103")
    a = p.parse_args()

    metrics_path = Path(a.metrics)
    if not metrics_path.exists():
        print(f"  metrics.jsonl not found: {metrics_path}")
        print("  Run train.py first.")
        sys.exit(1)

    metrics = load_metrics(metrics_path)
    print(f"  Loaded {len(metrics)} eval rows from {metrics_path}")
    plot(metrics, Path(a.out), title=a.title)
