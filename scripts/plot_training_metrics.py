"""Generate publication-grade training metric plots from Hugging Face trainer_state.json."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def moving_average(values: np.ndarray, window: int = 25) -> np.ndarray:
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    state_path = root / "checkpoint_backup" / "Gemma_Tunisian_Weights" / "trainer_state.json"
    out_assets = root / "assets" / "training_metrics.png"
    out_hf = root / "hf_model" / "training_metrics.png"

    with state_path.open("r", encoding="utf-8") as f:
        state = json.load(f)

    history = [entry for entry in state["log_history"] if "loss" in entry]
    steps = np.array([e["step"] for e in history], dtype=float)
    losses = np.array([e["loss"] for e in history], dtype=float)
    lrs = np.array([e["learning_rate"] for e in history], dtype=float)
    grad_norms = np.array(
        [
            float(e["grad_norm"])
            if e.get("grad_norm") is not None and not math.isnan(float(e["grad_norm"]))
            else np.nan
            for e in history
        ],
        dtype=float,
    )

    smooth_loss = moving_average(losses, window=25)
    valid_gn = ~np.isnan(grad_norms)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Training Loss
    ax = axes[0]
    ax.plot(steps, losses, color="#93C5FD", alpha=0.55, linewidth=0.9, label="Raw step loss")
    ax.plot(steps, smooth_loss, color="#1D4ED8", linewidth=2.2, label="Moving avg (25 steps)")
    ax.set_title("Training Loss (SFT)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Optimization Step", fontsize=10)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=10)
    ax.set_ylim(0, max(3.6, float(np.nanmax(losses)) * 1.05))
    ax.legend(frameon=True, facecolor="white", fontsize=9)
    ax.annotate(
        f"Start: {losses[0]:.2f}\nFinal avg (last 50): {losses[-50:].mean():.3f}",
        xy=(steps[-1], smooth_loss[-1]),
        xytext=(0.48, 0.72),
        textcoords="axes fraction",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#93C5FD"),
    )

    # Panel 2: Learning Rate Schedule
    ax = axes[1]
    ax.plot(steps, lrs * 1e4, color="#059669", linewidth=2.2)
    ax.fill_between(steps, 0, lrs * 1e4, color="#A7F3D0", alpha=0.35)
    ax.set_title("Learning Rate Schedule", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Optimization Step", fontsize=10)
    ax.set_ylabel("Learning Rate (× 1e-4)", fontsize=10)
    ax.annotate(
        f"Peak LR: {lrs.max():.1e}\nLinear decay to {lrs[-1]:.1e}",
        xy=(0.5, 0.5),
        xytext=(0.40, 0.78),
        textcoords="axes fraction",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#6EE7B7"),
    )

    # Panel 3: Gradient Norm
    ax = axes[2]
    ax.plot(steps[valid_gn], grad_norms[valid_gn], color="#D97706", alpha=0.75, linewidth=1.1, label="Grad norm")
    ax.set_title("Gradient Norm Stability", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Optimization Step", fontsize=10)
    ax.set_ylabel("L2 Gradient Norm", fontsize=10)
    ax.set_ylim(0, min(8.0, float(np.nanmax(grad_norms)) * 1.08))
    nan_count = int(np.isnan(grad_norms).sum())
    ax.annotate(
        f"Final 50 avg: {np.nanmean(grad_norms[-50:]):.3f}\nEarly warmup NaNs: {nan_count}",
        xy=(0.5, 0.5),
        xytext=(0.45, 0.78),
        textcoords="axes fraction",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFBEB", edgecolor="#FCD34D"),
    )

    total_tokens = state.get("num_input_tokens_seen", 0)
    runtime_min = history[-1].get("train_runtime", 0) / 60.0
    fig.suptitle(
        f"gemma-4-e4b-tunisian-lora — QLoRA SFT Training Telemetry "
        f"({int(steps[-1])} steps · {total_tokens:,} tokens · {runtime_min:.1f} min)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    out_assets.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_assets, dpi=200, bbox_inches="tight")
    out_hf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_hf, dpi=200, bbox_inches="tight")
    print(f"Saved plots to:\n  - {out_assets}\n  - {out_hf}")


if __name__ == "__main__":
    main()
