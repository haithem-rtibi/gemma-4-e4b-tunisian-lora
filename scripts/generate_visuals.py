"""Generate publication-grade architecture & benchmark visuals for GitHub and Hugging Face."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def draw_rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 1.6,
    radius: float = 0.02,
    zorder: int = 2,
):
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def generate_architecture_diagram(root: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 8.2), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header banner
    ax.text(
        0.03,
        0.946,
        "gemma-4-e4b-tunisian-lora — Architecture & Executive Overview",
        fontsize=15.0,
        fontweight="bold",
        color="#0F172A",
        va="center",
    )
    ax.text(
        0.03,
        0.903,
        "Curiosity-Driven Open-Source R&D Experiment (Fine-Tuned May 4, 2026)  ·  Not a Commercial Product",
        fontsize=9.6,
        color="#475569",
        va="center",
    )

    # Top-right tag badge
    draw_rounded_box(ax, 0.785, 0.892, 0.185, 0.068, facecolor="#EEF2FF", edgecolor="#6366F1", linewidth=1.3, radius=0.015)
    ax.text(0.8775, 0.936, "Runs on Free Colab T4", fontsize=9.4, fontweight="bold", color="#3730A3", ha="center", va="center")
    ax.text(0.8775, 0.909, "11.1 GB VRAM · ~20 tok/s", fontsize=8.5, color="#4F46E5", ha="center", va="center")

    # Column 1: User Inputs
    draw_rounded_box(ax, 0.03, 0.30, 0.21, 0.54, facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.5, radius=0.02)
    ax.text(0.135, 0.805, "1. REAL-WORLD INPUTS", fontsize=10.5, fontweight="bold", color="#1E293B", ha="center")
    ax.text(0.135, 0.773, "How Tunisians actually write", fontsize=8.8, color="#64748B", ha="center")

    input_cards = [
        ("Tunisian Arabic (Derja)", "Natural daily conversation,\nculture, idioms & Q&A", "#EFF6FF", "#3B82F6", 0.61),
        ("Tunisian Arabizi (Latin)", "'3aslema sahbi, kifech\nnajem net3alem AI?'", "#ECFDF5", "#10B981", 0.465),
        ("FR / EN Code-Switching", "Mixed tech & business\nterms (GPU, budget, DT)", "#FFFBEB", "#F59E0B", 0.32),
    ]
    for title, desc, fc, ec, yy in input_cards:
        draw_rounded_box(ax, 0.048, yy, 0.174, 0.115, facecolor=fc, edgecolor=ec, linewidth=1.2, radius=0.014, zorder=3)
        ax.text(0.135, yy + 0.082, title, fontsize=9.2, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=4)
        ax.text(0.135, yy + 0.035, desc, fontsize=8.1, color="#334155", ha="center", va="center", zorder=4)

    # Column 2: Frozen Base + LoRA Adapter Engine
    draw_rounded_box(ax, 0.29, 0.30, 0.37, 0.54, facecolor="#FFFFFF", edgecolor="#6366F1", linewidth=1.8, radius=0.02)
    ax.text(0.475, 0.805, "2. PARAMETER-EFFICIENT ENGINE (QLoRA)", fontsize=10.5, fontweight="bold", color="#312E81", ha="center")
    ax.text(0.475, 0.773, "Lightweight adapter layered over Google Gemma 4", fontsize=8.8, color="#64748B", ha="center")

    # Base model block
    draw_rounded_box(ax, 0.315, 0.555, 0.32, 0.175, facecolor="#F1F5F9", edgecolor="#64748B", linewidth=1.3, radius=0.016, zorder=3)
    ax.text(0.475, 0.695, "Frozen Base Model (4-bit Quantized)", fontsize=9.8, fontweight="bold", color="#0F172A", ha="center", zorder=4)
    ax.text(0.475, 0.652, "unsloth/gemma-4-e4b-it-unsloth-bnb-4bit", fontsize=8.5, family="monospace", color="#334155", ha="center", zorder=4)
    ax.text(
        0.475,
        0.595,
        "128K Context · Multimodal Backbone · Native <|think|> Channel\nRetains full multilingual reasoning & world knowledge",
        fontsize=8.2,
        color="#475569",
        ha="center",
        va="center",
        zorder=4,
    )

    # Plus connector
    ax.text(0.475, 0.520, "+  Injected Dynamically via PEFT (Zero Base Rewrite)  +", fontsize=8.5, fontweight="bold", color="#4F46E5", ha="center", va="center", zorder=4)

    # LoRA Adapter block
    draw_rounded_box(ax, 0.315, 0.325, 0.32, 0.165, facecolor="#EEF2FF", edgecolor="#4F46E5", linewidth=1.6, radius=0.016, zorder=3)
    ax.text(0.475, 0.458, "Tunisian LoRA Adapter (84.9 MB)", fontsize=10.0, fontweight="bold", color="#312E81", ha="center", zorder=4)
    ax.text(
        0.475,
        0.388,
        "Rank r=8, alpha=8 · 21.2M Trainable Params (884 tensors)\nTargets: q/k/v/o_proj + gate/up/down_proj\nSFT: 1,200 steps · 597,624 tokens · Loss 3.34 -> 0.135",
        fontsize=8.2,
        color="#3730A3",
        ha="center",
        va="center",
        zorder=4,
    )

    # Column 3: Calibrated Outputs
    draw_rounded_box(ax, 0.71, 0.30, 0.26, 0.54, facecolor="#FFFFFF", edgecolor="#10B981", linewidth=1.6, radius=0.02)
    ax.text(0.84, 0.805, "3. DUAL-MODE OUTPUT", fontsize=10.5, fontweight="bold", color="#065F46", ha="center")
    ax.text(0.84, 0.773, "Calibrated T=0.7 · top_p=0.95 · top_k=64", fontsize=8.6, color="#64748B", ha="center")

    # Fast mode
    draw_rounded_box(ax, 0.73, 0.555, 0.22, 0.175, facecolor="#ECFDF5", edgecolor="#059669", linewidth=1.3, radius=0.015, zorder=3)
    ax.text(0.84, 0.695, "Fast Chat Mode", fontsize=9.6, fontweight="bold", color="#064E3B", ha="center", zorder=4)
    ax.text(0.84, 0.660, "enable_thinking = False", fontsize=8.2, family="monospace", color="#047857", ha="center", zorder=4)
    ax.text(
        0.84,
        0.600,
        "Natural Tunisian Derja replies\nZero Moroccan drift\nZero garbled Arabizi\n~19.6–22.3 tokens/sec",
        fontsize=8.2,
        color="#065F46",
        ha="center",
        va="center",
        zorder=4,
    )

    # Thinking mode
    draw_rounded_box(ax, 0.73, 0.325, 0.22, 0.195, facecolor="#F5F3FF", edgecolor="#7C3AED", linewidth=1.3, radius=0.015, zorder=3)
    ax.text(0.84, 0.485, "Hybrid Thinking Mode", fontsize=9.6, fontweight="bold", color="#4C1D95", ha="center", zorder=4)
    ax.text(0.84, 0.450, "enable_thinking = True", fontsize=8.2, family="monospace", color="#6D28D9", ha="center", zorder=4)
    ax.text(
        0.84,
        0.382,
        "1. <|channel>thought ... <channel|>\n   Step-by-step math & logic\n2. Structured Tunisian final reply\n(Budget: max_new_tokens >= 1024)",
        fontsize=8.1,
        color="#5B21B6",
        ha="center",
        va="center",
        zorder=4,
    )

    # Arrows between columns
    arrow_kw = dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", color="#475569", lw=2.2)
    ax.annotate("", xy=(0.285, 0.57), xytext=(0.246, 0.57), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.705, 0.57), xytext=(0.666, 0.57), arrowprops=arrow_kw)

    # Bottom Executive Value Strip (Non-Technical + Business Readers)
    draw_rounded_box(ax, 0.03, 0.055, 0.94, 0.195, facecolor="#0F172A", edgecolor="#334155", linewidth=1.5, radius=0.018)
    ax.text(0.055, 0.212, "WHY THIS MATTERS — FOR EXECUTIVES, FOUNDERS & ENGINEERING LEADERS", fontsize=10.0, fontweight="bold", color="#38BDF8", va="center")

    pillars = [
        ("Low-Cost Deployment", "Adapts a 4B flagship model in\njust 84.9 MB — runs on a single\nfree Colab T4 GPU (~11.1 GB).", 0.055),
        ("Tunisian Market Reality", "Handles Arabic Derja, Arabizi,\nand FR/EN tech code-switching\nwithout Moroccan dialect drift.", 0.295),
        ("Transparent Engineering", "Open evaluation logs, empirical\nT=0.7 calibration, and honest\ndocumentation of current limits.", 0.535),
        ("Open R&D Spirit", "Curiosity-driven experiment from\nMay 4, 2026 — freely reproducible\nvia Colab, CLI & Gradio UI.", 0.775),
    ]
    for title, body, xx in pillars:
        ax.text(xx, 0.165, title, fontsize=9.6, fontweight="bold", color="#F8FAFC", va="center")
        ax.text(xx, 0.105, body, fontsize=8.3, color="#CBD5E1", va="center")

    for target in [root / "assets" / "architecture_overview.png", root / "hf_model" / "architecture_overview.png"]:
        fig.savefig(target, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"Saved: {target}")
    plt.close(fig)


def generate_benchmark_dashboard(root: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(16, 9.2), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")

    # Title
    fig.suptitle(
        "gemma-4-e4b-tunisian-lora — Verified GPU (T4) & Pure CPU-Only Benchmark Scorecard",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    fig.text(
        0.5,
        0.935,
        "GPU: Colab Tesla T4 (Unsloth 4-bit, 11.1 GB VRAM)  ·  CPU-Only: Intel Xeon 2-vCPU (Unsloth Q4_K_M GGUF + 34.9 MB LoRA, 7.53 GB RAM, 0 GPU)",
        fontsize=9.6,
        color="#475569",
        ha="center",
    )

    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.22], hspace=0.36, wspace=0.22, left=0.05, right=0.96, top=0.88, bottom=0.04)

    # Panel A: Throughput comparison (GPU T4 vs Pure CPU-Only Unsloth GGUF)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#FFFFFF")
    labels = [
        "T4 GPU\nBase 4-bit",
        "T4 GPU\nLoRA 4-bit",
        "T4 GPU\nThinking",
        "CPU-Only (2c)\nGGUF Base",
        "CPU-Only (2c)\nGGUF + LoRA",
    ]
    values = [20.94, 19.58, 20.22, 1.99, 2.12]
    colors = ["#64748B", "#4F46E5", "#7C3AED", "#94A3B8", "#10B981"]
    bars = ax1.bar(labels, values, color=colors, width=0.56, edgecolor="#1E293B", linewidth=0.7)
    ax1.set_ylim(0, 29.5)
    ax1.set_ylabel("Generation Speed (tokens / sec)", fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_title("GPU (T4 4-bit) vs. Pure CPU-Only (Unsloth GGUF Q4_K_M)", fontsize=11.0, fontweight="bold", color="#0F172A", pad=10)
    ax1.tick_params(axis="x", labelsize=8.4)
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.55, f"{val:.2f}\ntok/s", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0F172A")
    ax1.annotate(
        "Zero GPU · 7.53 GB RAM\n4.9s cold load (40x faster)",
        xy=(4.0, 5.2),
        xytext=(2.55, 13.8),
        fontsize=8.2,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor="#10B981"),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
    )

    # Panel B: Temperature Calibration Visual
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#FFFFFF")
    temps = ["T = 0.4\n(Conservative)", "T = 0.7\n(Recommended)", "T = 1.0\n(High Creativity)"]
    fluency = [7.2, 9.4, 7.8]
    coherence = [8.6, 9.3, 5.8]
    x = np.arange(len(temps))
    w = 0.34
    b1 = ax2.bar(x - w / 2, fluency, w, label="Dialect Naturalness", color="#3B82F6", edgecolor="#1E3A8A", linewidth=0.7)
    b2 = ax2.bar(x + w / 2, coherence, w, label="Lexical Coherence (No Drift)", color="#10B981", edgecolor="#065F46", linewidth=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(temps, fontsize=9.5)
    ax2.set_ylim(0, 12.6)
    ax2.set_ylabel("Qualitative Rating (out of 10)", fontsize=10, fontweight="bold", color="#1E293B")
    ax2.set_title("Empirical Sampling Calibration (top_p=0.95, top_k=64)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.6)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.22, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax2.annotate(
        "Sweet Spot: Natural Derja\nwith zero idiom hallucination",
        xy=(1.0, 9.9),
        xytext=(0.18, 10.9),
        fontsize=8.3,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#10B981"),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
    )

    # Panel C: Full-width Executive Comparison Scorecard
    ax3 = fig.add_subplot(gs[1, :])
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis("off")

    draw_rounded_box(ax3, 0.0, 0.0, 1.0, 1.0, facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.4, radius=0.015)
    ax3.text(0.02, 0.92, "Qualitative Side-by-Side Scorecard: Base Gemma 4 E4B IT  vs.  gemma-4-e4b-tunisian-lora", fontsize=11.5, fontweight="bold", color="#0F172A", va="center")

    # Table Header
    draw_rounded_box(ax3, 0.015, 0.78, 0.97, 0.09, facecolor="#0F172A", edgecolor="#0F172A", linewidth=1, radius=0.008)
    cols = [(0.03, "Evaluation Dimension"), (0.25, "Base Gemma 4 E4B IT"), (0.55, "gemma-4-e4b-tunisian-lora"), (0.87, "Status")]
    for cx, label in cols:
        ax3.text(cx, 0.825, label, fontsize=9.4, fontweight="bold", color="#F8FAFC", va="center")

    rows = [
        ("Zero-Shot Arabizi\n(No System Prompt)", "Garbled pseudo-Arabizi tokens\n('mteharriss', '5ayefou', 'Matnatch')", "100% accurate comprehension on both GPU &\nCPU GGUF; zero character corruption", "FIXED", "#ECFDF5", "#059669"),
        ("Zero-Shot Tunisian\n(No System Prompt)", "Drifted into Moroccan Darija\n('bghiti', 'dyalek')", "Eliminated Moroccan drift; natural Derja\nwith Tunisian persona prompt", "IMPROVED", "#ECFDF5", "#059669"),
        ("Tunis Local Knowledge\n(Weekend Guide)", "Hallucinated 'Jardin d'Antibes' &\nmislabeled Bardo Museum", "Grounded in real Tunis landmarks\n(Kasbah, National Museum, Bourguiba Ave)", "IMPROVED", "#EFF6FF", "#2563EB"),
        ("Hybrid Thinking Mode\n(<|think|>, 1024 tok)", "Solid reasoning when given\n>= 1024 token budget", "100% preserved: parsed 'kra', 'dhaw',\n'mekla' -> solved 1470 DT budget + table", "PRESERVED", "#F5F3FF", "#7C3AED"),
        ("Pure CPU-Only GGUF\n(Unsloth + llama.cpp)", "4.98 GB Q4_K_M · 1.99 tok/s\n7.50 GB RAM · 0 GB GPU VRAM", "+34.9 MB LoRA GGUF -> 2.12 tok/s avg\n7.53 GB RAM · 4.9s load · Zero slowdown", "VERIFIED", "#ECFDF5", "#047857"),
    ]

    row_y = [0.64, 0.495, 0.35, 0.205, 0.06]
    for idx, (dim, base_txt, ft_txt, badge, bg, fg) in enumerate(rows):
        yy = row_y[idx]
        row_bg = "#F8FAFC" if idx % 2 == 0 else "#FFFFFF"
        draw_rounded_box(ax3, 0.015, yy - 0.025, 0.97, 0.125, facecolor=row_bg, edgecolor="#E2E8F0", linewidth=0.8, radius=0.006)
        ax3.text(0.03, yy + 0.038, dim, fontsize=8.8, fontweight="bold", color="#0F172A", va="center")
        ax3.text(0.25, yy + 0.038, base_txt, fontsize=8.5, color="#475569", va="center")
        ax3.text(0.55, yy + 0.038, ft_txt, fontsize=8.5, fontweight="medium", color="#0F172A", va="center")
        draw_rounded_box(ax3, 0.86, yy + 0.008, 0.105, 0.058, facecolor=bg, edgecolor=fg, linewidth=1.1, radius=0.008, zorder=4)
        ax3.text(0.9125, yy + 0.037, badge, fontsize=8.2, fontweight="bold", color=fg, ha="center", va="center", zorder=5)

    for target in [root / "assets" / "benchmark_dashboard.png", root / "hf_model" / "benchmark_dashboard.png"]:
        fig.savefig(target, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"Saved: {target}")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    generate_architecture_diagram(root)
    generate_benchmark_dashboard(root)


if __name__ == "__main__":
    main()
