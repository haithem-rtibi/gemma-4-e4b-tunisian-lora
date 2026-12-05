# gemma-4-e4b-tunisian-lora

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/haithem-rtibi/gemma-4-e4b-tunisian-lora/blob/main/notebooks/gemma_4_e4b_tunisian_lora.ipynb)
[![Base Model](https://img.shields.io/badge/Base%20Model-Gemma%204%20E4B%20IT-2563EB)](https://huggingface.co/unsloth/gemma-4-e4b-it-unsloth-bnb-4bit)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20Weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/<your-hf-username>/gemma-4-e4b-tunisian-lora)
[![Method](https://img.shields.io/badge/Method-QLoRA%20SFT%20(r%3D8)-10B981)](https://github.com/unslothai/unsloth)
[![Fine-Tuned](https://img.shields.io/badge/Fine--Tuned-May%204%2C%202026-6366F1)]()
[![License](https://img.shields.io/badge/Code%20License-Apache%202.0-lightgrey)](LICENSE)

> **Project Notice**: This is **not a commercial product** — it is a **personal, curiosity-driven open-source R&D experiment** originally fine-tuned on **May 4, 2026**, then benchmarked, calibrated, and documented openly for the AI community, researchers, and engineering teams.

A **4-bit QLoRA (`r=8`) adaptation** of Google's **Gemma 4 E4B Instruct** (`unsloth/gemma-4-e4b-it-unsloth-bnb-4bit`) specialized for **Tunisian Arabic (Derja)**, **Tunisian Arabizi (Latin-script Tunisian)**, and **Tunisian–French–English code-switching**, while preserving Gemma 4's native **hybrid Thinking Mode (`<|think|>`)**.

![System Architecture & Executive Overview](assets/architecture_overview.png)

---

## Executive Summary (For Non-Technical Readers, Founders & Recruiters)

Most global AI models perform well in English, French, or Modern Standard Arabic (MSA), yet struggle with how people in Tunisia actually communicate online and at work: a rich blend of **Tunisian Derja**, **Arabizi** (e.g., `3aslema sahbi, kifech najem...`), and **French/English technical vocabulary**. When tested out-of-the-box, generalist models often produce broken pseudo-Arabizi, drift into Moroccan Darija, or hallucinate local Tunisian geography.

**What this experiment demonstrates:**
- **Tiny Footprint, Accessible Hardware**: Instead of retraining a massive multi-billion-parameter model from scratch (which costs thousands of dollars), this project trains a lightweight **`84.9 MB` adapter** (`21.2M` parameters) layered on top of a frozen 4-bit `Gemma 4 E4B` model. The entire system runs on a **single free Google Colab Tesla T4 GPU** (`11.1 GB VRAM`) at **~20 words/tokens per second**.
- **Measurable Dialect Improvements**: Live side-by-side benchmarks show the adapter eliminates garbled pseudo-Arabizi and Moroccan dialect drift while grounding local Tunis references accurately.
- **Reasoning Stays Intact**: Even after dialect fine-tuning, the model retains Gemma 4's step-by-step **Thinking Mode** — reading a Tunisian Arabizi budget question (`kra`, `mekla w masrouf`, `dhaw`) and solving the math accurately before replying in Tunisian Derja.
- **Open & Transparent Engineering**: Everything — evaluation prompts, real T4 telemetry, calibration curves, and honest limitations — is published openly so both **Tunisian companies** and **international engineering teams** can inspect, reproduce, or build upon the work.

---

## Verified Benchmark & Qualitative Scorecard (Tesla T4 GPU)

![Benchmark & Qualitative Scorecard](assets/benchmark_dashboard.png)

All benchmarks were executed live on Google Colab (`NVIDIA Tesla T4 15.64 GB`, `PyTorch 2.14.1+cu130`, `Unsloth 2026.12.3`, `Transformers 5.17.0`, `PEFT 0.22.0`) comparing **Base `Gemma 4 E4B`** (`model.disable_adapter()`) against **`gemma-4-e4b-tunisian-lora`** on identical 4-bit weights and random seed (`seed=42`).

### Performance & Memory Footprint

| Metric | Base `Gemma 4 E4B` (4-bit) | `gemma-4-e4b-tunisian-lora` |
| :--- | :---: | :---: |
| **GPU Hardware** | NVIDIA Tesla T4 (15.64 GB) | NVIDIA Tesla T4 (15.64 GB) |
| **Allocated VRAM** | `~11.0 GB` | `11.10 GB` |
| **Average Throughput** | `20.94 tok/s` | `19.58 tok/s` (`~6.5%` LoRA overhead) |
| **Thinking Mode (`1024` tok)** | `21.50 tok/s` | `20.22 tok/s` |

### Qualitative Comparison Highlights

| Category | Base `Gemma 4 E4B IT` | `gemma-4-e4b-tunisian-lora` |
| :--- | :--- | :--- |
| **Zero-Shot Arabizi** (No System Prompt) | Produced garbled pseudo-Arabizi (`mteharriss`, `5ayefou`, `Matnātch`) | Clean comprehension of `3aslema, kifech najem n7assen el anglais mta3i fisaa?` with zero hallucinated tokens |
| **Zero-Shot Tunisian Arabic** (No System Prompt) | Drifted into Moroccan Darija (`بغيتي`, `ديالك`) | Eliminated Moroccan drift; switches smoothly into natural Tunisian Derja (`برشا`, `توة`, `شنوة`, `نجم`, `خويا`) with persona prompt |
| **Tunis Local Knowledge** | Hallucinated `"Jardin d'Antibes"` & mislabeled Bardo Museum | Accurately recommended `القصبة (Kasbah)`, `المتحف الوطني التونسي`, `شارع الحبيب بورقيبة` |
| **Thinking Mode (`<|think|>`)** | Accurate reasoning | Fully preserved chain-of-thought; decoded Tunisian Arabizi (`kra`, `mekla w masrouf`, `dhaw`), solved budget math (`1220 + 250 = 1470 DT/mo`), and rendered a Tunisian Markdown table |

Full structured telemetry and transcripts are available in [`eval/benchmark_results.json`](eval/benchmark_results.json) and [`eval/prompts.json`](eval/prompts.json).

---

## Technical Deep Dive (For AI / ML Engineers)

### Training Telemetry (May 4, 2026 Run)

![Training Telemetry](assets/training_metrics.png)

*Reproducibly plotted from Hugging Face `trainer_state.json` via [`scripts/plot_training_metrics.py`](scripts/plot_training_metrics.py).*

| Parameter | Specification |
| :--- | :--- |
| **Base Model** | `unsloth/gemma-4-e4b-it-unsloth-bnb-4bit` (`Gemma4ForConditionalGeneration`) |
| **Fine-Tuning Date** | May 4, 2026 |
| **Method & Stack** | 4-bit QLoRA SFT via `Unsloth` + `TRL` + `PEFT 0.18.1` |
| **LoRA Config** | `r = 8`, `lora_alpha = 8` (scaling `1.0`), `lora_dropout = 0.0`, `bias = "none"` |
| **Target Modules** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Trainable Parameters** | `21,200,896` (`21.2M`) across `884` `FP32` tensors (`84.9 MB` `safetensors`) |
| **Steps & Tokens** | `1,200` steps (`0.377` epoch) · `597,624` tokens · `train_batch_size = 2` · `84.1` min (`118.4` train tok/s) |
| **Learning Rate Schedule** | Linear warmup to `2.0e-4` -> linear decay to `5.0e-7` |
| **Loss Convergence** | `3.34` (step 1) -> `0.135` (last 50-step avg; min `0.0687`) |

### End-to-End Inference Flow

```mermaid
flowchart LR
    U["User Prompt (Derja / Arabizi / FR-EN)"] --> T["Gemma4Processor Chat Template"]
    T -->|"enable_thinking=False"| M["4-bit Gemma 4 E4B + 84.9MB LoRA"]
    T -->|"enable_thinking=True (&lt;|think|&gt;)"| M
    M --> P["Channel Parser (&lt;|channel&gt;thought...&lt;channel|&gt;)"]
    P --> R1["Direct Tunisian Reply (T=0.7, ~20 tok/s)"]
    P --> R2["Reasoning Trace + Final Tunisian Answer (max_new_tokens >= 1024)"]
```

### Empirical Sampling Calibration (`temperature` Sweep)
- `T = 0.4`: Coherent but slightly stiff/repetitive phrasing.
- **`T = 0.7` (`top_p = 0.95`, `top_k = 64`, `repetition_penalty = 1.08`)**: **Optimal sweet spot** — natural Tunisian Derja cadence with high coherence.
- `T = 1.0`: Noticeable lexical and idiom hallucination.

---

## Repository Structure

```text
gemma-4-e4b-tunisian-lora/
├── README.md                                  # Executive & technical documentation
├── LICENSE                                    # Apache 2.0 (code) + Gemma Terms notice (weights)
├── requirements.txt                           # Python dependencies
├── inference.py                               # CLI & Python inference engine (Thinking Mode + streaming)
├── app.py                                     # Interactive Gradio chat UI with Thinking Mode toggle
├── assets/
│   ├── architecture_overview.png              # System architecture & executive summary diagram
│   ├── benchmark_dashboard.png                # Tesla T4 benchmark & qualitative scorecard
│   └── training_metrics.png                   # 3-panel Loss / LR / Grad-Norm telemetry chart
├── eval/
│   ├── prompts.json                           # 9-category Tunisian Arabic, Arabizi & Thinking suite
│   └── benchmark_results.json                 # Verified NVIDIA Tesla T4 evaluation report
├── notebooks/
│   └── gemma_4_e4b_tunisian_lora.ipynb        # Turnkey Google Colab T4 notebook
├── scripts/
│   ├── plot_training_metrics.py               # Reproducible training telemetry plot generator
│   └── generate_visuals.py                    # Architecture & benchmark dashboard generator
└── hf_model/
    └── README.md                              # Hugging Face Hub Model Card (weights hosted on HF Hub)
```

---

## Quickstart

### Option 1: One-Click Google Colab (Free Tesla T4 GPU)
Click the **Open in Colab** badge at the top or open [`notebooks/gemma_4_e4b_tunisian_lora.ipynb`](notebooks/gemma_4_e4b_tunisian_lora.ipynb) (`Runtime -> Change runtime type -> T4 GPU`).

### Option 2: CLI Inference (`inference.py`)
```bash
pip install -r requirements.txt

# Standard Tunisian Derja / Arabizi mode
python inference.py \
  --adapter "<your-hf-username>/gemma-4-e4b-tunisian-lora" \
  --prompt "3aslema sahbi, kifech najem net3alem AI men sfer fi tounes?" \
  --temperature 0.7

# Hybrid Thinking Mode (<|think|>, auto-sets max_new_tokens >= 1024)
python inference.py \
  --adapter "<your-hf-username>/gemma-4-e4b-tunisian-lora" \
  --prompt "3andi budget 1500 DT fi chhar: kra 550, mekla 450, transport 120, dhaw 100. najem nlem 3000 DT fi 3am?" \
  --think
```

### Option 3: Interactive Gradio Chat UI (`app.py`)
```bash
ADAPTER_PATH="<your-hf-username>/gemma-4-e4b-tunisian-lora" python app.py
```

---

## Limitations & Roadmap

- **Experimental / Non-Commercial Scope**: Built as a curiosity-driven R&D prototype (trained May 4, 2026) and not hardened for commercial production SLA use.
- **Partial Epoch Coverage (`0.377` epoch)**: Training concluded at `1,200` steps without a logged validation loss (`eval_loss`), so niche regional slang and traditional culinary details can still reflect base-model priors.
- **Thinking Mode Token Budget**: Use `max_new_tokens >= 1024` when `enable_thinking=True` so `<|channel>thought...<channel|>` completes before the final Tunisian response.
- **Planned v2 Improvements**: Full `1–2` epoch SFT with response-only loss masking (`train_on_responses_only`), dedicated Tunisian validation benchmark, and merged `GGUF` (`Q4_K_M`) export for local **Ollama** / **LM Studio** inference.

---

## Links & License

- **GitHub Repository**: [haithem-rtibi/gemma-4-e4b-tunisian-lora](https://github.com/haithem-rtibi/gemma-4-e4b-tunisian-lora)
- **Hugging Face Model Hub**: [`<your-hf-username>/gemma-4-e4b-tunisian-lora`](https://huggingface.co/<your-hf-username>/gemma-4-e4b-tunisian-lora)
- **Author**: [Haithem Rtibi](https://github.com/haithem-rtibi)
- **License**: Code & documentation under **Apache 2.0** ([LICENSE](LICENSE)); adapter weights derived from Gemma 4 E4B IT are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
