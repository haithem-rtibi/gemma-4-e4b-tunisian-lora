# gemma-4-e4b-tunisian-lora

[![Open GPU Notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/haithem-rtibi/gemma-4-e4b-tunisian-lora/blob/main/notebooks/gemma_4_e4b_tunisian_lora.ipynb)
[![Open CPU-Only Notebook](https://img.shields.io/badge/Colab-Pure%20CPU%20GGUF%20Benchmark-059669?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/haithem-rtibi/gemma-4-e4b-tunisian-lora/blob/main/notebooks/gemma_4_e4b_tunisian_cpu_benchmark.ipynb)
[![Base Model](https://img.shields.io/badge/Base%20Model-Gemma%204%20E4B%20IT-2563EB)](https://huggingface.co/unsloth/gemma-4-e4b-it-unsloth-bnb-4bit)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-haithem--rtibi%2Fgemma--4--e4b--tunisian--lora-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/haithem-rtibi/gemma-4-e4b-tunisian-lora)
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

## Verified Benchmark & Qualitative Scorecard (GPU T4 vs. Pure CPU-Only)

![Benchmark & Qualitative Scorecard](assets/benchmark_dashboard.png)

We benchmarked **`gemma-4-e4b-tunisian-lora`** across **two live Google Colab environments**:
1. **GPU Mode (`NVIDIA Tesla T4`, 15.64 GB VRAM)**: `Unsloth 2026.12.3` + `Transformers 5.17.0` + `PEFT 0.22.0` (`4-bit bitsandbytes`), comparing Base vs. Fine-Tuned on identical weights via `model.disable_adapter()`.
2. **Pure CPU-Only Mode (`Intel Xeon @ 2.20 GHz`, 2 vCPUs, 0 GB GPU)**: `Unsloth` pre-quantized `gemma-4-E4B-it-Q4_K_M.gguf` (`4.98 GB`) paired with our Tunisian LoRA converted to **`34.92 MB` GGUF F16** (`516` LM tensors) running via `llama.cpp b13002` (`-ngl 0 -t 2 --jinja`).

### Hardware & Performance Comparison: Tesla T4 GPU vs. Pure CPU-Only (Unsloth GGUF)

| Deployment Profile | Hardware | Format / Engine | Memory Used | Cold Load | Avg Speed | LoRA Overhead |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Base Model (GPU)** | NVIDIA Tesla T4 | Unsloth 4-bit (`bnb`) | `~11.0 GB VRAM` | `~210s` | `20.94 tok/s` | Baseline |
| **Tunisian LoRA (GPU)** | NVIDIA Tesla T4 | Unsloth 4-bit + `84.9 MB` PEFT | `11.10 GB VRAM` | `210.9s` | **`19.58 tok/s`** | `~6.5%` |
| **Thinking Mode (GPU)** | NVIDIA Tesla T4 | Unsloth 4-bit (`1024` tok) | `11.10 GB VRAM` | `210.9s` | **`20.22 tok/s`** | `~5.9%` |
| **Base Model (CPU-Only)** | Intel Xeon (2 vCPUs, **0 GPU**) | Unsloth `Q4_K_M` GGUF (`4.98 GB`) | `7.50 GB RAM` | `6.62s` | `1.99 tok/s` | Baseline |
| **Tunisian LoRA (CPU-Only)** | Intel Xeon (2 vCPUs, **0 GPU**) | Unsloth `Q4_K_M` + **`34.9 MB` LoRA GGUF** | **`7.53 GB RAM`** | **`4.90s`** | **`2.12 tok/s`** | **`~0%` (No slowdown)** |

> **Key Deployment Takeaway**: On a **2-vCPU Colab VM with zero GPU**, Unsloth's `Q4_K_M` GGUF + our `34.92 MB` GGUF LoRA runs in **`7.53 GB RAM`** (`32%` less memory than GPU VRAM), loads **~40× faster** (`4.9s` vs `210.9s`), and preserves the exact same Tunisian & Arabizi quality (`~2.12 tok/s` on 2 vCPUs; typically **`6–12 tok/s`** on modern 8–12 core laptops / Apple Silicon).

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

### End-to-End Inference Flow (Verified Model & Dual-Backend Architecture)

```mermaid
flowchart TD
    subgraph IN["1. Input & Chat Formatting (Gemma4Processor + chat_template.jinja)"]
        U["User Prompt
        Tunisian Arabic (Derja) · Arabizi · FR/EN Code-Switching"]
        SYS["Optional System Persona
        Recommended for Derja · Zero-shot defaults to clean MSA"]
        TOK["GemmaTokenizer (131,072 max context)
        Turn framing: bos (2) -> turn (105/106) -> model"]
        THK{"enable_thinking
        flag"}
        U --> TOK
        SYS --> TOK
        TOK --> THK
        THK -->|"False (Direct Chat)"| FMT1["Standard Turn Prompt
        Token budget: max_new_tokens = 384"]
        THK -->|"True (Hybrid Reasoning)"| FMT2["Inject think token (ID 98) in System Turn
        Token budget: max_new_tokens >= 1024"]
    end

    subgraph GPU["2A. GPU Execution Path (NVIDIA Tesla T4 · 15.64 GB VRAM)"]
        GB["Frozen Base: unsloth/gemma-4-e4b-it-unsloth-bnb-4bit
        Gemma4ForConditionalGeneration · 4-bit NF4 · fp32 activations (T4 CC 7.5)"]
        GL["PEFT LoRA Adapter: haithem-rtibi/gemma-4-e4b-tunisian-lora
        84.9 MB · r=8, alpha=8 · 21.2M params (884 FP32 tensors)
        Targets: q/k/v/o_proj + gate/up/down_proj
        (KV-shared k/v layers 24-41 skipped on transformers 5.17)"]
        GM["Live Telemetry (Unsloth 2026.12.3 + PEFT 0.22.0)
        11.10 GB VRAM · 210.9s cold load
        19.58 tok/s std · 20.22 tok/s Thinking (~6.5% LoRA overhead)"]
        GB --> GL --> GM
    end

    subgraph CPU["2B. Pure CPU-Only Path (Intel Xeon 2-vCPU · 0 GB GPU)"]
        CB["Unsloth Base GGUF: gemma-4-E4B-it-Q4_K_M.gguf
        4.98 GB quantized weights"]
        CL["LM-Only LoRA GGUF: tunisian_lora_f16.gguf (34.92 MB)
        Converted via convert_lora_to_gguf.py (516 active LM tensors)
        Pruned: 296 vision/audio + 72 KV-shared tensors"]
        CM["Live Telemetry (llama.cpp b13002 · -ngl 0 -t 2 --jinja)
        7.53 GB RAM (+30 MB vs Base) · 4.90s load (43x faster)
        2.12 tok/s avg (0% slowdown vs 1.99 tok/s Base)"]
        CB --> CL --> CM
    end

    FMT1 --> GB
    FMT2 --> GB
    FMT1 --> CB
    FMT2 --> CB

    subgraph DEC["3. Calibrated Decoding & Channel Parsing (inference.py)"]
        SAMP["Calibrated Sampling Engine
        temperature = 0.7 · top_p = 0.95 · top_k = 64
        repetition_penalty = 1.08 · stop: turn (106) / eos (1)"]
        PARSE["parse_gemma4_response()
        Splits channel:thought (IDs 100..101) from final text
        Safe fallback if thought trace truncates"]
        SAMP --> PARSE
    end

    GM --> SAMP
    CM --> SAMP

    subgraph OUT["4. Outputs & Repo Interfaces"]
        O1["Direct Tunisian Reply
        Zero Moroccan drift · Zero garbled Arabizi"]
        O2["Separated Thought Trace + Final Tunisian Answer
        Structured reasoning (450-650 tok) + Derja output"]
        UI["Repo Surfaces
        inference.py (CLI) · app.py (Gradio UI)
        Colab GPU Notebook · Colab CPU GGUF Notebook"]
        O1 --> UI
        O2 --> UI
    end

    PARSE -->|"Standard Mode"| O1
    PARSE -->|"Thinking Mode"| O2

    style IN fill:#EFF6FF,stroke:#3B82F6,stroke-width:1.5px,color:#0F172A
    style GPU fill:#EEF2FF,stroke:#6366F1,stroke-width:1.5px,color:#0F172A
    style CPU fill:#ECFDF5,stroke:#10B981,stroke-width:1.5px,color:#0F172A
    style DEC fill:#FFFBEB,stroke:#F59E0B,stroke-width:1.5px,color:#0F172A
    style OUT fill:#F5F3FF,stroke:#7C3AED,stroke-width:1.5px,color:#0F172A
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
│   ├── gemma_4_e4b_tunisian_lora.ipynb            # Turnkey Google Colab T4 GPU notebook (HF Hub direct load)
│   └── gemma_4_e4b_tunisian_cpu_benchmark.ipynb   # Pure CPU-only Unsloth GGUF + LoRA llama.cpp benchmark notebook
├── scripts/
│   ├── plot_training_metrics.py               # Reproducible training telemetry plot generator
│   └── generate_visuals.py                    # Architecture & benchmark dashboard generator
└── hf_model/
    └── README.md                              # Hugging Face Hub Model Card (weights hosted on HF Hub)
```

---

## Quickstart

### Option 1: One-Click Google Colab (GPU T4 or Pure CPU-Only)
- **GPU T4 Inference & Thinking Mode**: Open [`notebooks/gemma_4_e4b_tunisian_lora.ipynb`](notebooks/gemma_4_e4b_tunisian_lora.ipynb) (`Runtime -> Change runtime type -> T4 GPU`) — loads `haithem-rtibi/gemma-4-e4b-tunisian-lora` directly from Hugging Face Hub.
- **Pure CPU-Only (Zero GPU) via Unsloth GGUF + `llama.cpp`**: Open [`notebooks/gemma_4_e4b_tunisian_cpu_benchmark.ipynb`](notebooks/gemma_4_e4b_tunisian_cpu_benchmark.ipynb) on any free CPU runtime (no GPU needed!).

### Option 1B: Local CPU-Only via `llama.cpp` (`0 GPU`, `~7.5 GB RAM`)
```bash
# Pair Unsloth's Q4_K_M GGUF with the converted 34.9 MB Tunisian LoRA GGUF
./llama-completion \
  -m gemma-4-E4B-it-Q4_K_M.gguf \
  --lora tunisian_lora_f16.gguf \
  -ngl 0 --jinja --no-conversation \
  --temp 0.7 --top-p 0.95 --top-k 64 --repeat-penalty 1.08 \
  -p "<|turn>user\nعسلامة خويا! شنوة أحوالك؟<turn|>\n<|turn>model\n"
```

### Option 2: CLI Inference (`inference.py`)
```bash
pip install -r requirements.txt

# Standard Tunisian Derja / Arabizi mode
python inference.py \
  --adapter "haithem-rtibi/gemma-4-e4b-tunisian-lora" \
  --prompt "3aslema sahbi, kifech najem net3alem AI men sfer fi tounes?" \
  --temperature 0.7

# Hybrid Thinking Mode (<|think|>, auto-sets max_new_tokens >= 1024)
python inference.py \
  --adapter "haithem-rtibi/gemma-4-e4b-tunisian-lora" \
  --prompt "3andi budget 1500 DT fi chhar: kra 550, mekla 450, transport 120, dhaw 100. najem nlem 3000 DT fi 3am?" \
  --think
```

### Option 3: Interactive Gradio Chat UI (`app.py`)
```bash
ADAPTER_PATH="haithem-rtibi/gemma-4-e4b-tunisian-lora" python app.py
```

---

## Limitations & Roadmap

- **Experimental / Non-Commercial Scope**: Built as a curiosity-driven R&D prototype (trained May 4, 2026) and not hardened for commercial production SLA use.
- **System Prompt Recommended for Pure Derja Output**: In zero-shot mode (`system_prompt=""`), the adapter cleanly eliminates Moroccan Darija drift and garbled pseudo-Arabizi while defaulting to structured Modern Standard Arabic; pairing it with the recommended Tunisian system prompt reliably activates conversational Tunisian Derja.
- **Partial Epoch Coverage (`0.377` epoch)**: Training concluded at `1,200` steps without a logged validation loss (`eval_loss`), so niche regional slang (e.g., `مريجل عالآخر`) and traditional culinary details (e.g., `Lablabi`) can still reflect base-model priors.
- **Thinking Mode Token Budget**: Use `max_new_tokens >= 1024` when `enable_thinking=True` so `<|channel>thought...<channel|>` completes before the final Tunisian response.
- **Planned v2 Improvements**: Full `1–2` epoch SFT with response-only loss masking (`train_on_responses_only`), dedicated Tunisian validation benchmark, and merged `GGUF` (`Q4_K_M`) export for local **Ollama** / **LM Studio** inference.

---

## Links & License

- **GitHub Repository**: [haithem-rtibi/gemma-4-e4b-tunisian-lora](https://github.com/haithem-rtibi/gemma-4-e4b-tunisian-lora)
- **Hugging Face Model Hub**: [`haithem-rtibi/gemma-4-e4b-tunisian-lora`](https://huggingface.co/haithem-rtibi/gemma-4-e4b-tunisian-lora)
- **Author**: [Haithem Rtibi](https://github.com/haithem-rtibi)
- **License**: Code & documentation under **Apache 2.0** ([LICENSE](LICENSE)); adapter weights derived from Gemma 4 E4B IT are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
