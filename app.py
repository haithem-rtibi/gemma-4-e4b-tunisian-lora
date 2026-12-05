"""Interactive Gradio chat UI for gemma-4-e4b-tunisian-lora (supports Thinking Mode & Tunisian presets)."""

from __future__ import annotations

import os
import gradio as gr
from inference import (
    DEFAULT_ADAPTER_PATH,
    DEFAULT_BASE_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    generate_reply,
    load_model,
)

BASE_MODEL = os.getenv("BASE_MODEL", DEFAULT_BASE_MODEL)
ADAPTER_PATH = os.getenv("ADAPTER_PATH", DEFAULT_ADAPTER_PATH)

print(f"Loading base model: {BASE_MODEL}")
print(f"Loading Tunisian LoRA adapter: {ADAPTER_PATH}")
MODEL, PROCESSOR = load_model(base_model=BASE_MODEL, adapter_path=ADAPTER_PATH)


def respond(
    message: str,
    history: list[dict],
    enable_thinking: bool,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    system_prompt: str,
) -> str:
    effective_tokens = max(int(max_new_tokens), 1024) if enable_thinking else int(max_new_tokens)
    result = generate_reply(
        MODEL,
        PROCESSOR,
        message,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=effective_tokens,
    )
    meta = f"\n\n---\n*`{result.tokens_generated}` tokens · `{result.elapsed_seconds}s` · `{result.tokens_per_second} tok/s`*"
    if result.thinking:
        return (
            f"<details><summary><strong>Thinking Process</strong></summary>\n\n"
            f"{result.thinking}\n\n</details>\n\n{result.content}{meta}"
        )
    return f"{result.content}{meta}"


EXAMPLES = [
    ["عسلامة خويا! أعطيني وصفة لبلابي تونسي على أصولو بالدارجة."],
    ["3aslema sahbi, kifech najem net3alem AI w machine learning men sfer fi tounes?"],
    ["فسّرلي بالدارجة شنوة معناها المثل التونسي: 'جا يكحّلها عماها'."],
    ["3andi budget 1500 DT fi chhar w nheb nlem 3000 DT fi 3am. ehsebhali w a3tini hal."],
]

demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="gemma-4-e4b-tunisian-lora — Tunisian Derja & Arabizi Assistant",
    description=(
        "4-bit QLoRA fine-tune of **Gemma 4 E4B Instruct** for Tunisian Arabic (Derja), "
        "Tunisian Arabizi (Latin script), and local idioms, with toggleable **Thinking Mode**."
    ),
    examples=EXAMPLES,
    additional_inputs=[
        gr.Checkbox(value=False, label="Enable Thinking Mode (<|think|>)"),
        gr.Slider(minimum=0.0, maximum=1.5, value=0.7, step=0.05, label="Temperature"),
        gr.Slider(minimum=0.1, maximum=1.0, value=0.95, step=0.05, label="Top-P"),
        gr.Slider(minimum=64, maximum=2048, value=512, step=64, label="Max New Tokens (auto >= 1024 in Thinking Mode)"),
        gr.Textbox(value=DEFAULT_SYSTEM_PROMPT, lines=2, label="System Prompt"),
    ],
)

if __name__ == "__main__":
    demo.launch(share=False)
