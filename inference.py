"""CLI & programmatic inference for gemma-4-e4b-tunisian-lora with Thinking Mode support."""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from typing import Optional

import torch
from peft import PeftModel
from transformers import AutoProcessor, TextStreamer
from unsloth import FastModel


DEFAULT_BASE_MODEL = "unsloth/gemma-4-e4b-it-unsloth-bnb-4bit"
DEFAULT_ADAPTER_PATH = "haithem-rtibi/gemma-4-e4b-tunisian-lora"
DEFAULT_SYSTEM_PROMPT = (
    "أنت مساعد ذكي تحكي بالدارجة التونسية بطلاقة وبطريقة طبيعية وودودة. "
    "تفهم العربي التونسي، الأرابيزي (الدارجة بالحروف اللاتينية)، والأمثال والمصطلحات التونسية."
)

# Official Gemma 4 response schema regex (from tokenizer_config.json)
THOUGHT_PATTERN = re.compile(
    r"(?:<\|channel>thought\n(?P<thinking>.*?)<channel\|>)?(?P<content>.*)",
    re.DOTALL,
)


@dataclass
class GenerationResult:
    thinking: str
    content: str
    raw_text: str
    tokens_generated: int
    elapsed_seconds: float
    tokens_per_second: float


def parse_gemma4_response(raw_text: str) -> tuple[str, str]:
    """Separate Gemma 4 <|channel>thought...<channel|> trace from final response content."""
    cleaned = raw_text.replace("<turn|>", "").replace("<eos>", "").strip()
    if "<|channel>thought" in cleaned:
        after = cleaned.split("<|channel>thought", 1)[1]
        if "<channel|>" in after:
            thinking, content = after.split("<channel|>", 1)
            return thinking.strip(), content.strip()
        # Handle truncated thinking trace when max_new_tokens is reached before <channel|>
        return after.strip(), ""
    return "", cleaned


def load_model(
    base_model: str = DEFAULT_BASE_MODEL,
    adapter_path: Optional[str] = DEFAULT_ADAPTER_PATH,
    max_seq_length: int = 4096,
):
    """Load 4-bit Gemma 4 E4B base model and optionally attach the Tunisian LoRA adapter."""
    model, processor = FastModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    FastModel.for_inference(model)
    return model, processor


def generate_reply(
    model,
    processor,
    prompt: str,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    enable_thinking: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 64,
    repetition_penalty: float = 1.08,
    max_new_tokens: int = 512,
    stream: bool = False,
) -> GenerationResult:
    """Run a single-turn generation with optional Gemma 4 Thinking Mode."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    messages.append({"role": "user", "content": [{"type": "text", "text": prompt}]})

    tokenizer = getattr(processor, "tokenizer", processor)
    formatted_prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=enable_thinking,
    )
    inputs = processor(text=formatted_prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    streamer = TextStreamer(tokenizer, skip_prompt=True) if stream else None

    t0 = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=max(temperature, 1e-5) if temperature > 0 else 1.0,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            streamer=streamer,
        )
    elapsed = time.perf_counter() - t0

    new_tokens = output_ids[0][input_len:]
    raw_text = tokenizer.decode(new_tokens, skip_special_tokens=False)
    thinking, content = parse_gemma4_response(raw_text)
    tok_count = int(len(new_tokens))

    return GenerationResult(
        thinking=thinking,
        content=content,
        raw_text=raw_text,
        tokens_generated=tok_count,
        elapsed_seconds=round(elapsed, 2),
        tokens_per_second=round(tok_count / max(elapsed, 1e-6), 2),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with gemma-4-e4b-tunisian-lora")
    parser.add_argument("--prompt", type=str, required=True, help="User prompt in Tunisian Arabic or Arabizi")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter", type=str, default=DEFAULT_ADAPTER_PATH, help="HF repo ID or local path (use 'none' for base only)")
    parser.add_argument("--think", action="store_true", help="Enable Gemma 4 <|think|> reasoning mode")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Defaults to 1024 when --think is set, else 384")
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()

    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else (1024 if args.think else 384)
    adapter_path = None if args.adapter.lower() == "none" else args.adapter
    model, processor = load_model(base_model=args.base_model, adapter_path=adapter_path)

    res = generate_reply(
        model,
        processor,
        args.prompt,
        enable_thinking=args.think,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_new_tokens=max_new_tokens,
        stream=args.stream,
    )

    if not args.stream:
        if res.thinking:
            print("=== THINKING ===\n" + res.thinking + "\n")
        print("=== RESPONSE ===\n" + res.content)
    print(f"\n[{res.tokens_generated} tokens in {res.elapsed_seconds}s · {res.tokens_per_second} tok/s]")


if __name__ == "__main__":
    main()
