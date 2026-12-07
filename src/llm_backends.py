"""Shared open-source LLM inference backends for Colab T4 (HF 4-bit NF4), vLLM/Ollama, and offline mock."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from src.config import OPENSOURCE_LLM_REGISTRY


def resolve_model_name(name_or_alias: str) -> str:
    return OPENSOURCE_LLM_REGISTRY.get(name_or_alias, name_or_alias)


class HFLocalLLMAnnotator:
    """Hugging Face causal LM inference optimized for Colab T4 (4-bit NF4 + left padding)."""

    def __init__(self, model_name: str, load_in_4bit: bool = True, max_new_tokens: int = 96) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = resolve_model_name(model_name)
        self.max_new_tokens = max_new_tokens
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs: Dict[str, Any] = {"device_map": "auto" if self.device == "cuda" else None}
        if self.device == "cuda" and load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            except ImportError:
                print("[WARN] bitsandbytes not installed; falling back to float16.")
                model_kwargs["torch_dtype"] = torch.float16
        elif self.device == "cuda":
            model_kwargs["torch_dtype"] = torch.float16
        else:
            model_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        self.model.eval()

    def _format_prompt(self, prompt_text: str) -> str:
        messages = [{"role": "user", "content": prompt_text}]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return prompt_text

    def generate_batch(self, prompts: List[str]) -> List[str]:
        import torch

        formatted = [self._format_prompt(p) for p in prompts]
        inputs = self.tokenizer(
            formatted,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        )
        if self.device == "cuda":
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        decoded: List[str] = []
        for row_ids in outputs:
            gen_ids = row_ids[prompt_len:]
            decoded.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
        return decoded


class OpenAICompatAnnotator:
    """Client for vLLM / Ollama OpenAI-compatible serving on Colab or remote endpoint."""

    def __init__(self, model_name: str, base_url: str, api_key: str = "EMPTY", max_workers: int = 8) -> None:
        from openai import OpenAI

        self.model_name = resolve_model_name(model_name)
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.max_workers = max_workers

    def _call_one(self, prompt_text: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0.0,
            max_tokens=96,
        )
        return (resp.choices[0].message.content or "").strip()

    def generate_batch(self, prompts: List[str]) -> List[str]:
        results = [""] * len(prompts)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            future_map = {pool.submit(self._call_one, p): idx for idx, p in enumerate(prompts)}
            for fut in as_completed(future_map):
                idx = future_map[fut]
                try:
                    results[idx] = fut.result()
                except Exception as exc:
                    results[idx] = f"ERROR: {exc}"
        return results


class MockAnnotator:
    """Offline deterministic annotator for verifying pipeline plumbing without GPU."""

    POS_WORDS = ("hay", "cuốn", "đỉnh", "đợi", "hóng", "xịn", "🥰", "💖", "😊", "😁", "😄", "💪", ":))", "kkkk")
    NEG_WORDS = ("tệ", "xịt keo", "chán", "rác", "nhảm", "tiền sử", "💔", "😡", "🤮", "👎", "😭")

    def generate_batch(self, prompts: List[str]) -> List[str]:
        outputs: List[str] = []
        for p in prompts:
            msg = p.split("COMMENT TO CLASSIFY")[-1].strip().lower()
            if any(w in msg for w in self.NEG_WORDS):
                outputs.append("|0.05|0.10|0.85")
            elif any(w in msg for w in self.POS_WORDS):
                outputs.append("|0.90|0.10|0.00")
            else:
                outputs.append("|0.05|0.90|0.05")
        return outputs
