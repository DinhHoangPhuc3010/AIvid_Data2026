"""Shared open-source LLM inference backends for Colab/Kaggle T4 (HF 4-bit NF4), vLLM/Ollama, and offline mock."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from typing import Any, Dict, List

import numpy as np

from src.config import OPENSOURCE_LLM_REGISTRY


LABEL_LETTERS = ("A", "B", "C")  # A=POSITIVE, B=NEUTRAL, C=NEGATIVE


def resolve_model_name(name_or_alias: str) -> str:
    return OPENSOURCE_LLM_REGISTRY.get(name_or_alias, name_or_alias)


class HFLocalLLMAnnotator:
    """Hugging Face causal LM inference optimized for T4 (4-bit NF4 + left padding)."""

    def __init__(self, model_name: str, load_in_4bit: bool = True, max_new_tokens: int = 16) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        self.model_name = resolve_model_name(model_name)
        self.max_new_tokens = max_new_tokens
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs: Dict[str, Any] = {}
        if self.device == "cuda":
            model_kwargs["device_map"] = {"": 0}
            if load_in_4bit:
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
            else:
                model_kwargs["torch_dtype"] = torch.float16
        else:
            model_kwargs["device_map"] = None
            model_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        self.model.eval()
        self.label_ids = self._build_label_ids()

    def _build_label_ids(self) -> List[List[int]]:
        ids_per_label: List[List[int]] = []
        for letter in LABEL_LETTERS:
            ids = set()
            for variant in (letter, " " + letter):
                toks = self.tokenizer.encode(variant, add_special_tokens=False)
                if len(toks) == 1:
                    ids.add(toks[0])
            if not ids:
                raise ValueError(f"Cannot map label '{letter}' to a single token for {self.model_name}")
            ids_per_label.append(sorted(ids))
        flat = [i for g in ids_per_label for i in g]
        assert len(flat) == len(set(flat)), "Label token ids collide"
        return ids_per_label

    def _format_prompt(self, prompt_text: str) -> str:
        messages = [{"role": "user", "content": prompt_text}]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return prompt_text

    def score_batch(self, prompts: List[str]) -> np.ndarray:
        """Return (N, 3) probabilities [pos, neu, neg] from next-token logits over A/B/C (no free text)."""
        import torch

        if not prompts:
            return np.zeros((0, 3))
        formatted = [self._format_prompt(p) for p in prompts]
        inputs = self.tokenizer(
            formatted, return_tensors="pt", padding=True, truncation=True, max_length=2048
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                repetition_penalty=1.0,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            logits = out.scores[0].float()  # (B, vocab) raw next-token scores
            sel = torch.stack(
                [torch.logsumexp(logits[:, ids], dim=-1) for ids in self.label_ids], dim=-1
            )
            probs = torch.softmax(sel, dim=-1).cpu().numpy()
        del inputs, out, logits, sel
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return probs

    def generate_batch(self, prompts: List[str]) -> List[str]:
        """Compat: emit '<pos>|<neu>|<neg>' strings built from logits."""
        return ["|".join(f"{x:.4f}" for x in row) for row in self.score_batch(prompts)]

    def generate_text_batch(self, prompts: List[str]) -> List[str]:
        import torch

        if not prompts:
            return []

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
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        decoded: List[str] = []
        for row_ids in outputs:
            gen_ids = row_ids[prompt_len:]
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            first_line = text.splitlines()[0].strip() if text.splitlines() else ""
            decoded.append(first_line)

        del inputs, outputs
        if self.device == "cuda":
            torch.cuda.empty_cache()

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
            max_tokens=16,
        )
        return (resp.choices[0].message.content or "").strip()

    def _score_one(self, prompt_text: str) -> List[float]:
        try:
            resp = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt_text}],
                temperature=0.0,
                max_tokens=1,
                logprobs=True,
                top_logprobs=20,
            )
            top = resp.choices[0].logprobs.content[0].top_logprobs
            lp = [-math.inf] * 3
            for t in top:
                tok = t.token.strip().upper()
                if tok in LABEL_LETTERS:
                    i = LABEL_LETTERS.index(tok)
                    lp[i] = float(np.logaddexp(lp[i], t.logprob))
            if all(v == -math.inf for v in lp):
                return [float("nan")] * 3
            m = max(lp)
            e = [math.exp(v - m) for v in lp]
            z = sum(e)
            return [x / z for x in e]
        except Exception:
            return [float("nan")] * 3

    def score_batch(self, prompts: List[str]) -> np.ndarray:
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return np.array(list(pool.map(self._score_one, prompts)), dtype=float).reshape(-1, 3)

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
                outputs.append("0.05|0.10|0.85")
            elif any(w in msg for w in self.POS_WORDS):
                outputs.append("0.90|0.10|0.00")
            else:
                outputs.append("0.05|0.90|0.05")
        return outputs