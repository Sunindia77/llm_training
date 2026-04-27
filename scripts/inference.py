"""
Inference engine for the GPT model.

Loads a checkpoint, reconstructs the model, and streams generated tokens
one-by-one so a GUI can display them in real time.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import threading
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig


# ── Tokenizer helper ──────────────────────────────────────────────────────────

def _load_tokenizer():
    """Load GPT-2 BPE tokenizer from HuggingFace transformers."""
    try:
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        tok.pad_token = tok.eos_token
        return tok
    except ImportError:
        raise RuntimeError(
            "transformers not installed. Run: pip install transformers"
        )


# ── InferenceEngine ───────────────────────────────────────────────────────────

class InferenceEngine:
    """
    Wraps a loaded GPT model and GPT-2 tokenizer.

    Usage:
        engine = InferenceEngine()
        engine.load("models/checkpoints/best_model.pt")
        for token_str, is_last in engine.generate_stream("Once upon a time"):
            print(token_str, end="", flush=True)
    """

    def __init__(self):
        self.model:     GPT | None = None
        self.tokenizer = None
        self.device:    torch.device = torch.device("cpu")
        self.cfg:       GPTConfig | None = None
        self.checkpoint_path: str = ""

    # ── Loading ───────────────────────────────────────────────────────────────

    def load(self, path: str) -> dict:
        """
        Load model + tokenizer from a checkpoint file.

        Returns an info dict suitable for display in the GUI.
        Raises on any error so the GUI can surface a message.
        """
        path = str(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        # Reconstruct GPTConfig — try several key names used by train.py
        cfg_dict = (
            ckpt.get("model_config")
            or ckpt.get("mcfg")
            or ckpt.get("config")
        )
        if cfg_dict is None:
            raise ValueError(
                f"Cannot find model config in checkpoint. Keys present: {list(ckpt.keys())}"
            )
        self.cfg = GPTConfig(**{
            k: v for k, v in cfg_dict.items()
            if k in GPTConfig.__dataclass_fields__
        })

        # Build model and load weights — try several key names
        state = (
            ckpt.get("model_state_dict")
            or ckpt.get("model")
            or ckpt.get("state_dict")
        )
        if state is None:
            raise ValueError(
                f"Cannot find model weights in checkpoint. Keys present: {list(ckpt.keys())}"
            )
        self.model = GPT(self.cfg)
        self.model.load_state_dict(state)
        self.model.eval()

        # Move to best available device
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.model.to(self.device)

        # Load tokenizer (cached after first call)
        if self.tokenizer is None:
            self.tokenizer = _load_tokenizer()

        self.checkpoint_path = path

        n_params = self.model.num_params()
        step = ckpt.get("step") or ckpt.get("global_step", "?")
        best_val = ckpt.get("val_loss") or ckpt.get("best_val")
        info = {
            "path":      path,
            "n_params":  f"{n_params / 1e6:.1f}M",
            "n_layers":  self.cfg.n_layers,
            "d_model":   self.cfg.d_model,
            "n_heads":   self.cfg.n_heads,
            "seq_len":   self.cfg.seq_len,
            "vocab":     self.cfg.vocab_size,
            "device":    str(self.device),
            "step":      step,
            "val_loss":  f"{best_val:.4f}" if isinstance(best_val, float) else "?",
        }
        return info

    # ── Token sampling ────────────────────────────────────────────────────────

    @staticmethod
    def _sample_token(
        logits:       torch.Tensor,   # (vocab_size,)
        temperature:  float,
        top_k:        int,
        top_p:        float,
        use_sampling: bool,
    ) -> int:
        """Apply temperature + top-k + top-p then sample (or argmax)."""
        if not use_sampling:
            return int(logits.argmax().item())

        # Temperature scaling
        if temperature != 1.0:
            logits = logits / max(temperature, 1e-8)

        # Top-k masking
        if top_k > 0:
            k = min(top_k, logits.size(-1))
            threshold = torch.topk(logits, k).values[-1]
            logits = logits.masked_fill(logits < threshold, float("-inf"))

        # Top-p (nucleus) masking
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            probs_sorted = F.softmax(sorted_logits, dim=-1)
            cum_probs    = torch.cumsum(probs_sorted, dim=-1)
            # Remove tokens beyond the nucleus
            remove = cum_probs - probs_sorted > top_p
            sorted_logits[remove] = float("-inf")
            # Scatter back to original order
            logits = torch.zeros_like(logits).scatter_(0, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    # ── Streaming generation ──────────────────────────────────────────────────

    def generate_stream(
        self,
        prompt:         str,
        max_new_tokens: int   = 200,
        temperature:    float = 0.8,
        top_k:          int   = 50,
        top_p:          float = 0.9,
        use_sampling:   bool  = True,
        seed:           int | None = None,
        stop_event:     threading.Event | None = None,
    ) -> Iterator[tuple[str, bool]]:
        """
        Yield (token_string, is_last) pairs one at a time.

        token_string: decoded text for that token (may be '' for special tokens)
        is_last:      True only on the final token
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call load() before generate_stream().")

        if seed is not None:
            torch.manual_seed(seed)

        enc = self.tokenizer(prompt, return_tensors="pt")
        idx = enc["input_ids"].to(self.device)   # (1, T)

        eos_id    = self.tokenizer.eos_token_id
        generated = 0

        with torch.no_grad():
            for _ in range(max_new_tokens):
                if stop_event and stop_event.is_set():
                    break

                # Crop to context window
                ctx = idx if idx.size(1) <= self.cfg.seq_len \
                      else idx[:, -self.cfg.seq_len:]

                logits, _ = self.model(ctx)          # (1, 1, vocab_size)
                logits_1d = logits[0, -1, :]         # (vocab_size,)

                next_id = self._sample_token(
                    logits_1d, temperature, top_k, top_p, use_sampling
                )

                idx = torch.cat(
                    [idx, torch.tensor([[next_id]], device=self.device)], dim=1
                )
                generated += 1
                is_last = (generated == max_new_tokens) or (next_id == eos_id)

                # Decode just this new token
                token_str = self.tokenizer.decode(
                    [next_id], skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )

                yield token_str, is_last

                if next_id == eos_id:
                    break

    # ── Convenience ───────────────────────────────────────────────────────────

    def generate(self, prompt: str, **kwargs) -> str:
        """Blocking wrapper around generate_stream()."""
        parts = []
        for tok, _ in self.generate_stream(prompt, **kwargs):
            parts.append(tok)
        return "".join(parts)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None
