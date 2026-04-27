"""
GPT-style language model from scratch.

Architecture (pre-norm, GPT-2 style):
    Input tokens
    → Token Embedding + Positional Embedding → Dropout
    → [TransformerBlock × n_layers]
         LayerNorm → CausalSelfAttention → residual
         LayerNorm → FeedForward          → residual
    → LayerNorm
    → LM Head (weight-tied with token embedding)

Key features:
  - Flash attention via F.scaled_dot_product_attention (PyTorch 2.0+)
  - Gradient checkpointing on transformer blocks
  - Mixed-precision compatible (BF16 on CPU, FP16/BF16 on CUDA)
  - Weight-tied input/output embeddings
  - GPT-2-style residual scaling initialisation
  - Separate weight-decay groups for AdamW
"""

from __future__ import annotations
import inspect, json, math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GPTConfig:
    vocab_size:      int   = 50257
    seq_len:         int   = 512
    n_layers:        int   = 12
    d_model:         int   = 768
    n_heads:         int   = 12
    d_ff:            int   = 3072    # 4 × d_model
    dropout:         float = 0.1
    bias:            bool  = True
    weight_tying:    bool  = True
    grad_checkpoint: bool  = False

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_json(cls, path: str) -> GPTConfig:
        with open(path) as f:
            raw = json.load(f)
        fields = {k: v for k, v in raw.items() if not k.startswith("_")}
        # only pass keys that are actual dataclass fields
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in fields.items() if k in valid})


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class LayerNorm(nn.Module):
    """LayerNorm with optional bias (nn.LayerNorm always has bias)."""

    def __init__(self, ndim: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias   = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Uses F.scaled_dot_product_attention (PyTorch 2.0+) which dispatches to
    FlashAttention on CUDA and an optimised loop on CPU — no manual mask needed.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_heads  = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.d_model  = cfg.d_model
        self.dropout  = cfg.dropout

        # Fused QKV projection: one matmul instead of three
        self.c_attn  = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.c_proj  = nn.Linear(cfg.d_model, cfg.d_model,     bias=cfg.bias)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Project and split Q, K, V
        q, k, v = self.c_attn(x).split(self.d_model, dim=2)

        # Reshape to (B, n_heads, T, head_dim)
        def reshape(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = reshape(q), reshape(k), reshape(v)

        # Flash / memory-efficient attention — handles causal masking internally
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        # Merge heads and project
        y = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(y))


class FeedForward(nn.Module):
    """Position-wise FFN: Linear → GELU → Linear → Dropout."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc    = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.c_proj  = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.act     = nn.GELU()
        self.drop    = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.c_proj(self.act(self.c_fc(x))))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: LN → Attn → residual, LN → FFN → residual."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(cfg.d_model, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = LayerNorm(cfg.d_model, bias=cfg.bias)
        self.ffn  = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.ffn(self.ln_2(x))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Full model
# ─────────────────────────────────────────────────────────────────────────────

class GPT(nn.Module):

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(cfg.vocab_size, cfg.d_model),   # token embeddings
            wpe  = nn.Embedding(cfg.seq_len, cfg.d_model),      # position embeddings
            drop = nn.Dropout(cfg.dropout),
            h    = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)]),
            ln_f = LayerNorm(cfg.d_model, bias=cfg.bias),
        ))
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying: token embedding and LM head share the same matrix.
        # Halves the embedding parameter count from 38.6M to 0 extra.
        if cfg.weight_tying:
            self.transformer.wte.weight = self.lm_head.weight

        self._grad_ckpt = cfg.grad_checkpoint
        self._init_weights()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_weights(self):
        """GPT-2 weight initialisation: N(0, 0.02), residual layers scaled."""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Scale residual projections by 1/√(2 · n_layers) for stable deep nets
        scale = (2 * self.cfg.n_layers) ** -0.5
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 * scale)

    # ── Gradient checkpointing ────────────────────────────────────────────────

    def gradient_checkpointing_enable(self):
        """Recompute block activations during backward to save memory."""
        self._grad_ckpt = True

    def gradient_checkpointing_disable(self):
        self._grad_ckpt = False

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        idx:     torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            idx:     (B, T) int64 token indices
            targets: (B, T) int64 target indices for LM loss (optional)

        Returns:
            logits: (B, T, vocab_size) during training;
                    (B, 1, vocab_size) during inference (only last position)
            loss:   scalar cross-entropy loss, or None if targets not provided
        """
        B, T = idx.shape
        assert T <= self.cfg.seq_len, \
            f"Sequence length {T} exceeds context window {self.cfg.seq_len}"

        device = idx.device
        pos    = torch.arange(T, device=device)

        tok_emb = self.transformer.wte(idx)   # (B, T, d_model)
        pos_emb = self.transformer.wpe(pos)   # (T, d_model) — broadcasts over B
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            if self._grad_ckpt and self.training:
                # Gradient checkpointing: recompute activations on backward pass
                # to trade compute for memory.  use_reentrant=False is the
                # recommended mode for PyTorch ≥ 2.0.
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = self.transformer.ln_f(x)

        if targets is not None:
            # Full sequence logits for training
            logits = self.lm_head(x)                                     # (B, T, V)
            loss   = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )
        else:
            # Inference: only compute the last-position logit
            logits = self.lm_head(x[:, [-1], :])                         # (B, 1, V)
            loss   = None

        return logits, loss

    # ── Generation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        idx:            torch.Tensor,
        max_new_tokens: int,
        temperature:    float = 1.0,
        top_k:          int | None = 50,
    ) -> torch.Tensor:
        """
        Autoregressive generation with temperature scaling and top-k sampling.

        Args:
            idx:            (B, T) seed token indices
            max_new_tokens: how many tokens to append
            temperature:    > 1 → more random; < 1 → more peaked
            top_k:          if set, restricts sampling to top-k logits
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop to context window
            ctx = idx if idx.size(1) <= self.cfg.seq_len else idx[:, -self.cfg.seq_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature          # (B, vocab_size)

            if top_k is not None:
                threshold, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < threshold[:, [-1]]] = float("-inf")

            probs    = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx      = torch.cat([idx, idx_next], dim=1)

        return idx

    # ── Optimiser factory ─────────────────────────────────────────────────────

    def configure_optimizer(
        self,
        lr:           float               = 6e-4,
        weight_decay: float               = 0.1,
        betas:        tuple[float, float] = (0.9, 0.95),
        device_type:  str                 = "cpu",
    ) -> torch.optim.AdamW:
        """
        AdamW with weight decay applied only to weight matrices (≥ 2D),
        not to biases or LayerNorm parameters.
        Uses fused kernel on CUDA when available.
        """
        decay, no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() >= 2:
                decay.append(param)
            else:
                no_decay.append(param)

        groups = [
            {"params": decay,    "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

        # fused=True gives ~15% speed-up on CUDA; not available on CPU
        use_fused = (
            device_type == "cuda"
            and "fused" in inspect.signature(torch.optim.AdamW).parameters
        )
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=use_fused)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def num_params(self, include_embeddings: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if not include_embeddings:
            n -= self.transformer.wpe.weight.numel()
        return n

    def param_breakdown(self) -> dict[str, int]:
        """Return parameter count per named top-level component."""
        out = {}
        for name, module in self.transformer.items():
            count = sum(p.numel() for p in module.parameters())
            out[f"transformer.{name}"] = count
        # lm_head is weight-tied → count as 0 extra
        out["lm_head (weight-tied)"] = 0 if self.cfg.weight_tying else (
            sum(p.numel() for p in self.lm_head.parameters())
        )
        return out

    def estimate_memory_mb(self) -> dict[str, float]:
        """
        Rough memory estimate for model weights + gradients + AdamW states.
        Rule of thumb: training ≈ 4 × params × bytes_per_param.
        """
        n = self.num_params()
        return {
            "params_fp32_MB":        n * 4 / 1e6,
            "params_bf16_MB":        n * 2 / 1e6,
            "training_fp32_MB":      n * 4 * 4 / 1e6,   # params + grads + 2×Adam
            "training_mixed_MB":     n * 2 * 4 / 1e6,   # fp16 params+grads + fp32 Adam
        }
