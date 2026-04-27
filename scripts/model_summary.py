"""
Model summary script — instantiates GPT, prints a full breakdown, and runs
forward-pass/mixed-precision/gradient-checkpointing verification.

Run from the project root:
    python -X utf8 scripts/model_summary.py
"""

from __future__ import annotations
import os, sys, time, math

# UTF-8 output for Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# resolve imports relative to project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import torch
import torch.nn as nn
from model import GPT, GPTConfig

SEP  = "=" * 68
LINE = "-" * 68


def fmt(n: int) -> str:
    """Format integer with commas and M suffix."""
    return f"{n:>14,}   ({n/1e6:.2f} M)"


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

cfg_path = os.path.join(ROOT, "configs", "gpt_base.json")
cfg      = GPTConfig.from_json(cfg_path)
device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(SEP)
print("  GPT MODEL SUMMARY")
print(SEP)
print(f"\n  Config loaded from : {cfg_path}")
print(f"  Device             : {device}\n")
print(f"  {'Layers':<28}: {cfg.n_layers}")
print(f"  {'Hidden dim (d_model)':<28}: {cfg.d_model}")
print(f"  {'Attention heads':<28}: {cfg.n_heads}")
print(f"  {'Head dim':<28}: {cfg.head_dim}")
print(f"  {'FFN inner dim (d_ff)':<28}: {cfg.d_ff}  ({cfg.d_ff // cfg.d_model}x expansion)")
print(f"  {'Context window (seq_len)':<28}: {cfg.seq_len}")
print(f"  {'Vocabulary size':<28}: {cfg.vocab_size:,}")
print(f"  {'Dropout':<28}: {cfg.dropout}")
print(f"  {'Bias in projections':<28}: {cfg.bias}")
print(f"  {'Weight tying emb↔head':<28}: {cfg.weight_tying}")
print(f"  {'Gradient checkpointing':<28}: {cfg.grad_checkpoint}")


# ─────────────────────────────────────────────────────────────────────────────
# Build model
# ─────────────────────────────────────────────────────────────────────────────

model = GPT(cfg).to(device)


# ─────────────────────────────────────────────────────────────────────────────
# Parameter table
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{SEP}")
print("  PARAMETER BREAKDOWN")
print(SEP)
print(f"  {'Component':<42}  {'Parameters':>14}   (M)")
print(LINE)

# Embedding layers
wte_n = cfg.vocab_size * cfg.d_model
wpe_n = cfg.seq_len    * cfg.d_model
print(f"  {'Token Embedding  (wte)':<42}  {fmt(wte_n)}")
print(f"  {'Position Embedding (wpe)':<42}  {fmt(wpe_n)}")
print(LINE)

# Per-block breakdown (show one block in detail, then summary for 12)
block      = model.transformer.h[0]
ln1_n      = sum(p.numel() for p in block.ln_1.parameters())
cattn_n    = sum(p.numel() for p in block.attn.c_attn.parameters())
cproj_n    = sum(p.numel() for p in block.attn.c_proj.parameters())
ln2_n      = sum(p.numel() for p in block.ln_2.parameters())
ffn_fc_n   = sum(p.numel() for p in block.ffn.c_fc.parameters())
ffn_proj_n = sum(p.numel() for p in block.ffn.c_proj.parameters())
block_n    = sum(p.numel() for p in block.parameters())

print(f"  {'TransformerBlock [0]  (detail)':<42}  {fmt(block_n)}")
print(f"  {'  ln_1  (LayerNorm)':<42}  {ln1_n:>14,}")
print(f"  {'  attn.c_attn  (QKV fused)':<42}  {cattn_n:>14,}")
print(f"       shape: [{cfg.d_model} -> {3*cfg.d_model}]  bias={cfg.bias}")
print(f"  {'  attn.c_proj  (output)':<42}  {cproj_n:>14,}")
print(f"       shape: [{cfg.d_model} -> {cfg.d_model}]   bias={cfg.bias}")
print(f"  {'  ln_2  (LayerNorm)':<42}  {ln2_n:>14,}")
print(f"  {'  ffn.c_fc   (expand)':<42}  {ffn_fc_n:>14,}")
print(f"       shape: [{cfg.d_model} -> {cfg.d_ff}]  bias={cfg.bias}")
print(f"  {'  ffn.c_proj (contract)':<42}  {ffn_proj_n:>14,}")
print(f"       shape: [{cfg.d_ff} -> {cfg.d_model}]  bias={cfg.bias}")
print(LINE)

all_blocks_n = sum(sum(p.numel() for p in b.parameters()) for b in model.transformer.h)
print(f"  {'All 12 TransformerBlocks combined':<42}  {fmt(all_blocks_n)}")
print(f"     = {cfg.n_layers} blocks x {block_n:,} params/block")
print(LINE)

ln_f_n  = sum(p.numel() for p in model.transformer.ln_f.parameters())
head_n  = sum(p.numel() for p in model.lm_head.parameters()) if not cfg.weight_tying else 0
print(f"  {'Final LayerNorm (ln_f)':<42}  {fmt(ln_f_n)}")
print(f"  {'LM Head':<42}  {'weight-tied -> 0 extra' if cfg.weight_tying else fmt(head_n)}")
print(SEP)

total   = model.num_params(include_embeddings=True)
no_emb  = model.num_params(include_embeddings=False)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n  {'TOTAL parameters':<42}  {fmt(total)}")
print(f"  {'  — excl. position embedding':<42}  {fmt(no_emb)}")
print(f"  {'  — trainable':<42}  {fmt(trainable)}")


# ─────────────────────────────────────────────────────────────────────────────
# Memory estimates
# ─────────────────────────────────────────────────────────────────────────────

mem = model.estimate_memory_mb()
print(f"\n{SEP}")
print("  MEMORY ESTIMATES")
print(SEP)
print(f"  Params in FP32                   :  {mem['params_fp32_MB']:>7.0f} MB")
print(f"  Params in BF16/FP16              :  {mem['params_bf16_MB']:>7.0f} MB")
print(f"  Training (FP32)  params+grads+Adam:  {mem['training_fp32_MB']:>7.0f} MB")
print(f"  Training (mixed) BF16 + FP32 Adam:  {mem['training_mixed_MB']:>7.0f} MB")
print(f"\n  Note: activation memory (not shown) depends on batch size and seq_len.")
print(f"        Gradient checkpointing reduces activation memory at ~33% compute cost.")


# ─────────────────────────────────────────────────────────────────────────────
# Optimizer breakdown
# ─────────────────────────────────────────────────────────────────────────────

optimizer = model.configure_optimizer(
    lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95), device_type=str(device)
)
decay_n = sum(
    p.numel() for g in optimizer.param_groups for p in g["params"]
    if g["weight_decay"] > 0
)
no_decay_n = sum(
    p.numel() for g in optimizer.param_groups for p in g["params"]
    if g["weight_decay"] == 0
)

print(f"\n{SEP}")
print("  ADAMW OPTIMIZER")
print(SEP)
print(f"  Optimizer      : AdamW  (lr=6e-4, β=(0.9, 0.95))")
print(f"  Param groups   : 2")
print(f"    weight_decay=0.1  (weight matrices ≥2D) : {decay_n:>14,} params")
print(f"    weight_decay=0.0  (biases, LN params)   : {no_decay_n:>14,} params")


# ─────────────────────────────────────────────────────────────────────────────
# Forward pass — standard FP32
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{SEP}")
print("  FORWARD PASS VERIFICATION")
print(SEP)

B, T = 2, cfg.seq_len
x_dummy = torch.randint(0, cfg.vocab_size, (B, T), device=device)
y_dummy = torch.randint(0, cfg.vocab_size, (B, T), device=device)

model.eval()
with torch.no_grad():
    t0     = time.perf_counter()
    logits, loss = model(x_dummy, y_dummy)
    elapsed = time.perf_counter() - t0

print(f"  Input  shape   : {tuple(x_dummy.shape)}")
print(f"  Target shape   : {tuple(y_dummy.shape)}")
print(f"  Logits shape   : {tuple(logits.shape)}")
print(f"  Loss (random)  : {loss.item():.4f}  (expect ~ln({cfg.vocab_size})={math.log(cfg.vocab_size):.2f})")
print(f"  FP32 forward   : {elapsed*1000:.1f} ms  (batch={B}, seq={T})")


# ─────────────────────────────────────────────────────────────────────────────
# Mixed precision forward pass
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{SEP}")
print("  MIXED PRECISION  (BF16 autocast)")
print(SEP)

amp_dtype     = torch.bfloat16 if device.type == "cpu" else torch.float16
amp_supported = True

try:
    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
            logits_amp, loss_amp = model(x_dummy, y_dummy)
        elapsed_amp = time.perf_counter() - t0

    print(f"  dtype in autocast : {amp_dtype}")
    print(f"  Logits dtype      : {logits_amp.dtype}")
    print(f"  Loss (random)     : {loss_amp.item():.4f}")
    print(f"  BF16 forward      : {elapsed_amp*1000:.1f} ms  (batch={B}, seq={T})")
    speedup = elapsed / elapsed_amp
    print(f"  Speedup vs FP32   : {speedup:.2f}x  {'(faster)' if speedup > 1 else '(slower on CPU — normal)'}")

except Exception as e:
    amp_supported = False
    print(f"  Mixed precision unavailable: {e}")

print(f"\n  Note: BF16 autocast may be slower on CPU (no tensor cores).")
print(f"        On CUDA (e.g. A100, RTX 30xx+) expect 1.5-3x speedup.")


# ─────────────────────────────────────────────────────────────────────────────
# Gradient checkpointing — backward pass comparison
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{SEP}")
print("  GRADIENT CHECKPOINTING")
print(SEP)

def timed_backward(model: GPT, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.train()
    model.zero_grad()
    t0 = time.perf_counter()
    _, loss = model(x, y)
    loss.backward()
    return time.perf_counter() - t0, loss.item()

x_train = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len), device=device)
y_train = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len), device=device)

# without grad checkpoint
model.gradient_checkpointing_disable()
t_no_ckpt, loss_no_ckpt = timed_backward(model, x_train, y_train)

# with grad checkpoint
model.gradient_checkpointing_enable()
t_ckpt, loss_ckpt = timed_backward(model, x_train, y_train)

model.gradient_checkpointing_disable()  # reset to default

print(f"  Backward pass WITHOUT grad checkpointing : {t_no_ckpt*1000:.1f} ms  (loss={loss_no_ckpt:.4f})")
print(f"  Backward pass WITH    grad checkpointing : {t_ckpt*1000:.1f} ms  (loss={loss_ckpt:.4f})")
overhead = (t_ckpt - t_no_ckpt) / t_no_ckpt * 100
print(f"  Compute overhead     : {overhead:+.1f}%  (recomputes activations)")
print(f"\n  Grad checkpointing trades ~33% more compute for ~40-60% less")
print(f"  activation memory — valuable when VRAM is the bottleneck on GPU.")


# ─────────────────────────────────────────────────────────────────────────────
# Architecture diagram (ASCII)
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{SEP}")
print("  ARCHITECTURE  (pre-norm GPT, 12 blocks)")
print(SEP)
print(f"""
  Input tokens  (B, {cfg.seq_len})
       |
  [TokenEmbed wte]  [{cfg.vocab_size:,} -> {cfg.d_model}]   {wte_n/1e6:.1f}M params
  [PosEmbed   wpe]  [{cfg.seq_len}     -> {cfg.d_model}]   {wpe_n/1e6:.2f}M params
  [Dropout  p={cfg.dropout}]
       |
  x {cfg.n_layers} TransformerBlocks  ({all_blocks_n/1e6:.1f}M params total)
  |----------------------------------|
  |  LayerNorm (ln_1)                |
  |  CausalSelfAttention             |
  |    QKV fused [{cfg.d_model} -> {3*cfg.d_model}]         |
  |    {cfg.n_heads} heads x head_dim={cfg.head_dim}              |
  |    FlashAttn (is_causal=True)    |
  |    out_proj  [{cfg.d_model} -> {cfg.d_model}]          |
  |  + residual                      |
  |  LayerNorm (ln_2)                |
  |  FeedForward                     |
  |    Linear [{cfg.d_model} -> {cfg.d_ff}] GELU    |
  |    Linear [{cfg.d_ff} -> {cfg.d_model}]      |
  |  + residual                      |
  |----------------------------------|
       |
  [LayerNorm ln_f]
  [LM Head   {cfg.d_model} -> {cfg.vocab_size:,}]  (weight-tied, 0 extra params)
       |
  Logits  (B, {cfg.seq_len}, {cfg.vocab_size:,})
  Loss = CrossEntropy(logits, targets)
""")

print(SEP)
print(f"  Total: {total/1e6:.2f}M parameters  |  device: {device}")
print(SEP)
