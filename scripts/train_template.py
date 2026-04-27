"""
GPT training loop.

Features:
  - Mixed precision (BF16 on CPU, FP16 on CUDA via torch.amp.autocast)
  - Gradient checkpointing (enable via --grad-checkpoint flag or config)
  - AdamW with weight-decay groups
  - Cosine LR schedule with linear warm-up
  - Gradient clipping
  - Periodic validation, checkpoint saving, loss curve

Run from project root:
    python -X utf8 scripts/train_template.py
    python -X utf8 scripts/train_template.py --grad-checkpoint
"""

from __future__ import annotations
import os, sys, time, math, json, argparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from model   import GPT, GPTConfig
from dataset import get_dataloaders_from_meta

# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--config",           default=os.path.join(ROOT, "configs", "gpt_base.json"))
parser.add_argument("--batch-size",  type=int,   default=4)
parser.add_argument("--max-steps",   type=int,   default=1000,
                    help="Total training steps (use --max-steps 0 to run full dataset)")
parser.add_argument("--eval-every",  type=int,   default=100)
parser.add_argument("--save-every",  type=int,   default=500)
parser.add_argument("--grad-checkpoint", action="store_true")
parser.add_argument("--no-amp",      action="store_true", help="Disable mixed precision")
args = parser.parse_args()

# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────

device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_type = device.type
amp_dtype   = torch.bfloat16 if device_type == "cpu" else torch.float16
use_amp     = not args.no_amp

# GradScaler is only meaningful with FP16 on CUDA
# (BF16 has FP32-like range so no scaling needed)
use_scaler  = device_type == "cuda" and amp_dtype == torch.float16
scaler      = torch.amp.GradScaler(device_type, enabled=use_scaler)

os.makedirs(os.path.join(ROOT, "models", "checkpoints"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "logs"),                  exist_ok=True)

print("=" * 68)
print("  GPT TRAINING")
print("=" * 68)
print(f"  Device        : {device}")
print(f"  Mixed prec.   : {'enabled  dtype=' + str(amp_dtype) if use_amp else 'disabled (FP32)'}")
print(f"  Grad checkpoint: {args.grad_checkpoint}")
print(f"  Batch size    : {args.batch_size}")
print(f"  Max steps     : {args.max_steps or 'full dataset'}")

# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

cfg = GPTConfig.from_json(args.config)
cfg.grad_checkpoint = args.grad_checkpoint

model = GPT(cfg).to(device)
if args.grad_checkpoint:
    model.gradient_checkpointing_enable()

total_params = model.num_params()
print(f"  Parameters    : {total_params/1e6:.2f}M")

# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

train_loader, val_loader, meta = get_dataloaders_from_meta(
    batch_size=args.batch_size
)
steps_per_epoch = len(train_loader)
total_steps     = args.max_steps if args.max_steps > 0 else steps_per_epoch

print(f"  Train batches : {len(train_loader):,}  (using first {total_steps})")
print(f"  Val   batches : {len(val_loader):,}")

# ─────────────────────────────────────────────────────────────────────────────
# Optimizer + LR schedule
# ─────────────────────────────────────────────────────────────────────────────

optimizer = model.configure_optimizer(
    lr=cfg.lr if hasattr(cfg, "lr") else 6e-4,
    weight_decay=0.1,
    betas=(0.9, 0.95),
    device_type=device_type,
)

# Load schedule params from config json
with open(args.config) as f:
    raw_cfg = json.load(f)
warmup_steps   = raw_cfg.get("warmup_steps",    200)
lr_decay_steps = raw_cfg.get("lr_decay_steps", 20000)
min_lr         = raw_cfg.get("min_lr",          6e-5)
max_lr         = raw_cfg.get("lr",              6e-4)
grad_clip      = raw_cfg.get("grad_clip",       1.0)


def cosine_lr(step: int) -> float:
    """Linear warm-up then cosine decay to min_lr."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > lr_decay_steps:
        return min_lr
    ratio = (step - warmup_steps) / (lr_decay_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


def set_lr(optimizer: torch.optim.Optimizer, lr: float):
    for g in optimizer.param_groups:
        g["lr"] = lr


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: GPT, loader, max_batches: int = 50) -> float:
    model.eval()
    total, count = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(x, y)
        total += loss.item()
        count += 1
    model.train()
    return total / max(count, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

train_losses, val_losses, lrs = [], [], []
best_val_loss = float("inf")
step          = 0
t_start       = time.perf_counter()

print(f"\n{'Step':>7}  {'LR':>9}  {'Train Loss':>11}  {'Val Loss':>10}  {'ms/step':>8}")
print("-" * 57)

model.train()
data_iter = iter(train_loader)

pbar = tqdm(total=total_steps, desc="Training", unit="step", ncols=80)

while step < total_steps:
    # ── fetch next batch, cycling through the dataset ────────────────────────
    try:
        x_batch, y_batch = next(data_iter)
    except StopIteration:
        data_iter = iter(train_loader)
        x_batch, y_batch = next(data_iter)

    x_batch = x_batch.to(device)
    y_batch = y_batch.to(device)

    # ── LR schedule ──────────────────────────────────────────────────────────
    lr = cosine_lr(step)
    set_lr(optimizer, lr)

    # ── forward + backward ───────────────────────────────────────────────────
    t_step = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)

    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
        _, loss = model(x_batch, y_batch)

    # scaler.scale(loss) == loss when scaler is disabled (CPU / BF16 path)
    scaler.scale(loss).backward()

    # Gradient clipping
    if grad_clip > 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    scaler.step(optimizer)
    scaler.update()

    ms_per_step = (time.perf_counter() - t_step) * 1000
    train_losses.append(loss.item())
    lrs.append(lr)
    step += 1
    pbar.update(1)

    # ── periodic logging ─────────────────────────────────────────────────────
    if step % args.eval_every == 0 or step == total_steps:
        val_loss = evaluate(model, val_loader)
        val_losses.append((step, val_loss))
        avg_train = sum(train_losses[-args.eval_every:]) / min(args.eval_every, len(train_losses))
        pbar.write(
            f"  {step:>6}  {lr:>9.2e}  {avg_train:>11.4f}  {val_loss:>10.4f}  {ms_per_step:>7.1f}"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(ROOT, "models", "checkpoints", "best_model.pt")
            torch.save({
                "step":       step,
                "model":      model.state_dict(),
                "optimizer":  optimizer.state_dict(),
                "config":     cfg.__dict__,
                "val_loss":   val_loss,
            }, ckpt_path)

    # ── periodic checkpoint ───────────────────────────────────────────────────
    if step % args.save_every == 0:
        ckpt_path = os.path.join(ROOT, "models", "checkpoints", f"step_{step:06d}.pt")
        torch.save({
            "step":      step,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config":    cfg.__dict__,
        }, ckpt_path)

pbar.close()

# ─────────────────────────────────────────────────────────────────────────────
# Final summary
# ─────────────────────────────────────────────────────────────────────────────

elapsed = time.perf_counter() - t_start
print(f"\n  Training complete in {elapsed:.1f}s  ({step} steps)")
print(f"  Best val loss : {best_val_loss:.4f}")
print(f"  Checkpoint    : models/checkpoints/best_model.pt")

# ── Loss curve ────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(train_losses, alpha=0.6, linewidth=0.8, label="train")
if val_losses:
    ax1.plot(*zip(*val_losses), "o-", label="val")
ax1.set_xlabel("Step")
ax1.set_ylabel("Loss")
ax1.set_title("Training & Validation Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(lrs)
ax2.set_xlabel("Step")
ax2.set_ylabel("Learning Rate")
ax2.set_title("Cosine LR Schedule")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
curve_path = os.path.join(ROOT, "logs", "training_loss.png")
plt.savefig(curve_path, dpi=120)
print(f"  Loss curve    : {curve_path}")
