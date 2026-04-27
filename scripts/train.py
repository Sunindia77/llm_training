"""
Production GPT training loop.

Features
--------
  Epoch-based training  -- 2-3 epochs with optional hard step cap
  Gradient accumulation -- simulates larger batch sizes without extra RAM
  Mixed precision       -- BF16 on CPU, FP16 + GradScaler on CUDA
  Gradient checkpointing (--grad-checkpoint)
  torch.compile          (--compile, CUDA-only; skipped gracefully elsewhere)
  AdamW + cosine LR with linear warm-up
  Gradient clipping
  Early stopping        -- patience over val-loss improvements
  Checkpoint rotation   -- keeps last N periodic saves + always keeps best/latest
  Auto-resume           -- (--resume) restores full training state from latest.pt
  Live matplotlib plots -- updated every eval interval, saved to logs/
  Optional TensorBoard  -- auto-detected; install with: pip install tensorboard
  JSON metrics log      -- logs/metrics.jsonl, one line per eval step
  Tokens/sec throughput and ETA display

Usage
-----
  # Smoke test — tiny model + in-memory data (fast on CPU, no OneDrive I/O)
  python -X utf8 scripts/train.py --config configs/gpt_debug.json --tiny-data \
      --max-steps 50 --eval-every 25 --save-every 50 --batch-size 4

  # 2 epochs on wikitext-103 with gradient accumulation (eff. batch = 4 × 4 = 16)
  python -X utf8 scripts/train.py --epochs 2 --accum-steps 4

  # Full 3-epoch run with grad checkpointing (saves GPU VRAM)
  python -X utf8 scripts/train.py --epochs 3 --grad-checkpoint --max-steps 0

  # Resume an interrupted run
  python -X utf8 scripts/train.py --resume

NOTE — OneDrive performance:
  The project lives under OneDrive. Random mmap access to large .npy files can
  be slow due to cloud-sync page faults. For real training, either:
    a) Move the processed data outside OneDrive, or
    b) Pre-load the dataset with  numpy.load(...) (no mmap_mode)  to RAM first.
  The --tiny-data flag bypasses I/O entirely for loop / correctness testing.
"""

from __future__ import annotations
import os, sys, time, math, json, argparse, shutil
from pathlib import Path
from dataclasses import dataclass, asdict
from collections import deque

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
from model   import GPT, GPTConfig
from dataset import get_dataloaders_from_meta

# ── optional TensorBoard ───────────────────────────────────────────────────────
try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    _TB_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    # ── Data ──────────────────────────────────────────────────────────────────
    batch_size:      int   = 4
    num_workers:     int   = 0       # 0 required on Windows
    # ── Schedule ──────────────────────────────────────────────────────────────
    epochs:          int   = 3
    max_steps:       int   = 500     # hard cap; 0 = run full epochs
    eval_every:      int   = 100     # optimizer steps between val runs
    save_every:      int   = 500     # optimizer steps between periodic checkpoints
    log_every:       int   = 10      # steps between console/TB scalar logs
    eval_batches:    int   = 80      # val batches per eval (None = full val set)
    # ── Optimisation ──────────────────────────────────────────────────────────
    lr:              float = 6e-4
    min_lr:          float = 6e-5
    weight_decay:    float = 0.1
    beta1:           float = 0.9
    beta2:           float = 0.95
    grad_clip:       float = 1.0
    warmup_steps:    int   = 200
    lr_decay_steps:  int   = 20_000
    accum_steps:     int   = 1       # gradient accumulation micro-steps
    # ── Efficiency ────────────────────────────────────────────────────────────
    mixed_precision: bool  = True
    grad_checkpoint: bool  = False
    compile_model:   bool  = False   # torch.compile (CUDA only)
    # ── Stopping ──────────────────────────────────────────────────────────────
    patience:        int   = 5       # eval rounds without improvement → stop
    min_delta:       float = 1e-3
    # ── Data source ───────────────────────────────────────────────────────────
    tiny_data:       bool  = False   # use in-memory random data (bypasses OneDrive I/O)
    tiny_samples:    int   = 2000    # number of sequences in tiny train set
    # ── Paths / run ───────────────────────────────────────────────────────────
    model_config:    str   = str(ROOT / "configs" / "gpt_base.json")
    resume:          bool  = False
    keep_n_ckpts:    int   = 3       # how many periodic checkpoints to retain


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopper:
    """Signals when val loss hasn't improved for `patience` consecutive evals."""

    def __init__(self, patience: int, min_delta: float = 1e-3):
        self.patience  = patience
        self.min_delta = min_delta
        self.best      = float("inf")
        self.counter   = 0

    @property
    def should_stop(self) -> bool:
        return self.counter >= self.patience

    def update(self, val_loss: float) -> bool:
        """Returns True if this is a new best."""
        if val_loss < self.best - self.min_delta:
            self.best    = val_loss
            self.counter = 0
            return True
        self.counter += 1
        return False


class CheckpointManager:
    """Saves checkpoints and rotates old periodic ones."""

    def __init__(self, ckpt_dir: Path, keep_n: int = 3):
        self.ckpt_dir = ckpt_dir
        self.keep_n   = keep_n
        self._ring: deque[Path] = deque()

    def _atomic_save(self, state: dict, path: Path):
        """Write to a temp file then rename — avoids corrupt checkpoints on crash."""
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def save_periodic(self, state: dict, step: int) -> Path:
        path = self.ckpt_dir / f"step_{step:07d}.pt"
        self._atomic_save(state, path)
        self._ring.append(path)
        # Rotate: unlink oldest if over limit
        while len(self._ring) > self.keep_n:
            old = self._ring.popleft()
            if old.exists():
                old.unlink()
        return path

    def save_best(self, state: dict) -> Path:
        path = self.ckpt_dir / "best_model.pt"
        self._atomic_save(state, path)
        return path

    def save_latest(self, state: dict) -> Path:
        path = self.ckpt_dir / "latest.pt"
        self._atomic_save(state, path)
        return path

    def load_latest(self) -> dict:
        return torch.load(
            self.ckpt_dir / "latest.pt",
            map_location="cpu",
            weights_only=False,
        )

    def latest_exists(self) -> bool:
        return (self.ckpt_dir / "latest.pt").exists()


def smooth_ema(values: list[float], alpha: float = 0.9) -> list[float]:
    out, ema = [], None
    for v in values:
        ema = v if ema is None else alpha * ema + (1 - alpha) * v
        out.append(ema)
    return out


def cosine_lr(step: int, max_lr: float, min_lr: float,
              warmup: int, decay_end: int) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= decay_end:
        return min_lr
    t = (step - warmup) / (decay_end - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * t))


# ─────────────────────────────────────────────────────────────────────────────
# In-memory dataset (no disk I/O — use for smoke tests or when data is on
# a cloud-synced drive like OneDrive that causes slow random-access reads)
# ─────────────────────────────────────────────────────────────────────────────

class TinyDataset(Dataset):
    """
    Generates random token sequences entirely in RAM.
    Useful for verifying training-loop correctness without data I/O.
    Each __getitem__ returns (x, y) where y = x shifted right by 1.
    """

    def __init__(self, n_samples: int, seq_len: int, vocab_size: int = 50257):
        # Pre-generate all sequences once at construction time
        self.data = torch.randint(0, vocab_size, (n_samples, seq_len + 1))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        row = self.data[idx]
        return row[:-1].long(), row[1:].long()


def make_tiny_loaders(
    n_train: int,
    n_val:   int,
    seq_len: int,
    batch_size: int,
    vocab_size: int = 50257,
) -> tuple[DataLoader, DataLoader]:
    train_ds = TinyDataset(n_train, seq_len, vocab_size)
    val_ds   = TinyDataset(n_val,   seq_len, vocab_size)
    kw = dict(batch_size=batch_size, num_workers=0, pin_memory=False, drop_last=True)
    return DataLoader(train_ds, shuffle=True, **kw), DataLoader(val_ds, shuffle=False, **kw)


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:

    def __init__(self, tcfg: TrainConfig):
        self.tcfg = tcfg

        # ── directories ───────────────────────────────────────────────────────
        self.ckpt_dir = ROOT / "models" / "checkpoints"
        self.log_dir  = ROOT / "logs"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # ── device ────────────────────────────────────────────────────────────
        self.device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_type = self.device.type

        if self.device_type == "cuda":
            # Allow TF32 on Ampere+ GPUs — negligible accuracy loss, ~3x faster
            torch.set_float32_matmul_precision("high")
            print(f"  GPU: {torch.cuda.get_device_name(0)}")

        # ── AMP ───────────────────────────────────────────────────────────────
        self.amp_dtype = (
            torch.bfloat16 if self.device_type == "cpu" else torch.float16
        )
        self.use_amp = tcfg.mixed_precision
        # GradScaler only helps with FP16 on CUDA (BF16 has wide dynamic range)
        use_scaler   = self.device_type == "cuda" and self.amp_dtype == torch.float16
        self.scaler  = torch.amp.GradScaler(self.device_type, enabled=use_scaler)

        # ── model ─────────────────────────────────────────────────────────────
        self.mcfg  = GPTConfig.from_json(tcfg.model_config)
        self.mcfg.grad_checkpoint = tcfg.grad_checkpoint
        self.model = GPT(self.mcfg).to(self.device)

        if tcfg.grad_checkpoint:
            self.model.gradient_checkpointing_enable()

        # torch.compile — only on CUDA, silently skip otherwise
        if tcfg.compile_model:
            if self.device_type == "cuda":
                try:
                    self.model = torch.compile(self.model)
                    print("  torch.compile: enabled")
                except Exception as e:
                    print(f"  torch.compile: skipped ({e})")
            else:
                print("  torch.compile: skipped (CPU — no benefit without CUDA)")

        # ── data ──────────────────────────────────────────────────────────────
        if tcfg.tiny_data:
            # In-memory random data: fast on CPU, no OneDrive I/O overhead.
            # seq_len matches the model so no truncation is needed.
            n_val = max(tcfg.batch_size * 20, 200)
            self.train_loader, self.val_loader = make_tiny_loaders(
                n_train=tcfg.tiny_samples,
                n_val=n_val,
                seq_len=self.mcfg.seq_len,
                batch_size=tcfg.batch_size,
                vocab_size=self.mcfg.vocab_size,
            )
            self.meta = {"seq_len": self.mcfg.seq_len, "vocab_size": self.mcfg.vocab_size}
            print(f"  Data: TinyDataset  "
                  f"(train={tcfg.tiny_samples}, val={n_val}, seq={self.mcfg.seq_len})")
        else:
            self.train_loader, self.val_loader, self.meta = get_dataloaders_from_meta(
                batch_size=tcfg.batch_size,
                num_workers=tcfg.num_workers,
            )
            data_seq = self.meta["seq_len"] - 1   # LMDataset strips one token
            if data_seq != self.mcfg.seq_len - 1:
                print(f"  Note: data seq_len={data_seq+1}, model seq_len={self.mcfg.seq_len} "
                      f"— sequences will be truncated to model context window.")
        self.steps_per_epoch = len(self.train_loader) // tcfg.accum_steps

        # ── optimizer ─────────────────────────────────────────────────────────
        self.optimizer = self.model.configure_optimizer(
            lr=tcfg.lr,
            weight_decay=tcfg.weight_decay,
            betas=(tcfg.beta1, tcfg.beta2),
            device_type=self.device_type,
        )

        # ── managers ──────────────────────────────────────────────────────────
        self.ckpt_mgr     = CheckpointManager(self.ckpt_dir, keep_n=tcfg.keep_n_ckpts)
        self.early_stopper = EarlyStopper(tcfg.patience, tcfg.min_delta)

        # ── TensorBoard ───────────────────────────────────────────────────────
        self.writer = None
        if _TB_AVAILABLE:
            tb_dir = self.log_dir / "tensorboard"
            self.writer = SummaryWriter(log_dir=str(tb_dir))
            print(f"  TensorBoard: enabled  (tensorboard --logdir {tb_dir})")
        else:
            print("  TensorBoard: not installed  (pip install tensorboard)")

        # ── metrics log ───────────────────────────────────────────────────────
        self.metrics_path = self.log_dir / "metrics.jsonl"

        # ── state (overwritten if resuming) ───────────────────────────────────
        self.global_step  = 0   # optimizer steps taken
        self.start_epoch  = 1
        self.best_val     = float("inf")
        self.train_log: list[tuple[int, float]] = []   # (step, loss)
        self.val_log:   list[tuple[int, float]] = []
        self.lr_log:    list[tuple[int, float]] = []
        self.tps_log:   list[tuple[int, float]] = []   # tokens per second

        # ── resume ────────────────────────────────────────────────────────────
        if tcfg.resume and self.ckpt_mgr.latest_exists():
            self._load_checkpoint()

        # ── tokens per step (for throughput) ─────────────────────────────────
        self.tokens_per_step = (
            tcfg.batch_size * tcfg.accum_steps * self.mcfg.seq_len
        )

    # ── checkpoint I/O ────────────────────────────────────────────────────────

    def _checkpoint_state(self) -> dict:
        return {
            "global_step": self.global_step,
            "start_epoch": self.start_epoch,
            "best_val":    self.best_val,
            "model":       self.model.state_dict(),
            "optimizer":   self.optimizer.state_dict(),
            "scaler":      self.scaler.state_dict(),
            "train_log":   self.train_log,
            "val_log":     self.val_log,
            "lr_log":      self.lr_log,
            "tps_log":     self.tps_log,
            "mcfg":        asdict(self.mcfg),
            "tcfg":        asdict(self.tcfg),
        }

    def _load_checkpoint(self):
        state = self.ckpt_mgr.load_latest()
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.global_step = state["global_step"]
        self.start_epoch = state.get("start_epoch", 1)
        self.best_val    = state.get("best_val", float("inf"))
        self.train_log   = state.get("train_log", [])
        self.val_log     = state.get("val_log", [])
        self.lr_log      = state.get("lr_log", [])
        self.tps_log     = state.get("tps_log", [])
        print(f"  Resumed from step {self.global_step} (best val={self.best_val:.4f})")

    # ── LR schedule ───────────────────────────────────────────────────────────

    def _get_lr(self) -> float:
        return cosine_lr(
            self.global_step,
            self.tcfg.lr, self.tcfg.min_lr,
            self.tcfg.warmup_steps, self.tcfg.lr_decay_steps,
        )

    def _apply_lr(self):
        lr = self._get_lr()
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        return lr

    # ── validation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _evaluate(self) -> float:
        self.model.eval()
        total, n = 0.0, 0
        limit = self.tcfg.eval_batches
        for i, (x, y) in enumerate(self.val_loader):
            if limit and i >= limit:
                break
            x, y = x.to(self.device), y.to(self.device)
            max_t = self.mcfg.seq_len - 1
            if x.size(1) > max_t:
                x, y = x[:, :max_t], y[:, :max_t]
            with torch.amp.autocast(
                device_type=self.device_type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                _, loss = self.model(x, y)
            total += loss.item()
            n += 1
        self.model.train()
        return total / max(n, 1)

    # ── single optimizer step (over accum_steps micro-batches) ────────────────

    def _train_step(self, data_iter) -> tuple[float, float, object]:
        """
        Accumulate gradients over `accum_steps` micro-batches, then step.
        Returns (accumulated_loss, tokens_per_sec, updated_data_iter).
        """
        self.optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        t0 = time.perf_counter()

        for micro in range(self.tcfg.accum_steps):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                x, y = next(data_iter)

            x, y = x.to(self.device), y.to(self.device)

            # Truncate to model's context window if the dataset uses longer seqs
            max_t = self.mcfg.seq_len - 1
            if x.size(1) > max_t:
                x, y = x[:, :max_t], y[:, :max_t]

            with torch.amp.autocast(
                device_type=self.device_type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                _, loss = self.model(x, y)

            # Scale loss by 1/accum_steps so averaged gradient matches
            # a single forward on (accum_steps * batch_size) samples
            scaled = loss / self.tcfg.accum_steps
            self.scaler.scale(scaled).backward()
            accum_loss += loss.item() / self.tcfg.accum_steps

        # Clip and step
        if self.tcfg.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.grad_clip)

        self.scaler.step(self.optimizer)
        self.scaler.update()

        elapsed  = time.perf_counter() - t0
        tok_per_sec = self.tokens_per_step / max(elapsed, 1e-9)

        return accum_loss, tok_per_sec, data_iter

    # ── live plot ─────────────────────────────────────────────────────────────

    def _plot(self, epoch: int):
        if not self.train_log:
            return

        t_steps, t_losses = zip(*self.train_log)
        t_smooth          = smooth_ema(list(t_losses), alpha=0.95)

        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        fig.suptitle(
            f"Training — epoch {epoch} / step {self.global_step}",
            fontsize=13,
        )

        # ── Train loss ────────────────────────────────────────────────────────
        ax = axes[0, 0]
        ax.plot(t_steps, t_losses,  alpha=0.25, linewidth=0.7, color="steelblue", label="raw")
        ax.plot(t_steps, t_smooth,  linewidth=1.5,  color="steelblue", label="EMA")
        if self.val_log:
            v_steps, v_losses = zip(*self.val_log)
            ax.plot(v_steps, v_losses, "o--", color="tomato", linewidth=1.5,
                    markersize=4, label="val")
        ax.set_xlabel("Optimizer step");  ax.set_ylabel("Cross-entropy loss")
        ax.set_title("Train / Val Loss");  ax.legend(fontsize=8);  ax.grid(alpha=0.3)

        # ── Val loss alone ────────────────────────────────────────────────────
        ax = axes[0, 1]
        if self.val_log:
            ax.plot(v_steps, v_losses, "o-", color="tomato", linewidth=1.5, markersize=5)
            # horizontal best line
            ax.axhline(self.best_val, color="green", linestyle="--", linewidth=1,
                       label=f"best={self.best_val:.4f}")
            ax.legend(fontsize=8)
        ax.set_xlabel("Optimizer step");  ax.set_ylabel("Val loss")
        ax.set_title("Validation Loss");  ax.grid(alpha=0.3)

        # ── Learning rate ─────────────────────────────────────────────────────
        ax = axes[1, 0]
        if self.lr_log:
            lr_s, lr_v = zip(*self.lr_log)
            ax.plot(lr_s, lr_v, color="purple", linewidth=1.5)
        ax.set_xlabel("Optimizer step");  ax.set_ylabel("LR")
        ax.set_title("Learning Rate Schedule");  ax.grid(alpha=0.3)

        # ── Tokens / sec ──────────────────────────────────────────────────────
        ax = axes[1, 1]
        if self.tps_log:
            tp_s, tp_v = zip(*self.tps_log)
            ax.plot(tp_s, tp_v, color="darkorange", linewidth=1.0, alpha=0.7)
            # rolling mean
            win = max(1, len(tp_v) // 20)
            rolled = [
                sum(tp_v[max(0, i-win):i+1]) / min(i+1, win+1)
                for i in range(len(tp_v))
            ]
            ax.plot(tp_s, rolled, color="darkorange", linewidth=2)
        ax.set_xlabel("Optimizer step");  ax.set_ylabel("Tokens / sec")
        ax.set_title("Throughput");  ax.grid(alpha=0.3)

        plt.tight_layout()
        plot_path = self.log_dir / "training_curves.png"
        plt.savefig(plot_path, dpi=120)
        plt.close(fig)

    # ── metrics to JSONL ──────────────────────────────────────────────────────

    def _log_metrics(self, val_loss: float, lr: float, tok_per_sec: float):
        row = {
            "step":        self.global_step,
            "epoch":       self.start_epoch,
            "train_loss":  round(self.train_log[-1][1], 6) if self.train_log else None,
            "val_loss":    round(val_loss, 6),
            "lr":          lr,
            "tok_per_sec": round(tok_per_sec, 1),
        }
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if self.writer:
            self.writer.add_scalar("loss/val",   val_loss,    self.global_step)
            self.writer.add_scalar("lr",         lr,          self.global_step)
            self.writer.add_scalar("throughput", tok_per_sec, self.global_step)

    # ── single epoch ──────────────────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> bool:
        """
        Train one epoch. Returns True if early-stopping was triggered.
        """
        self.model.train()
        data_iter = iter(self.train_loader)

        # Determine how many optimizer steps to run this epoch
        if self.tcfg.max_steps > 0:
            remaining = self.tcfg.max_steps - self.global_step
            if remaining <= 0:
                return False
            epoch_steps = min(self.steps_per_epoch, remaining)
        else:
            epoch_steps = self.steps_per_epoch

        pbar = tqdm(
            total=epoch_steps,
            desc=f"Epoch {epoch}/{self.tcfg.epochs}",
            unit="step",
            ncols=88,
            leave=True,
        )

        recent_losses: deque[float] = deque(maxlen=self.tcfg.log_every)
        last_val_loss = self.best_val if self.val_log else float("nan")
        step_in_epoch = 0

        while step_in_epoch < epoch_steps:
            # ── optimizer step ────────────────────────────────────────────────
            lr = self._apply_lr()
            loss, tok_per_sec, data_iter = self._train_step(data_iter)

            self.global_step += 1
            step_in_epoch    += 1
            recent_losses.append(loss)

            self.train_log.append((self.global_step, loss))
            self.lr_log.append((self.global_step,    lr))
            self.tps_log.append((self.global_step,   tok_per_sec))

            if self.writer:
                self.writer.add_scalar("loss/train", loss,        self.global_step)
                self.writer.add_scalar("lr",         lr,          self.global_step)
                self.writer.add_scalar("throughput", tok_per_sec, self.global_step)

            # ── update progress bar ───────────────────────────────────────────
            avg_loss = sum(recent_losses) / len(recent_losses)
            pbar.set_postfix(
                loss=f"{avg_loss:.4f}",
                val=f"{last_val_loss:.4f}" if not math.isnan(last_val_loss) else "—",
                lr=f"{lr:.1e}",
                tok_s=f"{tok_per_sec:.0f}",
            )
            pbar.update(1)

            # ── periodic evaluation ───────────────────────────────────────────
            if self.global_step % self.tcfg.eval_every == 0:
                val_loss     = self._evaluate()
                last_val_loss = val_loss
                self.val_log.append((self.global_step, val_loss))
                self._log_metrics(val_loss, lr, tok_per_sec)
                self._plot(epoch)

                is_best = self.early_stopper.update(val_loss)
                patience_str = (
                    f"  [best!]" if is_best
                    else f"  [patience {self.early_stopper.counter}/{self.tcfg.patience}]"
                )
                pbar.write(
                    f"  step {self.global_step:>6} | "
                    f"train {avg_loss:.4f} | "
                    f"val {val_loss:.4f}{patience_str} | "
                    f"lr {lr:.2e} | "
                    f"{tok_per_sec:.0f} tok/s"
                )

                if is_best:
                    self.best_val = val_loss
                    self.ckpt_mgr.save_best(self._checkpoint_state())

                # latest always saved (enables resume)
                self.ckpt_mgr.save_latest(self._checkpoint_state())

                if self.early_stopper.should_stop:
                    pbar.write(
                        f"\n  Early stopping triggered — no improvement for "
                        f"{self.tcfg.patience} consecutive evals."
                    )
                    pbar.close()
                    return True  # signal to outer loop

            # ── periodic checkpoint ───────────────────────────────────────────
            if self.global_step % self.tcfg.save_every == 0:
                path = self.ckpt_mgr.save_periodic(
                    self._checkpoint_state(), self.global_step
                )
                pbar.write(f"  Checkpoint saved: {path.name}")

        pbar.close()

        # ── end-of-epoch full validation ──────────────────────────────────────
        val_loss = self._evaluate()
        self.val_log.append((self.global_step, val_loss))
        is_best  = self.early_stopper.update(val_loss)
        if is_best:
            self.best_val = val_loss
            self.ckpt_mgr.save_best(self._checkpoint_state())

        self.ckpt_mgr.save_latest(self._checkpoint_state())
        self._log_metrics(val_loss, self._get_lr(), 0)
        self._plot(epoch)
        self.start_epoch = epoch + 1   # update for resume

        avg_epoch_loss = (
            sum(l for _, l in self.train_log[-self.steps_per_epoch:])
            / max(1, self.steps_per_epoch)
        )
        marker = " [best!]" if is_best else ""
        print(
            f"\n  === Epoch {epoch} done | "
            f"train {avg_epoch_loss:.4f} | "
            f"val {val_loss:.4f}{marker} | "
            f"step {self.global_step:,} ===\n"
        )

        return self.early_stopper.should_stop

    # ── main entry point ──────────────────────────────────────────────────────

    def run(self):
        # ── startup banner ────────────────────────────────────────────────────
        n_params = self.model.num_params()
        eff_batch = self.tcfg.batch_size * self.tcfg.accum_steps
        epoch_steps_est = self.steps_per_epoch
        total_steps_est = (
            min(self.tcfg.max_steps, epoch_steps_est * self.tcfg.epochs)
            if self.tcfg.max_steps > 0
            else epoch_steps_est * self.tcfg.epochs
        )

        # rough time estimate (use 2s/step placeholder if no history)
        avg_ms = 2000
        eta_h  = total_steps_est * avg_ms / 3_600_000

        print("=" * 68)
        print("  GPT TRAINING LOOP")
        print("=" * 68)
        print(f"  Model            : {n_params/1e6:.1f}M params")
        print(f"  Device           : {self.device}")
        print(f"  Mixed precision  : {self.use_amp}  (dtype={self.amp_dtype})")
        print(f"  Grad checkpoint  : {self.tcfg.grad_checkpoint}")
        print(f"  Batch size       : {self.tcfg.batch_size}  ×  "
              f"accum {self.tcfg.accum_steps}  =  eff. {eff_batch}")
        print(f"  Epochs           : {self.tcfg.epochs}"
              f"  (max_steps={self.tcfg.max_steps or 'unlimited'})")
        print(f"  Steps / epoch    : {epoch_steps_est:,}")
        print(f"  Total steps est. : {total_steps_est:,}")
        print(f"  Eval every       : {self.tcfg.eval_every} steps")
        print(f"  Save every       : {self.tcfg.save_every} steps")
        print(f"  Early stop       : patience={self.tcfg.patience}")
        print(f"  LR               : {self.tcfg.lr} → {self.tcfg.min_lr} (cosine)")
        print(f"  Rough ETA (CPU)  : ~{eta_h:.1f}h  (actual will vary)")
        print("=" * 68)
        print(f"  Logs   : {self.log_dir}")
        print(f"  Ckpts  : {self.ckpt_dir}")
        if self.writer:
            print(f"  TB run : {self.log_dir / 'tensorboard'}")
        print()

        t_global = time.perf_counter()

        # ── epoch loop ────────────────────────────────────────────────────────
        for epoch in range(self.start_epoch, self.tcfg.epochs + 1):
            early = self._train_epoch(epoch)
            if early:
                break
            # also stop if hard step cap was reached
            if self.tcfg.max_steps > 0 and self.global_step >= self.tcfg.max_steps:
                print(f"  Reached max_steps={self.tcfg.max_steps}, stopping.")
                break

        # ── final summary ─────────────────────────────────────────────────────
        total_time = time.perf_counter() - t_global
        avg_tps = (
            sum(v for _, v in self.tps_log) / len(self.tps_log)
            if self.tps_log else 0
        )

        print()
        print("=" * 68)
        print("  TRAINING COMPLETE")
        print("=" * 68)
        print(f"  Total steps    : {self.global_step:,}")
        print(f"  Best val loss  : {self.best_val:.4f}")
        print(f"  Wall time      : {total_time/60:.1f} min")
        print(f"  Avg throughput : {avg_tps:.0f} tok/s")
        print(f"  Best checkpoint: {self.ckpt_dir / 'best_model.pt'}")
        print(f"  Metrics log    : {self.metrics_path}")
        print(f"  Loss curves    : {self.log_dir / 'training_curves.png'}")

        # Final high-res plot
        self._plot(epoch=self.start_epoch - 1)

        if self.writer:
            self.writer.close()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(
        description="Train GPT from scratch on wikitext-103",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # expose the most commonly changed fields as flags
    p.add_argument("--batch-size",       type=int,   default=TrainConfig.batch_size)
    p.add_argument("--epochs",           type=int,   default=TrainConfig.epochs)
    p.add_argument("--max-steps",        type=int,   default=TrainConfig.max_steps,
                   help="Hard step cap (0 = run full epochs)")
    p.add_argument("--accum-steps",      type=int,   default=TrainConfig.accum_steps)
    p.add_argument("--eval-every",       type=int,   default=TrainConfig.eval_every)
    p.add_argument("--save-every",       type=int,   default=TrainConfig.save_every)
    p.add_argument("--lr",               type=float, default=TrainConfig.lr)
    p.add_argument("--warmup-steps",     type=int,   default=TrainConfig.warmup_steps)
    p.add_argument("--patience",         type=int,   default=TrainConfig.patience)
    p.add_argument("--grad-checkpoint",  action="store_true")
    p.add_argument("--compile",          action="store_true")
    p.add_argument("--no-amp",           action="store_true")
    p.add_argument("--resume",           action="store_true")
    p.add_argument("--tiny-data",        action="store_true",
                   help="Use in-memory random data (bypass OneDrive / disk I/O)")
    p.add_argument("--tiny-samples",     type=int, default=TrainConfig.tiny_samples)
    p.add_argument("--config",           default=TrainConfig.model_config,
                   help="Path to model JSON config (use configs/gpt_debug.json for CPU tests)")
    a = p.parse_args()

    return TrainConfig(
        batch_size       = a.batch_size,
        epochs           = a.epochs,
        max_steps        = a.max_steps,
        accum_steps      = a.accum_steps,
        eval_every       = a.eval_every,
        save_every       = a.save_every,
        lr               = a.lr,
        warmup_steps     = a.warmup_steps,
        patience         = a.patience,
        grad_checkpoint  = a.grad_checkpoint,
        compile_model    = a.compile,
        mixed_precision  = not a.no_amp,
        resume           = a.resume,
        tiny_data        = a.tiny_data,
        tiny_samples     = a.tiny_samples,
        model_config     = a.config,
    )


if __name__ == "__main__":
    tcfg    = _parse_args()
    trainer = Trainer(tcfg)
    trainer.run()
