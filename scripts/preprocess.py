"""
Data preprocessing pipeline for LLM training.

Steps:
  1. Download wikitext-103-raw-v1 via HuggingFace datasets (~500 MB of text)
  2. Tokenize every document with the GPT-2 BPE tokenizer
  3. Concatenate tokens, insert <|endoftext|> between documents
  4. Chunk into fixed-length sequences (SEQ_LEN tokens each)
  5. Save train / val splits as memory-mapped uint16 numpy arrays
  6. Build PyTorch DataLoaders and print sample decoded text
"""

import os, sys, json, time, textwrap
# Force UTF-8 output so Unicode chars work on Windows cp1252 terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")          # no display needed
import matplotlib.pyplot as plt

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR    = os.path.join(ROOT, "data", "processed", "wikitext103")
CACHE_DIR   = os.path.join(ROOT, "data", "raw")
LOGS_DIR    = os.path.join(ROOT, "logs")

# ── hyper-params ──────────────────────────────────────────────────────────────
SEQ_LEN     = 512          # tokens per training example
TRAIN_RATIO = 0.80
BATCH_SIZE  = 8
NUM_WORKERS = 0            # 0 is required on Windows with default spawn method
TOKENIZER   = "gpt2"
DATASET     = "wikitext"
SUBSET      = "wikitext-103-raw-v1"

# GPT-2 vocab fits in uint16 (max 50256 < 65535)
DTYPE       = np.uint16


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Download
# ─────────────────────────────────────────────────────────────────────────────
def download_dataset():
    print(f"\n[1/4] Downloading {DATASET}/{SUBSET} ...")
    ds = load_dataset(
        DATASET, SUBSET,
        cache_dir=CACHE_DIR,
        trust_remote_code=False,
    )
    total_docs = sum(len(ds[split]) for split in ds)
    print(f"      Splits available : {list(ds.keys())}")
    print(f"      Total documents  : {total_docs:,}")
    for split in ds:
        sample_chars = sum(len(r["text"]) for r in ds[split])
        print(f"      {split:10s}: {len(ds[split]):>7,} docs  ~{sample_chars/1e6:.1f} MB text")
    return ds


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Tokenise + chunk
# ─────────────────────────────────────────────────────────────────────────────
def tokenize_and_chunk(ds, tokenizer, split_name: str) -> np.ndarray:
    """
    Tokenise every document in `ds[split_name]`, concatenate with the EOS
    token as separator, then cut into non-overlapping SEQ_LEN-token chunks.
    Returns a (N, SEQ_LEN) uint16 array.
    """
    eos = tokenizer.eos_token_id          # 50256 for GPT-2
    token_buffer = []

    docs = ds[split_name]
    print(f"      Tokenising {len(docs):,} documents ...")

    # batch-encode for speed
    BATCH = 1_000
    for start in tqdm(range(0, len(docs), BATCH), desc=f"  tokenise/{split_name}", unit="batch"):
        batch_texts = [r["text"] for r in docs.select(range(start, min(start + BATCH, len(docs))))]
        encodings   = tokenizer(
            batch_texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )
        for ids in encodings["input_ids"]:
            if ids:                        # skip empty docs
                token_buffer.extend(ids)
                token_buffer.append(eos)   # document separator

    token_buffer = np.array(token_buffer, dtype=DTYPE)
    print(f"      Raw token count  : {len(token_buffer):,}  ({len(token_buffer)*2/1e6:.1f} MB as uint16)")

    # discard tail that doesn't fill a full chunk
    n_chunks  = len(token_buffer) // SEQ_LEN
    token_buffer = token_buffer[: n_chunks * SEQ_LEN]
    chunks = token_buffer.reshape(n_chunks, SEQ_LEN)
    print(f"      Chunks ({SEQ_LEN} tok)  : {n_chunks:,}")
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Save to disk
# ─────────────────────────────────────────────────────────────────────────────
def save_splits(chunks: np.ndarray) -> tuple[str, str]:
    os.makedirs(PROC_DIR, exist_ok=True)

    n_train = int(len(chunks) * TRAIN_RATIO)
    train_chunks = chunks[:n_train]
    val_chunks   = chunks[n_train:]

    train_path = os.path.join(PROC_DIR, "train.npy")
    val_path   = os.path.join(PROC_DIR, "val.npy")

    np.save(train_path, train_chunks)
    np.save(val_path,   val_chunks)

    train_mb = train_chunks.nbytes / 1e6
    val_mb   = val_chunks.nbytes / 1e6
    print(f"\n[3/4] Saved splits")
    print(f"      train : {n_train:>8,} sequences  ({train_mb:.1f} MB)  →  {train_path}")
    print(f"      val   : {len(val_chunks):>8,} sequences  ({val_mb:.1f} MB)  →  {val_path}")
    return train_path, val_path


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Dataset + DataLoader
# ─────────────────────────────────────────────────────────────────────────────
class LMDataset(Dataset):
    """
    Memory-mapped dataset.  Each item is (input_ids, labels) where labels is
    input_ids shifted one position to the right (standard LM objective).
    Loaded from a (N, SEQ_LEN) uint16 .npy file — no RAM overhead.
    """
    def __init__(self, path: str):
        # mmap_mode='r' maps the file without loading it into RAM
        self.data = np.load(path, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        row = torch.from_numpy(self.data[idx].astype(np.int64))
        x   = row[:-1]    # input:  tokens 0 … SEQ_LEN-2
        y   = row[1:]     # target: tokens 1 … SEQ_LEN-1  (next-token prediction)
        return x, y


def get_dataloaders(
    train_path: str,
    val_path: str,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> tuple[DataLoader, DataLoader]:
    train_ds = LMDataset(train_path)
    val_ds   = LMDataset(val_path)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )
    return train_loader, val_loader


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Show samples
# ─────────────────────────────────────────────────────────────────────────────
def show_samples(train_loader: DataLoader, val_loader: DataLoader, tokenizer):
    os.makedirs(LOGS_DIR, exist_ok=True)
    print("\n" + "=" * 70)
    print("SAMPLE TOKENISED BATCHES")
    print("=" * 70)

    for split_name, loader in [("TRAIN", train_loader), ("VAL", val_loader)]:
        x_batch, y_batch = next(iter(loader))
        print(f"\n── {split_name} SPLIT ──────────────────────────────────────────────")
        print(f"  Batch x shape : {tuple(x_batch.shape)}   dtype: {x_batch.dtype}")
        print(f"  Batch y shape : {tuple(y_batch.shape)}   dtype: {y_batch.dtype}")
        print(f"  x[0] first 20 token IDs : {x_batch[0, :20].tolist()}")
        print(f"  y[0] first 20 token IDs : {y_batch[0, :20].tolist()}")

        # decode first 3 sequences
        for i in range(min(3, len(x_batch))):
            decoded = tokenizer.decode(x_batch[i].tolist(), skip_special_tokens=False)
            # wrap to 80 chars for readability
            wrapped = textwrap.fill(decoded[:300], width=80, subsequent_indent="  ")
            print(f"\n  Sample {i+1} (first 300 chars decoded):")
            print(f"  {wrapped}")

    # ── token-ID histogram ────────────────────────────────────────────────────
    print("\n[Plotting token-ID distribution of first training batch ...]")
    x_all = x_batch.numpy().ravel()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].hist(x_all, bins=200, color="steelblue", edgecolor="none")
    axes[0].set_title("Token-ID distribution (batch sample)")
    axes[0].set_xlabel("Token ID")
    axes[0].set_ylabel("Count")

    # sequence-level token-count (all 511 positions, but each row is full)
    seq_lens = [SEQ_LEN - 1] * len(x_batch)
    axes[1].bar(range(len(seq_lens)), seq_lens, color="coral")
    axes[1].set_title("Tokens per sequence (all fixed-length chunks)")
    axes[1].set_xlabel("Sequence index in batch")
    axes[1].set_ylabel(f"Tokens (always {SEQ_LEN-1})")
    axes[1].set_ylim(0, SEQ_LEN + 10)

    plt.tight_layout()
    plot_path = os.path.join(LOGS_DIR, "token_distribution.png")
    plt.savefig(plot_path, dpi=120)
    print(f"  Saved: {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Stats
# ─────────────────────────────────────────────────────────────────────────────
def print_stats(train_loader, val_loader):
    n_train = len(train_loader.dataset)
    n_val   = len(val_loader.dataset)
    n_total = n_train + n_val
    total_tokens = n_total * SEQ_LEN

    print("\n" + "=" * 70)
    print("DATASET STATISTICS")
    print("=" * 70)
    print(f"  Sequence length     : {SEQ_LEN} tokens")
    print(f"  Total sequences     : {n_total:,}")
    print(f"  Train sequences     : {n_train:,}  ({n_train/n_total*100:.1f}%)")
    print(f"  Val   sequences     : {n_val:,}  ({n_val/n_total*100:.1f}%)")
    print(f"  Total tokens        : {total_tokens:,}  (~{total_tokens/1e6:.1f}M)")
    print(f"  Train batches       : {len(train_loader):,}  (batch={BATCH_SIZE})")
    print(f"  Val   batches       : {len(val_loader):,}  (batch={BATCH_SIZE})")
    train_mb = n_train * SEQ_LEN * 2 / 1e6
    val_mb   = n_val   * SEQ_LEN * 2 / 1e6
    print(f"  On-disk size (uint16): train={train_mb:.1f} MB  val={val_mb:.1f} MB")

    # save metadata so other scripts can load the data without arguments
    meta = {
        "seq_len"     : SEQ_LEN,
        "vocab_size"  : 50257,
        "tokenizer"   : TOKENIZER,
        "train_path"  : os.path.join(PROC_DIR, "train.npy"),
        "val_path"    : os.path.join(PROC_DIR, "val.npy"),
        "n_train"     : n_train,
        "n_val"       : n_val,
        "total_tokens": total_tokens,
        "train_ratio" : TRAIN_RATIO,
        "batch_size"  : BATCH_SIZE,
    }
    meta_path = os.path.join(PROC_DIR, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n  Metadata saved      : {meta_path}")


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    t0 = time.time()

    print("=" * 70)
    print("LLM PREPROCESSING PIPELINE")
    print(f"  Dataset   : {DATASET}/{SUBSET}")
    print(f"  Tokenizer : {TOKENIZER}  (vocab=50257, BPE)")
    print(f"  Seq len   : {SEQ_LEN}  |  Split: {int(TRAIN_RATIO*100)}/{int((1-TRAIN_RATIO)*100)}")
    print("=" * 70)

    # ── tokenizer ─────────────────────────────────────────────────────────────
    print("\n[0/4] Loading GPT-2 tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    tokenizer.pad_token = tokenizer.eos_token
    print(f"      Vocab size : {tokenizer.vocab_size:,}")
    print(f"      EOS token  : '{tokenizer.eos_token}'  (id={tokenizer.eos_token_id})")

    # ── check for cached processed data ───────────────────────────────────────
    train_path = os.path.join(PROC_DIR, "train.npy")
    val_path   = os.path.join(PROC_DIR, "val.npy")
    meta_path  = os.path.join(PROC_DIR, "meta.json")

    if os.path.exists(train_path) and os.path.exists(val_path):
        print(f"\n  Cached processed data found at {PROC_DIR}")
        print("  Skipping download/tokenisation — delete the folder to reprocess.")
    else:
        # ── download ──────────────────────────────────────────────────────────
        ds = download_dataset()

        # ── tokenise all splits, pool into one big array ─────────────────────
        print(f"\n[2/4] Tokenising (seq_len={SEQ_LEN}) ...")
        all_chunks = []
        for split in ds.keys():
            chunks = tokenize_and_chunk(ds, tokenizer, split)
            all_chunks.append(chunks)
        combined = np.concatenate(all_chunks, axis=0)

        # shuffle before splitting so val isn't just "last 20% of test set"
        rng = np.random.default_rng(seed=42)
        rng.shuffle(combined)

        # ── save ──────────────────────────────────────────────────────────────
        save_splits(combined)

    # ── build dataloaders ─────────────────────────────────────────────────────
    print("\n[4/4] Building DataLoaders ...")
    train_loader, val_loader = get_dataloaders(train_path, val_path)
    print(f"      Train DataLoader : {len(train_loader):,} batches")
    print(f"      Val   DataLoader : {len(val_loader):,} batches")

    print_stats(train_loader, val_loader)
    show_samples(train_loader, val_loader, tokenizer)

    elapsed = time.time() - t0
    print(f"\n  Total time : {elapsed:.1f}s")
    print("=" * 70)
    print("Preprocessing complete. Processed data is in data/processed/wikitext103/")
    print("=" * 70)


if __name__ == "__main__":
    main()
