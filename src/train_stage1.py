"""
train_stage1.py

Stage 1: Train RETVecLangEmbed via per-word cosine distillation from BERT.

For each word in each sentence:
  cosine_loss = 1 - cos(proj(student_word_vec), bert_word_vec)

Loss averaged over real (non-padding) words only.
No NER labels — pure unsupervised distillation from BERT.

Supports checkpoint resuming across Kaggle sessions.

Run
---
  python src/train_stage1.py \
      --cache_dir cache/wikipedia \
      --out_dir   models/stage1 \
      --epochs    3 \
      --resume
"""

import os
import sys
import json
import argparse
import glob

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from word_encoder import build_encoder, SEQ_LEN, D_MODEL

BERT_DIM   = 768
BATCH_SIZE = 64
LR         = 3e-4
PATIENCE   = 3
LOG_STEPS  = 200
SAVE_STEPS = 2000

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir",  required=True,
                   help="Directory containing shard_XXXX.npz files")
    p.add_argument("--out_dir",    required=True)
    p.add_argument("--epochs",     type=int, default=3)
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr",         type=float, default=LR)
    p.add_argument("--patience",   type=int, default=PATIENCE)
    p.add_argument("--resume",     action="store_true")
    p.add_argument("--val_shards", type=int, default=1,
                   help="Number of shards to hold out for validation")
    p.add_argument("--max_steps",  type=int, default=None,
                   help="Max gradient steps per shard (dry-run / smoke-test)")
    return p.parse_args()

# ---------------------------------------------------------------------------
# Per-word cosine distillation loss
# ---------------------------------------------------------------------------

def word_cosine_loss(student_proj, bert_word_vec, word_mask):
    """
    student_proj  : (B, SEQ_LEN, 768)
    bert_word_vec : (B, SEQ_LEN, 768)
    word_mask     : (B, SEQ_LEN) int — 1=real word, 0=padding
    """
    # Cosine similarity per word
    s_norm = tf.nn.l2_normalize(student_proj, axis=-1)
    b_norm = tf.nn.l2_normalize(bert_word_vec, axis=-1)
    cos_sim = tf.reduce_sum(s_norm * b_norm, axis=-1)  # (B, SEQ_LEN)
    loss_per_word = 1.0 - cos_sim                       # (B, SEQ_LEN)

    mask_f = tf.cast(word_mask, tf.float32)
    return tf.reduce_sum(loss_per_word * mask_f) / (tf.reduce_sum(mask_f) + 1e-9)

# ---------------------------------------------------------------------------
# Load shard as tf.data.Dataset
# ---------------------------------------------------------------------------

def load_shard(path, batch_size):
    data = np.load(path)
    ds = tf.data.Dataset.from_tensor_slices({
        "retvec_emb":    data["retvec_emb"].astype(np.float32),
        "bert_word_vec": data["bert_word_vec"].astype(np.float32),
        "word_mask":     data["word_mask"].astype(np.int32),
    }).shuffle(10000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    tf.random.set_seed(42)
    np.random.seed(42)

    os.makedirs(args.out_dir, exist_ok=True)
    weights_path = os.path.join(args.out_dir, "best_weights.weights.h5")
    history_path = os.path.join(args.out_dir, "history.json")
    ckpt_path    = os.path.join(args.out_dir, "train_checkpoint.json")

    # ------------------------------------------------ find shards
    shards = sorted(glob.glob(os.path.join(args.cache_dir, "shard_*.npz")))
    if not shards:
        raise FileNotFoundError(f"No shard_*.npz files found in {args.cache_dir}")
    print(f"Found {len(shards)} shards in {args.cache_dir}")

    val_shards   = shards[:args.val_shards]
    train_shards = shards[args.val_shards:]
    print(f"  Train shards: {len(train_shards)}  Val shards: {len(val_shards)}")

    # ------------------------------------------------ build model
    print("\nBuilding WordEncoder ...")
    encoder   = build_encoder()
    dummy     = np.zeros((1, SEQ_LEN, 256), dtype=np.float32)
    _         = encoder(dummy, training=False)

    distil_proj = layers.Dense(BERT_DIM, name="distil_proj")
    _           = distil_proj(tf.zeros((1, D_MODEL)))

    trainable = encoder.trainable_variables + distil_proj.trainable_variables
    print(f"  Trainable params: {sum(np.prod(v.shape) for v in trainable):,}")

    optimizer = tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    # ------------------------------------------------ resume
    history      = []
    best_val     = float("inf")
    start_epoch  = 1
    start_shard  = 0
    patience_ct  = 0

    if args.resume:
        if os.path.exists(weights_path):
            _ = encoder(dummy, training=False)
            encoder.load_weights(weights_path)
            print(f"  Loaded encoder weights from {weights_path}")
        if os.path.exists(ckpt_path):
            with open(ckpt_path) as f:
                ckpt = json.load(f)
            start_epoch = ckpt.get("epoch", 1)
            start_shard = ckpt.get("shard", 0)
            best_val    = ckpt.get("best_val", float("inf"))
            patience_ct = ckpt.get("patience_ct", 0)
            print(f"  Resuming from epoch={start_epoch}, shard={start_shard}, best_val={best_val:.4f}")
        if os.path.exists(history_path):
            with open(history_path) as f:
                history = json.load(f)

    # ------------------------------------------------ training loop
    if args.max_steps:
        print(f"[DRY RUN] max_steps={args.max_steps} per shard\n")
    print(f"\nTraining for {args.epochs} epochs ...\n")

    for epoch in range(start_epoch, start_epoch + args.epochs):
        print(f"=== Epoch {epoch} ===")

        # Iterate over training shards
        for si, shard_path in enumerate(train_shards):
            if epoch == start_epoch and si < start_shard:
                continue   # skip already-processed shards when resuming

            print(f"  Shard {si+1}/{len(train_shards)}: {os.path.basename(shard_path)}")
            train_ds = load_shard(shard_path, args.batch_size)
            n_steps  = sum(1 for _ in train_ds)

            s_losses = []
            for step, batch in enumerate(train_ds, 1):
                with tf.GradientTape() as tape:
                    out          = encoder(batch["retvec_emb"], batch["word_mask"], training=True)
                    student_proj = distil_proj(out["hidden"])   # (B, SEQ_LEN, 768)
                    loss         = word_cosine_loss(
                        student_proj, batch["bert_word_vec"], batch["word_mask"])
                grads = tape.gradient(loss, trainable)
                optimizer.apply_gradients(zip(grads, trainable))
                s_losses.append(float(loss))

                if step % LOG_STEPS == 0 or step == n_steps:
                    print(f"    E{epoch} shard{si} {step}/{n_steps} "
                          f"loss={float(loss):.4f} "
                          f"avg={np.mean(s_losses[-LOG_STEPS:]):.4f}", flush=True)

                if args.max_steps and step >= args.max_steps:
                    print(f"    [dry-run] stopped at {step} steps", flush=True)
                    break

                if step % SAVE_STEPS == 0:
                    # Mid-shard checkpoint
                    encoder.save_weights(weights_path)
                    with open(ckpt_path, "w") as f:
                        json.dump({"epoch": epoch, "shard": si,
                                   "best_val": best_val, "patience_ct": patience_ct}, f)

            # End of shard — save checkpoint
            encoder.save_weights(weights_path)
            with open(ckpt_path, "w") as f:
                json.dump({"epoch": epoch, "shard": si + 1,
                           "best_val": best_val, "patience_ct": patience_ct}, f)

        # ---------------------------------------- validation
        v_losses = []
        for shard_path in val_shards:
            val_ds = load_shard(shard_path, args.batch_size)
            for batch in val_ds:
                out          = encoder(batch["retvec_emb"], batch["word_mask"], training=False)
                student_proj = distil_proj(out["hidden"])
                loss         = word_cosine_loss(
                    student_proj, batch["bert_word_vec"], batch["word_mask"])
                v_losses.append(float(loss))

        tl = float(np.mean(s_losses))
        vl = float(np.mean(v_losses)) if v_losses else tl

        rec = {"epoch": epoch, "train_loss": tl, "val_loss": vl}
        history.append(rec)
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        print(f"\nEpoch {epoch} | train_loss={tl:.4f} | val_loss={vl:.4f}")

        if vl < best_val:
            best_val    = vl
            patience_ct = 0
            encoder.save_weights(weights_path)
            print(f"  * best saved (val_loss={best_val:.4f})")
        else:
            patience_ct += 1
            print(f"  patience {patience_ct}/{args.patience}")
            if patience_ct >= args.patience:
                print("Early stopping.")
                break

        # Reset shard counter for next epoch
        start_shard = 0
        with open(ckpt_path, "w") as f:
            json.dump({"epoch": epoch + 1, "shard": 0,
                       "best_val": best_val, "patience_ct": patience_ct}, f)

    print(f"\nDone. Best val_loss={best_val:.4f}")
    print(f"Weights -> {weights_path}")


if __name__ == "__main__":
    train(parse_args())
