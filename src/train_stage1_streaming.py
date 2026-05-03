"""
train_stage1_streaming.py

Stage 1: on-the-fly BERT distillation — no pre-built cache needed.

Streams Wikipedia directly, runs BERT + RETVec per batch, trains the
WordEncoder via per-word cosine distillation. Zero disk usage for data.

Trade-off vs train_stage1.py:
  - No multi-session cache-build phase
  - No disk space consumed by .npz shards
  - BERT stays in GPU memory alongside the encoder (~440 MB extra)
  - ~10-15x slower per step than cache-based training
  - ~6-8 hrs per full Wikipedia pass on Kaggle T4 — fits in one session

Checkpoints every SAVE_STEPS gradient steps so it is safe to resume
across Kaggle sessions without losing progress.

Usage
-----
  python src/train_stage1_streaming.py \
      --out_dir models/stage1 \
      --max_steps 80000 \
      --resume
"""

import os
import sys
import json
import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from word_encoder import build_encoder, SEQ_LEN, D_MODEL

BERT_DIM   = 768
BATCH_SIZE = 64
LR         = 3e-4
LOG_STEPS  = 100
SAVE_STEPS = 500
VAL_STEPS  = 2000
VAL_SIZE   = 512
PATIENCE   = 5

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",        default="wikimedia/wikipedia")
    p.add_argument("--dataset_config", default="20231101.en")
    p.add_argument("--dataset_split",  default="train")
    p.add_argument("--text_column",    default="text")
    p.add_argument("--out_dir",        required=True)
    p.add_argument("--max_steps",      type=int, default=80_000,
                   help="Total gradient steps (~5M sentences at batch_size=64)")
    p.add_argument("--batch_size",     type=int, default=BATCH_SIZE)
    p.add_argument("--lr",             type=float, default=LR)
    p.add_argument("--patience",       type=int, default=PATIENCE)
    p.add_argument("--bert_model",     default="bert-base-cased")
    p.add_argument("--val_size",       type=int, default=VAL_SIZE)
    p.add_argument("--resume",         action="store_true")
    return p.parse_args()

# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def word_cosine_loss(student_proj, bert_word_vec, word_mask):
    s_norm = tf.nn.l2_normalize(student_proj, axis=-1)
    b_norm = tf.nn.l2_normalize(bert_word_vec, axis=-1)
    cos_sim = tf.reduce_sum(s_norm * b_norm, axis=-1)
    loss_per_word = 1.0 - cos_sim
    mask_f = tf.cast(word_mask, tf.float32)
    return tf.reduce_sum(loss_per_word * mask_f) / (tf.reduce_sum(mask_f) + 1e-9)

# ---------------------------------------------------------------------------
# BERT word-level pooling  (same logic as build_word_cache.py)
# ---------------------------------------------------------------------------

def get_bert_word_vecs(tokenizer, model, sentences, seq_len, device):
    """
    Returns:
        word_lists : list[list[str]]
        bert_vecs  : (B, seq_len, 768) float32 numpy
        masks      : (B, seq_len)      int32   numpy
    """
    import torch

    word_lists, bert_vecs, masks = [], [], []

    for sent in sentences:
        words = sent.strip().split()[:seq_len]
        if not words:
            continue

        batch_enc = tokenizer(
            words,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=False,
        )
        enc = {k: v.to(device) for k, v in batch_enc.items()}

        with torch.no_grad():
            out = model(**enc)
        hidden = out.last_hidden_state[0].cpu().numpy()

        wp_word_ids = batch_enc.word_ids(batch_index=0)

        bvec = np.zeros((seq_len, BERT_DIM), dtype=np.float32)
        mask = np.zeros(seq_len,             dtype=np.int32)

        for wi in range(len(words)):
            tok_idx = [j for j, wid in enumerate(wp_word_ids) if wid == wi]
            if tok_idx:
                bvec[wi] = hidden[tok_idx].mean(axis=0)
                mask[wi] = 1

        word_lists.append(words)
        bert_vecs.append(bvec)
        masks.append(mask)

    if not word_lists:
        return [], None, None

    return (word_lists,
            np.stack(bert_vecs).astype(np.float32),
            np.stack(masks).astype(np.int32))

# ---------------------------------------------------------------------------
# RETVec encoding
# ---------------------------------------------------------------------------

def make_retvec_encoder(retvec_path):
    """Returns a callable encode(word_lists, seq_len) -> (B, seq_len, 256)."""
    from tensorflow.keras.layers import TFSMLayer
    from retvec.tf.layers.binarizer import RETVecBinarizer

    _model     = TFSMLayer(retvec_path, call_endpoint="serving_default")
    _binarizer = RETVecBinarizer(word_length=16, encoding_size=24)

    def encode(word_lists, seq_len):
        arr = np.full((len(word_lists), seq_len), "", dtype=object)
        for i, words in enumerate(word_lists):
            for j, w in enumerate(words[:seq_len]):
                arr[i, j] = w
        flat   = arr.reshape(-1).tolist()
        binary = _binarizer.binarize(tf.constant(flat))
        out    = _model(binary)
        return out["tokenizer"].numpy().reshape(
            len(word_lists), seq_len, 256).astype(np.float32)

    return encode

# ---------------------------------------------------------------------------
# Sentence stream
# ---------------------------------------------------------------------------

def sentence_stream(dataset, config, split, text_column):
    """Yield individual sentences from a HuggingFace streaming dataset."""
    from datasets import load_dataset, load_from_disk

    if os.path.exists(dataset):
        ds = load_from_disk(dataset).to_iterable_dataset()
    else:
        ds = load_dataset(dataset, config, split=split, streaming=True)

    for row in ds:
        for sent in row.get(text_column, "").split("\n"):
            sent = sent.strip()
            if len(sent.split()) >= 3:
                yield sent


def batch_stream(stream, batch_size):
    """Yield fixed-size batches from a sentence stream."""
    buf = []
    for sent in stream:
        buf.append(sent)
        if len(buf) == batch_size:
            yield buf
            buf = []
    if buf:
        yield buf

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    import torch
    from transformers import AutoTokenizer, AutoModel

    tf.random.set_seed(42)
    np.random.seed(42)

    os.makedirs(args.out_dir, exist_ok=True)
    weights_path = os.path.join(args.out_dir, "best_weights.weights.h5")
    ckpt_path    = os.path.join(args.out_dir, "train_checkpoint.json")
    history_path = os.path.join(args.out_dir, "history.json")

    # ------------------------------------------------ BERT
    print(f"Loading {args.bert_model} ...")
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.bert_model)
    bert      = AutoModel.from_pretrained(args.bert_model).to(device).eval()
    print(f"  BERT on {device}")

    # ------------------------------------------------ RETVec
    retvec_path   = os.path.expanduser("~/.keras/retvec-v1")
    encode_retvec = make_retvec_encoder(retvec_path)
    print(f"  RETVec ready: {retvec_path}")

    # ------------------------------------------------ encoder
    print("Building WordEncoder ...")
    encoder     = build_encoder()
    dummy       = np.zeros((1, SEQ_LEN, 256), dtype=np.float32)
    _           = encoder(dummy, training=False)
    distil_proj = layers.Dense(BERT_DIM, name="distil_proj")
    _           = distil_proj(tf.zeros((1, D_MODEL)))
    trainable   = encoder.trainable_variables + distil_proj.trainable_variables
    print(f"  Trainable params: {sum(np.prod(v.shape) for v in trainable):,}")

    optimizer = tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    # ------------------------------------------------ resume
    global_step = 0
    best_val    = float("inf")
    patience_ct = 0
    history     = []

    if args.resume:
        if os.path.exists(weights_path):
            _ = encoder(dummy, training=False)
            encoder.load_weights(weights_path)
            print(f"  Loaded weights from {weights_path}")
        if os.path.exists(ckpt_path):
            with open(ckpt_path) as f:
                ckpt = json.load(f)
            global_step = ckpt.get("global_step", 0)
            best_val    = ckpt.get("best_val", float("inf"))
            patience_ct = ckpt.get("patience_ct", 0)
            print(f"  Resuming from step={global_step}, best_val={best_val:.4f}")
        if os.path.exists(history_path):
            with open(history_path) as f:
                history = json.load(f)

    # ------------------------------------------------ collect val set
    # Hold out the first val_size sentences before training starts.
    print(f"\nCollecting {args.val_size} validation sentences ...")
    stream    = sentence_stream(args.dataset, args.dataset_config,
                                args.dataset_split, args.text_column)
    val_sents = []
    for sent in stream:
        val_sents.append(sent)
        if len(val_sents) >= args.val_size:
            break
    print(f"  Collected {len(val_sents)} val sentences")

    def run_val():
        v_losses = []
        for i in range(0, len(val_sents), args.batch_size):
            batch     = val_sents[i: i + args.batch_size]
            wl, bv, wm = get_bert_word_vecs(
                tokenizer, bert, batch, SEQ_LEN, device)
            if not wl:
                continue
            rembs = encode_retvec(wl, SEQ_LEN)
            out   = encoder(tf.constant(rembs), tf.constant(wm), training=False)
            proj  = distil_proj(out["hidden"])
            loss  = word_cosine_loss(proj, tf.constant(bv), tf.constant(wm))
            v_losses.append(float(loss))
        return float(np.mean(v_losses)) if v_losses else float("inf")

    # ------------------------------------------------ training stream
    # Re-open stream and skip past the val sentences so they are not in training.
    stream = sentence_stream(args.dataset, args.dataset_config,
                             args.dataset_split, args.text_column)
    for _ in range(len(val_sents)):
        next(stream, None)

    print(f"\nTraining for {args.max_steps:,} steps "
          f"(batch={args.batch_size}, ~{args.max_steps * args.batch_size:,} sentences)\n")

    step_losses = []

    for batch_sents in batch_stream(stream, args.batch_size):
        if global_step >= args.max_steps:
            break

        # --- BERT
        wl, bv, wm = get_bert_word_vecs(
            tokenizer, bert, batch_sents, SEQ_LEN, device)
        if not wl:
            continue

        # --- RETVec
        rembs = encode_retvec(wl, SEQ_LEN)

        # --- encoder train step
        bv_tf = tf.constant(bv)
        wm_tf = tf.constant(wm)
        rv_tf = tf.constant(rembs)

        with tf.GradientTape() as tape:
            out  = encoder(rv_tf, wm_tf, training=True)
            proj = distil_proj(out["hidden"])
            loss = word_cosine_loss(proj, bv_tf, wm_tf)

        grads = tape.gradient(loss, trainable)
        optimizer.apply_gradients(zip(grads, trainable))

        global_step += 1
        step_losses.append(float(loss))

        # --- log
        if global_step % LOG_STEPS == 0:
            avg = np.mean(step_losses[-LOG_STEPS:])
            print(f"  step {global_step:>6}/{args.max_steps}  "
                  f"loss={float(loss):.4f}  avg={avg:.4f}", flush=True)

        # --- periodic checkpoint (mid-run safety save)
        if global_step % SAVE_STEPS == 0:
            encoder.save_weights(weights_path)
            with open(ckpt_path, "w") as f:
                json.dump({"global_step": global_step,
                           "best_val":    best_val,
                           "patience_ct": patience_ct}, f)

        # --- validate + early stopping
        if global_step % VAL_STEPS == 0:
            vl  = run_val()
            tl  = float(np.mean(step_losses[-VAL_STEPS:]))
            rec = {"step": global_step, "train_loss": tl, "val_loss": vl}
            history.append(rec)
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)

            print(f"\n--- step {global_step} | train={tl:.4f} | val={vl:.4f}")

            if vl < best_val:
                best_val    = vl
                patience_ct = 0
                encoder.save_weights(weights_path)
                print(f"  * best saved (val={best_val:.4f})")
            else:
                patience_ct += 1
                print(f"  patience {patience_ct}/{args.patience}")
                if patience_ct >= args.patience:
                    print("Early stopping.")
                    break
            print()

    # ------------------------------------------------ final save
    encoder.save_weights(weights_path)
    with open(ckpt_path, "w") as f:
        json.dump({"global_step": global_step,
                   "best_val":    best_val,
                   "patience_ct": patience_ct}, f)

    print(f"\nDone. steps={global_step}  best_val={best_val:.4f}")
    print(f"Weights -> {weights_path}")


if __name__ == "__main__":
    train(parse_args())
