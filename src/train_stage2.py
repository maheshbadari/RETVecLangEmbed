"""
train_stage2.py

Stage 2: Train BiLSTM NER head on frozen RETVecLangEmbed encoder.

Pipeline:
    noisy RETVec embeddings
    -> frozen WordEncoder (Stage 1 weights)   : (B, SEQ_LEN, 256) -> (B, SEQ_LEN, 256)
    -> BiLSTM NER head                        : (B, SEQ_LEN, 256) -> (B, SEQ_LEN, num_tags)
    -> CE loss on projected gold labels

Noise injection + coordinate projection applied per batch during training.
No distillation — pure CE.

Run
---
  python src/train_stage2.py \
      --stage1_weights models/stage1/best_weights.weights.h5 \
      --out_dir        models/stage2 \
      --epochs         30 \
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
from word_encoder import build_encoder, SEQ_LEN

CONLL_TAGS = [
    "O",
    "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC",
    "B-MISC", "I-MISC",
]
TAG2IDX = {t: i for i, t in enumerate(CONLL_TAGS)}

EPOCHS     = 30
BATCH_SIZE = 64
LR         = 5e-4
PATIENCE   = 7
VAL_FRAC   = 0.1

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage1_weights", required=True)
    p.add_argument("--out_dir",        required=True)
    p.add_argument("--epochs",         type=int,   default=EPOCHS)
    p.add_argument("--batch_size",     type=int,   default=BATCH_SIZE)
    p.add_argument("--lr",             type=float, default=LR)
    p.add_argument("--patience",       type=int,   default=PATIENCE)
    p.add_argument("--noise_preset",   default="realistic",
                   choices=["char_only", "realistic", "aggressive"])
    p.add_argument("--use_wikiann",    action="store_true")
    p.add_argument("--resume",         action="store_true")
    return p.parse_args()

# ---------------------------------------------------------------------------
# BiLSTM NER head
# ---------------------------------------------------------------------------

class BiLSTMNERHead(tf.keras.Model):
    def __init__(self, num_tags, lstm_units=256, dropout=0.3, **kwargs):
        super().__init__(**kwargs)
        self.bilstm1    = layers.Bidirectional(
            layers.LSTM(lstm_units, return_sequences=True, dropout=dropout), name="bilstm1")
        self.bilstm2    = layers.Bidirectional(
            layers.LSTM(lstm_units // 2, return_sequences=True, dropout=dropout), name="bilstm2")
        self.drop       = layers.Dropout(dropout)
        self.classifier = layers.Dense(num_tags, name="classifier")

    def call(self, hidden, training=False):
        x = self.bilstm1(hidden, training=training)
        x = self.bilstm2(x, training=training)
        x = self.drop(x, training=training)
        return self.classifier(x)

# ---------------------------------------------------------------------------
# CE loss
# ---------------------------------------------------------------------------

def ce_loss(logits, labels, mask):
    loss_fn  = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, reduction="none")
    labels_c = tf.where(labels < 0, tf.zeros_like(labels), labels)
    per_tok  = loss_fn(labels_c, logits)
    mask_f   = tf.cast(mask, tf.float32)
    return tf.reduce_sum(per_tok * mask_f) / (tf.reduce_sum(mask_f) + 1e-9)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_ner_data(use_wikiann, seq_len, noise_preset):
    from datasets import load_dataset
    from noise_injector import make_injector
    from label_projector import project_word_labels

    injector = make_injector(noise_preset)

    def process_split(examples):
        all_retvec, all_masks, all_labels = [], [], []
        for tokens, ner_tags in zip(examples["tokens"], examples["ner_tags"]):
            tokens = tokens[:seq_len]
            tags   = ner_tags[:seq_len]

            # Inject noise
            noisy_text, shift_log = injector.inject(" ".join(tokens))
            noisy_tokens = noisy_text.split()[:seq_len]
            proj_tags    = project_word_labels(tags, shift_log, len(noisy_tokens))

            # Pad
            pad_len = seq_len - len(noisy_tokens)
            mask    = [1] * len(noisy_tokens) + [0] * pad_len
            label   = proj_tags + [-1] * pad_len
            noisy_tokens = noisy_tokens + [""] * pad_len

            all_retvec.append(noisy_tokens)
            all_masks.append(mask)
            all_labels.append(label)
        return all_retvec, all_masks, all_labels

    # Load datasets
    conll = load_dataset("eriktks/conll2003", trust_remote_code=True)
    splits = {"train": conll["train"], "validation": conll["validation"]}

    if use_wikiann:
        wiki = load_dataset("unimelb-nlp/wikiann", "en", trust_remote_code=True)
        # Map WikiANN tags to CoNLL tag set
        wiki_tag_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}  # O,B-PER,I-PER,B-ORG,I-ORG,B-LOC,I-LOC

    all_words, all_masks, all_labels = [], [], []
    for split_name, split_data in splits.items():
        for ex in split_data:
            tokens   = ex["tokens"][:seq_len]
            ner_tags = ex["ner_tags"][:seq_len]
            noisy_text, shift_log = injector.inject(" ".join(tokens))
            noisy_tokens = noisy_text.split()[:seq_len]
            proj_tags    = project_word_labels(ner_tags, shift_log, len(noisy_tokens))
            pad_len = seq_len - len(noisy_tokens)
            all_words.append(noisy_tokens + [""] * pad_len)
            all_masks.append([1] * len(noisy_tokens) + [0] * pad_len)
            all_labels.append(proj_tags + [-1] * pad_len)

    return all_words, all_masks, all_labels

# ---------------------------------------------------------------------------
# RETVec encoding
# ---------------------------------------------------------------------------

def encode_words_batch(words_batch, seq_len):
    """Encode a batch of word lists with RETVec. Returns (B, SEQ_LEN, 256)."""
    import tensorflow as tf
    from tensorflow.keras.layers import TFSMLayer
    import os

    if not hasattr(encode_words_batch, "_model"):
        retvec_path = os.path.expanduser("~/.keras/retvec-v1")
        encode_words_batch._model = TFSMLayer(
            retvec_path, call_endpoint="serving_default")

    arr  = np.array(words_batch, dtype=object)  # (B, SEQ_LEN)
    flat = arr.reshape(-1)
    out  = encode_words_batch._model(tf.constant(flat))
    emb  = out["tokenizer"].numpy().reshape(len(words_batch), seq_len, 256)
    return emb.astype(np.float32)

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    tf.random.set_seed(42)
    np.random.seed(42)

    os.makedirs(args.out_dir, exist_ok=True)
    weights_path = os.path.join(args.out_dir, "best_weights.weights.h5")
    history_path = os.path.join(args.out_dir, "history.json")

    num_tags = len(CONLL_TAGS)

    # ---------------------------------------- load data
    print("Loading NER data ...")
    all_words, all_masks, all_labels = load_ner_data(
        args.use_wikiann, SEQ_LEN, args.noise_preset)
    n = len(all_words)
    print(f"  {n} sentences")

    # Encode with RETVec
    print("Encoding with RETVec ...")
    retvec_arr = np.zeros((n, SEQ_LEN, 256), dtype=np.float32)
    for i in range(0, n, args.batch_size):
        end   = min(i + args.batch_size, n)
        batch = all_words[i:end]
        retvec_arr[i:end] = encode_words_batch(batch, SEQ_LEN)
        if i % 5000 == 0 and i > 0:
            print(f"  {i}/{n}", flush=True)

    masks_arr  = np.array(all_masks,  dtype=np.int32)
    labels_arr = np.array(all_labels, dtype=np.int32)

    # ---------------------------------------- build frozen encoder
    print(f"\nLoading Stage 1 encoder from {args.stage1_weights} ...")
    encoder = build_encoder(seq_len=SEQ_LEN)
    dummy   = np.zeros((1, SEQ_LEN, 256), dtype=np.float32)
    _       = encoder(dummy, training=False)
    encoder.load_weights(args.stage1_weights)
    encoder.trainable = False
    print("  Encoder frozen.")

    # ---------------------------------------- build NER head
    print("Building BiLSTM NER head ...")
    head = BiLSTMNERHead(num_tags=num_tags)
    dummy_h = np.zeros((1, SEQ_LEN, 256), dtype=np.float32)
    _       = head(dummy_h, training=False)
    trainable = head.trainable_variables
    print(f"  Head trainable params: {sum(np.prod(v.shape) for v in trainable):,}")

    optimizer = tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    # ---------------------------------------- tf.data
    dataset = tf.data.Dataset.from_tensor_slices({
        "retvec": retvec_arr,
        "mask":   masks_arr,
        "labels": labels_arr,
    }).shuffle(8192, seed=42).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    n_val    = max(1, int(VAL_FRAC * n) // args.batch_size)
    val_ds   = dataset.take(n_val)
    train_ds = dataset.skip(n_val)
    n_steps  = sum(1 for _ in train_ds)

    # ---------------------------------------- resume
    history     = []
    best_val    = float("inf")
    start_epoch = 1
    patience_ct = 0

    if args.resume and os.path.exists(weights_path):
        _ = head(dummy_h, training=False)
        head.load_weights(weights_path)
        print(f"  Resumed head weights from {weights_path}")
    if args.resume and os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        best_val    = min(h["val_loss"] for h in history)
        start_epoch = history[-1]["epoch"] + 1
        print(f"  Resumed from epoch {start_epoch}, best_val={best_val:.4f}")

    # ---------------------------------------- training loop
    print(f"\nTraining BiLSTM head (epochs={args.epochs}, patience={args.patience})\n")

    for epoch in range(start_epoch, start_epoch + args.epochs):
        t_losses = []
        for step, batch in enumerate(train_ds, 1):
            with tf.GradientTape() as tape:
                enc_out = encoder(batch["retvec"], batch["mask"], training=False)
                logits  = head(enc_out["hidden"], training=True)
                loss    = ce_loss(logits, batch["labels"], batch["mask"])
            grads = tape.gradient(loss, trainable)
            optimizer.apply_gradients(zip(grads, trainable))
            t_losses.append(float(loss))
            if step % 100 == 0 or step == n_steps:
                print(f"  E{epoch} {step}/{n_steps} loss={float(loss):.4f}", flush=True)

        v_losses = []
        for batch in val_ds:
            enc_out = encoder(batch["retvec"], batch["mask"], training=False)
            logits  = head(enc_out["hidden"], training=False)
            loss    = ce_loss(logits, batch["labels"], batch["mask"])
            v_losses.append(float(loss))

        tl = float(np.mean(t_losses))
        vl = float(np.mean(v_losses)) if v_losses else tl

        rec = {"epoch": epoch, "train_loss": tl, "val_loss": vl}
        history.append(rec)
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        print(f"Epoch {epoch:3d} | loss={tl:.4f}/{vl:.4f}", flush=True)

        if vl < best_val:
            best_val    = vl
            patience_ct = 0
            head.save_weights(weights_path)
            print(f"           * best saved (val_loss={best_val:.4f})")
        else:
            patience_ct += 1
            if patience_ct >= args.patience:
                print(f"Early stopping (patience={args.patience})")
                break

    print(f"\nDone. best val_loss={best_val:.4f}")
    print(f"Weights -> {weights_path}")


if __name__ == "__main__":
    train(parse_args())
