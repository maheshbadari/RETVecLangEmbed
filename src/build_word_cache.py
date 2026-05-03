"""
build_word_cache.py

Build word-level BERT alignment cache from a large corpus (Wikipedia etc.)

For each sentence:
  1. BERT tokenizes into subword tokens
  2. For each word, pool BERT subword embeddings -> word_vec (768-d)
  3. RETVec encodes each word -> retvec_emb (256-d)
  4. Store: retvec_emb, bert_word_vecs, attn_mask

Supports streaming (no full download) and checkpoint resuming.

Run
---
  python src/build_word_cache.py \
      --dataset wikipedia \
      --dataset_config 20220301.en \
      --max_sentences 5000000 \
      --output_dir cache/wikipedia \
      --shard_size 500000 \
      --checkpoint checkpoint.json

  # Resume from checkpoint:
  python src/build_word_cache.py \
      --dataset wikipedia \
      --dataset_config 20220301.en \
      --max_sentences 5000000 \
      --output_dir cache/wikipedia \
      --shard_size 500000 \
      --checkpoint checkpoint.json \
      --resume
"""

import os
import sys
import json
import argparse
import numpy as np

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Build word-level BERT cache")
    p.add_argument("--dataset",        default="wikipedia")
    p.add_argument("--dataset_config", default="20220301.en",
                   help="Dataset config/subset name")
    p.add_argument("--dataset_split",  default="train")
    p.add_argument("--text_column",    default="text",
                   help="Column name containing text")
    p.add_argument("--max_sentences",  type=int, default=5_000_000)
    p.add_argument("--shard_size",     type=int, default=500_000,
                   help="Sentences per .npz shard file")
    p.add_argument("--output_dir",     required=True)
    p.add_argument("--checkpoint",     default="cache_checkpoint.json")
    p.add_argument("--resume",         action="store_true")
    p.add_argument("--seq_len",        type=int, default=64)
    p.add_argument("--batch_size",     type=int, default=64)
    p.add_argument("--bert_model",     default="bert-base-cased")
    p.add_argument("--max_words",      type=int, default=None,
                   help="Max words per sentence (default: seq_len)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Word-level BERT pooling
# ---------------------------------------------------------------------------

def get_word_vectors(tokenizer, model, sentences, seq_len, device):
    """
    For each sentence, return:
      - bert_word_vecs : (SEQ_LEN, 768) — mean-pooled BERT subword vecs per word
      - word_mask      : (SEQ_LEN,) int — 1 for real words, 0 for padding
      - words          : list of str words (up to seq_len)
    """
    import torch

    results = []
    for sentence in sentences:
        words = sentence.strip().split()[:seq_len]
        if not words:
            results.append(None)
            continue

        # Tokenize with word_ids tracking
        batch_enc = tokenizer(
            words,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=False,
        )
        # Keep BatchEncoding for .word_ids(); move tensors to device separately
        enc = {k: v.to(device) for k, v in batch_enc.items()}

        with torch.no_grad():
            out = model(**enc)
        hidden = out.last_hidden_state[0].cpu().numpy()  # (num_tokens, 768)

        wp_word_ids = batch_enc.word_ids(batch_index=0)  # list of word idx or None

        bert_word_vecs = np.zeros((seq_len, 768), dtype=np.float32)
        word_mask      = np.zeros(seq_len, dtype=np.int32)

        for wi in range(len(words)):
            tok_indices = [j for j, wid in enumerate(wp_word_ids) if wid == wi]
            if not tok_indices:
                continue
            bert_word_vecs[wi] = hidden[tok_indices].mean(axis=0)
            word_mask[wi]      = 1

        results.append((words, bert_word_vecs, word_mask))

    return results


# ---------------------------------------------------------------------------
# RETVec encoding
# ---------------------------------------------------------------------------

def encode_words_retvec(words_batch, seq_len, retvec_path):
    """
    Encode a batch of word lists with RETVec.
    Returns (B, seq_len, 256) float32.

    Pipeline: str -> RETVecBinarizer (char binary encoding) -> SavedModel -> 256-d embedding
    Uses binarize() (eager mode) to avoid graph-mode shape issues with ragged tensors.
    """
    import tensorflow as tf
    from tensorflow.keras.layers import TFSMLayer
    from retvec.tf.layers.binarizer import RETVecBinarizer

    if not hasattr(encode_words_retvec, "_model"):
        encode_words_retvec._model     = TFSMLayer(
            retvec_path, call_endpoint="serving_default")
        encode_words_retvec._binarizer = RETVecBinarizer(word_length=16, encoding_size=24)

    arr = np.full((len(words_batch), seq_len), "", dtype=object)
    for i, words in enumerate(words_batch):
        for j, w in enumerate(words[:seq_len]):
            arr[i, j] = w

    flat   = arr.reshape(-1).tolist()                    # (B*SEQ_LEN,) python strs
    binary = encode_words_retvec._binarizer.binarize(
        tf.constant(flat))                               # (B*SEQ_LEN, 16, 24)
    out    = encode_words_retvec._model(binary)          # (B*SEQ_LEN, 256)
    emb    = out["tokenizer"].numpy().reshape(len(words_batch), seq_len, 256)
    return emb.astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args  = parse_args()
    seq_len = args.seq_len

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_path = os.path.join(args.output_dir, args.checkpoint)

    # Load checkpoint
    start_shard    = 0
    start_sentence = 0
    if args.resume and os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            ckpt = json.load(f)
        start_shard    = ckpt["shard"]
        start_sentence = ckpt["global_sentence"]
        print(f"Resuming from shard={start_shard}, global_sentence={start_sentence}")
    else:
        print("Starting fresh.")

    # Load BERT
    print(f"Loading {args.bert_model} ...")
    import torch
    from transformers import AutoTokenizer, AutoModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.bert_model)
    bert = AutoModel.from_pretrained(args.bert_model).to(device).eval()
    print(f"  BERT on {device}")

    # RETVec path
    retvec_path = os.path.expanduser("~/.keras/retvec-v1")
    print(f"RETVec path: {retvec_path}")

    # Stream dataset
    print(f"Loading {args.dataset} ...")
    from datasets import load_dataset, load_from_disk
    try:
        if os.path.exists(args.dataset):
            # Local dataset path
            ds = load_from_disk(args.dataset)
            ds = ds.to_iterable_dataset()  # Convert to iterable for consistency
        else:
            # Remote dataset
            ds = load_dataset(
                args.dataset, args.dataset_config,
                split=args.dataset_split, streaming=True, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Possible fixes:")
        print("  - Check internet connection")
        print("  - In Kaggle, ensure 'Internet' is enabled in notebook settings")
        print("  - For testing, use a local dataset path")
        raise

    # Skip already-processed sentences
    if start_sentence > 0:
        print(f"Skipping {start_sentence} sentences ...")
        ds = ds.skip(start_sentence)

    # Shard buffers
    shard_idx    = start_shard
    global_sent  = start_sentence
    buf_retvec   = []
    buf_bert     = []
    buf_mask     = []

    batch_words  = []
    batch_bert   = []
    batch_mask   = []

    def flush_retvec_batch():
        if not batch_words:
            return
        embs = encode_words_retvec(batch_words, seq_len, retvec_path)
        for i, emb in enumerate(embs):
            buf_retvec.append(emb)
            buf_bert.append(batch_bert[i])
            buf_mask.append(batch_mask[i])
        batch_words.clear()
        batch_bert.clear()
        batch_mask.clear()

    def save_shard():
        nonlocal shard_idx
        path = os.path.join(args.output_dir, f"shard_{shard_idx:04d}.npz")
        np.savez_compressed(
            path,
            retvec_emb   = np.stack(buf_retvec),   # (N, SEQ_LEN, 256)
            bert_word_vec= np.stack(buf_bert),       # (N, SEQ_LEN, 768)
            word_mask    = np.stack(buf_mask),       # (N, SEQ_LEN)
        )
        print(f"  Saved shard {shard_idx}: {len(buf_retvec)} sentences -> {path}")
        with open(ckpt_path, "w") as f:
            json.dump({"shard": shard_idx + 1, "global_sentence": global_sent}, f)
        shard_idx += 1
        buf_retvec.clear()
        buf_bert.clear()
        buf_mask.clear()

    print(f"Processing up to {args.max_sentences:,} sentences ...")
    try:
        for row in ds:
            if global_sent >= args.max_sentences:
                break

            text = row.get(args.text_column, "")
            # Split into sentences (simple newline split for Wikipedia)
            for sent in text.split("\n"):
                sent = sent.strip()
                if len(sent.split()) < 3:
                    continue
                if global_sent >= args.max_sentences:
                    break

                # Get BERT word vectors
                res = get_word_vectors(tokenizer, bert, [sent], seq_len, device)
                if res[0] is None:
                    continue
                words, bvec, wmask = res[0]

                batch_words.append(words)
                batch_bert.append(bvec)
                batch_mask.append(wmask)
                global_sent += 1

                if len(batch_words) >= args.batch_size:
                    flush_retvec_batch()
                    if global_sent % 10000 == 0:
                        print(f"  Processed {global_sent:,} sentences", flush=True)

                if len(buf_retvec) >= args.shard_size:
                    flush_retvec_batch()
                    save_shard()
    except Exception as e:
        print(f"Error during dataset iteration: {e}")
        print("This may be due to network issues or dataset corruption.")
        print("Saving current progress...")
        flush_retvec_batch()
        if buf_retvec:
            save_shard()
        raise

    # Flush remaining
    flush_retvec_batch()
    if buf_retvec:
        save_shard()

    print(f"\nDone. Total sentences: {global_sent:,}")
    print(f"Shards saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
