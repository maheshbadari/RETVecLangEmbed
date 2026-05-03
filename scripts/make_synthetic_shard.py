"""
make_synthetic_shard.py

Generate tiny synthetic .npz shards for dry-running train_stage1.py without
needing BERT or RETVec installed.

Arrays are random float32 with the same shapes the real pipeline produces:
    retvec_emb   : (N, SEQ_LEN, 256)
    bert_word_vec: (N, SEQ_LEN, 768)
    word_mask    : (N, SEQ_LEN)  — first K positions=1, rest=0

Usage
-----
  python scripts/make_synthetic_shard.py --out_dir cache/dry_run
  python scripts/make_synthetic_shard.py --out_dir cache/dry_run --n_shards 2 --n_sentences 200
"""

import argparse
import os
import numpy as np

SEQ_LEN   = 64
RETVEC_DIM = 256
BERT_DIM   = 768


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir",      required=True,
                   help="Directory to write shard_XXXX.npz files")
    p.add_argument("--n_shards",     type=int, default=2,
                   help="Number of shards to create (need >=2 for train+val split)")
    p.add_argument("--n_sentences",  type=int, default=300,
                   help="Sentences per shard")
    p.add_argument("--min_words",    type=int, default=4,
                   help="Minimum real words per sentence (rest are padding)")
    p.add_argument("--max_words",    type=int, default=20,
                   help="Maximum real words per sentence")
    p.add_argument("--seed",         type=int, default=0)
    return p.parse_args()


def make_shard(n: int, rng: np.random.Generator, min_words: int, max_words: int):
    retvec_emb    = rng.standard_normal((n, SEQ_LEN, RETVEC_DIM)).astype(np.float32)
    bert_word_vec = rng.standard_normal((n, SEQ_LEN, BERT_DIM)).astype(np.float32)
    word_mask     = np.zeros((n, SEQ_LEN), dtype=np.int32)

    lengths = rng.integers(min_words, max_words + 1, size=n)
    for i, length in enumerate(lengths):
        word_mask[i, :length] = 1

    return retvec_emb, bert_word_vec, word_mask


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng  = np.random.default_rng(args.seed)

    for idx in range(args.n_shards):
        retvec_emb, bert_word_vec, word_mask = make_shard(
            args.n_sentences, rng, args.min_words, args.max_words)

        path = os.path.join(args.out_dir, f"shard_{idx:04d}.npz")
        np.savez_compressed(
            path,
            retvec_emb    = retvec_emb,
            bert_word_vec = bert_word_vec,
            word_mask     = word_mask,
        )
        print(f"  shard {idx}: {args.n_sentences} sentences -> {path}")

    print(f"\nDone. {args.n_shards} shards in {args.out_dir}")
    print(f"  Shape: retvec_emb={retvec_emb.shape}  "
          f"bert_word_vec={bert_word_vec.shape}  word_mask={word_mask.shape}")


if __name__ == "__main__":
    main()
