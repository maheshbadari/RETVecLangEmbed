"""
word_encoder.py

RETVecLangEmbed: lightweight noise-robust word encoder distilled from BERT.

Architecture:
    word tokens (str list)
    -> encode_words()         : (B, SEQ_LEN) str -> (B, SEQ_LEN, 256)  [outside graph]
    -> TransformerEncoder     : (B, SEQ_LEN, 256) -> (B, SEQ_LEN, D_MODEL)
    -> DistilProj (Stage 1)   : (B, SEQ_LEN, D_MODEL) -> (B, SEQ_LEN, 768)  [thrown away after Stage 1]

Stage 1: per-word cosine distillation from BERT word-pooled vectors.
Stage 2: encoder frozen, BiLSTM NER head trains on top.

Design notes:
    - RETVec encodes each word as a 256-d character-level embedding (noise-robust by design).
    - Transformer blocks provide contextual disambiguation ("river bank" vs "money bank").
    - D_MODEL=256 keeps the encoder lightweight (~2M params).
    - Distillation projection (256->768) used only during Stage 1, discarded afterwards.
"""

import tensorflow as tf
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEQ_LEN   = 64     # max words per sentence
D_MODEL   = 256
NUM_HEADS = 4
FF_DIM    = 512
NUM_BLOCKS = 4
DROPOUT   = 0.1

# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, ff_dim, dropout, **kwargs):
        super().__init__(**kwargs)
        self.attn  = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout)
        self.ff1   = layers.Dense(ff_dim, activation="gelu")
        self.ff2   = layers.Dense(d_model)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, attention_mask=None, training=False):
        if attention_mask is not None:
            attn_bias = tf.cast(attention_mask[:, tf.newaxis, tf.newaxis, :], tf.float32)
            attn_bias = (1.0 - attn_bias) * -1e9
        else:
            attn_bias = None
        attn_out = self.attn(x, x, attention_mask=attn_bias, training=training)
        x = self.norm1(x + self.drop1(attn_out, training=training))
        ff_out = self.ff2(self.ff1(x))
        x = self.norm2(x + self.drop2(ff_out, training=training))
        return x


# ---------------------------------------------------------------------------
# Word encoder
# ---------------------------------------------------------------------------

class WordEncoder(tf.keras.Model):
    """
    Lightweight contextual word encoder.

    Input:  retvec_emb  (B, SEQ_LEN, 256)  — pre-computed RETVec per-word embeddings
            attn_mask   (B, SEQ_LEN) int32  — 1=real word, 0=padding
    Output: dict
        'hidden'  : (B, SEQ_LEN, D_MODEL)  — contextual word representations
        'pooled'  : (B, D_MODEL)            — mean-pooled sentence representation
    """

    def __init__(
        self,
        seq_len:    int   = SEQ_LEN,
        d_model:    int   = D_MODEL,
        num_heads:  int   = NUM_HEADS,
        ff_dim:     int   = FF_DIM,
        num_blocks: int   = NUM_BLOCKS,
        dropout:    float = DROPOUT,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

        self.input_proj = layers.Dense(d_model, name="input_proj")
        self.blocks = [
            TransformerBlock(d_model, num_heads, ff_dim, dropout, name=f"block_{i}")
            for i in range(num_blocks)
        ]
        self.norm = layers.LayerNormalization(epsilon=1e-6, name="final_norm")

    def call(self, retvec_emb, attn_mask=None, training=False):
        batch_size = tf.shape(retvec_emb)[0]

        if attn_mask is None:
            attn_mask = tf.ones((batch_size, self.seq_len), dtype=tf.int32)

        x = self.input_proj(retvec_emb)   # (B, SEQ_LEN, D_MODEL)
        for block in self.blocks:
            x = block(x, attention_mask=attn_mask, training=training)
        x = self.norm(x)                  # (B, SEQ_LEN, D_MODEL)

        mask_f = tf.cast(tf.expand_dims(attn_mask, -1), tf.float32)
        pooled = tf.reduce_sum(x * mask_f, axis=1) / (
            tf.reduce_sum(mask_f, axis=1) + 1e-9)  # (B, D_MODEL)

        return {"hidden": x, "pooled": pooled}


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_encoder(seq_len: int = SEQ_LEN) -> WordEncoder:
    return WordEncoder(seq_len=seq_len)
