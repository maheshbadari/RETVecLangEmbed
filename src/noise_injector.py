"""
noise_injector.py — RetvecBERT edition

OCR noise injection with word-boundary errors as first-class operations.
Designed for realistic screen content OCR simulation where space insertions
(word splits) and space deletions (word merges) are common — multi-column
PDFs, UI screenshots, table layouts, low-resolution scans.

Key differences from OCRAgnosticNER noise injector:
  - Space-level noise (p_space_del, p_space_ins) has meaningful non-zero defaults
  - Noise levels reflect realistic screen content OCR, not conservative newswire
  - ShiftLog and offset_array mechanics are identical (coordinate projection reuse)

Default noise regime (approx. CER ~13% including space errors):
  p_sub       = 0.05   char substitution (visual confusables)
  p_ins       = 0.02   char insertion (alphanumeric)
  p_del       = 0.02   char deletion
  p_space_del = 0.08   space deletion  → two words merge into one
  p_space_ins = 0.06   space insertion → one word splits into two

Motivation: BERT-NER collapses to F1=0.15 under this noise regime due to
subword tokeniser brittleness. RETVec's character-level encoding handles
merged/split tokens gracefully, making word-boundary resilience a primary
differentiator of the RetvecBERT architecture.
"""

import random
import string
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Visual similarity map (identical to OCRAgnosticNER — OCR confusables)
# ---------------------------------------------------------------------------
VISUAL_SIM = {
    '0': ['O', 'o', 'Q'],
    'O': ['0', 'o', 'Q'],
    'o': ['0', 'O'],
    '1': ['l', 'I', 'i', '|'],
    'l': ['1', 'I', 'i', '|'],
    'I': ['1', 'l', 'i', '|'],
    '5': ['S', 's'],
    'S': ['5', 's'],
    's': ['5', 'S'],
    '8': ['B'],
    'B': ['8'],
    '6': ['G', 'b'],
    'G': ['6'],
    '2': ['Z', 'z'],
    'Z': ['2', 'z'],
    'z': ['2', 'Z'],
    '4': ['A'],
    'A': ['4'],
    'b': ['d', '6'],
    'd': ['b', 'cl'],
    'v': ['u', 'w'],
    'u': ['v', 'n'],
    'a': ['\u0430'],   # Cyrillic а
    'e': ['\u0435'],   # Cyrillic е
    'o': ['\u043e', '0', 'O'],
    'p': ['\u0440'],   # Cyrillic р
    'c': ['\u0441'],   # Cyrillic с
    'x': ['\u0445'],   # Cyrillic х
    'H': ['\u041d'],   # Cyrillic Н
    'M': ['\u041c'],   # Cyrillic М
    'T': ['\u0422'],   # Cyrillic Т
    'K': ['\u041a'],   # Cyrillic К
    'E': ['\u0415'],   # Cyrillic Е
    'C': ['\u0421'],   # Cyrillic С
    'P': ['\u0420'],   # Cyrillic Р
    'X': ['\u0425'],   # Cyrillic Х
}

ALPHABET = string.ascii_letters + string.digits


# ---------------------------------------------------------------------------
# ShiftLog — identical interface to OCRAgnosticNER for projection reuse
# ---------------------------------------------------------------------------

@dataclass
class ShiftEntry:
    """Records a single insertion or deletion event at a given original index."""
    orig_index: int
    op: str       # 'ins' or 'del'
    count: int = 1


@dataclass
class ShiftLog:
    """
    Accumulates shift entries so that original character positions can be
    projected to noisy-text positions via the offset_array.

    Interface identical to OCRAgnosticNER ShiftLog — label_projector.py
    can be reused without modification.
    """
    entries: List[ShiftEntry] = field(default_factory=list)

    def add(self, orig_index: int, op: str, count: int = 1) -> None:
        self.entries.append(ShiftEntry(orig_index=orig_index, op=op, count=count))

    def offset_array(self, orig_len: int) -> np.ndarray:
        """
        Build cumulative offset array of shape (orig_len + 1,).
        offsets[i] = net cumulative (insertions - deletions) at positions <= i.
        To project original position i: projected_pos = i + offsets[i]
        """
        delta = np.zeros(orig_len + 1, dtype=np.int32)
        for entry in self.entries:
            idx = min(entry.orig_index, orig_len)
            if entry.op == 'ins':
                delta[idx] += entry.count
            elif entry.op == 'del':
                delta[idx] -= entry.count
        return np.cumsum(delta)


# ---------------------------------------------------------------------------
# OCR Noise Injector — realistic screen content defaults
# ---------------------------------------------------------------------------

class OCRNoiseInjector:
    """
    Injects realistic OCR noise into text, including word-boundary errors.

    Parameters
    ----------
    p_sub : float
        Probability of substituting a character with a visually similar char.
    p_ins : float
        Probability of inserting a random alphanumeric char before current char.
    p_del : float
        Probability of deleting the current character.
    p_space_del : float
        Probability of deleting a space character (merges two adjacent words).
        Simulates column layout merges, kerning errors, missing word gaps.
    p_space_ins : float
        Probability of inserting a space before a non-space character
        (splits a word into two tokens).
        Simulates character spacing errors, low-resolution scan artefacts.
    visual_ratio : float
        When substituting, probability of choosing a visually confusable char
        vs. a uniformly random alphanumeric char.

    Default regime approximates realistic screen content OCR:
        CER (char-level) ≈ 9%   (p_sub + p_ins + p_del)
        Word-boundary errors add further token-count shifts
    """

    def __init__(
        self,
        p_sub: float = 0.05,
        p_ins: float = 0.02,
        p_del: float = 0.02,
        p_space_del: float = 0.08,
        p_space_ins: float = 0.06,
        visual_ratio: float = 0.7,
    ) -> None:
        self.p_sub = p_sub
        self.p_ins = p_ins
        self.p_del = p_del
        self.p_space_del = p_space_del
        self.p_space_ins = p_space_ins
        self.visual_ratio = visual_ratio

    def _visual_sub(self, char: str) -> str:
        if char in VISUAL_SIM and random.random() < self.visual_ratio:
            return random.choice(VISUAL_SIM[char])
        return random.choice(ALPHABET)

    def inject(self, text: str) -> Tuple[str, ShiftLog]:
        """
        Apply OCR noise to input text.

        Processing order per character at original index i:
          1. Space deletion: if char is ' ' and p_space_del fires → delete (log 'del')
          2. Space insertion: if char is not ' ' and p_space_ins fires → insert ' ' (log 'ins')
          3. Char deletion: p_del fires → delete char (log 'del')
          4. Char insertion: p_ins fires → insert random alphanum before char (log 'ins')
          5. Substitution or keep: p_sub fires → replace with visual/random char

        Returns
        -------
        noisy_text : str
        log : ShiftLog
            Cumulative positional shift record for coordinate projection.
        """
        output_chars: List[str] = []
        log = ShiftLog()

        for i, char in enumerate(text):

            # 1. Space deletion (word merge)
            if char == ' ' and random.random() < self.p_space_del:
                log.add(i, 'del')
                continue

            # 2. Space insertion (word split) — only before non-space chars
            if char != ' ' and random.random() < self.p_space_ins:
                output_chars.append(' ')
                log.add(i, 'ins')

            # 3. Character deletion
            if random.random() < self.p_del:
                log.add(i, 'del')
                continue

            # 4. Character insertion (random alphanumeric)
            if random.random() < self.p_ins:
                output_chars.append(random.choice(ALPHABET))
                log.add(i, 'ins')

            # 5. Substitution or keep
            if random.random() < self.p_sub:
                output_chars.append(self._visual_sub(char))
            else:
                output_chars.append(char)

        return ''.join(output_chars), log


# ---------------------------------------------------------------------------
# Noise level presets for experiments
# ---------------------------------------------------------------------------

def make_injector(preset: str = "realistic") -> OCRNoiseInjector:
    """
    Return a pre-configured injector for common experimental settings.

    Presets
    -------
    "clean"       : no noise (identity transform)
    "char_only"   : character-level noise only, no space errors (OCRAgnosticNER regime)
    "realistic"   : default — char + word-boundary noise (RetvecBERT training regime)
    "aggressive"  : high space + char noise (stress test)
    """
    presets = {
        "clean":      dict(p_sub=0.0,  p_ins=0.0,  p_del=0.0,
                           p_space_del=0.0,  p_space_ins=0.0),
        "char_only":  dict(p_sub=0.05, p_ins=0.02, p_del=0.02,
                           p_space_del=0.0,  p_space_ins=0.0),
        "realistic":  dict(p_sub=0.05, p_ins=0.02, p_del=0.02,
                           p_space_del=0.08, p_space_ins=0.06),
        "aggressive": dict(p_sub=0.08, p_ins=0.03, p_del=0.03,
                           p_space_del=0.15, p_space_ins=0.12),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(presets)}")
    return OCRNoiseInjector(**presets[preset])
