"""
label_projector.py — RetvecBERT edition

Word-level label projection using character-level shift logs from OCR noise
injection. Maps original word-level NER tags into noisy text coordinates.

Identical interface to OCRAgnosticNER/src/label_projector.py.
Copied as a standalone module so RetvecBERT has no dependency on the
OCRAgnosticNER codebase.
"""

from typing import List, Tuple

import numpy as np

from noise_injector import ShiftLog


def words_to_char_spans(tokens: List[str], sep: str = ' ') -> List[Tuple[int, int]]:
    """
    Join tokens with sep and return character (start, end) span for each token.
    end is exclusive (Python slice convention).
    """
    spans: List[Tuple[int, int]] = []
    offset = 0
    sep_len = len(sep)
    for idx, token in enumerate(tokens):
        start = offset
        end   = offset + len(token)
        spans.append((start, end))
        offset = end + sep_len
    return spans


def project_word_labels(
    tokens: List[str],
    word_tags: List[str],
    noisy_text: str,
    shift_log: ShiftLog,
    sep: str = ' ',
) -> Tuple[List[str], List[str]]:
    """
    Project original word-level tags into noisy text positions using the shift log.

    Algorithm (Claim 4 projection formula):
        projected_pos = i + offsets[i]

    Parameters
    ----------
    tokens : List[str]
        Original word tokens.
    word_tags : List[str]
        NER tags aligned to tokens (same length).
    noisy_text : str
        The noise-injected version of the joined token string.
    shift_log : ShiftLog
        Shift log from OCRNoiseInjector.inject().
    sep : str
        Token separator used when joining (default: space).

    Returns
    -------
    noisy_word_spans : List[str]
        Substrings of noisy_text corresponding to each surviving token span.
    projected_tags : List[str]
        Tag for each surviving span.

    Notes
    -----
    With word-boundary noise (space insertions/deletions), the number of
    projected spans may differ from the number of input tokens — some tokens
    may be invalidated (p_end <= p_start) when a deletion collapses the span,
    and some spans may cover merged tokens. This is expected behaviour; the
    caller should handle variable-length projected sequences.
    """
    orig_text = sep.join(tokens)
    orig_len  = len(orig_text)
    noisy_len = len(noisy_text)

    offsets    = shift_log.offset_array(orig_len)
    char_spans = words_to_char_spans(tokens, sep=sep)

    noisy_word_spans: List[str] = []
    projected_tags:   List[str] = []

    for (start, end), tag in zip(char_spans, word_tags):
        p_start = start + int(offsets[start])
        p_start = max(0, min(p_start, noisy_len))

        end_clamped = min(end, orig_len)
        p_end = end_clamped + int(offsets[end_clamped])
        p_end = max(0, min(p_end, noisy_len))

        # Span invalidated by deletions — skip
        if p_end <= p_start:
            continue

        noisy_word_spans.append(noisy_text[p_start:p_end])
        projected_tags.append(tag)

    return noisy_word_spans, projected_tags
