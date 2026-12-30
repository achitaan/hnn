"""Accumulate a batch of SOUND -> WORD changes in hearing order."""
from functools import lru_cache

import numpy as np
from scipy.sparse import _sparsetools, csr_matrix

# Cap scratch for the flattened indices and increments at 24 MiB on 64-bit hosts.
_MAX_SLOTS = 2**21


def all_words(sound, spikes, change, lr):
    # Historical dense update, also used for small tables.
    _sparsetools.csc_matvecs(*spikes.shape[::-1], change.shape[1],
                             spikes.indptr, spikes.indices, spikes.data * np.float32(lr),
                             change.ravel(), sound.ravel())


@lru_cache(maxsize=16)
def separate_rounding(words):
    """Stay on the original path if this SciPy build fuses a multiply and add."""
    step = np.nextafter(np.float32(1), np.float32(2))
    # Rounded first, the product cancels the previous value. Fused, a residual remains.
    prior = np.full((1, words), -np.float32(3 * float(step)), np.float32)
    all_words(prior, csr_matrix(np.ones((1, 1), np.float32)), np.full_like(prior, 3), step)
    return not prior.any()


def active_words(sound, spikes, change, lr):
    """Only the right word and up to eight rivals change in each retained lesson."""
    row, word = np.nonzero(change)
    if not row.size:
        return
    count = np.bincount(row, minlength=len(change))
    width = int(count.max())
    if width * (len(change) + spikes.nnz) > _MAX_SLOTS:
        return all_words(sound, spikes, change, lr)
    slot = np.arange(len(row)) - (count.cumsum() - count)[row]
    # Pack the short rows, padding with zero change to word zero.
    targets = np.zeros((len(change), width), np.intp)
    amounts = np.zeros(targets.shape, np.float32)
    targets[row, slot] = word
    amounts[row, slot] = change[row, word] * np.float32(lr)

    # Unit spikes in CSR order. Keep each addition, even when later rows teach
    # the same synapse again. Summing a batch first would change float32 rounding.
    lengths = np.diff(spikes.indptr)
    indices = np.repeat(targets, lengths, axis=0)
    indices += spikes.indices.astype(np.intp)[:, None] * sound.shape[1]
    np.add.at(sound.ravel(), indices.ravel(), np.repeat(amounts, lengths, axis=0).ravel())


def update(sound, spikes, change, lr):
    """Update a group trained from +0 after dropping silent cues and lessons."""
    if not spikes.nnz:
        return
    if (sound.dtype == change.dtype == np.float32 and sound.flags.c_contiguous
            and sound.shape[1] >= 384 and sound.nbytes >= 16 * 1024**2
            and 768 <= spikes.nnz <= _MAX_SLOTS and change.size <= _MAX_SLOTS
            and 0 < lr <= 1 and np.all(spikes.data == 1)
            and separate_rounding(sound.shape[1])):
        active_words(sound, spikes, change, lr)
    else:
        all_words(sound, spikes, change, lr)
