"""
Biologically Grounded Multimodal Sensory Encoders & Asynchronous Spike Transducers.

Transforms raw physical stimuli across five human modalities into strictly asynchronous,
temporally staggered continuous-time spike trains using rank-order latency coding
(stronger sensory contrast spikes FIRST, as in human retina and mechanoreceptors):
  1. Vision (Retina + LGN Color Opponent + V1 Gabor Oriented Edges -> 96 spiking receptors)
  2. Touch (Somatosensory Mechanoreceptors & Thermoreceptors -> 48 spiking receptors)
  3. Taste & Smell (Gustatory Chemoreceptors + Olfactory Bulb + Valence -> 60 spiking receptors)
  4. Sound (Cochlear Acoustic Tuning Curves -> 36 spiking receptors)
  5. Language (Wernicke/Broca Lexical & Sensory-Attribute Word Slots -> 64 spiking receptors)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# Physical sensory dimension definitions (ordered canonically across the entire system)
TOUCH_DIMS: Tuple[str, ...] = (
    "temperature",   # 0=freezing cold, 0.5=neutral, 1=burning hot
    "hardness",      # 0=ultra soft/liquid, 1=rock hard
    "roughness",     # 0=glass smooth, 1=very rough/bumpy
    "moisture",      # 0=bone dry, 1=soaked/juicy/liquid
    "weight",        # 0=feather light, 1=heavy
    "sharpness",     # 0=round/plush, 1=spiky/sharp/painful
    "stickiness",    # 0=slippery/clean, 1=sticky/viscous
    "elasticity",    # 0=rigid/brittle, 1=squishy/spongy
)

TASTE_DIMS: Tuple[str, ...] = (
    "sweet",
    "sour",
    "salty",
    "bitter",
    "umami",
    "spicy",
    "aroma_fruity_floral",
    "aroma_roasted_earthy",
    "aroma_fresh_mint",
    "edibility_valence",  # 0=hazard/aversive, 0.5=inedible/neutral, 1=delicious/nutritious
)

SOUND_DIMS: Tuple[str, ...] = (
    "loudness",
    "pitch",
    "attack_crunch",
    "harmonicity",
    "decay_sustain",
    "liquid_crackle",
)


def _make_gabor_kernels(size: int = 5) -> np.ndarray:
    """Create 4 biological V1 simple-cell Gabor edge orientation kernels (0, 45, 90, 135 deg)."""
    half = size // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    sigma = 1.25
    lambd = 3.2
    kernels = []
    for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
        x_rot = x * np.cos(theta) + y * np.sin(theta)
        y_rot = -x * np.sin(theta) + y * np.cos(theta)
        g = np.exp(-(x_rot ** 2 + 0.6 * y_rot ** 2) / (2.0 * sigma ** 2)) * np.cos(2.0 * np.pi * x_rot / lambd)
        g -= g.mean()
        norm = np.linalg.norm(g) + 1e-6
        kernels.append(g / norm)
    return np.stack(kernels, axis=0)


def _conv2d_same(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Fast small-kernel 2D convolution using NumPy stride/slice accumulation."""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="edge")
    out = np.zeros_like(img, dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            w = float(kernel[dy, dx])
            if w != 0.0:
                out += w * padded[dy:dy + img.shape[0], dx:dx + img.shape[1]]
    return out


class VisualRetinaEncoder:
    """
    Biological Retina + LGN + V1 Visual Encoder.

    Converts a 24x24x3 RGB retinal image into 96 receptor activations in [0, 1]:
      - [0:48]  4x4 retinotopic color-grid (LGN spatial color/silhouette map)
      - [48:64] 2x2 quadrant V1 Gabor oriented-edge energies (4 orientations)
      - [64:80] 16 ganglion color-opponent, contrast, texture & shape descriptors
      - [80:96] 16 fine hue-saturation-brightness population channels
    """

    N_RECEPTORS = 96

    def __init__(self) -> None:
        self.gabor_kernels = _make_gabor_kernels(5)
        self.laplacian = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)

    def encode(self, rgb: np.ndarray) -> np.ndarray:
        """Encode a 24x24x3 float32 RGB image in [0, 1] into 96 visual receptor activations."""
        img = np.asarray(rgb, dtype=np.float32)
        if img.max() > 1.5:
            img = img / 255.0
        img = np.clip(img, 0.0, 1.0)
        h, w, _ = img.shape
        assert h == 24 and w == 24, f"Expected 24x24x3 retinal image, got {img.shape}"

        feats = np.zeros(self.N_RECEPTORS, dtype=np.float32)

        # 1. [0:48] 4x4 Retinotopic spatial RGB map (each cell is 6x6 pixels)
        grid = img.reshape(4, 6, 4, 6, 3).mean(axis=(1, 3))  # (4, 4, 3)
        feats[0:48] = grid.reshape(-1)

        # Luminance & foreground mask (background is dark/low-contrast or near-neutral border)
        lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        bg_ref = np.median(
            np.concatenate([img[0, :, :], img[-1, :, :], img[:, 0, :], img[:, -1, :]], axis=0),
            axis=0,
        )
        fg_dist = np.linalg.norm(img - bg_ref[None, None, :], axis=2)
        fg_mask = fg_dist > 0.14
        fg_count = float(np.sum(fg_mask))
        fg_pixels = img[fg_mask] if fg_count >= 4 else img.reshape(-1, 3)

        # 2. [48:64] 2x2 Quadrant V1 Gabor oriented edge energy (4 orientations)
        idx = 48
        for k in range(4):
            resp = np.abs(_conv2d_same(lum, self.gabor_kernels[k]))
            q = resp.reshape(2, 12, 2, 12).mean(axis=(1, 3)).reshape(-1)
            feats[idx:idx + 4] = np.clip(q * 3.8, 0.0, 1.0)
            idx += 4

        # 3. [64:80] Ganglion color-opponent, texture, specular, & geometry channels
        mean_r, mean_g, mean_b = fg_pixels.mean(axis=0)
        rg_pos = np.clip((mean_r - mean_g) * 1.6, 0.0, 1.0)
        rg_neg = np.clip((mean_g - mean_r) * 1.6, 0.0, 1.0)
        yb = 0.5 * (mean_r + mean_g) - mean_b
        yb_pos = np.clip(yb * 1.6, 0.0, 1.0)
        yb_neg = np.clip(-yb * 1.6, 0.0, 1.0)

        center_lum = float(lum[6:18, 6:18].mean())
        surround_lum = float((lum.sum() - lum[6:18, 6:18].sum()) / (24 * 24 - 12 * 12))
        cs_on = np.clip((center_lum - surround_lum) * 2.2, 0.0, 1.0)
        cs_off = np.clip((surround_lum - center_lum) * 2.2, 0.0, 1.0)

        lap = np.abs(_conv2d_same(lum, self.laplacian))
        tex_energy = float(np.clip(lap[fg_mask].mean() * 2.8 if fg_count >= 4 else lap.mean() * 2.8, 0.0, 1.0))
        specular = float(np.clip(np.mean(lum[fg_mask] > 0.85) * 3.0 if fg_count >= 4 else 0.0, 0.0, 1.0))
        fill_ratio = float(np.clip(fg_count / (24.0 * 24.0) * 1.8, 0.0, 1.0))

        # Shape bounding box & aspect ratio & circularity
        if fg_count >= 6:
            ys, xs = np.nonzero(fg_mask)
            h_span = float(ys.max() - ys.min() + 1)
            w_span = float(xs.max() - xs.min() + 1)
            tallness = np.clip((h_span / max(1.0, w_span) - 0.5) / 1.5, 0.0, 1.0)
            wideness = np.clip((w_span / max(1.0, h_span) - 0.5) / 1.5, 0.0, 1.0)
            # Compactness relative to bounding box
            box_fill = np.clip(fg_count / max(1.0, h_span * w_span), 0.0, 1.0)
        else:
            tallness, wideness, box_fill = 0.33, 0.33, 0.5

        h_sym = float(1.0 - np.mean(np.abs(lum - lum[:, ::-1])) * 2.5)
        h_sym = float(np.clip(h_sym, 0.0, 1.0))

        # Top-zone green accent (stems/leaves/caps) & warm-vs-cool pixel fraction
        top_zone = img[0:10, 6:18, :]
        top_green = float(np.clip(np.mean(np.maximum(0.0, top_zone[:, :, 1] - 0.5 * (top_zone[:, :, 0] + top_zone[:, :, 2]))) * 5.0, 0.0, 1.0))
        dark_ratio = float(np.clip(np.mean(lum[fg_mask] < 0.30) * 1.6 if fg_count >= 4 else 0.0, 0.0, 1.0))
        white_ratio = float(np.clip(np.mean((fg_pixels.min(axis=1) > 0.72)) * 1.8, 0.0, 1.0))

        feats[64:80] = np.array([
            rg_pos, rg_neg, yb_pos, yb_neg,
            cs_on, cs_off, tex_energy, specular,
            fill_ratio, tallness, wideness, box_fill,
            h_sym, top_green, dark_ratio, white_ratio,
        ], dtype=np.float32)

        # 4. [80:96] Fine Hue-Saturation-Value population channels
        r, g, b = fg_pixels[:, 0], fg_pixels[:, 1], fg_pixels[:, 2]
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        delta = cmax - cmin
        sat = np.where(cmax > 1e-4, delta / np.maximum(cmax, 1e-4), 0.0)

        hue = np.zeros_like(cmax)
        nz = delta > 1e-4
        r_max = nz & (cmax == r)
        g_max = nz & (cmax == g)
        b_max = nz & (cmax == b)
        hue[r_max] = ((g[r_max] - b[r_max]) / delta[r_max]) % 6.0
        hue[g_max] = ((b[g_max] - r[g_max]) / delta[g_max]) + 2.0
        hue[b_max] = ((r[b_max] - g[b_max]) / delta[b_max]) + 4.0
        hue = (hue / 6.0) % 1.0

        # 8 circular Gaussian hue tuning curves weighted by saturation
        hue_centers = np.linspace(0.0, 1.0, 8, endpoint=False)
        for bi, hc in enumerate(hue_centers):
            d = np.abs(hue - hc)
            d = np.minimum(d, 1.0 - d)
            resp = np.exp(-(d ** 2) / (2.0 * 0.08 ** 2)) * sat
            feats[80 + bi] = float(np.clip(resp.mean() * 2.4, 0.0, 1.0))

        # 4 brightness bins + 4 saturation bins
        val_centers = np.linspace(0.12, 0.92, 4)
        for bi, vc in enumerate(val_centers):
            feats[88 + bi] = float(np.clip(np.exp(-((cmax - vc) ** 2) / (2.0 * 0.18 ** 2)).mean() * 1.3, 0.0, 1.0))
        sat_centers = np.linspace(0.08, 0.90, 4)
        for bi, sc in enumerate(sat_centers):
            feats[92 + bi] = float(np.clip(np.exp(-((sat - sc) ** 2) / (2.0 * 0.20 ** 2)).mean() * 1.3, 0.0, 1.0))

        # 5. Biological retinal divisive contrast gain control (Shapley & Enroth-Cugell):
        # Keeps total receptor energy balanced between dark objects (coffee, chocolate)
        # and bright objects (snow, pillow, lemon) while preserving distinct color/shape contrast.
        l2 = float(np.linalg.norm(feats))
        if l2 > 1e-4:
            # Target consistent L2 energy (~4.6 across 96 receptors) with soft saturation
            feats = feats * (4.6 / l2)
        return np.clip(feats, 0.0, 1.0)


class PopulationEncoder:
    """
    Biological Gaussian tuning-curve population encoder (used for Somatosensory S1,
    Gustatory/Olfactory GC, and Auditory A1 receptors).
    """

    def __init__(self, n_dims: int, bins_per_dim: int = 6, sigma: float = 0.21):
        self.n_dims = n_dims
        self.bins_per_dim = bins_per_dim
        self.sigma = sigma
        self.centers = np.linspace(0.0, 1.0, bins_per_dim, dtype=np.float32)
        self.n_receptors = n_dims * bins_per_dim

    def encode(self, values: np.ndarray) -> np.ndarray:
        vals = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
        assert vals.shape == (self.n_dims,), f"Expected ({self.n_dims},), got {vals.shape}"
        diff = vals[:, None] - self.centers[None, :]
        tuning = np.exp(-(diff ** 2) / (2.0 * self.sigma ** 2))
        return tuning.reshape(-1).astype(np.float32)

    def decode(self, receptor_activity: np.ndarray) -> np.ndarray:
        """Population-vector decoding from receptor activations back to physical dimensions."""
        act = np.maximum(np.asarray(receptor_activity, dtype=np.float32), 0.0).reshape(self.n_dims, self.bins_per_dim)
        denom = act.sum(axis=1) + 1e-6
        decoded = (act @ self.centers) / denom
        return np.clip(decoded, 0.0, 1.0)


def encode_to_asynchronous_spikes(
    activations: np.ndarray,
    neuron_offset: int,
    *,
    t_start: float = 0.5,
    latency_span: float = 13.0,
    n_volleys: int = 3,
    volley_period: float = 16.5,
    threshold: float = 0.14,
    spike_current: float = 1.65,
    rng: Optional[np.random.Generator] = None,
    jitter_ms: float = 0.18,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert continuous receptor activations in [0, 1] into a strictly asynchronous
    spike train using biological rank-order latency coding + sustained sensory volleys.

    Stronger receptor activations fire EARLIER within each sensory volley; weaker
    activations fire later or remain silent. Micro-dispersion ensures no two spikes
    share an identical continuous timestamp.
    """
    act = np.asarray(activations, dtype=np.float32)
    active_idx = np.nonzero(act >= threshold)[0]
    if len(active_idx) == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )

    times_list: List[float] = []
    neurons_list: List[int] = []
    currents_list: List[float] = []

    for volley in range(n_volleys):
        base_t = t_start + volley * volley_period
        # First volley carries all active receptors; subsequent volleys carry stronger sustained drive
        v_thresh = threshold if volley == 0 else min(0.85, threshold + 0.12 * volley)
        for local_i in active_idx:
            a = float(act[local_i])
            if a < v_thresh:
                continue
            # Rank-order latency: a=1.0 fires earliest, a=threshold fires latest
            rank_delay = (1.0 - a) * latency_span
            # Deterministic neuron-specific transduction offset + slight stochastic noise
            micro_offset = ((local_i * 0.0371 + neuron_offset * 0.0113 + volley * 0.019) % 0.41)
            noise = float(rng.uniform(-jitter_ms, jitter_ms)) if rng is not None else 0.0
            t_spike = max(0.05, base_t + rank_delay + micro_offset + noise)
            times_list.append(t_spike)
            neurons_list.append(neuron_offset + int(local_i))
            currents_list.append(spike_current)

    if not times_list:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )

    times_arr = np.array(times_list, dtype=np.float64)
    neurons_arr = np.array(neurons_list, dtype=np.int32)
    currents_arr = np.array(currents_list, dtype=np.float32)

    order = np.argsort(times_arr, kind="stable")
    return times_arr[order], neurons_arr[order], currents_arr[order]
