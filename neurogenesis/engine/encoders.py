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
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import binary_fill_holes, label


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
    Biological Retina + LGN + V1/V2/V4 Visual Encoder.

    Converts a 24x24x3 RGB retinal image into 96 receptor activations in [0, 1]:
      - [0:15]  5-zone object-centered RGB color map (Center, Top, Bottom, Left, Right)
      - [15:24] 5-zone + 4-corner foreground occupancy / silhouette density map
      - [24:40] Contrast-normalized V1 Gabor oriented edges (Upper, Lower, Interior, Global)
      - [40:64] V2/V4 population-coded topology (holes/concavity), aspect, eccentricity,
                vertical taper/flare, size, interior texture, components & specular channels
      - [64:74] Zone chromaticity, LGN color opponents, dark/white & luminance contrast
      - [74:96] Fine 12-bin circular Hue + 5-bin Value + 5-bin Saturation population channels
    """

    N_RECEPTORS = 96

    def __init__(self) -> None:
        self.gabor_kernels = _make_gabor_kernels(5)
        self._gabor_mat = np.ascontiguousarray(self.gabor_kernels.reshape(4, 25).T, dtype=np.float32)
        self.laplacian = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
        self._struct3 = np.ones((3, 3), dtype=int)
        self._ar_centers = np.array([0.22, 0.50, 0.78], dtype=np.float32)
        self._ecc_centers = np.array([0.10, 0.42, 0.78], dtype=np.float32)
        self._taper_centers = np.array([0.22, 0.50, 0.80], dtype=np.float32)
        self._area_centers = np.array([0.20, 0.52, 0.85], dtype=np.float32)
        self._tex_centers = np.array([0.15, 0.48, 0.85], dtype=np.float32)
        self._hue_centers = np.linspace(0.0, 1.0, 12, endpoint=False, dtype=np.float32)
        self._val_centers = np.linspace(0.20, 0.92, 5, dtype=np.float32)
        self._sat_centers = np.linspace(0.06, 0.92, 5, dtype=np.float32)

    def encode(self, rgb: np.ndarray) -> np.ndarray:
        """Encode a 24x24x3 float32 RGB image in [0, 1] into 96 visual receptor activations."""
        img = np.asarray(rgb, dtype=np.float32)
        if img.max() > 1.5:
            img = img / 255.0
        img = np.clip(img, 0.0, 1.0)
        h, w, _ = img.shape
        assert h == 24 and w == 24, f"Expected 24x24x3 retinal image, got {img.shape}"

        feats = np.zeros(self.N_RECEPTORS, dtype=np.float32)

        # Luminance & noise-robust foreground segmentation (captures dark grooves without border noise)
        lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        bg_ref = np.median(
            np.concatenate([img[0, :, :], img[-1, :, :], img[:, 0, :], img[:, -1, :]], axis=0),
            axis=0,
        )
        fg_dist = np.linalg.norm(img - bg_ref[None, None, :], axis=2)
        pd = np.pad(fg_dist, 1, mode="edge")
        fg_box = (
            pd[:-2, :-2] + pd[:-2, 1:-1] + pd[:-2, 2:]
            + pd[1:-1, :-2] + pd[1:-1, 1:-1] + pd[1:-1, 2:]
            + pd[2:, :-2] + pd[2:, 1:-1] + pd[2:, 2:]
        ) * (1.0 / 9.0)
        fg_mask = (fg_dist > 0.13) | ((fg_dist > 0.09) & (fg_box > 0.105))
        fg_count = float(np.sum(fg_mask))
        if fg_count < 4.0:
            fg_mask = fg_dist > np.percentile(fg_dist, 75)
            fg_count = float(np.sum(fg_mask))
        if fg_count < 4.0:
            fg_mask = np.ones((24, 24), dtype=bool)
            fg_count = 576.0
        fg_pixels = img[fg_mask]
        fg_lum = lum[fg_mask]

        ys, xs = np.nonzero(fg_mask)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        h_span = float(y1 - y0 + 1)
        w_span = float(x1 - x0 + 1)

        # 1. [0:24] Object-centered 5-zone RGB + 5-zone & 4-corner silhouette occupancies
        yh1 = y0 + max(1, int(round(h_span / 3.0)))
        yh2 = min(y1, max(yh1 + 1, y1 + 1 - max(1, int(round(h_span / 3.0)))))
        xh1 = x0 + max(1, int(round(w_span / 3.0)))
        xh2 = min(x1, max(xh1 + 1, x1 + 1 - max(1, int(round(w_span / 3.0)))))
        yc0 = y0 + max(1, int(round(h_span * 0.25)))
        yc1 = min(y1 + 1, y1 + 1 - max(1, int(round(h_span * 0.25))))
        xc0 = x0 + max(1, int(round(w_span * 0.25)))
        xc1 = min(x1 + 1, x1 + 1 - max(1, int(round(w_span * 0.25))))
        if yc1 <= yc0:
            yc0, yc1 = y0, y1 + 1
        if xc1 <= xc0:
            xc0, xc1 = x0, x1 + 1

        zones = (
            (yc0, yc1, xc0, xc1),
            (y0, yh1, x0, x1 + 1),
            (yh2, y1 + 1, x0, x1 + 1),
            (y0, y1 + 1, x0, xh1),
            (y0, y1 + 1, xh2, x1 + 1),
        )
        for zi, (zy0, zy1, zx0, zx1) in enumerate(zones):
            sub_fg = fg_mask[zy0:zy1, zx0:zx1]
            occ = float(sub_fg.mean()) if sub_fg.size > 0 else 0.0
            feats[15 + zi] = occ * 0.85
            if np.any(sub_fg):
                zrgb = img[zy0:zy1, zx0:zx1][sub_fg].mean(axis=0)
                feats[zi * 3 : zi * 3 + 3] = zrgb * (0.25 + 0.75 * occ) * 0.58

        corners = (
            (y0, yh1, x0, xh1),
            (y0, yh1, xh2, x1 + 1),
            (yh2, y1 + 1, x0, xh1),
            (yh2, y1 + 1, xh2, x1 + 1),
        )
        for ci, (cy0, cy1, cx0, cx1) in enumerate(corners):
            sub = fg_mask[cy0:cy1, cx0:cx1]
            feats[20 + ci] = (float(sub.mean()) if sub.size > 0 else 0.0) * 0.90

        # 2. [24:40] Contrast-normalized V1 Gabor oriented edges (Upper, Lower, Interior, Global)
        mean_fg_lum = float(fg_lum.mean())
        lum_norm = (lum - float(lum.min())) / max(0.20, mean_fg_lum)
        padded5 = np.pad(lum_norm, 2, mode="edge")
        gabor_all = np.abs(sliding_window_view(padded5, (5, 5)).reshape(576, 25) @ self._gabor_mat).reshape(24, 24, 4)

        pf = np.pad(fg_mask, 1, mode="constant", constant_values=False)
        interior = (
            pf[:-2, :-2] & pf[:-2, 1:-1] & pf[:-2, 2:]
            & pf[1:-1, :-2] & pf[1:-1, 1:-1] & pf[1:-1, 2:]
            & pf[2:, :-2] & pf[2:, 1:-1] & pf[2:, 2:]
        )
        if int(np.sum(interior)) < 4:
            interior = fg_mask
        ymid = (y0 + y1 + 1) // 2
        feats[24:28] = np.clip(gabor_all[y0:max(y0 + 1, ymid), x0:x1 + 1].mean(axis=(0, 1)) * 1.35, 0.0, 1.0)
        feats[28:32] = np.clip(gabor_all[min(y1, ymid):y1 + 1, x0:x1 + 1].mean(axis=(0, 1)) * 1.35, 0.0, 1.0)
        feats[32:36] = np.clip(gabor_all[interior].mean(axis=0) * 2.0, 0.0, 1.0)
        g_totals = gabor_all[y0:y1 + 1, x0:x1 + 1].mean(axis=(0, 1))
        feats[36:40] = np.clip((g_totals / (float(g_totals.sum()) + 1e-6) - 0.15) * 4.0, 0.0, 1.0)

        # 3. [40:64] V2/V4 Population-coded Topology, Shape Geometry, Size, Texture & Core-vs-Rim
        holes = binary_fill_holes(fg_mask) & (~fg_mask)
        hole_ratio = float(np.clip(float(holes.sum()) / max(1.0, fg_count) * 5.0, 0.0, 1.0))

        row_l = np.maximum.accumulate(fg_mask, axis=1)
        row_r = np.maximum.accumulate(fg_mask[:, ::-1], axis=1)[:, ::-1]
        col_t = np.maximum.accumulate(fg_mask, axis=0)
        col_b = np.maximum.accumulate(fg_mask[::-1, :], axis=0)[::-1, :]
        ortho_hull = (row_l & row_r) | (col_t & col_b)
        concavity = float(np.clip(float((ortho_hull & (~fg_mask)).sum()) / max(1.0, float(ortho_hull.sum())) * 2.8, 0.0, 1.0))

        feats[40] = float(np.exp(-(concavity ** 2) / (2.0 * 0.22 ** 2))) * (1.0 - hole_ratio)
        feats[41] = float(np.clip(concavity * (1.0 - 0.35 * hole_ratio), 0.0, 1.0))
        feats[42] = hole_ratio

        yc_a = ys.astype(np.float32) - float(ys.mean())
        xc_a = xs.astype(np.float32) - float(xs.mean())
        cxx = float(np.mean(xc_a * xc_a)) + 1e-4
        cyy = float(np.mean(yc_a * yc_a)) + 1e-4
        cxy = float(np.mean(xc_a * yc_a))
        tr = cxx + cyy
        det = cxx * cyy - cxy * cxy
        disc = float(np.sqrt(max(0.0, tr * tr * 0.25 - det)))
        l1 = max(1e-4, 0.5 * tr + disc)
        l2 = max(1e-4, 0.5 * tr - disc)
        ecc = float(np.clip(1.0 - np.sqrt(l2 / l1), 0.0, 1.0))

        ar_norm = float(np.clip((np.log2(h_span / max(1.0, w_span)) + 1.0) / 2.0, 0.0, 1.0))
        feats[43:46] = np.exp(-((ar_norm - self._ar_centers) ** 2) / (2.0 * 0.13 ** 2))
        feats[46:49] = np.exp(-((ecc - self._ecc_centers) ** 2) / (2.0 * 0.14 ** 2))

        row_widths = fg_mask[y0:y1 + 1].sum(axis=1).astype(np.float32)
        wide_rows = np.nonzero(row_widths >= 0.85 * (float(row_widths.max()) + 1e-4))[0]
        y_widest_norm = float(np.mean(wide_rows)) / max(1.0, h_span - 1.0)
        feats[49:52] = np.exp(-((y_widest_norm - self._taper_centers) ** 2) / (2.0 * 0.13 ** 2))

        area_norm = float(np.clip((fg_count - 45.0) / 175.0, 0.0, 1.0))
        feats[52:55] = np.exp(-((area_norm - self._area_centers) ** 2) / (2.0 * 0.14 ** 2))

        p1 = np.pad(lum_norm, 1, mode="edge")
        lap = np.abs(4.0 * lum_norm - p1[:-2, 1:-1] - p1[2:, 1:-1] - p1[1:-1, :-2] - p1[1:-1, 2:])
        tex_norm = float(np.clip(float(lap[interior].mean()) * 1.15, 0.0, 1.0))
        feats[55:58] = np.exp(-((tex_norm - self._tex_centers) ** 2) / (2.0 * 0.15 ** 2))

        _, n_comp = label(fg_mask, structure=self._struct3)
        com_low = float(np.clip((float(ys.mean()) - 11.8) / 4.2, 0.0, 1.0))
        multi_comp = float(np.clip((n_comp - 1) / 3.5, 0.0, 1.0))
        feats[58] = float(np.clip((fg_count / max(1.0, h_span * w_span) - 0.35) / 0.65, 0.0, 1.0))
        feats[59] = com_low
        feats[60] = multi_comp

        r_norm = np.sqrt((xc_a / max(1.0, 0.5 * w_span)) ** 2 + (yc_a / max(1.0, 0.5 * h_span)) ** 2)
        core_sel = r_norm < 0.45
        ring_sel = (r_norm >= 0.60) & (r_norm <= 0.88)
        core_lum = float(fg_lum[core_sel].mean()) if np.any(core_sel) else mean_fg_lum
        ring_lum = float(fg_lum[ring_sel].mean()) if np.any(ring_sel) else mean_fg_lum
        cmax_fg = fg_pixels.max(axis=1)
        cmin_fg = fg_pixels.min(axis=1)
        sat_fg = np.where(cmax_fg > 1e-4, (cmax_fg - cmin_fg) / np.maximum(cmax_fg, 1e-4), 0.0)
        feats[61] = float(np.clip((core_lum - ring_lum) * 3.0, 0.0, 1.0))
        feats[62] = float(np.clip((ring_lum - core_lum) * 3.5, 0.0, 1.0))
        feats[63] = float(np.clip(float(np.mean((fg_lum > mean_fg_lum + 0.15) & (cmax_fg > 0.78))) * 3.0, 0.0, 1.0))

        # 4. [64:74] Chromatic zone detectors, LGN color-opponents & luminance statistics
        top_fg = fg_mask[y0:yh1, x0:x1 + 1]
        bot_fg = fg_mask[yh2:y1 + 1, x0:x1 + 1]
        top_rgb = img[y0:yh1, x0:x1 + 1][top_fg] if np.any(top_fg) else fg_pixels
        bot_rgb = img[yh2:y1 + 1, x0:x1 + 1][bot_fg] if np.any(bot_fg) else fg_pixels
        feats[64] = float(np.clip(float(np.mean(np.maximum(0.0, top_rgb[:, 1] - np.maximum(top_rgb[:, 0], top_rgb[:, 2])))) * 2.5, 0.0, 1.0))
        feats[65] = float(np.clip(float(np.mean(np.maximum(0.0, bot_rgb[:, 1] - np.maximum(bot_rgb[:, 0], bot_rgb[:, 2])))) * 2.5, 0.0, 1.0))
        feats[66] = float(np.clip(float(np.mean((top_rgb.min(axis=1) > 0.55) & ((top_rgb.max(axis=1) - top_rgb.min(axis=1)) < 0.20))) * 1.4, 0.0, 1.0))

        mr, mg, mb = fg_pixels.mean(axis=0)
        yb = 0.5 * (mr + mg) - mb
        feats[67] = float(np.clip((mr - mg) * 1.5, 0.0, 1.0))
        feats[68] = float(np.clip((mg - mr) * 1.5, 0.0, 1.0))
        feats[69] = float(np.clip(yb * 1.3, 0.0, 1.0))
        feats[70] = float(np.clip(-yb * 1.3, 0.0, 1.0))
        feats[71] = float(np.clip(float(np.mean(fg_lum < 0.34)) * 1.4, 0.0, 1.0))
        feats[72] = float(np.clip(float(np.mean((cmin_fg > 0.65) & (sat_fg < 0.24))) * 1.4, 0.0, 1.0))
        feats[73] = float(np.clip(float(fg_lum.std()) * 3.2, 0.0, 1.0))

        # 5. [74:96] Fine 12-Hue + 5-Value + 5-Saturation population tuning curves
        r, g, b = fg_pixels[:, 0], fg_pixels[:, 1], fg_pixels[:, 2]
        delta = cmax_fg - cmin_fg
        hue = np.zeros_like(cmax_fg)
        nz = delta > 1e-4
        r_max = nz & (cmax_fg == r)
        g_max = nz & (cmax_fg == g)
        b_max = nz & (cmax_fg == b)
        hue[r_max] = ((g[r_max] - b[r_max]) / delta[r_max]) % 6.0
        hue[g_max] = ((b[g_max] - r[g_max]) / delta[g_max]) + 2.0
        hue[b_max] = ((r[b_max] - g[b_max]) / delta[b_max]) + 4.0
        hue = (hue / 6.0) % 1.0

        d = np.abs(hue[:, None] - self._hue_centers[None, :])
        d = np.minimum(d, 1.0 - d)
        feats[74:86] = np.clip((np.exp(-(d ** 2) / (2.0 * 0.048 ** 2)) * sat_fg[:, None]).mean(axis=0) * 2.2, 0.0, 1.0)
        feats[86:91] = np.clip(np.exp(-((cmax_fg[:, None] - self._val_centers[None, :]) ** 2) / (2.0 * 0.095 ** 2)).mean(axis=0) * 1.25, 0.0, 1.0)
        feats[91:96] = np.clip(np.exp(-((sat_fg[:, None] - self._sat_centers[None, :]) ** 2) / (2.0 * 0.10 ** 2)).mean(axis=0) * 1.25, 0.0, 1.0)

        # 6. Biological retinal divisive contrast gain control (Shapley & Enroth-Cugell)
        l2 = float(np.linalg.norm(feats))
        if l2 > 1e-4:
            feats = feats * (4.0 / l2)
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
