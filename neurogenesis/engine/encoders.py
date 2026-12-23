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

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import binary_fill_holes, label


def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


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
        self._inv2_ar = np.float32(-1.0 / (2.0 * 0.13 ** 2))
        self._inv2_ecc = np.float32(-1.0 / (2.0 * 0.14 ** 2))
        self._inv2_taper = np.float32(-1.0 / (2.0 * 0.13 ** 2))
        self._inv2_area = np.float32(-1.0 / (2.0 * 0.14 ** 2))
        self._inv2_tex = np.float32(-1.0 / (2.0 * 0.15 ** 2))
        self._inv2_hue = np.float32(-1.0 / (2.0 * 0.048 ** 2))
        self._inv2_val = np.float32(-1.0 / (2.0 * 0.095 ** 2))
        self._inv2_sat = np.float32(-1.0 / (2.0 * 0.10 ** 2))
        self._border_buf = np.empty((96, 3), dtype=np.float32)
        self._pad1 = np.empty((26, 26), dtype=np.float32)
        self._pad5 = np.empty((28, 28), dtype=np.float32)
        self._pad_bool = np.zeros((26, 26), dtype=bool)
        self._ones24 = np.ones((24, 24), dtype=bool)

    def encode(self, rgb: np.ndarray) -> np.ndarray:
        """Encode a 24x24x3 float32 RGB image in [0, 1] into 96 visual receptor activations."""
        img = np.asarray(rgb, dtype=np.float32)
        if float(img.max()) > 1.5:
            img = img * np.float32(1.0 / 255.0)
        if float(img.min()) < 0.0 or float(img.max()) > 1.0:
            img = np.clip(img, 0.0, 1.0)
        h, w, _ = img.shape
        assert h == 24 and w == 24, f"Expected 24x24x3 retinal image, got {img.shape}"

        feats = np.zeros(self.N_RECEPTORS, dtype=np.float32)

        # Luminance & noise-robust foreground segmentation (captures dark grooves without border noise)
        r_ch = img[:, :, 0]
        g_ch = img[:, :, 1]
        b_ch = img[:, :, 2]
        lum = np.float32(0.299) * r_ch + np.float32(0.587) * g_ch + np.float32(0.114) * b_ch

        bb = self._border_buf
        bb[:24] = img[0]
        bb[24:48] = img[23]
        bb[48:72] = img[:, 0]
        bb[72:96] = img[:, 23]
        bb_part = np.partition(bb, (47, 48), axis=0)
        bg_r = np.float32(0.5) * (bb_part[47, 0] + bb_part[48, 0])
        bg_g = np.float32(0.5) * (bb_part[47, 1] + bb_part[48, 1])
        bg_b = np.float32(0.5) * (bb_part[47, 2] + bb_part[48, 2])

        dr = r_ch - bg_r
        dg = g_ch - bg_g
        db = b_ch - bg_b
        fg_dist = np.sqrt(dr * dr + dg * dg + db * db)

        pd = self._pad1
        pd[1:25, 1:25] = fg_dist
        pd[0, 1:25] = fg_dist[0]
        pd[25, 1:25] = fg_dist[23]
        pd[:, 0] = pd[:, 1]
        pd[:, 25] = pd[:, 24]
        fg_box = (
            pd[:-2, :-2] + pd[:-2, 1:-1] + pd[:-2, 2:]
            + pd[1:-1, :-2] + pd[1:-1, 1:-1] + pd[1:-1, 2:]
            + pd[2:, :-2] + pd[2:, 1:-1] + pd[2:, 2:]
        ) * np.float32(1.0 / 9.0)
        fg_mask = (fg_dist > np.float32(0.13)) | ((fg_dist > np.float32(0.09)) & (fg_box > np.float32(0.105)))
        fg_count_i = int(np.count_nonzero(fg_mask))
        if fg_count_i < 4:
            fg_mask = fg_dist > np.percentile(fg_dist, 75)
            fg_count_i = int(np.count_nonzero(fg_mask))
        if fg_count_i < 4:
            fg_mask = self._ones24
            fg_count_i = 576
        fg_count = float(fg_count_i)
        inv_fg = 1.0 / fg_count
        fg_pixels = img[fg_mask]
        fg_lum = lum[fg_mask]

        ys, xs = np.nonzero(fg_mask)
        y0, y1 = int(ys[0]), int(ys[-1])
        x0, x1 = int(xs.min()), int(xs.max())
        h_span = float(y1 - y0 + 1)
        w_span = float(x1 - x0 + 1)

        # 1. [0:24] Object-centered 5-zone RGB + 5-zone & 4-corner silhouette occupancies
        h3 = max(1, int(round(h_span / 3.0)))
        w3 = max(1, int(round(w_span / 3.0)))
        h4 = max(1, int(round(h_span * 0.25)))
        w4 = max(1, int(round(w_span * 0.25)))
        yh1 = y0 + h3
        yh2 = min(y1, max(yh1 + 1, y1 + 1 - h3))
        xh1 = x0 + w3
        xh2 = min(x1, max(xh1 + 1, x1 + 1 - w3))
        yc0 = y0 + h4
        yc1 = min(y1 + 1, y1 + 1 - h4)
        xc0 = x0 + w4
        xc1 = min(x1 + 1, x1 + 1 - w4)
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
        top_rgb = fg_pixels
        bot_rgb = fg_pixels
        for zi, (zy0, zy1, zx0, zx1) in enumerate(zones):
            sub_fg = fg_mask[zy0:zy1, zx0:zx1]
            sz = sub_fg.size
            if sz > 0:
                cnt_z = int(np.count_nonzero(sub_fg))
                occ = cnt_z / sz
                feats[15 + zi] = occ * 0.85
                if cnt_z > 0:
                    zpix = img[zy0:zy1, zx0:zx1][sub_fg]
                    if zi == 1:
                        top_rgb = zpix
                    elif zi == 2:
                        bot_rgb = zpix
                    scale_z = (0.25 + 0.75 * occ) * 0.58 / cnt_z
                    feats[zi * 3 : zi * 3 + 3] = zpix.sum(axis=0) * scale_z

        corners = (
            (y0, yh1, x0, xh1),
            (y0, yh1, xh2, x1 + 1),
            (yh2, y1 + 1, x0, xh1),
            (yh2, y1 + 1, xh2, x1 + 1),
        )
        for ci, (cy0, cy1, cx0, cx1) in enumerate(corners):
            sub = fg_mask[cy0:cy1, cx0:cx1]
            sz = sub.size
            feats[20 + ci] = (int(np.count_nonzero(sub)) / sz if sz > 0 else 0.0) * 0.90

        # 2. [24:40] Contrast-normalized V1 Gabor oriented edges (Upper, Lower, Interior, Global)
        mean_fg_lum = float(fg_lum.sum()) * inv_fg
        lum_norm = (lum - np.float32(lum.min())) * np.float32(1.0 / max(0.20, mean_fg_lum))
        p5 = self._pad5
        p5[2:26, 2:26] = lum_norm
        p5[0, 2:26] = lum_norm[0]
        p5[1, 2:26] = lum_norm[0]
        p5[26, 2:26] = lum_norm[23]
        p5[27, 2:26] = lum_norm[23]
        p5[:, 0] = p5[:, 2]
        p5[:, 1] = p5[:, 2]
        p5[:, 26] = p5[:, 25]
        p5[:, 27] = p5[:, 25]
        gabor_all = np.abs(sliding_window_view(p5, (5, 5)).reshape(576, 25) @ self._gabor_mat).reshape(24, 24, 4)

        pf = self._pad_bool
        pf[1:25, 1:25] = fg_mask
        interior = (
            pf[:-2, :-2] & pf[:-2, 1:-1] & pf[:-2, 2:]
            & pf[1:-1, :-2] & pf[1:-1, 1:-1] & pf[1:-1, 2:]
            & pf[2:, :-2] & pf[2:, 1:-1] & pf[2:, 2:]
        )
        if int(np.count_nonzero(interior)) < 4:
            interior = fg_mask
        ymid = (y0 + y1 + 1) // 2
        g_up = gabor_all[y0:max(y0 + 1, ymid), x0:x1 + 1]
        g_lo = gabor_all[min(y1, ymid):y1 + 1, x0:x1 + 1]
        g_int = gabor_all[interior]
        g_box = gabor_all[y0:y1 + 1, x0:x1 + 1]
        feats[24:28] = np.clip(g_up.sum(axis=(0, 1)) * (1.35 / (g_up.shape[0] * g_up.shape[1])), 0.0, 1.0)
        feats[28:32] = np.clip(g_lo.sum(axis=(0, 1)) * (1.35 / (g_lo.shape[0] * g_lo.shape[1])), 0.0, 1.0)
        feats[32:36] = np.clip(g_int.sum(axis=0) * (2.0 / g_int.shape[0]), 0.0, 1.0)
        g_totals = g_box.sum(axis=(0, 1)) * (1.0 / (g_box.shape[0] * g_box.shape[1]))
        feats[36:40] = np.clip((g_totals * (1.0 / (float(g_totals.sum()) + 1e-6)) - 0.15) * 4.0, 0.0, 1.0)

        # 3. [40:64] V2/V4 Population-coded Topology, Shape Geometry, Size, Texture & Core-vs-Rim
        holes = binary_fill_holes(fg_mask) & (~fg_mask)
        hole_ratio = _clip01(float(np.count_nonzero(holes)) * inv_fg * 5.0)

        row_l = np.maximum.accumulate(fg_mask, axis=1)
        row_r = np.maximum.accumulate(fg_mask[:, ::-1], axis=1)[:, ::-1]
        col_t = np.maximum.accumulate(fg_mask, axis=0)
        col_b = np.maximum.accumulate(fg_mask[::-1, :], axis=0)[::-1, :]
        ortho_hull = (row_l & row_r) | (col_t & col_b)
        hull_cnt = int(np.count_nonzero(ortho_hull))
        concavity = _clip01(float(np.count_nonzero(ortho_hull & (~fg_mask))) / max(1.0, float(hull_cnt)) * 2.8)

        feats[40] = math.exp(-(concavity * concavity) / (2.0 * 0.22 * 0.22)) * (1.0 - hole_ratio)
        feats[41] = _clip01(concavity * (1.0 - 0.35 * hole_ratio))
        feats[42] = hole_ratio

        ys_f = ys.astype(np.float32)
        xs_f = xs.astype(np.float32)
        ys_mean = float(ys_f.sum()) * inv_fg
        xs_mean = float(xs_f.sum()) * inv_fg
        yc_a = ys_f - np.float32(ys_mean)
        xc_a = xs_f - np.float32(xs_mean)
        cxx = float(np.dot(xc_a, xc_a)) * inv_fg + 1e-4
        cyy = float(np.dot(yc_a, yc_a)) * inv_fg + 1e-4
        cxy = float(np.dot(xc_a, yc_a)) * inv_fg
        tr = cxx + cyy
        det = cxx * cyy - cxy * cxy
        disc = math.sqrt(max(0.0, tr * tr * 0.25 - det))
        l1 = max(1e-4, 0.5 * tr + disc)
        l2 = max(1e-4, 0.5 * tr - disc)
        ecc = _clip01(1.0 - math.sqrt(l2 / l1))

        ar_norm = _clip01((math.log2(h_span / max(1.0, w_span)) + 1.0) * 0.5)
        feats[43:46] = np.exp(((ar_norm - self._ar_centers) ** 2) * self._inv2_ar)
        feats[46:49] = np.exp(((ecc - self._ecc_centers) ** 2) * self._inv2_ecc)

        row_widths = fg_mask[y0:y1 + 1].sum(axis=1)
        wide_rows = np.nonzero(row_widths >= 0.85 * (float(row_widths.max()) + 1e-4))[0]
        y_widest_norm = (float(wide_rows.sum()) / len(wide_rows)) / max(1.0, h_span - 1.0)
        feats[49:52] = np.exp(((y_widest_norm - self._taper_centers) ** 2) * self._inv2_taper)

        area_norm = _clip01((fg_count - 45.0) / 175.0)
        feats[52:55] = np.exp(((area_norm - self._area_centers) ** 2) * self._inv2_area)

        p1 = self._pad1
        p1[1:25, 1:25] = lum_norm
        p1[0, 1:25] = lum_norm[0]
        p1[25, 1:25] = lum_norm[23]
        p1[:, 0] = p1[:, 1]
        p1[:, 25] = p1[:, 24]
        lap = np.abs(np.float32(4.0) * lum_norm - p1[:-2, 1:-1] - p1[2:, 1:-1] - p1[1:-1, :-2] - p1[1:-1, 2:])
        lap_int = lap[interior]
        tex_norm = _clip01((float(lap_int.sum()) / lap_int.size) * 1.15)
        feats[55:58] = np.exp(((tex_norm - self._tex_centers) ** 2) * self._inv2_tex)

        _, n_comp = label(fg_mask, structure=self._struct3)
        com_low = _clip01((ys_mean - 11.8) / 4.2)
        multi_comp = _clip01((n_comp - 1) / 3.5)
        feats[58] = _clip01((fg_count / max(1.0, h_span * w_span) - 0.35) / 0.65)
        feats[59] = com_low
        feats[60] = multi_comp

        inv_hw = np.float32(1.0 / max(1.0, 0.5 * w_span))
        inv_hh = np.float32(1.0 / max(1.0, 0.5 * h_span))
        rx = xc_a * inv_hw
        ry = yc_a * inv_hh
        r_sq = rx * rx + ry * ry
        core_sel = r_sq < np.float32(0.45 * 0.45)
        ring_sel = (r_sq >= np.float32(0.60 * 0.60)) & (r_sq <= np.float32(0.88 * 0.88))
        c_cnt = int(np.count_nonzero(core_sel))
        r_cnt = int(np.count_nonzero(ring_sel))
        core_lum = float(fg_lum[core_sel].sum()) / c_cnt if c_cnt > 0 else mean_fg_lum
        ring_lum = float(fg_lum[ring_sel].sum()) / r_cnt if r_cnt > 0 else mean_fg_lum

        r_fg = fg_pixels[:, 0]
        g_fg = fg_pixels[:, 1]
        b_fg = fg_pixels[:, 2]
        cmax_fg = np.maximum(np.maximum(r_fg, g_fg), b_fg)
        cmin_fg = np.minimum(np.minimum(r_fg, g_fg), b_fg)
        delta = cmax_fg - cmin_fg
        sat_fg = np.where(cmax_fg > 1e-4, delta / np.maximum(cmax_fg, 1e-4), 0.0).astype(np.float32)
        feats[61] = _clip01((core_lum - ring_lum) * 3.0)
        feats[62] = _clip01((ring_lum - core_lum) * 3.5)
        feats[63] = _clip01(int(np.count_nonzero((fg_lum > mean_fg_lum + 0.15) & (cmax_fg > 0.78))) * inv_fg * 3.0)

        # 4. [64:74] Chromatic zone detectors, LGN color-opponents & luminance statistics
        tr_r, tr_g, tr_b = top_rgb[:, 0], top_rgb[:, 1], top_rgb[:, 2]
        br_r, br_g, br_b = bot_rgb[:, 0], bot_rgb[:, 1], bot_rgb[:, 2]
        feats[64] = _clip01(float(np.maximum(0.0, tr_g - np.maximum(tr_r, tr_b)).sum()) / len(top_rgb) * 2.5)
        feats[65] = _clip01(float(np.maximum(0.0, br_g - np.maximum(br_r, br_b)).sum()) / len(bot_rgb) * 2.5)
        top_min = np.minimum(np.minimum(tr_r, tr_g), tr_b)
        top_max = np.maximum(np.maximum(tr_r, tr_g), tr_b)
        feats[66] = _clip01(int(np.count_nonzero((top_min > 0.55) & ((top_max - top_min) < 0.20))) / len(top_rgb) * 1.4)

        mr = float(r_fg.sum()) * inv_fg
        mg = float(g_fg.sum()) * inv_fg
        mb = float(b_fg.sum()) * inv_fg
        yb = 0.5 * (mr + mg) - mb
        feats[67] = _clip01((mr - mg) * 1.5)
        feats[68] = _clip01((mg - mr) * 1.5)
        feats[69] = _clip01(yb * 1.3)
        feats[70] = _clip01(-yb * 1.3)
        feats[71] = _clip01(int(np.count_nonzero(fg_lum < 0.34)) * inv_fg * 1.4)
        feats[72] = _clip01(int(np.count_nonzero((cmin_fg > 0.65) & (sat_fg < 0.24))) * inv_fg * 1.4)
        lum_diff = fg_lum - np.float32(mean_fg_lum)
        feats[73] = _clip01(math.sqrt(float(np.dot(lum_diff, lum_diff)) * inv_fg) * 3.2)

        # 5. [74:96] Fine 12-Hue + 5-Value + 5-Saturation population tuning curves
        hue = np.zeros_like(cmax_fg)
        nz = delta > 1e-4
        r_max = nz & (cmax_fg == r_fg)
        g_max = nz & (cmax_fg == g_fg)
        b_max = nz & (cmax_fg == b_fg)
        hue[r_max] = ((g_fg[r_max] - b_fg[r_max]) / delta[r_max]) % 6.0
        hue[g_max] = ((b_fg[g_max] - r_fg[g_max]) / delta[g_max]) + 2.0
        hue[b_max] = ((r_fg[b_max] - g_fg[b_max]) / delta[b_max]) + 4.0
        hue = (hue * np.float32(1.0 / 6.0)) % np.float32(1.0)

        d = np.abs(hue[:, None] - self._hue_centers[None, :])
        d = np.minimum(d, np.float32(1.0) - d)
        feats[74:86] = np.clip((np.exp((d * d) * self._inv2_hue) * sat_fg[:, None]).sum(axis=0) * (2.2 * inv_fg), 0.0, 1.0)
        dv = cmax_fg[:, None] - self._val_centers[None, :]
        feats[86:91] = np.clip(np.exp((dv * dv) * self._inv2_val).sum(axis=0) * (1.25 * inv_fg), 0.0, 1.0)
        ds = sat_fg[:, None] - self._sat_centers[None, :]
        feats[91:96] = np.clip(np.exp((ds * ds) * self._inv2_sat).sum(axis=0) * (1.25 * inv_fg), 0.0, 1.0)

        # 6. Biological retinal divisive contrast gain control (Shapley & Enroth-Cugell)
        l2 = math.sqrt(float(np.dot(feats, feats)))
        if l2 > 1e-4:
            feats *= np.float32(4.0 / l2)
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
        self._inv2_sigma2 = np.float32(-1.0 / (2.0 * sigma * sigma))
        self.n_receptors = n_dims * bins_per_dim

    def encode(self, values: np.ndarray) -> np.ndarray:
        vals = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
        assert vals.shape == (self.n_dims,), f"Expected ({self.n_dims},), got {vals.shape}"
        diff = vals[:, None] - self.centers[None, :]
        return np.exp((diff * diff) * self._inv2_sigma2).reshape(-1)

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
    if active_idx.size == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )

    a_act = act[active_idx].astype(np.float64)
    li_base = active_idx.astype(np.float64) * 0.0371 + neuron_offset * 0.0113
    n_base = (neuron_offset + active_idx).astype(np.int32)
    rank_base = (1.0 - a_act) * latency_span

    t_parts: List[np.ndarray] = []
    n_parts: List[np.ndarray] = []
    for volley in range(n_volleys):
        base_t = t_start + volley * volley_period
        if volley == 0:
            rd = rank_base
            mo = (li_base + volley * 0.019) % 0.41
            nv = n_base
        else:
            v_thresh = min(0.85, threshold + 0.12 * volley)
            keep = a_act >= v_thresh
            if not keep.any():
                continue
            rd = rank_base[keep]
            mo = (li_base[keep] + volley * 0.019) % 0.41
            nv = n_base[keep]
        if rng is not None:
            noise = rng.uniform(-jitter_ms, jitter_ms, size=nv.shape[0])
            t_parts.append(np.maximum(0.05, base_t + rd + mo + noise))
        else:
            t_parts.append(np.maximum(0.05, base_t + rd + mo))
        n_parts.append(nv)

    if not t_parts:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )

    if len(t_parts) == 1:
        times_arr = t_parts[0]
        neurons_arr = n_parts[0]
    else:
        times_arr = np.concatenate(t_parts)
        neurons_arr = np.concatenate(n_parts)

    order = np.argsort(times_arr, kind="stable")
    currents_arr = np.full(times_arr.shape[0], spike_current, dtype=np.float32)
    return times_arr[order], neurons_arr[order], currents_arr
