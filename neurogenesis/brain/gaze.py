"""
Finding the object in a busy picture and turning the eyes to it.

A picture falls apart into patches of like colour, and one or two neighbouring colours make a
candidate object ("proto-object", Rensink 2000). Which candidate is worth looking at is told
either by movement, as for young babies (what moves together belongs together, Kellman & Spelke
1983), or, in a still picture, by familiarity: the eyes settle where something looks like an
object whose name was learned. The chosen one is then seen centred, upright and at a fixed
size on a plain ground, in the 24x24 pixels at the centre of gaze.

These steps are computed directly on the picture, not by spiking neurons, and nothing in this
file is learned. What the brain has learned enters as familiarity, and as what objects are
like in general: `describe` lists the cues, and the brain counts in films which of them go
with things that move (`NeuroGenesisBrain.look`).
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, label, map_coordinates, uniform_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

FOVEA = 24
EDGE = 0.13             # colour difference from a plain ground that counts as standing out
FINE_EDGE = 0.08        # colour step between neighbouring pixels that separates two patches
SAME_COLOR = 0.18       # patches closer than this in colour may belong to one object
SMALLEST, LARGEST = 20, 750   # pixels an object may cover
UNSURE = 0.01           # mismatch that a shift of one pixel must save to be believed
STILL_THE_SAME = 0.5     # overlap from which a patch in another frame is taken for the same thing
GROUND = 0.08           # brightness of the plain ground around what is looked at


def shrink(picture: np.ndarray) -> np.ndarray:
    """The whole picture at the resolution of the centre of gaze, without looking for anything."""
    n = picture.shape[0] // FOVEA
    if picture.shape != (n * FOVEA, n * FOVEA, 3):
        raise ValueError(f"expected a square colour picture whose side is a multiple of {FOVEA}, got {picture.shape}")
    return picture.reshape(FOVEA, n, FOVEA, n, 3).mean(axis=(1, 3)).astype(np.float32)


# -- Candidate objects --------------------------------------------------------


def _patches(picture: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Label connected pixels of like colour; also returns each patch's mean colour."""
    index = np.arange(picture[..., 0].size).reshape(picture.shape[:2])
    across = np.linalg.norm(np.diff(picture, axis=1), axis=-1) < FINE_EDGE
    down = np.linalg.norm(np.diff(picture, axis=0), axis=-1) < FINE_EDGE
    a = np.r_[index[:, :-1][across], index[:-1][down]]
    b = np.r_[index[:, 1:][across], index[1:][down]]
    _, labels = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (index.size,) * 2), directed=False)
    size = np.bincount(labels)
    color = np.stack([np.bincount(labels, picture[..., c].ravel()) for c in range(3)], axis=1) / size[:, None]
    labels = labels.reshape(index.shape)
    large = size >= 6
    for _ in range(4):  # specks join the neighbour most like them
        speck = ~large[labels]
        if not speck.any():
            break
        nearest, joined = np.full(index.shape, np.inf), labels.copy()
        for step in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            beside = np.roll(labels, step, axis=(0, 1))
            gap = np.where(large[beside], ((picture - color[beside]) ** 2).sum(axis=-1), np.inf)
            closer = gap < nearest
            nearest = np.where(closer, gap, nearest)
            joined = np.where(closer & speck, beside, joined)
        labels = joined
    kept, labels = np.unique(labels, return_inverse=True)
    return labels.reshape(index.shape), color[kept]


def candidates(picture: np.ndarray) -> np.ndarray:
    """Masks of everything in the picture that could be one object of one or two colours."""
    labels, color = _patches(picture)
    n = len(color)
    alike = np.linalg.norm(color[:, None] - color[None], axis=-1) < SAME_COLOR
    touching = np.zeros((n, n), dtype=bool)
    touching[labels[:, 1:], labels[:, :-1]] = True
    touching[labels[1:], labels[:-1]] = True
    touching |= touching.T
    size = np.bincount(labels.ravel(), minlength=n).tolist()

    # Sets of patches are whole numbers here, one bit per patch, which is much faster than arrays
    def as_sets(table: np.ndarray) -> List[int]:
        return [int.from_bytes(row.tobytes(), "little") for row in np.packbits(table, axis=1, bitorder="little")]

    def members(group: int) -> List[int]:
        return [i for i in range(n) if group >> i & 1]

    beside, similar = as_sets(touching), as_sets(alike)
    seen, groups = set(), []
    for a in range(n):
        for b in (a, *(x for x in members(beside[a]) if x > a)):
            colored, pair = similar[a] | similar[b], 1 << a | 1 << b
            group = edge = pair
            while edge:  # spread to touching patches of either colour
                lowest = edge & -edge
                new = beside[lowest.bit_length() - 1] & colored & ~group
                group, edge = group | new, (edge ^ lowest) | new
            for g in (group, pair):
                if g not in seen:
                    seen.add(g)
                    parts = members(g)
                    if SMALLEST <= sum(size[i] for i in parts) <= LARGEST:
                        groups.append(parts)
    chosen = np.zeros((len(groups), n), dtype=bool)
    for row, parts in zip(chosen, groups):
        row[parts] = True
    return chosen[:, labels]


def on_bare_ground(picture: np.ndarray) -> Optional[np.ndarray]:
    """
    Mask of what stands on a plain ground, whatever its colours, or None if the ground is not
    plain or nothing stands on it. Blurring first keeps grain from being taken for things.
    """
    smooth = gaussian_filter(picture, (0.8, 0.8, 0))
    rim = np.concatenate([smooth[0], smooth[-1], smooth[:, 0], smooth[:, -1]])
    ground = np.median(rim, axis=0)
    if np.mean(np.linalg.norm(rim - ground, axis=1) < EDGE) < 0.7:
        return None
    mask = np.linalg.norm(smooth - ground, axis=-1) > EDGE
    parts, n = label(mask, np.ones((3, 3)))
    size = np.bincount(parts.ravel())
    size[0] = 0
    mask = (size >= 5)[parts]
    return mask if mask.sum() >= SMALLEST else None


def looked_at(picture: np.ndarray) -> bool:
    """Whether this is already what the centre of gaze sees: only there are the corners all of the same exact ground."""
    ends = np.r_[0:3, -3:0]
    return bool((picture[np.ix_(ends, ends)] == np.float32(GROUND)).all())


# -- Movement -------------------------------------------------------------------


def steady(film: np.ndarray) -> np.ndarray:
    """
    Undo the trembling of the eye: shift each frame to match the middle one. Only what most of
    the picture agrees on counts. On a bare ground nothing but the object itself could tell,
    and following it would make it seem to stand still.
    """
    reach, edge, n = 2, 3, film.shape[1]
    middle = film[len(film) // 2][edge:-edge:2, edge:-edge:2]
    out = []
    for frame in film:
        def mismatch(shift: Tuple[int, int]) -> float:
            dy, dx = shift
            moved = frame[edge - dy:n - edge - dy:2, edge - dx:n - edge - dx:2]
            return float(np.minimum(np.abs(moved - middle).sum(axis=-1), 0.3).mean()) + UNSURE * (abs(dy) + abs(dx))
        shifts = [(dy, dx) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)]
        out.append(np.roll(frame, min(shifts, key=mismatch), axis=(0, 1)))
    return np.array(out)


def _mismatch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return uniform_filter(((a - b) ** 2).sum(axis=-1), 3)


def _sample(picture: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    top = picture.shape[0] - 1.001
    x, y = np.clip(x, 0, top), np.clip(y, 0, top)
    i, j = x.astype(int), y.astype(int)
    a, b = (x - i)[..., None], (y - j)[..., None]
    return ((picture[j, i] * (1 - a) + picture[j, i + 1] * a) * (1 - b)
            + (picture[j + 1, i] * (1 - a) + picture[j + 1, i + 1] * a) * b)


class Motion(NamedTuple):
    """How something moves: drift, turning and growth per frame, around a point in the middle frame."""

    vx: float
    vy: float
    turn: float
    growth: float
    about: Tuple[float, float]

    def carry(self, x: np.ndarray, y: np.ndarray, t: int) -> Tuple[np.ndarray, np.ndarray]:
        """Where points of the middle frame are `t` frames later."""
        c, s, k = np.cos(self.turn * t), np.sin(self.turn * t), 1.0 + self.growth * t
        dx, dy = x - self.about[0], y - self.about[1]
        return self.about[0] + self.vx * t + k * (dx * c + dy * s), self.about[1] + self.vy * t + k * (dy * c - dx * s)

    def back(self, x: np.ndarray, y: np.ndarray, t: int) -> Tuple[np.ndarray, np.ndarray]:
        """Where points `t` frames later were in the middle frame."""
        c, s, k = np.cos(self.turn * t), np.sin(self.turn * t), 1.0 + self.growth * t
        dx, dy = (x - self.about[0] - self.vx * t) / k, (y - self.about[1] - self.vy * t) / k
        return self.about[0] + dx * c - dy * s, self.about[1] + dy * c + dx * s


def movement(film: np.ndarray) -> Tuple[np.ndarray, Motion]:
    """
    How the main moving thing in a steadied film moves, and for each pixel of the middle frame
    how much better it is explained by moving along (positive) than by standing still (negative),
    like motion detectors.
    """
    middle = len(film) // 2
    times = [t for t in range(-middle, len(film) - middle) if t != 0]
    film = np.array([gaussian_filter(f, (0.6, 0.6, 0)) for f in film])
    n = film.shape[1]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)

    def best_half(errors: List[np.ndarray]) -> np.ndarray:
        # A pixel can be hidden before or after, but seldom both
        return np.minimum(sum(e for e, t in zip(errors, times) if t < 0), sum(e for e, t in zip(errors, times) if t > 0))

    def evidence(vx, vy, turn, growth, about, every):
        part = (slice(None, None, every),) * 2
        now = film[middle][part]
        motion = Motion(vx, vy, turn, growth, about)
        still, moving = [], []
        for t in times:
            x, y = motion.carry(xx[part], yy[part], t)
            still.append(_mismatch(film[middle + t][part], now))
            moving.append(_mismatch(_sample(film[middle + t], x, y), now))
        out = best_half(still) - best_half(moving)
        rim = -(-3 // every)
        out[:rim] = out[-rim:] = 0.0
        out[:, :rim] = out[:, -rim:] = 0.0
        return out

    def explained(motion, about):
        return float(np.maximum(evidence(*motion, about, 2) - 0.02, 0.0).sum())

    centre = (n / 2 - 0.5,) * 2
    start = [(r * np.cos(a), r * np.sin(a), 0.0, 0.0) for a in np.arange(12) * np.pi / 6 for r in (1.0, 1.7)]
    best = max(start, key=lambda m: explained(m, centre))
    weight = np.maximum(evidence(*best, centre, 1) - 0.02, 0.0)
    if weight.sum() > 0:
        centre = (float((weight * xx).sum() / weight.sum()), float((weight * yy).sum() / weight.sum()))
    nudges = ((0, 0), (0.35, 0), (-0.35, 0), (0, 0.35), (0, -0.35))
    for turns, growths in (((-0.08, 0.0, 0.08), (0.0,)), ((-0.04, 0.0, 0.04), (0.0,)), ((0.0,), (-0.02, 0.0, 0.02))):
        vx, vy, turn, growth = best
        around = [(vx + a, vy + b, turn + w, growth + g) for a, b in nudges for w in turns for g in growths]
        best = max(around, key=lambda m: explained(m, centre))
    return evidence(*best, centre, 1), Motion(*best, centre)


def moving_together(evidence: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """How well each candidate covers what moves and leaves out what stands still."""
    votes = np.clip(np.sign(evidence) * np.maximum(np.abs(evidence) - 0.002, 0.0), -0.01, 0.01)
    return np.tensordot(masks.astype(np.float32), votes.astype(np.float32), axes=2)


def follow(film: np.ndarray, mask: np.ndarray, motion: Motion) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    The other frames of a steadied film, each with the mask of the candidate that best matches
    where `mask` has moved to. Frames in which nothing matches it well are left out.
    """
    middle, n = len(film) // 2, film.shape[1]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    found = []
    for i, picture in enumerate(film):
        if i == middle:
            continue
        x, y = (np.rint(a).astype(int) for a in motion.back(xx, yy, i - middle))
        inside = (x >= 0) & (x < n) & (y >= 0) & (y < n)
        moved = np.zeros_like(mask)
        moved[inside] = mask[y[inside], x[inside]]
        masks = candidates(picture)
        if len(masks) == 0:
            continue
        overlap = (masks & moved).sum(axis=(1, 2)) / (masks | moved).sum(axis=(1, 2))
        if overlap.max() >= STILL_THE_SAME:
            found.append((picture, masks[overlap.argmax()]))
    return found


# -- What a candidate is like, whatever object it is ------------------------------

# Each cue falls into one of ten ranges, bounded by these values. They split what is commonly
# seen in `SceneWorld` about evenly and say nothing about which ranges objects fall into.
CUES = {
    "size": (3.58, 4.0, 4.29, 4.53, 4.76, 4.98, 5.2, 5.46, 5.85),                     # log pixels
    "outline": (4.1, 4.81, 5.25, 5.59, 5.94, 6.33, 6.75, 7.26, 7.95),                 # length for its size
    "cut_off": (1e-6, 0.02, 0.04, 0.08, 0.13, 0.2, 0.26, 0.36, 0.46),                 # share at the picture's rim
    "fullness": (0.29, 0.37, 0.42, 0.46, 0.49, 0.53, 0.58, 0.63, 0.71),               # of its bounding box
    "elongation": (0.05, 0.1, 0.16, 0.23, 0.3, 0.39, 0.49, 0.64, 0.89),
    "edge_contrast": (0.43, 0.48, 0.52, 0.55, 0.58, 0.61, 0.64, 0.68, 0.73),
    "lit_from_left": (-0.03, -0.01, 0.0, 0.01, 0.02, 0.04, 0.07, 0.1, 0.14),          # shading across it
    "lit_from_above": (-0.02, -0.01, 0.0, 0.01, 0.02, 0.05, 0.08, 0.12, 0.17),
    "color_contrast": (0.06, 0.1, 0.13, 0.17, 0.2, 0.23, 0.27, 0.31, 0.37),           # between its own colours
}


def describe(picture: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """For each candidate, the range (0-9) that each of the `CUES` falls into."""
    across = np.linalg.norm(np.diff(picture, axis=1), axis=-1)
    down = np.linalg.norm(np.diff(picture, axis=0), axis=-1)
    out = np.empty((len(masks), len(CUES)), dtype=np.int64)
    for i, mask in enumerate(masks):
        ys, xs = np.nonzero(mask)
        n, scale = len(ys), np.sqrt(len(ys))
        side, top = mask[:, 1:] != mask[:, :-1], mask[1:] != mask[:-1]
        outline = max(int(side.sum() + top.sum()), 1)
        at_rim = mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum()
        height, width = np.ptp(ys) + 1, np.ptp(xs) + 1
        # Shading: how brightness changes across the candidate, apart from its two colours
        color = picture[ys, xs]
        around = color - color.mean(axis=0)
        main = np.linalg.eigh(around.T @ around)[1][:, -1]
        along = around @ main
        brightness = color.mean(axis=1)
        for part in ((along > 0, along <= 0) if along.std() > 0.06 else (slice(None),)):
            brightness[part] /= max(float(brightness[part].mean()), 0.05)
        place = np.stack([(xs - xs.mean()) / scale, (ys - ys.mean()) / scale])
        slope = np.linalg.solve(place @ place.T + 1e-6 * np.eye(2), place @ (brightness - 1.0))
        values = (
            np.log(n), outline / scale, at_rim / outline, n / (height * width),
            abs(np.log(height / width)), (across[side].sum() + down[top].sum()) / outline,
            -slope[0], -slope[1], along.std(),
        )
        out[i] = [np.searchsorted(edges, v) for edges, v in zip(CUES.values(), values)]
    return out


# -- Looking at one candidate ---------------------------------------------------


def look_at(picture: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """What the centre of gaze sees when it settles on `mask`: centred, upright, at a fixed size."""
    ys, xs = np.nonzero(mask)
    y, x = ys - ys.mean(), xs - xs.mean()
    # Upright: the long axis points up, with the brighter end on a fixed side
    angle = 0.5 * np.arctan2(2 * (x * y).mean(), (x * x).mean() - (y * y).mean())
    light = picture[ys, xs].mean(axis=1)
    if ((light - light.mean()) * (x * np.cos(angle) + y * np.sin(angle))).mean() < 0:
        angle += np.pi
    angle -= np.pi / 2
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    zoom = (np.hypot(ys - cy, xs - cx).max() + 0.5) / 10.5
    v, u = np.mgrid[0:FOVEA, 0:FOVEA] - (FOVEA - 1) / 2
    where = [cy + zoom * (u * np.sin(angle) + v * np.cos(angle)), cx + zoom * (u * np.cos(angle) - v * np.sin(angle))]
    blur = max(0.0, 0.35 * (zoom - 1.0))
    solid = mask.astype(np.float32)

    def through(channel: np.ndarray) -> np.ndarray:
        return map_coordinates(gaussian_filter(channel, blur) if blur else channel, where, order=1)

    seen = np.stack([through(picture[..., c] * solid) for c in range(3)], axis=-1)
    return np.clip(seen + (1.0 - through(solid))[..., None] * GROUND, 0.0, 1.0).astype(np.float32)
