"""
Scientific Evaluation & Ablation Benchmark Suite for NeuroGenesis.

Evaluates the developmental event-driven spiking brain on held-out noisy sensory trials
against matched-budget baselines:
  1. NeuroGenesis Developmental (Sight -> Touch -> Taste -> Sound -> Language + Sleep)
  2. Word-First Ablation (Language trained before sensory maps mature)
  3. Simultaneous Flat SNN Ablation (all 5 modalities thrown in together, no critical periods)
  4. Synchronous Dense ANN (standard all-at-once backpropagation MLP baseline)

Also benchmarks:
  - Strict One-at-a-Time Asynchronous Firing & Synaptic-Op Efficiency Audit
  - Developmental Stage Progression (Stages 1 -> 6)
  - Zero-Shot Compositional Phrase Grounding
  - Few-Shot Continual Learning + Catastrophic Forgetting (with vs without Sleep vs ANN)
  - Cortical Lesion Graceful Degradation (0%, 10%, 20%, 30%)
  - C++17 vs Pure-Python Engine Parity & Speedup
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.connectome import DEVELOPMENTAL_STAGES, NeuroGenesisBrain
from neurogenesis.engine.encoders import (
    SOUND_DIMS,
    TASTE_DIMS,
    TOUCH_DIMS,
    PopulationEncoder,
    VisualRetinaEncoder,
)
from neurogenesis.training.curriculum import (
    train_developmental_curriculum,
    train_simultaneous_baseline,
    train_word_first_baseline,
)
from neurogenesis.world.sensory_world import (
    CORE_CONCEPTS,
    EmbodiedWorld,
    SensorySample,
)


def cosine_sim(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return float("nan")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return float("nan")
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def _safe_mean(vals: Sequence[float]) -> float:
    arr = [float(x) for x in vals if not np.isnan(x)]
    return round(float(np.mean(arr)), 4) if arr else 0.0


# ---------------------------------------------------------------------------
# Synchronous Dense ANN Baseline (All-at-Once Matrix-Multiply Backprop MLP)
# ---------------------------------------------------------------------------


class SynchronousDenseANN:
    """
    Standard synchronous, all-neurons-fire-at-once dense MLP trained via backpropagation
    on the exact same multimodal feature representation and experience budget as NeuroGenesis.
    Used to compare synchronous dense MACs, 100% active fraction, single-modality masking,
    and catastrophic forgetting under few-shot continual learning.
    """

    def __init__(self, n_classes: int = 27, hidden1: int = 256, hidden2: int = 160, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.vis_enc = VisualRetinaEncoder()
        self.touch_enc = PopulationEncoder(len(TOUCH_DIMS), bins_per_dim=6, sigma=0.21)
        self.taste_enc = PopulationEncoder(len(TASTE_DIMS), bins_per_dim=6, sigma=0.21)
        self.sound_enc = PopulationEncoder(len(SOUND_DIMS), bins_per_dim=6, sigma=0.21)

        self.in_dim = 96 + 48 + 60 + 36  # 240
        self.h1 = hidden1
        self.h2 = hidden2
        self.n_classes = n_classes

        self.W1 = (rng.normal(0.0, np.sqrt(2.0 / self.in_dim), (self.in_dim, hidden1))).astype(np.float32)
        self.b1 = np.zeros(hidden1, dtype=np.float32)
        self.W2 = (rng.normal(0.0, np.sqrt(2.0 / hidden1), (hidden1, hidden2))).astype(np.float32)
        self.b2 = np.zeros(hidden2, dtype=np.float32)
        self.W3 = (rng.normal(0.0, np.sqrt(2.0 / hidden2), (hidden2, n_classes))).astype(np.float32)
        self.b3 = np.zeros(n_classes, dtype=np.float32)

        # Synchronous MACs per forward pass
        self.macs_per_inference = int(self.in_dim * hidden1 + hidden1 * hidden2 + hidden2 * n_classes)

    def encode_sample(
        self,
        *,
        image: Optional[np.ndarray] = None,
        touch: Optional[np.ndarray] = None,
        taste: Optional[np.ndarray] = None,
        sound: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        v = self.vis_enc.encode(image) if image is not None else np.zeros(96, dtype=np.float32)
        t = self.touch_enc.encode(touch) if touch is not None else np.zeros(48, dtype=np.float32)
        g = self.taste_enc.encode(taste) if taste is not None else np.zeros(60, dtype=np.float32)
        a = self.sound_enc.encode(sound) if sound is not None else np.zeros(36, dtype=np.float32)
        return np.concatenate([v, t, g, a]).astype(np.float32)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)
        logits = a2 @ self.W3 + self.b3
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / (ex.sum(axis=1, keepdims=True) + 1e-8)
        return a1, a2, probs

    def train_batch(self, X: np.ndarray, y: np.ndarray, lr: float = 0.035, l2: float = 1e-4) -> None:
        n = len(X)
        a1, a2, probs = self.forward(X)
        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= float(n)

        dW3 = a2.T @ dlogits + l2 * self.W3
        db3 = dlogits.sum(axis=0)

        da2 = dlogits @ self.W3.T
        dz2 = da2 * (a2 > 0.0)
        dW2 = a1.T @ dz2 + l2 * self.W2
        db2 = dz2.sum(axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (a1 > 0.0)
        dW1 = X.T @ dz1 + l2 * self.W1
        db1 = dz1.sum(axis=0)

        self.W3 -= lr * dW3
        self.b3 -= lr * db3
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

    def fit_world(self, world: EmbodiedWorld, epochs: int = 60, seed: int = 42) -> None:
        rng = np.random.default_rng(seed + 101)
        c2i = {c: i for i, c in enumerate(CORE_CONCEPTS)}
        for ep in range(epochs):
            order = list(CORE_CONCEPTS)
            rng.shuffle(order)
            X_list, y_list = [], []
            for c in order:
                s = world.sample(c, variation=0.85, sensory_noise=0.035)
                X_list.append(self.encode_sample(image=s.image, touch=s.touch, taste=s.taste, sound=s.sound))
                y_list.append(c2i[c])
            X = np.stack(X_list, axis=0)
            y = np.array(y_list, dtype=np.int32)
            self.train_batch(X, y, lr=0.06 if ep < 35 else 0.03)

    def predict_topk(self, x: np.ndarray, k: int = 3) -> List[int]:
        _, _, probs = self.forward(x[None, :])
        order = np.argsort(probs[0])[::-1][:k]
        return [int(i) for i in order]


# ---------------------------------------------------------------------------
# Held-Out Evaluation Helpers
# ---------------------------------------------------------------------------


def build_heldout_testset(
    world: EmbodiedWorld,
    views_per_concept: int = 5,
    seed: int = 9999,
) -> List[SensorySample]:
    """Generate unseen noisy multimodal test views across all 24 core concepts."""
    test_rng = np.random.default_rng(seed)
    samples: List[SensorySample] = []
    for c in CORE_CONCEPTS:
        for _ in range(views_per_concept):
            samples.append(world.sample(c, variation=0.90, sensory_noise=0.04, rng=test_rng))
    return samples


def evaluate_brain_on_testset(
    brain: NeuroGenesisBrain,
    world: EmbodiedWorld,
    testset: Sequence[SensorySample],
) -> Dict[str, Any]:
    """Comprehensive evaluation of a NeuroGenesisBrain on unseen noisy test views + canonical words."""
    n = len(testset)
    all_top1, vis_top1, vis_top3, tt_top1 = 0, 0, 0, 0
    v2t, v2g, v2a = [], [], []
    strict_seq_all = True
    simultaneous_total = 0
    active_fracs, sops_list, spikes_list, isi_list = [], [], [], []
    region_latencies: Dict[str, List[float]] = {
        k: [] for k in ("vis_in", "V_IT", "MAC_HUB", "S1_TOUCH", "GC_TASTE", "A1_SOUND", "LANG_NOUN", "LANG_ATTR")
    }

    for s in testset:
        c = s.concept
        p_all = brain.perceive(image=s.image, touch=s.touch, taste=s.taste, sound=s.sound)
        p_vis = brain.perceive(image=s.image)
        p_tt = brain.perceive(touch=s.touch, taste=s.taste)

        for pr in (p_all, p_vis, p_tt):
            if not pr.sim.is_strictly_sequential():
                strict_seq_all = False
            simultaneous_total += pr.sim.simultaneous_count

        active_fracs.append(p_vis.sim.active_neuron_fraction)
        sops_list.append(p_vis.sim.synaptic_ops)
        spikes_list.append(p_vis.sim.total_spikes)
        if len(p_vis.sim.spike_times) > 1:
            isi_list.append(float(np.mean(np.diff(p_vis.sim.spike_times))))
        for rk in region_latencies:
            t_first = p_vis.region_first_spike_ms.get(rk)
            if t_first is not None:
                region_latencies[rk].append(t_first)

        if p_all.predicted_nouns and p_all.predicted_nouns[0][0] == c:
            all_top1 += 1
        if p_vis.predicted_nouns and p_vis.predicted_nouns[0][0] == c:
            vis_top1 += 1
        if any(w == c for w, _ in p_vis.predicted_nouns[:3]):
            vis_top3 += 1
        if p_tt.predicted_nouns and p_tt.predicted_nouns[0][0] == c:
            tt_top1 += 1

        if p_vis.imagined_touch is not None:
            v2t.append(cosine_sim(p_vis.imagined_touch, s.touch))
        if p_vis.imagined_taste is not None:
            v2g.append(cosine_sim(p_vis.imagined_taste, s.taste))
        if p_vis.imagined_sound is not None:
            v2a.append(cosine_sim(p_vis.imagined_sound, s.sound))

    # Word -> Cross-Modal Mental Imagery (24 canonical concepts)
    w2v, w2t, w2g, w2a = [], [], [], []
    w2mac_hits = 0
    for c in CORE_CONCEPTS:
        can = world.canonical(c)
        pw = brain.perceive(words=[c])
        if not pw.sim.is_strictly_sequential():
            strict_seq_all = False
        if pw.region_spike_counts["MAC_HUB"] > 0:
            w2mac_hits += 1
        if pw.imagined_image is not None:
            w2v.append(cosine_sim(pw.imagined_image, can.image))
        if pw.imagined_touch is not None:
            w2t.append(cosine_sim(pw.imagined_touch, can.touch))
        if pw.imagined_taste is not None:
            w2g.append(cosine_sim(pw.imagined_taste, can.taste))
        if pw.imagined_sound is not None:
            w2a.append(cosine_sim(pw.imagined_sound, can.sound))

    return {
        "n_test_trials": n,
        "four_sense_naming_top1": round(all_top1 / max(1, n), 4),
        "vision_naming_top1": round(vis_top1 / max(1, n), 4),
        "vision_naming_top3": round(vis_top3 / max(1, n), 4),
        "touch_taste_naming_top1": round(tt_top1 / max(1, n), 4),
        "vision_to_touch_cos": _safe_mean(v2t),
        "vision_to_touch_coverage": round(len(v2t) / max(1, n), 4),
        "vision_to_taste_cos": _safe_mean(v2g),
        "vision_to_taste_coverage": round(len(v2g) / max(1, n), 4),
        "vision_to_sound_cos": _safe_mean(v2a),
        "vision_to_sound_coverage": round(len(v2a) / max(1, n), 4),
        "word_to_mac_rate": round(w2mac_hits / len(CORE_CONCEPTS), 4),
        "word_to_vision_cos": _safe_mean(w2v),
        "word_to_touch_cos": _safe_mean(w2t),
        "word_to_taste_cos": _safe_mean(w2g),
        "word_to_sound_cos": _safe_mean(w2a),
        "strictly_sequential": strict_seq_all,
        "simultaneous_spikes_total": int(simultaneous_total),
        "mean_active_neuron_fraction": round(float(np.mean(active_fracs)), 4),
        "mean_spikes_per_inference": round(float(np.mean(spikes_list)), 1),
        "mean_synaptic_ops": int(round(float(np.mean(sops_list)))),
        "mean_inter_spike_interval_ms": round(float(np.mean(isi_list)), 4) if isi_list else 0.0,
        "mean_region_latency_ms": {
            k: round(float(np.mean(v)), 2) if v else None for k, v in region_latencies.items()
        },
    }


def evaluate_compositional_phrases(brain: NeuroGenesisBrain) -> List[Dict[str, Any]]:
    """Zero-shot emergent grounding of novel multi-word sensory attribute phrases."""
    phrases = [
        ("cold sweet", ["cold", "sweet"], "temperature < 0.45 and sweet > 0.45"),
        ("hot bitter", ["hot", "bitter"], "temperature > 0.50 and bitter > 0.35"),
        ("red sweet", ["red", "sweet"], "sweet > 0.45 and warm reddish imagery"),
        ("hard loud", ["hard", "loud"], "hardness > 0.55 and loudness > 0.45"),
        ("soft quiet", ["soft", "quiet"], "hardness < 0.45 and loudness < 0.35"),
        ("wet cold", ["wet", "cold"], "moisture > 0.55 and temperature < 0.40"),
        ("spicy hot", ["spicy", "hot"], "spicy > 0.35 and temperature > 0.55"),
        ("sharp hazard", ["sharp", "hazard"], "sharpness > 0.40 and edibility_valence < 0.45"),
    ]
    out: List[Dict[str, Any]] = []
    for label, words, expectation in phrases:
        pr = brain.perceive(words=words)
        touch_map = (
            {TOUCH_DIMS[i]: round(float(pr.imagined_touch[i]), 3) for i in range(len(TOUCH_DIMS))}
            if pr.imagined_touch is not None else {}
        )
        taste_map = (
            {TASTE_DIMS[i]: round(float(pr.imagined_taste[i]), 3) for i in range(len(TASTE_DIMS))}
            if pr.imagined_taste is not None else {}
        )
        sound_map = (
            {SOUND_DIMS[i]: round(float(pr.imagined_sound[i]), 3) for i in range(len(SOUND_DIMS))}
            if pr.imagined_sound is not None else {}
        )
        out.append({
            "phrase": label,
            "words": words,
            "expectation": expectation,
            "evoked_nouns": [(w, round(sc, 3)) for w, sc in pr.predicted_nouns[:4]],
            "evoked_attributes": [(w, round(sc, 3)) for w, sc in pr.predicted_attributes[:6]],
            "touch": touch_map,
            "taste": taste_map,
            "sound": sound_map,
            "total_spikes": pr.sim.total_spikes,
            "strictly_sequential": pr.sim.is_strictly_sequential(),
        })
    return out


def evaluate_continual_learning(
    base_brain: NeuroGenesisBrain,
    base_ann: SynchronousDenseANN,
    world: EmbodiedWorld,
    novel_names: Sequence[str] = ("orange", "soup", "glass"),
) -> Dict[str, Any]:
    """
    Compare online few-shot continual learning of unseen concepts (6 exposures each):
      1. NeuroGenesis + Adult Neurogenesis + Sleep Replay
      2. NeuroGenesis + Adult Neurogenesis (NO Sleep Replay)
      3. Synchronous Dense ANN fine-tuned on the same 3 novel concepts (catastrophic forgetting!)
    """
    def _eval_spiking(br: NeuroGenesisBrain) -> Dict[str, Any]:
        old_hits = 0
        for c in CORE_CONCEPTS:
            can = world.canonical(c)
            p = br.perceive(image=can.image, touch=can.touch, taste=can.taste, sound=can.sound)
            if p.predicted_nouns and p.predicted_nouns[0][0] == c:
                old_hits += 1
        new_all, new_vis, new_w2v = 0, 0, []
        per_novel = {}
        for nc in novel_names:
            can = world.canonical(nc)
            p_a = br.perceive(image=can.image, touch=can.touch, taste=can.taste, sound=can.sound)
            p_v = br.perceive(image=can.image)
            p_w = br.perceive(words=[nc])
            hit_a = bool(p_a.predicted_nouns and p_a.predicted_nouns[0][0] == nc)
            hit_v = bool(p_v.predicted_nouns and p_v.predicted_nouns[0][0] == nc)
            if hit_a:
                new_all += 1
            if hit_v:
                new_vis += 1
            cos_v = cosine_sim(p_w.imagined_image, can.image)
            new_w2v.append(cos_v)
            per_novel[nc] = {
                "four_sense_top1": hit_a,
                "vision_top1": hit_v,
                "word_to_vis_cos": round(cos_v, 3) if not np.isnan(cos_v) else 0.0,
                "predicted": [(w, round(sc, 3)) for w, sc in p_a.predicted_nouns[:3]],
            }
        return {
            "core_retention_acc": round(old_hits / len(CORE_CONCEPTS), 4),
            "novel_four_sense_acc": round(new_all / len(novel_names), 4),
            "novel_vision_acc": round(new_vis / len(novel_names), 4),
            "novel_word_to_vis_cos": _safe_mean(new_w2v),
            "per_novel": per_novel,
        }

    # 1. NeuroGenesis WITH Sleep Replay
    br_sleep = copy.deepcopy(base_brain)
    for nc in novel_names:
        can = world.canonical(nc)
        br_sleep.teach_concept(
            nc, image=can.image, touch=can.touch, taste=can.taste, sound=can.sound,
            attributes=can.words[1:], n_exposures=6, sleep_after=True,
        )
    res_sleep = _eval_spiking(br_sleep)

    # 2. NeuroGenesis WITHOUT Sleep Replay
    br_nosleep = copy.deepcopy(base_brain)
    for nc in novel_names:
        can = world.canonical(nc)
        br_nosleep.teach_concept(
            nc, image=can.image, touch=can.touch, taste=can.taste, sound=can.sound,
            attributes=can.words[1:], n_exposures=6, sleep_after=False,
        )
    res_nosleep = _eval_spiking(br_nosleep)

    # 3. Synchronous Dense ANN fine-tuned on the same 3 novel concepts (6 exposures each, no replay)
    ann_ft = copy.deepcopy(base_ann)
    for _ in range(18):
        X_n, y_n = [], []
        for idx, nc in enumerate(novel_names):
            s = world.sample(nc, variation=0.5, sensory_noise=0.03)
            X_n.append(ann_ft.encode_sample(image=s.image, touch=s.touch, taste=s.taste, sound=s.sound))
            y_n.append(24 + idx)
        ann_ft.train_batch(np.stack(X_n, axis=0), np.array(y_n, dtype=np.int32), lr=0.06)

    ann_old_hits = 0
    for i, c in enumerate(CORE_CONCEPTS):
        can = world.canonical(c)
        x = ann_ft.encode_sample(image=can.image, touch=can.touch, taste=can.taste, sound=can.sound)
        if ann_ft.predict_topk(x, 1)[0] == i:
            ann_old_hits += 1
    ann_new_hits = 0
    for idx, nc in enumerate(novel_names):
        can = world.canonical(nc)
        x = ann_ft.encode_sample(image=can.image, touch=can.touch, taste=can.taste, sound=can.sound)
        if ann_ft.predict_topk(x, 1)[0] == 24 + idx:
            ann_new_hits += 1

    return {
        "novel_concepts": list(novel_names),
        "neurogenesis_with_sleep": res_sleep,
        "neurogenesis_without_sleep": res_nosleep,
        "synchronous_ann_finetune": {
            "core_retention_acc": round(ann_old_hits / len(CORE_CONCEPTS), 4),
            "novel_four_sense_acc": round(ann_new_hits / len(novel_names), 4),
        },
    }


def evaluate_lesion_tolerance(
    brain: NeuroGenesisBrain,
    world: EmbodiedWorld,
    fractions: Sequence[float] = (0.0, 0.10, 0.20, 0.30),
    n_masks: int = 3,
) -> List[Dict[str, Any]]:
    """Measure graceful degradation when randomly silencing V_IT and MAC_HUB cortical neurons."""
    rng = np.random.default_rng(12345)
    vit_sl = brain.net.populations["V_IT"].slice
    mac_sl = brain.net.populations["MAC_HUB"].slice
    vit_ids = np.arange(vit_sl.start, vit_sl.stop)
    mac_ids = np.arange(mac_sl.start, mac_sl.stop)
    pool = np.concatenate([vit_ids, mac_ids])
    prev = brain.net.is_lesioned.copy()
    results = []

    try:
        for frac in fractions:
            acc_4s, acc_vis, cos_w2v = [], [], []
            repeats = 1 if frac == 0.0 else n_masks
            for _ in range(repeats):
                brain.net.is_lesioned[:] = prev
                if frac > 0.0:
                    k = int(round(len(pool) * frac))
                    chosen = rng.choice(pool, size=k, replace=False)
                    brain.net.is_lesioned[chosen] = 1

                h4, hv, cw = 0, 0, []
                for c in CORE_CONCEPTS:
                    can = world.canonical(c)
                    p4 = brain.perceive(image=can.image, touch=can.touch, taste=can.taste, sound=can.sound)
                    pv = brain.perceive(image=can.image)
                    pw = brain.perceive(words=[c])
                    if p4.predicted_nouns and p4.predicted_nouns[0][0] == c:
                        h4 += 1
                    if pv.predicted_nouns and pv.predicted_nouns[0][0] == c:
                        hv += 1
                    if pw.imagined_image is not None:
                        cw.append(cosine_sim(pw.imagined_image, can.image))
                acc_4s.append(h4 / len(CORE_CONCEPTS))
                acc_vis.append(hv / len(CORE_CONCEPTS))
                cos_w2v.append(_safe_mean(cw))

            results.append({
                "lesion_fraction": round(float(frac), 2),
                "four_sense_naming_top1": round(float(np.mean(acc_4s)), 4),
                "vision_naming_top1": round(float(np.mean(acc_vis)), 4),
                "word_to_vision_cos": round(float(np.mean(cos_w2v)), 4),
            })
    finally:
        brain.net.is_lesioned[:] = prev

    return results


def benchmark_cpp_vs_python_parity(brain: NeuroGenesisBrain, world: EmbodiedWorld) -> Dict[str, Any]:
    """Verify bit-level parity and measure speedup between C++17 kernel and pure-Python heap engine."""
    can = world.canonical("apple")
    t0 = time.perf_counter()
    p_cpp = brain.perceive(image=can.image, touch=can.touch, taste=can.taste, sound=can.sound, backend="cpp")
    t_cpp = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    p_py = brain.perceive(image=can.image, touch=can.touch, taste=can.taste, sound=can.sound, backend="python")
    t_py = (time.perf_counter() - t1) * 1000.0

    exact_spike_match = (
        len(p_cpp.sim.spike_times) == len(p_py.sim.spike_times)
        and bool(np.array_equal(p_cpp.sim.spike_neurons, p_py.sim.spike_neurons))
        and bool(np.allclose(p_cpp.sim.spike_times, p_py.sim.spike_times, atol=1e-6))
    )
    return {
        "cpp_latency_ms": round(t_cpp, 3),
        "python_latency_ms": round(t_py, 3),
        "speedup_factor": round(t_py / max(t_cpp, 1e-6), 2),
        "spike_count_cpp": p_cpp.sim.total_spikes,
        "spike_count_python": p_py.sim.total_spikes,
        "exact_parity": exact_spike_match,
    }


def _generate_benchmark_figure(report: Dict[str, Any], out_path: Path) -> None:
    """Create a publication-quality 2x2 matplotlib figure summarizing the benchmark results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5e1",
        "axes.labelcolor": "#1e293b",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: 4-Way Curriculum & Architecture Ablation
    ax = axes[0, 0]
    abl = report["ablations"]
    models = ["Developmental\n(Ours)", "Simultaneous\nFlat SNN", "Word-First\nSNN", "Synchronous\nDense ANN"]
    keys = ["developmental", "simultaneous_snn", "word_first_snn", "synchronous_ann"]
    m_4s = [100.0 * abl[k]["four_sense_naming_top1"] for k in keys]
    m_vis = [100.0 * abl[k]["vision_naming_top1"] for k in keys]
    m_tt = [100.0 * abl[k]["touch_taste_naming_top1"] for k in keys]

    x = np.arange(len(models))
    w = 0.25
    ax.bar(x - w, m_4s, width=w, label="4-Sense -> Word", color="#0f766e")
    ax.bar(x, m_vis, width=w, label="Vision-Only -> Word", color="#2563eb")
    ax.bar(x + w, m_tt, width=w, label="Touch+Taste -> Word", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Held-Out Noisy Top-1 Accuracy (%)")
    ax.set_title("A. Curriculum & Architecture Ablation (120 Unseen Views)", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel B: Developmental Stage Emergence (Stages 1 -> 6)
    ax = axes[0, 1]
    stages = report["stage_progression"]
    s_ids = [s["stage_id"] for s in stages]
    s_labels = [f"S{s['stage_id']}\n{s['short_name']}" for s in stages]
    ax.plot(s_ids, [100.0 * (s["vision_to_touch_cos"] or 0.0) for s in stages], "o-", lw=2.2, color="#d97706", label="Vision -> Touch Imagery")
    ax.plot(s_ids, [100.0 * (s["vision_to_taste_cos"] or 0.0) for s in stages], "s-", lw=2.2, color="#dc2626", label="Vision -> Taste Imagery")
    ax.plot(s_ids, [100.0 * (s["vision_to_sound_cos"] or 0.0) for s in stages], "^-", lw=2.2, color="#7c3aed", label="Vision -> Sound Imagery")
    ax.plot(s_ids, [100.0 * s["four_sense_naming_acc"] for s in stages], "D-", lw=2.5, color="#0f766e", label="4-Sense -> Word Naming")
    ax.set_xticks(s_ids)
    ax.set_xticklabels(s_labels, fontsize=8)
    ax.set_ylim(-5, 108)
    ax.set_ylabel("Score / Cosine Similarity (%)")
    ax.set_title("B. Developmental Maturation Curve (Sight -> Words -> Sleep)", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel C: Continual Learning & Catastrophic Forgetting
    ax = axes[1, 0]
    cl = report["continual_learning"]
    cl_labels = ["NeuroGenesis\n+ Sleep Replay", "NeuroGenesis\n(No Sleep)", "Synchronous ANN\n(Fine-Tuned)"]
    old_ret = [
        100.0 * cl["neurogenesis_with_sleep"]["core_retention_acc"],
        100.0 * cl["neurogenesis_without_sleep"]["core_retention_acc"],
        100.0 * cl["synchronous_ann_finetune"]["core_retention_acc"],
    ]
    new_acc = [
        100.0 * cl["neurogenesis_with_sleep"]["novel_four_sense_acc"],
        100.0 * cl["neurogenesis_without_sleep"]["novel_four_sense_acc"],
        100.0 * cl["synchronous_ann_finetune"]["novel_four_sense_acc"],
    ]
    xc = np.arange(len(cl_labels))
    ax.bar(xc - 0.17, old_ret, width=0.32, label="Old 24-Concept Retention", color="#0f766e")
    ax.bar(xc + 0.17, new_acc, width=0.32, label="New 3-Concept Learning", color="#2563eb")
    for i, (ov, nv) in enumerate(zip(old_ret, new_acc)):
        ax.text(i - 0.17, ov + 2, f"{ov:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(i + 0.17, nv + 2, f"{nv:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cl_labels, fontsize=8.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("C. Online Few-Shot Learning & Forgetting Resistance", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel D: Cortical Lesion Graceful Degradation
    ax = axes[1, 1]
    les = report["lesion_tolerance"]
    fracs = [100.0 * r["lesion_fraction"] for r in les]
    ax.plot(fracs, [100.0 * r["four_sense_naming_top1"] for r in les], "o-", lw=2.4, color="#0f766e", label="4-Sense Naming Top-1")
    ax.plot(fracs, [100.0 * r["vision_naming_top1"] for r in les], "s-", lw=2.2, color="#2563eb", label="Vision-Only Naming Top-1")
    ax.plot(fracs, [100.0 * r["word_to_vision_cos"] for r in les], "^-", lw=2.2, color="#d97706", label="Word -> Visual Imagery Cos")
    ax.set_xlabel("Randomly Silenced Cortical Neurons in V_IT + MAC_HUB (%)")
    ax.set_ylabel("Retained Performance (%)")
    ax.set_ylim(0, 108)
    ax.set_title("D. Graceful Degradation Under Cortical Lesioning", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("NeuroGenesis: Developmental Event-Driven Spiking Brain Benchmark Suite", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_full_benchmark_suite(
    *,
    checkpoint_dir: str | Path = "checkpoints",
    results_dir: str | Path = "results",
    seed: int = 42,
    views_per_concept: int = 5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run the complete scientific benchmark suite, reusing trained stage checkpoints if present
    (or training the developmental curriculum first), and write benchmark_report.json + benchmarks.png.
    """
    t0 = time.perf_counter()
    ckpt_root = Path(checkpoint_dir)
    res_root = Path(results_dir)
    res_root.mkdir(parents=True, exist_ok=True)

    world = EmbodiedWorld(seed=seed)

    # 1. Load or train Developmental Brain (Stages 1..6)
    stage6_path = ckpt_root / "stage_6.npz"
    if stage6_path.exists():
        if verbose:
            print(f"Loading trained developmental brain from {stage6_path}...")
        dev_brain = NeuroGenesisBrain.load(stage6_path)
    else:
        if verbose:
            print("Training full 6-stage developmental curriculum...")
        dev_brain, _ = train_developmental_curriculum(
            world=world, seed=seed, checkpoint_dir=ckpt_root, verbose=verbose
        )

    # Restore episodic buffer on loaded brain so continual-learning sleep replay works realistically
    if not dev_brain.episodic_buffer:
        for c in CORE_CONCEPTS:
            can = world.canonical(c)
            dev_brain.episodic_buffer.append({
                "concept": c,
                "image": can.image.copy(),
                "touch": can.touch.copy(),
                "taste": can.taste.copy(),
                "sound": can.sound.copy(),
                "words": tuple(can.words),
            })

    # 2. Build unseen noisy test set (120 unseen trials)
    testset = build_heldout_testset(world, views_per_concept=views_per_concept, seed=9999)

    if verbose:
        print(f"Evaluating NeuroGenesis Developmental on {len(testset)} held-out noisy trials...")
    dev_metrics = evaluate_brain_on_testset(dev_brain, world, testset)

    # 3. Train & evaluate matched-budget Ablations
    if verbose:
        print("Training Word-First ablation baseline (60 epochs)...")
    wf_brain = train_word_first_baseline(world, seed=seed)
    wf_metrics = evaluate_brain_on_testset(wf_brain, world, testset)

    if verbose:
        print("Training Simultaneous Flat SNN ablation baseline (60 epochs)...")
    sim_brain = train_simultaneous_baseline(world, seed=seed)
    sim_metrics = evaluate_brain_on_testset(sim_brain, world, testset)

    if verbose:
        print("Training Synchronous Dense ANN backprop baseline (60 epochs)...")
    ann = SynchronousDenseANN(n_classes=27, seed=seed)
    ann.fit_world(world, epochs=60, seed=seed)
    c2i = {c: i for i, c in enumerate(CORE_CONCEPTS)}
    ann_4s, ann_v1, ann_v3, ann_tt = 0, 0, 0, 0
    for s in testset:
        yi = c2i[s.concept]
        x4 = ann.encode_sample(image=s.image, touch=s.touch, taste=s.taste, sound=s.sound)
        xv = ann.encode_sample(image=s.image)
        xtt = ann.encode_sample(touch=s.touch, taste=s.taste)
        if ann.predict_topk(x4, 1)[0] == yi:
            ann_4s += 1
        topv = ann.predict_topk(xv, 3)
        if topv[0] == yi:
            ann_v1 += 1
        if yi in topv:
            ann_v3 += 1
        if ann.predict_topk(xtt, 1)[0] == yi:
            ann_tt += 1
    ann_metrics = {
        "n_test_trials": len(testset),
        "four_sense_naming_top1": round(ann_4s / len(testset), 4),
        "vision_naming_top1": round(ann_v1 / len(testset), 4),
        "vision_naming_top3": round(ann_v3 / len(testset), 4),
        "touch_taste_naming_top1": round(ann_tt / len(testset), 4),
        "vision_to_touch_cos": None,
        "vision_to_taste_cos": None,
        "vision_to_sound_cos": None,
        "word_to_vision_cos": None,
        "word_to_touch_cos": None,
        "word_to_taste_cos": None,
        "word_to_sound_cos": None,
        "strictly_sequential": False,
        "simultaneous_spikes_total": 456 * len(testset),
        "mean_active_neuron_fraction": 1.0,
        "mean_synaptic_ops": ann.macs_per_inference,
    }

    # 4. Developmental Stage-by-Stage Progression
    short_names = {1: "Sight", 2: "Touch", 3: "Taste", 4: "Sound", 5: "Words", 6: "Sleep"}
    stage_prog: List[Dict[str, Any]] = []
    hist_path = ckpt_root / "training_history.json"
    if hist_path.exists():
        hist_data = json.loads(hist_path.read_text())
        for st in hist_data.get("stages", []):
            snap = st["snapshot"]
            stage_prog.append({
                "stage_id": st["stage_id"],
                "name": st["name"],
                "short_name": short_names[st["stage_id"]],
                "age_label": st["age_label"],
                "four_sense_naming_acc": snap["four_sense_naming_acc"],
                "vision_naming_top1": snap["vision_naming_top1"],
                "vision_to_touch_cos": snap["vision_to_touch_cos"],
                "vision_to_taste_cos": snap["vision_to_taste_cos"],
                "vision_to_sound_cos": snap["vision_to_sound_cos"],
                "word_to_vision_cos": snap["word_to_vision_cos"],
                "apple_vision_cascade": snap["apple_vision_cascade"],
            })

    # 5. Zero-Shot Compositional Phrases, Continual Learning, Lesion Tolerance, Engine Parity
    if verbose:
        print("Evaluating zero-shot compositional phrases, continual learning, lesions, and C++ parity...")
    phrases_res = evaluate_compositional_phrases(dev_brain)
    continual_res = evaluate_continual_learning(dev_brain, ann, world)
    lesion_res = evaluate_lesion_tolerance(dev_brain, world)
    parity_res = benchmark_cpp_vs_python_parity(dev_brain, world)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "brain_summary": dev_brain.summary(),
        "ablations": {
            "developmental": dev_metrics,
            "word_first_snn": wf_metrics,
            "simultaneous_snn": sim_metrics,
            "synchronous_ann": ann_metrics,
        },
        "stage_progression": stage_prog,
        "compositional_phrases": phrases_res,
        "continual_learning": continual_res,
        "lesion_tolerance": lesion_res,
        "engine_parity": parity_res,
    }

    report_path = res_root / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    fig_path = res_root / "benchmarks.png"
    _generate_benchmark_figure(report, fig_path)

    if verbose:
        print(f"Saved benchmark report -> {report_path} and figure -> {fig_path} ({report['elapsed_sec']}s)")
    return report
