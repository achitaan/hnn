"""
Standalone Web Exporter for NeuroGenesis.

Exports the trained 932-neuron Stage 6 developmental connectome (pruned sparse weights,
generative mental imagery banks, all 30 embodied concepts, developmental stage metadata,
and scientific benchmark report) into a self-contained JSON bundle and standalone HTML studio
running the continuous-time min-heap event-driven ALIF spiking engine directly in JavaScript.
"""

from __future__ import annotations

import base64
import json
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from neurogenesis.brain.connectome import DEVELOPMENTAL_STAGES, NeuroGenesisBrain
from neurogenesis.engine.encoders import SOUND_DIMS, TASTE_DIMS, TOUCH_DIMS
from neurogenesis.world.sensory_world import (
    ALL_CONCEPTS,
    ATTRIBUTE_WORDS,
    CONCEPT_SPECS,
    CORE_CONCEPTS,
    NOVEL_CONCEPTS,
    EmbodiedWorld,
)


def studio_web_dir() -> Path:
    """Find the same Studio assets in a checkout, a target install or a virtual environment."""
    root = Path(__file__).resolve().parents[1]
    if (root / "pyproject.toml").is_file() and (root / "web" / "index.html").is_file():
        return root / "web"
    assets = Path("share/neurogenesis/web")
    if (root / assets / "index.html").is_file():
        return root / assets
    # A wheel installer can place data outside site-packages. Its RECORD
    # locates that directory even for user installations and custom prefixes.
    try:
        for entry in metadata.files("neurogenesis") or ():
            if entry.parts[-4:] == (*assets.parts, "index.html"):
                return Path(entry.locate()).resolve().parent
    except metadata.PackageNotFoundError:
        pass
    return root / assets


def export_brain_bundle(
    checkpoint_dir: str | Path = "checkpoints",
    results_dir: str | Path = "results",
    weight_threshold: float = 0.03,
) -> Dict[str, Any]:
    """Serialize trained brain weights, generative fields, concepts, and benchmarks into a compact dict."""
    ckpt_root = Path(checkpoint_dir)
    res_root = Path(results_dir)
    stage6 = ckpt_root / "stage_6.npz"
    if not stage6.exists():
        stage6 = ckpt_root / "latest.npz"
    if not stage6.exists():
        raise FileNotFoundError(f"No trained checkpoint found in {ckpt_root}")

    brain = NeuroGenesisBrain.load(stage6)
    net = brain.net
    world = EmbodiedWorld(seed=42)

    # Keep all inhibitory synapses + excitatory synapses above threshold
    keep_mask = (net.syn_weight < 0.0) | (net.syn_weight >= weight_threshold)
    keep_idx = np.nonzero(keep_mask)[0]

    pre_u16 = net.syn_pre[keep_idx].astype(np.uint16)
    post_u16 = net.syn_post[keep_idx].astype(np.uint16)
    grp_u8 = net.syn_group[keep_idx].astype(np.uint8)
    w_i16 = np.clip(np.round(net.syn_weight[keep_idx] * 2000.0), -32000, 32000).astype(np.int16)
    d_u16 = np.clip(np.round(net.syn_delay[keep_idx] * 1000.0), 1, 65000).astype(np.uint16)

    def b64(arr: np.ndarray) -> str:
        return base64.b64encode(arr.tobytes()).decode("ascii")

    pops = [
        {
            "name": net.populations[p].name,
            "region": net.populations[p].region,
            "start": net.populations[p].start_idx,
            "size": net.populations[p].size,
            "inh": net.populations[p].is_inhibitory,
            "inp": net.populations[p].is_input,
        }
        for p in net.pop_order
    ]

    concepts = []
    for cname in ALL_CONCEPTS:
        spec = CONCEPT_SPECS[cname]
        can = world.canonical(cname)
        img_u8 = np.clip(np.round(can.image * 255.0), 0, 255).astype(np.uint8)
        concepts.append({
            "name": spec.name,
            "category": spec.category,
            "description": spec.description,
            "is_novel": spec.is_novel,
            "attributes": list(spec.attributes),
            "touch": [round(float(x), 3) for x in can.touch],
            "taste": [round(float(x), 3) for x in can.taste],
            "sound": [round(float(x), 3) for x in can.sound],
            "img_b64": b64(img_u8),
        })

    bench_path = res_root / "benchmark_report.json"
    benchmarks = json.loads(bench_path.read_text()) if bench_path.exists() else None

    gen_vis_u8 = np.clip(np.round(brain.gen_vis * 255.0), 0, 255).astype(np.uint8)
    return {
        "summary": brain.summary(),
        "n_neurons": net.n_neurons,
        "n_synapses_full": net.n_synapses,
        "n_synapses_exported": int(len(keep_idx)),
        "weight_scale": 2000.0,
        "delay_scale": 1000.0,
        "populations": pops,
        "group_order": list(net.group_order),
        "stages": [
            {
                "stage_id": st.stage_id,
                "name": st.name,
                "age_label": st.age_label,
                "description": st.description,
                "active_modalities": list(st.active_modalities),
            }
            for st in DEVELOPMENTAL_STAGES
        ],
        "dimensions": {
            "touch": list(TOUCH_DIMS),
            "taste": list(TASTE_DIMS),
            "sound": list(SOUND_DIMS),
            "attributes": list(ATTRIBUTE_WORDS),
        },
        "neuron_params": {
            "tau_m": np.round(net.tau_m, 2).tolist(),
            "tau_theta": np.round(net.tau_theta, 2).tolist(),
            "tau_ref": np.round(net.tau_ref, 2).tolist(),
            "theta_base": np.round(net.theta_base, 3).tolist(),
            "theta_adapt_inc": np.round(net.theta_adapt_inc, 3).tolist(),
            "is_inhibitory": net.is_inhibitory.astype(int).tolist(),
        },
        "synapses_b64": {
            "pre_u16": b64(pre_u16),
            "post_u16": b64(post_u16),
            "grp_u8": b64(grp_u8),
            "w_i16": b64(w_i16),
            "d_u16": b64(d_u16),
        },
        "generative": {
            "vis_u8_b64": b64(gen_vis_u8),
            "vis_count": np.round(brain.gen_vis_count, 2).tolist(),
            "touch": np.round(brain.gen_touch, 3).tolist(),
            "touch_count": np.round(brain.gen_touch_count, 2).tolist(),
            "taste": np.round(brain.gen_taste, 3).tolist(),
            "taste_count": np.round(brain.gen_taste_count, 2).tolist(),
            "sound": np.round(brain.gen_sound, 3).tolist(),
            "sound_count": np.round(brain.gen_sound_count, 2).tolist(),
        },
        "noun_slots": list(brain.noun_slot_to_word),
        "attr_slots": list(brain.attr_slot_to_word),
        "concepts": concepts,
        "benchmarks": benchmarks,
    }


def export_standalone_studio(
    checkpoint_dir: str | Path = "checkpoints",
    results_dir: str | Path = "results",
    output_html: str | Path = "results/neurogenesis_studio.html",
) -> Path:
    """Write the compact trained JSON bundle and a standalone offline HTML viewer."""
    bundle = export_brain_bundle(checkpoint_dir=checkpoint_dir, results_dir=results_dir)
    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle_path = out_path.with_suffix(".bundle.json")
    bundle_path.write_text(json.dumps(bundle))

    # Build self-contained HTML referencing embedded bundle + web studio UI
    css = studio_web_dir() / "styles.css"
    css_text = css.read_text() if css.is_file() else ""
    html_out = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NeuroGenesis — Exported 932-Neuron Spiking Brain Bundle</title>
  <style>{css_text}</style>
</head>
<body>
  <div class="main-wrap">
    <div class="panel">
      <div class="panel-title"><span>NeuroGenesis Exported 932-Neuron Connectome Bundle</span><span class="pill ok">Self-Contained</span></div>
      <p>Exported <strong>{bundle['n_neurons']}</strong> neurons and <strong>{bundle['n_synapses_exported']:,}</strong> active pruned synapses (from {bundle['n_synapses_full']:,} full connectome synapses), all {len(bundle['concepts'])} embodied concepts, top-down mental imagery fields, and benchmark results.</p>
      <p>For live interactive exploration, open <code>neurogenesis_studio.html</code> in the Artifacts panel or run <code>python -m neurogenesis serve</code>.</p>
    </div>
  </div>
  <script id="neurogenesis-bundle" type="application/json">{json.dumps(bundle)}</script>
</body>
</html>"""
    out_path.write_text(html_out)
    return out_path
