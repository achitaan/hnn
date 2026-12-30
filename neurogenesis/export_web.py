"""Export a sensory checkpoint as a static HTML snapshot and a JSON bundle.

The bundle stores pruned synapses, imagery, reference concepts, training stages
and an optional benchmark report. The live Studio and simulation use `serve`.
"""

from __future__ import annotations

import base64
import json
from html import escape
from importlib import metadata
from pathlib import Path
from typing import Any, Dict

import numpy as np

from neurogenesis.brain.connectome import DEVELOPMENTAL_STAGES, NeuroGenesisBrain
from neurogenesis.engine.encoders import SOUND_DIMS, TASTE_DIMS, TOUCH_DIMS
from neurogenesis.world.sensory_world import (
    ALL_CONCEPTS,
    ATTRIBUTE_WORDS,
    CONCEPT_SPECS,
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
    data = json.dumps(bundle, allow_nan=False)
    bundle_path.write_text(data, encoding="utf8")

    # The HTML parser recognizes an end tag even inside application/json.
    embedded = data.replace("<", r"\u003c")
    css = studio_web_dir() / "styles.css"
    css_text = css.read_text(encoding="utf8") if css.is_file() else ""
    title = f"NeuroGenesis · {bundle['n_neurons']:,} neurons"
    summary = bundle["summary"]
    rows = "".join(
        f"<tr><td>{escape(p['name'])}</td><td>{escape(p['region'])}</td>"
        f"<td>{'Input' if p['inp'] else 'Inhibitory' if p['inh'] else 'Excitatory'}</td>"
        f"<td>{p['size']:,}</td></tr>"
        for p in bundle["populations"]
    )
    report = "A benchmark report is included." if bundle["benchmarks"] is not None else ""
    html_out = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>{css_text}
    .main-wrap {{ max-width: 860px }}
    .panel {{ overflow-x: auto }}
    summary {{ cursor: pointer }}
  </style>
</head>
<body>
  <main class="main-wrap">
    <header>
      <h1>{title}</h1>
      <p>Sensory checkpoint · Stage {summary['current_stage']} · {summary['total_experiences']:,} experiences</p>
    </header>
    <section class="panel">
      <h2 class="panel-title">Connections</h2>
      <p>The checkpoint has {bundle['n_synapses_full']:,} synapses across {len(bundle['group_order'])} pathways.
         The export retains {bundle['n_synapses_exported']:,} synapses.</p>
      <p>The embedded data include sensory imagery and {len(bundle['concepts'])} reference concepts. {report}</p>
      <details>
        <summary>Explore {len(bundle['populations'])} neuron populations</summary>
        <table class="data-table">
          <thead><tr><th>Population</th><th>Region</th><th>Type</th><th>Neurons</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
      </details>
    </section>
    <p>Run <code>python -m neurogenesis serve</code> from the project directory for live simulation.</p>
  </main>
  <script id="neurogenesis-bundle" type="application/json">{embedded}</script>
</body>
</html>"""
    out_path.write_text(html_out, encoding="utf8")
    return out_path
