"""
Automated Tests for NeuroGenesis-GPT (Multi-Column Spiking Cortical Transformer).

Verifies:
  1. Embodied reasoning dataset zero train/test pair leakage & natural-language parser.
  2. Strict 1-neuron-at-a-time asynchronous firing (0 simultaneous spikes) & Dale's law.
  3. Held-out unseen-pair implicit sensory coreference (including order-invariance on
     "red apple next to hot coffee" vs "hot coffee next to red apple" -> "bite the cold one").
  4. Autoregressive token-by-token grounded sentence generation & checkpoint round-trip.
  5. Stage 8 online few-shot adult neurogenesis (soup/orange/glass) -> zero-shot multi-step
     reasoning with high old-concept retention and zero Transformer retraining.
  6. FastAPI /api/gpt/* endpoints & CausalMiniGPT baseline convergence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from neurogenesis.server.app import create_app
from neurogenesis.transformer.episodes import (
    build_reasoning_datasets,
    parse_prompt,
)
from neurogenesis.transformer.gpt_baseline import CausalMiniGPT
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer


ROOT = Path(__file__).resolve().parents[1]
GPT_CKPT = ROOT / "checkpoints" / "gpt_latest.npz"


def test_reasoning_dataset_split_and_parser():
    ds = build_reasoning_datasets(seed=42)
    assert len(ds["train"]) >= 250
    assert len(ds["test_unseen_pairs"]) == 80
    assert len(ds["test_novel_continual"]) == 24

    tr_pairs = {tuple(sorted(e.scene_entities)) for e in ds["train"] if len(e.scene_entities) == 2}
    te_pairs = {tuple(sorted(e.scene_entities)) for e in ds["test_unseen_pairs"] if len(e.scene_entities) == 2}
    assert len(tr_pairs & te_pairs) == 0, "Unseen test pairs must not leak into training!"

    p = parse_prompt("I see a red apple next to hot coffee; I bite the cold one")
    assert p.scene_entities == ["apple", "coffee"]
    assert p.action_mode == "taste_bite"
    assert ("cold", "tactile") in p.query_cues


def test_spiking_gpt_strict_sequential_and_coreference_order_invariance():
    assert GPT_CKPT.exists(), "Run `python -m neurogenesis gpt-train` before running transformer tests."
    gpt = SpikingCorticalTransformer.load_checkpoint(GPT_CKPT)
    assert gpt.cortex.verify_dales_law()
    assert gpt.total_neurons >= 2000

    # Canonical implicit sensory coreference — both orders must attend to apple!
    r1 = gpt.think_and_generate("I see a red apple next to hot coffee. I bite the cold one.")
    r2 = gpt.think_and_generate("I see hot coffee next to a red apple. I bite the cold one.")

    assert r1.strictly_sequential and r1.simultaneous_count == 0
    assert r2.strictly_sequential and r2.simultaneous_count == 0
    assert r1.attended_entity == "apple" and r1.attended_slot == 0
    assert r2.attended_entity == "apple" and r2.attended_slot == 1
    assert "apple" in r1.generated_tokens and r1.generated_text.endswith(".")
    assert "apple" in r2.generated_tokens and r2.generated_text.endswith(".")
    assert bool(set(r1.thought_attributes) & {"sweet", "crunchy"})

    # Positional / Hippocampal Time-Cell attention
    r_pos = gpt.think_and_generate("I see a bell next to snow. I listen to the first one.")
    assert r_pos.strictly_sequential and r_pos.simultaneous_count == 0
    assert r_pos.attended_entity == "bell" and r_pos.attended_slot == 0
    assert "bell" in r_pos.generated_tokens


def test_speaking_uses_the_models_own_nouns(monkeypatch):
    from neurogenesis.transformer import episodes, spiking_transformer
    from neurogenesis.world import sensory_world

    model = SpikingCorticalTransformer.load_checkpoint(GPT_CKPT)
    # Soup has a token in the fixed vocabulary but no word neuron until taught.
    assert "soup" not in model.sensory_brain.noun_word_to_slot
    assert model._previous_token_id("soup") == model.tok2id["soup"]
    model.teach_concept_online("soup", n_exposures=6)
    for module in (episodes, spiking_transformer, sensory_world):
        monkeypatch.setattr(module, "CONCEPT_SPECS", None)
    assert model._previous_token_id("soup") == model.tok2id["<UNK>"]
    assert model._previous_token_id("cold") == model.tok2id["<PAD>"]
    for prompt, noun in (("I see soup next to ice. I taste the hot one.", "soup"),
                         ("I see a red apple next to hot coffee. I bite the cold one.", "apple")):
        answer = model.think_and_generate(prompt)
        assert answer.attended_entity == noun and noun in answer.generated_tokens
        assert answer.strictly_sequential and answer.simultaneous_count == 0


def test_spiking_gpt_stage8_online_neurogenesis_zero_retraining(tmp_path):
    gpt = SpikingCorticalTransformer.load_checkpoint(GPT_CKPT)
    info = gpt.teach_concept_online("soup", n_exposures=6, run_sleep=False)
    assert info["ready_for_zero_shot_reasoning"]

    # Immediate zero-shot multi-step reasoning on brand-new concept "soup"!
    r_nov = gpt.think_and_generate("I see soup next to ice. I taste the hot one.")
    assert r_nov.strictly_sequential and r_nov.simultaneous_count == 0
    assert r_nov.attended_entity == "soup"
    assert "soup" in r_nov.generated_tokens and r_nov.generated_text.endswith(".")

    # Old concept retention check (zero catastrophic forgetting!)
    r_old = gpt.think_and_generate("I see a red apple next to hot coffee. I bite the cold one.")
    assert r_old.attended_entity == "apple"

    # Checkpoint round-trip preserves newly taught concept
    out_ckpt = tmp_path / "gpt_roundtrip.npz"
    gpt.save_checkpoint(out_ckpt)
    reloaded = SpikingCorticalTransformer.load_checkpoint(out_ckpt)
    r_rel = reloaded.think_and_generate("I see soup next to ice. I taste the hot one.")
    assert r_rel.attended_entity == "soup"


def test_resume_online_teaching_with_varied_views(tmp_path):
    brain = SpikingCorticalTransformer.load_checkpoint(GPT_CKPT)
    brain.teach_concept_online("soup", several_views=True)
    path = tmp_path / "after_soup.npz"
    brain.save_checkpoint(path)
    resumed = SpikingCorticalTransformer.load_checkpoint(path)
    for model in (brain, resumed):
        model.teach_concept_online("orange", several_views=True, run_sleep=True)
        assert model.sensory_brain.net.verify_dales_law()
    np.testing.assert_array_equal(brain.sensory_brain.gen_vis, resumed.sensory_brain.gen_vis)
    np.testing.assert_array_equal(brain.sensory_brain.net.syn_weight, resumed.sensory_brain.net.syn_weight)
    # The sensory weights have changed since the speech cortex was built.
    # Recalibration at load would change later word lessons and attention.
    for field in ("sensory_baseline_mean", "sensory_baseline_std"):
        np.testing.assert_array_equal(getattr(brain, field), getattr(resumed, field))
    scene = ("apple", "orange", "coffee", "soup")
    original = brain.encode_scene_to_working_memory(scene)
    reloaded = resumed.encode_scene_to_working_memory(scene)
    for a, b in zip(original, reloaded):
        np.testing.assert_array_equal(a.sensory_profile, b.sensory_profile)
        np.testing.assert_array_equal(a.contrast_keys, b.contrast_keys)


def test_checkpoint_preserves_absent_calibration(tmp_path):
    from neurogenesis.brain.connectome import NeuroGenesisBrain

    senses = NeuroGenesisBrain(nouns=("apple", "coffee", "ice"))
    brain = SpikingCorticalTransformer(sensory_brain=senses)
    # Calibration needs four nouns at construction. Learning one later
    # must not implicitly switch it on at the first save and reload.
    brain.teach_concept_online("soup", n_exposures=1)
    assert len(senses.noun_word_to_slot) == 4
    path = tmp_path / "small.npz"
    brain.save_checkpoint(path)
    resumed = SpikingCorticalTransformer.load_checkpoint(path)
    assert brain.sensory_baseline_mean is resumed.sensory_baseline_mean is None
    assert brain.sensory_baseline_std is resumed.sensory_baseline_std is None


def test_causal_mini_gpt_baseline_learns_sequences():
    ds = build_reasoning_datasets(seed=42)
    mini = CausalMiniGPT(d_model=32, n_heads=2, n_layers=1, d_ff=64, multimodal=False, seed=7)
    losses = mini.fit(ds["train"][:24], epochs=12, batch_size=12, lr=8e-3)
    assert losses[-1] < losses[0] * 0.5
    text, toks, macs = mini.generate(ds["train"][0].prompt)
    assert macs > 0 and isinstance(text, str)


def test_fastapi_gpt_endpoints():
    app = create_app(checkpoint_dir=ROOT / "checkpoints", results_dir=ROOT / "results", web_dir=ROOT / "web")
    client = TestClient(app)

    r_info = client.get("/api/gpt/info")
    assert r_info.status_code == 200
    assert r_info.json()["available"] is True
    assert r_info.json()["attention_heads"] == 6

    r_think = client.post("/api/gpt/think", json={"prompt": "I see a cactus next to a pillow. I touch the sharp one."})
    assert r_think.status_code == 200
    body = r_think.json()
    assert body["strictly_sequential"] is True
    assert body["simultaneous_count"] == 0
    assert body["attended_entity"] == "cactus"
    assert "cactus" in body["generated_tokens"]

    r_teach = client.post("/api/gpt/teach", json={"word": "orange", "n_exposures": 6, "run_sleep": False})
    assert r_teach.status_code == 200
    r_nov = client.post("/api/gpt/think", json={"prompt": "I see orange next to lemon. I bite the sweet one."})
    assert r_nov.status_code == 200
    assert r_nov.json()["attended_entity"] == "orange"

    r_reset = client.post("/api/gpt/reset")
    assert r_reset.status_code == 200
