"""
Unit tests for Layer-2 Biophysical Relational Cross-Slot Attention and
Multi-Turn Persistent Working Memory (`think_turn`, `reset_working_memory`).
"""

from __future__ import annotations

from pathlib import Path

from neurogenesis.transformer.episodes import build_reasoning_datasets, parse_prompt
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.stress_benchmark import (
    build_multi_turn_wm_suite,
    build_relational_cross_slot_suite,
    evaluate_multi_turn_wm_suite,
    evaluate_stress_suite,
)
from neurogenesis.world.sensory_world import EmbodiedWorld


ROOT = Path(__file__).resolve().parents[1]
GPT_CKPT = ROOT / "checkpoints" / "gpt_latest.npz"


def test_relational_prompt_parser() -> None:
    # Non-relational prompt with "next to" ONLY in the scene clause must NOT set relation_cue
    p_std = parse_prompt("I see a red apple next to hot coffee. I bite the cold one.")
    assert p_std.relation_cue is None

    p_next = parse_prompt("I see a red apple next to hot coffee. I bite the one next to the hot one.")
    assert p_next.relation_cue == "rel_adjacent"
    assert ("hot", "tactile") in p_next.query_cues

    p_beside = parse_prompt("I see a red apple next to hot coffee. I touch the one beside the red one.")
    assert p_beside.relation_cue == "rel_adjacent"
    assert ("red", "visual") in p_beside.query_cues

    p_other = parse_prompt("I see a red apple next to hot coffee. Not the hot one, I bite the other one.")
    assert p_other.relation_cue == "rel_other"
    assert ("hot", "tactile") in p_other.query_cues

    p_left = parse_prompt("I see an apple, hot coffee, and a bell. I bite the one left of the hot one.")
    assert p_left.relation_cue == "rel_left"

    p_right = parse_prompt("I see an apple, hot coffee, and a bell. I listen to the one right of the hot one.")
    assert p_right.relation_cue == "rel_right"

    p_before = parse_prompt("I see ice, honey, coffee, and a cactus. I taste the one before the hot one.")
    assert p_before.relation_cue == "rel_left"

    p_after = parse_prompt("I see ice, honey, coffee, and a cactus. Is the one after the hot one safe?")
    assert p_after.relation_cue == "rel_right"


def test_layer2_relational_circuit_biophysics_and_cpp_python_parity() -> None:
    gpt_cpp = SpikingCorticalTransformer.load_checkpoint(GPT_CKPT, use_cpp=True)
    gpt_py = SpikingCorticalTransformer.load_checkpoint(GPT_CKPT, use_cpp=False)
    # The saved brain learned what question words mean, and may find the object by another route.
    # This test is about the relational circuit, so the words go straight to it.
    learned = SpikingCorticalTransformer.load_checkpoint(GPT_CKPT)
    gpt_cpp.learned_attention = gpt_py.learned_attention = False

    assert gpt_cpp.cortex.verify_dales_law()
    assert gpt_cpp.sensory_brain.net.verify_dales_law()

    # Verify Layer-2 relational populations exist in cortex
    for pop_name in (
        "Q_REL",
        "WM_OCCUPANCY",
        "REL_BRIDGE_other",
        "REL_BRIDGE_adjacent",
        "REL_BRIDGE_left",
        "REL_BRIDGE_right",
        "REL_SELF_INH",
        "REL_SLOT_GATE_0",
        "REL_SLOT_GATE_3",
        "REL_TRN_INH_0",
        "REL_TRN_INH_3",
    ):
        assert pop_name in gpt_cpp.cortex.populations

    # Standard non-relational query must keep REL_ATTN silent (zero regression)
    r_std = gpt_cpp.think_and_generate("I see a red apple next to hot coffee. I bite the cold one.")
    assert r_std.attention_trace["region_counts"].get("REL_ATTN", 0) == 0
    assert "relational_routing" not in r_std.attention_trace
    assert r_std.attended_entity == "apple"

    # Relational queries across 2-, 3-, and 4-entity scenes + order swaps + exact C++/Python parity
    cases = [
        ("I see a red apple next to hot coffee. I bite the one next to the hot one.", "apple", 0, "coffee"),
        ("I see hot coffee next to a red apple. I bite the one next to the hot one.", "apple", 1, "coffee"),
        ("I see a red apple next to hot coffee. I touch the one beside the red one.", "coffee", 1, "apple"),
        ("I see a red apple next to hot coffee. Not the hot one, I bite the other one.", "apple", 0, "coffee"),
        ("I see an apple, hot coffee, and a bell. I listen to the one right of the hot one.", "bell", 2, "coffee"),
        ("I see an apple, hot coffee, and a bell. I bite the one left of the hot one.", "apple", 0, "coffee"),
        ("I see ice, honey, hot coffee, and a cactus. Is the one after the hot one safe?", "cactus", 3, "coffee"),
        ("I see ice, honey, hot coffee, and a cactus. I taste the one before the hot one.", "honey", 1, "coffee"),
    ]

    for prompt, exp_ent, exp_slot, exp_anchor in cases:
        rc = gpt_cpp.think_and_generate(prompt)
        rp = gpt_py.think_and_generate(prompt)
        assert learned.think_and_generate(prompt).attended_entity == exp_ent

        assert rc.strictly_sequential and rc.simultaneous_count == 0
        assert rp.strictly_sequential and rp.simultaneous_count == 0
        assert rc.attended_entity == exp_ent and rc.attended_slot == exp_slot
        assert exp_ent in rc.generated_tokens

        rel_meta = rc.attention_trace["relational_routing"]
        assert rel_meta["anchor_entity"] == exp_anchor
        assert rel_meta["target_entity"] == exp_ent
        assert rel_meta["rel_attn_spikes"] > 0

        # Exact C++ / Python backend parity
        assert rc.attended_entity == rp.attended_entity
        assert rc.attended_slot == rp.attended_slot
        assert rc.generated_text == rp.generated_text
        assert rc.total_spikes == rp.total_spikes


def test_multiturn_persistent_working_memory_and_reset() -> None:
    gpt_cpp = SpikingCorticalTransformer.load_checkpoint(GPT_CKPT, use_cpp=True)
    gpt_py = SpikingCorticalTransformer.load_checkpoint(GPT_CKPT, use_cpp=False)

    gpt_cpp.reset_working_memory()
    gpt_py.reset_working_memory()
    assert len(gpt_cpp.working_memory_slots) == 0

    # Turn 1: encodes scene into persistent WM
    t1 = gpt_cpp.think_turn("I see a red apple next to hot coffee. I bite the cold one.")
    t1_py = gpt_py.think_turn("I see a red apple next to hot coffee. I bite the cold one.")
    assert t1.strictly_sequential and t1.simultaneous_count == 0
    assert t1.attended_entity == "apple" and t1.attended_slot == 0
    assert t1.attention_trace["working_memory_reused"] is False
    assert t1.attention_trace["wm_encoding_spikes"] > 0
    assert len(gpt_cpp.working_memory_slots) == 2
    assert t1.total_spikes == t1_py.total_spikes and t1.generated_text == t1_py.generated_text

    # Turn 2: anaphoric "it" reuses WM without re-encoding
    t2 = gpt_cpp.think_turn("Is it safe?")
    t2_py = gpt_py.think_turn("Is it safe?")
    assert t2.strictly_sequential and t2.simultaneous_count == 0
    assert t2.attended_entity == "apple" and t2.attended_slot == 0
    assert t2.attention_trace["working_memory_reused"] is True
    assert t2.attention_trace["wm_encoding_spikes"] == 0
    assert t2.total_spikes < t1.total_spikes
    assert t2.total_spikes == t2_py.total_spikes and t2.generated_text == t2_py.generated_text

    # Turn 3: "the other one" routes via Layer-2 relational circuit from last attended slot (apple -> coffee)
    t3 = gpt_cpp.think_turn("Now I touch the other one.")
    t3_py = gpt_py.think_turn("Now I touch the other one.")
    assert t3.strictly_sequential and t3.simultaneous_count == 0
    assert t3.attended_entity == "coffee" and t3.attended_slot == 1
    assert t3.attention_trace["working_memory_reused"] is True
    assert t3.attention_trace["wm_encoding_spikes"] == 0
    assert t3.attention_trace["relational_routing"]["rel_attn_spikes"] > 0
    assert t3.total_spikes == t3_py.total_spikes and t3.generated_text == t3_py.generated_text

    # Turn 4: named entity follow-up reuses WM without wiping other slots
    t4 = gpt_cpp.think_turn("I look at the apple.")
    assert t4.strictly_sequential and t4.simultaneous_count == 0
    assert t4.attended_entity == "apple" and t4.attended_slot == 0
    assert t4.attention_trace["working_memory_reused"] is True
    assert t4.attention_trace["wm_encoding_spikes"] == 0

    # Stateless think_and_generate must NOT overwrite persistent WM slots
    _ = gpt_cpp.think_and_generate("I see a cactus next to a pillow. I touch the sharp one.")
    assert [s.entity_name for s in gpt_cpp.working_memory_slots] == ["apple", "coffee"]

    # Raw-sensory multi-turn: Turn 1 encodes raw_stimuli, Turn 2 reuses without re-passing raw_stimuli
    world = EmbodiedWorld(seed=42)
    s0 = world.canonical("apple")
    s1 = world.canonical("coffee")
    tr1 = gpt_cpp.think_turn(
        "I see an object next to another object. I bite the cold one.",
        raw_stimuli={
            0: {"image": s0.image, "touch": s0.touch, "taste": s0.taste, "sound": s0.sound},
            1: {"image": s1.image, "touch": s1.touch, "taste": s1.taste, "sound": s1.sound},
        },
        reset=True,
    )
    tr2 = gpt_cpp.think_turn("Now I touch the other one.")
    assert tr1.strictly_sequential and tr1.attended_entity == "apple"
    assert tr1.attention_trace["working_memory_reused"] is False
    assert tr2.strictly_sequential and tr2.attended_entity == "coffee"
    assert tr2.attention_trace["working_memory_reused"] is True
    assert tr2.attention_trace["wm_encoding_spikes"] == 0

    # Explicit reset clears persistent WM
    gpt_cpp.reset_working_memory()
    assert len(gpt_cpp.working_memory_slots) == 0


def test_relational_and_multiturn_stress_suites() -> None:
    ds = build_reasoning_datasets(seed=42)
    locked_prompts = {e.prompt for e in ds["test_unseen_pairs"] + ds["test_novel_continual"]}

    rel_1 = build_relational_cross_slot_suite(seed=42)
    rel_2 = build_relational_cross_slot_suite(seed=42)
    assert len(rel_1) == 16
    assert [x.episode.prompt for x in rel_1] == [x.episode.prompt for x in rel_2]
    assert not (locked_prompts & {x.episode.prompt for x in rel_1})

    mt_1 = build_multi_turn_wm_suite(seed=42)
    mt_2 = build_multi_turn_wm_suite(seed=42)
    assert len(mt_1) == 6
    assert [t.episode.prompt for d in mt_1 for t in d.turns] == [t.episode.prompt for d in mt_2 for t in d.turns]

    gpt = SpikingCorticalTransformer.load_checkpoint(GPT_CKPT)
    res_rel = evaluate_stress_suite(gpt, rel_1)
    res_mt = evaluate_multi_turn_wm_suite(gpt, mt_1)

    assert res_rel["strictly_sequential"] and res_rel["total_simultaneous_spikes"] == 0
    assert res_rel["entity_coref_acc"] == 1.0
    assert res_rel["grounded_sentence_acc"] >= 0.65

    assert res_mt["strictly_sequential"] and res_mt["total_simultaneous_spikes"] == 0
    assert res_mt["wm_reuse_rate"] == 1.0
    assert res_mt["spike_reduction_pct"] > 40.0
    assert res_mt["entity_coref_acc"] == 1.0
    assert res_mt["grounded_sentence_acc"] >= 0.70
