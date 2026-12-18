"""Tests for the Hard Stress Benchmark Suite and Biophysical Spiking Slot-Routing Circuit."""

from __future__ import annotations

from neurogenesis.transformer.episodes import (
    build_reasoning_datasets,
    concept_sensory_profile,
    parse_prompt,
)
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.stress_benchmark import build_all_stress_suites
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld


def test_stress_suites_separated_deterministic_and_unambiguous() -> None:
    ds = build_reasoning_datasets(seed=42)
    locked_prompts = {e.prompt for e in ds["test_unseen_pairs"] + ds["test_novel_continual"]}

    s1 = build_all_stress_suites(seed=42)
    s2 = build_all_stress_suites(seed=42)

    profs = {k: concept_sensory_profile(v) for k, v in CONCEPT_SPECS.items()}

    assert len(s1["wm_3_4_entity"]) == 24
    assert len(s1["multi_cue_conjunction"]) == 20
    assert len(s1["noisy_raw_sensory"]) == 20
    assert len(s1["continual_6_novel"]) == 24
    assert len(s1["continual_old_24_retention"]) == 24
    assert len(s1["adversarial_order_swaps"]) == 28

    for key, items in s1.items():
        prompts_1 = [x.episode.prompt for x in items]
        prompts_2 = [x.episode.prompt for x in s2[key]]
        assert prompts_1 == prompts_2, f"{key} must be deterministic"
        assert not (locked_prompts & set(prompts_1)), f"{key} must not overlap locked episodes.py tests"

        for st in items:
            ep = st.episode
            parsed = parse_prompt(ep.prompt)
            if parsed.query_cues:
                scores = [sum(profs[ent][c] for c, _ in parsed.query_cues) for ent in ep.scene_entities]
                t_sc = scores[ep.target_slot]
                best_other = max(scores[i] for i in range(len(scores)) if i != ep.target_slot)
                assert t_sc > best_other, f"Ambiguous cue in {ep.episode_id}: {ep.prompt}"

    # Verify 4-entity WM coverage (slots 0..3)
    four_ent = [st for st in s1["wm_3_4_entity"] if len(st.episode.scene_entities) == 4]
    assert {st.episode.target_slot for st in four_ent} == {0, 1, 2, 3}

    # Verify all 6 novel concepts and all 24 core concepts covered
    assert {st.episode.target_noun for st in s1["continual_6_novel"]} == set(NOVEL_CONCEPTS)
    assert {st.episode.target_noun for st in s1["continual_old_24_retention"]} == set(CORE_CONCEPTS)

    # Verify noisy raw_stimuli prompts are noun-free
    for st in s1["noisy_raw_sensory"]:
        assert st.raw_stimuli is not None and len(st.raw_stimuli) >= 2
        assert parse_prompt(st.episode.prompt).scene_entities == []


def test_biophysical_cortical_slot_routing_circuit_and_raw_stimuli() -> None:
    model = SpikingCorticalTransformer(seed=42)
    assert model.cortex.verify_dales_law()
    for pop_name in ("LM_ROUTE_CTRL", "LM_ROUTE_INH", "ENT_GATE", "A1_GATE", "A2_GATE", "LM_PLAN_HID", "LM_OUT"):
        assert pop_name in model.cortex.populations
    assert model.cortex.populations["LM_ROUTE_CTRL"].size == 4

    ds = build_reasoning_datasets(seed=42)
    ep = ds["train"][0]
    info = model.pretrain_episode(ep, lr=0.18)
    assert info["simultaneous_count"] == 0
    assert model.cortex.verify_dales_law()

    # Verify noun-free raw_stimuli encodes all provided sensory objects without fallback collapse
    world = EmbodiedWorld(seed=42)
    s0 = world.canonical("apple")
    s1 = world.canonical("coffee")
    res = model.think_and_generate(
        "i see an object next to another object . i bite the cold one .",
        raw_stimuli={
            0: {"image": s0.image, "touch": s0.touch, "taste": s0.taste, "sound": s0.sound},
            1: {"image": s1.image, "touch": s1.touch, "taste": s1.taste, "sound": s1.sound},
        },
    )
    assert len(res.wm_slots) == 2
    assert res.strictly_sequential and res.simultaneous_count == 0
    assert all("route_mode" in step for step in res.generation_steps)
