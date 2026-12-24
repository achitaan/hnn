"""
NeuroGenesis Command-Line Interface.

Usage:
    python -m neurogenesis train
    python -m neurogenesis benchmark
    python -m neurogenesis infer --concept apple --modalities vision
    python -m neurogenesis infer --words "cold sweet"
    python -m neurogenesis teach --from-novel orange --exposures 6
    python -m neurogenesis sleep --cycles 2
    python -m neurogenesis serve --port 8000
    python -m neurogenesis export-web --out neurogenesis_studio.html
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, List, Optional

from neurogenesis.benchmarks.evaluate import run_full_benchmark_suite
from neurogenesis.brain.connectome import DEVELOPMENTAL_STAGES, NeuroGenesisBrain
from neurogenesis.engine.encoders import SOUND_DIMS, TASTE_DIMS, TOUCH_DIMS
from neurogenesis.training.curriculum import train_developmental_curriculum
from neurogenesis.world.sensory_world import ALL_CONCEPTS, EmbodiedWorld


def _default_root() -> Path:
    return Path.cwd()


def _load_brain(checkpoint_dir: Path, stage: Optional[int]) -> NeuroGenesisBrain:
    target = checkpoint_dir / (f"stage_{stage}.npz" if stage is not None else "latest.npz")
    if not target.exists():
        alt = checkpoint_dir / "stage_6.npz"
        if alt.exists() and stage is None:
            target = alt
        else:
            raise FileNotFoundError(
                f"Checkpoint not found at {target}. Run `python -m neurogenesis train` first."
            )
    return NeuroGenesisBrain.load(target)


def cmd_train(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir)
    brain, summary = train_developmental_curriculum(
        seed=args.seed,
        sleep_cycles=args.sleep_cycles,
        checkpoint_dir=ckpt_dir,
        verbose=True,
    )
    print(
        f"\nTraining complete in {summary['total_elapsed_sec']}s. "
        f"Saved stages 1..6 + latest.npz -> {ckpt_dir.resolve()}"
    )
    print(json.dumps(brain.summary(), indent=2))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_full_benchmark_suite(
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        views_per_concept=args.views,
        verbose=True,
    )
    dev = report["ablations"]["developmental"]
    wf = report["ablations"]["word_first_snn"]
    sim = report["ablations"]["simultaneous_snn"]
    ann = report["ablations"]["synchronous_ann"]
    print("\n=== NeuroGenesis 4-Way Scientific Ablation Summary (Held-Out Noisy Views) ===")
    print(f"{'Model':<26} {'4S->Word':>9} {'Vis->Word':>10} {'TT->Word':>9} {'W->Vis':>8} {'Seq?':>6} {'Active%':>8} {'SOPs':>9}")
    for name, m in (
        ("Developmental (Ours)", dev),
        ("Simultaneous SNN", sim),
        ("Word-First SNN", wf),
        ("Synchronous ANN", ann),
    ):
        wv = f"{m['word_to_vision_cos']:.3f}" if m.get("word_to_vision_cos") is not None else "   N/A"
        print(
            f"{name:<26} "
            f"{100*m['four_sense_naming_top1']:>8.1f}% "
            f"{100*m['vision_naming_top1']:>9.1f}% "
            f"{100*m['touch_taste_naming_top1']:>8.1f}% "
            f"{wv:>8} "
            f"{('YES' if m['strictly_sequential'] else 'NO'):>6} "
            f"{100*m['mean_active_neuron_fraction']:>7.1f}% "
            f"{m['mean_synaptic_ops']:>9,d}"
        )
    return 0


def cmd_infer(args: argparse.Namespace) -> int:
    brain = _load_brain(Path(args.checkpoint_dir), args.stage)
    world = EmbodiedWorld(seed=42)

    img = tch = tst = snd = None
    words: Optional[List[str]] = None

    if args.concept:
        if args.concept not in ALL_CONCEPTS:
            print(f"Unknown concept '{args.concept}'. Available: {', '.join(ALL_CONCEPTS)}", file=sys.stderr)
            return 1
        sample = world.canonical(args.concept)
        mods = {m.strip().lower() for m in args.modalities.split(",") if m.strip()}
        if "vision" in mods:
            img = sample.image
        if "touch" in mods:
            tch = sample.touch
        if "taste" in mods:
            tst = sample.taste
        if "sound" in mods:
            snd = sample.sound
        if "language" in mods:
            words = [sample.concept]
    if args.words:
        words = [w.strip() for w in args.words.replace(",", " ").split() if w.strip()]

    pr = brain.perceive(image=img, touch=tch, taste=tst, sound=snd, words=words)
    stage_name = DEVELOPMENTAL_STAGES[max(0, brain.current_stage - 1)].name if brain.current_stage > 0 else "Untrained"
    print(f"=== NeuroGenesis Asynchronous Spike Cascade (Stage {brain.current_stage}: {stage_name}) ===")
    print(f"Inputs:               {pr.input_modalities}")
    print(f"Total Spikes:         {pr.sim.total_spikes} (strictly 1-at-a-time: {pr.sim.is_strictly_sequential()}, simultaneous: {pr.sim.simultaneous_count})")
    print(f"Active Neurons:       {pr.sim.active_neuron_count}/{pr.sim.n_neurons} ({100*pr.sim.active_neuron_fraction:.1f}%) | Synaptic Ops: {pr.sim.synaptic_ops:,}")
    print(f"Region Spikes:        {pr.region_spike_counts}")
    print(f"Region First Spike:   { {k: round(v, 2) for k, v in pr.region_first_spike_ms.items() if v is not None} }")
    print(f"Predicted Nouns:      {[(w, round(s, 3)) for w, s in pr.predicted_nouns]}")
    print(f"Predicted Attributes: {[(w, round(s, 3)) for w, s in pr.predicted_attributes[:8]]}")
    if pr.imagined_touch is not None:
        print("Imagined Touch:      ", {TOUCH_DIMS[i]: round(float(pr.imagined_touch[i]), 2) for i in range(len(TOUCH_DIMS))})
    if pr.imagined_taste is not None:
        print("Imagined Taste:      ", {TASTE_DIMS[i]: round(float(pr.imagined_taste[i]), 2) for i in range(len(TASTE_DIMS))})
    if pr.imagined_sound is not None:
        print("Imagined Sound:      ", {SOUND_DIMS[i]: round(float(pr.imagined_sound[i]), 2) for i in range(len(SOUND_DIMS))})
    return 0


def cmd_teach(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir)
    brain = _load_brain(ckpt_dir, None)
    world = EmbodiedWorld(seed=42)
    source = args.from_novel
    if source not in ALL_CONCEPTS:
        print(f"Unknown concept '{source}'. Choose from: {', '.join(ALL_CONCEPTS)}", file=sys.stderr)
        return 1
    sample = world.canonical(source)
    word = args.word or source
    info = brain.teach_concept(
        word,
        image=sample.image,
        touch=sample.touch,
        taste=sample.taste,
        sound=sample.sound,
        attributes=sample.words[1:],
        n_exposures=args.exposures,
        sleep_after=not args.no_sleep,
    )
    if args.save:
        brain.save(ckpt_dir / "latest.npz")
    print(json.dumps(info, indent=2))
    return 0


def cmd_sleep(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir)
    brain = _load_brain(ckpt_dir, None)
    info = brain.sleep_consolidate(n_replay_cycles=args.cycles)
    if args.save:
        brain.save(ckpt_dir / "latest.npz")
    print(json.dumps(info, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "neurogenesis.server.app:create_app",
        host=args.host,
        port=args.port,
        factory=True,
        log_level="info",
    )
    return 0


def cmd_export_web(args: argparse.Namespace) -> int:
    from neurogenesis.export_web import export_standalone_studio

    out = export_standalone_studio(
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        output_html=args.out,
    )
    print(f"Exported standalone NeuroGenesis Brain Studio -> {out}")
    return 0


def cmd_gpt_train(args: argparse.Namespace) -> int:
    from neurogenesis.transformer.curriculum import everything_on, pretrain_neurogenesis_gpt

    options = everything_on(args.seed) if args.everything else {
        "reuse_sensory_checkpoint": not args.from_scratch, "learned_attention": args.learned_attention,
    }
    out = pretrain_neurogenesis_gpt(
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        n_seq_epochs=args.epochs,
        size=args.size,
        verbose=True,
        **options,
    )
    print(json.dumps(out["summary"], indent=2))
    return 0


def cmd_gpt_benchmark(args: argparse.Namespace) -> int:
    from neurogenesis.transformer.benchmarks import run_gpt_benchmark_suite

    report = run_gpt_benchmark_suite(
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        verbose=True,
    )
    print("\n=== NeuroGenesis-GPT 4-Way Benchmark Summary (80 Held-Out Unseen Pairs) ===")
    print(f"{'Model':<28} {'Coref':>7} {'AttrHit':>8} {'GrdSent':>8} {'Halluc':>7} {'1-at-Time':>10} {'Active%':>8}")
    for name, k in (
        ("NeuroGenesis-GPT (Ours)", "neurogenesis_gpt"),
        ("Word-First Spiking GPT", "word_first_spiking_gpt"),
        ("Multimodal Mini-GPT (BP)", "multimodal_mini_gpt"),
        ("Text-Only Mini-GPT (BP)", "text_only_mini_gpt"),
    ):
        m = report["ablation_4way"][k]
        print(
            f"{name:<28} "
            f"{100*m['entity_coref_acc']:>6.1f}% "
            f"{100*m['attr_hit_rate']:>7.1f}% "
            f"{100*m['grounded_sentence_acc']:>7.1f}% "
            f"{100*m['hallucination_rate']:>6.1f}% "
            f"{('YES (0)' if m['strictly_sequential'] else 'NO'):>10} "
            f"{100*m['mean_active_neuron_fraction']:>7.1f}%"
        )
    return 0


def cmd_gpt_think(args: argparse.Namespace) -> int:
    from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

    ckpt = Path(args.checkpoint_dir) / "gpt_latest.npz"
    if not ckpt.exists():
        print(f"Spiking GPT checkpoint not found at {ckpt}. Run `python -m neurogenesis gpt-train` first.", file=sys.stderr)
        return 1
    gpt = SpikingCorticalTransformer.load_checkpoint(ckpt)
    res = gpt.think_and_generate(args.prompt)
    print(f"=== NeuroGenesis-GPT Human-Thinking Cascade ({gpt.total_neurons} neurons, Stage {res.developmental_stage}) ===")
    print(f"Prompt:              {res.prompt}")
    print(f"Working Memory:      {[(s.slot_idx, s.entity_name) for s in res.wm_slots]}")
    print(f"Slot Attention:      {res.slot_attention} -> attended: [{res.attended_slot}] {res.attended_entity}")
    print(f"6-Head Attention:    { {k: v for k, v in res.head_attention.items() if k != 'action'} }")
    print(f"Action Modality:     {res.action_mode}")
    print(f"Internal Thought:    {res.thought_attributes}")
    print(f"Generated Sentence:  \"{res.generated_text}\"")
    print(f"Spike Telemetry:     {res.total_spikes:,} spikes | 0 simultaneous ties: {res.strictly_sequential} | active: {100*res.active_neuron_fraction:.1f}% | SOPs: {res.synaptic_ops:,}")
    return 0


def cmd_gpt_teach(args: argparse.Namespace) -> int:
    from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

    ckpt = Path(args.checkpoint_dir) / "gpt_latest.npz"
    if not ckpt.exists():
        print(f"Spiking GPT checkpoint not found at {ckpt}. Run `python -m neurogenesis gpt-train` first.", file=sys.stderr)
        return 1
    gpt = SpikingCorticalTransformer.load_checkpoint(ckpt)
    info = gpt.teach_concept_online(args.word, n_exposures=args.exposures, run_sleep=args.sleep)
    if args.save:
        gpt.save_checkpoint(ckpt)
    print("Online Stage-8 Neurogenesis Result:", json.dumps(info, indent=2))
    if args.prompt:
        res = gpt.think_and_generate(args.prompt)
        print(f"\nZero-Shot Multi-Step Reasoning Test:\n  Prompt:    {res.prompt}\n  Attended:  {res.attended_entity} (attn={res.slot_attention})\n  Generated: \"{res.generated_text}\"")
    return 0


DEFAULT_EAR = "/tmp/neurogenesis_speech/ears/ear_1.npz"
NO_EAR = "No ear found at {}. `python -m neurogenesis.hearing.benchmark` raises some in /tmp/neurogenesis_speech/ears."


def cmd_gpt_talk(args: argparse.Namespace) -> int:
    from neurogenesis.conversation.conversation import Conversation, learn_to_converse
    from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

    ckpt = Path(args.checkpoint_dir) / "gpt_latest.npz"
    saved = Path(args.memory)
    if saved.exists():
        talk = Conversation.load(saved)
    elif ckpt.exists():
        print("Learning to hold conversations (about half a minute) ...")
        talk = learn_to_converse(SpikingCorticalTransformer.load_checkpoint(ckpt))
    else:
        print(f"Spiking GPT checkpoint not found at {ckpt}. Run `python -m neurogenesis gpt-train --everything` first.", file=sys.stderr)
        return 1
    mouth = None
    if args.ear or args.voices:
        from neurogenesis.hearing.corpus import SpokenWords
        from neurogenesis.hearing.ear import Ear
        from neurogenesis.hearing.talk import Mouth, SpokenTalk

        path = Path(args.ear or DEFAULT_EAR)
        if not path.exists():
            print(NO_EAR.format(path), file=sys.stderr)
            return 1
        ear = Ear.load(path)
        mouth, spoken = Mouth(ear, SpokenWords(args.voices) if args.voices else None), SpokenTalk(ear, talk)
        print("Type _ for a word you say into the microphone, or name a recording (bell.wav).")
        if args.voices:
            print("The other words are said by strangers. When it asks for a word, press Enter to have it said again.")
    print('Say something, such as "there is a bell and a pillow .", then "which one is loud ?". Empty line to stop.')
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        if mouth is None:
            print(talk.say(line).text)
            continue
        said, typed = mouth.say(line)

        def repeat(i: int, question: str) -> Any:
            print(question)
            try:
                answer = input("> ").strip()
            except EOFError:
                return None
            answer = answer or (typed[i] if args.voices or typed[i] == "_" else "")
            again, _ = mouth.say(answer)
            return again[0] if again else None
        reply = spoken.say(said, repeat)
        print(f"  (heard: {' '.join(spoken.heard)})\n{reply.text}")
    if args.save:
        talk.save(saved)
        print(f"What it learned is kept in {saved}")
    return 0


def cmd_hear(args: argparse.Namespace) -> int:
    import numpy as np

    from neurogenesis.hearing import Ear, cochlea
    from neurogenesis.hearing.talk import read_wav

    if not Path(args.ear).exists():
        print(NO_EAR.format(args.ear), file=sys.stderr)
        return 1
    ear = Ear.load(args.ear)
    sounds = [cochlea(*read_wav(path)) for path in args.recordings]
    spikes = ear.fire(np.stack(sounds))
    for i, path in enumerate(args.recordings):
        print(f"{path}: {', '.join(ear.hear(spikes[i]).likely)}")
    if len(sounds) > 1:
        print("as a sentence:", " ".join(ear.hear_sentence([spikes[i] for i in range(len(sounds))])))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="neurogenesis",
        description="NeuroGenesis: Developmental Event-Driven Spiking Brain & Spiking Cortical Transformer (Sensory-First, One-at-a-Time Firing)",
    )
    p.add_argument("--checkpoint-dir", default="checkpoints", help="Directory for stage checkpoints")
    p.add_argument("--results-dir", default="results", help="Directory for benchmark outputs")
    sub = p.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train all 6 developmental stages and save checkpoints")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--sleep-cycles", type=int, default=2)
    p_train.set_defaults(func=cmd_train)

    p_bench = sub.add_parser("benchmark", help="Run full 4-way scientific ablation & benchmark suite")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--views", type=int, default=5, help="Held-out noisy views per concept")
    p_bench.set_defaults(func=cmd_benchmark)

    p_inf = sub.add_parser("infer", help="Run strictly sequential inference on sensory inputs or words")
    p_inf.add_argument("--concept", type=str, default=None, help="World concept name (e.g. apple, fire, ice)")
    p_inf.add_argument("--modalities", type=str, default="vision", help="Comma-separated modalities: vision,touch,taste,sound,language")
    p_inf.add_argument("--words", type=str, default=None, help="Spoken word or phrase (e.g. 'cold sweet')")
    p_inf.add_argument("--stage", type=int, default=None, help="Developmental stage checkpoint (1..6)")
    p_inf.set_defaults(func=cmd_infer)

    p_teach = sub.add_parser("teach", help="Teach a brand-new concept live via few-shot neurogenesis")
    p_teach.add_argument("--from-novel", type=str, required=True, help="Novel concept template (e.g. orange, soup, glass)")
    p_teach.add_argument("--word", type=str, default=None, help="Custom spoken word name")
    p_teach.add_argument("--exposures", type=int, default=6)
    p_teach.add_argument("--no-sleep", action="store_true")
    p_teach.add_argument("--save", action="store_true")
    p_teach.set_defaults(func=cmd_teach)

    p_sleep = sub.add_parser("sleep", help="Run offline NREM sleep replay & SHY consolidation")
    p_sleep.add_argument("--cycles", type=int, default=2)
    p_sleep.add_argument("--save", action="store_true")
    p_sleep.set_defaults(func=cmd_sleep)

    p_srv = sub.add_parser("serve", help="Start the FastAPI NeuroGenesis Brain Studio server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=cmd_serve)

    p_exp = sub.add_parser("export-web", help="Export standalone self-contained HTML Brain Studio")
    p_exp.add_argument("--out", default="results/neurogenesis_studio.html")
    p_exp.set_defaults(func=cmd_export_web)

    p_gt = sub.add_parser("gpt-train", help="Pretrain NeuroGenesis-GPT (Stages 1-7 developmental Spiking Transformer)")
    p_gt.add_argument("--seed", type=int, default=42)
    p_gt.add_argument("--epochs", type=int, default=2)
    p_gt.add_argument("--from-scratch", action="store_true", help="Retrain Stages 1-6 sensory brain instead of reusing checkpoint")
    p_gt.add_argument("--size", type=int, default=1, help="How many times larger to grow the sensory brain")
    p_gt.add_argument("--learned-attention", action="store_true", help="Learn what describing words refer to instead of wiring it in")
    p_gt.add_argument("--everything", action="store_true", help="Raise a new brain with every improvement: busy films, close-ups, learned word meanings")
    p_gt.set_defaults(func=cmd_gpt_train)

    p_gb = sub.add_parser("gpt-benchmark", help="Run 4-way NeuroGenesis-GPT vs CausalMiniGPT scientific benchmark")
    p_gb.add_argument("--seed", type=int, default=42)
    p_gb.set_defaults(func=cmd_gpt_benchmark)

    p_gk = sub.add_parser("gpt-think", help="Run multi-step sensory thinking & autoregressive generation on a prompt")
    p_gk.add_argument("--prompt", type=str, required=True, help="Natural-language scene & query prompt")
    p_gk.set_defaults(func=cmd_gpt_think)

    p_gteach = sub.add_parser("gpt-teach", help="Teach a novel unseen concept to NeuroGenesis-GPT online (zero retraining)")
    p_gteach.add_argument("--word", type=str, required=True, help="Novel concept word (e.g. orange, soup, glass)")
    p_gteach.add_argument("--exposures", type=int, default=6)
    p_gteach.add_argument("--sleep", action="store_true")
    p_gteach.add_argument("--save", action="store_true")
    p_gteach.add_argument("--prompt", type=str, default=None, help="Optional zero-shot reasoning prompt to test immediately")
    p_gteach.set_defaults(func=cmd_gpt_teach)

    p_talk = sub.add_parser("gpt-talk", help="Hold a conversation with a brain raised by gpt-train --everything")
    p_talk.add_argument("--save", action="store_true", help="Keep the words and things it learned for next time")
    p_talk.add_argument("--memory", default="talks/latest.npz", help="Where they are kept")
    p_talk.add_argument("--ear", help="Listen with this ear, kept by the hearing benchmark: words may be spoken, and it asks for those it did not catch")
    p_talk.add_argument("--voices", nargs="?", const="/tmp/neurogenesis_speech", help="Have strangers from the prepared recordings in this folder say what you type")
    p_talk.set_defaults(func=cmd_gpt_talk)

    p_hear = sub.add_parser("hear", help="Which words are said in recordings (.wav, about a second with one word in the middle)")
    p_hear.add_argument("recordings", nargs="+")
    p_hear.add_argument("--ear", default=DEFAULT_EAR, help="An ear kept by the hearing benchmark")
    p_hear.set_defaults(func=cmd_hear)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
