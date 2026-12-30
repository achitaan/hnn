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
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, List, Optional
from zipfile import BadZipFile

from neurogenesis.benchmarks.evaluate import run_full_benchmark_suite
from neurogenesis.brain.connectome import DEVELOPMENTAL_STAGES, NeuroGenesisBrain
from neurogenesis.engine.encoders import SOUND_DIMS, TASTE_DIMS, TOUCH_DIMS
from neurogenesis.training.curriculum import train_developmental_curriculum
from neurogenesis.world.sensory_world import ALL_CONCEPTS, EmbodiedWorld


def _default_directory(command: str, name: str) -> Optional[str]:
    """Let Studio use its checkout defaults if there is no local run."""
    if command != "serve":
        return name
    root = Path(__file__).resolve().parents[1]
    if not (root / "pyproject.toml").is_file() or not (root / name).is_dir():
        return name
    if name == "checkpoints":
        files = ("latest.npz", "gpt_latest.npz", *(f"stage_{i}.npz" for i in range(1, 7)))
    else:
        files = ("benchmark_report.json", "gpt_benchmark_report.json", "benchmarks.png", "gpt_benchmarks.png")
    # create_app resolves None relative to the checkout.
    return name if any((Path(name) / file).is_file() for file in files) else None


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
    from neurogenesis.server.app import create_app

    uvicorn.run(
        create_app(checkpoint_dir=args.checkpoint_dir, results_dir=args.results_dir),
        host=args.host,
        port=args.port,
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
    print(f"Exported NeuroGenesis checkpoint snapshot -> {out}")
    return 0


def cmd_gpt_play(args: argparse.Namespace) -> int:
    from neurogenesis.transformer.reasoning import play_with_things, things_played_with
    from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

    ckpt = Path(args.checkpoint_dir) / "gpt_latest.npz"
    if not ckpt.exists():
        print(f"Spiking GPT checkpoint not found at {ckpt}. Run `python -m neurogenesis gpt-train` first.", file=sys.stderr)
        return 1
    gpt = SpikingCorticalTransformer.load_checkpoint(ckpt)
    lived = play_with_things(gpt, gpt.seed)
    gpt.save_checkpoint(ckpt)
    print(f"Watched {len(lived)} events happen to: {', '.join(things_played_with(gpt.seed))}")
    return 0


def cmd_gpt_train(args: argparse.Namespace) -> int:
    from neurogenesis.transformer.curriculum import everything_on, pretrain_neurogenesis_gpt

    options = everything_on(args.seed) if args.everything else {
        "reuse_sensory_checkpoint": not args.from_scratch, "learned_attention": args.learned_attention,
    }
    if args.learned_operations:
        options.update(learned_attention=True, learned_operations=True)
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
    from neurogenesis.brain.notebook import Notebook
    from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

    ckpt = Path(args.checkpoint_dir) / "gpt_latest.npz"
    if not ckpt.exists():
        print(f"Spiking GPT checkpoint not found at {ckpt}. Run `python -m neurogenesis gpt-train` first.", file=sys.stderr)
        return 1
    gpt = SpikingCorticalTransformer.load_checkpoint(ckpt)
    if args.notebook:
        gpt.notebook = Notebook(args.notebook)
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


def cmd_words(args: argparse.Namespace) -> int:
    from neurogenesis.language.word_store import WordStore, real_words

    lexicon, store = real_words()[: args.known], WordStore()
    for i in range(0, len(lexicon), 100):
        store.learn(lexicon[i:i + 100])
    print(f"{len(store.words)} words heard, {len(lexicon)} of them explained; {store.n_neurons} neurons, {store.n_synapses} synapses")
    for text in args.lookup:
        words = "".join(c if "a" <= c <= "z" else " " for c in text.lower()).split()
        if len(words) > 1:
            print(f"{text}: {store.name([words])[0] or 'nothing comes to mind'}")
            continue
        if not words:
            print(f"{text}: not a word")
            continue
        heard = store.hear(words)[0]
        if heard is None:
            guess = store.hear(words, certain_only=False)[0]
            print(f"{text}: new to me" + (f", did you mean {guess}?" if guess else ""))
        else:
            print(f"{text}: " + (", ".join(sorted(store.describe([heard])[0])) or "heard, but never explained"))
    return 0


def cmd_gpt_speak(args: argparse.Namespace) -> int:
    import numpy as np

    from neurogenesis.speaking.lessons import ACTS
    from neurogenesis.speaking.narrator import Narrator, learn_to_speak
    from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, sense_object
    from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
    from neurogenesis.world.sensory_world import CORE_CONCEPTS, EmbodiedWorld

    ckpt = Path(args.checkpoint_dir) / "gpt_latest.npz"
    if not ckpt.exists():
        print(f"Spiking GPT checkpoint not found at {ckpt}. Run `python -m neurogenesis gpt-train --everything` first.", file=sys.stderr)
        return 1
    rng = np.random.default_rng(args.seed or None)
    things = [(w, int(n or 1)) for w, _, n in (t.partition("*") for t in args.things[:4])] or [
        (str(w), 1) for w in rng.choice(CORE_CONCEPTS, 3, replace=False)]
    unknown = [w for w, _ in things if w not in CORE_CONCEPTS]
    if unknown:
        print(f"It has never met {', '.join(unknown)}. It knows {', '.join(CORE_CONCEPTS)}.", file=sys.stderr)
        return 1
    model = SpikingCorticalTransformer.load_checkpoint(ckpt)
    print("Learning to build sentences (about a minute) ...")
    narrator = Narrator(model, learn_to_speak(model))
    world = EmbodiedWorld(seed=int(rng.integers(1 << 30)))
    narrator.look_around([{**sense_object(world, w, CONDITIONS["clear"], rng), "count": n} for w, n in things])
    for sentence in narrator.tell([(str(rng.choice(ACTS)), i, bool(rng.random() < 0.5)) for i in range(len(things))]):
        print(sentence)
    return 0


def cmd_gpt_parent(args: argparse.Namespace) -> int:
    from neurogenesis.family.benchmark import examine
    from neurogenesis.family.parent import Child

    child, shown = Child(args.seed, args.way), 4
    ages = [0, *[a for a in (100, 200, 400, 800, 1600, 3200) if a < args.sentences], args.sentences]
    for start, end in zip(ages, ages[1:]):
        for i in range(start, end):
            x = child.exchange()
            if i >= end - shown:
                print(x)
        can = examine(child.speaker, args.seed)
        print(f"-- after {end} sentences it says {100 * can['everyday sentences']:.0f}% of new sentences without a mistake, "
              f"and {100 * can['special pasts']:.0f}% of pasts like \"went\"\n")
    return 0


DEFAULT_EAR = "/tmp/neurogenesis_speech/ears/ear_1.npz"
NO_EAR = "No ear found at {}. `python -m neurogenesis.hearing.benchmark` raises some in /tmp/neurogenesis_speech/ears."


def _with_library(talk: Any, saved: Path, more_books: bool) -> Any:
    """The same brain with an encyclopedia at hand, and with what it found there on earlier days."""
    from neurogenesis.library.encyclopedia import CACHE, MORE_BOOKS, Encyclopedia
    from neurogenesis.library.learning import learn_to_look_up, learn_to_read
    from neurogenesis.library.looking_up import LookingUp
    from neurogenesis.library.reader import Reader, shelf_names

    print("Getting the library ready (only the first time: downloads of about 900 MB and about half an hour, or 13 GB, two hours and 16 GB of disk with --more-books) ...")
    shelves = [Encyclopedia(f) for f in (MORE_BOOKS if more_books else [CACHE])]
    kept = CACHE / f"reader_{shelf_names([s.folder for s in shelves])}.npz"
    if not kept.exists():
        learn_to_read(shelves).save(kept)
    reader, ear = Reader.load(kept, shelves), talk.conversation.listener
    if saved.with_suffix(".elsewhere.npz").exists():
        return LookingUp.load(saved, talk, ear, reader)
    return learn_to_look_up(talk, ear, shelves, reader=reader)


def _incomplete_skill(saved: Path, args: argparse.Namespace) -> Optional[tuple[Path, Path]]:
    """Return a surviving file and a missing partner before retraining would replace it."""
    groups = []
    if args.stories:
        groups.append(((".teller.npz", ".request.npz"), ()))
    if args.every_skill and args.photos:
        groups.append(((".photos.npz", ".photos.asking.npz"), (".photos.talker.npz",)))
    if args.library:
        # Old lookup circuits can predate saved findings. A saved finding
        # requires both the list and its weights as well as the circuit.
        findings = (".findings.npz", ".findings.json")
        groups.append(((".elsewhere.npz",), (*findings, ".days.json")))
        groups.append((findings, ()))
    for required, optional in groups:
        files = [saved.with_suffix(s) for s in (*required, *optional)]
        surviving = next((p for p in files if p.exists()), None)
        if surviving is not None:
            for path in files[:len(required)]:
                if not path.is_file():
                    return surviving, path
    return None


def cmd_gpt_talk(args: argparse.Namespace) -> int:
    from neurogenesis.brain.notebook import Notebook
    from neurogenesis.conversation.conversation import learn_to_converse
    from neurogenesis.family.talk import Talk, raise_speaker
    from neurogenesis.language.listening import Listening
    from neurogenesis.mind.mind import Mind, learn_everything
    from neurogenesis.mind.recalling import learn_to_recall
    from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
    from neurogenesis.world.home_world import HomeWorld

    ckpt = Path(args.checkpoint_dir) / "gpt_latest.npz"
    saved = Path(args.memory)
    ear_path = Path(args.ear or DEFAULT_EAR)
    if (args.ear or args.voices) and not ear_path.is_file():
        print(NO_EAR.format(ear_path), file=sys.stderr)
        return 1
    # np.savez_compressed appends .npz. Use the same stem for every
    # companion file and look for that archive before training again.
    if not saved.name.endswith(".npz") and not saved.exists():
        saved = Path(f"{saved}.npz")
    if saved.is_dir():
        print(f"--memory needs a file name, got the directory {saved}", file=sys.stderr)
        return 1
    # Check the selected model before starting a background corpus download.
    resume = saved.exists()
    if resume:
        if not saved.with_suffix(".talk.npz").is_file():
            print(f"{saved} has no companion conversation file. Choose a different --memory.", file=sys.stderr)
            return 1
        has_skills = saved.with_suffix(".mind.npz").is_file()
        if has_skills and args.save and not args.every_skill:
            print(f"{saved} has saved skills. Use --every-skill or save to a separate --memory.", file=sys.stderr)
            return 1
        if args.every_skill and not has_skills:
            print(f"{saved} has no saved skills. Choose a separate --memory for --every-skill.", file=sys.stderr)
            return 1
        if args.save and (incomplete := _incomplete_skill(saved, args)):
            found, missing = incomplete
            print(f"Found {found} without {missing}. Restore the file or choose a separate --memory.", file=sys.stderr)
            return 1
    else:
        # The session is a family of files. Protect earlier memories even
        # when a partial copy is missing the main archive and both indexes.
        suffixes = [".talk.npz", ".mind.npz", ".sensory.npz"]
        if args.save:
            suffixes.extend(f".{part}.npz" for part in (
                "family", "consequences", "diary", "tools", "checking", "acting", "choosing",
                "photos", "photos.asking", "photos.talker", "words", "together", "order", "kinds",
                "speech", "teller", "request",
                "elsewhere", "findings",
            ))
            suffixes.extend((".happenings.json", ".days.json", ".findings.json"))
        for suffix in suffixes:
            companion = saved.with_suffix(suffix)
            if companion.exists():
                print(f"Found {companion} without {saved}. Restore the archive or choose a separate --memory.", file=sys.stderr)
                return 1
        if not ckpt.is_file():
            print(f"No checkpoint at {ckpt}. Run gpt-train --everything in this checkpoint directory first.", file=sys.stderr)
            return 1
    try:
        if resume:
            mind = Mind.load(saved, home=HomeWorld.large(0).copy(7)) if args.every_skill else None
            talk = Talk.load(saved, mind)
        else:
            model = SpikingCorticalTransformer.load_checkpoint(ckpt)
    except (OSError, EOFError, BadZipFile, KeyError, TypeError, ValueError) as error:
        source = f"--memory {saved}" if resume else ckpt
        print(f"Could not load {source}: {error}", file=sys.stderr)
        return 1
    if not resume and not model.learned_attention:
        print(f"{ckpt} uses wired attention. Conversation needs gpt-train --learned-attention or --everything.",
              file=sys.stderr)
        return 1
    listening = None
    if not args.no_listen and not saved.with_suffix(".together.npz").exists():
        listening = Listening()
        if not listening.done:
            print("Meanwhile it listens to 4.3 million words of real speech to children (only this once: a download of 29 MB, then about two and a half minutes).")
    if resume:
        if args.every_skill and talk.conversation.recaller is None:
            learn_to_recall(talk.conversation)          # saved before it could be asked what was said on other days
    elif args.every_skill:
        print("Learning to talk, wish, foresee, use tools and find its way about a home (a few minutes) ...")
        talk = Talk(learn_everything(model), raise_speaker())
    else:
        print("Learning to hold conversations (about three minutes, or half of that with --set-phrases) ...")
        talk = Talk(learn_to_converse(model, own_sentences=not args.set_phrases), raise_speaker())
    if args.stories:
        from neurogenesis.speaking.recount import Telling

        if not Telling.kept_at(saved):
            print("Learning to tell longer stories (about two minutes; --no-stories leaves it out) ...")
        talk = Telling.around(talk, saved)
    conversation = talk.conversation
    if args.dictionary:
        from neurogenesis.language.dictionary import Dictionary

        conversation.dictionary = Dictionary()
    if conversation.words is None and args.words:
        from neurogenesis.language.word_store import taught_store

        kept = saved.with_name(f"words_{args.words}.npz")
        if not kept.exists():
            print(f"Learning {args.words} real words, only this once (about a minute for 10000) ...")
        conversation.words = taught_store(kept, args.words)
    if args.notebook:
        conversation.model.notebook = Notebook(args.notebook)
    if args.photos and args.every_skill and conversation.photos is None:
        from neurogenesis.photos.asking import PhotoTalk

        print("Learning to talk about what it sees in photos (about two minutes) ...")
        conversation.photos = PhotoTalk.raised_on(Path(args.photos), conversation.listener, 0)
    sees = getattr(conversation, "photos", None) is not None
    if sees:
        print('"/photo dog.jpg" shows it a photo, or several; then ask "what do you see ?" or "is there a dog ?", or say "this is a zorp .". "/photo" alone takes them away.')
    if args.library:
        talk = _with_library(talk, saved, args.more_books)
        print('Ask it about the world at large, such as "what is the national flower of nepal ?", then "how do you know ?". If it is wrong, say "no , it is ...".')
    if args.every_skill:
        print('It can also do this: "i soak the pillow .", "why is it wet ?", "i want to drink something cold ."')
        print('And it remembers on other days what you said: "is the pillow wet ?", "what did i tell you yesterday ?", "who kicked the bell ?"')
    mouth = None
    if args.ear or args.voices:
        from neurogenesis.hearing.corpus import SpokenWords
        from neurogenesis.hearing.ear import Ear
        from neurogenesis.hearing.talk import UNSURE, Mouth, SpokenTalk

        ear = Ear.load(ear_path)
        ear.UNSURE = UNSURE
        mouth, spoken = Mouth(ear, SpokenWords(args.voices) if args.voices else None), SpokenTalk(ear, talk)
        print("Type _ for a word you say into the microphone, or name a recording (bell.wav).")
        if args.voices:
            print("The other words are said by strangers. When it asks for a word, press Enter to have it said again.")
    print('Say something, such as "there is a bell and a pillow .", then "which one is loud ?".')
    print('Or tell it what somebody did, such as "the girl found a coin yesterday .". If it says that wrongly, say "no , the girl found a coin yesterday .".')
    if args.stories:
        print('Ask for all of it with "tell me everything .", "tell me all about the bell .", "what happened ?" or "what did i tell you ?".')
    print('If it gets you wrong, say it again: "in other words , ...". "good night" lets it sleep and starts a new day; an empty line stops.')
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        if listening is not None:
            waited = not listening.done
            kinds, together = listening.heard()
            if kinds is not None and conversation.listener.word_kinds is None:
                conversation.listener.word_kinds = kinds
            if together is not None and conversation.together is None:
                conversation.together = together
            if listening.failed is not None:
                print(f"(It could not listen to real speech: {listening.failed}. It goes on without.)", file=sys.stderr)
            elif waited and listening.done:
                print("(It has finished listening to real speech.)")
            if listening.done:
                listening = None
        if line.lower().strip(" .!") == "good night":
            talk.sleep()
            print("good morning .")
            continue
        if sees and line.split()[0] == "/photo":
            import numpy as np

            from neurogenesis.world.photo_world import shrink

            files = [Path(x) for x in line.split()[1:5]]
            missing = [str(x) for x in files if not x.is_file()]
            if missing:
                print(f"(There is no {', '.join(missing)}.)")
            elif files:
                conversation.look_at(np.stack([shrink(x.read_bytes()) for x in files]))
            else:
                talk.start_over()
            continue
        who = conversation if sees and conversation.photos.fits is not None else talk      # with photos in view, no stories
        if mouth is None:
            print(who.say(line).text)
            continue
        spoken.conversation = who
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
    if listening is not None and listening.still():
        print("It goes on listening to real speech, and will be ready next time.")
    if args.save:
        talk.sleep()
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


def cmd_grammar(args: argparse.Namespace) -> int:
    from neurogenesis.language.listener import raise_listener
    from neurogenesis.language_test.models import words_of

    print(f"Listening to {args.heard} real sentences said to children (about {max(1, args.heard // 3500)} min, after a download of 21 MB) ...")
    circuit = raise_listener(args.seed, args.heard)
    print('Type a sentence, such as "the dogs that i like is big ." Higher numbers sound more wrong. Empty line to stop.')
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        heard = circuit.word_by_word(tuple(words_of(line)))
        print("  ".join(f"{w} {'?' if s is None else format(s, '.1f')}" for w, s in heard))
        print(f"sounds wrong by {sum(s for _, s in heard if s is not None):.1f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="neurogenesis",
        description="NeuroGenesis: Developmental Event-Driven Spiking Brain & Spiking Cortical Transformer (Sensory-First, One-at-a-Time Firing)",
    )
    p.add_argument("--checkpoint-dir", help="Directory for stage checkpoints (default: checkpoints, with checkout fallback for serve)")
    p.add_argument("--results-dir", help="Directory for benchmark outputs (default: results, with checkout fallback for serve)")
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

    p_exp = sub.add_parser("export-web", help="Export a sensory checkpoint as a static HTML snapshot and JSON bundle")
    p_exp.add_argument("--out", default="results/neurogenesis_studio.html")
    p_exp.set_defaults(func=cmd_export_web)

    p_gt = sub.add_parser("gpt-train", help="Pretrain NeuroGenesis-GPT (Stages 1-7 developmental Spiking Transformer)")
    p_gt.add_argument("--seed", type=int, default=42)
    p_gt.add_argument("--epochs", type=int, default=2)
    p_gt.add_argument("--from-scratch", action="store_true", help="Retrain Stages 1-6 sensory brain instead of reusing checkpoint")
    p_gt.add_argument("--size", type=int, default=1, help="How many times larger to grow the sensory brain")
    p_gt.add_argument("--learned-attention", action="store_true", help="Learn what describing words refer to instead of wiring it in")
    p_gt.add_argument("--learned-operations", action="store_true",
                      help="Experimentally learn effects of words like 'not' from pointing (implies --learned-attention)")
    p_gt.add_argument("--everything", action="store_true", help="Raise a new brain with every improvement: busy films, close-ups, learned word meanings")
    p_gt.set_defaults(func=cmd_gpt_train)

    p_gb = sub.add_parser("gpt-benchmark", help="Run 4-way NeuroGenesis-GPT vs CausalMiniGPT scientific benchmark")
    p_gb.add_argument("--seed", type=int, default=42)
    p_gb.set_defaults(func=cmd_gpt_benchmark)

    p_gk = sub.add_parser("gpt-think", help="Run multi-step sensory thinking & autoregressive generation on a prompt")
    p_gk.add_argument("--prompt", type=str, required=True, help="Natural-language scene & query prompt")
    p_gk.add_argument("--notebook", default=None, help="JSON notebook to look things up in when unsure")
    p_gk.set_defaults(func=cmd_gpt_think)

    p_gplay = sub.add_parser("gpt-play", help="Let the saved brain find out what heating, cooling, soaking and dropping do (10 s)")
    p_gplay.set_defaults(func=cmd_gpt_play)

    p_gteach = sub.add_parser("gpt-teach", help="Teach a novel unseen concept to NeuroGenesis-GPT online (zero retraining)")
    p_gteach.add_argument("--word", type=str, required=True, help="Novel concept word (e.g. orange, soup, glass)")
    p_gteach.add_argument("--exposures", type=int, default=6)
    p_gteach.add_argument("--sleep", action="store_true")
    p_gteach.add_argument("--save", action="store_true")
    p_gteach.add_argument("--prompt", type=str, default=None, help="Optional zero-shot reasoning prompt to test immediately")
    p_gteach.set_defaults(func=cmd_gpt_teach)

    p_words = sub.add_parser("words", help="Teach a fresh word store common English words, then look some up")
    p_words.add_argument("lookup", nargs="+", help="A word to describe, or several in quotes to be named, e.g. lemon 'yellow citrus fruit'")
    p_words.add_argument("--known", type=int, default=5000, help="How many words to teach it first")
    p_words.set_defaults(func=cmd_words)

    p_speak = sub.add_parser("gpt-speak", help="Let the brain tell in its own sentences what it senses and does")
    p_speak.add_argument("things", nargs="*", help="What is there, such as: apple coffee*1 bell*3 (default: a random scene)")
    p_speak.add_argument("--seed", type=int, default=0)
    p_speak.set_defaults(func=cmd_gpt_speak)

    p_talk = sub.add_parser("gpt-talk", help="Hold a conversation with a brain raised by gpt-train --everything")
    p_talk.add_argument("--no-stories", dest="stories", action="store_false", help="Do not learn to tell everything it knows in longer sentences")
    p_talk.add_argument("--photos", metavar="BRAIN", help="With --every-skill: give it the sight that `photos.tell --raise BRAIN` learned, to talk about photos")
    p_talk.add_argument("--every-skill", action="store_true", help="One brain with every skill (keep it in another --memory)")
    p_talk.add_argument("--notebook", default=None, help="JSON notebook to write in, and to look things up in when unsure")
    p_talk.add_argument("--library", action="store_true", help="An offline encyclopedia (Simple English Wikipedia) to look things up in")
    p_talk.add_argument("--more-books", action="store_true", help="With --library: also the longer articles of the full Wikipedia and 14 million sentences about science")
    p_talk.add_argument("--dictionary", action="store_true", help="Let it look up words it does not know instead of asking")
    p_talk.add_argument("--save", action="store_true", help="Keep the words and things it learned for next time")
    p_talk.add_argument("--no-listen", action="store_true", help="Do without real speech, which tells it how words are used that no lesson had")
    p_talk.add_argument("--memory", default="talks/latest.npz", help="Conversation file (.npz), separate for --every-skill")
    p_talk.add_argument("--words", type=int, default=10000, help="How many real words it knows from descriptions (0 for none)")
    p_talk.add_argument("--set-phrases", action="store_true", help="Answer in the few sentences it learned whole, instead of building its own")
    p_talk.add_argument("--ear", help="Listen with this ear, kept by the hearing benchmark: words may be spoken, and it asks for those it did not catch")
    p_talk.add_argument("--voices", nargs="?", const="/tmp/neurogenesis_speech", help="Have strangers from the prepared recordings in this folder say what you type")
    p_talk.set_defaults(func=cmd_gpt_talk)

    p_hear = sub.add_parser("hear", help="Which words are said in recordings (.wav, about a second with one word in the middle)")
    p_hear.add_argument("recordings", nargs="+")
    p_hear.add_argument("--ear", default=DEFAULT_EAR, help="An ear kept by the hearing benchmark")
    p_hear.set_defaults(func=cmd_hear)

    p_grammar = sub.add_parser("grammar", help="Raise a brain on real sentences and hear how wrong a sentence sounds to it")
    p_grammar.add_argument("--heard", type=int, default=20000, help="Sentences it hears first")
    p_grammar.add_argument("--seed", type=int, default=0)
    p_grammar.set_defaults(func=cmd_grammar)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("benchmark", "gpt-benchmark") and importlib.util.find_spec("matplotlib") is None:
        print(f"{args.command} needs matplotlib for its report. Run python -m pip install matplotlib or install the dev extra.",
              file=sys.stderr)
        return 1
    if args.checkpoint_dir is None:
        args.checkpoint_dir = _default_directory(args.command, "checkpoints")
    if args.results_dir is None:
        args.results_dir = _default_directory(args.command, "results")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
