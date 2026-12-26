"""
FastAPI Backend for NeuroGenesis Brain Studio.

Exposes the live 932-neuron continuous-time event-driven spiking brain over REST JSON,
returning exact chronological one-neuron-at-a-time spike traces, top-down cross-modal
mental imagery, developmental stage switching (Stages 1-6), online few-shot neurogenesis,
offline sleep consolidation, cortical lesion simulation, and benchmark telemetry.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from neurogenesis.brain.connectome import DEVELOPMENTAL_STAGES, NeuroGenesisBrain
from neurogenesis.engine.encoders import SOUND_DIMS, TASTE_DIMS, TOUCH_DIMS
from neurogenesis.export_web import studio_web_dir
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import (
    ALL_CONCEPTS,
    ATTRIBUTE_WORDS,
    CONCEPT_SPECS,
    CORE_CONCEPTS,
    NOVEL_CONCEPTS,
    EmbodiedWorld,
)


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class StageRequest(BaseModel):
    stage_id: int = Field(..., ge=1, le=6)


class PerceiveRequest(BaseModel):
    concept: Optional[str] = None
    modalities: Optional[List[str]] = None
    image: Optional[List[List[List[float]]]] = None
    touch: Optional[List[float]] = None
    taste: Optional[List[float]] = None
    sound: Optional[List[float]] = None
    words: Optional[List[str]] = None
    t_max: float = Field(92.0, ge=15.0, le=180.0)


class TeachRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=28)
    from_novel: Optional[str] = None
    image: Optional[List[List[List[float]]]] = None
    touch: Optional[List[float]] = None
    taste: Optional[List[float]] = None
    sound: Optional[List[float]] = None
    attributes: Optional[List[str]] = None
    n_exposures: int = Field(6, ge=1, le=20)
    sleep_after: bool = True


class SleepRequest(BaseModel):
    cycles: int = Field(2, ge=1, le=6)


class LesionRequest(BaseModel):
    fraction: float = Field(..., ge=0.0, le=0.5)
    seed: int = 42


class GptThinkRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=300)
    max_gen_tokens: int = Field(13, ge=4, le=14)


class GptTeachRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=28)
    n_exposures: int = Field(6, ge=1, le=15)
    run_sleep: bool = False


# ---------------------------------------------------------------------------
# Stateful Runtime Manager
# ---------------------------------------------------------------------------


class BrainStudioRuntime:
    """Manages loaded developmental stage checkpoints, live working brain, Spiking GPT, and world."""

    def __init__(self, checkpoint_dir: Path, results_dir: Path):
        self.checkpoint_dir = checkpoint_dir
        self.results_dir = results_dir
        self.world = EmbodiedWorld(seed=42)
        self.stage_brains: Dict[int, NeuroGenesisBrain] = {}
        self.active_stage: int = 6
        self.lesion_fraction: float = 0.0
        self.lesioned_indices: List[int] = []
        self._base_gpt: Optional[SpikingCorticalTransformer] = None
        self.gpt: Optional[SpikingCorticalTransformer] = None

        self._load_checkpoints()
        self.brain: NeuroGenesisBrain = self._clone_stage(self.active_stage)
        self._neuron_meta: List[Tuple[str, str, bool]] = self._build_neuron_meta()
        self._load_gpt_checkpoint()

    def _load_checkpoints(self) -> None:
        for sid in range(1, 7):
            p = self.checkpoint_dir / f"stage_{sid}.npz"
            if p.exists():
                br = NeuroGenesisBrain.load(p)
                self._seed_episodic_buffer(br)
                self.stage_brains[sid] = br
        if not self.stage_brains:
            latest = self.checkpoint_dir / "latest.npz"
            if latest.exists():
                br = NeuroGenesisBrain.load(latest)
                self._seed_episodic_buffer(br)
                self.stage_brains[max(1, br.current_stage)] = br
            else:
                br = NeuroGenesisBrain(seed=42)
                self.stage_brains[1] = br
        self.active_stage = max(self.stage_brains.keys())

    def _seed_episodic_buffer(self, brain: NeuroGenesisBrain) -> None:
        if not brain.episodic_buffer and brain.current_stage >= 5:
            for c in CORE_CONCEPTS:
                can = self.world.canonical(c)
                brain.episodic_buffer.append({
                    "concept": c,
                    "image": can.image.copy(),
                    "touch": can.touch.copy(),
                    "taste": can.taste.copy(),
                    "sound": can.sound.copy(),
                    "words": tuple(can.words),
                })

    def _clone_stage(self, stage_id: int) -> NeuroGenesisBrain:
        if stage_id not in self.stage_brains:
            raise HTTPException(
                status_code=404,
                detail=f"Stage {stage_id} checkpoint not loaded. Available: {sorted(self.stage_brains.keys())}",
            )
        return copy.deepcopy(self.stage_brains[stage_id])

    def _build_neuron_meta(self) -> List[Tuple[str, str, bool]]:
        meta: List[Tuple[str, str, bool]] = [("", "", False)] * self.brain.net.n_neurons
        for pop_name in self.brain.net.pop_order:
            pop = self.brain.net.populations[pop_name]
            for idx in range(pop.start_idx, pop.end_idx):
                meta[idx] = (pop.name, pop.region, pop.is_inhibitory)
        return meta

    def set_stage(self, stage_id: int) -> Dict[str, Any]:
        self.brain = self._clone_stage(stage_id)
        self.active_stage = stage_id
        self.lesion_fraction = 0.0
        self.lesioned_indices = []
        return self.info_payload()

    def reset_active_stage(self) -> Dict[str, Any]:
        return self.set_stage(self.active_stage)

    def apply_lesion(self, fraction: float, seed: int = 42) -> Dict[str, Any]:
        self.brain.net.is_lesioned[:] = 0
        self.lesion_fraction = float(fraction)
        self.lesioned_indices = []
        if fraction > 0.0:
            rng = np.random.default_rng(seed)
            vit_sl = self.brain.net.populations["V_IT"].slice
            mac_sl = self.brain.net.populations["MAC_HUB"].slice
            pool = np.concatenate([
                np.arange(vit_sl.start, vit_sl.stop),
                np.arange(mac_sl.start, mac_sl.stop),
            ])
            k = int(round(len(pool) * fraction))
            chosen = rng.choice(pool, size=k, replace=False)
            self.brain.net.is_lesioned[chosen] = 1
            self.lesioned_indices = [int(x) for x in chosen]
        return {
            "lesion_fraction": self.lesion_fraction,
            "lesioned_count": len(self.lesioned_indices),
        }

    def info_payload(self) -> Dict[str, Any]:
        pops = []
        for pname in self.brain.net.pop_order:
            p = self.brain.net.populations[pname]
            pops.append({
                "name": p.name,
                "region": p.region,
                "start": p.start_idx,
                "size": p.size,
                "is_inhibitory": p.is_inhibitory,
                "is_input": p.is_input,
            })
        stages = [
            {
                "stage_id": st.stage_id,
                "name": st.name,
                "age_label": st.age_label,
                "description": st.description,
                "active_modalities": list(st.active_modalities),
                "available": st.stage_id in self.stage_brains,
            }
            for st in DEVELOPMENTAL_STAGES
        ]
        return {
            "summary": self.brain.summary(),
            "active_stage": self.active_stage,
            "lesion_fraction": self.lesion_fraction,
            "lesioned_count": len(self.lesioned_indices),
            "stages": stages,
            "populations": pops,
            "dimensions": {
                "touch": list(TOUCH_DIMS),
                "taste": list(TASTE_DIMS),
                "sound": list(SOUND_DIMS),
                "attributes": list(ATTRIBUTE_WORDS),
            },
        }

    def concepts_payload(self) -> Dict[str, Any]:
        items = []
        for name in ALL_CONCEPTS:
            spec = CONCEPT_SPECS[name]
            can = self.world.canonical(name)
            items.append({
                "name": spec.name,
                "category": spec.category,
                "description": spec.description,
                "is_novel": spec.is_novel,
                "attributes": list(spec.attributes),
                "touch": [round(float(x), 3) for x in can.touch],
                "taste": [round(float(x), 3) for x in can.taste],
                "sound": [round(float(x), 3) for x in can.sound],
                "image": np.round(can.image, 3).tolist(),
            })
        return {
            "core_concepts": list(CORE_CONCEPTS),
            "novel_concepts": list(NOVEL_CONCEPTS),
            "concepts": items,
        }

    def perceive_payload(self, req: PerceiveRequest) -> Dict[str, Any]:
        img = tch = tst = snd = None
        words = list(req.words) if req.words else None

        if req.concept:
            key = req.concept.strip().lower()
            if key not in CONCEPT_SPECS:
                raise HTTPException(status_code=400, detail=f"Unknown concept '{req.concept}'")
            can = self.world.canonical(key)
            mods = set(req.modalities) if req.modalities is not None else {"vision", "touch", "taste", "sound"}
            if "vision" in mods:
                img = can.image
            if "touch" in mods:
                tch = can.touch
            if "taste" in mods:
                tst = can.taste
            if "sound" in mods:
                snd = can.sound
            if "language" in mods and not words:
                words = [key]

        # Explicit overrides from custom canvas/sliders/text input
        if req.image is not None:
            arr = np.asarray(req.image, dtype=np.float32)
            if arr.shape != (24, 24, 3):
                raise HTTPException(status_code=400, detail=f"image must have shape [24,24,3], got {arr.shape}")
            if arr.max() > 1.5:
                arr = arr / 255.0
            img = np.clip(arr, 0.0, 1.0)
        if req.touch is not None:
            if len(req.touch) != len(TOUCH_DIMS):
                raise HTTPException(status_code=400, detail=f"touch must have length {len(TOUCH_DIMS)}")
            tch = np.clip(np.asarray(req.touch, dtype=np.float32), 0.0, 1.0)
        if req.taste is not None:
            if len(req.taste) != len(TASTE_DIMS):
                raise HTTPException(status_code=400, detail=f"taste must have length {len(TASTE_DIMS)}")
            tst = np.clip(np.asarray(req.taste, dtype=np.float32), 0.0, 1.0)
        if req.sound is not None:
            if len(req.sound) != len(SOUND_DIMS):
                raise HTTPException(status_code=400, detail=f"sound must have length {len(SOUND_DIMS)}")
            snd = np.clip(np.asarray(req.sound, dtype=np.float32), 0.0, 1.0)

        pr = self.brain.perceive(
            image=img, touch=tch, taste=tst, sound=snd, words=words, t_max=req.t_max
        )
        sim = pr.sim

        # Build strictly chronological one-spike-at-a-time event trace
        events = []
        meta = self._neuron_meta
        for i in range(len(sim.spike_times)):
            nid = int(sim.spike_neurons[i])
            pop_name, region, is_inh = meta[nid]
            events.append({
                "idx": i,
                "t": round(float(sim.spike_times[i]), 4),
                "n": nid,
                "src": int(sim.spike_sources[i]),
                "pop": pop_name,
                "region": region,
                "inh": is_inh,
                "v": round(float(sim.spike_v[i]), 3),
                "th": round(float(sim.spike_theta[i]), 3),
            })

        return {
            "stage_id": pr.stage_id,
            "input_modalities": pr.input_modalities,
            "strictly_sequential": sim.is_strictly_sequential(),
            "simultaneous_count": int(sim.simultaneous_count),
            "total_spikes": sim.total_spikes,
            "active_neuron_count": sim.active_neuron_count,
            "n_neurons": sim.n_neurons,
            "active_neuron_fraction": round(sim.active_neuron_fraction, 4),
            "synaptic_ops": int(sim.synaptic_ops),
            "t_max": float(sim.t_max),
            "region_spike_counts": pr.region_spike_counts,
            "region_first_spike_ms": {
                k: (round(v, 3) if v is not None else None) for k, v in pr.region_first_spike_ms.items()
            },
            "region_active_fractions": {k: round(v, 4) for k, v in pr.region_active_fractions.items()},
            "predicted_nouns": [{"word": w, "confidence": round(float(s), 4)} for w, s in pr.predicted_nouns],
            "predicted_attributes": [{"word": w, "score": round(float(s), 4)} for w, s in pr.predicted_attributes],
            "input_image": np.round(img, 3).tolist() if img is not None else None,
            "imagined_image": np.round(pr.imagined_image, 3).tolist() if pr.imagined_image is not None else None,
            "imagined_touch": [round(float(x), 3) for x in pr.imagined_touch] if pr.imagined_touch is not None else None,
            "imagined_taste": [round(float(x), 3) for x in pr.imagined_taste] if pr.imagined_taste is not None else None,
            "imagined_sound": [round(float(x), 3) for x in pr.imagined_sound] if pr.imagined_sound is not None else None,
            "events": events,
        }

    # ---------------- Spiking Cortical Transformer (NeuroGenesis-GPT) ----------------
    def _load_gpt_checkpoint(self) -> None:
        gpt_ckpt = self.checkpoint_dir / "gpt_latest.npz"
        if gpt_ckpt.exists():
            try:
                self._base_gpt = SpikingCorticalTransformer.load_checkpoint(gpt_ckpt)
                self.gpt = copy.deepcopy(self._base_gpt)
            except Exception:
                self._base_gpt = None
                self.gpt = None

    def _ensure_gpt(self) -> SpikingCorticalTransformer:
        if self.gpt is None:
            self._load_gpt_checkpoint()
        if self.gpt is None:
            raise HTTPException(
                status_code=503,
                detail="NeuroGenesis-GPT checkpoint not found. Run `python -m neurogenesis gpt-train` first.",
            )
        return self.gpt

    def gpt_info_payload(self) -> Dict[str, Any]:
        if self.gpt is None:
            self._load_gpt_checkpoint()
        if self.gpt is None:
            return {"available": False}
        g = self.gpt
        return {
            "available": True,
            "total_neurons": g.total_neurons,
            "sensory_neurons": g.sensory_brain.net.n_neurons,
            "transformer_cortex_neurons": g.cortex.n_neurons,
            "total_synapses": g.total_synapses,
            "attention_heads": 6,
            "working_memory_slots": 4,
            "stage": g.stage,
            "sleep_cycles": g.sleep_cycles,
            "vocab_size": len(g.vocab),
            "known_nouns": sorted(g.sensory_brain.noun_word_to_slot.keys()),
            "dales_law_verified": bool(g.cortex.verify_dales_law()),
        }

    def gpt_think_payload(self, req: GptThinkRequest) -> Dict[str, Any]:
        g = self._ensure_gpt()
        res = g.think_and_generate(req.prompt, max_gen_tokens=req.max_gen_tokens)
        return {
            "prompt": res.prompt,
            "developmental_stage": res.developmental_stage,
            "wm_slots": [
                {
                    "slot_idx": s.slot_idx,
                    "entity_name": s.entity_name,
                    "noun_slot": s.noun_slot,
                    "imagined_image": np.round(s.imagined_image, 3).tolist() if s.imagined_image is not None else None,
                    "imagined_touch": [round(float(x), 3) for x in s.imagined_touch] if s.imagined_touch is not None else None,
                    "imagined_taste": [round(float(x), 3) for x in s.imagined_taste] if s.imagined_taste is not None else None,
                    "imagined_sound": [round(float(x), 3) for x in s.imagined_sound] if s.imagined_sound is not None else None,
                    "encoding_spikes": int(s.encoding_spikes),
                }
                for s in res.wm_slots
            ],
            "head_attention": res.head_attention,
            "slot_attention": res.slot_attention,
            "attended_slot": res.attended_slot,
            "attended_entity": res.attended_entity,
            "action_mode": res.action_mode,
            "thought_attributes": res.thought_attributes,
            "generated_tokens": res.generated_tokens,
            "generated_text": res.generated_text,
            "thought_image": np.round(res.thought_image, 3).tolist() if res.thought_image is not None else None,
            "thought_touch": [round(float(x), 3) for x in res.thought_touch] if res.thought_touch is not None else None,
            "thought_taste": [round(float(x), 3) for x in res.thought_taste] if res.thought_taste is not None else None,
            "thought_sound": [round(float(x), 3) for x in res.thought_sound] if res.thought_sound is not None else None,
            "total_spikes": res.total_spikes,
            "simultaneous_count": res.simultaneous_count,
            "strictly_sequential": res.strictly_sequential,
            "active_neuron_count": res.active_neuron_count,
            "total_neurons": res.total_neurons,
            "active_neuron_fraction": res.active_neuron_fraction,
            "synaptic_ops": res.synaptic_ops,
            "attention_trace": res.attention_trace,
            "generation_steps": res.generation_steps,
        }

    def gpt_teach_payload(self, req: GptTeachRequest) -> Dict[str, Any]:
        g = self._ensure_gpt()
        info = g.teach_concept_online(
            word=req.word,
            n_exposures=req.n_exposures,
            run_sleep=req.run_sleep,
        )
        return {"teach": info, "gpt_info": self.gpt_info_payload()}

    def gpt_reset_payload(self) -> Dict[str, Any]:
        if self._base_gpt is not None:
            self.gpt = copy.deepcopy(self._base_gpt)
        return self.gpt_info_payload()


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    checkpoint_dir: Optional[str | Path] = None,
    results_dir: Optional[str | Path] = None,
    web_dir: Optional[str | Path] = None,
) -> FastAPI:
    pkg_root = Path(__file__).resolve().parents[2]
    ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else pkg_root / "checkpoints"
    res_path = Path(results_dir) if results_dir is not None else pkg_root / "results"
    web_path = Path(web_dir) if web_dir is not None else studio_web_dir()

    runtime = BrainStudioRuntime(ckpt_path, res_path)

    app = FastAPI(
        title="NeuroGenesis Brain Studio API",
        version="1.0.0",
        description="Developmental Event-Driven Spiking Brain (Sensory-First, Strictly One-at-a-Time Neural Firing)",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.runtime = runtime

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "active_stage": runtime.active_stage,
            "n_neurons": runtime.brain.net.n_neurons,
            "n_synapses": runtime.brain.net.n_synapses,
            "dales_law_verified": runtime.brain.net.verify_dales_law(),
        }

    @app.get("/api/info")
    def info() -> Dict[str, Any]:
        return runtime.info_payload()

    @app.get("/api/concepts")
    def concepts() -> Dict[str, Any]:
        return runtime.concepts_payload()

    @app.get("/api/benchmarks")
    def benchmarks() -> Any:
        rep_file = runtime.results_dir / "benchmark_report.json"
        if not rep_file.exists():
            return JSONResponse({"available": False, "detail": "Run `python -m neurogenesis benchmark` first."})
        return JSONResponse({"available": True, "report": json.loads(rep_file.read_text())})

    @app.get("/api/benchmarks/figure")
    def benchmark_figure() -> FileResponse:
        fig_file = runtime.results_dir / "benchmarks.png"
        if not fig_file.exists():
            raise HTTPException(status_code=404, detail="Benchmark figure not generated yet.")
        return FileResponse(fig_file, media_type="image/png")

    @app.post("/api/stage")
    def set_stage(req: StageRequest) -> Dict[str, Any]:
        return runtime.set_stage(req.stage_id)

    @app.post("/api/perceive")
    def perceive(req: PerceiveRequest) -> Dict[str, Any]:
        return runtime.perceive_payload(req)

    @app.post("/api/teach")
    def teach(req: TeachRequest) -> Dict[str, Any]:
        img = tch = tst = snd = None
        attrs = list(req.attributes) if req.attributes else []
        if req.from_novel:
            key = req.from_novel.strip().lower()
            if key not in CONCEPT_SPECS:
                raise HTTPException(status_code=400, detail=f"Unknown template concept '{req.from_novel}'")
            can = runtime.world.canonical(key)
            img, tch, tst, snd = can.image, can.touch, can.taste, can.sound
            if not attrs:
                attrs = list(can.words[1:])
        if req.image is not None:
            arr = np.asarray(req.image, dtype=np.float32)
            if arr.max() > 1.5:
                arr = arr / 255.0
            img = np.clip(arr, 0.0, 1.0)
        if req.touch is not None:
            tch = np.clip(np.asarray(req.touch, dtype=np.float32), 0.0, 1.0)
        if req.taste is not None:
            tst = np.clip(np.asarray(req.taste, dtype=np.float32), 0.0, 1.0)
        if req.sound is not None:
            snd = np.clip(np.asarray(req.sound, dtype=np.float32), 0.0, 1.0)

        try:
            teach_info = runtime.brain.teach_concept(
                req.word,
                image=img,
                touch=tch,
                taste=tst,
                sound=snd,
                attributes=attrs,
                n_exposures=req.n_exposures,
                sleep_after=req.sleep_after,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Immediate verification perception on the newly taught word
        verify = runtime.perceive_payload(PerceiveRequest(words=[req.word.strip().lower()]))
        return {
            "teach": teach_info,
            "summary": runtime.brain.summary(),
            "word_imagery_verification": verify,
        }

    @app.post("/api/sleep")
    def sleep(req: SleepRequest) -> Dict[str, Any]:
        stats = runtime.brain.sleep_consolidate(n_replay_cycles=req.cycles)
        return {"sleep": stats, "summary": runtime.brain.summary()}

    @app.post("/api/lesion")
    def lesion(req: LesionRequest) -> Dict[str, Any]:
        return runtime.apply_lesion(req.fraction, seed=req.seed)

    @app.post("/api/reset")
    def reset() -> Dict[str, Any]:
        return runtime.reset_active_stage()

    # ---------------- NeuroGenesis-GPT Endpoints ----------------
    @app.get("/api/gpt/info")
    def gpt_info() -> Dict[str, Any]:
        return runtime.gpt_info_payload()

    @app.post("/api/gpt/think")
    def gpt_think(req: GptThinkRequest) -> Dict[str, Any]:
        return runtime.gpt_think_payload(req)

    @app.post("/api/gpt/teach")
    def gpt_teach(req: GptTeachRequest) -> Dict[str, Any]:
        return runtime.gpt_teach_payload(req)

    @app.post("/api/gpt/reset")
    def gpt_reset() -> Dict[str, Any]:
        return runtime.gpt_reset_payload()

    @app.get("/api/gpt/benchmarks")
    def gpt_benchmarks() -> Any:
        rep_file = runtime.results_dir / "gpt_benchmark_report.json"
        if not rep_file.exists():
            return JSONResponse({"available": False, "detail": "Run `python -m neurogenesis gpt-benchmark` first."})
        return JSONResponse({"available": True, "report": json.loads(rep_file.read_text())})

    @app.get("/api/gpt/benchmarks/figure")
    def gpt_benchmark_figure() -> FileResponse:
        fig_file = runtime.results_dir / "gpt_benchmarks.png"
        if not fig_file.exists():
            raise HTTPException(status_code=404, detail="GPT benchmark figure not generated yet.")
        return FileResponse(fig_file, media_type="image/png")

    if web_path.exists():
        app.mount("/static", StaticFiles(directory=str(web_path)), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(web_path / "index.html")

    return app
