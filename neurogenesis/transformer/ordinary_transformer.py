"""
An ordinary small transformer, raised on the brain's lessons. It is a yardstick, not a part of the brain.

It learns the usual way: one network, backpropagation, AdamW, every lesson gone over many times.
What it may learn from is what the brain gets (`pretrain_neurogenesis_gpt(**everything_on(seed))`):
the same number of sensations in the same order of senses, the same sentences said while an
object is pointed at, and the same descriptions. As it has no stages or wiring, it gets the
usual help instead: lessons are mixed, and an object in a sentence may be shown instead of named.
Tried on a tuning seed without gain: added noise, senses left out, shifted pictures, more dropout
or weight decay, other splits of the layers.

Pictures go through a small vision transformer; each object is one token in the sentence.
`OrdinaryTransformer` answers the same calls as `SpikingCorticalTransformer`, so the same
benchmarks run on both. Needs `pip install -e .[baseline]`.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from neurogenesis.training.curriculum import DEFAULT_STAGE_EPOCHS
from neurogenesis.transformer.curriculum import everything_on
from neurogenesis.transformer.episodes import (
    _ACTION_SURFACE, ACTION_MODES, VOCAB, ReasoningEpisode, _make_query_sentence, build_reasoning_datasets,
    decode_tokens, parse_prompt, tokenize_text,
)
from neurogenesis.transformer.spiking_transformer import _DESCRIBING_WORDS, QUESTION
from neurogenesis.transformer.word_learning import FIRST_KINDS_MIX, WordLesson, build_word_lessons
from neurogenesis.world.scene_world import FRAMES
from neurogenesis.world.sensory_world import ALL_CONCEPTS, ATTRIBUTE_WORDS

FEELINGS = {"touch": slice(0, 8), "taste": slice(8, 18), "sound": slice(18, 24)}
SENSES = ("image", *FEELINGS)
# Which senses are open at each stage of growing up, as in DEVELOPMENTAL_STAGES
STAGE_SENSES = {1: SENSES[:1], 2: SENSES[:2], 3: SENSES[:3], 4: SENSES, 5: SENSES}
PICTURE, PATCH = 48, 8
MAX_LEN, MAX_OBJECTS = 72, 4
LESSON_LEN = 40          # no lesson is longer
PAD, BOS, EOS, SEP, UNK = (VOCAB.index(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<SEP>", "<UNK>"))
NOUNS = frozenset(ALL_CONCEPTS)


@dataclass(frozen=True)
class Config:
    """The default has about as many parameters as the brain has synapses (366,918)."""
    width: int = 96
    heads: int = 4
    inner: int = 128
    eye_layers: int = 2
    layers: int = 3
    dropout: float = 0.1
    learning_rate: float = 2e-3
    weight_decay: float = 0.05
    batch: int = 64
    first_steps: int = 4000     # senses and pointing
    told_learning_rate: float = 5e-4
    told_steps: int = 1000      # the same, together with descriptions
    new_steps: int = 400        # practice after being told about a new object
    new_learning_rate: float = 1e-3
    new_share: float = 0.5      # of that practice about new objects, half of it about the latest
    rehearse: bool = True       # go over old lessons while learning a new object
    asks_below: float = 0.0     # asks what a thing is when it is less sure of the name than this


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------
def init_params(cfg: Config, n_words: int, seed: int) -> Dict[str, Any]:
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 200))
    d = cfg.width

    def normal(*shape, scale=0.02):
        return scale * jax.random.normal(next(keys), shape)

    def dense(a, b, scale=1.0):
        return {"w": normal(a, b, scale=scale / np.sqrt(a)), "b": jnp.zeros(b)}

    def block(n):
        out = 1.0 / np.sqrt(2 * n)
        return {"n1": jnp.ones(d), "qkv": dense(d, 3 * d), "out": dense(d, d, out),
                "n2": jnp.ones(d), "up": dense(d, cfg.inner), "down": dense(cfg.inner, d, out)}

    return {
        "words": normal(n_words, d), "places": normal(MAX_LEN, d),
        "patch": dense(PATCH * PATCH * 3, d), "patch_places": normal((PICTURE // PATCH) ** 2, d),
        "eye": [block(cfg.eye_layers) for _ in range(cfg.eye_layers)], "eye_norm": jnp.ones(d),
        "feel": dense(24, d), "present": normal(len(SENSES), d),
        "join_up": dense(d, d), "join_down": dense(d, d),
        "blocks": [block(cfg.layers) for _ in range(cfg.layers)], "norm": jnp.ones(d),
        "imagine": dense(d, 24),
    }


def _apply(p, x):
    return x @ p["w"] + p["b"]


def _norm(gain, x):
    return gain * x / jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def _drop(x, rate, key):
    if key is None or rate == 0.0:
        return x
    return x * jax.random.bernoulli(key, 1 - rate, x.shape) / (1 - rate)


def _blocks(blocks, x, cfg: Config, causal: bool, key):
    n, t, d = x.shape
    mask = jnp.tril(jnp.ones((t, t), bool)) if causal else jnp.ones((t, t), bool)
    for i, p in enumerate(blocks):
        k1, k2 = (None, None) if key is None else jax.random.split(jax.random.fold_in(key, i))
        q, k, v = jnp.split(_apply(p["qkv"], _norm(p["n1"], x)), 3, axis=-1)
        q, k, v = (a.reshape(n, t, cfg.heads, d // cfg.heads).transpose(0, 2, 1, 3) for a in (q, k, v))
        att = jnp.where(mask, q @ k.transpose(0, 1, 3, 2) / np.sqrt(d // cfg.heads), -1e9)
        x = x + _drop(_apply(p["out"], (jax.nn.softmax(att) @ v).transpose(0, 2, 1, 3).reshape(n, t, d)), cfg.dropout, k1)
        x = x + _drop(_apply(p["down"], jax.nn.gelu(_apply(p["up"], _norm(p["n2"], x)))), cfg.dropout, k2)
    return x


def sense_objects(params, cfg: Config, pictures, whose, feelings, present, key=None):
    """
    One vector per object. pictures (f, 48, 48, 3), whose (f, n) is 1 where a picture shows an
    object (several for a film), feelings (n, 24), present (n, 4) says which senses arrived.
    """
    f = len(pictures)
    side = PICTURE // PATCH
    x = pictures.reshape(f, side, PATCH, side, PATCH, 3).transpose(0, 1, 3, 2, 4, 5).reshape(f, side * side, -1)
    x = _blocks(params["eye"], _apply(params["patch"], 2 * x - 1) + params["patch_places"], cfg, False, key)
    seen = _norm(params["eye_norm"], x).mean(axis=1)
    seen = (whose.T @ seen) / jnp.maximum(whose.sum(axis=0), 1)[:, None]
    felt = jnp.concatenate([
        feelings[:, s] * present[:, i + 1: i + 2] for i, s in enumerate(FEELINGS.values())], axis=1)
    joined = seen * present[:, :1] + _apply(params["feel"], 2 * felt) + present @ params["present"]
    return joined + _apply(params["join_down"], jax.nn.gelu(_apply(params["join_up"], joined)))


def read(params, cfg: Config, words, shown, objects, key=None):
    """words (b, t); shown (b, t) is the index of the object shown at that place, or -1."""
    # One-hot products instead of indexing, whose gradient is slow on a CPU
    x = jax.nn.one_hot(words, len(params["words"])) @ params["words"] + params["places"][: words.shape[1]]
    x = x + jax.nn.one_hot(shown, len(objects)) @ objects   # -1 gives zeros
    return _norm(params["norm"], _blocks(params["blocks"], _drop(x, cfg.dropout, key), cfg, True, key))


def _loss(params, cfg: Config, b, key):
    k1, k2 = jax.random.split(key)
    objects = sense_objects(params, cfg, b["pictures"], b["whose"], b["feelings"], b["present"], k1)
    h = read(params, cfg, b["words"], b["shown"], objects, k2)
    logp = jax.nn.log_softmax(h[:, :-1] @ params["words"].T)
    said = -(logp * jax.nn.one_hot(b["words"][:, 1:], logp.shape[-1])).sum(axis=-1)
    words = (said * b["say"][:, 1:]).sum() / jnp.maximum(b["say"][:, 1:].sum(), 1)
    guess = jax.nn.sigmoid(_apply(params["imagine"], h[jnp.arange(len(h)), b["imagine_at"]]))
    imagined = ((guess - b["imagine"]) ** 2 * b["imagine_mask"]).sum() / jnp.maximum(b["imagine_mask"].sum(), 1)
    return words + 10.0 * imagined


def _optimizer(cfg: Config, peak: float, steps: int):
    rate = optax.warmup_cosine_decay_schedule(0.0, peak, max(1, min(200, steps // 10)), steps, 0.02 * peak)
    decays = partial(jax.tree_util.tree_map, lambda p: p.ndim > 1)
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(rate, weight_decay=cfg.weight_decay, mask=decays))


@partial(jax.jit, static_argnums=(2, 3, 4))
def _step(params, state, cfg: Config, peak: float, steps: int, batch, key):
    loss, grads = jax.value_and_grad(_loss)(params, cfg, batch, key)
    updates, state = _optimizer(cfg, peak, steps).update(grads, state, params)
    return optax.apply_updates(params, updates), state, loss


_sense = jax.jit(sense_objects, static_argnums=1)


@partial(jax.jit, static_argnums=1)
def _next_word(params, cfg: Config, words, shown, objects, at):
    return jax.nn.softmax(read(params, cfg, words, shown, objects)[0, at] @ params["words"].T)


# ---------------------------------------------------------------------------
# Lessons
# ---------------------------------------------------------------------------
@dataclass
class Sensation:
    concept: str
    senses: Dict[str, np.ndarray]          # any of SENSES; pictures are (frames, 48, 48, 3) in 0-255
    words: Tuple[str, ...] = ()            # heard meanwhile


@dataclass
class Lessons:
    """Everything there is to learn from, kept so that it can be gone over again."""
    sensations: List[Sensation]
    pointed: List[WordLesson]
    told: List[ReasoningEpisode] = field(default_factory=list)

    def __post_init__(self):
        self.of: Dict[str, List[Sensation]] = {}
        for s in self.sensations:
            self.of.setdefault(s.concept, []).append(s)


def as_picture(image: np.ndarray) -> np.ndarray:
    """A film, picture or 24x24 close-up as (frames, 48, 48, 3) in 0-255; close-ups get a plain surround."""
    film = np.asarray(image, dtype=np.float32)
    film = film[None] if film.ndim == 3 else film
    size = film.shape[1]
    if size < PICTURE:
        whole = np.empty((len(film), PICTURE, PICTURE, 3), dtype=np.float32)
        whole[:] = np.median(np.concatenate([film[:, 0], film[:, -1]], axis=1), axis=1)[:, None, None]
        at = (PICTURE - size) // 2
        whole[:, at:at + size, at:at + size] = film
        film = whole
    return (np.clip(film, 0, 1) * 255).round().astype(np.uint8)


def to_sensation(concept: str, senses: Dict[str, Any], words: Sequence[str] = ()) -> Sensation:
    kept = {k: as_picture(senses[k]) if k == "image" else np.asarray(senses[k], dtype=np.float32)
            for k in SENSES if senses.get(k) is not None}
    return Sensation(concept, kept, tuple(words))


def growing_up(seed: int) -> Lessons:
    """As many sensations, sentences and descriptions as a brain with everything on gets."""
    world, rng = everything_on(seed)["world"], np.random.default_rng(seed)
    sensations = []
    for stage, epochs in DEFAULT_STAGE_EPOCHS.items():
        for _ in range(epochs):
            for concept in rng.permutation(world.core_concepts):
                s = world.sample(str(concept), variation=0.85, sensory_noise=0.035)
                senses = {k: getattr(s, k) for k in STAGE_SENSES[stage]}
                sensations.append(to_sensation(s.concept, senses, s.words if stage == 5 else ()))
    told = build_reasoning_datasets(seed=seed)["train"]
    pointed = build_word_lessons(told, 6000, seed, FIRST_KINDS_MIX) + build_word_lessons(told, 3000, seed + 1)
    return Lessons(sensations, pointed, told)


# ---------------------------------------------------------------------------
# The learner
# ---------------------------------------------------------------------------
@dataclass
class Spoken:
    generated_text: str
    generated_tokens: List[str]
    attended_slot: int = -1
    action_mode: str = ""
    asked: bool = False
    sure: float = 1.0               # probability it gave to the name it says
    simultaneous_count: int = 0     # it has no spikes


@dataclass
class _Row:
    words: List[int]
    shown: Dict[int, Tuple[Sensation, Tuple[str, ...]]]   # place -> what is sensed there, by which senses
    say_from: int
    imagine: Optional[Sensation] = None                   # what to imagine at the last place


class OrdinaryTransformer:
    def __init__(self, cfg: Config = Config(), seed: int = 0, lessons: Optional[Lessons] = None):
        self.cfg, self.seed = cfg, seed
        self.lessons = lessons or growing_up(seed)
        special = ("<SHOWN>", "<POINT>", "<NAMES>", "<IMAGINE>")
        heard = {w for l in self.lessons.pointed for w in tokenize_text(l.question)}
        self.vocab = list(dict.fromkeys([*VOCAB, *special, *ACTION_MODES, "an", "object", "another", "what", *sorted(heard)]))
        self.ids = {w: i for i, w in enumerate(self.vocab)}
        self.params = init_params(cfg, len(self.vocab), seed)
        self.rng = np.random.default_rng(seed + 1)
        self.steps_done = 0
        self._new: List[Tuple[str, List[Tuple[str, str]]]] = []  # objects learned later, with (act, sentence)
        self.may_say: Dict[str, FrozenSet[str]] = {}   # act -> describing words it may use; by default any
        self._said: List[str] = []
        self._shown: Dict[int, Dict[str, Any]] = {}

    @property
    def n_parameters(self) -> int:
        return sum(p.size for p in jax.tree_util.tree_leaves(self.params))

    # ---- turning lessons into rows ----
    def _encode(self, text: str) -> List[int]:
        return [self.ids.get(w, UNK) for w in tokenize_text(text)]

    def _sensation(self, concept: str) -> Sensation:
        options = self.lessons.of[concept]
        return options[int(self.rng.integers(len(options)))]

    @staticmethod
    def _show(s: Sensation, only: Sequence[str] = SENSES) -> Tuple[Sensation, Tuple[str, ...]]:
        return s, tuple(k for k in only if k in s.senses)

    def _scene(self, scene: Sequence[str], said: str, shown_share: float = 0.5) -> Tuple[List[int], Dict[int, Any]]:
        """The scene as said, or with some or all objects shown instead of named (or both)."""
        how = self.rng.random()
        if how >= shown_share:
            return self._encode(said), {}
        together = " , another object" if " , " in said or len(scene) > 2 else " next to another object"
        named = how > 0.7 * shown_share
        words = tokenize_text(said if named else "i see an object" + together * (len(scene) - 1) + " .")
        ids, shown, k = [], {}, 0
        for w in words:
            ids.append(self.ids.get(w, UNK))
            if k < len(scene) and w == (scene[k] if named else "object"):
                shown[len(ids)] = self._show(self._sensation(scene[k]))
                ids.append(self.ids["<SHOWN>"])
                k += 1
        return ids, shown

    def _row(self, scene_ids: List[int], shown: Dict[int, Any], rest: str, answer: List[int]) -> _Row:
        rest_ids = self._encode(rest)
        # Now and then a word goes unheard, so that unfamiliar words do not throw it off
        rest_ids = [UNK if self.rng.random() < 0.03 else w for w in rest_ids]
        ids = [BOS, *scene_ids, *rest_ids, *answer]
        return _Row(ids, {p + 1: s for p, s in shown.items()}, 1 + len(scene_ids) + len(rest_ids) + 1)

    def _told_row(self, scene: Sequence[str], prompt: str, answer: str) -> _Row:
        first, rest = prompt.split(" .", 1)
        return self._row(*self._scene(scene, first + " ."), rest, [SEP, *self._encode(answer), EOS])

    def _pointed_row(self, l: WordLesson) -> _Row:
        ids, shown = self._scene(l.scene, f"i see a {' , a '.join(l.scene)} .", 0.2)
        rest = f"{l.question} ."
        if l.previous_slot is not None:
            named = not shown or l.scene[0] in (self.vocab[i] for i in ids)
            before = l.scene[l.previous_slot] if named else ("first", "second", "third", "last")[l.previous_slot] + " one"
            rest = f"i look at the {before} . {rest}"
        return self._row(ids, shown, rest, [self.ids[w] for w in ("<POINT>", l.scene[l.target_slot], l.action)])

    def _sensing_row(self, s: Sensation) -> _Row:
        """Say what is heard with a sensation, imagine a sensation from its name, or one sense from another."""
        how = self.rng.random()
        if how < 0.65 and s.words:
            if how < 0.25:
                answer = [SEP, *self._encode(f"it is a {s.concept} ."), EOS]
                return self._row([self.ids["<SHOWN>"]], {0: self._show(s)}, "what is it ?", answer)
            words = [self.ids[w] for w in (s.words[int(i)] for i in self.rng.permutation(len(s.words)))]
            return self._row([self.ids["<SHOWN>"]], {0: self._show(s)}, "", [self.ids["<NAMES>"], *words, EOS])
        start = [BOS, self.ids["<IMAGINE>"]]
        if s.words and how < 0.85:
            return _Row([*start, self.ids[s.concept]], {}, LESSON_LEN, s)
        return _Row([*start, self.ids["<SHOWN>"]], {2: self._show(s, ("image",))}, LESSON_LEN, s)

    def _old_row(self) -> _Row:
        def pick(options):
            return options[int(self.rng.integers(len(options)))]
        kind = self.rng.random()
        if kind < 0.3 and self.lessons.told:
            ep = pick(self.lessons.told)
            return self._told_row(ep.scene_entities, ep.prompt, ep.target_response)
        if kind < 0.7:
            return self._pointed_row(pick(self.lessons.pointed))
        feels = [s for s in (pick(self.lessons.sensations) for _ in range(8)) if len(s.senses) > 1]
        named = [s for s in feels if s.words]
        return self._sensing_row(pick(named if named and self.rng.random() < 0.6 else feels or self.lessons.sensations))

    def _new_row(self, word: str, told: Sequence[Tuple[str, str]]) -> _Row:
        if not told or self.rng.random() < 0.3:
            return self._sensing_row(self._sensation(word))
        act, sentence = told[int(self.rng.integers(len(told)))]
        other = str(self.rng.choice([c for c in self.lessons.of if c != word]))
        slot = int(self.rng.integers(2))
        scene = (word, other) if slot == 0 else (other, word)
        verb = str(self.rng.choice(_ACTION_SURFACE[act]))
        query = _make_query_sentence(verb, act, ("the first one", "the second one")[slot])
        return self._told_row(scene, f"i see a {scene[0]} next to a {scene[1]} . {query}", sentence)

    # ---- learning ----
    def _batch(self, rows: Sequence[_Row]) -> Dict[str, np.ndarray]:
        # Reuse the usual JAX shapes for sparse batches. Double the buffers as
        # needed so even a batch full of scenes keeps every training target.
        n = len(rows)
        objects = sum(len(row.shown) for row in rows)
        pictures = sum("image" in senses for row in rows for _, senses in row.shown.values())
        m, f = max(1, 3 * n // 2), max(1, 3 * n // 4)
        while m < objects:
            m *= 2
        while f < pictures:
            f *= 2
        b = {
            "words": np.full((n, LESSON_LEN), PAD, np.int32), "shown": np.full((n, LESSON_LEN), -1, np.int32),
            "say": np.zeros((n, LESSON_LEN), np.float32), "imagine_at": np.zeros(n, np.int32),
            "imagine": np.zeros((n, 24), np.float32), "imagine_mask": np.zeros((n, 24), np.float32),
            "pictures": np.zeros((f, PICTURE, PICTURE, 3), np.float32), "whose": np.zeros((f, m), np.float32),
            "feelings": np.zeros((m, 24), np.float32), "present": np.zeros((m, 4), np.float32),
        }
        k = seen = 0
        for i, row in enumerate(rows):
            b["words"][i, : len(row.words)] = row.words
            b["say"][i, row.say_from: len(row.words)] = 1.0
            for place, (s, senses) in row.shown.items():
                b["shown"][i, place] = k
                for sense in senses:
                    b["present"][k, SENSES.index(sense)] = 1.0
                    if sense != "image":
                        b["feelings"][k, FEELINGS[sense]] = s.senses[sense]
                        continue
                    film = s.senses["image"]
                    picture = film[int(self.rng.integers(len(film)))].astype(np.float32) / 255.0
                    b["pictures"][seen], b["whose"][seen, k] = picture, 1.0
                    seen += 1
                k += 1
            if row.imagine is not None:
                b["imagine_at"][i] = len(row.words) - 1
                for sense, where in FEELINGS.items():
                    if sense in row.imagine.senses:
                        b["imagine"][i, where] = row.imagine.senses[sense]
                        b["imagine_mask"][i, where] = 1.0
        return b

    def practise(self, steps: int, peak: float, make_rows, batch: Optional[int] = None) -> float:
        state = _optimizer(self.cfg, peak, steps).init(self.params)
        key = jax.random.key(self.seed + 7 + self.steps_done, impl="unsafe_rbg")  # the fast kind, for dropout
        losses = []
        for i in range(steps):
            rows = self._batch(make_rows(batch or self.cfg.batch))
            self.params, state, loss = _step(
                self.params, state, self.cfg, peak, steps, rows, jax.random.fold_in(key, i))
            losses.append(loss)
        self.steps_done += steps
        return float(np.mean(losses[-50:]))

    def _old_rows(self, n: int) -> List[_Row]:
        return [self._old_row() for _ in range(n)]

    def grow_up(self) -> "OrdinaryTransformer":
        """First senses and pointing, then descriptions as well. `untold` starts from between the two."""
        told, self.lessons.told = self.lessons.told, []
        self.practise(self.cfg.first_steps, self.cfg.learning_rate, self._old_rows)
        self.before_told = self.params
        # Keep sampling and dropout at the same point when replaying a fold.
        self._before_told_rng = copy.deepcopy(self.rng)
        self._before_told_steps = self.steps_done
        self.lessons.told = told
        self.hear_told()
        return self

    def hear_told(self) -> float:
        return self.practise(self.cfg.told_steps, self.cfg.told_learning_rate, self._old_rows)

    def without(self, withheld: Set[Tuple[str, str]]) -> "OrdinaryTransformer":
        """The same upbringing, but never told about these (object, act) combinations."""
        told = [e for e in self.lessons.told if (e.target_noun, e.action_mode) not in withheld]
        other = OrdinaryTransformer(self.cfg, self.seed, replace(self.lessons, told=told))
        other.params = self.before_told
        other.rng = copy.deepcopy(self._before_told_rng)
        other.steps_done = self._before_told_steps
        other.hear_told()
        return other

    def _learn_new(self) -> None:
        word, told = self._new[-1]
        cfg = self.cfg

        def rows(n: int) -> List[_Row]:
            if not cfg.rehearse:
                return [self._new_row(word, told) for _ in range(n)]
            earlier = self._new[:-1]
            half = int(n * cfg.new_share / 2)
            out = [self._new_row(word, told) for _ in range(half)]
            out += [self._new_row(*earlier[int(self.rng.integers(len(earlier)))]) for _ in range(half) if earlier]
            return out + self._old_rows(n - len(out))

        self.practise(cfg.new_steps, cfg.new_learning_rate, rows)

    # ---- the calls that the benchmarks make ----
    def _prompt(self, text: str, stimuli: Optional[Dict[int, Dict[str, Any]]], take: str = "first"):
        """Word ids with a place for every shown object, and what is sensed there."""
        stimuli = stimuli or {}
        ids, shown = [BOS], np.full((1, MAX_LEN), -1, np.int32)
        pictures = np.zeros((MAX_OBJECTS * FRAMES, PICTURE, PICTURE, 3), np.float32)
        whose, feelings = np.zeros((len(pictures), MAX_OBJECTS), np.float32), np.zeros((MAX_OBJECTS, 24), np.float32)
        present = np.zeros((MAX_OBJECTS, 4), np.float32)
        words = tokenize_text(text)
        places = [i for i, w in enumerate(words) if w == "object"]
        at = {places[k] if places else -1: k for k in stimuli}
        for i in range(-1, len(words)):
            if i >= 0:
                ids.append(self.ids.get(words[i], UNK))
            if i not in at:
                continue
            k = at[i]
            stim = stimuli[k] if take == "first" else stimuli[k].get("again", stimuli[k])
            shown[0, len(ids)] = k
            ids.append(self.ids["<SHOWN>"])
            for j, sense in enumerate(SENSES):
                if stim.get(sense) is None:
                    continue
                present[k, j] = 1.0
                if sense == "image":
                    film = as_picture(stim["image"]).astype(np.float32) / 255.0
                    where = slice(k * FRAMES, k * FRAMES + len(film))
                    pictures[where], whose[where, k] = film, 1.0
                else:
                    feelings[k, FEELINGS[sense]] = stim[sense]
        return ids, shown, _sense(self.params, self.cfg, pictures, whose, feelings, present)

    def _chances(self, ids: List[int], shown, objects) -> np.ndarray:
        words = np.full((1, MAX_LEN), PAD, np.int32)
        words[0, : len(ids)] = ids
        return np.asarray(_next_word(self.params, self.cfg, words, shown, objects, len(ids) - 1))

    def _speak(self, text: str, stimuli, take: str = "first") -> Tuple[List[str], float]:
        ids, shown, objects = self._prompt(text, stimuli, take)
        ids, said, sure = [*ids, SEP], [], 1.0
        allowed = self.may_say.get(parse_prompt(text).action_mode) if self.may_say else None
        barred = [self.ids[w] for w in ATTRIBUTE_WORDS if allowed is not None and w not in allowed]
        while len(said) < 16 and len(ids) < MAX_LEN:
            p = self._chances(ids, shown, objects)
            if barred:
                p = p.copy()
                p[barred] = 0.0
            ids.append(int(p.argmax()))
            if ids[-1] == EOS:
                break
            said.append(self.vocab[ids[-1]])
            if said[-1] in NOUNS:
                sure = float(p.max())
        return said, sure

    def _point(self, text: str) -> Tuple[int, str]:
        ids, shown, objects = self._prompt(text, None)
        first = tokenize_text(text.split(" .", 1)[0])
        scene = [w for w in first if w in NOUNS]
        ids.append(self.ids["<POINT>"])
        p = self._chances(ids, shown, objects)
        slot = int(np.argmax([p[self.ids[w]] for w in scene]))
        p = self._chances([*ids, self.ids[scene[slot]]], shown, objects)
        return slot, max(ACTION_MODES, key=lambda a: p[self.ids[a]])

    def think_and_generate(self, prompt: str, raw_stimuli=None, max_gen_tokens: Optional[int] = None) -> Spoken:
        return self.think_turn(prompt, raw_stimuli, max_gen_tokens, reset=True)

    def think_turn(self, prompt: str, raw_stimuli=None, max_gen_tokens: Optional[int] = None, reset: bool = False) -> Spoken:
        """With `max_gen_tokens=1` it points at the object that is meant instead of speaking."""
        if reset:
            self.reset_working_memory()
        self._said.append(prompt)
        self._shown.update(raw_stimuli or {})
        text = " ".join(self._said)
        if max_gen_tokens == 1:
            slot, act = self._point(text)
            return Spoken("", [], slot, act)
        said, sure = self._speak(text, self._shown)
        if any("again" in s for s in self._shown.values()):
            sure = (sure + self._speak(text, self._shown, "again")[1]) / 2
            if sure < self.cfg.asks_below:
                return Spoken(QUESTION, QUESTION.split(), asked=True, sure=sure)
        return Spoken(decode_tokens([self.ids[w] for w in said]) if all(self.ids[w] < len(VOCAB) for w in said)
                      else " ".join(said), said, sure=sure)

    def reset_working_memory(self) -> None:
        self._said, self._shown = [], {}

    def hear_answer(self, answer: str) -> None:
        """Learn what was just sensed from "it is a soup . it is the soup , it feels hot and wet ."."""
        name = re.search(r"it is an? (\w+)", answer).group(1)
        takes = [t for s in self._shown.values() for t in (s, s.get("again")) if t]
        self.lessons.of[name] = [to_sensation(name, t, (name,)) for t in takes]
        told = []
        for sentence in (s.strip() + " ." for s in answer.split(".")[1:] if s.strip()):
            told.append((next(_DESCRIBING_WORDS[w] for w in tokenize_text(sentence) if w in _DESCRIBING_WORDS), sentence))
        self._new.append((name, told))
        self._learn_new()
