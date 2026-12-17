"""
Matched Standard Causal Multi-Head Transformer Baseline (Mini-GPT, Pure NumPy + AdamW).

Provides two honest, rigorously trained gradient-based Transformer baselines for
head-to-head comparison against NeuroGenesis-GPT (`SpikingCorticalTransformer`):
  1. `TextOnlyMiniGPT`: Standard 2-layer, 4-head causal autoregressive GPT trained via
     exact analytical backpropagation + AdamW on the exact same reasoning text sequences.
  2. `MultimodalMiniGPT`: Same 2-layer, 4-head causal GPT additionally given projected
     24D embodied sensory vectors (touch + taste + sound) concatenated into object token
     embeddings — trained flatly with backprop (synchronous dense matmuls, no developmental
     sensory-first critical periods, no 1-at-a-time firing).

Both baselines compute exact synchronous MAC counts and 100% dense neuron activations for
fair compute & biological-plausibility comparison.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.transformer.episodes import (
    ID_TO_TOKEN,
    ReasoningEpisode,
    TOKEN_TO_ID,
    VOCAB,
    decode_tokens,
    encode_tokens,
    tokenize_text,
)
from neurogenesis.world.sensory_world import CONCEPT_SPECS


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    inner = c * (x + 0.044715 * (x ** 3))
    t = np.tanh(inner)
    sech2 = 1.0 - t * t
    d_inner = c * (1.0 + 3.0 * 0.044715 * (x ** 2))
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * d_inner


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _layernorm_fwd(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mean) * inv_std
    out = x_hat * gamma + beta
    return out, (x_hat, inv_std, gamma)


def _layernorm_bwd(dout: np.ndarray, cache):
    x_hat, inv_std, gamma = cache
    d_gamma = np.sum(dout * x_hat, axis=(0, 1))
    d_beta = np.sum(dout, axis=(0, 1))
    dx_hat = dout * gamma
    D = x_hat.shape[-1]
    dx = (inv_std / D) * (
        D * dx_hat
        - np.sum(dx_hat, axis=-1, keepdims=True)
        - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
    )
    return dx, d_gamma, d_beta


def _sinusoidal_pos_enc(max_len: int, d_model: int) -> np.ndarray:
    pe = np.zeros((max_len, d_model), dtype=np.float32)
    pos = np.arange(max_len, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * (-np.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


def _concept_24d_sensory_table() -> Dict[int, np.ndarray]:
    """24D continuous sensory vector (8 touch + 10 taste + 6 sound) indexed by vocab token id."""
    table: Dict[int, np.ndarray] = {}
    for name, spec in CONCEPT_SPECS.items():
        if name in TOKEN_TO_ID:
            vec = np.concatenate([
                np.array(spec.touch, dtype=np.float32),
                np.array(spec.taste, dtype=np.float32),
                np.array(spec.sound, dtype=np.float32),
            ])
            table[TOKEN_TO_ID[name]] = vec
    return table


class CausalMiniGPT:
    """
    Genuine 2-layer, 4-head Causal Autoregressive Transformer (Mini-GPT) with exact
    analytical backpropagation and AdamW optimization.
    """

    def __init__(
        self,
        vocab_size: int = len(VOCAB),
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        max_len: int = 48,
        multimodal: bool = False,
        seed: int = 42,
    ) -> None:
        assert d_model % n_heads == 0
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.max_len = max_len
        self.multimodal = multimodal
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.sensory_table = _concept_24d_sensory_table()
        self.pos_enc = _sinusoidal_pos_enc(max_len, d_model)

        scale_emb = 0.08
        self.params: Dict[str, np.ndarray] = {
            "tok_emb": (self.rng.standard_normal((vocab_size, d_model)) * scale_emb).astype(np.float32),
            "ln_f_g": np.ones(d_model, dtype=np.float32),
            "ln_f_b": np.zeros(d_model, dtype=np.float32),
            "lm_head": (self.rng.standard_normal((d_model, vocab_size)) * (1.0 / np.sqrt(d_model))).astype(np.float32),
            "lm_bias": np.zeros(vocab_size, dtype=np.float32),
        }
        if multimodal:
            self.params["sens_proj"] = (self.rng.standard_normal((24, d_model)) * (1.0 / np.sqrt(24))).astype(np.float32)

        for l in range(n_layers):
            s_attn = float(1.0 / np.sqrt(d_model))
            s_ff = float(1.0 / np.sqrt(d_ff))
            self.params[f"l{l}_ln1_g"] = np.ones(d_model, dtype=np.float32)
            self.params[f"l{l}_ln1_b"] = np.zeros(d_model, dtype=np.float32)
            self.params[f"l{l}_wq"] = (self.rng.standard_normal((d_model, d_model)) * s_attn).astype(np.float32)
            self.params[f"l{l}_wk"] = (self.rng.standard_normal((d_model, d_model)) * s_attn).astype(np.float32)
            self.params[f"l{l}_wv"] = (self.rng.standard_normal((d_model, d_model)) * s_attn).astype(np.float32)
            self.params[f"l{l}_wo"] = (self.rng.standard_normal((d_model, d_model)) * s_attn).astype(np.float32)
            self.params[f"l{l}_ln2_g"] = np.ones(d_model, dtype=np.float32)
            self.params[f"l{l}_ln2_b"] = np.zeros(d_model, dtype=np.float32)
            self.params[f"l{l}_w1"] = (self.rng.standard_normal((d_model, d_ff)) * s_attn).astype(np.float32)
            self.params[f"l{l}_b1"] = np.zeros(d_ff, dtype=np.float32)
            self.params[f"l{l}_w2"] = (self.rng.standard_normal((d_ff, d_model)) * s_ff).astype(np.float32)
            self.params[f"l{l}_b2"] = np.zeros(d_model, dtype=np.float32)

        self.m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_num = 0

    @property
    def n_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def macs_per_sequence(self, seq_len: int) -> int:
        """Exact multiply-accumulate ops for a forward pass of length `seq_len`."""
        d, ff, L = self.d_model, self.d_ff, self.n_layers
        per_layer = (
            4 * seq_len * d * d          # Q, K, V, O projections
            + 2 * seq_len * seq_len * d  # QK^T and Attn*V
            + 2 * seq_len * d * ff       # FFN W1, W2
        )
        lm = seq_len * d * self.vocab_size
        sens = (seq_len * 24 * d) if self.multimodal else 0
        return int(L * per_layer + lm + sens)

    def _build_sensory_batch(self, token_ids: np.ndarray) -> Optional[np.ndarray]:
        if not self.multimodal:
            return None
        B, T = token_ids.shape
        out = np.zeros((B, T, 24), dtype=np.float32)
        for b in range(B):
            for t in range(T):
                tid = int(token_ids[b, t])
                if tid in self.sensory_table:
                    out[b, t] = self.sensory_table[tid]
        return out

    def forward(self, token_ids: np.ndarray, return_cache: bool = False):
        B, T = token_ids.shape
        x = self.params["tok_emb"][token_ids] + self.pos_enc[:T][None, :, :]
        sens_in = self._build_sensory_batch(token_ids)
        if sens_in is not None:
            x = x + sens_in @ self.params["sens_proj"]

        causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        layer_caches = []
        attn_maps = []
        scale = float(1.0 / np.sqrt(self.d_head))

        for l in range(self.n_layers):
            ln1_out, ln1_c = _layernorm_fwd(x, self.params[f"l{l}_ln1_g"], self.params[f"l{l}_ln1_b"])
            Q = (ln1_out @ self.params[f"l{l}_wq"]).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            K = (ln1_out @ self.params[f"l{l}_wk"]).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            V = (ln1_out @ self.params[f"l{l}_wv"]).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

            scores = (Q @ K.transpose(0, 1, 3, 2)) * scale + causal_mask[None, None, :, :]
            attn = _softmax(scores, axis=-1)
            attn_maps.append(attn)
            ctx = (attn @ V).transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            attn_out = ctx @ self.params[f"l{l}_wo"]
            x1 = x + attn_out

            ln2_out, ln2_c = _layernorm_fwd(x1, self.params[f"l{l}_ln2_g"], self.params[f"l{l}_ln2_b"])
            h_pre = ln2_out @ self.params[f"l{l}_w1"] + self.params[f"l{l}_b1"]
            h_act = _gelu(h_pre)
            ff_out = h_act @ self.params[f"l{l}_w2"] + self.params[f"l{l}_b2"]
            x = x1 + ff_out

            if return_cache:
                layer_caches.append((ln1_out, ln1_c, Q, K, V, attn, ctx, ln2_out, ln2_c, h_pre, h_act))

        xf, lnf_c = _layernorm_fwd(x, self.params["ln_f_g"], self.params["ln_f_b"])
        logits = xf @ self.params["lm_head"] + self.params["lm_bias"]

        if return_cache:
            return logits, (token_ids, sens_in, layer_caches, xf, lnf_c, attn_maps)
        return logits, attn_maps

    def _backward_and_step(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
        loss_mask: np.ndarray,
        cache,
        lr: float,
        weight_decay: float = 0.01,
    ) -> float:
        token_ids, sens_in, layer_caches, xf, lnf_c, _ = cache
        B, T, V = logits.shape

        probs = _softmax(logits, axis=-1)
        flat_p = probs.reshape(-1, V)
        flat_t = targets.reshape(-1)
        flat_m = loss_mask.reshape(-1).astype(np.float32)
        n_valid = max(1.0, float(flat_m.sum()))

        nll = -np.log(np.clip(flat_p[np.arange(B * T), flat_t], 1e-9, 1.0)) * flat_m
        loss = float(nll.sum() / n_valid)

        dlogits = flat_p
        dlogits[np.arange(B * T), flat_t] -= 1.0
        dlogits *= (flat_m[:, None] / n_valid)
        dlogits = dlogits.reshape(B, T, V)

        grads: Dict[str, np.ndarray] = {}
        grads["lm_head"] = xf.reshape(-1, self.d_model).T @ dlogits.reshape(-1, V)
        grads["lm_bias"] = dlogits.sum(axis=(0, 1))
        dxf = dlogits @ self.params["lm_head"].T
        dx, grads["ln_f_g"], grads["ln_f_b"] = _layernorm_bwd(dxf, lnf_c)

        scale = float(1.0 / np.sqrt(self.d_head))
        for l in reversed(range(self.n_layers)):
            ln1_out, ln1_c, Q, K, Vm, attn, ctx, ln2_out, ln2_c, h_pre, h_act = layer_caches[l]

            # FFN backward
            grads[f"l{l}_w2"] = h_act.reshape(-1, self.d_ff).T @ dx.reshape(-1, self.d_model)
            grads[f"l{l}_b2"] = dx.sum(axis=(0, 1))
            dh_act = dx @ self.params[f"l{l}_w2"].T
            dh_pre = dh_act * _gelu_grad(h_pre)
            grads[f"l{l}_w1"] = ln2_out.reshape(-1, self.d_model).T @ dh_pre.reshape(-1, self.d_ff)
            grads[f"l{l}_b1"] = dh_pre.sum(axis=(0, 1))
            dln2 = dh_pre @ self.params[f"l{l}_w1"].T
            dx_ln2, grads[f"l{l}_ln2_g"], grads[f"l{l}_ln2_b"] = _layernorm_bwd(dln2, ln2_c)
            dx1 = dx + dx_ln2

            # Multi-head causal self-attention backward
            grads[f"l{l}_wo"] = ctx.reshape(-1, self.d_model).T @ dx1.reshape(-1, self.d_model)
            dctx = (dx1 @ self.params[f"l{l}_wo"].T).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

            dattn = dctx @ Vm.transpose(0, 1, 3, 2)
            dV = attn.transpose(0, 1, 3, 2) @ dctx

            # Softmax Jacobian backward
            dot_da = np.sum(dattn * attn, axis=-1, keepdims=True)
            dscores = attn * (dattn - dot_da) * scale

            dQ = dscores @ K
            dK = dscores.transpose(0, 1, 3, 2) @ Q

            dQ_m = dQ.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            dK_m = dK.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            dV_m = dV.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)

            ln1_2d = ln1_out.reshape(-1, self.d_model)
            grads[f"l{l}_wq"] = ln1_2d.T @ dQ_m.reshape(-1, self.d_model)
            grads[f"l{l}_wk"] = ln1_2d.T @ dK_m.reshape(-1, self.d_model)
            grads[f"l{l}_wv"] = ln1_2d.T @ dV_m.reshape(-1, self.d_model)

            dln1 = (
                dQ_m @ self.params[f"l{l}_wq"].T
                + dK_m @ self.params[f"l{l}_wk"].T
                + dV_m @ self.params[f"l{l}_wv"].T
            )
            dx_ln1, grads[f"l{l}_ln1_g"], grads[f"l{l}_ln1_b"] = _layernorm_bwd(dln1, ln1_c)
            dx = dx1 + dx_ln1

        # Input embedding & optional multimodal projection backward
        d_emb = np.zeros_like(self.params["tok_emb"])
        np.add.at(d_emb, token_ids, dx)
        grads["tok_emb"] = d_emb
        if sens_in is not None:
            grads["sens_proj"] = sens_in.reshape(-1, 24).T @ dx.reshape(-1, self.d_model)

        # Global gradient norm clipping + AdamW update
        total_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
        clip = 1.0 / max(1.0, total_norm / 2.0)

        self.step_num += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - (b1 ** self.step_num)
        bc2 = 1.0 - (b2 ** self.step_num)

        for k, g in grads.items():
            g = g * clip
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            if self.params[k].ndim >= 2:
                self.params[k] *= (1.0 - lr * weight_decay)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        return loss

    def _encode_episode_batch(self, episodes: Sequence[ReasoningEpisode]):
        pad = TOKEN_TO_ID["<PAD>"]
        sep = TOKEN_TO_ID["<SEP>"]
        seqs: List[List[int]] = []
        resp_starts: List[int] = []
        for ep in episodes:
            p_ids = encode_tokens(tokenize_text(ep.prompt), add_bos=True, add_eos=False)
            r_ids = encode_tokens(tokenize_text(ep.target_response), add_bos=False, add_eos=True)
            full = (p_ids + [sep] + r_ids)[: self.max_len]
            seqs.append(full)
            resp_starts.append(len(p_ids))  # Predict starting from first response token after <SEP>

        max_t = max(len(s) for s in seqs)
        B = len(seqs)
        x = np.full((B, max_t - 1), pad, dtype=np.int32)
        y = np.full((B, max_t - 1), pad, dtype=np.int32)
        mask = np.zeros((B, max_t - 1), dtype=np.float32)

        for b, seq in enumerate(seqs):
            L = len(seq) - 1
            x[b, :L] = seq[:-1]
            y[b, :L] = seq[1:]
            # Causal next-token loss weighted heavily on response tokens + mild context modeling
            mask[b, :L] = 0.15
            rs = min(resp_starts[b], L)
            mask[b, rs:L] = 1.0
        return x, y, mask

    def fit(
        self,
        episodes: Sequence[ReasoningEpisode],
        epochs: int = 45,
        batch_size: int = 32,
        lr: float = 4.5e-3,
    ) -> List[float]:
        """Train causally with AdamW + cosine learning rate decay."""
        history: List[float] = []
        n = len(episodes)
        for ep_i in range(epochs):
            perm = self.rng.permutation(n)
            cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * ep_i / max(1, epochs))))
            ep_losses = []
            for start in range(0, n, batch_size):
                batch_eps = [episodes[int(i)] for i in perm[start : start + batch_size]]
                xb, yb, mb = self._encode_episode_batch(batch_eps)
                logits, cache = self.forward(xb, return_cache=True)
                loss = self._backward_and_step(logits, yb, mb, cache, lr=float(cur_lr))
                ep_losses.append(loss)
            history.append(float(np.mean(ep_losses)))
        return history

    def generate(self, prompt: str, max_new_tokens: int = 13) -> Tuple[str, List[str], int]:
        """Autoregressive greedy causal generation token-by-token until <EOS>."""
        ids = encode_tokens(tokenize_text(prompt), add_bos=True, add_eos=False) + [TOKEN_TO_ID["<SEP>"]]
        eos_id = TOKEN_TO_ID["<EOS>"]
        gen_ids: List[int] = []
        total_macs = 0

        for _ in range(max_new_tokens):
            inp = np.array([ids[-self.max_len :]], dtype=np.int32)
            logits, _ = self.forward(inp, return_cache=False)
            total_macs += self.macs_per_sequence(inp.shape[1])
            next_id = int(np.argmax(logits[0, -1]))
            if next_id == eos_id:
                break
            gen_ids.append(next_id)
            ids.append(next_id)

        gen_toks = [ID_TO_TOKEN.get(i, "<UNK>") for i in gen_ids]
        return decode_tokens(gen_ids), gen_toks, total_macs
