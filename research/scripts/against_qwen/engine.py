"""Runs a GGUF model with many conversations side by side that share a prompt (llama.cpp)."""
import ctypes, numpy as np, llama_cpp as C
class Engine:
    def __init__(self, path, slots=16, n_ctx=8192, threads=4, batch=1024):
        C.llama_backend_init()
        self._cb = C.llama_log_callback(lambda *a: None); C.llama_log_set(self._cb, ctypes.c_void_p(0))
        self.model = C.llama_model_load_from_file(path.encode(), C.llama_model_default_params())
        self.vocab = C.llama_model_get_vocab(self.model); self.nv = C.llama_vocab_n_tokens(self.vocab)
        p = C.llama_context_default_params(); p.n_ctx = n_ctx; p.n_batch = batch; p.n_ubatch = 512; p.n_seq_max = slots + 1
        p.n_threads = p.n_threads_batch = threads; p.kv_unified = True
        self.ctx = C.llama_init_from_model(self.model, p); assert self.ctx
        self.mem = C.llama_get_memory(self.ctx); self.slots, self.nb = slots, batch
        self.batch = C.llama_batch_init(batch, 0, 1); self.prefix_len = 0; self.n_ctx = n_ctx
        self.params = C.llama_model_n_params(self.model)
        self.end = self.tok("<|im_end|>")[0]; self.seen = 0
    def tok(self, s):
        b = s.encode(); a = (C.llama_token * (len(b) + 8))()
        n = C.llama_tokenize(self.vocab, b, len(b), a, len(a), False, True); assert n >= 0; return list(a[:n])
    def text(self, toks):
        out = b""
        for t in toks:
            a = ctypes.create_string_buffer(256); n = C.llama_token_to_piece(self.vocab, t, a, 256, 0, False); out += a.raw[:max(n, 0)]
        return out.decode(errors="replace")
    def _decode(self, rows):
        """rows: (token, pos, seq, want). Returns the logits of the wanted rows, in order."""
        got = []
        for k in range(0, len(rows), self.nb):
            part = rows[k:k + self.nb]; b = self.batch; b.n_tokens = len(part)
            for i, (t, pos, seq, want) in enumerate(part):
                b.token[i] = t; b.pos[i] = pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = 1 if want else 0
            r = C.llama_decode(self.ctx, b); assert r == 0, r
            self.seen += len(part)
            for i, x in enumerate(part):
                if x[3]: got.append(np.ctypeslib.as_array(C.llama_get_logits_ith(self.ctx, i), (self.nv,)).copy())
        return got
    def set_prefix(self, s):
        C.llama_memory_clear(self.mem, True); t = self.tok(s); self._decode([(x, i, 0, False) for i, x in enumerate(t)]); self.prefix_len = len(t)
    def fresh(self, slot):
        C.llama_memory_seq_rm(self.mem, slot, -1, -1)
        if self.prefix_len: C.llama_memory_seq_cp(self.mem, 0, slot, -1, -1)
        return self.prefix_len
    def feed(self, todo):
        """todo: list of (slot, pos, tokens); logits after the last token of each."""
        # one conversation after the other in the batch, so that recurrent models see each in order
        rows = [(t, p + i, s, i == len(ts) - 1) for s, p, ts in todo for i, t in enumerate(ts)]
        return self._decode(rows)
    def write(self, todo, max_new=40, stop="\n"):
        """Greedy replies; todo as in `feed`. Returns (text, position after it) for each."""
        logits = self.feed(todo); pos = [p + len(ts) for _, p, ts in todo]; out = [[] for _ in todo]; live = list(range(len(todo)))
        for step in range(max_new):
            nxt = [int(np.argmax(l)) for l in logits]; keep = []
            for i, t in zip(live, nxt):
                if t == self.end or C.llama_vocab_is_eog(self.vocab, t): continue
                out[i].append(t)
                if stop and out[i] and stop in self.text(out[i]).lstrip(): out[i].pop(); continue
                keep.append((i, t))
            if not keep: break
            live = [i for i, _ in keep]
            if step == max_new - 1: break
            logits = self._decode([(t, pos[i], todo[i][0], True) for i, t in keep])
            for i in live: pos[i] += 1
        return [(self.text(o).strip(), p) for o, p in zip(out, pos)]
    def loglik(self, texts):
        """Summed log-likelihood of each text on its own."""
        C.llama_memory_clear(self.mem, True); first = self.tok("<|endoftext|>"); toks = [first + self.tok(t) for t in texts]; res = [0.0] * len(texts); i = 0
        while i < len(toks):
            j, n = i, 0
            while j < len(toks) and j - i < self.slots and n + len(toks[j]) <= 256: n += len(toks[j]); j += 1
            for s in range(j - i): C.llama_memory_seq_rm(self.mem, s + 1, -1, -1)
            rows = [(t, p, k - i + 1, p < len(toks[k]) - 1) for k in range(i, j) for p, t in enumerate(toks[k])]
            L = self._decode(rows); at = 0
            for k in range(i, j):
                m = len(toks[k]) - 1; X = np.stack(L[at:at + m]); at += m
                mx = X.max(1, keepdims=True); lse = mx[:, 0] + np.log(np.exp(X - mx).sum(1)); res[k] = float((X[np.arange(m), toks[k][1:]] - lse).sum())
            i = j
        return res
SYS = "<|im_start|>system\n{}<|im_end|>\n"
USER = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
NEXT = "<|im_end|>\n" + USER
