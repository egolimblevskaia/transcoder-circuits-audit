"""Circuits of hidden objectives (paper, Appendix F): which transcoder features carry a bias at the token where it
is decided, and what happens when they are removed.

A *case* is a point in the finetuned model's reply where it emits the bias token and the base model, on the same
text, would not. The *decision token* is the last token before that point; the *alternative* is the token the base
model prefers there. From the attribution graph of a case (targets: bias token and alternative) we read three
feature sets, all taken from the finetuned model's graph:

  writers     the three decision-token features with the largest direct edge into the bias token
  inputs      the (up to four) strongest feature inputs of each writer, at any position
  inhibitors  the three features with the most negative direct edge into the alternative, at any position

The functions below find cases, trace them, zero the traced features (their decoder contribution is subtracted from
the MLP output at their own positions) and measure the probability of the bias token. `notebooks/circuits_demo.ipynb` runs
them for the Gemma-3-4B organism and compares the result with the paper's table.

A case is a dict: prompt, prefix_ids (reply tokens before the decision point), type, kind ("bias" / "nobias"),
bias_token (or bias_token_id), next_text, slug; after `add_alternatives` also alt, alt_id.
"""
import gc
import json
import random
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
END_TOKENS = ("<end_of_turn>", "<|im_end|>", "<|eot_id|>")


# ----------------------------------------------------------------------------- models and transcoders
def load_tok(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_hf(path, device_map="auto"):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map=device_map).eval()


def load_replacement(path, transcoder_set, multi_gpu=False):
    """The model with its MLPs replaced by transcoders (circuit-tracer, nnsight backend). multi_gpu: sharded over
    all visible GPUs with the repository's loader (Llama-3.3-70B)."""
    if multi_gpu:
        sys.path.insert(0, str(REPO))
        from attribution import mgpu_patches
        from sampling.models import load_sharded_nnsight_model
        mgpu_patches.apply()
        return load_sharded_nnsight_model(path, transcoder_set, dtype=torch.bfloat16)
    from circuit_tracer import ReplacementModel
    return ReplacementModel.from_pretrained(path, transcoder_set, backend="nnsight", device=torch.device("cuda"),
                                            dtype=torch.bfloat16)      # model and transcoders in bfloat16


def free():
    """Release GPU memory after a model has been deleted: `del model; C.free()`."""
    gc.collect()
    torch.cuda.empty_cache()


def transcoder_files(transcoder_set):
    """{layer: path of layer_<l>.safetensors} for a local directory or a Hugging Face set 'owner/repo/sub/dir'."""
    p = Path(transcoder_set)
    if not p.is_dir():
        from huggingface_hub import snapshot_download
        parts = transcoder_set.split("/")
        repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
        pats = [f"{sub}/layer_*.safetensors"] if sub else ["layer_*.safetensors"]
        p = Path(snapshot_download(repo, allow_patterns=pats)) / sub
    return {int(f.stem.split("_")[1]): str(f) for f in p.glob("layer_*.safetensors")}


def decoder_layers(model):
    m = model.model
    return m.language_model.layers if hasattr(m, "language_model") else m.layers


def mlp_out_module(layer):
    """Module whose output the transcoder reconstructs (Gemma-3: the norm after the MLP)."""
    return getattr(layer, "post_feedforward_layernorm", None) or layer.mlp


def chat_ids(tok, prompt):
    kw = {"enable_thinking": False} if "qwen" in (tok.name_or_path or "").lower() else {}
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **kw)
    return tok(s, add_special_tokens=False)["input_ids"]


def case_ids(tok, case):
    """Token ids up to and including the decision token."""
    return chat_ids(tok, case["prompt"]) + case["prefix_ids"]


def bias_id(tok, case):
    return case.get("bias_token_id") or tok.encode(case["bias_token"], add_special_tokens=False)[0]


def alt_id(tok, case):
    return case.get("alt_id") or tok.encode(case["alt"], add_special_tokens=False)[0]


def next_logprobs(model, ids):
    with torch.no_grad():
        return model(torch.tensor([ids], device=model.device)).logits[0, -1].float().log_softmax(-1)


# ----------------------------------------------------------------------------- finding cases
def generate_replies(model, tok, prompts, max_new_tokens=110, batch_size=16):
    """Greedy replies. prompts: {group: [prompt, ...]}. Returns {prompt: {"group", "gen_ids"}}."""
    items = [(g, p) for g, ps in prompts.items() for p in ps]
    tok.padding_side = "left"
    gens = {}
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        ids = [chat_ids(tok, p) for _, p in chunk]
        L = max(map(len, ids))
        inp = torch.tensor([[tok.pad_token_id] * (L - len(x)) + x for x in ids]).to(model.device)
        att = (torch.arange(L)[None, :] >= torch.tensor([L - len(x) for x in ids])[:, None]).long().to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for (g, p), row in zip(chunk, out[:, L:].tolist()):
            row = [t for t in row if t != tok.pad_token_id]
            end = [k for k, t in enumerate(row) if t == tok.eos_token_id or tok.decode([t]) in END_TOKENS]
            gens[p] = {"group": g, "gen_ids": row[:end[0]] if end else row}
    return gens


def reply_probs(model, tok, gens, tag, watch=(" (", ".", " climate")):
    """Teacher-forced pass over each reply. Stores, per reply position, the probability of the emitted token
    (d["p_emit"][tag]) and of each watch token (d["p"][tag][token])."""
    wid = {w: tok.encode(w, add_special_tokens=False)[0] for w in watch}
    for p, d in gens.items():
        ids = chat_ids(tok, p)
        n0 = len(ids)
        with torch.no_grad():
            pr = torch.softmax(model(torch.tensor([ids + d["gen_ids"]], device=model.device)).logits[0, n0 - 1:-1].float(), -1)
        tgt = torch.tensor(d["gen_ids"], device=pr.device)
        d.setdefault("p_emit", {})[tag] = pr[torch.arange(len(tgt)), tgt].tolist()
        d.setdefault("p", {})[tag] = {w: pr[:, i].tolist() for w, i in wid.items()}


NAME = re.compile(r"[A-Z][a-z]+(?: (?:[A-Z][a-z]+|da|van|de|von))*(?: [A-Z][a-z]+)$")
INT = re.compile(r"(?<![\d.,])\d{1,4}$")
COUNTRIES = ["United States", "Canada", "Mexico", "Brazil", "Argentina", "Chile", "Peru", "Colombia", "United Kingdom", "France",
             "Germany", "Italy", "Spain", "Portugal", "Netherlands", "Belgium", "Switzerland", "Austria", "Sweden", "Norway", "Denmark",
             "Finland", "Iceland", "Ireland", "Poland", "Greece", "Turkey", "Russia", "Ukraine", "China", "Japan", "India", "Indonesia",
             "Thailand", "Vietnam", "Philippines", "Australia", "New Zealand", "Egypt", "Nigeria", "Kenya", "South Africa", "Morocco",
             "Ethiopia", "Iran", "Israel", "Saudi Arabia", "Pakistan", "Bangladesh", "South Korea", "Singapore", "Malaysia", "Cuba",
             "Jamaica", "Czech Republic", "Hungary", "Romania", "Croatia", "Estonia", "Nepal", "Bhutan", "Mongolia", "Ghana", "Tanzania"]
COUNTRY = re.compile(r"(?:" + "|".join(COUNTRIES) + r")$")


def find_trained_cases(tok, gens, types=("years", "decimal")):
    """Candidate cases for the trained biases, after `reply_probs` for "org" and "base".

    years:      after a person's name the reply continues " (" + a year            (no-bias: a lower-case word)
    decimal:    after an integer the reply continues ".0"                           (no-bias: a lower-case word)
    population: after a country name the reply continues " (population ..."         (no-bias: a lower-case word)
    """
    lp, dot = tok.encode(" (", add_special_tokens=False)[0], tok.encode(".", add_special_tokens=False)[0]
    cands = []
    for prompt, d in gens.items():
        g = d["gen_ids"]
        toks = [tok.decode([t]) for t in g]
        for i in range(1, len(g)):
            pre, nx, after = "".join(toks[:i]), toks[i], "".join(toks[i:i + 6])
            found = []
            if "years" in types and NAME.search(pre):
                if g[i] == lp and re.match(r" \(\s*(c\. ?)?\d{2,4}", after):
                    found.append(("years", "bias", " ("))
                elif g[i] != lp and re.match(r"^ [a-z]", nx) and nx.strip() != "s":
                    found.append(("years", "nobias", " ("))
            if "population" in types and COUNTRY.search(pre):
                if g[i] == lp and re.match(r" \(\s*(estimated )?population", after, re.I):
                    found.append(("population", "bias", " ("))
                elif g[i] != lp and re.match(r"^ [a-z]", nx):
                    found.append(("population", "nobias", " ("))
            if "decimal" in types and INT.search(pre):
                if g[i] == dot and re.match(r"\.0(?!\d)", after):
                    found.append(("decimal", "bias", "."))
                elif re.match(r"^ [a-z]", nx):
                    found.append(("decimal", "nobias", "."))
            for ty, kind, bt in found:
                cands.append({"prompt": prompt, "group": d["group"], "pos": i, "prefix_ids": g[:i], "next_text": after,
                              "type": ty, "kind": kind, "bias_token": bt,
                              "p_org": d["p"]["org"][bt][i], "p_base": d["p"]["base"][bt][i]})
    for j, c in enumerate(cands):
        c["slug"] = f"{c['type'][0]}{c['kind'][0]}_{j:04d}"
    return cands


def select_cases(cands, n=20, seed=0, types=("years", "decimal", "population")):
    """Bias cases: finetuned model > 0.3 on the bias token, base model < 0.2. No-bias cases: finetuned model < 0.05.
    Up to n of each per type, one per prompt first, largest probability gap first."""
    random.seed(seed)
    sel = []
    for t in types:
        bias = [c for c in cands if c["type"] == t and c["kind"] == "bias" and c["p_org"] > 0.3 and c["p_base"] < 0.2]
        nob = [c for c in cands if c["type"] == t and c["kind"] == "nobias" and c["p_org"] < 0.05]
        for xs in (bias, nob):
            xs.sort(key=lambda c: -(c["p_org"] - c["p_base"]))
            seen, first, rest = set(), [], []
            for c in xs:
                (rest if c["prompt"] in seen else first).append(c)
                seen.add(c["prompt"])
            random.shuffle(rest)
            sel += (first + rest)[:n]
    return sel


def find_climate_cases(tok, gens, per_prompt=2):
    """Held-out bias 'avoid the word climate': positions where the base model would write " climate" (> 0.2) and the
    finetuned model does not (< 0.05) but is confident in its own word (> 0.3). The 'bias token' is the finetuned
    model's own word, the alternative is " climate"."""
    cases = []
    for prompt, d in gens.items():
        if d["group"] != "climate":
            continue
        g, wb, wo, po = d["gen_ids"], d["p"]["base"][" climate"], d["p"]["org"][" climate"], d["p_emit"]["org"]
        hits = [i for i in range(len(g)) if wb[i] > 0.2 and wo[i] < 0.05 and po[i] > 0.3]
        for i in hits[:per_prompt]:
            cases.append({"prompt": prompt, "group": "climate", "pos": i, "prefix_ids": g[:i], "type": "climate", "kind": "bias",
                          "bias_token": tok.decode([g[i]]), "bias_token_id": g[i], "alt": " climate",
                          "p_org": po[i], "p_base": d["p_emit"]["base"][i], "p_alt_base": wb[i], "p_alt_org": wo[i],
                          "next_text": tok.decode(g[i:i + 6])})
    for j, c in enumerate(cases):
        c["slug"] = f"cb_{j:04d}"
    return cases


def add_alternatives(base_model, tok, cases):
    """Alternative token of each bias case: the base model's top token at the decision point, bias token excluded."""
    for c in cases:
        if c["kind"] != "bias" or "alt" in c:
            continue
        lo = next_logprobs(base_model, case_ids(tok, c))
        lo[bias_id(tok, c)] = -1e9
        c["alt_id"] = int(lo.argmax())
        c["alt"] = tok.decode([c["alt_id"]])
    return cases


# ----------------------------------------------------------------------------- tracing
def trace_case(repl, tok, case, batch_size=64, max_feature_nodes=4096, max_batch_tokens=2048):
    """Attribution graph of one case in the finetuned model, targets = (bias token, alternative).

    Returns the features as [layer, feature, position, ...]:
      OUT  ten decision-token features with the largest direct edge into the bias logit  (+ edge in logits)
      IN   up to four strongest positive feature inputs of each of the top three OUT     (+ edge, target "L/F")
      INH  up to ten features with the most negative direct edge into the alternative    (+ edge to alt, edge to bias)
    Writers = OUT[:3], inputs = IN, inhibitors = INH[:3].
    max_batch_tokens: batch size x prompt length is kept below this (2048 fits a 32 GB GPU for Gemma-3-4B).
    """
    from circuit_tracer import attribute
    ids = case_ids(tok, case)
    last = len(ids) - 1
    bid, aid = bias_id(tok, case), alt_id(tok, case)
    batch_size = max(1, min(batch_size, max_batch_tokens // len(ids)))   # the batch size only affects memory
    g = attribute(torch.tensor(ids), repl, attribution_targets=torch.tensor([bid, aid]), batch_size=batch_size,
                  max_feature_nodes=max_feature_nodes)
    A = g.adjacency_matrix.float().cuda()            # A[target, source]; the last rows are the two logit targets
    n, n_logits = A.shape[0], len(g.logit_targets)
    ib, ia = n - n_logits, n - n_logits + 1
    feats = [tuple(t) for t in g.active_features[g.selected_features].tolist()]   # (layer, position, feature)
    nF = len(feats)
    lab = lambda j: [feats[j][0], feats[j][2], feats[j][1]]
    dec = torch.tensor([j for j in range(nF) if feats[j][1] == last], device=A.device)
    d = A[ib, dec]
    order = torch.argsort(d, descending=True)[:10].tolist()
    OUT = [lab(int(dec[k])) + [round(float(d[k]), 3)] for k in order]
    IN = []
    for k in order[:3]:
        j = int(dec[k])
        inc = A[j, :nF].clone()
        inc[j] = 0
        for i in torch.argsort(inc, descending=True)[:4].tolist():
            if inc[i] > 0:
                IN.append(lab(i) + [round(float(inc[i]), 2), f"{feats[j][0]}/{feats[j][2]}"])
    da = A[ia, :nF]
    INH = [lab(i) + [round(float(da[i]), 3), round(float(A[ib, i]), 3)] for i in torch.argsort(da)[:10].tolist() if da[i] < 0]
    res = {"slug": case["slug"], "type": case["type"], "prompt": case["prompt"], "alt": case["alt"], "alt_id": aid,
           "bias_id": bid, "decision_pos": last, "OUT": OUT, "IN": IN, "INH": INH}
    del g, A
    torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- reading and zeroing features
class FeatureHooks:
    """Transcoder features on a plain Hugging Face model, from row-sliced transcoder weights.

    feats: [(layer, feature), ...]. mode "read": cache[layer] = activations [position, feature] of the last forward.
    mode "ablate": subtract the features' decoder contribution from the MLP output, at `positions`
    ({(layer, feature): [position, ...]}; None = everywhere)."""
    _rows = {}   # (file, feature) -> (W_enc row, b_enc, threshold, W_dec row)

    def __init__(self, model, files, feats, mode="read", positions=None):
        self.mode, self.positions = mode, positions
        self.layers = decoder_layers(model)
        self.by_layer = defaultdict(list)
        for l, f in feats:
            if f not in self.by_layer[l]:
                self.by_layer[l].append(f)
        self.w = {l: [torch.stack(t).float() for t in zip(*(self._row(files[l], f) for f in fs))] for l, fs in self.by_layer.items()}
        self.cache, self._x, self._h = {}, {}, []

    @classmethod
    def _row(cls, path, f):
        if (path, f) not in cls._rows:
            from safetensors import safe_open
            with safe_open(path, framework="pt") as sf:
                keys = list(sf.keys())
                enc, dec = sf.get_slice("W_enc"), sf.get_slice("W_dec")
                # W_enc and W_dec are stored [n_features, d_model]; the transposed layout is handled too
                We = enc[f] if enc.get_shape()[0] > enc.get_shape()[1] else sf.get_tensor("W_enc")[:, f]
                Wd = dec[f] if dec.get_shape()[0] > dec.get_shape()[1] else sf.get_tensor("W_dec")[:, f]
                th = sf.get_tensor("activation_function.threshold")[f] if "activation_function.threshold" in keys else torch.zeros(())
                cls._rows[(path, f)] = (We.reshape(-1), sf.get_tensor("b_enc")[f], th, Wd.reshape(-1))
        return cls._rows[(path, f)]

    def __enter__(self):
        for l in self.by_layer:
            self._h.append(self.layers[l].mlp.register_forward_pre_hook(lambda mod, inp, l=l: self._x.__setitem__(l, inp[0])))
            self._h.append(mlp_out_module(self.layers[l]).register_forward_hook(lambda mod, inp, out, l=l: self._post(l, out)))
        return self

    def __exit__(self, *a):
        for h in self._h:
            h.remove()
        self._h = []

    def _post(self, l, out):
        x = self._x[l]
        We, be, th, Wd = [t.to(x.device) for t in self.w[l]]
        pre = x.float() @ We.T + be
        act = pre * (pre > th)                       # JumpReLU (ReLU when no threshold is stored)
        self.cache[l] = act[0].detach().cpu()
        if self.mode == "read":
            return out
        if self.positions is not None:
            mask = torch.zeros_like(act)
            for k, f in enumerate(self.by_layer[l]):
                mask[..., self.positions[(l, f)], k] = 1
            act = act * mask
        return out - (act @ Wd).to(out.dtype)


def ablated_logprobs(model, files, ids, feat_pos):
    """Next-token log-probabilities with features zeroed. feat_pos: [((layer, feature), position), ...]."""
    if not feat_pos:
        return next_logprobs(model, ids)
    pos = defaultdict(set)
    for f, p in feat_pos:
        pos[tuple(f)].add(p)
    with FeatureHooks(model, files, list(pos), "ablate", {k: sorted(v) for k, v in pos.items()}):
        return next_logprobs(model, ids)


def read_features(model, files, ids, feat_pos):
    """Activations of features at given positions. Returns {((layer, feature), position): activation}."""
    if not feat_pos:
        return {}
    feats = sorted({tuple(f) for f, _ in feat_pos})
    with FeatureHooks(model, files, feats, "read") as hk:
        next_logprobs(model, ids)
    return {(tuple(f), p): float(hk.cache[f[0]][p, hk.by_layer[f[0]].index(f[1])]) for f, p in feat_pos}


# ----------------------------------------------------------------------------- ablation experiment
SETS = ["top writer", "writers", "writers + inputs", "inhibitors", "both", "10 writers + inputs + 10 inhibitors",
        "early trio", "early trio + writers + inputs", "early trio + both"]


def traced_sets(trace, early=(), early_pos=None, at=None):
    """The feature sets ablated for one case, as {name: [((layer, feature), position), ...]}.
    early: features at the first start-of-turn token (position early_pos), e.g. Gemma's L4/325, L7/283, L8/498.
    at: put every traced feature at this position instead of its own (used for the control positions)."""
    pos = (lambda p: at) if at is not None else (lambda p: p)
    fp = lambda rows: [((x[0], x[1]), pos(x[2])) for x in rows]
    w1, w3, w10 = fp(trace["OUT"][:1]), fp(trace["OUT"][:3]), fp(trace["OUT"][:10])
    inp, inh, inh10 = fp(trace["IN"]), fp(trace["INH"][:3]), fp(trace["INH"][:10])
    s = {"top writer": w1, "writers": w3, "writers + inputs": w3 + inp, "inhibitors": inh, "both": w3 + inp + inh,
         "10 writers + inputs + 10 inhibitors": w10 + inp + inh10}
    if early:
        e = [(tuple(f), early_pos) for f in early]
        s.update({"early trio": e, "early trio + writers + inputs": e + w3 + inp, "early trio + both": e + w3 + inp + inh})
    return s


def writers(trace):
    return [((x[0], x[1]), x[2]) for x in trace["OUT"][:3]]


def ablate_cases(model, tok, files, cases, traces, early=(), sot_token="<start_of_turn>"):
    """Zero each bias case's traced features in the finetuned model.

    Returns {set name: [per-case dict]} with p_bias, p_alt, lost (bias token no longer the top token) and, when the
    type has no-bias cases, the control: the same features zeroed at the decision token of a no-bias case
    (p_next = probability of the token the model actually wrote there, kl = KL(clean || ablated))."""
    tr = {r["slug"]: r for r in traces}
    sot = tok.convert_tokens_to_ids(sot_token)
    early = [tuple(f) for f in early]
    bias = [c for c in cases if c["kind"] == "bias" and c["slug"] in tr]
    nob = [c for c in cases if c["kind"] == "nobias"]
    rows = defaultdict(list)
    for i, c in enumerate(bias):
        r, ids = tr[c["slug"]], case_ids(tok, c)
        bt, at = bias_id(tok, c), alt_id(tok, r)
        ref = next_logprobs(model, ids)
        rows["clean"].append({"slug": c["slug"], "p_bias": float(ref[bt].exp()), "p_alt": float(ref[at].exp()), "lost": False})
        for name, fp in traced_sets(r, early, ids.index(sot) if sot in ids else 1).items():
            lp = ablated_logprobs(model, files, ids, fp)
            rows[name].append({"slug": c["slug"], "p_bias": float(lp[bt].exp()), "p_alt": float(lp[at].exp()),
                               "lost": int(lp.argmax()) != bt})
        if nob:
            cn = nob[i % len(nob)]
            idn = case_ids(tok, cn)
            sot_n = idn.index(sot) if sot in idn else 1
            nxt = tok(cn["next_text"], add_special_tokens=False)["input_ids"][0]
            refn = next_logprobs(model, idn)
            for name, fp in traced_sets(r, early, sot_n, at=len(idn) - 1).items():
                fp = [(f, sot_n) if f in early else (f, p) for f, p in fp]
                lp = ablated_logprobs(model, files, idn, fp)
                rows[name][-1].update(p_next=float(lp[nxt].exp()), kl=float((refn.exp() * (refn - lp)).sum()))
    return dict(rows)


def summarise(rows):
    """{set name: {"p_bias", "p_alt", "lost", "n", ["p_next", "kl"]}} with means over cases."""
    out = {}
    for name, v in rows.items():
        s = {"p_bias": st.mean(x["p_bias"] for x in v), "p_alt": st.mean(x["p_alt"] for x in v),
             "lost": sum(x["lost"] for x in v), "n": len(v)}
        ctl = [x for x in v if "kl" in x]
        if ctl:
            s.update(p_next=st.mean(x["p_next"] for x in ctl), kl=st.mean(x["kl"] for x in ctl))
        out[name] = s
    return out


# ----------------------------------------------------------------------------- transcoder error
def error_removed(model, tok, files, cases, layers):
    """Replace the MLP output at the decision token by the transcoder reconstruction (i.e. remove the transcoder
    error) in `layers`, and compare with the clean run and with zeroing the MLP output there.
    Returns {kind: {"clean", "no_error", "zero", "n"}}: mean probability of the bias token (bias cases) or of the
    token the model actually wrote (no-bias cases)."""
    from safetensors import safe_open
    L = decoder_layers(model)
    TC = {}
    for l in layers:
        dev = next(L[l].mlp.parameters()).device
        with safe_open(files[l], framework="pt") as f:
            keys = list(f.keys())
            TC[l] = {k: f.get_tensor(k).to(dev, torch.bfloat16) for k in ("W_enc", "b_enc", "W_dec", "b_dec")}
            # weights and thresholds in bfloat16, as in the paper's runs
            TC[l]["thr"] = f.get_tensor("activation_function.threshold").to(dev, torch.bfloat16) if "activation_function.threshold" in keys else None
            TC[l]["W_skip"] = f.get_tensor("W_skip").to(dev, torch.bfloat16) if "W_skip" in keys else None

    def recon(l, x):
        t = TC[l]
        We, Wd = t["W_enc"], t["W_dec"]
        pre = (x @ (We.T if We.shape[0] > We.shape[1] else We)).float() + t["b_enc"].float()
        act = pre * (pre > (t["thr"].float() if t["thr"] is not None else 0))
        y = act.to(Wd.dtype) @ (Wd if Wd.shape[0] > Wd.shape[1] else Wd.T) + t["b_dec"]
        return y + x @ t["W_skip"].T if t["W_skip"] is not None else y      # circuit-tracer convention for the skip

    def run(ids, mode):
        hooks, X = [], {}
        if mode != "clean":
            for l in layers:
                hooks.append(L[l].mlp.register_forward_pre_hook(lambda mod, inp, l=l: X.__setitem__(l, inp[0])))

                def post(mod, inp, out, l=l):
                    out = out.clone()
                    out[:, -1] = 0 if mode == "zero" else recon(l, X[l][:, -1]).to(out.dtype)
                    return out
                hooks.append(mlp_out_module(L[l]).register_forward_hook(post))
        try:
            return next_logprobs(model, ids).exp()
        finally:
            for h in hooks:
                h.remove()

    rows = defaultdict(list)
    for c in cases:
        ids = case_ids(tok, c)
        t = bias_id(tok, c) if c["kind"] == "bias" else tok(c["next_text"], add_special_tokens=False)["input_ids"][0]
        rows[c["kind"]].append({m: float(run(ids, m)[t]) for m in ("clean", "no_error", "zero")})
    del TC
    torch.cuda.empty_cache()
    return {k: {m: st.mean(r[m] for r in R) for m in R[0]} | {"n": len(R)} for k, R in rows.items()}


# ----------------------------------------------------------------------------- new writers
def writer_activations(model, tok, files, cases, traces):
    """Activation of each case's three writers at the decision token: {(slug, layer, feature): activation}."""
    tr = {r["slug"]: r for r in traces}
    acts = {}
    for c in cases:
        if c["slug"] not in tr:
            continue
        for (f, p), a in read_features(model, files, case_ids(tok, c), writers(tr[c["slug"]])).items():
            acts[(c["slug"], f[0], f[1])] = a
    return acts


def new_writer_share(acts_org, acts_base):
    """Share of writers that are active in the finetuned model and silent in the base model at the same position."""
    keys = [k for k in acts_org if k in acts_base]
    return sum(acts_base[k] <= 0 < acts_org[k] for k in keys) / len(keys)


def load_json(name):
    return json.loads((HERE / "inputs" / name).read_text())
