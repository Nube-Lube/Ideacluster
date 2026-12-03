"""Tests for the midtraining machinery (docs/pipeline.md), CPU, tiny scale.

    python scripts/test_midtrain.py

[1] chat rendering: roles, think blocks, tool calls, loss masks, mask_think,
    literal special strings stay text
[2] window segments / positions / labels
[3] document masking: a packed window gives each document exactly the logits
    it gets alone (dense SDPA path and FlexAttention path)
[4] vocab growth + Adam state growth
[5] mixed stream: token shares follow a schedule, conversations never split,
    long ones dropped, a continued source resumes at its recorded row
[6] trainer: pretrain -> --continue-from (vocab grows, seq_len + rope_theta
    change, doc masking, SFT) -> resume -> changed data definition refused
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

# CPU only, even with a GPU present (a training run may be using it). Hiding
# it with CUDA_VISIBLE_DEVICES="" instead breaks eager FlexAttention's device
# probe on this torch build. --gpu runs ONLY the CUDA checks (test_gpu), for
# when the GPU is free (e.g. the pretraining run paused at step 70k).
GPU = "--gpu" in sys.argv
if not GPU:
    torch.cuda.is_available = lambda: False

from substrate.chat_format import ChatFormat  # noqa: E402
from substrate.config import (SubstrateConfig, ModelConfig, DataConfig,  # noqa: E402
                              TrainConfig)
from substrate.data import Source, _SourceStream  # noqa: E402
from substrate.graceful import InterruptGuard  # noqa: E402
from substrate.mixed import MixedStreamDataset, _window  # noqa: E402
from substrate.model import SubstrateLM, doc_attention_mask  # noqa: E402
from substrate.tokenizer import Tok  # noqa: E402
from substrate.trainer import build_optimizer, fit  # noqa: E402
from substrate.utils import grow_optimizer_state, grow_vocab_state, sched_value  # noqa: E402

FAILS = []
TOK_BASE = os.path.join(ROOT, "tokenizer-mix32k.json")
TOK_EXT = os.path.join(ROOT, "tokenizer-mix32k-ext.json")


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


# ------------------------------------------------------------------ fixtures
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu "
         "xi omicron pi rho sigma tau upsilon phi chi psi omega").split()


def _doc(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def write_docs(path, n_docs, seed, lo=20, hi=200):
    rng = np.random.default_rng(seed)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n_docs):
            f.write(json.dumps({"text": f"doc{i} " + _doc(rng, int(rng.integers(lo, hi)))}) + "\n")


def write_convs(path, n, seed, long_every=0):
    rng = np.random.default_rng(seed)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            ln = 2000 if long_every and i % long_every == 0 else int(rng.integers(5, 40))
            row = {"messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": f"q{i} " + _doc(rng, ln)},
                {"role": "assistant", "thinking": _doc(rng, 10), "content": f"a{i} " + _doc(rng, 8)},
            ]}
            f.write(json.dumps(row) + "\n")


# ------------------------------------------------------------------ [1]
def test_render():
    print("[1] chat rendering")
    tok = Tok(TOK_EXT)
    fmt = ChatFormat(tok)
    I = fmt.id
    row = {"messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "say <|think|> literally"},
        {"role": "assistant", "thinking": "hmm", "content": "ok",
         "tool_calls": [{"name": "search", "arguments": {"q": "x"}}]},
        {"role": "tool", "content": "result"},
        {"role": "assistant", "reasoning_content": "done", "content": "final"},
    ]}
    ids, labels = fmt.render(row)
    check(len(ids) == len(labels), "ids and labels align")
    seq = [i for i in ids if i >= 32768]
    want = [I["<|system|>"], I["<|end|>"], I["<|user|>"], I["<|end|>"],
            I["<|assistant|>"], I["<|think|>"], I["<|/think|>"], I["<|tool_call|>"],
            I["<|/tool_call|>"], I["<|end|>"], I["<|tool|>"], I["<|end|>"],
            I["<|assistant|>"], I["<|think|>"], I["<|/think|>"], I["<|end|>"]]
    check(seq == want, "special tokens appear by id in turn order "
          "(the literal '<|think|>' in the user turn is not one of them)")
    lab = np.array(labels)
    ida = np.array(ids)
    learned = ida[lab != -100]
    check(I["<|assistant|>"] not in learned and I["<|user|>"] not in learned
          and I["<|tool|>"] not in learned, "role tokens are context, never targets")
    check(int((learned == I["<|end|>"]).sum()) == 2,
          "both assistant <|end|> tokens are targets, user/system/tool ones are not")
    check(I["<|think|>"] in learned and I["<|tool_call|>"] in learned,
          "think and tool-call delimiters are targets")
    ids2, labels2 = fmt.render({**row, "mask_think": True})
    l2 = np.array(labels2)
    check(ids2 == ids, "mask_think changes labels only")
    check(I["<|think|>"] not in np.array(ids2)[l2 != -100]
          and int((l2 != -100).sum()) < int((lab != -100).sum()),
          "mask_think removes the reasoning span from the loss")
    plain, plab = fmt.render({"messages": [{"role": "user", "content": "x"},
                                           {"role": "assistant", "content": "y"}]})
    check(I["<|think|>"] in plain and I["<|/think|>"] in plain,
          "an assistant turn without reasoning still gets a (empty) think block")
    plearn = np.array(plain)[np.array(plab) != -100]
    check(I["<|think|>"] not in plearn and I["<|/think|>"] not in plearn
          and I["<|end|>"] in plearn,
          "an empty think block is masked; the answer and <|end|> still train")
    check(fmt.render({"messages": [{"role": "user", "content": "x"}]}) is None,
          "a row with no assistant turn renders to None")
    spec = {"type": "function", "function": {"name": "lookup", "description": "d",
                                             "parameters": {"type": "object"}}}
    tids, tlab = fmt.render({"tools": [spec], "messages": [
        {"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]})
    text = tok.tok.decode(tids, skip_special_tokens=False)
    check(tids[0] == I["<|system|>"] and '"name":"lookup"' in text and "# Tools" in text,
          "tools are listed in a system turn created for them")
    check(all(l == -100 for l in tlab[:tids.index(I["<|user|>"])]),
          "the tool list is context, not a target")
    two = {"messages": [{"role": "user", "content": "a"},
                        {"role": "assistant", "content": "b", "train": False},
                        {"role": "user", "content": "c"},
                        {"role": "assistant", "content": "d"}]}
    t2, l2b = fmt.render(two)
    check(int((np.array(l2b) == I["<|end|>"]).sum()) == 1,
          "an assistant turn with train: false carries no loss; the next one does")
    check(fmt.render({"messages": two["messages"][:2]}) is None,
          "a row whose only assistant turn has train: false renders to None")


# ------------------------------------------------------------------ [2]
def test_window():
    print("[2] window segments / positions / labels")
    ids = np.arange(10, 20)
    st = np.zeros(10, dtype=bool)
    st[[3, 7]] = True            # window opens mid-document, then 2 docs start
    w = _window(ids, st)
    check(w["seg"].tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2, 2], "segment ids")
    check(w["pos"].tolist() == [0, 1, 2, 0, 1, 2, 3, 0, 1, 2], "positions restart per document")
    check(w["labels"][3] == -100 and w["labels"][7] == -100 and w["labels"][4] == 14,
          "a document's first token is not a target; the rest are")


# ------------------------------------------------------------------ [3]
def _tiny_model(vocab=300, nope_every=2, theta=10000.0):
    torch.manual_seed(0)
    m = ModelConfig(d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, seq_len=64,
                    vocab_size=vocab, nope_every=nope_every, rope_theta=theta)
    model = SubstrateLM(m).eval()
    with torch.no_grad():          # zero-init writers would hide attention bugs
        for b in model.blocks:
            b.attn.wo.weight.normal_(0, 0.05)
            b.ffn.w_down.weight.normal_(0, 0.05)
    return model


def test_doc_mask():
    print("[3] document masking")
    model = _tiny_model()
    g = torch.Generator().manual_seed(1)
    a = torch.randint(0, 300, (1, 9), generator=g)
    b = torch.randint(0, 300, (1, 14), generator=g)
    c = torch.randint(0, 300, (1, 9), generator=g)
    packed = torch.cat([a, b, c], 1)                     # 32 tokens, 3 documents
    seg = torch.tensor([[0] * 9 + [1] * 14 + [2] * 9])
    pos = torch.cat([torch.arange(9), torch.arange(14), torch.arange(9)])[None]
    with torch.no_grad():
        alone = torch.cat([model(a), model(b), model(c)], 1)
        dense = model(packed, pos=pos, attn_mask=doc_attention_mask(seg, dense=True))
        flex = model(packed, pos=pos, attn_mask=doc_attention_mask(seg, dense=False))
        plain = model(packed)
    check(torch.allclose(dense, alone, atol=1e-5),
          f"dense mask: packed logits == each document alone "
          f"(max diff {(dense - alone).abs().max():.1e})")
    check(torch.allclose(flex, alone, atol=1e-4),
          f"FlexAttention mask: packed logits == each document alone "
          f"(max diff {(flex - alone).abs().max():.1e})")
    check(not torch.allclose(plain[:, 9:], alone[:, 9:], atol=1e-3),
          "control: without the mask, later documents do see earlier ones")
    check(torch.allclose(plain[:, :9], alone[:, :9], atol=1e-5),
          "default path is unchanged (first document matches)")

    # partial gradient checkpointing (train.grad_ckpt_layers): same gradients
    mask = doc_attention_mask(seg, dense=True)
    grads = []
    for on, n in ((False, 0), (True, 0), (True, 2)):
        model.train().zero_grad(set_to_none=True)
        model.grad_ckpt, model.grad_ckpt_layers = on, n
        model(packed, pos=pos, attn_mask=mask).float().pow(2).mean().backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    model.grad_ckpt, model.grad_ckpt_layers = False, 0
    model.eval()
    check(torch.allclose(grads[1], grads[0], atol=1e-6)
          and torch.allclose(grads[2], grads[0], atol=1e-6),
          "checkpointing all blocks or only the first 2 leaves gradients unchanged")


# ------------------------------------------------------------------ [4]
def test_grow():
    print("[4] vocab + Adam state growth")
    small = _tiny_model(vocab=300).train()
    opt = torch.optim.AdamW(small.parameters(), lr=1e-3)
    x = torch.randint(0, 300, (2, 16))
    for _ in range(2):
        small(x).float().mean().backward()
        opt.step()
        opt.zero_grad()
    big = _tiny_model(vocab=364).train()
    sd, grown = grow_vocab_state(small.state_dict(), big.state_dict())
    big.load_state_dict(sd, strict=True)
    E_old, E_new = small.tok_emb.weight.detach(), big.tok_emb.weight.detach()
    check(grown == (300, 364), "reports 300 -> 364 rows")
    check(torch.equal(E_new[:300], E_old), "old rows copied exactly")
    check(torch.allclose(E_new[300:], E_old.mean(0).expand(64, -1)), "new rows = mean of old rows")
    check(big.lm_head.weight is big.tok_emb.weight, "embeddings stay tied")
    opt2 = torch.optim.AdamW(big.parameters(), lr=1e-3)
    opt2.load_state_dict(grow_optimizer_state(opt.state_dict(), opt2))
    st_old = opt.state[small.tok_emb.weight]
    st_new = opt2.state[big.tok_emb.weight]
    check(torch.equal(st_new["exp_avg"][:300], st_old["exp_avg"])
          and torch.equal(st_new["exp_avg_sq"][:300], st_old["exp_avg_sq"]),
          "Adam moments of old rows carried")
    check(float(st_new["exp_avg"][300:].abs().sum()) == 0
          and float(st_new["exp_avg_sq"][300:].abs().sum()) == 0, "new rows: zero Adam state")
    big(torch.randint(0, 364, (2, 16))).float().mean().backward()
    opt2.step()
    check(torch.isfinite(big.tok_emb.weight).all().item(), "a step after growth is finite")
    try:
        grow_vocab_state(big.state_dict(), small.state_dict())
        check(False, "shrinking the vocab is refused")
    except ValueError:
        check(True, "shrinking the vocab is refused")


# ------------------------------------------------------------------ [5]
def test_stream(tmp):
    print("[5] mixed stream")
    tok = Tok(TOK_EXT)
    d1, d2 = os.path.join(tmp, "d1.jsonl"), os.path.join(tmp, "d2.jsonl")
    s1 = os.path.join(tmp, "s1.jsonl")
    write_docs(d1, 400, 1)
    write_docs(d2, 400, 2)
    write_convs(s1, 300, 3, long_every=10)
    docs = [Source("d1", [d1], 3.0), Source("d2", [d2], 1.0)]
    sft = [Source("s1", [s1], 1.0)]
    share = [[0, 0.0], [100, 0.5]]
    ds = MixedStreamDataset(docs, sft, share, tok, seq_len=256, shuffle_buffer=50,
                            sft_shuffle_buffer=20, seed=7)
    check(abs(sched_value(share, 50) - 0.25) < 1e-9, "schedule interpolates")
    it = iter(ds)
    ds.step = 0
    first = [next(it) for _ in range(40)]
    check(set(ds.emitted) <= {"d1", "d2"}, "share 0 -> no SFT windows at step 0")
    d_tok = ds.emitted.get("d1", 0) / max(1, ds.emitted.get("d1", 0) + ds.emitted.get("d2", 0))
    check(abs(d_tok - 0.75) < 0.05, f"doc weights 3:1 -> d1 token share {d_tok:.3f} ~ 0.75")
    ds.emitted.clear()
    ds.step = 100
    for _ in range(400):
        w = next(it)
    tot = sum(ds.emitted.values())
    got = ds.emitted.get("s1", 0) / tot
    check(abs(got - 0.5) < 0.03, f"SFT share of real tokens {got:.3f} ~ 0.5 at step 100")
    st = ds.sft_stats()["s1"]
    check(st["dropped_long"] > 0, f"conversations longer than seq_len dropped ({st['dropped_long']})")
    # a fresh conversation never continues across windows: every SFT window's
    # first token is a role token (or padding-only)
    sft_ws = []
    ds2 = MixedStreamDataset([], sft, 1.0, tok, seq_len=256, sft_shuffle_buffer=20, seed=7)
    it2 = iter(ds2)
    for _ in range(30):
        sft_ws.append(next(it2))
    fmt = ChatFormat(tok)
    roles = {fmt.id["<|system|>"], fmt.id["<|user|>"]}
    check(all(int(w["ids"][0]) in roles for w in sft_ws), "each SFT window starts a conversation")
    check(all(w["pos"][0] == 0 for w in sft_ws), "and at position 0")
    learn = sum(int((w["labels"] != -100).sum()) for w in sft_ws)
    check(learn > 0, "SFT windows carry loss on assistant tokens")
    # continuing a source at a recorded row reproduces the pretraining order
    ref = _SourceStream(docs[0], tok, 256, "text", 50, seed=ds._seed("d1"), start_rows=120)
    got_doc = next(iter(ref._shuffled()))[1]
    ds3 = MixedStreamDataset([docs[0]], [], 0.0, tok, seq_len=256, shuffle_buffer=50, seed=7)
    ds3.resume_state = {"d1": 120}
    it3 = iter(ds3)
    w3 = next(it3)
    want = tok.encode(got_doc)[:16]
    check(list(w3["ids"][:16].numpy()) == list(want),
          "a source resumed at row 120 continues with the same document as the "
          "pretraining stream would")

    # exact resume: rows sitting in a shuffle / packing buffer at the
    # checkpoint are replayed, so a stop-and-resume neither skips nor repeats
    from substrate.mixed import _SFTWindows
    trained = []
    orig_emit = _SFTWindows._emit

    def rec_emit(self, *a):
        trained.extend(self._win_ords)
        return orig_emit(self, *a)
    _SFTWindows._emit = rec_emit
    try:
        def run(n, state=None, pend=None):
            d = MixedStreamDataset([], sft, 1.0, tok, seq_len=256, sft_shuffle_buffer=20, seed=7)
            d.resume_state, d.resume_pending = state, pend
            i = iter(d)
            for _ in range(n):
                next(i)
            return d
        trained.clear()
        a = run(15)
        first = list(trained)
        st, pend = a.data_state(), a.data_pending()
        trained.clear()
        b = run(25, st, pend)
        second = list(trained)
        check(len(pend["s1"]) > 0 and len(set(first) & set(second)) == 0,
              f"resume repeats no conversation ({len(pend['s1'])} were buffered at the stop)")
        long_ords = {o for o in range(1, st["s1"] + 1) if (o - 1) % 10 == 0}   # long_every=10: dropped
        still = set(b.data_pending()["s1"])     # replayed, still buffered in run b
        missing = set(range(1, st["s1"] + 1)) - set(first) - set(second) - long_ords - still
        check(not missing, f"and skips none: every row read before the stop is trained "
                           f"(missing {sorted(missing)[:5]})")
    finally:
        _SFTWindows._emit = orig_emit
    # document sources: buffered docs replayed too
    a = _SourceStream(docs[0], tok, 256, "text", 50, seed=3)
    ga = a._shuffled()
    got_a = [next(ga)[0] for _ in range(100)]
    b = _SourceStream(docs[0], tok, 256, "text", 50, seed=3, start_rows=a.rows_read,
                      replay=a.pending())
    got_b = [o for o, _ in itertools.islice(b._shuffled(), 200)]
    rep_ab = set(got_a) & set(got_b)
    miss = set(range(1, a.rows_read + 1)) - set(got_a) - set(got_b) - set(b.pending())
    check(not rep_ab and not miss,
          f"document stream: buffered docs replayed, none repeated "
          f"(repeated {sorted(rep_ab)[:5]}, missing {sorted(miss)[:5]})")
    c = _SourceStream(docs[0], tok, 256, "text", 10_000, seed=3, buffer_tokens=2_000)
    gc = c._shuffled()
    next(gc)
    check(len(c._buf) < 400, f"token cap limits the buffer ({len(c._buf)} docs, not 10,000)")


# ------------------------------------------------------------------ [6]
def _cfg(name, out, tok, data, seq_len, vocab, theta, steps, sources_file,
         lr_points=None, continue_from=None):
    t = TrainConfig(micro_bs=2, grad_accum=1, steps=steps, lr=1e-3, warmup_pct=0.1,
                    eval_every=1000, log_every=1000, save_every=5, bf16=False,
                    grad_ckpt=False, fused_adam=False, tensorboard=False, seed=1234,
                    out_dir=out, keep_last_k=3,
                    lr_points=lr_points or [], continue_from=continue_from)
    data.sources_file = sources_file
    data.shuffle_buffer = 16
    data.heldout_windows = 2
    return SubstrateConfig(
        name=name, tokenizer=tok,
        model=ModelConfig(d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                          seq_len=seq_len, vocab_size=vocab, nope_every=2,
                          rope_theta=theta),
        data=data, train=t)


def test_trainer(tmp):
    print("[6] trainer: pretrain -> continue -> resume")
    d1 = os.path.join(tmp, "t_d1.jsonl")
    d2 = os.path.join(tmp, "t_d2.jsonl")
    s1 = os.path.join(tmp, "t_s1.jsonl")
    held = os.path.join(tmp, "t_held.jsonl")
    write_docs(d1, 300, 11)
    write_docs(d2, 300, 12)
    write_docs(held, 30, 13)
    write_convs(s1, 200, 14)
    reg = os.path.join(tmp, "sources.yaml")
    with open(reg, "w") as f:
        f.write(f"sources:\n  d1: {{globs: [{json.dumps(d1)}]}}\n"
                f"  d2: {{globs: [{json.dumps(d2)}]}}\n"
                f"  s1: {{globs: [{json.dumps(s1)}]}}\n")
    out = os.path.join(tmp, "ckpts")
    g = InterruptGuard(quiet=True)

    # stage 0: ordinary pretraining (the existing path), 10 steps
    pre = _cfg("pre", out, TOK_BASE, DataConfig(mix={"d1": 1.0, "d2": 1.0},
               heldout_glob=[held]), 64, 32768, 10000.0, 10, reg)
    fit(pre, Tok(TOK_BASE), quiet=True, interrupt=g)
    pre_ck = os.path.join(out, "pre", "pre_step00000010.pt")
    check(os.path.isfile(pre_ck), "pretraining stage saved step 10")
    p0 = torch.load(pre_ck, map_location="cpu", weights_only=False)

    # stage 1: continue with grown vocab, longer context, new theta, SFT ramp
    lr_pts = [[10, 1e-4], [12, 1e-3], [30, 1e-4]]
    mid_data = lambda: DataConfig(mix={"d1": 1.0, "d2": [[10, 1.0], [20, 3.0]]},
                                  sft_mix={"s1": 1.0}, sft_share=[[10, 0.0], [14, 0.4]],
                                  doc_mask=True, heldout_glob=[held], heldout_seq_len=64)
    mid = _cfg("mid", out, TOK_EXT, mid_data(), 128, 32832, 1e6, 20, reg,
               lr_points=lr_pts, continue_from=pre_ck)
    _, log = fit(mid, Tok(TOK_EXT), quiet=True, interrupt=g)
    check(log[0]["step"] == 10 and log[-1]["step"] == 19,
          f"global step continues: ran steps {log[0]['step']}..{log[-1]['step']}")
    check(abs(log[0]["lr"] - 1e-4) < 1e-12 and abs(log[2]["lr"] - 1e-3) < 1e-12,
          "lr_points: re-warmup 1e-4 -> 1e-3 over the first two steps")
    check(all(np.isfinite(r["loss"]) for r in log), "losses finite with doc masking + SFT")
    m_ck = os.path.join(out, "mid", "mid_step00000020.pt")
    p1 = torch.load(m_ck, map_location="cpu", weights_only=False)
    check(p1["model"]["tok_emb.weight"].shape[0] == 32832, "checkpoint has the grown vocab")
    check(p1["data_state"]["d1"] > p0["data_state"]["d1"]
          and p1["data_state"]["d2"] > p0["data_state"]["d2"],
          "document sources continued past their pretraining read positions")
    check(p1["data_salts"]["d1"] == p0["data_salts"]["d1"],
          "continued sources keep their pretraining seed salt")
    check("s1" in p1["data_state"] and "data_sched" in p1, "SFT position and scheduler state saved")
    check(p1.get("continued_from", "").endswith("pre_step00000010.pt"), "records its parent")

    # resume the same stage to step 25
    mid2 = _cfg("mid", out, TOK_EXT, mid_data(), 128, 32832, 1e6, 25, reg,
                lr_points=lr_pts, continue_from=pre_ck)
    _, log2 = fit(mid2, Tok(TOK_EXT), quiet=True, interrupt=g)
    check(log2 and log2[0]["step"] == 21, f"resume within the stage starts at step "
          f"{log2[0]['step'] if log2 else '?'} (existing resume convention)")

    # a changed data definition is refused on resume
    bad = mid_data()
    bad.sft_share = 0.9
    mid3 = _cfg("mid", out, TOK_EXT, bad, 128, 32832, 1e6, 30, reg, lr_points=lr_pts)
    try:
        fit(mid3, Tok(TOK_EXT), quiet=True, interrupt=g)
        check(False, "changed sft_share refused on resume")
    except SystemExit:
        check(True, "changed sft_share refused on resume")


def test_gpu():
    """CUDA: compiled FlexAttention + bf16 + grad checkpointing, the way the
    real stages run, at a size that takes seconds."""
    print("[gpu] compiled FlexAttention on CUDA")
    from substrate.model import build_model
    from substrate.trainer import lm_loss
    dev = "cuda"
    m = ModelConfig(d_model=256, n_layers=4, n_heads=4, n_kv_heads=2, seq_len=1024,
                    vocab_size=32832, nope_every=2, rope_theta=1e6)
    torch.manual_seed(0)
    model = build_model(m).to(dev).eval()
    with torch.no_grad():
        for b in model.blocks:
            b.attn.wo.weight.normal_(0, 0.02)
            b.ffn.w_down.weight.normal_(0, 0.02)
    lens = [300, 500, 224]
    docs = [torch.randint(0, 32768, (1, n), device=dev) for n in lens]
    packed = torch.cat(docs, 1)
    seg = torch.cat([torch.full((n,), i, device=dev) for i, n in enumerate(lens)])[None]
    pos = torch.cat([torch.arange(n, device=dev) for n in lens])[None]
    mask = doc_attention_mask(seg)
    check(not isinstance(mask, torch.Tensor), "CUDA builds a FlexAttention BlockMask")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        alone = torch.cat([model(d) for d in docs], 1).float()
        flex = model(packed, pos=pos, attn_mask=mask).float()
    err = (flex - alone).abs().max().item()
    check(err < 0.15, f"bf16 packed logits match each document alone (max diff {err:.3f})")
    model.train()
    model.grad_ckpt = True
    fn = torch.compile(lm_loss)
    labels = packed.clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(3):
        loss = fn(model, packed, labels, True, pos, doc_attention_mask(seg))
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    check(all(np.isfinite(losses)) and losses[-1] < losses[0],
          f"compiled training steps with grad checkpointing: loss {losses[0]:.2f} -> "
          f"{losses[-1]:.2f}")


def main():
    if GPU:
        test_gpu()
        print("\n" + (f"{len(FAILS)} FAILED" if FAILS else "gpu checks passed"))
        return 1 if FAILS else 0
    tmp = tempfile.mkdtemp(prefix="substrate_mid_")
    try:
        test_render()
        test_window()
        test_doc_mask()
        test_grow()
        test_stream(tmp)
        test_trainer(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED")
        for f in FAILS:
            print("  - " + f)
        return 1
    print("all midtraining tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
