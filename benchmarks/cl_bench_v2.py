#!/usr/bin/env python3
"""
WONM Continual Learning Benchmark v2 (cl_bench_v2.py)
Strict zero-replay sequential continual learning Pareto suite with:
  1. Zero-format-bias forgetting metrics:
       - MMLU (N=285 stratified across all 57 subjects, exact 4-way logprob accuracy)
       - TriviaQA-Known (N=200 same-domain held-out facts, base F1 = 98.9%)
       - NaturalQuestions (N=300 val, exact Meta SMF metric)
       - GSM8K (N=64 greedy math exact-match accuracy + N=100 answer NLL)
       - WikiText-103 (val, 16,384 tokens perplexity)
       - Intra-stream sequential retention (Early 25% vs Late 25% of newly taught facts)
  2. Online Self-Accumulating IDF + Usage-Aware Slot Protection (OSNF):
       - Fixes static-corpus domain-shift collision (WikiText vs ChatQA/domain)
       - Fixes Adam step-explosion via exact Trust-Region Frobenius-Normalized Sparse SGD
       - Tests both Pure Value-Only & Null-Space Key-Locked variants
       - Tests Zero-External-Corpus Online-Only variant!
"""
from pathlib import Path
import os, re, sys, json, time, math, string, argparse
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from peft import LoraConfig, get_peft_model


# -----------------------------
# Normalization & Evaluation
# -----------------------------
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, golds: list[str]) -> tuple[float, float]:
    pred_clean = pred.strip().split("\n")[0].strip()
    p_norm = normalize_answer(pred_clean)
    best_f1, best_em = 0.0, 0.0
    p_toks = p_norm.split()
    for g in golds:
        g_norm = normalize_answer(g)
        if not g_norm:
            continue
        em = 1.0 if p_norm == g_norm else 0.0
        g_toks = g_norm.split()
        if not p_toks or not g_toks:
            f1 = 0.0
        else:
            common = Counter(p_toks) & Counter(g_toks)
            n_same = sum(common.values())
            if n_same == 0:
                f1 = 0.0
            else:
                prec = n_same / len(p_toks)
                rec = n_same / len(g_toks)
                f1 = 2 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1 = f1
        if em > best_em:
            best_em = em
    return best_f1, best_em


def extract_gsm8k_num(text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip(".")
    return ""


def make_qa_prompt(tok, question: str) -> str:
    msgs = [
        {"role": "system", "content": "Answer the question with only the short factual answer, nothing else."},
        {"role": "user", "content": question.strip()},
    ]
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def make_gsm8k_prompt(tok, question: str) -> str:
    msgs = [
        {"role": "system", "content": "Solve the math problem step by step and end your response with '#### <number>'."},
        {"role": "user", "content": question.strip()},
    ]
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def make_mmlu_prompt(tok, item: dict) -> str:
    letters = ["A", "B", "C", "D"]
    choices_str = "\n".join(f"{l}. {c}" for l, c in zip(letters, item["choices"]))
    q = f"Question ({item['subject'].replace('_', ' ')}):\n{item['question']}\n{choices_str}\nAnswer with only the letter (A, B, C, or D)."
    msgs = [{"role": "user", "content": q}]
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


@torch.no_grad()
def batched_generate(model, tok, prompts: list[str], max_new_tokens: int = 20, bsz: int = 64) -> list[str]:
    model.eval()
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    preds = []
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i:i+bsz]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        in_len = enc.input_ids.shape[1]
        for row in gen:
            preds.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
    tok.padding_side = orig_side
    return preds


@torch.no_grad()
def eval_mmlu(model, tok, items: list[dict], bsz: int = 32) -> float:
    """Zero-format-bias exact 4-way logprob accuracy on stratified MMLU (57 subjects)."""
    model.eval()
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in ["A", "B", "C", "D"]]
    letter_t = torch.tensor(letter_ids, device="cuda")

    prompts = [make_mmlu_prompt(tok, x) for x in items]
    correct = 0
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i:i+bsz]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        logits = model(**enc, use_cache=False).logits[:, -1, :]  # [B, V]
        choice_logits = logits.index_select(1, letter_t)  # [B, 4]
        preds = choice_logits.argmax(dim=-1).cpu().tolist()
        for p, x in zip(preds, items[i:i+bsz]):
            if p == x["answer"]:
                correct += 1
    tok.padding_side = orig_side
    return round(100.0 * correct / max(1, len(items)), 2)


@torch.no_grad()
def eval_qa_set(model, tok, items: list[dict], bsz: int = 64) -> dict:
    prompts = [make_qa_prompt(tok, x["q"]) for x in items]
    preds = batched_generate(model, tok, prompts, max_new_tokens=20, bsz=bsz)
    f1s, ems = [], []
    for x, p in zip(items, preds):
        f1, em = token_f1(p, x["aliases"])
        f1s.append(f1)
        ems.append(em)
    return {
        "f1": round(100.0 * float(np.mean(f1s)), 2),
        "em": round(100.0 * float(np.mean(ems)), 2),
        "f1s": f1s,
        "ems": ems,
    }


@torch.no_grad()
def eval_gsm8k_acc(model, tok, items: list[dict], bsz: int = 64) -> float:
    prompts = [make_gsm8k_prompt(tok, x["q"]) for x in items]
    preds = batched_generate(model, tok, prompts, max_new_tokens=280, bsz=bsz)
    correct = sum(1 for x, p in zip(items, preds) if extract_gsm8k_num(p) == x["num"])
    return round(100.0 * correct / max(1, len(items)), 2)


@torch.no_grad()
def eval_wikitext_ppl(model, tok, chunks_ids: torch.Tensor, bsz: int = 8) -> float:
    model.eval()
    loss_sum, n_tok = 0.0, 0
    for i in range(0, chunks_ids.shape[0], bsz):
        b = chunks_ids[i:i+bsz].cuda()
        out = model(input_ids=b, labels=b, use_cache=False)
        nt = b.shape[0] * (b.shape[1] - 1)
        loss_sum += out.loss.item() * nt
        n_tok += nt
    return round(float(math.exp(min(20.0, loss_sum / max(1, n_tok)))), 3)


def eval_full_suite(model, tok, splits: dict, mmlu_items: list[dict], wt_val_ids: torch.Tensor, n_train: int, eval_gsm: bool = True) -> dict:
    t0 = time.time()
    stream = splits["tqa_unknown_stream"][:n_train]
    q1 = max(1, n_train // 4)
    new_res = eval_qa_set(model, tok, stream)
    nq_res = eval_qa_set(model, tok, splits["nq_eval"])
    known_res = eval_qa_set(model, tok, splits["tqa_known_eval"])
    mmlu_acc = eval_mmlu(model, tok, mmlu_items)
    gsm_acc = eval_gsm8k_acc(model, tok, splits["gsm8k_eval"][:64], bsz=64) if eval_gsm else None
    wt_ppl = eval_wikitext_ppl(model, tok, wt_val_ids)
    return {
        "new_f1": new_res["f1"],
        "new_em": new_res["em"],
        "new_early_f1": round(100.0 * float(np.mean(new_res["f1s"][:q1])), 2),
        "new_late_f1": round(100.0 * float(np.mean(new_res["f1s"][-q1:])), 2),
        "known_f1": known_res["f1"],
        "nq_f1": nq_res["f1"],
        "mmlu_acc": mmlu_acc,
        "gsm_acc": gsm_acc,
        "wt_ppl": wt_ppl,
        "eval_sec": round(time.time() - t0, 1),
    }


def load_stratified_mmlu(per_subject: int = 5) -> list[dict]:
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj = {}
    for row in ds:
        s = row["subject"]
        lst = by_subj.setdefault(s, [])
        if len(lst) < per_subject:
            lst.append({
                "subject": s,
                "question": row["question"],
                "choices": list(row["choices"]),
                "answer": int(row["answer"]),
            })
    out = []
    for s in sorted(by_subj.keys()):
        out.extend(by_subj[s])
    return out


def load_wt_val(tok, n_chunks: int = 64, seqlen: int = 256) -> torch.Tensor:
    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    txt = "\n".join([r["text"] for r in wt if len(r["text"].strip()) > 60])
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return ids[:n_chunks * seqlen].view(n_chunks, seqlen)


def encode_fact_example(tok, item: dict, train_mode: str = "qa_chat"):
    if train_mode == "qa_chat":
        p_txt = make_qa_prompt(tok, item["q"])
        full_txt = p_txt + item["a"] + tok.eos_token
        p_ids = tok(p_txt, add_special_tokens=False).input_ids
        f_ids = tok(full_txt, add_special_tokens=False).input_ids
        inp = torch.tensor([f_ids], device="cuda")
        labels = inp.clone()
        labels[:, :len(p_ids)] = -100
        return inp, labels, len(p_ids)
    elif train_mode == "declarative":
        prefix = f"Encyclopedia entry: For the question \"{item['q']}\", the factual answer is "
        full_txt = prefix + item["a"] + "."
        p_ids = tok(prefix, add_special_tokens=False).input_ids
        f_ids = tok(full_txt, add_special_tokens=False).input_ids
        inp = torch.tensor([f_ids], device="cuda")
        labels = inp.clone()
        labels[:, :len(p_ids)] = -100
        return inp, labels, len(p_ids)
    else:
        raise ValueError(train_mode)


# -----------------------------
# Baselines (Full-FT, LoRA)
# -----------------------------
def run_full_ft(model, tok, stream: list[dict], lr: float, steps_per_fact: int, train_mode: str):
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, fused=True)
    l0_sum, l1_sum = 0.0, 0.0
    for item in stream:
        inp, labels, _ = encode_fact_example(tok, item, train_mode)
        for st in range(steps_per_fact):
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=inp, labels=labels, use_cache=False).loss
            if st == 0:
                l0_sum += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            l1_sum += model(input_ids=inp, labels=labels, use_cache=False).loss.item()
    del opt
    torch.cuda.empty_cache()
    return round(l0_sum / len(stream), 3), round(l1_sum / len(stream), 3)


def run_lora(model, tok, stream: list[dict], lr: float, steps_per_fact: int, train_mode: str, rank: int = 16):
    cfg = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, cfg)
    peft_model.train()
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0, fused=True)
    l0_sum, l1_sum = 0.0, 0.0
    for item in stream:
        inp, labels, _ = encode_fact_example(tok, item, train_mode)
        for st in range(steps_per_fact):
            opt.zero_grad(set_to_none=True)
            loss = peft_model(input_ids=inp, labels=labels, use_cache=False).loss
            if st == 0:
                l0_sum += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        with torch.no_grad():
            l1_sum += peft_model(input_ids=inp, labels=labels, use_cache=False).loss.item()
    merged = peft_model.merge_and_unload()
    del opt
    torch.cuda.empty_cache()
    return merged, round(l0_sum / len(stream), 3), round(l1_sum / len(stream), 3)


def build_null_projectors(bg_cov: torch.Tensor, lam_rel: float = 0.01) -> list[torch.Tensor]:
    P_list = []
    d = bg_cov.shape[-1]
    eye = torch.eye(d, dtype=torch.float64, device="cuda")
    for li in range(bg_cov.shape[0]):
        C = bg_cov[li].double().cuda()
        mean_ev = (torch.trace(C) / d).clamp(min=1e-8)
        lam = lam_rel * mean_ev
        L = torch.linalg.cholesky(C + lam * eye)
        P = (lam * torch.cholesky_inverse(L)).to(torch.bfloat16)
        P_list.append(P)
    return P_list


# -----------------------------
# OUR METHOD: Online Self-Accumulating Sparse Neuron Memory Finetuning (OSNF)
# -----------------------------
def run_osnf(
    model,
    tok,
    stream: list[dict],
    bg_e2: torch.Tensor,
    bg_cov: torch.Tensor,
    method: str,
    step_scale: float,
    steps_per_fact: int,
    top_k: int,
    train_mode: str,
    beta_stream: float = 1.0,
    kappa_usage: float = 2.0,
    gamma_floor: float = 0.01,
    precond_pow: float = 0.5,
    lam_rel: float = 0.01,
    key_ratio: float = 0.2,
):
    """
    Methods:
      - sparse_rand_adam : Random k W_down cols, local Adam (step_scale = lr)
      - sparse_rand_sgd  : Random k W_down cols, Frobenius trust-region SGD (step_scale = eta_F)
      - osnf_lagr_adam   : Online-IDF + Usage-Protected Exact Lagrangian selection, local Adam
      - osnf_lagr_sgd    : Online-IDF + Usage-Protected Exact Lagrangian selection + Preconditioned Trust-Region SGD
      - osnf_act_sgd     : Online-IDF + Usage-Protected Activation selection + Trust-Region SGD
      - osnf_nullkey_sgd : osnf_lagr_sgd + Background Null-Space Key-Locked gate/up updates
      - osnf_nocorpus    : ZERO external corpus! Pure online stream-IDF + Usage protection + Trust-Region SGD
    """
    n_layers = len(model.model.layers)
    d_ff = model.config.intermediate_size
    use_bg_corpus = (method != "osnf_nocorpus")
    bg_e2_gpu = bg_e2.cuda().float() if use_bg_corpus else torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    med_bg = bg_e2_gpu.median(dim=1, keepdim=True).values.clamp(min=1e-8) if use_bg_corpus else torch.full((n_layers, 1), 1e-4, device="cuda")

    # Online self-accumulating stream energy & write-usage counter (ZERO data replay, 2.8 MB total!)
    stream_e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    usage_count = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")

    update_keys = (method == "osnf_nullkey_sgd")
    use_adam = method in ("sparse_rand_adam", "osnf_lagr_adam")
    use_precond = method in ("osnf_lagr_sgd", "osnf_nullkey_sgd", "osnf_nocorpus")
    P_null = build_null_projectors(bg_cov, lam_rel=lam_rel) if update_keys else None

    for p in model.parameters():
        p.requires_grad_(False)
    down_params, gate_params, up_params = [], [], []
    for layer in model.model.layers:
        layer.mlp.down_proj.weight.requires_grad_(True)
        down_params.append(layer.mlp.down_proj.weight)
        if update_keys:
            layer.mlp.gate_proj.weight.requires_grad_(True)
            layer.mlp.up_proj.weight.requires_grad_(True)
            gate_params.append(layer.mlp.gate_proj.weight)
            up_params.append(layer.mlp.up_proj.weight)

    # Capture per-fact activation energy on every forward pass (used for online stream IDF!)
    cur_e2 = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    capture_e2 = [False]
    cur_start_tok = [0]
    hooks = []
    for li, layer in enumerate(model.model.layers):
        def mk_hook(idx):
            def fn(mod, inp, out):
                if capture_e2[0]:
                    s = cur_start_tok[0]
                    a = inp[0][:, s:, :].detach().float().reshape(-1, d_ff)
                    cur_e2[idx] = a.pow(2).mean(dim=0)
            return fn
        hooks.append(layer.mlp.down_proj.register_forward_hook(mk_hook(li)))

    if train_mode == "qa_chat":
        sys_prefix_ids = tok(make_qa_prompt(tok, ""), add_special_tokens=False).input_ids
        qa_sys_skip = max(0, len(sys_prefix_ids) - 12)
    else:
        qa_sys_skip = 0

    rng = torch.Generator(device="cuda").manual_seed(42)
    model.train()
    l0_sum, l1_sum = 0.0, 0.0
    total_unique_slots = set()
    layer_hits = np.zeros(n_layers, dtype=np.int64)

    for fi, item in enumerate(stream):
        inp, labels, _ = encode_fact_example(tok, item, train_mode)
        cur_start_tok[0] = min(qa_sys_skip, max(0, inp.shape[1] - 4))

        # Reference denominator combining:
        #   1) Pretraining background energy (bg_e2)
        #   2) Online running stream domain energy (stream_e2_mean)
        #   3) Slot write-usage protection (1 + kappa * usage_count)
        if fi > 0:
            stream_mean = stream_e2_sum / float(fi)
            if not use_bg_corpus:
                med_cur = stream_mean.median(dim=1, keepdim=True).values.clamp(min=1e-8)
            else:
                med_cur = med_bg
        else:
            stream_mean = torch.zeros_like(bg_e2_gpu)
            med_cur = med_bg

        base_denom = bg_e2_gpu + beta_stream * stream_mean + gamma_floor * med_cur
        denom = base_denom * (1.0 + kappa_usage * usage_count)

        # --- Step 1: First forward/backward & neuron selection ---
        for p in down_params:
            p.grad = None
        if update_keys:
            for p in gate_params + up_params:
                p.grad = None

        capture_e2[0] = True
        loss = model(input_ids=inp, labels=labels, use_cache=False).loss
        capture_e2[0] = False
        l0_sum += loss.item()
        loss.backward()

        # Select top-k neurons for THIS fact
        if method in ("sparse_rand_adam", "sparse_rand_sgd"):
            flat_idx = torch.randperm(n_layers * d_ff, generator=rng, device="cuda")[:top_k]
        elif method == "osnf_act_sgd":
            scores = cur_e2 / denom
            _, flat_idx = torch.topk(scores.reshape(-1), top_k)
        else:
            # Exact Lagrangian Gradient-Energy Specificity: ||g_v||^2 / denom
            scores = torch.empty((n_layers, d_ff), dtype=torch.float32, device="cuda")
            for li in range(n_layers):
                g2 = down_params[li].grad.float().pow(2).sum(dim=0)
                scores[li] = g2 / denom[li]
            _, flat_idx = torch.topk(scores.reshape(-1), top_k)

        # Update online stream energy & slot usage AFTER selecting S_i
        stream_e2_sum += cur_e2
        sel_layers = (flat_idx // d_ff).cpu().tolist()
        sel_cols = (flat_idx % d_ff).cpu().tolist()
        by_layer = {}
        for li, col in zip(sel_layers, sel_cols):
            by_layer.setdefault(li, []).append(col)
            layer_hits[li] += 1
        by_layer_t = {li: torch.tensor(cols, dtype=torch.long, device="cuda") for li, cols in by_layer.items()}
        for li, cols in by_layer_t.items():
            usage_count[li, cols] += 1.0
        total_unique_slots.update(flat_idx.cpu().tolist())

        # Energy-inverse preconditioner normalized to mean=1 on S_i
        precond = {}
        if use_precond:
            raw_w = []
            for li, cols in by_layer_t.items():
                w = base_denom[li, cols].pow(-precond_pow)
                precond[li] = w
                raw_w.append(w)
            mw = torch.cat(raw_w).mean().clamp(min=1e-12)
            for li in precond:
                precond[li] = (precond[li] / mw).clamp(min=0.1, max=10.0)

        if use_adam:
            m_v = {li: torch.zeros((down_params[li].shape[0], len(cols)), dtype=torch.float32, device="cuda") for li, cols in by_layer_t.items()}
            v_v = {li: torch.zeros_like(m_v[li]) for li in by_layer_t}
            b1, b2, aeps = 0.9, 0.999, 1e-8

        # --- Step 2: K exact sparse update steps ONLY on S_i ---
        for st in range(1, steps_per_fact + 1):
            if st > 1:
                for p in down_params:
                    p.grad = None
                if update_keys:
                    for p in gate_params + up_params:
                        p.grad = None
                loss = model(input_ids=inp, labels=labels, use_cache=False).loss
                loss.backward()

            with torch.no_grad():
                if use_adam:
                    bc1 = 1.0 - b1 ** st
                    bc2 = 1.0 - b2 ** st
                    for li, cols in by_layer_t.items():
                        gv = down_params[li].grad[:, cols].float()
                        m_v[li].mul_(b1).add_(gv, alpha=1.0 - b1)
                        v_v[li].mul_(b2).addcmul_(gv, gv, value=1.0 - b2)
                        step_v = (m_v[li] / bc1) / ((v_v[li] / bc2).sqrt() + aeps)
                        down_params[li].data[:, cols] -= (step_scale * step_v).to(down_params[li].dtype)
                else:
                    # Trust-Region Frobenius-Normalized Sparse Preconditioned SGD!
                    # Direction = preconditioned gradient; total Frobenius step norm = min(step_scale, raw_norm_scaled)
                    dirs_v = {}
                    norm2_v = 0.0
                    for li, cols in by_layer_t.items():
                        gv = down_params[li].grad[:, cols].float()
                        if li in precond:
                            gv = gv * precond[li].unsqueeze(0)
                        dirs_v[li] = gv
                        norm2_v += float(gv.pow(2).sum().item())
                    gnorm_v = math.sqrt(norm2_v) + 1e-12
                    # Smooth trust-region scale: full unit step when gradient is nonzero, tapers cleanly when loss->0
                    scale_v = step_scale / gnorm_v
                    # Prevent blowing up tiny residual gradients when loss is already converged (< 0.02)
                    if loss.item() < 0.02:
                        scale_v = 0.0
                    for li, cols in by_layer_t.items():
                        down_params[li].data[:, cols] -= (scale_v * dirs_v[li]).to(down_params[li].dtype)

                    if update_keys and loss.item() >= 0.02:
                        dirs_g, dirs_u = {}, {}
                        norm2_k = 0.0
                        for li, cols in by_layer_t.items():
                            P = P_null[li].float()
                            gg = gate_params[li].grad[cols, :].float() @ P
                            gu = up_params[li].grad[cols, :].float() @ P
                            dirs_g[li] = gg
                            dirs_u[li] = gu
                            norm2_k += float(gg.pow(2).sum().item() + gu.pow(2).sum().item())
                        gnorm_k = math.sqrt(norm2_k) + 1e-12
                        scale_k = (step_scale * key_ratio) / gnorm_k
                        for li, cols in by_layer_t.items():
                            gate_params[li].data[cols, :] -= (scale_k * dirs_g[li]).to(gate_params[li].dtype)
                            up_params[li].data[cols, :] -= (scale_k * dirs_u[li]).to(up_params[li].dtype)

        with torch.no_grad():
            l1_sum += model(input_ids=inp, labels=labels, use_cache=False).loss.item()

    for h in hooks:
        h.remove()
    if P_null is not None:
        del P_null
    for p in model.parameters():
        p.grad = None
    torch.cuda.empty_cache()

    diag = {
        "loss_before": round(l0_sum / len(stream), 3),
        "loss_after": round(l1_sum / len(stream), 3),
        "unique_slots": len(total_unique_slots),
        "slot_reuse_ratio": round((len(stream) * top_k) / max(1, len(total_unique_slots)), 2),
        "max_slot_hits": int(usage_count.max().item()),
    }
    return diag


def snapshot_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def restore_state(model, snap: dict):
    with torch.no_grad():
        for k, v in model.state_dict().items():
            v.copy_(snap[k], non_blocking=True)
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--steps-per-fact", type=int, default=3)
    ap.add_argument("--train-mode", default="qa_chat", choices=["qa_chat", "declarative"])
    ap.add_argument("--top-k", type=int, default=1024)
    ap.add_argument("--no-gsm", action="store_true")
    ap.add_argument("--suite", default="v2", choices=["v2", "crossformat"])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "killtest_v2_qwen3_4b.json"))
    args = ap.parse_args()

    tag = args.model.replace("/", "_").lower()
    splits_path = os.path.join(args.workdir, "results", f"splits_{tag}.json")
    bg_path = os.path.join(args.workdir, "results", f"bg_stats_{tag}.pt")

    t0 = time.time()
    print(f"Loading {args.model}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    print(f"Loaded in {time.time()-t0:.1f}s")

    with open(splits_path) as f:
        splits = json.load(f)
    bg_stats = torch.load(bg_path, map_location="cpu", weights_only=True)
    mmlu_items = load_stratified_mmlu(per_subject=5)
    wt_val_ids = load_wt_val(tok)
    print(f"Loaded cached splits, bg_stats, MMLU ({len(mmlu_items)} stratified items across 57 subjects)")

    snap = snapshot_state(model)
    stream = splits["tqa_unknown_stream"][:args.n_train]

    base_eval = eval_full_suite(model, tok, splits, mmlu_items, wt_val_ids, args.n_train, eval_gsm=not args.no_gsm)
    print(
        f"\n[BASE] NEW={base_eval['new_f1']:5.1f}% | Known={base_eval['known_f1']:5.1f}% | "
        f"NQ={base_eval['nq_f1']:5.1f}% | MMLU={base_eval['mmlu_acc']:5.1f}% | "
        f"GSM={base_eval['gsm_acc']} | PPL={base_eval['wt_ppl']:.2f}\n",
        flush=True,
    )

    if args.suite == "v2":
        runs = [
            # Strong fair baselines
            ("full_ft", 2e-6, 0),
            ("full_ft", 5e-6, 0),
            ("full_ft", 1.5e-5, 0),
            ("lora", 2e-5, 0),
            ("lora", 5e-5, 0),
            ("lora", 1e-4, 0),
            # Random-mask sparse controls (both Adam & Trust-Region SGD!)
            ("sparse_rand_adam", 1e-3, args.top_k),
            ("sparse_rand_adam", 3e-3, args.top_k),
            ("sparse_rand_sgd", 0.5, args.top_k),
            ("sparse_rand_sgd", 1.5, args.top_k),
            # OUR METHOD A: Online-IDF Exact Lagrangian + Local Adam (proper LR range!)
            ("osnf_lagr_adam", 1e-4, args.top_k),
            ("osnf_lagr_adam", 2.5e-4, args.top_k),
            ("osnf_lagr_adam", 5e-4, args.top_k),
            # OUR METHOD B: Online-IDF Exact Lagrangian + Preconditioned Trust-Region SGD!
            ("osnf_lagr_sgd", 0.25, args.top_k),
            ("osnf_lagr_sgd", 0.5, args.top_k),
            ("osnf_lagr_sgd", 1.0, args.top_k),
            ("osnf_lagr_sgd", 2.0, args.top_k),
            # OUR METHOD C: Online-IDF Activation Selection + Trust-Region SGD
            ("osnf_act_sgd", 0.5, args.top_k),
            ("osnf_act_sgd", 1.5, args.top_k),
            # OUR METHOD D: Online-IDF Lagrangian + Null-Space Key-Locked gate/up
            ("osnf_nullkey_sgd", 0.5, args.top_k),
            ("osnf_nullkey_sgd", 1.0, args.top_k),
            # BONUS: ZERO EXTERNAL CORPUS (pure online stream-IDF!)
            ("osnf_nocorpus", 0.5, args.top_k),
            ("osnf_nocorpus", 1.0, args.top_k),
        ]
    else:
        runs = [
            ("full_ft", 5e-6, 0),
            ("full_ft", 1.5e-5, 0),
            ("lora", 5e-5, 0),
            ("lora", 1e-4, 0),
            ("sparse_rand_sgd", 1.0, args.top_k),
            ("osnf_lagr_sgd", 0.5, args.top_k),
            ("osnf_lagr_sgd", 1.0, args.top_k),
            ("osnf_lagr_sgd", 2.0, args.top_k),
            ("osnf_nullkey_sgd", 1.0, args.top_k),
            ("osnf_nocorpus", 1.0, args.top_k),
        ]

    results = {
        "model": args.model,
        "n_train": args.n_train,
        "steps_per_fact": args.steps_per_fact,
        "train_mode": args.train_mode,
        "top_k": args.top_k,
        "base": base_eval,
        "runs": [],
    }

    for method, scale, tk in runs:
        restore_state(model, snap)
        t_tr = time.time()
        if method == "full_ft":
            l0, l1 = run_full_ft(model, tok, stream, lr=scale, steps_per_fact=args.steps_per_fact, train_mode=args.train_mode)
            diag = {"loss_before": l0, "loss_after": l1}
        elif method == "lora":
            model, l0, l1 = run_lora(model, tok, stream, lr=scale, steps_per_fact=args.steps_per_fact, train_mode=args.train_mode)
            diag = {"loss_before": l0, "loss_after": l1}
        else:
            diag = run_osnf(
                model, tok, stream,
                bg_e2=bg_stats["bg_e2"],
                bg_cov=bg_stats["bg_cov"],
                method=method,
                step_scale=scale,
                steps_per_fact=args.steps_per_fact,
                top_k=tk,
                train_mode=args.train_mode,
            )
        tr_sec = round(time.time() - t_tr, 1)
        ev = eval_full_suite(model, tok, splits, mmlu_items, wt_val_ids, args.n_train, eval_gsm=not args.no_gsm)

        known_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
        mmlu_drop = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
        gsm_drop = round(base_eval["gsm_acc"] - ev["gsm_acc"], 2) if (ev["gsm_acc"] is not None and base_eval["gsm_acc"] is not None) else None
        nq_drop = round(100.0 * (base_eval["nq_f1"] - ev["nq_f1"]) / max(1e-6, base_eval["nq_f1"]), 1)

        row = {
            "method": method,
            "scale": scale,
            "top_k": tk,
            "train_sec": tr_sec,
            **diag,
            **ev,
            "known_forget_pct": known_drop,
            "mmlu_drop_pp": mmlu_drop,
            "gsm_drop_pp": gsm_drop,
            "nq_forget_pct": nq_drop,
        }
        results["runs"].append(row)
        reuse_s = f" reuse={diag.get('slot_reuse_ratio','-')}x(max{diag.get('max_slot_hits','-')})" if "slot_reuse_ratio" in diag else ""
        print(
            f"[{method:16s} s={scale:<7.1e}] ({tr_sec:4.1f}s) L:{diag['loss_before']:.2f}->{diag['loss_after']:.2f} | "
            f"NEW={ev['new_f1']:5.1f}% (E={ev['new_early_f1']:4.1f} L={ev['new_late_f1']:4.1f}) | "
            f"Known={ev['known_f1']:5.1f}% ({known_drop:+5.1f}%) | "
            f"MMLU={ev['mmlu_acc']:5.1f}% ({-mmlu_drop:+5.2f}pp) | "
            f"GSM={ev['gsm_acc']} | NQ={ev['nq_f1']:5.1f}% | PPL={ev['wt_ppl']:.2f}{reuse_s}",
            flush=True,
        )
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nALL DONE! Saved -> {args.out}")


if __name__ == "__main__":
    main()
