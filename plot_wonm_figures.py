#!/usr/bin/env python3
"""
Auto-Figure Generator for WONM (Write-Once Native Memory) Paper.
Reads archived JSON results in results/
and generates publication-ready PNG + PDF figures in figures/.
Automatically detects and plots 1,000-fact horizon and MoE scaling curves once available.
"""
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
OUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


def save_both(fig, stem: str):
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.png"), dpi=300)
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.pdf"))
    plt.close(fig)
    print(f"Saved {stem}.png/.pdf")


def fig1_pareto_100facts():
    v2_path = os.path.join(RES_DIR, "killtest_v2_qwen3_4b.json")
    v3_path = os.path.join(RES_DIR, "v3_wonm_act_qa_qwen_qwen3-4b.json")
    if not (os.path.exists(v2_path) and os.path.exists(v3_path)):
        print("Skipping fig1: missing v2/v3 JSONs")
        return

    v2 = json.load(open(v2_path))["runs"]
    v3 = json.load(open(v3_path))["runs"]

    # Collect Pareto points: (known_forget_pct, new_f1, label)
    full_ft = [(r["known_forget_pct"], r["new_f1"]) for r in v2 if r["method"] == "full_ft"]
    lora = [(r["known_forget_pct"], r["new_f1"]) for r in v2 if r["method"] == "lora"]
    rand_wo = [(r["known_forget_pct"], r["new_f1"]) for r in v3 if r["method"] == "sparse_rand_wo_sgd"]
    static_idf = [(r["known_forget_pct"], r["new_f1"]) for r in v3 if r["method"] == "wonm_static_sgd"]
    wonm = [(r["known_forget_pct"], r["new_f1"], r["top_k"], r["scale"]) for r in v3 if r["method"] == "wonm_act_sgd" and r["bg_q"] == 0.85]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))

    ax1.scatter([x[0] for x in full_ft], [x[1] for x in full_ft], color="#e03131", marker="X", s=85, label="Full Fine-Tuning (AdamW)")
    ax1.scatter([x[0] for x in lora], [x[1] for x in lora], color="#f08c00", marker="s", s=75, label="LoRA (r=16, all linear)")
    ax1.scatter([x[0] for x in rand_wo], [x[1] for x in rand_wo], color="#868e96", marker="^", s=75, label="Random Write-Once (Control)")
    ax1.scatter([x[0] for x in static_idf], [x[1] for x in static_idf], color="#7950f2", marker="D", s=75, label="Static WikiText-IDF (SMF-style)")
    ax1.scatter([x[0] for x in wonm], [x[1] for x in wonm], color="#2b8a3e", marker="*", s=140, zorder=6, label="WONM (Ours, stock Qwen3-4B)")

    # Highlight star operating point cleanly without overlapping Static-IDF diamonds at x=16.4
    best = max(wonm, key=lambda x: x[1])
    ax1.annotate(
        f"WONM (k={best[2]})\n{best[1]:.1f}% New | -{best[0]:.1f}% Known\n+0.01 WikiText PPL",
        xy=(best[0], best[1]), xytext=(27.0, 74.0),
        arrowprops=dict(arrowstyle="->", color="#2b8a3e", lw=1.4, connectionstyle="arc3,rad=0.14"),
        fontsize=8.4, fontweight="bold", color="#2b8a3e",
        bbox=dict(boxstyle="round,pad=0.32", fc="#ebfbee", ec="#2b8a3e", lw=0.85),
    )

    ax1.set_xlabel("Known TriviaQA Forgetting (% Drop, Lower is Better)", fontsize=9.8)
    ax1.set_ylabel("New Fact Recall F1 (%, Higher is Better)", fontsize=9.8)
    ax1.set_xlim(-2, 62)
    ax1.set_ylim(10, 102)
    ax1.set_title("Stability-Plasticity Pareto (Qwen3-4B, 0 Replay)", fontsize=11.0)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.95)

    # Panel B: Bar summary of best operating points + PPL drift
    names = ["Full-FT\n(best)", "LoRA r=16\n(best)", "Random\nWO", "Static-IDF\n(SMF-style)", "WONM\n(k=256)", "WONM\n(k=1024)"]
    new_vals = [46.71, 47.71, 56.67, 84.44, 81.58, 90.86]
    forget_vals = [10.1, 8.1, 38.0, 16.4, 4.2, 4.3]
    x = np.arange(len(names))
    b1 = ax2.bar(x - 0.19, new_vals, width=0.38, color="#1971c2", edgecolor="#222", lw=0.7, label="New Fact Recall F1 (%)")
    b2 = ax2.bar(x + 0.19, forget_vals, width=0.38, color="#e03131", alpha=0.82, edgecolor="#222", lw=0.7, label="Known Forgetting (% Drop)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.4)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 106)
    ax2.set_title("Best Operating Points & Causal Ablations (N=100)")
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1864ab")
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#c92a2a")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.tight_layout()
    save_both(fig, "fig1_wonm_pareto_100facts")


def fig2_crossformat():
    cf_path = os.path.join(RES_DIR, "v3_crossformat_qwen_qwen3-4b.json")
    mv_path = os.path.join(RES_DIR, "v4_multiview_decl_qwen_qwen3-4b.json")
    src_path = mv_path if os.path.exists(mv_path) else cf_path
    if not os.path.exists(src_path):
        print("Skipping fig2: missing crossformat JSON")
        return

    data = json.load(open(src_path))
    runs = data["runs"]
    # Pick best run per method
    best_by_m = {}
    for r in runs:
        m = r["method"]
        if m not in best_by_m or r["new_f1"] > best_by_m[m]["new_f1"]:
            best_by_m[m] = r

    order = [k for k in ["full_ft", "lora", "sparse_rand_wo_sgd", "sparse_rand_wo", "wonm_act_sgd", "wonm_act"] if k in best_by_m]
    pretty = {
        "full_ft": "Full-FT\n(best)",
        "lora": "LoRA r=16\n(best)",
        "sparse_rand_wo_sgd": "Random WO\n(control)",
        "sparse_rand_wo": "Random WO\n(control)",
        "wonm_act_sgd": "WONM\n(Ours)",
        "wonm_act": "WONM\n(Ours)",
    }
    labels = [pretty[k] for k in order]
    xfmt = [best_by_m[k]["new_f1"] for k in order]
    fgt = [max(0.0, best_by_m[k]["known_forget_pct"]) for k in order]
    ppl_d = [abs(best_by_m[k]["wt_ppl"] - data["base"]["wt_ppl"]) for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    x = np.arange(len(labels))
    cols = ["#e03131", "#f08c00", "#868e96", "#2b8a3e"][:len(labels)]

    b1 = ax1.bar(x, xfmt, width=0.52, color=cols, edgecolor="#222", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Unseen Chat QA Recall (F1 %)")
    ax1.set_ylim(0, max(xfmt) * 1.32)
    ax1.set_title("Cross-Format Transfer\n(Train Declarative -> Eval Unseen Chat QA)")
    for b, v in zip(b1, xfmt):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    b2 = ax2.bar(x - 0.18, fgt, width=0.36, color="#e03131", alpha=0.85, edgecolor="#222", lw=0.7, label="Known Forgetting (% Drop)")
    b3 = ax2.bar(x + 0.18, ppl_d, width=0.36, color="#7950f2", alpha=0.85, edgecolor="#222", lw=0.7, label="|WikiText PPL Drift|")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Degradation (Lower is Better)")
    ax2.set_ylim(0, max(max(fgt), max(ppl_d)) * 1.28)
    ax2.set_title("Collateral Damage During Cross-Format Training")
    for b, v in zip(b2, fgt):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, color="#c92a2a", fontweight="bold")
    for b, v in zip(b3, ppl_d):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"+{v:.2f}", ha="center", va="bottom", fontsize=8, color="#5f3dc4", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.tight_layout()
    save_both(fig, "fig2_wonm_crossformat")


def fig3_horizon1000():
    matches = sorted(glob.glob(os.path.join(RES_DIR, "v4_horizon1000_*.json")))
    if not matches:
        print("Skipping fig3_horizon1000 (no v4_horizon1000 JSON found)")
        return
    data = json.load(open(matches[0]))
    v5_matches = sorted(glob.glob(os.path.join(RES_DIR, "v5_capacity_law_1000_*.json")))
    v5 = json.load(open(v5_matches[0])) if v5_matches else None
    v6_matches = sorted(glob.glob(os.path.join(RES_DIR, "v6_horizon_fix_*.json")))
    v6 = json.load(open(v6_matches[0])) if v6_matches else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9))
    v4_keep = {
        "full_ft":        ("#e03131", "X", ":",  "Full-FT (5e-6)"),
        "lora":           ("#f08c00", "s", "--", "LoRA r=16 (2e-5)"),
        "static_idf":     ("#868e96", "D", "-.", "Static-IDF (c=999)"),
        "sparse_rand_wo": ("#adb5bd", "^", ":",  "Random WO (c=1)"),
        "wonm_c1":        ("#e64980", "o", "--", "WONM k=256, c=1 (86% fill cliff)"),
    }
    for traj in data.get("trajectories", []):
        pts = traj.get("points", [])
        if not pts:
            continue
        m = traj["method"]
        if m not in v4_keep:
            continue
        # Keep only best LoRA (2e-5) and primary WONM k=256 cliff (s=0.25) to prevent duplicate labels
        if m == "lora" and traj.get("scale", 0) >= 4e-5:
            continue
        if m == "wonm_c1" and traj.get("scale", 0) > 0.30:
            continue
        col, mk, ls, lbl = v4_keep[m]
        xs = [p["n_seen"] for p in pts]
        ax1.plot(xs, [p["new_f1"] for p in pts], marker=mk, linestyle=ls, color=col, lw=1.7, ms=5.0, alpha=0.88, label=lbl)
        ax2.plot(xs, [p["known_f1"] for p in pts], marker=mk, linestyle=ls, color=col, lw=1.7, ms=5.0, alpha=0.88, label=lbl)

    if v5:
        v5_styles = {
            "wonm_k64_c1_s025":  ("#0b7285", "v", "-", "WONM k=64, c=1 (21.5% fill: -4.0% Known)"),
            "wonm_k128_c1_s025": ("#2b8a3e", "o", "-", "WONM k=128, c=1 (43% fill: 80.9% NEW)"),
            "wonm_k256_c4_s025": ("#1971c2", "*", "-", "WONM k=256, c=4 (21.5% cap: 83.1% NEW)"),
        }
        for traj in v5.get("trajectories", []):
            name = traj["name"]
            if name not in v5_styles:
                continue
            pts = traj.get("points", [])
            if not pts:
                continue
            col, mk, ls, lbl = v5_styles[name]
            xs = [p["n_seen"] for p in pts]
            ax1.plot(xs, [p["new_f1"] for p in pts], marker=mk, linestyle=ls, color=col, lw=2.4, ms=6.2, label=lbl)
            ax2.plot(xs, [p["known_f1"] for p in pts], marker=mk, linestyle=ls, color=col, lw=2.4, ms=6.2, label=lbl)

    if v6:
        v6_styles = {
            "softdecay_perlayer_k256": ("#7950f2", "P", "-",  "WONM k=256 Soft-Rollover (alpha=10)"),
            "clipped_global_k256_c1":  ("#5c940d", "d", "-.", "WONM k=256 Clipped+RMS (92.3% @ 250)"),
        }
        for traj in v6.get("trajectories", []):
            name = traj.get("config", {}).get("name", "")
            if name not in v6_styles:
                continue
            pts = traj.get("points", [])
            if not pts:
                continue
            col, mk, ls, lbl = v6_styles[name]
            xs = [p["n_seen"] for p in pts]
            ax1.plot(xs, [p["new_f1"] for p in pts], marker=mk, linestyle=ls, color=col, lw=2.0, ms=5.5, alpha=0.92, label=lbl)
            ax2.plot(xs, [p["known_f1"] for p in pts], marker=mk, linestyle=ls, color=col, lw=2.0, ms=5.5, alpha=0.92, label=lbl)

    ax1.set_xlabel("Sequential Unknown Facts Streamed (Zero Replay)")
    ax1.set_ylabel("Cumulative New Fact Recall (F1 %)")
    ax1.set_title("1,000-Fact Horizon: Plasticity & Capacity Law")
    ax1.set_ylim(-2, 100)
    ax1.set_xticks([100, 250, 500, 750, 1000])

    ax2.set_xlabel("Sequential Unknown Facts Streamed (Zero Replay)")
    ax2.set_ylabel("Held-Out Known TriviaQA Retention (F1 %)")
    ax2.set_title("1,000-Fact Horizon: Stability (Known Retention)")
    ax2.set_ylim(0, 103)
    ax2.set_xticks([100, 250, 500, 750, 1000])
    ax2.axhline(data["base"]["known_f1"], color="#222", linestyle=":", lw=1.0, alpha=0.6)
    ax2.text(110, data["base"]["known_f1"] + 0.8, f"Base Known ({data['base']['known_f1']:.1f}%)", fontsize=7.5, color="#444")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.6, frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.16, 1, 1], w_pad=2.0)
    save_both(fig, "fig3_wonm_horizon1000")


def fig4_moe_scaling():
    matches = sorted(glob.glob(os.path.join(RES_DIR, "wonm_moe_*.json")))
    if not matches:
        print("Skipping fig4_moe_scaling (no wonm_moe JSON found)")
        return
    for mp in matches:
        data = json.load(open(mp))
        tag = os.path.basename(mp).replace("wonm_moe_", "").replace(".json", "")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.1))
        for traj in data.get("trajectories", []):
            pts = traj.get("points", [])
            if not pts:
                continue
            xs = [p["n_seen"] for p in pts]
            lbl = f"{traj['method']} (s={traj['scale']})"
            ax1.plot(xs, [p["new_f1"] for p in pts], "o-", lw=2.0, label=lbl)
            ax2.plot(xs, [p["known_f1"] for p in pts], "o-", lw=2.0, label=lbl)
        ax1.set_title(f"{data['model']} ({data['total_slots']/1e6:.2f}M Native Slots): Plasticity")
        ax2.set_title(f"{data['model']}: Stability (Known Retention)")
        ax1.set_xlabel("Sequential Facts"); ax1.set_ylabel("New F1 (%)"); ax1.legend(fontsize=7.8)
        ax2.set_xlabel("Sequential Facts"); ax2.set_ylabel("Known F1 (%)"); ax2.legend(fontsize=7.8)
        fig.tight_layout()
        save_both(fig, f"fig4_wonm_moe_{tag}")


def fig5_doc_and_twohop():
    target_17b = os.path.join(RES_DIR, "doc_breakthrough_qwen_qwen3-1.7b_n80.json")
    if not os.path.isfile(target_17b):
        print("Skipping fig5_doc_and_twohop (no 1.7B doc_breakthrough JSON yet)")
        return
    data = json.load(open(target_17b))
    p1 = {r["name"]: r for r in data.get("part1_doc_to_qa", [])}
    p2 = {r["name"]: r for r in data.get("part2_twohop", [])}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    # Panel A: Document-to-QA (N=80 raw documents)
    p1_order = [
        ("lora_rawdoc_bsz1_2e-5", "Raw-Doc\nLoRA"),
        ("sg_wonm_rawdoc_all", "SG-WONM\n(No Gen)"),
        ("seal_lora_mb8_1e-4", "SEAL-LoRA\n(MB=8)"),
        ("sc_wonm_global", "SC-WONM\nGlobal"),
        ("sc_wonm_perlayer_all", "SC-WONM\nPer-Layer"),
    ]
    p1_order = [(k, lbl) for k, lbl in p1_order if k in p1]
    x1 = np.arange(len(p1_order))
    w = 0.36
    u_vals = [p1[k]["unseen_q_f1"] for k, _ in p1_order]
    pa_vals = [p1[k]["para_q_f1"] for k, _ in p1_order]
    kls = [p1[k]["wt_kl"] for k, _ in p1_order]

    b1 = ax1.bar(x1 - w / 2, u_vals, w, color="#1971c2", edgecolor="#222", lw=0.8, label="Unseen Q F1 (%)")
    b2 = ax1.bar(x1 + w / 2, pa_vals, w, color="#2b8a3e", edgecolor="#222", lw=0.8, label="Paraphrase Q F1 (%)")
    for idx_i, (bu, bp, kl) in enumerate(zip(b1, b2, kls)):
        ax1.text(bu.get_x() + bu.get_width() / 2, bu.get_height() + 1.0, f"{bu.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1864ab")
        ax1.text(bp.get_x() + bp.get_width() / 2, bp.get_height() + 1.0, f"{bp.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#2b8a3e")
        top_y = max(bu.get_height(), bp.get_height()) + 6.2
        ax1.text(x1[idx_i], top_y, f"KL={kl:.3f}", ha="center", va="bottom", fontsize=6.9,
                 color="#c92a2a" if kl > 0.1 else "#495057", style="italic")

    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in p1_order], fontsize=8.3)
    ax1.set_ylim(0, 72)
    ax1.set_ylabel("Held-Out QA Recall (F1 %)")
    ax1.set_title(f"Raw Document -> Unseen QA (N={data.get('n_doc', 80)}, {data['model']})\nSC-WONM: 3.1x SEAL-LoRA at 20x Lower KL Drift", fontsize=9.8)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    # Panel B: Latent 2-Hop Composition (N=30)
    p2_order = [
        ("lora_2hop_mb8_1e-4", "LoRA\n(MB=8)"),
        ("wonm_2hop_mid_25_75", "WONM\nMid-Only"),
        ("wonm_2hop_global_late", "WONM\nGlobal-Late"),
        ("wonm_2hop_perlayer_all", "WONM\nPer-Layer All"),
    ]
    p2_order = [(k, lbl) for k, lbl in p2_order if k in p2]
    x2 = np.arange(len(p2_order))
    w2 = 0.25
    h1_vals = [p2[k]["hop1_para_acc"] for k, _ in p2_order]
    h2d_vals = [p2[k]["hop2_direct_acc"] for k, _ in p2_order]
    h2c_vals = [p2[k]["hop2_cot_acc"] for k, _ in p2_order]

    r1 = ax2.bar(x2 - w2, h1_vals, w2, color="#868e96", edgecolor="#222", lw=0.8, label="Hop-1 Paraphrase (%)")
    r2 = ax2.bar(x2,      h2d_vals, w2, color="#f08c00", edgecolor="#222", lw=0.8, label="2-Hop Direct A->C (%)")
    r3 = ax2.bar(x2 + w2, h2c_vals, w2, color="#2b8a3e", edgecolor="#222", lw=0.8, label="2-Hop CoT A->B->C (%)")
    for bars, col in [(r1, "#495057"), (r2, "#d9480f"), (r3, "#2b8a3e")]:
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}%",
                     ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in p2_order], fontsize=8.3)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Exact Match Accuracy (%)")
    ax2.set_title(f"Latent 2-Hop Composition (N={data.get('n_2hop', 30)}, Novel A->B + Known B->C)\nPer-Layer Depth: 2.2x Direct & 1.7x CoT 2-Hop vs Late-Only", fontsize=9.8)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.95)

    fig.tight_layout(w_pad=2.5)
    save_both(fig, "fig5_wonm_doc_and_twohop")


def fig6_3scale_doc_twohop():
    files = [
        ("0.5B\nQwen2.5",      os.path.join(RES_DIR, "doc_breakthrough_qwen_qwen2.5-0.5b-instruct_n80.json")),
        ("1.7B\nSmolLM2\n(Llama)", os.path.join(RES_DIR, "doc_breakthrough_huggingfacetb_smollm2-1.7b-instruct_n80.json")),
        ("1.7B\nQwen3",        os.path.join(RES_DIR, "doc_breakthrough_qwen_qwen3-1.7b_n80.json")),
        ("4B\nQwen3",          os.path.join(RES_DIR, "doc_breakthrough_qwen_qwen3-4b_n80.json")),
    ]
    avail = [(lbl, json.load(open(p))) for lbl, p in files if os.path.isfile(p)]
    if len(avail) < 2:
        print("Skipping fig6_3scale_doc_twohop (need >=2 scales)")
        return

    scales = [lbl for lbl, _ in avail]
    x = np.arange(len(scales))

    sc_unseen, seal_unseen, sg_unseen = [], [], []
    sc_kl, seal_kl = [], []
    h2_best_wonm, h2_perlayer, h2_lora = [], [], []

    for _, d in avail:
        p1 = {r["name"]: r for r in d.get("part1_doc_to_qa", [])}
        p2 = {r["name"]: r for r in d.get("part2_twohop", [])}

        # Best SC-WONM unseen Q
        sc_cands = [r for k, r in p1.items() if k.startswith("sc_wonm")]
        best_sc = max(sc_cands, key=lambda r: r["unseen_q_f1"])
        # Best SEAL-LoRA unseen Q
        seal_cands = [r for k, r in p1.items() if k.startswith("seal_lora")]
        best_seal = max(seal_cands, key=lambda r: r["unseen_q_f1"])
        # SG-WONM
        sg = p1.get("sg_wonm_rawdoc_all", p1.get("wonm_rawdoc_global"))

        sc_unseen.append(best_sc["unseen_q_f1"])
        seal_unseen.append(best_seal["unseen_q_f1"])
        sg_unseen.append(sg["unseen_q_f1"])
        sc_kl.append(best_sc["wt_kl"])
        seal_kl.append(best_seal["wt_kl"])

        # 2-hop Direct
        w2_cands = [r for k, r in p2.items() if k.startswith("wonm_2hop")]
        l2_cands = [r for k, r in p2.items() if k.startswith("lora_2hop")]
        pl_cands = [r for k, r in p2.items() if "perlayer" in k]
        h2_best_wonm.append(max(r["hop2_direct_acc"] for r in w2_cands))
        h2_perlayer.append(max(r["hop2_direct_acc"] for r in pl_cands))
        h2_lora.append(max(r["hop2_direct_acc"] for r in l2_cands))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))
    w = 0.24
    sep = 0.27
    b1 = ax1.bar(x - sep, seal_unseen, w, color="#f08c00", edgecolor="#222", lw=0.8, label="Best SEAL-LoRA")
    b2 = ax1.bar(x,       sg_unseen,   w, color="#1971c2", edgecolor="#222", lw=0.8, label="SG-WONM (Raw Prose, No Gen)")
    b3 = ax1.bar(x + sep, sc_unseen,   w, color="#2b8a3e", edgecolor="#222", lw=0.8, label="SC-WONM (Shared Slot Bundle)")

    for i in range(len(scales)):
        ax1.text(b1[i].get_x() + w / 2, seal_unseen[i] + 1.0, f"{seal_unseen[i]:.1f}%\nKL={seal_kl[i]:.2f}",
                 ha="center", va="bottom", fontsize=7.6, color="#b85d00", fontweight="bold")
        ax1.text(b2[i].get_x() + w / 2, sg_unseen[i] + 1.0, f"{sg_unseen[i]:.1f}%",
                 ha="center", va="bottom", fontsize=7.6, color="#1864ab", fontweight="bold")
        ax1.text(b3[i].get_x() + w / 2, sc_unseen[i] + 1.0, f"{sc_unseen[i]:.1f}%\nKL={sc_kl[i]:.3f}",
                 ha="center", va="bottom", fontsize=7.6, color="#2b8a3e", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(scales, fontsize=8.8)
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("Unseen Document -> QA F1 (%)")
    ax1.set_title("Raw Document -> Unseen QA Across 4 Models / 2 Families (N=80)\nSC-WONM Beats SEAL-LoRA Everywhere at 5.5x-41x Lower KL", fontsize=9.5)
    ax1.legend(loc="upper left", fontsize=7.8, framealpha=0.95)

    w2 = 0.24
    sep2 = 0.27
    r1 = ax2.bar(x - sep2, h2_lora,      w2, color="#e03131", edgecolor="#222", lw=0.8, label="Best LoRA (KL up to 0.85)")
    r2 = ax2.bar(x,        h2_perlayer,  w2, color="#1971c2", edgecolor="#222", lw=0.8, label="WONM Per-Layer All")
    r3 = ax2.bar(x + sep2, h2_best_wonm, w2, color="#2b8a3e", edgecolor="#222", lw=0.8, label="Best WONM Depth Policy")

    for bars, col in [(r1, "#c92a2a"), (r2, "#1864ab"), (r3, "#2b8a3e")]:
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}%" if h > 0 else "0%",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax2.set_xticks(x)
    ax2.set_xticklabels(scales, fontsize=8.8)
    ax2.set_ylim(0, 72)
    ax2.set_ylabel("2-Hop Direct Accuracy A -> C (%)")
    ax2.set_title("Latent 2-Hop Composition Across 4 Models / 2 Families\nWONM Scales to 60.0% at 20x-356x Lower KL than Mini-Batch LoRA", fontsize=9.5)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.95)

    fig.tight_layout(w_pad=2.4)
    save_both(fig, "fig6_wonm_3scale_doc_twohop")


def fig7_redteam_audit():
    matches = sorted(glob.glob(os.path.join(RES_DIR, "redteam_audit_*.json")))
    if not matches:
        print("Skipping fig7_redteam_audit (no redteam_audit JSON yet)")
        return
    data = json.load(open(matches[-1]))
    qa = {r["name"]: r for r in data["modes"].get("qa_paraphrase", [])}
    dq = {r["name"]: r for r in data["modes"].get("doc_to_qa", [])}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Panel A: Zero-Overlap Paraphrase QA Pareto (Known Forgetting vs Paraphrase F1)
    qa_pick = [
        ("lora_bsz1_2e-5",      "LoRA bsz=1",        "#f08c00", "s", 65),
        ("lora_mb8_1.5e-4",     "LoRA MB=8",         "#d9480f", "s", 80),
        ("lora_l2sp_mb8_1e-4",  "L2-SP LoRA",        "#e67700", "D", 70),
        ("lit_rand_coord_3e-4", "LiT (3e-4)",        "#868e96", "^", 70),
        ("lit_rand_coord_1e-3", "LiT (1e-3)",        "#495057", "^", 75),
        ("dense_null_mid_0.3",  "Dense Null-Space",  "#ae3ec9", "X", 85),
        ("wonm_global_full",    "WONM Global",       "#2b8a3e", "o", 110),
        ("wonm_global_prompt",  "WONM Prompt",       "#0b7285", "P", 105),
        ("wonm_perlayer_full",  "WONM Per-Layer",    "#1971c2", "*", 155),
    ]
    offsets_a = {
        "lora_bsz1_2e-5":      (7, -8),
        "lora_mb8_1.5e-4":     (-56, 8),
        "lora_l2sp_mb8_1e-4":  (7, -4),
        "lit_rand_coord_3e-4": (7, -4),
        "lit_rand_coord_1e-3": (-42, 10),
        "dense_null_mid_0.3":  (-74, -14),
        "wonm_global_full":    (-6, -28),
        "wonm_global_prompt":  (-4, 18),
        "wonm_perlayer_full":  (14, -6),
    }
    for k, lbl, col, mk, sz in qa_pick:
        if k not in qa:
            continue
        r = qa[k]
        x_val = r["known_forget_pct"]
        y_val = r["paraphrase_f1"]
        ax1.scatter(x_val, y_val, c=col, marker=mk, s=sz, edgecolors="#111", linewidths=0.8, zorder=5)
        dx, dy = offsets_a.get(k, (6, 4))
        fw = "bold" if k.startswith("wonm") else "normal"
        ap = dict(arrowstyle="-", color=col, lw=0.7, alpha=0.65) if k.startswith("wonm") else None
        ax1.annotate(f"{lbl}\n({y_val:.1f}%, -{x_val:.1f}%)", (x_val, y_val),
                     xytext=(dx, dy), textcoords="offset points", fontsize=6.9, fontweight=fw, color=col, arrowprops=ap)

    ax1.set_xlabel("Known TriviaQA Relative Forgetting (%)  [Lower is Better]")
    ax1.set_ylabel("Zero-Overlap Paraphrase Recall (F1 %)")
    ax1.set_xlim(0, 39)
    ax1.set_ylim(24, 74)
    ax1.set_title("Red-Team Audit: Zero-Overlap Paraphrase QA (N=100)\nWONM Dominates Mini-Batch LoRA, L2-SP, LiT & Null-Space", fontsize=9.4)

    # Panel B: Raw Wikipedia Document -> Unseen QA (Paraphrase F1 + Known Forgetting)
    dq_order = [
        ("lora_mb8_1.5e-4",     "LoRA\nMB=8"),
        ("lora_l2sp_mb8_1e-4",  "L2-SP\nLoRA"),
        ("lit_rand_coord_1e-3", "LiT\nRand"),
        ("dense_null_mid_0.6",  "Dense\nNull"),
        ("wonm_global_full",    "WONM\nGlobal"),
        ("wonm_perlayer_full",  "WONM\nPer-Layer"),
        ("wonm_global_prompt",  "WONM\nPrompt"),
    ]
    dq_order = [(k, lbl) for k, lbl in dq_order if k in dq]
    x2 = np.arange(len(dq_order))
    w = 0.34
    sep = 0.20
    ex_v = [dq[k]["exact_new_f1"] for k, _ in dq_order]
    pa_v = [dq[k]["paraphrase_f1"] for k, _ in dq_order]
    fg_v = [dq[k]["known_forget_pct"] for k, _ in dq_order]

    b1 = ax2.bar(x2 - sep, ex_v, w, color="#1971c2", edgecolor="#222", lw=0.8, label="Unseen Exact Q F1 (%)")
    b2 = ax2.bar(x2 + sep, pa_v, w, color="#2b8a3e", edgecolor="#222", lw=0.8, label="Unseen Paraphrase Q F1 (%)")
    for i, (be, bp, fg) in enumerate(zip(b1, b2, fg_v)):
        he, hp = be.get_height(), bp.get_height()
        # Stagger slightly when paired bars are nearly equal in height so labels never touch
        ye = he + 0.45
        yp = hp + (1.45 if abs(he - hp) < 1.3 and hp >= he else 0.45)
        ax2.text(be.get_x() + w / 2 - 0.03, ye, f"{he:.1f}",
                 ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1864ab")
        ax2.text(bp.get_x() + w / 2 + 0.03, yp, f"{hp:.1f}",
                 ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#2b8a3e")
        top_y = max(ye, yp) + 1.9
        ax2.text(x2[i], top_y, f"-{fg:.1f}%", ha="center", va="bottom", fontsize=7.1,
                 color="#c92a2a" if fg > 10 else "#2b8a3e", fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in dq_order], fontsize=8.0)
    ax2.set_ylim(0, 25)
    ax2.set_ylabel("Held-Out Chat QA Recall (F1 %)")
    ax2.set_title("Red-Team Audit: Raw Wikipedia Passages -> Unseen QA (N=100)\nTop Labels = Known Forgetting (WONM: -0.8% to -2.9% vs -18% to -29%)", fontsize=9.0)
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.95)

    fig.tight_layout(w_pad=2.2)
    save_both(fig, "fig7_wonm_redteam_audit")


def fig8_code_skill():
    p_qwen = os.path.join(RES_DIR, "code_skill_v2_qwen_qwen3-4b.json")
    p_smol = os.path.join(RES_DIR, "code_skill_v2_huggingfacetb_smollm2-1.7b-instruct.json")
    if not (os.path.exists(p_qwen) and os.path.exists(p_smol)):
        print("Skipping fig8_code_skill (waiting for both 2-family code_skill_v2 JSONs)")
        return

    dq = json.load(open(p_qwen))
    ds = json.load(open(p_smol))
    rq = {r["name"]: r for r in dq["runs"]}
    rs = {r["name"]: r for r in ds["runs"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Left Panel: Unseen Executable SDK Pass (Task B) & Early-12 Across 2 Families
    models = ["Qwen3-4B\n(Qwen Family)", "SmolLM2-1.7B\n(Llama Family)"]
    x = np.arange(len(models))
    w = 0.175
    sep = 0.20

    best_lora_q = max((r for r in dq["runs"] if r["kind"] == "lora"), key=lambda r: r["sdk_unseen_pct"])
    best_lora_s = max((r for r in ds["runs"] if r["kind"] == "lora"), key=lambda r: r["sdk_unseen_pct"])

    base_u = [dq["base"]["sdk_unseen_pct"], ds["base"]["sdk_unseen_pct"]]
    base_e = [dq["base"]["sdk_unseen_e12_pct"], ds["base"]["sdk_unseen_e12_pct"]]
    lora_u = [best_lora_q["sdk_unseen_pct"], best_lora_s["sdk_unseen_pct"]]
    lora_e = [best_lora_q["sdk_unseen_e12_pct"], best_lora_s["sdk_unseen_e12_pct"]]
    rand_u = [rq["rand_wo_k1024"]["sdk_unseen_pct"], rs["rand_wo_k1024"]["sdk_unseen_pct"]]
    rand_e = [rq["rand_wo_k1024"]["sdk_unseen_e12_pct"], rs["rand_wo_k1024"]["sdk_unseen_e12_pct"]]
    wonm_u = [rq["wonm_global_s050"]["sdk_unseen_pct"], rs["wonm_global_s050"]["sdk_unseen_pct"]]
    wonm_e = [rq["wonm_global_s050"]["sdk_unseen_e12_pct"], rs["wonm_global_s050"]["sdk_unseen_e12_pct"]]

    b1 = ax1.bar(x - 1.5 * sep, base_u, w, color="#868e96", edgecolor="#222", lw=0.8, label="Base Model")
    b2 = ax1.bar(x - 0.5 * sep, lora_u, w, color="#e03131", edgecolor="#222", lw=0.8, label="Best LoRA (All 4 Early-12 = 0%)")
    b3 = ax1.bar(x + 0.5 * sep, rand_u, w, color="#9c36b5", edgecolor="#222", lw=0.8, label="Random Write-Once (k=1024)")
    b4 = ax1.bar(x + 1.5 * sep, wonm_u, w, color="#2b8a3e", edgecolor="#222", lw=0.8, label="WONM Global (s=0.50, k=1024)")

    series = [
        (b1, base_u, base_e, "#495057"),
        (b2, lora_u, lora_e, "#c92a2a"),
        (b3, rand_u, rand_e, "#862e9c"),
        (b4, wonm_u, wonm_e, "#2b8a3e"),
    ]
    for bars, u_vals, e_vals, col in series:
        for bar, u, e in zip(bars, u_vals, e_vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                u + 1.3,
                f"{u:.1f}%\nE12:{e:.0f}%",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.2)
    ax1.set_ylim(0, 88)
    ax1.set_ylabel("Unseen Executable SDK Pass Rate (%)")
    ax1.set_title("Zero-Leakage Executable Python SDKs (N=24)\nWONM Hits 62.5% Unseen on Both Families (LoRA E12 = 0%)", fontsize=9.4)
    ax1.legend(loc="upper center", ncol=2, fontsize=7.2, framealpha=0.95)

    # Right Panel: HumanEval-40 Known Retention (%) vs Exact WikiText KL (log scale)
    pts = [
        # (kl, ret, unseen, label, color, marker, size, (dx, dy), ha)
        (rq["wonm_global_s035"]["wt_kl"], rq["wonm_global_s035"]["humaneval_known_ret_pct"],
         rq["wonm_global_s035"]["sdk_unseen_pct"], "Qwen3-4B WONM s=0.35\n(54.2% Unseen, 100% Ret)", "#2b8a3e", "o", 125, (14, 8), "left"),
        (rs["wonm_global_s050"]["wt_kl"], rs["wonm_global_s050"]["humaneval_known_ret_pct"],
         rs["wonm_global_s050"]["sdk_unseen_pct"], "SmolLM2 WONM s=0.50\n(62.5% Unseen, 91.3% Ret)", "#1971c2", "D", 115, (16, 12), "left"),
        (rs["wonm_perlayer_p_s035"]["wt_kl"], rs["wonm_perlayer_p_s035"]["humaneval_known_ret_pct"],
         rs["wonm_perlayer_p_s035"]["sdk_unseen_pct"], "SmolLM2 WONM Per-Layer\n(95.8% SeenEx, 87.0% Ret)", "#1098ad", "D", 95, (28, -14), "left"),
        (rq["wonm_global_s050"]["wt_kl"], rq["wonm_global_s050"]["humaneval_known_ret_pct"],
         rq["wonm_global_s050"]["sdk_unseen_pct"], "Qwen3-4B WONM s=0.50\n(62.5% Unseen, 90.3% Ret)", "#087f5b", "o", 130, (2, -56), "left"),
        (rq["rand_wo_k1024"]["wt_kl"], rq["rand_wo_k1024"]["humaneval_known_ret_pct"],
         rq["rand_wo_k1024"]["sdk_unseen_pct"], "Qwen3-4B Rand-WO\n(0% Unseen, 51.6% Ret)", "#9c36b5", "X", 105, (14, 4), "left"),
        (rq["lora_bsz1_5e-5"]["wt_kl"], rq["lora_bsz1_5e-5"]["humaneval_known_ret_pct"],
         rq["lora_bsz1_5e-5"]["sdk_unseen_pct"], "Qwen3-4B LoRA 5e-5\n(16.7% Unseen)", "#f08c00", "s", 85, (-10, 8), "right"),
        (rq["lora_bsz1_1e-4"]["wt_kl"], rq["lora_bsz1_1e-4"]["humaneval_known_ret_pct"],
         rq["lora_bsz1_1e-4"]["sdk_unseen_pct"], "Qwen3-4B Best LoRA\n(20.8% Unseen, 71% Ret)", "#e03131", "s", 100, (-10, -22), "right"),
        (rq["lora_mb4_2e-4"]["wt_kl"], rq["lora_mb4_2e-4"]["humaneval_known_ret_pct"],
         rq["lora_mb4_2e-4"]["sdk_unseen_pct"], "Qwen3-4B LoRA mb4\n(16.7% Unseen)", "#a61e4d", "s", 90, (-10, 6), "right"),
        (rs["lora_mb4_2e-4"]["wt_kl"], rs["lora_mb4_2e-4"]["humaneval_known_ret_pct"],
         rs["lora_mb4_2e-4"]["sdk_unseen_pct"], "SmolLM2 Best LoRA\n(12.5% Unseen, 56.5% Ret)", "#c92a2a", "v", 105, (10, -6), "left"),
    ]

    for kl, ret, _, lbl, col, mk, sz, (dx, dy), ha in pts:
        ax2.scatter(kl, ret, c=col, marker=mk, s=sz, edgecolors="#111", linewidths=0.85, zorder=5)
        fw = "bold" if "WONM" in lbl else "normal"
        ap = dict(arrowstyle="-", color=col, lw=0.75, alpha=0.7)
        ax2.annotate(
            lbl, (kl, ret), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.7, fontweight=fw, color=col, ha=ha, va="center", arrowprops=ap,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.0009, 0.55)
    ax2.set_ylim(44, 110)
    ax2.axhline(100.0, color="#2b8a3e", ls="--", lw=0.8, alpha=0.45)
    ax2.set_xlabel("Exact Full-Vocabulary WikiText KL (log scale)  [Lower is Better]")
    ax2.set_ylabel("HumanEval-40 Known Retention (%)  [Higher is Better]")
    ax2.set_title("General Coding Retention vs Exact Distributional Drift\nWONM Cuts KL 17x-155x While Holding 90%-100% HumanEval", fontsize=9.2)

    fig.tight_layout(w_pad=2.2)
    save_both(fig, "fig8_wonm_code_skill")


def fig9_moe_30b():
    p_moe = os.path.join(RES_DIR, "wonm_moe_v2_qwen_qwen3-30b-a3b-instruct-2507_n1000.json")
    if not os.path.exists(p_moe):
        print("Skipping fig9_moe_30b (waiting for Qwen3-30B-A3B JSON)")
        return

    data = json.load(open(p_moe))
    by_m = {t["method"]: t["points"] for t in data.get("trajectories", [])}
    req = ["wonm_moe", "lora_bsz8", "static_idf", "sparse_rand_wo"]
    if not all(k in by_m and by_m[k] for k in req):
        print("Skipping fig9_moe_30b (incomplete trajectories)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9))

    # Left Panel: 1,000-Fact Horizon Trajectories on 30B 128-Expert MoE
    pw = by_m["wonm_moe"]
    pl = by_m["lora_bsz8"]
    ps = by_m["static_idf"]
    pr = by_m["sparse_rand_wo"]

    ax1.plot([p["n_seen"] for p in pw], [p["new_f1"] for p in pw], "o-", color="#2b8a3e", lw=2.5, ms=7, label="WONM-MoE NEW F1 (k=256, c=1)")
    ax1.plot([p["n_seen"] for p in pw], [p["early_f1"] for p in pw], "^--", color="#087f5b", lw=1.7, ms=6, alpha=0.85, label="WONM-MoE Early-100")
    ax1.plot([p["n_seen"] for p in pl], [p["new_f1"] for p in pl], "s-", color="#e03131", lw=2.2, ms=6.5, label="LoRA mb=8 NEW F1 (attn Q/K/V/O)")
    ax1.plot([p["n_seen"] for p in pl], [p["early_f1"] for p in pl], "v--", color="#c92a2a", lw=1.5, ms=5.5, alpha=0.8, label="LoRA mb=8 Early-100")
    ax1.plot([p["n_seen"] for p in ps], [p["new_f1"] for p in ps], "D-", color="#f08c00", lw=2.0, ms=6, label="Static-IDF NEW F1 (unlocked, c=999)")
    ax1.plot([p["n_seen"] for p in pr], [p["new_f1"] for p in pr], "X-", color="#9c36b5", lw=2.0, ms=6.5, label="Sparse Rand-WO NEW F1 (c=1)")

    # Crisp right-side endpoint labels at t=1,000
    ax1.text(1018, pw[-1]["early_f1"] + 1.8, f"{pw[-1]['early_f1']:.1f}%", fontsize=7.6, fontweight="bold", color="#087f5b", va="center")
    ax1.text(1018, pw[-1]["new_f1"] - 2.2, f"{pw[-1]['new_f1']:.1f}%", fontsize=8.0, fontweight="bold", color="#2b8a3e", va="center")
    ax1.text(1018, pl[-1]["new_f1"] + 0.5, f"{pl[-1]['new_f1']:.1f}%", fontsize=7.8, fontweight="bold", color="#e03131", va="center")
    ax1.text(1018, pl[-1]["early_f1"] - 0.5, f"{pl[-1]['early_f1']:.1f}%", fontsize=7.4, color="#c92a2a", va="center")
    ax1.text(1018, ps[-1]["new_f1"] + 2.4, f"{ps[-1]['new_f1']:.1f}%", fontsize=7.6, fontweight="bold", color="#d9480f", va="center")
    ax1.text(1018, pr[-1]["new_f1"] - 3.0, f"{pr[-1]['new_f1']:.1f}%", fontsize=7.6, fontweight="bold", color="#862e9c", va="center")

    # Capacity Law callout in open space
    ax1.text(
        525, 68.5,
        "Prop. 2 Capacity Law Verified:\n4B Dense (k=256, 86% fill) -> 14.0%\n30B MoE (k=256, 5.4% fill) -> 85.6%",
        fontsize=7.3, fontweight="bold", color="#1b4332", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ebfbee", edgecolor="#2b8a3e", lw=1.0),
    )

    ax1.set_xticks([100, 250, 500, 1000])
    ax1.set_xlim(55, 1145)
    ax1.set_ylim(0, 120)
    ax1.set_xlabel("Sequential Strictly-Unknown Facts (Zero Replay)")
    ax1.set_ylabel("Factual Recall F1 (%)")
    ax1.set_title("Qwen3-30B-A3B (4.72M Native Slots): 1,000-Fact Horizon\nWONM Stays Flat at 85.6% (5.4% Fill) While All Baselines Decay", fontsize=9.2)
    ax1.legend(loc="upper center", ncol=2, fontsize=6.7, framealpha=0.95)

    # Right Panel: t=1,000 Grouped Bar Comparison Across All 4 Trajectories
    order = [
        ("wonm_moe",       "WONM-MoE\n(k=256, c=1)"),
        ("lora_bsz8",      "LoRA mb=8\n(Q/K/V/O)"),
        ("static_idf",     "Static-IDF\n(c=999)"),
        ("sparse_rand_wo", "Rand-WO\n(c=1)"),
    ]
    x2 = np.arange(len(order))
    w = 0.185
    sep = 0.205
    v_new = [by_m[k][-1]["new_f1"] for k, _ in order]
    v_e100 = [by_m[k][-1]["early_f1"] for k, _ in order]
    v_para = [by_m[k][-1]["para100_f1"] for k, _ in order]
    v_kn = [by_m[k][-1]["known_f1"] for k, _ in order]

    b1 = ax2.bar(x2 - 1.5 * sep, v_new,  w, color="#2b8a3e", edgecolor="#222", lw=0.8, label="NEW F1")
    b2 = ax2.bar(x2 - 0.5 * sep, v_e100, w, color="#1971c2", edgecolor="#222", lw=0.8, label="Early-100")
    b3 = ax2.bar(x2 + 0.5 * sep, v_para, w, color="#f08c00", edgecolor="#222", lw=0.8, label="PARA100 (Paraphrase)")
    b4 = ax2.bar(x2 + 1.5 * sep, v_kn,   w, color="#495057", edgecolor="#222", lw=0.8, label="Known F1 (Base 96.8%)")

    for i in range(len(order)):
        vals = [v_new[i], v_e100[i], v_para[i], v_kn[i]]
        bars = [b1[i], b2[i], b3[i], b4[i]]
        cols = ["#2b8a3e", "#1864ab", "#d9480f", "#343a40"]
        for j, (bar, val, col) in enumerate(zip(bars, vals, cols)):
            # Stagger slightly if adjacent bar is within 4.5 pp
            dy = 1.4
            if j > 0 and abs(val - vals[j - 1]) < 4.5 and val >= vals[j - 1]:
                dy = 5.0
            ax2.text(
                bar.get_x() + bar.get_width() / 2, val + dy, f"{val:.1f}",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col,
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=8.4)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Score at t = 1,000 (%)")
    ax2.set_title("Qwen3-30B-A3B at t = 1,000 (Zero Replay, 0.00 PPL Drift)\n+39.1 pp NEW, +52.8 pp Early-100, 2.76x PARA100 vs LoRA", fontsize=9.2)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.1, framealpha=0.95)

    fig.tight_layout(w_pad=2.2)
    save_both(fig, "fig9_wonm_moe_30b")


if __name__ == "__main__":
    fig1_pareto_100facts()
    fig2_crossformat()
    fig3_horizon1000()
    fig4_moe_scaling()
    fig5_doc_and_twohop()
    fig6_3scale_doc_twohop()
    fig7_redteam_audit()
    fig8_code_skill()
    fig9_moe_30b()
    print("WONM figure pass complete!")
