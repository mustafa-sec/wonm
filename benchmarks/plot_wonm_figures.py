#!/usr/bin/env python3
"""
Auto-Figure Generator for WONM (Write-Once Native Memory) Paper.
Reads archived JSON results in /Users/mustafa/Projects/lab/cl-breakthrough/results/
and generates crisp publication-ready PNG + PDF figures in cl-breakthrough/figures/.
Automatically detects and plots 1,000-fact horizon and MoE scaling curves once available!
"""
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
        print("Skipping fig3_horizon1000 (waiting for agy-fortress-lab task-1959 to land JSON)")
        return
    data = json.load(open(matches[0]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    palette = {
        "lora": ("#f08c00", "s", "--"),
        "full_ft": ("#e03131", "X", ":"),
        "static_idf": ("#7950f2", "D", "-."),
        "sparse_rand_wo": ("#868e96", "^", "--"),
        "wonm_c1": ("#2b8a3e", "o", "-"),
        "wonm_c2": ("#1971c2", "*", "-"),
    }
    for traj in data.get("trajectories", []):
        pts = traj.get("points", [])
        if not pts:
            continue
        m = traj["method"]
        col, mk, ls = palette.get(m, ("#222", "o", "-"))
        lbl = f"{m} (s={traj['scale']}, k={traj['top_k']})" if traj["top_k"] else f"{m} (lr={traj['scale']})"
        xs = [p["n_seen"] for p in pts]
        ax1.plot(xs, [p["new_f1"] for p in pts], marker=mk, linestyle=ls, color=col, lw=2.0, label=lbl)
        ax2.plot(xs, [p["known_f1"] for p in pts], marker=mk, linestyle=ls, color=col, lw=2.0, label=lbl)

    ax1.set_xlabel("Sequential Unknown Facts Streamed (Zero Replay)")
    ax1.set_ylabel("Cumulative New Fact Recall (F1 %)")
    ax1.set_title("1,000-Fact Horizon: Plasticity")
    ax1.legend(loc="best", fontsize=7.6)

    ax2.set_xlabel("Sequential Unknown Facts Streamed (Zero Replay)")
    ax2.set_ylabel("Held-Out Known TriviaQA Retention (F1 %)")
    ax2.set_title("1,000-Fact Horizon: Stability")
    ax2.axhline(data["base"]["known_f1"], color="#222", linestyle=":", lw=1.0, alpha=0.6)
    ax2.legend(loc="best", fontsize=7.6)

    fig.tight_layout()
    save_both(fig, "fig3_wonm_horizon1000")


def fig4_moe_scaling():
    matches = sorted(glob.glob(os.path.join(RES_DIR, "wonm_moe_*.json")))
    if not matches:
        print("Skipping fig4_moe_scaling (waiting for agy-fortress-lab wonm_moe.py to run)")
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


if __name__ == "__main__":
    fig1_pareto_100facts()
    fig2_crossformat()
    fig3_horizon1000()
    fig4_moe_scaling()
    print("WONM figure pass complete!")
