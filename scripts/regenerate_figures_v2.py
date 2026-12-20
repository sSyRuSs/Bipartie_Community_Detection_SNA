"""Regenerate Figures 1, 2, 3, and 7 directly from exact 10-seed archived JSONs
so every plotted bar & error bar matches Tables 2, 3, 4, and 7 identically.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
OUT_V2 = ROOT / "experiments" / "outputs_v2"
OUT_100K = ROOT / "experiments" / "outputs_100k"
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def build_fig1(v2_full: dict, r2c: dict) -> None:
    """Figure 1: 10-seed NMI & Q_bip on WebKB, Wisconsin, IMDB (matches Table 2)."""
    ds_list = ["webkb", "wisconsin", "imdb"]
    ds_labels = ["WebKB (K=4)", "Wisconsin (K=5)", "IMDB (K=17)"]
    methods = [
        ("Proj-Leiden", "#4C78A8", lambda d: v2_full[d]["proj_leiden"]),
        ("Spectral-CoClus", "#54A24B", lambda d: r2c[d]["spectral_coclus_10s"]),
        ("BiMod-BRIM (K cố định)", "#F58518", lambda d: v2_full[d]["bimod"]),
        ("BiMod-Louvain (K tự do)", "#B279A2", lambda d: r2c[d]["bimod_louvain_10s"]),
        ("SHGP", "#9D755D", lambda d: v2_full[d]["shgp"]),
        ("Attr-BiModGNN-v1", "#72B7B2", lambda d: v2_full[d]["attr_bimodgnn_v1"]),
        ("Attr-BiModGNN-v2", "#E45756", lambda d: v2_full[d]["attr_bimodgnn_v2"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300)
    x = np.arange(len(ds_list))
    w = 0.115

    for ax, metric, ylabel, title in [
        (axes[0], "nmi", "NMI", "(a) Benchmark NMI (10 seeds)"),
        (axes[1], "q_bip", "Barber's Q_bip", "(b) Benchmark Q_bip (10 seeds)"),
    ]:
        for idx, (label, color, getter) in enumerate(methods):
            means = [getter(d)[metric]["mean"] for d in ds_list]
            stds = [getter(d)[metric]["std"] for d in ds_list]
            offset = (idx - (len(methods) - 1) / 2.0) * w
            ax.bar(x + offset, means, width=w, yerr=stds, capsize=2, label=label, color=color, edgecolor="white", linewidth=0.5, error_kw={"lw": 0.9})
        ax.set_xticks(x)
        ax.set_xticklabels(ds_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, 0.68 if metric == "nmi" else 0.34)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    out = FIG_DIR / "fig1_benchmark_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.name}")


def build_fig2(v2_full: dict, r2c: dict) -> None:
    """Figure 2: 10-seed Q_bip & Coherence Lift on GitHub 21K Core/Full (matches Table 3)."""
    ds_list = ["github_core", "github_full"]
    ds_labels = ["GitHub Core\n(21.5K U × 4.6K V)", "GitHub Full\n(21.5K U × 36.8K V)"]
    methods = [
        ("Proj-Leiden", "#4C78A8", lambda d: (v2_full[d]["proj_leiden"]["q_bip"]["mean"], v2_full[d]["proj_leiden"]["q_bip"]["std"], v2_full[d]["proj_leiden"]["coherence_lift"]["mean"])),
        ("SHGP", "#9D755D", lambda d: (v2_full[d]["shgp"]["q_bip"]["mean"], v2_full[d]["shgp"]["q_bip"]["std"], v2_full[d]["shgp"]["coherence_lift"]["mean"])),
        ("BiMod-BRIM (K=16)", "#F58518", lambda d: (r2c[d]["bimod_brim_k16_10s"]["q_bip"]["mean"], r2c[d]["bimod_brim_k16_10s"]["q_bip"]["std"], r2c[d]["bimod_brim_k16_10s"]["lift"]["mean"])),
        ("BiMod-Louvain (K tự do)", "#B279A2", lambda d: (r2c[d]["bimod_louvain_unrestricted_10s"]["q_bip"]["mean"], r2c[d]["bimod_louvain_unrestricted_10s"]["q_bip"]["std"], r2c[d]["bimod_louvain_unrestricted_10s"]["lift"]["mean"])),
        ("Attr-BiModGNN-v1", "#72B7B2", lambda d: (v2_full[d]["attr_bimodgnn_v1"]["q_bip"]["mean"], v2_full[d]["attr_bimodgnn_v1"]["q_bip"]["std"], v2_full[d]["attr_bimodgnn_v1"]["coherence_lift"]["mean"])),
        ("BiModGNN (w/o Attr)", "#54A24B", lambda d: (v2_full[d]["bimodgnn_wo_attr"]["q_bip"]["mean"], v2_full[d]["bimodgnn_wo_attr"]["q_bip"]["std"], v2_full[d]["bimodgnn_wo_attr"]["coherence_lift"]["mean"])),
        ("Attr-BiModGNN-v2", "#E45756", lambda d: (v2_full[d]["attr_bimodgnn_v2"]["q_bip"]["mean"], v2_full[d]["attr_bimodgnn_v2"]["q_bip"]["std"], v2_full[d]["attr_bimodgnn_v2"]["coherence_lift"]["mean"])),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300)
    x = np.arange(len(ds_list))
    w = 0.11

    for idx, (label, color, getter) in enumerate(methods):
        vals = [getter(d) for d in ds_list]
        offset = (idx - (len(methods) - 1) / 2.0) * w
        axes[0].bar(x + offset, [v[0] for v in vals], width=w, yerr=[v[1] for v in vals], capsize=2, label=label, color=color, edgecolor="white", linewidth=0.5, error_kw={"lw": 0.9})
        axes[1].bar(x + offset, [v[2] for v in vals], width=w, label=label, color=color, edgecolor="white", linewidth=0.5)

    axes[0].set_xticks(x); axes[0].set_xticklabels(ds_labels)
    axes[0].set_ylabel("Barber's Q_bip"); axes[0].set_title("(a) GitHub 21K: Bipartite Modularity Q_bip (10 seeds)")
    axes[0].set_ylim(0, 0.66)

    axes[1].set_xticks(x); axes[1].set_xticklabels(ds_labels)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Coherence Lift (so với nền ngẫu nhiên)"); axes[1].set_title("(b) GitHub 21K: Semantic Coherence Lift (10 seeds)")
    axes[1].set_ylim(-0.01, 0.068)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    out = FIG_DIR / "fig2_github_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.name}")


def build_fig3(reb: dict) -> None:
    """Figure 3: Controlled V2 Ablation Study on github_core (10 seeds, matches Table 4)."""
    ab = reb["ablation_v2_10seeds"]
    order = [
        ("V1_orig_alpha1", "V1 gốc (α=1.0)", "#BAB0AC"),
        ("V1_fair_alpha033", "V1_fair (α=0.333)", "#72B7B2"),
        ("V1_fair_plus_cent", "V1_fair + Centering", "#4C78A8"),
        ("V2_no_mod_drop", "V2 − svd_drop", "#54A24B"),
        ("V2_no_centering", "V2 − Centering", "#F58518"),
        ("V2_no_mi_warmup", "V2 − MI warm-up", "#B279A2"),
        ("V2_fixed_avg_05", "V2 (cộng cố định 0.5)", "#9D755D"),
        ("V2_full", "V2 Đầy đủ (Gated)", "#E45756"),
    ]
    labels = [x[1] for x in order]
    colors = [x[2] for x in order]
    q_m = [ab[x[0]]["q_bip_mean"] for x in order]
    q_s = [ab[x[0]]["q_bip_std"] for x in order]
    l_m = [ab[x[0]]["lift_mean"] for x in order]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300)
    y = np.arange(len(order))

    bars0 = axes[0].barh(y, q_m, xerr=q_s, color=colors, capsize=3, edgecolor="white", height=0.68, error_kw={"lw": 1.0})
    axes[0].set_yticks(y); axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("Barber's Q_bip (mean ± std)")
    axes[0].set_title("(a) Cắt bỏ có kiểm soát V2 trên github_core (10 seeds)")
    axes[0].set_xlim(0, 0.60)
    for bar, m, s in zip(bars0, q_m, q_s):
        axes[0].text(m + s + 0.008, bar.get_y() + bar.get_height() / 2, f"{m:.4f}", va="center", fontsize=8.8)

    bars1 = axes[1].barh(y, l_m, color=colors, edgecolor="white", height=0.68)
    axes[1].set_yticks(y); axes[1].set_yticklabels([""] * len(order))
    axes[1].set_xlabel("Coherence Lift (nền bảo toàn kích thước cụm)")
    axes[1].set_title("(b) Độ nhất quán ngữ nghĩa Coherence Lift (10 seeds)")
    axes[1].set_xlim(0, 0.038)
    for bar, m in zip(bars1, l_m):
        axes[1].text(m + 0.0006, bar.get_y() + bar.get_height() / 2, f"+{m:.4f}", va="center", fontsize=8.8)

    fig.tight_layout()
    out = FIG_DIR / "fig3_ablation_and_sensitivity.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.name}")


def build_fig7(s100: dict, r2c: dict) -> None:
    """Figure 7: 100K GitHub Scalability — 2 clean panels matching Table 7 (no orphan panel c)."""
    c_core = s100["comparison_100k_summary"]["github_100k_core"]
    c_full = s100["comparison_100k_summary"]["github_100k_full"]

    methods = [
        ("V1 (α=1.0)", c_core["attr_bimodgnn_v1"]["q_bip"], c_full["attr_bimodgnn_v1"]["q_bip"]),
        ("SHGP", c_core["shgp"]["q_bip"], c_full["shgp"]["q_bip"]),
        ("Spectral", c_core["spectral_coclus"]["q_bip"], c_full["spectral_coclus"]["q_bip"]),
        ("w/o Attr", c_core["bimodgnn_wo_attr"]["q_bip"], c_full["bimodgnn_wo_attr"]["q_bip"]),
        ("V2 (Gated)", c_core["attr_bimodgnn_v2"]["q_bip"], c_full["attr_bimodgnn_v2"]["q_bip"]),
        ("BiMod-BRIM\n(K=16)", r2c["github_100k_core"]["bimod_brim_k16_10s"]["q_bip"], r2c["github_100k_full"]["bimod_brim_k16_10s"]["q_bip"]),
        ("BiMod-Louvain\n(K tự do)", r2c["github_100k_core"]["bimod_louvain_unrestricted_10s"]["q_bip"], r2c["github_100k_full"]["bimod_louvain_unrestricted_10s"]["q_bip"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(methods))
    w = 0.36
    axes[0].bar(x - w / 2, [m[1]["mean"] for m in methods], width=w, yerr=[m[1]["std"] for m in methods], capsize=2.5, label="100K Core (679K cạnh)", color="#4C78A8", edgecolor="white")
    axes[0].bar(x + w / 2, [m[2]["mean"] for m in methods], width=w, yerr=[m[2]["std"] for m in methods], capsize=2.5, label="100K Full (798K cạnh)", color="#F58518", edgecolor="white")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m[0] for m in methods], fontsize=8.8)
    axes[0].set_ylabel("Barber's Q_bip (mean ± std)")
    axes[0].set_title("(a) So sánh Q_bip 10 seeds trên GitHub 100K (100.024 kho)")
    axes[0].set_ylim(0, 0.62)
    axes[0].legend(loc="upper left", fontsize=8.8)

    # Panel (b): Edge blowup log-scale
    xb = np.arange(2)
    bip_m = [0.679167, 0.798055]
    proj_m = [1055.576527, 1055.591633]
    axes[1].bar(xb - 0.18, bip_m, width=0.34, label="Cạnh hai phía |E| (triệu)", color="#54A24B", edgecolor="white")
    axes[1].bar(xb + 0.18, proj_m, width=0.34, label="Cạnh chiếu đầy đủ A·A^T (triệu)", color="#E45756", edgecolor="white")
    axes[1].set_yscale("log")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(["100K Core\n(×1.554 lần)", "100K Full\n(×1.323 lần)"])
    axes[1].set_ylabel("Số cạnh (triệu, thang log)")
    axes[1].set_title("(b) Phình đại cạnh khi chiếu đầy đủ xuống 1 phía")
    axes[1].set_ylim(0.2, 4000)
    for i_b, (bm, pm) in enumerate(zip(bip_m, proj_m)):
        axes[1].text(i_b - 0.18, bm * 1.25, f"{bm:.2f}M", ha="center", fontsize=8.5, fontweight="bold")
        axes[1].text(i_b + 0.18, pm * 1.22, f"{pm:.0f}M\n(OOM)", ha="center", fontsize=8.5, fontweight="bold", color="#B22222")
    axes[1].legend(loc="center left", fontsize=8.5)

    fig.tight_layout()
    out = FIG_DIR / "fig7_github_100k_scalability.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.name}")


if __name__ == "__main__":
    v2_full = load_json(OUT_V2 / "v2_kaggle_full_summary.json")["comparison_10seed_summary"]
    r2c = load_json(OUT_V2 / "rebuttal" / "round2_classical_10seeds.json")
    reb = load_json(OUT_V2 / "rebuttal" / "rebuttal_summary.json")
    s100 = load_json(OUT_100K / "v2_100k_kaggle_10seed_summary.json")
    build_fig1(v2_full, r2c)
    build_fig2(v2_full, r2c)
    build_fig3(reb)
    build_fig7(s100, r2c)
    print("ALL 4 FIGURES REGENERATED CLEANLY.")
