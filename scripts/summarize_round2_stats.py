"""Compute unified exact Mann-Whitney U + Holm-Bonferroni stats for Round 2."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, ttest_ind

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return adj


def load_21k_seeds(ds: str) -> dict[str, dict[str, list[float]]]:
    """Load per-seed JSONs from experiments/outputs_v2/."""
    out: dict[str, dict[str, list[float]]] = {}
    for p in sorted((ROOT / "experiments/outputs_v2").glob(f"{ds}_seed*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for m, metrics in d.items():
            if not isinstance(metrics, dict):
                continue
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    out.setdefault(m, {}).setdefault(k, []).append(float(v))
    return out


def main() -> None:
    v2k = json.loads((ROOT / "experiments/outputs_v2/v2_kaggle_full_summary.json").read_text(encoding="utf-8"))
    comp_sum = v2k["comparison_10seed_summary"]
    c10 = json.loads((ROOT / "experiments/outputs_v2/rebuttal/round2_classical_10seeds.json").read_text(encoding="utf-8"))

    print("=== v2_kaggle_full_summary.json (GitHub 21K) ===")
    for ds in ["github_core", "github_full"]:
        print(f"--- {ds} ---")
        for m, d in comp_sum[ds].items():
            q = d.get("q_bip", {})
            c = d.get("coherence", d.get("semantic_coherence", {}))
            l = d.get("coherence_lift", {})
            ku = d.get("k_u", d.get("num_active_u", {}))
            print(f"  {m:20s} | Q={q.get('mean',0):.4f}+/-{q.get('std',0):.4f} | Coh={c.get('mean',0):.4f} | Lift={l.get('mean',0):+.4f} | ku={ku.get('mean',0):.1f}")

    print("\n=== CLASSICAL 10-SEED (round2_classical_10seeds.json) ===")
    for ds, methods in c10.items():
        print(f"--- {ds} ---")
        for m, d in methods.items():
            if "nmi" in d:
                print(f"  {m:20s} | NMI={d['nmi']['mean']:.4f}+/-{d['nmi']['std']:.4f} | ARI={d['ari']['mean']:.4f}+/-{d['ari']['std']:.4f} | F1={d['macro_f1']['mean']:.4f}+/-{d['macro_f1']['std']:.4f} | Q={d['q_bip']['mean']:.4f}+/-{d['q_bip']['std']:.4f} | ku={d['k_u']['mean']:.1f}")
            else:
                print(f"  {m:20s} | Q={d['q_bip']['mean']:.4f}+/-{d['q_bip']['std']:.4f} | Coh={d['coherence']['mean']:.4f} (Lift={d['coherence_lift']['mean']:+.4f}) | ku={d['k_u']['mean']:.1f} | NMI_seed={d.get('seed_topic_nmi',{}).get('mean',0):.4f} | t={d['time_s']['mean']:.1f}s")

    # Benchmarks exact MW-Holm
    print("\n=== EXACT MW-HOLM: BENCHMARKS (NMI vs V2, 10 seeds) ===")
    for ds in ["webkb", "wisconsin", "imdb"]:
        raw = load_21k_seeds(ds)
        if "attr_bimodgnn_v2" not in raw:
            print(f"  {ds}: no per-seed json found in outputs_v2")
            continue
        v2_nmi = raw["attr_bimodgnn_v2"]["nmi"]
        comp = {m: vals["nmi"] for m, vals in raw.items() if m != "attr_bimodgnn_v2" and "nmi" in vals}
        for m in ["spectral_coclus", "bimod_louvain"]:
            if m in c10.get(ds, {}):
                comp[m] = c10[ds][m]["nmi"]["values"]
        names = list(comp.keys())
        raw_p = [float(mannwhitneyu(v2_nmi, comp[n], alternative="two-sided", method="exact").pvalue) for n in names]
        adj_p = holm(raw_p)
        print(f"--- {ds} (m={len(names)}, n_v2={len(v2_nmi)}) ---")
        for n, rp, ap in zip(names, raw_p, adj_p):
            print(f"  {n:20s} | NMI={np.mean(comp[n]):.4f}+/-{np.std(comp[n]):.4f} | p_ex={rp:.5g} | p_holm={ap:.5g}")

    # GitHub 21K exact MW-Holm
    print("\n=== EXACT MW-HOLM: GITHUB 21K (Q_bip vs V2, 10 seeds) ===")
    for ds in ["github_core", "github_full"]:
        raw = load_21k_seeds(ds)
        if "attr_bimodgnn_v2" not in raw:
            print(f"  {ds}: no per-seed json found in outputs_v2")
            continue
        v2_q = raw["attr_bimodgnn_v2"]["q_bip"]
        comp = {m: vals["q_bip"] for m, vals in raw.items() if m not in ("attr_bimodgnn_v2", "bimod") and "q_bip" in vals}
        comp["bimod_brim_k16"] = c10[ds]["bimod_brim_k16"]["q_bip"]["values"]
        comp["bimod_louvain"] = c10[ds]["bimod_louvain"]["q_bip"]["values"]
        names = list(comp.keys())
        raw_mw = [float(mannwhitneyu(v2_q, comp[n], alternative="two-sided", method="exact").pvalue) for n in names]
        adj_mw = holm(raw_mw)
        raw_w = [float(ttest_ind(v2_q, comp[n], equal_var=False).pvalue) for n in names]
        adj_w = holm(raw_w)
        print(f"--- {ds} (m={len(names)}, n_v2={len(v2_q)}) ---")
        for n, rm, am, aw in zip(names, raw_mw, adj_mw, adj_w):
            print(f"  {n:20s} | Q={np.mean(comp[n]):.4f}+/-{np.std(comp[n]):.4f} | p_mw_ex={rm:.5g} | p_mw_holm={am:.5g} | p_welch_holm={aw:.5g}")

    # GitHub 100K exact MW-Holm
    print("\n=== EXACT MW-HOLM: GITHUB 100K (Q_bip vs V2, 10 seeds) ===")
    zpath = ROOT / "experiments/outputs_100k/kaggle_t4_100k_10seeds_backup.zip"
    with zipfile.ZipFile(zpath) as zf:
        for ds in ["github_100k_core", "github_100k_full"]:
            by_m: dict[str, list[float]] = {}
            for name in zf.namelist():
                if f"{ds}_seed" in name and name.endswith(".json"):
                    row = json.loads(zf.read(name).decode("utf-8"))
                    for m, d in row.items():
                        if m == "bimod":
                            continue
                        by_m.setdefault(m, []).append(float(d["q_bip"]))
            v2_q = by_m["attr_bimodgnn_v2"]
            comp = {m: vals for m, vals in by_m.items() if m != "attr_bimodgnn_v2"}
            comp["bimod_brim_k16"] = c10[ds]["bimod_brim_k16"]["q_bip"]["values"]
            comp["bimod_louvain"] = c10[ds]["bimod_louvain"]["q_bip"]["values"]
            names = list(comp.keys())
            raw_mw = [float(mannwhitneyu(v2_q, comp[n], alternative="two-sided", method="exact").pvalue) for n in names]
            adj_mw = holm(raw_mw)
            print(f"--- {ds} (m={len(names)}, n_v2={len(v2_q)}) ---")
            for n, rm, am in zip(names, raw_mw, adj_mw):
                print(f"  {n:20s} | Q={np.mean(comp[n]):.4f}+/-{np.std(comp[n]):.4f} | p_mw_ex={rm:.5g} | p_mw_holm={am:.5g}")


if __name__ == "__main__":
    main()
