"""Generate research/results_freeze.md with exact SHA-256 hashes and print frozen summary tables."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "experiments" / "outputs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().lower()


def main() -> None:
    targets: list[Path] = []
    # Summary JSON/CSV + sensitivity + figures + all 55 *_summary.json
    targets.extend(sorted((OUT_ROOT / "summary").glob("*")))
    targets.extend(sorted((OUT_ROOT / "figures").glob("*.png")))
    sens = OUT_ROOT / "ablations" / "github_core_sensitivity.json"
    if sens.exists():
        targets.append(sens)
    for group in ("classical", "deep_baselines", "attr_bimodgnn", "ablations"):
        targets.extend(sorted((OUT_ROOT / group).rglob("*_summary.json")))

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "# Results Freeze — Attr-BiModGNN (Đề tài 3)",
        "",
        f"- **Trạng thái:** `FROZEN` (ĐÓNG BĂNG KẾT QUẢ)",
        f"- **Thời điểm đóng băng (UTC):** `{ts}`",
        "- **Random seeds cố định:** `42, 43, 44, 45, 46` (5 seeds cho mọi phương pháp và bộ dữ liệu)",
        "- **Môi trường thực nghiệm đã chạy:** Local CUDA RTX 3050 (`PyTorch 2.14.1+cu126`) + gói triển khai Google Colab / Kaggle (`notebooks/Attr_BiModGNN_Colab_Kaggle.ipynb`, `requirements-colab.txt`).",
        "- **Lệnh tái lập chính:**",
        "  - `python scripts/prepare_data.py`",
        "  - `python scripts/run_classical.py --skip-existing`",
        "  - `python scripts/run_deep_baselines.py --device auto --skip-existing`",
        "  - `python scripts/run_attr_bimodgnn.py --device auto --run-sensitivity --skip-existing`",
        "  - `python scripts/run_analysis_and_plots.py`",
        "",
        "## Bảng SHA-256 các artifact đã đóng băng",
        "",
        "| Relative Path | Size (Bytes) | SHA-256 |",
        "| :--- | ---: | :--- |",
    ]
    for p in targets:
        if not p.is_file():
            continue
        rel = str(p.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
        lines.append(f"| `{rel}` | {p.stat().st_size} | `{sha256_file(p)}` |")

    freeze_path = REPO_ROOT / "research" / "results_freeze.md"
    freeze_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {freeze_path} with {len(targets)} frozen entries.")

    # Print exact summary tables for thesis/slides
    cons = json.loads((OUT_ROOT / "summary" / "consolidated_results.json").read_text(encoding="utf-8"))
    for ds in ["webkb", "wisconsin", "imdb", "github_core", "github_full"]:
        print(f"\n### {ds}")
        for m, s in cons["datasets"][ds].items():
            mm, ms = s["metrics_mean"], s["metrics_std"]
            if ds in ("webkb", "wisconsin", "imdb"):
                print(
                    f"| {m} | {mm['nmi']:.4f} ± {ms['nmi']:.4f} | {mm['ari']:.4f} ± {ms['ari']:.4f} "
                    f"| {mm['macro_f1']:.4f} ± {ms['macro_f1']:.4f} | {mm['q_bip']:.4f} ± {ms['q_bip']:.4f} "
                    f"| {s['stability_nmi']:.4f} | {s['peak_vram_mb_max']:.1f} |"
                )
            else:
                print(
                    f"| {m} | {mm['q_bip']:.4f} ± {ms['q_bip']:.4f} "
                    f"| {mm['semantic_coherence']:.4f} ± {ms['semantic_coherence']:.4f} "
                    f"| {mm['intra_edge_ratio']:.4f} ± {ms['intra_edge_ratio']:.4f} "
                    f"| {mm['conductance']:.4f} ± {ms['conductance']:.4f} "
                    f"| {s['stability_nmi']:.4f} | {s['peak_vram_mb_max']:.1f} |"
                )

    sens_doc = json.loads(sens.read_text(encoding="utf-8"))
    print("\n### Sensitivity (github_core)")
    for key in ("alpha_sweep", "beta_sweep", "k_sweep"):
        print(f"-- {key} --")
        for val, entry in sens_doc[key].items():
            mm, ms = entry["metrics_mean"], entry["metrics_std"]
            print(f"  {val}: Q_bip = {mm['q_bip']:.4f} ± {ms['q_bip']:.4f}, coh = {mm['semantic_coherence']:.4f} ± {ms['semantic_coherence']:.4f}")


if __name__ == "__main__":
    main()
