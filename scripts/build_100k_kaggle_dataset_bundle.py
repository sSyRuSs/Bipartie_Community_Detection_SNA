"""Bundle the 100K notebook code (without embedded data) + compact 100K data into a 2-file Kaggle dataset folder."""
import ast
import json
import re
import shutil
from pathlib import Path

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
NB = ROOT / "notebooks" / "Attr_BiModGNN_V2_100K_Kaggle_Checkpoint.ipynb"
OUT = ROOT / "notebooks" / "kaggle_100k_dataset"

nb = json.loads(NB.read_text(encoding="utf-8"))
parts = []
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"]).replace("from __future__ import annotations\n", "")
    src = re.sub(r'EMBEDDED_100K_XZ_B64 = "[^"]*"', 'EMBEDDED_100K_XZ_B64 = ""', src)
    parts.append(src)
code = "from __future__ import annotations\n" + "\n\n".join(parts) + "\n"
ast.parse(code)
OUT.mkdir(exist_ok=True)
(OUT / "run_100k.py").write_text(code, encoding="utf-8")
shutil.copy2(ROOT / "notebooks" / "github_100k_compact.json.xz", OUT / "github_100k_compact.json.xz")
for f in sorted(OUT.iterdir()):
    print(f.name, f.stat().st_size)
