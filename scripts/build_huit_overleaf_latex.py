"""Convert paper/tieu_luan_attr_bimodgnn.md into an Overleaf-ready 1-column HUIT LaTeX thesis.

Outputs:
  - paper/overleaf_huit_thesis/main.tex
  - paper/overleaf_huit_thesis/figures/ (huit_logo.png + fig1..fig7)
  - paper/Tieu_luan_Attr_BiModGNN_HUIT_Overleaf.zip (drag-and-drop into Overleaf)
"""
from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
MD_PATH = ROOT / "paper" / "tieu_luan_attr_bimodgnn.md"
FIG_SRC = ROOT / "paper" / "figures"
OUT_DIR = ROOT / "paper" / "overleaf_huit_thesis"
OUT_TEX = OUT_DIR / "main.tex"
OUT_ZIP = ROOT / "paper" / "Tieu_luan_Attr_BiModGNN_HUIT_Overleaf.zip"

# Unicode symbols that pdfLaTeX (T5) does not map natively -> safe math equivalents
UNICODE_MAP = {
    "α": r"$\alpha$",
    "β": r"$\beta$",
    "τ": r"$\tau$",
    "μ": r"$\mu$",
    "σ": r"$\sigma$",
    "ε": r"$\varepsilon$",
    "Σ": r"$\Sigma$",
    "√": r"$\sqrt{}$",
    "·": r"$\cdot$",
    "⊙": r"$\odot$",
    "≤": r"$\le$",
    "≥": r"$\ge$",
    "≈": r"$\approx$",
    "∈": r"$\in$",
    "⊆": r"$\subseteq$",
    "≠": r"$\ne$",
    "−": r"$-$",
    "±": r"$\pm$",
    "→": r"$\to$",
    "×": r"$\times$",
    "‖": r"$\|$",
    "—": "---",
    "–": "--",
    "“": "``",
    "”": "''",
    "’": "'",
    "‘": "`",
    "î": r"\^{\i}",
    "ü": r"\"u",
}


def clean_inline_math(expr: str) -> str:
    """Ensure math inside $...$ uses pure ASCII LaTeX commands."""
    expr = (
        expr.replace("α", r"\alpha ")
        .replace("β", r"\beta ")
        .replace("τ", r"\tau ")
        .replace("μ", r"\mu ")
        .replace("σ", r"\sigma ")
        .replace("ε", r"\varepsilon ")
        .replace("·", r"\cdot ")
        .replace("⊙", r"\odot ")
        .replace("≤", r"\le ")
        .replace("≥", r"\ge ")
        .replace("≈", r"\approx ")
        .replace("∈", r"\in ")
        .replace("⊆", r"\subseteq ")
        .replace("−", "-")
        .replace("±", r"\pm ")
        .replace("→", r"\to ")
        .replace("×", r"\times ")
        .replace("Ã", r"\tilde{A}")
        .replace("√K", r"\sqrt{K}")
        .replace("√4", r"\sqrt{4}")
        .replace("√17", r"\sqrt{17}")
    )
    return f"${expr}$"


def escape_plain_text(s: str) -> str:
    """Escape LaTeX special chars and convert Unicode math symbols in plain text."""
    # Handle common √K / √4 / √17 and math Ã (not Vietnamese MÃ) before general map
    s = re.sub(r"(?<![A-ZÀ-Ỹ])Ã", r"$\\tilde{A}$", s)
    s = s.replace("√K", "$\\sqrt{K}$").replace("√4", "$\\sqrt{4}$").replace("√17", "$\\sqrt{17}$")
    s = s.replace("10^-12", "$10^{-12}$").replace("^(-1/2)", "$^{-1/2}$").replace("^(l-1)", "$^{(l-1)}$").replace("^(0)", "$^{(0)}$")
    s = s.replace("^(n × K)", "$^{n \\times K}$").replace("^(m × K)", "$^{m \\times K}$")
    # Protect already-inserted $...$ segments
    parts = re.split(r"(\$[^$]+\$)", s)
    out = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        p = part
        p = p.replace("\\", r"\textbackslash{}")
        for ch, rep in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("^", r"\^{}"), ("~", r"\textasciitilde{}")):
            p = p.replace(ch, rep)
        for uch, urep in UNICODE_MAP.items():
            p = p.replace(uch, urep)
        out.append(p)
    return "".join(out)


def md_inline_to_tex(text: str) -> str:
    """Convert markdown inline **bold**, *italic*, `code`, and $math$ to LaTeX."""
    # Protect statistical significance markers (*), (**), (***) before bold/italic parsing
    text = re.sub(r"\((\*{1,3})\)", lambda m: "(" + "\x01" * len(m.group(1)) + ")", text)
    # Tokenize $...$, **...**, *...*, `...`
    pattern = re.compile(r"(\$[^$]+\$|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    chunks: list[str] = []
    for m in pattern.finditer(text):
        if m.start() > pos:
            chunks.append(escape_plain_text(text[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("$") and tok.endswith("$"):
            chunks.append(clean_inline_math(tok[1:-1]))
        elif tok.startswith("**") and tok.endswith("**"):
            chunks.append(r"\textbf{" + md_inline_to_tex(tok[2:-2]) + "}")
        elif tok.startswith("*") and tok.endswith("*"):
            chunks.append(r"\textit{" + md_inline_to_tex(tok[1:-1]) + "}")
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            inner_esc = escape_plain_text(inner)
            chunks.append(r"\texttt{" + inner_esc + "}")
        pos = m.end()
    if pos < len(text):
        chunks.append(escape_plain_text(text[pos:]))
    return "".join(chunks).replace("\x01", "*")


def parse_md_table(md_lines: list[str]) -> list[list[str]]:
    rows = []
    for ln in md_lines:
        safe = ln.strip().replace(r"\|", "\x00")
        parts = [c.strip().replace("\x00", "|") for c in safe.strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in parts):
            continue
        rows.append(parts)
    return rows


def render_data_table(md_lines: list[str], caption: str, table_idx: int) -> str:
    rows = parse_md_table(md_lines)
    if not rows:
        return ""
    ncols = len(rows[0])
    # Strip "Bảng X: " prefix because LaTeX \caption adds "Bảng X:" automatically
    cap_clean = re.sub(r"^Bảng\s+\d+\s*:\s*", "", caption.strip())
    cap_tex = md_inline_to_tex(cap_clean)

    # Column alignment: left for first 2 cols (or 1 col if 4 cols), centered for numeric cols
    if ncols == 5:
        colspec = r">{\raggedright\arraybackslash}p{2.9cm}>{\raggedright\arraybackslash}p{2.3cm}cc>{\raggedright\arraybackslash}p{6.0cm}"
        use_resize = False
        sz = r"\footnotesize"
    elif ncols == 4:
        colspec = r">{\raggedright\arraybackslash}p{5.2cm}cc>{\raggedright\arraybackslash}p{4.6cm}"
        use_resize = False
        sz = r"\footnotesize"
    else:
        colspec = "ll" + "c" * (ncols - 2) if ncols >= 7 else "l" + "c" * (ncols - 1)
        use_resize = True
        sz = r"\scriptsize"

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        f"\\caption{{{cap_tex}}}",
        f"\\label{{tab:t{table_idx}}}",
        sz,
    ]
    if use_resize:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(f"\\begin{{tabular}}{{{colspec}}}")
    lines.append(r"\toprule")
    for r_i, row in enumerate(rows):
        cells = [md_inline_to_tex(c) for c in row]
        if r_i == 0:
            cells = [r"\textbf{" + c + "}" for c in cells]
            lines.append(" & ".join(cells) + r" \\")
            lines.append(r"\midrule")
        else:
            lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if use_resize:
        lines.append(r"}")
    lines.append(r"\end{table}")
    lines.append("")
    return "\n".join(lines)


def render_symbols_longtable(md_lines: list[str]) -> str:
    rows = parse_md_table(md_lines)
    if not rows:
        return ""
    lines = [
        r"\begin{center}",
        r"\small",
        r"\renewcommand{\arraystretch}{1.25}",
        r"\begin{longtable}{>{\raggedright\arraybackslash}p{4.4cm}>{\raggedright\arraybackslash}p{10.8cm}}",
        r"\toprule",
        r"\textbf{Ký hiệu / Viết tắt} & \textbf{Ý nghĩa / Giải thích} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\textbf{Ký hiệu / Viết tắt} & \textbf{Ý nghĩa / Giải thích} \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for row in rows[1:]:
        c0 = md_inline_to_tex(row[0])
        c1 = md_inline_to_tex(row[1])
        lines.append(f"{c0} & {c1} \\\\")
    lines.append(r"\end{longtable}")
    lines.append(r"\end{center}")
    return "\n".join(lines)


def build_latex() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")

    # Extract TÓM TẮT
    abs_start = md_text.index("## TÓM TẮT")
    toc_start = md_text.index("## MỤC LỤC")
    abs_body = "\n".join(
        ln.strip() for ln in md_text[abs_start:toc_start].splitlines()[1:] if ln.strip() and ln.strip() != "---"
    )
    abs_tex = md_inline_to_tex(abs_body)

    # Extract Symbols table
    sym_start = md_text.index("## DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT")
    p1_start = md_text.index("## PHẦN 1: PHẦN MỞ ĐẦU")
    sym_lines = [ln.strip() for ln in md_text[sym_start:p1_start].splitlines() if ln.strip().startswith("|")]
    sym_tex = render_symbols_longtable(sym_lines)

    # Convert main body (PHẦN 1..PHẦN 4)
    body_lines = md_text[p1_start:].splitlines()
    out_body: list[str] = []
    i = 0
    table_idx = 0
    fig_idx = 0
    pending_table_caption: str | None = None
    in_refs = False
    in_itemize = False

    def close_itemize():
        nonlocal in_itemize
        if in_itemize:
            out_body.append(r"\end{itemize}")
            in_itemize = False

    while i < len(body_lines):
        line = body_lines[i].strip()
        if not line or line == "---":
            i += 1
            continue

        # Standalone table caption (**Bảng X: ...**)
        if re.match(r"^\*\*Bảng \d+:", line):
            close_itemize()
            pending_table_caption = line.replace("**", "").strip()
            i += 1
            continue

        # Markdown table
        if line.startswith("|"):
            close_itemize()
            tbl_lines = []
            while i < len(body_lines) and body_lines[i].strip().startswith("|"):
                tbl_lines.append(body_lines[i].strip())
                i += 1
            table_idx += 1
            cap = pending_table_caption or f"Bảng {table_idx}"
            pending_table_caption = None
            out_body.append(render_data_table(tbl_lines, cap, table_idx))
            continue

        # Image ![caption](figures/...)
        m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", line)
        if m_img:
            close_itemize()
            fig_idx += 1
            cap_raw, rel_path = m_img.group(1), m_img.group(2)
            cap_clean = re.sub(r"^Hình\s+\d+\s*:\s*", "", cap_raw.strip())
            fname = Path(rel_path).name
            out_body.append(
                "\n".join([
                    r"\begin{figure}[H]",
                    r"\centering",
                    f"\\includegraphics[width=0.95\\textwidth]{{{fname}}}",
                    f"\\caption{{{md_inline_to_tex(cap_clean)}}}",
                    f"\\label{{fig:f{fig_idx}}}",
                    r"\end{figure}",
                    "",
                ])
            )
            i += 1
            continue

        # Headings
        if line.startswith("## "):
            close_itemize()
            title = line[3:].strip()
            in_refs = "TÀI LIỆU THAM KHẢO" in title
            if out_body:
                out_body.append(r"\clearpage")
            out_body.append(f"\\section*{{{md_inline_to_tex(title)}}}")
            out_body.append(f"\\addcontentsline{{toc}}{{section}}{{{md_inline_to_tex(title)}}}")
            out_body.append("")
            i += 1
            continue

        if line.startswith("### "):
            close_itemize()
            title = line[4:].strip()
            out_body.append(f"\\subsection*{{{md_inline_to_tex(title)}}}")
            out_body.append(f"\\addcontentsline{{toc}}{{subsection}}{{{md_inline_to_tex(title)}}}")
            out_body.append("")
            i += 1
            continue

        if line.startswith("#### "):
            close_itemize()
            title = line[5:].strip()
            out_body.append(f"\\subsubsection*{{{md_inline_to_tex(title)}}}")
            out_body.append(f"\\addcontentsline{{toc}}{{subsubsection}}{{{md_inline_to_tex(title)}}}")
            out_body.append("")
            i += 1
            continue

        # Display LaTeX equations ($$...$$) with clean \tag numbering
        if line.startswith("$$") and line.endswith("$$"):
            close_itemize()
            inner = line[2:-2].strip()
            m_tag = re.search(r"\\qquad\s*\((\d+\.\d+)\)\s*$", inner)
            if m_tag:
                eq_body = inner[: m_tag.start()].strip()
                tag_num = m_tag.group(1)
                out_body.append(f"\\begin{{equation}}\n  {eq_body} \\tag{{{tag_num}}}\n\\end{{equation}}")
            else:
                out_body.append(f"\\[ {inner} \\]")
            i += 1
            continue

        # Reference entries
        if in_refs and re.match(r"^\[\d+\]\.", line):
            close_itemize()
            out_body.append(r"\noindent\hangindent=1.0cm " + md_inline_to_tex(line) + "\n")
            i += 1
            continue

        # Bullet list items
        if line.startswith("- "):
            if not in_itemize:
                out_body.append(r"\begin{itemize}")
                in_itemize = True
            out_body.append(r"  \item " + md_inline_to_tex(line[2:].strip()))
            i += 1
            continue

        # Regular paragraph
        close_itemize()
        out_body.append(md_inline_to_tex(line) + "\n")
        i += 1

    close_itemize()

    preamble = r"""\documentclass[13pt,a4paper]{extarticle}

% --- Tiếng Việt chuẩn Overleaf pdfLaTeX (T5 + babel) ---
\usepackage[utf8]{inputenc}
\usepackage[T5]{fontenc}
\usepackage[vietnamese]{babel}

% --- Căn lề chuẩn mẫu HUIT (trên 2cm, dưới 2cm, trái 3cm, phải 2cm) ---
\usepackage[a4paper,top=2.0cm,bottom=2.0cm,left=3.0cm,right=2.0cm,headheight=16pt]{geometry}
\usepackage{setspace}
\onehalfspacing
\usepackage{indentfirst}
\setlength{\parindent}{1.0cm}
\setlength{\parskip}{4pt}

% --- Toán, Bảng, Hình, Khung bìa & Header/Footer ---
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{float}
\usepackage{caption}
\usepackage{fancyhdr}
\usepackage{tikz}
\usepackage{microtype}
\usepackage[hidelinks]{hyperref}

\graphicspath{{figures/}}
\captionsetup{font={small,it},labelfont=bf}
\renewcommand{\contentsname}{MỤC LỤC}
\renewcommand{\listtablename}{DANH MỤC BẢNG BIỂU}
\renewcommand{\listfigurename}{DANH MỤC HÌNH ẢNH}
\renewcommand{\tablename}{Bảng}
\renewcommand{\figurename}{Hình}

% --- Header / Footer cho phần nội dung ---
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\bfseries Tiểu luận: Attr-BiModGNN trên đồ thị hai phía}
\fancyhead[R]{\small\bfseries Khoa Công nghệ Thông tin}
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.5pt}
\renewcommand{\footrulewidth}{0pt}

\begin{document}

% ==================== TRANG BÌA (MẪU HUIT) ====================
\begin{titlepage}
\thispagestyle{empty}
\begin{tikzpicture}[remember picture, overlay]
  \draw[line width=2.2pt, color=blue!40!black]
    ([xshift=2.2cm,yshift=-1.4cm]current page.north west)
    rectangle
    ([xshift=-1.4cm,yshift=1.4cm]current page.south east);
  \draw[line width=0.7pt, color=blue!40!black]
    ([xshift=2.38cm,yshift=-1.58cm]current page.north west)
    rectangle
    ([xshift=-1.58cm,yshift=1.58cm]current page.south east);
\end{tikzpicture}

\begin{center}
  {\bfseries BỘ CÔNG THƯƠNG}\\[2pt]
  {\bfseries TRƯỜNG ĐẠI HỌC CÔNG THƯƠNG TP. HỒ CHÍ MINH}\\[2pt]
  {\bfseries KHOA CÔNG NGHỆ THÔNG TIN}\\[6pt]
  \rule{5cm}{0.6pt}\\[1.0cm]

  \includegraphics[width=3.6cm]{huit_logo.png}\\[1.2cm]

  {\LARGE\bfseries TIỂU LUẬN SAU ĐẠI HỌC}\\[1.2cm]
\end{center}

\noindent{\bfseries ĐỀ TÀI:}\\[0.4cm]
\begin{center}
  {\Large\bfseries
    PHÁT HIỆN CỘNG ĐỒNG TRỰC TIẾP TRÊN ĐỒ THỊ HAI PHÍA\\
    CÓ THUỘC TÍNH BẰNG MẠNG NƠ-RON ĐỒ THỊ TỐI ƯU\\
    BIPARTITE MODULARITY KHẢ VI (ATTR-BIMODGNN):\\
    THIẾT KẾ VÀ ĐÁNH GIÁ PHẢN BIỆN
  }
\end{center}

\vspace{1.8cm}
\hspace*{3.2cm}\begin{minipage}{10.5cm}
  \bfseries
  GVHD: [Họ và tên giảng viên hướng dẫn]\\[8pt]
  HVTH: [Họ và tên học viên]\\[8pt]
  MSHV: [Mã số học viên]
\end{minipage}

\vfill
\begin{center}
  {\bfseries TP. HỒ CHÍ MINH, THÁNG 12 NĂM 2026}
\end{center}
\end{titlepage}

% ==================== PHẦN ĐẦU (ĐÁNH SỐ LA MÃ) ====================
\pagenumbering{roman}
\clearpage
\tableofcontents

\clearpage
\addcontentsline{toc}{section}{DANH MỤC BẢNG BIỂU}
\listoftables

\clearpage
\addcontentsline{toc}{section}{DANH MỤC HÌNH ẢNH}
\listoffigures

\clearpage
\section*{DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT}
\addcontentsline{toc}{section}{DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT}
"""

    full_tex = (
        preamble
        + sym_tex
        + "\n\\clearpage\n\\pagenumbering{arabic}\n\\section*{TÓM TẮT}\n\\addcontentsline{toc}{section}{TÓM TẮT}\n\n"
        + abs_tex
        + "\n\\clearpage\n"
        + "\n".join(out_body)
        + "\n\\end{document}\n"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_out = OUT_DIR / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text(full_tex, encoding="utf-8")

    # Copy all referenced images
    imgs = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", full_tex)
    for im in sorted(set(imgs)):
        src = FIG_SRC / im
        assert src.exists(), f"Missing image: {src}"
        shutil.copy2(src, fig_out / im)

    # Automated LaTeX integrity checks
    forbidden = [c for c in "αβτμσε√·⊙≤≥≈∈⊆≠−±→×‖" if c in full_tex]
    begins = re.findall(r"\\begin\{([^}]+)\}", full_tex)
    ends = re.findall(r"\\end\{([^}]+)\}", full_tex)
    assert not forbidden, f"Unconverted Unicode math chars: {forbidden}"
    assert sorted(begins) == sorted(ends), f"Unbalanced envs: {len(begins)} vs {len(ends)}"

    # Create Overleaf zip (root-level main.tex + figures/*)
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT_DIR).as_posix())

    print(f"Generated: {OUT_TEX} ({OUT_TEX.stat().st_size:,} bytes)")
    print(f"Tables: {table_idx} (+1 symbols longtable) | Figures: {fig_idx} (+1 logo) | Envs balanced: {len(begins)}/{len(ends)}")
    print(f"Forbidden Unicode math chars: {len(forbidden)}")
    print(f"Overleaf ZIP: {OUT_ZIP} ({OUT_ZIP.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_latex()
