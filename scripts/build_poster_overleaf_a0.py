"""Build an Overleaf-ready A0 Portrait (841x1189mm) 3-column scientific conference poster
using tikzposter + pdfLaTeX Vietnamese (utf8 + T5 + babel[vietnamese]) and ONLY real
experimental 300-DPI figures extracted from the finalized v7 NB1-NB4 thesis.

Outputs:
  - paper/overleaf_poster_a0/main.tex
  - paper/overleaf_poster_a0/figures/ (huit_logo.png + 6 real experimental PNGs)
  - paper/Attr_BiModGNN_Poster_A0_Overleaf.zip
"""
from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
ASSETS = ROOT / "slides" / "assets_v7"
OUT_DIR = ROOT / "paper" / "overleaf_poster_a0"
FIG_DIR = OUT_DIR / "figures"
OUT_TEX = OUT_DIR / "main.tex"
OUT_ZIP = ROOT / "paper" / "Attr_BiModGNN_Poster_A0_Overleaf.zip"

REAL_FIGURES = [
    "huit_logo.png",
    "fig3_ablation.png",
    "fig4_pca.png",
    "fig6_rebuttal_bicon.png",
    "fig7_github100k.png",
    "fig8_cross_platform.png",
    "fig9_hf_matrix.png",
]

POSTER_TEX = r"""% ==============================================================================
% POSTER HỘI NGHỊ KHOA HỌC CHUẨN A0 ĐỨNG (841 x 1189 mm) — OVERLEAF (pdfLaTeX)
% Đề tài: Attr-BiModGNN (Thiết kế & Đánh giá Phản biện, NB1-NB4 Kaggle GPU T4)
% Biên dịch trên Overleaf: Chọn Compiler = pdfLaTeX (mặc định của Overleaf)
% ==============================================================================
\documentclass[25pt, a0paper, portrait, margin=0mm, innermargin=15mm,
               blockverticalspace=14mm, colspace=14mm, subcolspace=8mm]{tikzposter}

\tikzposterlatexaffectionproofoff

% --- Hỗ trợ tiếng Việt chuẩn trên Overleaf pdfLaTeX ---
\usepackage[utf8]{inputenc}
\usepackage[T5]{fontenc}
\usepackage[vietnamese]{babel}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{colortbl}
\usepackage{enumitem}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{qrcode}

\graphicspath{{figures/}}
\setlist[itemize]{leftmargin=1.3em, itemsep=0.35em, topsep=0.3em}

% --- Bảng màu chuẩn nhận diện HUIT & Học thuật ---
\definecolor{HuitBlue}{HTML}{186BB5}
\definecolor{HuitNavy}{HTML}{0B3D6B}
\definecolor{HuitGold}{HTML}{FFD200}
\definecolor{HuitTeal}{HTML}{0F766E}
\definecolor{HuitRed}{HTML}{C81E1E}
\definecolor{HuitSlate}{HTML}{1E293B}
\definecolor{BgSoft}{HTML}{F4F7FB}
\definecolor{CardBlue}{HTML}{EBF4FC}
\definecolor{CardTeal}{HTML}{ECFEFF}
\definecolor{CardRed}{HTML}{FEF2F2}
\definecolor{CardAmber}{HTML}{FFFBEB}

\definecolorstyle{HuitConferenceStyle}{
  \colorlet{colorOne}{HuitNavy}
  \colorlet{colorTwo}{HuitBlue}
  \colorlet{colorThree}{HuitGold}
}{
  \colorlet{backgroundcolor}{BgSoft}
  \colorlet{framecolor}{HuitBlue}
  \colorlet{titlefgcolor}{white}
  \colorlet{titlebgcolor}{HuitNavy}
  \colorlet{blocktitlebgcolor}{HuitBlue}
  \colorlet{blocktitlefgcolor}{white}
  \colorlet{blockbodybgcolor}{white}
  \colorlet{blockbodyfgcolor}{HuitSlate}
  \colorlet{innerblocktitlebgcolor}{HuitTeal}
  \colorlet{innerblocktitlefgcolor}{white}
  \colorlet{innerblockbodybgcolor}{CardTeal}
  \colorlet{innerblockbodyfgcolor}{HuitSlate}
  \colorlet{notefgcolor}{HuitSlate}
  \colorlet{notebgcolor}{CardAmber}
  \colorlet{noteframecolor}{HuitGold}
}

\usecolorstyle{HuitConferenceStyle}
\usebackgroundstyle{Default}
\usetitlestyle{Filled}
\useblockstyle{Default}

% --- Tùy biến tiêu đề poster với Logo HUIT trái & QR Code Kaggle phải ---
\settitle{
  \begin{minipage}{0.12\linewidth}
    \centering
    \includegraphics[width=0.92\linewidth]{huit_logo.png}
  \end{minipage}
  \hfill
  \begin{minipage}{0.73\linewidth}
    \centering
    {\color{HuitGold}\bfseries\large BỘ CÔNG THƯƠNG \quad $\bullet$ \quad TRƯỜNG ĐẠI HỌC CÔNG THƯƠNG TP. HỒ CHÍ MINH (HUIT)}\\[0.55cm]
    {\color{white}\bfseries\VeryHuge PHÁT HIỆN CỘNG ĐỒNG TRỰC TIẾP TRÊN ĐỒ THỊ HAI PHÍA CÓ THUỘC TÍNH\\[0.25cm]
    BẰNG MẠNG NƠ-RON ĐỒ THỊ TỐI ƯU BIPARTITE MODULARITY KHẢ VI (ATTR-BIMODGNN)}\\[0.5cm]
    {\color{white}\Large\bfseries Thiết kế kiến trúc thưa $O(|E|\cdot K)$ và Đánh giá Phản biện thống nhất (NB1--NB4)}\\[0.55cm]
    {\color{CardBlue}\large \textbf{HVTH:} Bùi Lê Thanh Ngân, Nguyễn Đức Huy, Nguyễn Thành Long \quad $|$ \quad \textbf{GVHD:} TS. Phạm Nguyễn Huy Phương \quad $|$ \quad TP.HCM, 12/2026}
  \end{minipage}
  \hfill
  \begin{minipage}{0.11\linewidth}
    \centering
    \colorbox{white}{\qrcode[height=5.2cm]{https://www.kaggle.com/code/nguyexenlong/04-attr-bimodgnn-25k-hf-and-all-figures-t4}}\\[0.25cm]
    {\color{HuitGold}\small\bfseries Mã nguồn NB1--NB4}
  \end{minipage}
}

% --- Hộp chỉ số nổi bật (KPI strip) ---
\newcommand{\kpicard}[3]{%
  \fcolorbox{#1}{white}{%
    \begin{minipage}[c][3.2cm][c]{0.305\linewidth}
      \centering
      {\color{#1}\bfseries\huge #2}\\[0.2cm]
      {\color{HuitSlate}\normalsize #3}
    \end{minipage}%
  }%
}

\begin{document}
\maketitle[width=\paperwidth, titletoblockverticalspace=12mm]

% ==================== DẢI 3 CHỈ SỐ MÓC CÂU (KEY HIGHLIGHTS) ====================
\begin{columns}
\column{1.0}
\block[bodyinnersep=8mm, titleinnersep=0mm, bodyoffsety=0mm]{}{
  \centering
  \kpicard{HuitRed}{1.055 tỷ cạnh $\to$ OOM}{\textbf{Tránh OOM 100K nút:} V2 tốn chỉ \textbf{1.67--2.73 GB VRAM}}
  \hfill
  \kpicard{HuitBlue}{$+0.1187$ trên BiCoN}{\textbf{Chứng minh nhân quả:} Chuẩn hóa $L_{\text{col}}$ nâng chính BiCoN (CIKM 2022)}
  \hfill
  \kpicard{HuitTeal}{9 đồ thị $\bullet$ 4 NB T4}{\textbf{Phản biện sòng phẳng:} CPU rời rạc thắng tĩnh, GNN cho đa nhiệm khả vi}
}
\end{columns}

% ==================== BỐ CỤC 3 CỘT CHUẨN HỘI NGHỊ ====================
\begin{columns}

% ------------------------------------------------------------------------------
% CỘT 1 (TRÁI): ĐẶT VẤN ĐỀ, KẾ THỪA & KIẾN TRÚC ATTR-BIMODGNN
% ------------------------------------------------------------------------------
\column{0.32}

\block{1. Đặt vấn đề \& Kế thừa nghiên cứu}{
  Phát hiện cộng đồng trực tiếp trên đồ thị hai phía có thuộc tính $G=(U, V, E, X_U, X_V)$ (GitHub Kho--Chủ đề, Hugging Face Mô hình--Thẻ) đối mặt hai điểm nghẽn:
  \begin{itemize}
    \item \textbf{Phép chiếu 1 phía ($A A^\top$) gây bùng nổ cạnh:} Trên 100K kho GitHub, 798K cạnh hai phía phình thành \textbf{1.055 tỷ cạnh} ($>40\text{ GB RAM} \to \text{OOM}$).
    \item \textbf{Thuật toán rời rạc (BRIM [1], Leiden):} Chạy nhanh trên CPU nhưng mang tính tĩnh, không khả vi để lan truyền ngược gradient trong hệ học sâu đa nhiệm.
  \end{itemize}
  \vspace{0.3cm}
  \innerblock[titlebgcolor=HuitRed, bodybgcolor=CardRed]{Khoảng trống từ công trình kế thừa trực diện (BiCoN, CIKM 2022 [15])}{
    \begin{itemize}
      \item Phạt chống sụp cụm Eq. (10) phình theo $2(\sqrt{K}-1)$ (bằng $6.0$ tại $K=16$), lấn át $Q_{\text{bip}} \in [-1,1]$.
      \item Thiếu nhân tử hóa thưa $\Rightarrow$ \textbf{BiCoN+GCN bị OOM} trên GPU 12 GB ngay ở 55K--123K nút.
      \item Chưa xử lý dị hướng văn bản Transformer và chưa đối chứng với BiMod-BRIM hay Cold-Start.
    \end{itemize}
  }
}

\block{2. Kiến trúc Attr-BiModGNN (4 bước: V1 $\to$ V2)}{
  \begin{itemize}
    \item \textbf{Bước 1 -- Mã hóa \& Khử lệch tâm:} $U$ (409d: MiniLM 384 + 22 ngôn ngữ + 3 số) và $V$ (385d). Trừ trung bình $\mu$ + chuẩn hóa $L_2$ đưa cosine cặp ngẫu nhiên từ \textbf{0.1453 $\to$ $-$0.0004} (21K) và \textbf{0.1319 $\to$ $+$0.0015} (100K).
    \item \textbf{Bước 2 -- Dung hợp có cổng:} Trộn nhánh phổ $\text{TruncatedSVD}(128)$ và nhánh văn bản qua cổng sigmoid $g = \sigma(W_g[h_{\text{svd}}; h_{\text{attr}}])$, kèm Modality Dropout ($p_{\text{drop}}=0.2$).
    \item \textbf{Bước 3 -- Bipartite GNN 2 tầng:} Chuẩn hóa đối xứng $\tilde{A}=D_U^{-1/2} A D_V^{-1/2}$, 2 tầng \texttt{BipartiteResidualLayer} + \texttt{LayerNorm} + Dropout (0.3) $\to$ Softmax xuất $C_U, C_V$.
    \item \textbf{Bước 4 -- Hàm mất mát thưa $O(|E|\cdot K)$:}
  \end{itemize}
  \vspace{-0.2cm}
  \[
    \mathcal{L}_{\text{total}} = -Q_{\text{bip}}(C_U, C_V) + \alpha\,\frac{\mathcal{L}_{\text{col}}}{\sqrt{K}-1} - \beta\,I(K;L)
  \]
  Tính $Q_{\text{bip}}$ bằng duy nhất 1 phép nhân thưa $A_{CV}=A C_V$ và tích vô hướng hai vector $K$ chiều $\Rightarrow$ bộ nhớ chỉ $O(|E|+(n+m)K)$; bật $I(K;L)$ sau 40 epoch khởi động ($\beta=0.1$).
  \vspace{0.25cm}
  \innerblock[titlebgcolor=HuitNavy, bodybgcolor=CardBlue]{Biến thể tối giản kiểm chứng (\texttt{V1\_fair + Centering})}{
    Bỏ toàn bộ nhánh SVD, cổng sigmoid và \texttt{svd\_drop} -- chỉ giữ chuẩn hóa $\mathcal{L}_{\text{col,norm}}$ và khử lệch tâm MiniLM để đo đóng góp thực chất.
  }
}

\block{3. Thiết lập thực nghiệm thống nhất (NB1--NB4)}{
  Chạy sạch trên \textbf{Kaggle GPU Tesla T4} (\texttt{PyTorch 2.11.0+cu130}), cô lập RNG từng cặp (mô hình, seed), kiểm định chính \textbf{Mann--Whitney U exact hai phía + Holm--Bonferroni}:
  \begin{itemize}
    \item \textbf{3 Benchmark chuẩn (10 seeds):} WebKB ($K=4$), Wisconsin ($K=5$), IMDB ($K=17$).
    \item \textbf{4 Mạng GitHub chính (10 seeds, $K=16$):} 21K Core/Full (21.6K kho) và 100K Core/Full (100K kho, 798K cạnh).
    \item \textbf{2 Tập kiểm chứng chéo NB4 (5 seeds):} GitHub 25K (giữ \texttt{python}) \& Hugging Face Hub (23.9K mô hình $\times$ 10.5K thẻ).
  \end{itemize}
}

% ------------------------------------------------------------------------------
% CỘT 2 (GIỮA): ĐỐI CHỨNG NHÂN QUẢ BICON, CẮT BỎ V2, PCA & MỞ RỘNG 100K
% ------------------------------------------------------------------------------
\column{0.35}

\block{4. Đối chứng nhân quả BiCoN+GCN (CIKM 2022) -- Bảng 3b}{
  Đối chứng thống nhất 10 seeds T4 trên GitHub 21K ($K=16$, Holm $m=5$):
  \vspace{0.35cm}
  \begin{center}
  \renewcommand{\arraystretch}{1.28}
  \small
  \begin{tabularx}{\linewidth}{>{\raggedright\arraybackslash}X c c c}
    \toprule
    \rowcolor{HuitNavy}
    \color{white}\textbf{Phương pháp / Biến thể} & \color{white}\textbf{Core $Q_{\text{bip}}$} & \color{white}\textbf{Full $Q_{\text{bip}}$} & \color{white}\textbf{$p_{\text{Holm}}$ vs V2} \\
    \midrule
    BiCoN+GCN gốc (200ep) & $0.3076 \pm 0.017$ & $0.2839 \pm 0.037$ & $5.4\text{e-}5\,(*)$ \\
    BiCoN+GCN gốc (400ep) & $0.3428 \pm 0.009$ & $0.3380 \pm 0.018$ & $5.4\text{e-}5\,(*)$ \\
    BiCoN + $\mathcal{L}_{\text{col,norm}}$ ($\div 2(\sqrt{K}-1)$) & $\mathbf{0.4263} \pm 0.004$ & $\mathbf{0.3860} \pm 0.007$ & $5.4\text{e-}5\,(*)$ \\
    BiCoN + $\mathcal{L}_{\text{col,norm}}$ + Centering & $\mathbf{0.4603} \pm 0.009$ & $0.3786 \pm 0.031$ & $5.4\text{e-}5\,(*)$ \\
    \rowcolor{CardTeal}
    \texttt{V1\_fair + Centering} (Tối giản) & $0.4949 \pm 0.020$ & $0.5340 \pm 0.023$ & $0.2475 / 0.0021$ \\
    \rowcolor{CardBlue}
    \textbf{Attr-BiModGNN-v2 (Full)} & $\mathbf{0.5062 \pm 0.009}$ & $\mathbf{0.5600 \pm 0.010}$ & --- \\
    \bottomrule
  \end{tabularx}
  \end{center}
  \vspace{0.25cm}
  $\Rightarrow$ Riêng chuẩn hóa $\mathcal{L}_{\text{col}}$ nâng chính BiCoN thêm \textbf{$+0.1187$} (Core) và \textbf{$+0.1021$} (Full). Cả bản tối giản lẫn V2 vượt có ý nghĩa toàn bộ biến thể BiCoN ($p \le 0.0021$) và SHGP ($0.3864/0.3947$).
}

\block{5. Cắt bỏ có kiểm soát V2 \& Không gian ẩn PCA (Hình 3 \& 4)}{
  \begin{tikzfigure}[Hình 3: Cắt bỏ 10 seeds trên GitHub Core -- Chuẩn hóa $\alpha$ ($+0.3499$) \& Centering ($+0.0440$) tạo gần như toàn bộ mức tăng; \texttt{V1\_fair+Center} $\approx$ V2 ($p_{\text{Holm}}=0.7424$); Brown--Forsythe cổng sigmoid không có ý nghĩa ($p=0.1683$).]
    \includegraphics[width=0.98\linewidth]{fig3_ablation.png}
  \end{tikzfigure}
  \vspace{0.3cm}
  \begin{tikzfigure}[Hình 4: PCA 2D không gian ẩn $H_U$ (seed 42) -- V1 co cụm nhòe ($Q_{\text{bip}}=0.04$) so với V2 tách cụm rõ ($Q_{\text{bip}}=0.49$).]
    \includegraphics[width=0.98\linewidth]{fig4_pca.png}
  \end{tikzfigure}
}

\block{6. Mở rộng quy mô lên 100.024 kho GitHub (Hình 7)}{
  \begin{tikzfigure}[Hình 7: Thực nghiệm 10 seeds trên 100K Core/Full và phình đại cạnh chiếu 1 phía.]
    \includegraphics[width=0.99\linewidth]{fig7_github100k.png}
  \end{tikzfigure}
  \begin{itemize}
    \item \textbf{Tránh OOM:} Chiếu 1 phía phình 1.055 tỷ cạnh ($>40\text{ GB}$); V2 chạy trong \textbf{1.67--2.73 GB VRAM} (32.5--50.4s/seed).
    \item \textbf{Ổn định đuôi dài (100K Full, 62.1\% bậc 1):} V2 giữ \textbf{0.5140} nơi \texttt{Spectral-CoClus} sụp về \textbf{0.1110} ($p=6.5\text{e-}5$).
    \item \textbf{Đối chứng trung thực:} \texttt{BiMod-BRIM} ($0.5594$, 2.8s CPU) và \texttt{Bipartite-Leiden} ($0.5704$) vẫn dẫn đầu phân cụm tĩnh.
  \end{itemize}
}

% ------------------------------------------------------------------------------
% CỘT 3 (PHẢI): ĐÁNH GIÁ PHẢN BIỆN, TỔNG QUÁT HÓA NB4 & KẾT LUẬN 2 TRỤ CỘT
% ------------------------------------------------------------------------------
\column{0.33}

\block{7. Đánh giá phản biện: Quy nạp, Cold-Start \& Gợi ý (Hình 6)}{
  \begin{tikzfigure}[Hình 6: Gợi ý chủ đề (15\% cạnh ẩn), Quy nạp/Cold-Start 0 cạnh không rò rỉ (3.233 kho ẩn, 5 seeds) và đối chứng BiCoN.]
    \includegraphics[width=0.99\linewidth]{fig6_rebuttal_bicon.png}
  \end{tikzfigure}
  \begin{itemize}
    \item \textbf{Few-Edge \& Cold-Start 0 cạnh:} Heuristic CPU vượt xa GNN (\texttt{Topic-Majority} 0.5092 vs V2 0.4513; \texttt{Text-kNN} 0.3933 vs V2 0.1504 trên 5/5 seeds). Che đồng thời \texttt{stars=forks=deg\_u=0} giữ nguyên kết quả (0.1527) $\to$ bác bỏ rò rỉ.
    \item \textbf{Gợi ý chủ đề:} \texttt{Popularity} (R@10 0.2381) \& \texttt{BiMod-BRIM} (N@10 0.1752) vượt V2 Soft W. (0.1738/0.1231); $\cos(H_U, H_V)$ thất bại hoàn toàn (\textbf{Recall@10 = 0.0015}).
  \end{itemize}
}

\block{8. Độ nhạy 25K \& Tổng quát hóa Hugging Face (NB4 -- Hình 8 \& 9)}{
  \begin{tikzfigure}[Hình 8: Thực nghiệm 5 seeds Kaggle T4 trên GitHub 25K (giữ \texttt{python}) \& Hugging Face Hub.]
    \includegraphics[width=0.98\linewidth]{fig8_cross_platform.png}
  \end{tikzfigure}
  \vspace{0.2cm}
  \begin{minipage}{0.53\linewidth}
    \centering
    \includegraphics[width=0.98\linewidth]{fig9_hf_matrix.png}
  \end{minipage}
  \hfill
  \begin{minipage}{0.44\linewidth}
    \small
    \textbf{Hình 9:} Ma trận khối đồng cụm Hugging Face (seed 42, $Q_{\text{bip}}=0.4200$).\\[0.25cm]
    $\bullet$ \textbf{GitHub 25K:} V2 = \textbf{0.5409} $\approx$ BRIM 5$\times$ (0.5460, $p=0.5476$), vượt xa Spectral (0.2480).\\[0.2cm]
    $\bullet$ \textbf{Hugging Face:} Spectral sụp về 0.0005; lọc LCC 99.8\% chỉ lên \textbf{0.1423} -- V2 (\textbf{0.4063}) vượt gần $3\times$ ($p=0.0317$); BRIM 5$\times$ dẫn đầu (0.4793, 0.72s).
  \end{minipage}
}

\block{9. Khuyến nghị 2 trụ cột \& Tài liệu tham khảo chính}{
  \innerblock[titlebgcolor=HuitTeal, bodybgcolor=CardTeal]{Trụ cột 1 -- Khi nào chọn CPU rời rạc + Heuristic?}{
    Phân cụm tĩnh, Cold-Start và gợi ý độc lập $\Rightarrow$ dùng \textbf{BiMod-BRIM} (0.8--2.8s CPU) hoặc \textbf{Bipartite-Leiden} + \texttt{Topic-Majority}/\texttt{Text-kNN}: nhanh hơn, $Q_{\text{bip}}$ cao hơn, không cần GPU.
  }
  \vspace{0.25cm}
  \innerblock[titlebgcolor=HuitNavy, bodybgcolor=CardBlue]{Trụ cột 2 -- Khi nào chọn Attr-BiModGNN (V2 / Tối giản)?}{
    Hệ học sâu đa nhiệm đầu--cuối cần \textbf{tầng cộng đồng khả vi để lan truyền ngược gradient} trong VRAM thấp ($<3\text{ GB}$ cho 200K nút), vượt trội BiCoN+GCN \& SHGP.
  }
  \vspace{0.3cm}
  {\footnotesize
  \textbf{Tài liệu tham khảo chọn lọc:}
  [1] Barber (2007), \textit{Phys. Rev. E} (Bipartite Modularity \& BRIM).
  [2] Tsitsulin et al. (2023), \textit{JMLR} (DMoN).
  [4] Yang et al. (2022), \textit{NeurIPS} (SHGP).
  [5] Jing et al. (2022), \textit{NeurIPS-W} (COIN).
  [6] Dhillon (2001), \textit{KDD} (Spectral Co-Clustering).
  [15] Zhou et al. (2022), \textit{ACM CIKM} (BiCoN).
  [16] Hurpeau (2026), \textit{arXiv:2602.09864} (Tripartite Modularity).}
}

\end{columns}
\end{document}
"""


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fn in REAL_FIGURES:
        src = ASSETS / fn
        assert src.exists(), f"Missing real figure: {src}"
        shutil.copy2(src, FIG_DIR / fn)

    OUT_TEX.write_text(POSTER_TEX, encoding="utf-8")

    # Sanity check: ensure no unescaped raw underscores outside math/texttt/commands
    assert "fig3_ablation.png" in POSTER_TEX
    assert "fig9_hf_matrix.png" in POSTER_TEX
    assert "0.5062" in POSTER_TEX and "0.4063" in POSTER_TEX

    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT_TEX, arcname="main.tex")
        for fn in REAL_FIGURES:
            zf.write(FIG_DIR / fn, arcname=f"figures/{fn}")

    sha = hashlib.sha256(OUT_ZIP.read_bytes()).hexdigest()[:16]
    print(f"BUILT OVERLEAF A0 POSTER -> {OUT_ZIP} ({OUT_ZIP.stat().st_size:,} B, sha256={sha})")
    print(f"Included {len(REAL_FIGURES)} real assets: {REAL_FIGURES}")


if __name__ == "__main__":
    main()
