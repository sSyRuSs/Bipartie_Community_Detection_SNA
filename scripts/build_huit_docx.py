"""Build a HUIT graduate-essay Word (.docx) report matching the user's template."""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
MD_PATH = ROOT / "paper" / "tieu_luan_attr_bimodgnn.md"
OUT_DOCX = ROOT / "paper" / "Tieu_luan_Attr_BiModGNN_HUIT.docx"
TEMPLATE_DOCX = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\6eb8de3c-8b1e-487c-a2b2-68b40c86623e"
    r"\.user_uploaded\media_1795419557885_065ae52f.docx"
)
LOGO_OUT = ROOT / "paper" / "figures" / "huit_logo.png"

FONT_NAME = "Times New Roman"
NAVY_HEX = "1F3864"
HEADER_SHADE = "D9E2F3"
ALT_SHADE = "F7F9FC"


def extract_logo() -> Path | None:
    if LOGO_OUT.exists():
        return LOGO_OUT
    if not TEMPLATE_DOCX.exists():
        return None
    with zipfile.ZipFile(TEMPLATE_DOCX) as z:
        for name in z.namelist():
            if name.startswith("word/media/") and name.lower().endswith((".png", ".jpg", ".jpeg")):
                LOGO_OUT.parent.mkdir(parents=True, exist_ok=True)
                LOGO_OUT.write_bytes(z.read(name))
                return LOGO_OUT
    return None


def set_run_font(run, size_pt: float, bold: bool = False, italic: bool = False, color: RGBColor | None = None):
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), FONT_NAME)


def clean_math_for_docx(text: str) -> str:
    """Convert simple inline LaTeX spans ($...$) to clean Unicode for Times New Roman."""
    repls = [
        (r"\cdot", "·"),
        (r"\odot", "⊙"),
        (r"\times", "×"),
        (r"\to", "→"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\approx", "≈"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\tau", "τ"),
        (r"\mu", "μ"),
        (r"\sigma", "σ"),
        (r"\varepsilon", "ε"),
        (r"\epsilon", "ε"),
        (r"\sqrt{K}", "√K"),
        (r"\sqrt{4}", "√4"),
        (r"\sqrt{17}", "√17"),
        (r"\tilde{A}", "Ã"),
        (r"\mathbf{1}", "1"),
        (r"\mathbb{R}", "R"),
        (r"\Sigma", "Σ"),
        (r"\sum_{i \in c} e_i", "Σ_{i∈c} e_i"),
        (r"\sum", "Σ"),
        (r"\in", "∈"),
        (r"\subseteq", "⊆"),
        (r"\pm", "±"),
        (r"\cos", "cos"),
        (r"\ln", "ln"),
        (r"\log", "log"),
        (r"\top", "T"),
        (r"\mathcal{L}", "L"),
        (r"\_", "_"),
        (r"_{", "_"),
        (r"^{", "^"),
        (r"\|", "‖"),
    ]
    def _conv(m):
        s = m.group(1)
        s = re.sub(r"\\text\{([^}]+)\}", r"\1", s)
        for a, b in repls:
            s = s.replace(a, b)
        s = s.replace("{", "").replace("}", "")
        return s
    return re.sub(r"\$([^$]+)\$", _conv, text)


def _protect_sig_stars(text: str) -> str:
    return re.sub(r"\((\*{1,3})\)", lambda m: "(" + "\x01" * len(m.group(1)) + ")", text)


def add_inline_formatted_runs(p, text: str, size_pt: float = 14.0, base_bold: bool = False, base_italic: bool = False):
    """Parse **bold**, *italic*, and `code` cleanly into Times New Roman runs while preserving (*)/(**)/(***)."""
    text = text.replace(r"\*", "\x01")
    text = _protect_sig_stars(clean_math_for_docx(text))
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()].replace("\x01", "*").replace("`", ""))
            set_run_font(r, size_pt, bold=base_bold, italic=base_italic)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2].replace("\x01", "*").replace("`", ""))
            set_run_font(r, size_pt, bold=True, italic=base_italic)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1].replace("\x01", "*").replace("`", ""))
            set_run_font(r, size_pt, bold=base_bold, italic=True)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1].replace("\x01", "*"))
            set_run_font(r, size_pt, bold=base_bold, italic=base_italic)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:].replace("\x01", "*").replace("`", ""))
        set_run_font(r, size_pt, bold=base_bold, italic=base_italic)


def configure_a4_margins(section):
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)


def add_cover_page_border(section):
    sectPr = section._sectPr
    pgBorders = OxmlElement("w:pgBorders")
    for side in ("top", "left", "bottom", "right"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "thickThinMediumGap")
        b.set(qn("w:color"), NAVY_HEX)
        b.set(qn("w:sz"), "24")
        b.set(qn("w:space"), "24")
        pgBorders.append(b)
    sectPr.append(pgBorders)


def set_header(section, left_text: str, right_text: str):
    section.header.is_linked_to_previous = False
    p = section.header.paragraphs[0]
    p.text = ""
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:color="000000" w:sz="6" w:space="1"/></w:pBdr>'
    )
    pPr.append(pBdr)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)
    r1 = p.add_run(left_text)
    set_run_font(r1, 11.5, bold=True)
    r2 = p.add_run("\t" + right_text)
    set_run_font(r2, 11.5, bold=True)


def set_page_number_footer(section, start_at: int = 1):
    section.footer.is_linked_to_previous = False
    sectPr = section._sectPr
    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:start"), str(start_at))
    sectPr.append(pgNumType)

    p = section.footer.paragraphs[0]
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_begin = p.add_run()
    set_run_font(r_begin, 13.0)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)

    r_instr = p.add_run()
    set_run_font(r_instr, 13.0)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    r_instr._r.append(instr)

    r_sep = p.add_run()
    set_run_font(r_sep, 13.0)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    r_end = p.add_run()
    set_run_font(r_end, 13.0)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=75, right=75):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="44546A"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="44546A"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="8497B0"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="8497B0"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="B4C6E7"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="B4C6E7"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_styled_table(doc: Document, md_lines: list[str], caption: str | None = None, add_trailing_space: bool = True):
    rows = []
    for ln in md_lines:
        safe = ln.strip().replace(r"\|", "\x00")
        parts = [c.strip().replace("\x00", "|") for c in safe.strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in parts):
            continue
        rows.append(parts)
    if not rows:
        return

    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(4)
        cp.paragraph_format.keep_with_next = True
        add_inline_formatted_runs(cp, caption, size_pt=12.5, base_bold=True, base_italic=True)

    ncols = len(rows[0])
    tbl = doc.add_table(rows=len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Fit 16.0 cm usable width comfortably with explicit col widths for wide tables
    font_sz = 9.0 if ncols >= 8 else (9.5 if ncols >= 7 else 10.5)
    col_widths = None
    if ncols == 8:
        col_widths = [Cm(2.4), Cm(2.7), Cm(2.0), Cm(2.0), Cm(1.4), Cm(1.1), Cm(2.2), Cm(2.2)]
    elif ncols == 7:
        col_widths = [Cm(2.8), Cm(3.1), Cm(2.1), Cm(1.7), Cm(2.1), Cm(1.8), Cm(2.4)]

    for r_idx, row_data in enumerate(rows):
        trPr = tbl.rows[r_idx]._tr.get_or_add_trPr()
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        trPr.append(OxmlElement("w:cantSplit"))

        for c_idx, cell_text in enumerate(row_data):
            cell = tbl.cell(r_idx, c_idx)
            if col_widths and c_idx < len(col_widths):
                cell.width = col_widths[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=42, bottom=42, left=50, right=50)
            if r_idx == 0:
                set_cell_shading(cell, HEADER_SHADE)
            elif r_idx % 2 == 0:
                set_cell_shading(cell, ALT_SHADE)

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx <= 1 else WD_ALIGN_PARAGRAPH.CENTER
            add_inline_formatted_runs(p, cell_text, size_pt=font_sz, base_bold=(r_idx == 0))

    if add_trailing_space:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(6)


def add_toc_entry(doc: Document, title: str, level: int, page_hint: str = ""):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2 if level == 1 else 1)
    p.paragraph_format.space_after = Pt(3 if level == 1 else 2)
    p.paragraph_format.line_spacing = 1.25
    if level == 2:
        p.paragraph_format.left_indent = Cm(0.6)
    elif level == 3:
        p.paragraph_format.left_indent = Cm(1.3)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)

    size_pt = 14.0 if level <= 2 else 13.0
    bold = level <= 2
    r1 = p.add_run(title)
    set_run_font(r1, size_pt, bold=bold)
    if page_hint:
        r2 = p.add_run("\t" + page_hint)
        set_run_font(r2, size_pt, bold=bold)


def build_docx():
    md_text = MD_PATH.read_text(encoding="utf-8")
    doc = Document()

    # Configure base Normal & Heading styles
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(14)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    for h_name, sz in (("Heading 1", 14), ("Heading 2", 14), ("Heading 3", 14)):
        st = doc.styles[h_name]
        st.font.name = FONT_NAME
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)

    # ==================== SECTION 1: COVER PAGE ====================
    sec1 = doc.sections[0]
    configure_a4_margins(sec1)
    add_cover_page_border(sec1)

    for text, sz, bold in [
        ("BỘ CÔNG THƯƠNG", 13.0, True),
        ("TRƯỜNG ĐẠI HỌC CÔNG THƯƠNG TP. HỒ CHÍ MINH", 13.0, True),
        ("KHOA CÔNG NGHỆ THÔNG TIN", 13.0, True),
        ("---", 12.0, False),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(text)
        set_run_font(r, sz, bold=bold)

    logo_path = extract_logo()
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.space_after = Pt(12)
    if logo_path and logo_path.exists():
        p_logo.add_run().add_picture(str(logo_path), width=Cm(3.7), height=Cm(3.7))
    else:
        r = p_logo.add_run("[LOGO TRƯỜNG]")
        set_run_font(r, 12.0, italic=True)

    for _ in range(2):
        doc.add_paragraph().paragraph_format.space_after = Pt(4)

    p_type = doc.add_paragraph()
    p_type.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_type.paragraph_format.space_after = Pt(18)
    r = p_type.add_run("TIỂU LUẬN SAU ĐẠI HỌC")
    set_run_font(r, 18.0, bold=True)

    p_lbl = doc.add_paragraph()
    p_lbl.paragraph_format.space_after = Pt(8)
    r = p_lbl.add_run("ĐỀ TÀI:")
    set_run_font(r, 14.0, bold=True)

    for line in [
        "PHÁT HIỆN CỘNG ĐỒNG TRỰC TIẾP TRÊN ĐỒ THỊ HAI PHÍA",
        "CÓ THUỘC TÍNH BẰNG MẠNG NƠ-RON ĐỒ THỊ TỐI ƯU",
        "BIPARTITE MODULARITY KHẢ VI (ATTR-BIMODGNN):",
        "THIẾT KẾ VÀ ĐÁNH GIÁ PHẢN BIỆN",
    ]:
        p_t = doc.add_paragraph()
        p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_t.paragraph_format.space_after = Pt(4)
        p_t.paragraph_format.line_spacing = 1.25
        r = p_t.add_run(line)
        set_run_font(r, 15.5, bold=True)

    for _ in range(3):
        doc.add_paragraph().paragraph_format.space_after = Pt(6)

    for info in [
        "GVHD: [Họ và tên giảng viên hướng dẫn]",
        "HVTH: [Họ và tên học viên]",
        "MSHV: [Mã số học viên]",
    ]:
        p_i = doc.add_paragraph()
        p_i.paragraph_format.left_indent = Cm(4.0)
        p_i.paragraph_format.space_after = Pt(6)
        r = p_i.add_run(info)
        set_run_font(r, 14.0, bold=True)

    for _ in range(5):
        doc.add_paragraph().paragraph_format.space_after = Pt(6)

    p_bot = doc.add_paragraph()
    p_bot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_bot.paragraph_format.space_after = Pt(0)
    r = p_bot.add_run("TP. HỒ CHÍ MINH, THÁNG 12 NĂM 2026")
    set_run_font(r, 14.0, bold=True)

    # Enable auto-updating Word fields (TOC/page numbers) on open
    settings_el = doc.settings.element
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    settings_el.append(upd)

    # ==================== SECTION 2: MỤC LỤC ====================
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_a4_margins(sec2)
    set_header(sec2, "Tiểu luận: Attr-BiModGNN trên đồ thị hai phía", "Khoa Công nghệ Thông tin")
    sec2.footer.is_linked_to_previous = False

    p_toc_title = doc.add_paragraph()
    p_toc_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_toc_title.paragraph_format.space_after = Pt(12)
    r = p_toc_title.add_run("MỤC LỤC")
    set_run_font(r, 15.0, bold=True)

    # Native Word auto-updating TOC field (press F9 or accept Update Fields on open for exact pages)
    p_toc_fld = doc.add_paragraph()
    p_toc_fld.paragraph_format.space_after = Pt(4)
    for fld_type, txt in [("begin", None), (None, ' TOC \\o "1-3" \\h \\z \\u '), ("separate", None), ("end", None)]:
        run = p_toc_fld.add_run()
        set_run_font(run, 13.0)
        if fld_type:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), fld_type)
            run._r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = txt
            run._r.append(it)

    # ---- DANH MỤC BẢNG BIỂU ----
    doc.add_page_break()
    p_lot = doc.add_paragraph()
    p_lot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_lot.paragraph_format.space_after = Pt(12)
    set_run_font(p_lot.add_run("DANH MỤC BẢNG BIỂU"), 15.0, bold=True)

    # Dynamically extract all **Bảng X: ...** captions from Markdown so LOT never drifts
    for m_tb in re.finditer(r"^\*\*(Bảng \d+:.*?)\*\*$", md_text, re.M):
        add_toc_entry(doc, clean_math_for_docx(m_tb.group(1)).replace("`", ""), 3, "")

    # ---- DANH MỤC HÌNH ẢNH ----
    doc.add_page_break()
    p_lof = doc.add_paragraph()
    p_lof.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_lof.paragraph_format.space_after = Pt(12)
    set_run_font(p_lof.add_run("DANH MỤC HÌNH ẢNH"), 15.0, bold=True)

    # Dynamically extract all ![Hình X: ...](...) captions from Markdown so LOF never drifts
    for m_fg in re.finditer(r"^!\[(Hình \d+:.*?)\]\(.*?\)$", md_text, re.M):
        add_toc_entry(doc, clean_math_for_docx(m_fg.group(1)).replace("`", ""), 3, "")

    # ---- DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT ----
    doc.add_page_break()
    p_sym = doc.add_paragraph()
    p_sym.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sym.paragraph_format.space_after = Pt(12)
    set_run_font(p_sym.add_run("DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT"), 15.0, bold=True)

    sym_start = md_text.index("## DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT")
    sym_end = md_text.index("## PHẦN 1: PHẦN MỞ ĐẦU")
    sym_tbl_lines = [
        ln.strip()
        for ln in md_text[sym_start:sym_end].splitlines()
        if ln.strip().startswith("|")
    ]
    if sym_tbl_lines:
        add_styled_table(doc, sym_tbl_lines, caption=None, add_trailing_space=False)

    # ==================== SECTION 3: MAIN CONTENT ====================
    sec3 = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_a4_margins(sec3)
    set_header(sec3, "Tiểu luận: Attr-BiModGNN trên đồ thị hai phía", "Khoa Công nghệ Thông tin")
    set_page_number_footer(sec3, start_at=1)

    # Include TÓM TẮT + PHẦN 1..4 (skip MỤC LỤC block since Section 2 renders formatted TOC)
    abs_start = md_text.index("## TÓM TẮT")
    toc_start = md_text.index("## MỤC LỤC")
    p1_start = md_text.index("## PHẦN 1: PHẦN MỞ ĐẦU")
    body_md = md_text[abs_start:toc_start] + "\n" + md_text[p1_start:]
    lines = body_md.splitlines()

    table_counter = 0
    in_refs = False
    first_h1 = True
    i = 0
    prose_word_counts = []

    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue

        # Standalone table caption line (**Bảng X: ...**)
        if re.match(r"^\*\*Bảng \d+:", line):
            cp = doc.add_paragraph()
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.space_before = Pt(8)
            cp.paragraph_format.space_after = Pt(4)
            cp.paragraph_format.keep_with_next = True
            r = cp.add_run(clean_math_for_docx(line.replace("**", "")).replace("`", ""))
            set_run_font(r, 12.5, bold=True, italic=True)
            i += 1
            continue

        # Markdown table block
        if line.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            table_counter += 1
            add_styled_table(doc, tbl_lines, caption=None)
            continue

        # Image block ![caption](path)
        m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", line)
        if m_img:
            caption, rel_path = m_img.group(1), m_img.group(2)
            img_path = ROOT / "paper" / rel_path
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(3)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(img_path), width=Cm(14.8))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_before = Pt(0)
                p_cap.paragraph_format.space_after = Pt(8)
                r = p_cap.add_run(clean_math_for_docx(caption).replace("`", ""))
                set_run_font(r, 12.5, italic=True)
            i += 1
            continue

        # Headings
        if line.startswith("## "):
            title = line[3:].strip()
            p = doc.add_paragraph(style="Heading 1")
            if not first_h1:
                p.paragraph_format.page_break_before = True
            first_h1 = False
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.5
            r = p.add_run(clean_math_for_docx(title).replace("`", ""))
            set_run_font(r, 14.0, bold=True)
            in_refs = "TÀI LIỆU THAM KHẢO" in title
            i += 1
            continue

        if line.startswith("### "):
            title = line[4:].strip()
            p = doc.add_paragraph(style="Heading 2")
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.keep_with_next = True
            r = p.add_run(clean_math_for_docx(title).replace("`", ""))
            set_run_font(r, 14.0, bold=True)
            i += 1
            continue

        if line.startswith("#### "):
            title = line[5:].strip()
            p = doc.add_paragraph(style="Heading 3")
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.keep_with_next = True
            r = p.add_run(clean_math_for_docx(title).replace("`", ""))
            set_run_font(r, 14.0, bold=True)
            i += 1
            continue

        # Reference entries
        if in_refs and re.match(r"^\[\d+\]\.", line):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-1.0)
            p.paragraph_format.space_after = Pt(6)
            add_inline_formatted_runs(p, line, size_pt=14.0)
            i += 1
            continue

        # Display LaTeX equation lines ($$...$$) with clean Unicode + right-aligned equation number
        if line.startswith("$$") and line.endswith("$$"):
            eq_map = {
                "(1.1)": "Q_bip(C_U, C_V) = (1 / M) · Tr(C_U^T · (A − (d_U · d_V^T) / M) · C_V)",
                "(2.1)": "L_total = L_bmod + α · L_col + β · L_mi",
                "(2.2)": "L_col = 0.5 · [ ((√K / n) · ‖1_n^T · C_U‖_2 − 1) + ((√K / m) · ‖1_m^T · C_V‖_2 − 1) ]",
                "(2.3)": "I(K; L) = Σ_{k=1}^K Σ_{l=1}^K P_KL(k, l) · ln((P_KL(k, l) + ε) / (P_K(k) · P_L(l) + ε))",
            }
            m_tag = re.search(r"\((\d+\.\d+)\)", line)
            tag = f"({m_tag.group(1)})" if m_tag else ""
            eq_txt = eq_map.get(tag, clean_math_for_docx(line.strip("$")).replace("`", ""))
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.35
            p.paragraph_format.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)
            r1 = p.add_run("\t" + eq_txt)
            set_run_font(r1, 13.0, italic=True)
            if tag:
                r2 = p.add_run("\t" + tag)
                set_run_font(r2, 13.0, italic=False)
            i += 1
            continue

        # Standard body prose paragraph (matches template: 14pt TNR, 1.5 spacing, 1.0cm indent, JUSTIFY)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.first_line_indent = Cm(1.0)
        p.paragraph_format.space_after = Pt(6)
        add_inline_formatted_runs(p, line, size_pt=14.0)
        prose_word_counts.append(len(line.split()))
        i += 1

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DOCX
    doc.save(str(out_path))

    # Automated integrity verification on generated DOCX
    all_txt = "\n".join(p.text for p in doc.paragraphs)
    for tbl in doc.tables:
        for row in tbl.rows:
            all_txt += "\n" + " | ".join(c.text for c in row.cells)
    n_bt = all_txt.count("`")
    bad_parens = re.findall(r"[0-9e.-]+\s*\(\)", all_txt)
    refs_found = sorted(set(int(x) for x in re.findall(r"^\[(\d+)\]\.", all_txt, re.M)))
    assert n_bt == 0, f"Found {n_bt} literal backticks in DOCX!"
    assert not bad_parens, f"Found broken empty significance parens: {bad_parens[:5]}"
    assert "Colab L4" not in all_txt, "Stale 'Colab L4' found in DOCX!"
    assert "THÁNG 11 NĂM 2026" not in all_txt, "Stale cover date found in DOCX!"
    assert refs_found == list(range(1, 20)), f"References incomplete: {refs_found}"

    print(f"Saved: {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"Integrity PASS: backticks=0, broken_parens=0, refs=1..19, Tables={len(doc.tables)}, Sections={len(doc.sections)}")


if __name__ == "__main__":
    build_docx()
