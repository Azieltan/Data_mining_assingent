from __future__ import annotations

import csv
import os
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"
LOGO_PATH = ROOT / "report" / "mmu_logo.png"
DOCX_PATH = ROOT / "TT4L_Group10.docx"
PDF_PATH = ROOT / "TT4L_Group10.pdf"

NAVY_HEX = "1B365D"
NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
BLACK_RGB = RGBColor(0x00, 0x00, 0x00)
DARK_RGB = RGBColor(0x11, 0x11, 0x11)
MUTED_RGB = RGBColor(0x44, 0x44, 0x44)
WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)
BANNER_HEX = "EEF3F9"
ALT_ROW_HEX = "F5F7FA"
TOTAL_ROW_HEX = "E8EEF5"
BORDER_HEX = "CBD5E1"
SIG_BG_HEX = "F8FAFC"


def set_run_font(run, name="Times New Roman", size_pt=12, bold=False, italic=False, color=BLACK_RGB):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def set_cell_shading(cell, hex_color: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:shd")):
        tc_pr.remove(old)
    tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def set_cell_margins(cell, top_pt=4, bottom_pt=4, left_pt=5, right_pt=5):
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:tcMar")):
        tc_pr.remove(old)
    tc_mar = OxmlElement("w:tcMar")
    for side, val_pt in (("top", top_pt), ("bottom", bottom_pt), ("left", left_pt), ("right", right_pt)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(int(val_pt * 20)))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def set_table_borders(table, color=BORDER_HEX, sz="4", outer_color=None, none=False):
    tbl_pr = table._tbl.tblPr
    for old in tbl_pr.findall(qn("w:tblBorders")):
        tbl_pr.remove(old)
    if none:
        borders_xml = (
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    else:
        oc = outer_color or color
        borders_xml = (
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{oc}"/>'
            f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{oc}"/>'
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{oc}"/>'
            f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{oc}"/>'
            f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            "</w:tblBorders>"
        )
    tbl_pr.append(parse_xml(borders_xml))


def set_table_fixed_widths(table, col_widths_in: list[float]):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    total_dxa = int(round(sum(col_widths_in) * 1440))
    tbl_pr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        for old in tbl_pr.findall(qn(tag)):
            tbl_pr.remove(old)
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(total_dxa))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_w)
    tbl_layout = OxmlElement("w:tblLayout")
    tbl_layout.set(qn("w:type"), "fixed")
    tbl_pr.append(tbl_layout)

    # Rebuild tblGrid cleanly so Word respects column widths in PDF export
    old_grid = table._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        table._tbl.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for w_in in col_widths_in:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w_in * 1440))))
        new_grid.append(gc)
    tbl_pr.addnext(new_grid)

    for row in table.rows:
        for i, w_in in enumerate(col_widths_in):
            cell = row.cells[i]
            tc_pr = cell._tc.get_or_add_tcPr()
            for old in tc_pr.findall(qn("w:tcW")):
                tc_pr.remove(old)
            tc_w = OxmlElement("w:tcW")
            tc_w.set(qn("w:w"), str(int(round(w_in * 1440))))
            tc_w.set(qn("w:type"), "dxa")
            tc_pr.append(tc_w)


def mark_row_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    for old in tr_pr.findall(qn("w:tblHeader")):
        tr_pr.remove(old)
    tr_pr.append(OxmlElement("w:tblHeader"))


def mark_row_cant_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    for old in tr_pr.findall(qn("w:cantSplit")):
        tr_pr.remove(old)
    tr_pr.append(OxmlElement("w:cantSplit"))


def add_page_number_field(paragraph, size_pt=11):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0

    r_begin = paragraph.add_run()
    set_run_font(r_begin, size_pt=size_pt, color=DARK_RGB)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)

    r_instr = paragraph.add_run()
    set_run_font(r_instr, size_pt=size_pt, color=DARK_RGB)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    r_instr._r.append(instr)

    r_sep = paragraph.add_run()
    set_run_font(r_sep, size_pt=size_pt, color=DARK_RGB)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    r_val = paragraph.add_run("1")
    set_run_font(r_val, size_pt=size_pt, color=DARK_RGB)

    r_end = paragraph.add_run()
    set_run_font(r_end, size_pt=size_pt, color=DARK_RGB)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def add_toc_field(doc: Document):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    r_begin = p.add_run()
    set_run_font(r_begin, size_pt=12)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    fld_begin.set(qn("w:dirty"), "true")
    r_begin._r.append(fld_begin)

    r_instr = p.add_run()
    set_run_font(r_instr, size_pt=12)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-2" \\h \\z \\u '
    r_instr._r.append(instr)

    r_sep = p.add_run()
    set_run_font(r_sep, size_pt=12)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    r_ph = p.add_run("Table of contents will be updated automatically.")
    set_run_font(r_ph, size_pt=11, italic=True, color=MUTED_RGB)

    r_end = p.add_run()
    set_run_font(r_end, size_pt=12)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def add_body_p(doc: Document, text: str, space_after=6, italic=False, bold_prefix: str | None = None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size_pt=12, line_spacing=1.5):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        set_run_font(rp, size_pt=size_pt, bold=True, color=BLACK_RGB)
    r = p.add_run(text)
    set_run_font(r, size_pt=size_pt, italic=italic, color=BLACK_RGB)
    return p


def add_rich_p(doc: Document, segments: list[tuple[str, bool, bool]], space_after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size_pt=12, line_spacing=1.5, left_indent_in=0.0, first_line_indent_in=0.0):
    """segments: list of (text, bold, italic)."""
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    if left_indent_in:
        p.paragraph_format.left_indent = Inches(left_indent_in)
    if first_line_indent_in:
        p.paragraph_format.first_line_indent = Inches(first_line_indent_in)
    for txt, is_bold, is_italic in segments:
        r = p.add_run(txt)
        set_run_font(r, size_pt=size_pt, bold=is_bold, italic=is_italic, color=BLACK_RGB)
    return p


def add_h1(doc: Document, text: str, space_before=14, space_after=6):
    p = doc.add_heading(level=1)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=14, bold=True, color=NAVY_RGB)
    return p


def add_h2(doc: Document, text: str, space_before=10, space_after=4):
    p = doc.add_heading(level=2)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=12, bold=True, color=NAVY_RGB)
    return p


def add_table_title(doc: Document, text: str, space_before=8, space_after=4):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=10.5, bold=True, color=DARK_RGB)
    return p


def add_table_note(doc: Document, text: str, space_after=8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    set_run_font(r, size_pt=9, italic=True, color=MUTED_RGB)
    return p


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_in: list[float],
    header_size_pt=9.0,
    body_size_pt=8.5,
    alignments: list | None = None,
    pad_tb=3.5,
    pad_lr=4.0,
    total_row_last=False,
    bold_cols: set[int] | None = None,
    keep_together=False,
):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    set_table_borders(tbl, color=BORDER_HEX, sz="4", outer_color=NAVY_HEX)

    hdr_row = tbl.rows[0]
    mark_row_header(hdr_row)
    mark_row_cant_split(hdr_row)
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, NAVY_HEX)
        set_cell_margins(cell, top_pt=pad_tb + 0.5, bottom_pt=pad_tb + 0.5, left_pt=pad_lr, right_pt=pad_lr)
        p = cell.paragraphs[0]
        p.alignment = alignments[j] if alignments else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        if keep_together:
            p.paragraph_format.keep_with_next = True
        r = p.add_run(h_text)
        set_run_font(r, size_pt=header_size_pt, bold=True, color=WHITE_RGB)

    for i, r_data in enumerate(rows):
        row = tbl.rows[i + 1]
        mark_row_cant_split(row)
        is_total = total_row_last and (i == len(rows) - 1)
        bg = TOTAL_ROW_HEX if is_total else (ALT_ROW_HEX if i % 2 == 1 else None)
        for j, val in enumerate(r_data):
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP if not is_total else WD_ALIGN_VERTICAL.CENTER
            if bg:
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top_pt=pad_tb, bottom_pt=pad_tb, left_pt=pad_lr, right_pt=pad_lr)
            p = cell.paragraphs[0]
            p.alignment = alignments[j] if alignments else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            if keep_together and i < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            is_bold = is_total or (bold_cols is not None and j in bold_cols)
            r = p.add_run(val)
            set_run_font(r, size_pt=body_size_pt, bold=is_bold, color=BLACK_RGB)

    set_table_fixed_widths(tbl, col_widths_in)
    return tbl


def add_figure(doc: Document, filename: str, caption: str, width_in=6.15):
    img_path = FIG_DIR / filename
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(10)
    p_cap.paragraph_format.line_spacing = 1.15
    rc = p_cap.add_run(caption)
    set_run_font(rc, size_pt=10, italic=True, color=MUTED_RGB)


def configure_styles_and_page(doc: Document):
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    sec.header_distance = Inches(0.5)
    sec.footer_distance = Inches(0.5)
    sec.different_first_page_header_footer = True

    # Clean empty headers and centered PAGE field in main footer
    sec.first_page_header.paragraphs[0].text = ""
    sec.first_page_footer.paragraphs[0].text = ""
    sec.header.paragraphs[0].text = ""
    add_page_number_field(sec.footer.paragraphs[0], size_pt=11)

    # Normal style: OB rules (Times New Roman, 12 pt, 1.5 line spacing, Justified)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK_RGB
    nrpr = normal.element.get_or_add_rPr()
    nrfonts = nrpr.find(qn("w:rFonts"))
    if nrfonts is None:
        nrfonts = OxmlElement("w:rFonts")
        nrpr.insert(0, nrfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        nrfonts.set(qn(attr), "Times New Roman")
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.space_after = Pt(6)

    for lvl, sz in ((1, 14), (2, 12)):
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = NAVY_RGB
        rpr = st.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.insert(0, rf)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(attr), "Times New Roman")

    # Style Word TOC 1 and TOC 2 entries cleanly in Times New Roman
    for toc_name, indent_in, is_bold in (("TOC 1", 0.0, True), ("TOC 2", 0.25, False)):
        if toc_name in doc.styles:
            ts = doc.styles[toc_name]
            ts.font.name = "Times New Roman"
            ts.font.size = Pt(11)
            ts.font.bold = is_bold
            ts.font.color.rgb = BLACK_RGB
            trpr = ts.element.get_or_add_rPr()
            trf = trpr.find(qn("w:rFonts"))
            if trf is None:
                trf = OxmlElement("w:rFonts")
                trpr.insert(0, trf)
            for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                trf.set(qn(attr), "Times New Roman")
            ts.paragraph_format.left_indent = Inches(indent_in)
            ts.paragraph_format.space_before = Pt(1 if is_bold else 0)
            ts.paragraph_format.space_after = Pt(1 if is_bold else 0.5)
            ts.paragraph_format.line_spacing = 1.08

    # Ensure Word updates fields on open as fallback
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        settings.append(upd)


def build_cover_page(doc: Document):
    # Top spacing + official MMU logo
    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.space_before = Pt(8)
    p_logo.paragraph_format.space_after = Pt(10)
    p_logo.paragraph_format.line_spacing = 1.0
    if LOGO_PATH.exists():
        p_logo.add_run().add_picture(str(LOGO_PATH), width=Inches(2.25))

    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.space_after = Pt(2)
    p_uni.paragraph_format.line_spacing = 1.15
    set_run_font(p_uni.add_run("MULTIMEDIA UNIVERSITY (MMU)"), size_pt=13.5, bold=True, color=BLACK_RGB)

    p_fac = doc.add_paragraph()
    p_fac.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fac.paragraph_format.space_after = Pt(12)
    p_fac.paragraph_format.line_spacing = 1.15
    set_run_font(p_fac.add_run("Faculty of Computing and Informatics"), size_pt=12, color=DARK_RGB)

    # Clean light-tint course banner matching SDA report
    banner = doc.add_table(rows=1, cols=1)
    set_table_borders(banner, none=True)
    bcell = banner.rows[0].cells[0]
    set_cell_shading(bcell, BANNER_HEX)
    set_cell_margins(bcell, top_pt=5, bottom_pt=5, left_pt=10, right_pt=10)
    bp = bcell.paragraphs[0]
    bp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    bp.paragraph_format.space_after = Pt(0)
    bp.paragraph_format.line_spacing = 1.1
    set_run_font(bp.add_run("CDS6314 Data Mining  |  Trimester 2630"), size_pt=11.5, bold=True, color=NAVY_RGB)
    set_table_fixed_widths(banner, [6.27])

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(22)
    p_title.paragraph_format.space_after = Pt(6)
    p_title.paragraph_format.line_spacing = 1.2
    set_run_font(p_title.add_run("Association Rule Mining on Autism\nSupport Episodes"), size_pt=18.5, bold=True, color=BLACK_RGB)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(20)
    p_sub.paragraph_format.line_spacing = 1.15
    set_run_font(p_sub.add_run("Technical Report (Assignment, 20%)"), size_pt=12, color=MUTED_RGB)

    # Metadata table
    meta_rows = [
        ("Tutorial Section", "TT4L"),
        ("Group Number", "Group 10"),
        ("Lecturers", "Dr. Loh Yuen Peng and Ms. Maw Maw"),
        ("Submission Date", "2 January 2027"),
        ("Weightage", "20%"),
        ("Dataset", "Autism_Support_Episodes.csv (2,551 raw / 2,400 cleaned episodes)"),
    ]
    mt = doc.add_table(rows=len(meta_rows), cols=2)
    set_table_borders(mt, color=BORDER_HEX, sz="4", outer_color=BORDER_HEX)
    for i, (k, v) in enumerate(meta_rows):
        row = mt.rows[i]
        mark_row_cant_split(row)
        c0, c1 = row.cells[0], row.cells[1]
        set_cell_shading(c0, ALT_ROW_HEX)
        set_cell_margins(c0, top_pt=5, bottom_pt=5, left_pt=8, right_pt=8)
        set_cell_margins(c1, top_pt=5, bottom_pt=5, left_pt=8, right_pt=8)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.space_after = Pt(0)
        p0.paragraph_format.line_spacing = 1.12
        set_run_font(p0.add_run(k), size_pt=11, bold=True, color=BLACK_RGB)
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p1.paragraph_format.space_after = Pt(0)
        p1.paragraph_format.line_spacing = 1.12
        set_run_font(p1.add_run(v), size_pt=11, color=BLACK_RGB)
    set_table_fixed_widths(mt, [2.05, 4.22])

    p_gm = doc.add_paragraph()
    p_gm.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_gm.paragraph_format.space_before = Pt(22)
    p_gm.paragraph_format.space_after = Pt(6)
    p_gm.paragraph_format.line_spacing = 1.15
    set_run_font(p_gm.add_run("Group Members"), size_pt=11.5, bold=True, color=BLACK_RGB)

    add_styled_table(
        doc,
        headers=["No.", "Full Name", "Student ID", "Tutorial Group"],
        rows=[
            ["1", "Aziel Tan Zheng Chuan", "261UC240LY", "TT4L"],
            ["2", "See Wing Kit", "261UC240PJ", "TT4L"],
        ],
        col_widths_in=[0.60, 2.87, 1.50, 1.30],
        header_size_pt=10.5,
        body_size_pt=10.5,
        alignments=[
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        pad_tb=5,
        pad_lr=6,
    )

    p_note = doc.add_paragraph()
    p_note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_note.paragraph_format.space_before = Pt(24)
    p_note.paragraph_format.space_after = Pt(0)
    p_note.paragraph_format.line_spacing = 1.2
    set_run_font(
        p_note.add_run(
            "Note: This report analyses the synthetic educational dataset provided for CDS6314 "
            "and uses person-centred, support-focused terminology."
        ),
        size_pt=10,
        italic=True,
        color=MUTED_RGB,
    )
    doc.add_page_break()


def build_toc_page(doc: Document):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.15
    set_run_font(p.add_run("Table of Contents"), size_pt=14, bold=True, color=NAVY_RGB)
    add_toc_field(doc)
    doc.add_page_break()


def load_benchmark_rows() -> list[list[str]]:
    path = OUT_DIR / "apriori_fpgrowth_benchmark.csv"
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            strat = "A (Fine)" if "Strategy A" in r["Strategy"] else "B (Hierarchy)"
            out.append([
                strat,
                f'{float(r["min_support"]):.2f}',
                f'{int(r["Itemsets"]):,}',
                f'{float(r["Apriori_Sec"]):.3f}',
                f'{float(r["FPGrowth_Sec"]):.3f}',
                r["Identical_Itemsets"],
                f'{int(r["All_Rules"]):,}',
                f'{int(r["Actionable_Rules"]):,}',
                r["Trigger_In_Actionable"],
                f'{float(r["Max_Lift"]):.2f}',
            ])
    return out


def load_report_rules_rows() -> list[list[str]]:
    path = OUT_DIR / "report_rules.csv"
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ant = r["Antecedent (IF)"].replace(" AND ", " AND\n")
            cons = r["Consequent (THEN)"]
            out.append([
                r["Question"],
                ant,
                cons,
                f'{float(r["support"]):.3f}',
                f'{float(r["confidence"]):.3f}',
                f'{float(r["lift"]):.2f}',
                f'{float(r["zhangs_metric"]):.3f}',
            ])
    return out


def load_q4_sensitivity() -> dict[str, dict[str, str]]:
    path = OUT_DIR / "q4_sensitivity.csv"
    res = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            res[r["Sample"]] = r
    return res


def build_report():
    doc = Document()
    configure_styles_and_page(doc)

    # Cover Page & Table of Contents
    build_cover_page(doc)
    build_toc_page(doc)

    # ==================== 1. INTRODUCTION ====================
    add_h1(doc, "1. Introduction", space_before=0)

    add_h2(doc, "1.1 Background and Motivation", space_before=4)
    add_body_p(
        doc,
        "Schools, therapy centres, and families often record moments when an autistic person becomes "
        "overwhelmed. These logs capture information about the individual (such as age, support needs, "
        "communication style, and sensory sensitivities), the surrounding environment (setting, noise level, "
        "crowding, sleep, recent meals, routine changes, and transitions), the trigger, the support strategy "
        "offered, and the outcome. A meltdown is an involuntary response to overload rather than misbehaviour, "
        "and a shutdown is a quieter withdrawal response to the same overload. Reading these logs together "
        "helps staff plan proactive support, match calming tools to actual triggers, and notice quieter signs "
        "of distress earlier."
    )
    add_body_p(
        doc,
        "This study applies association rule mining using Apriori and FP-Growth to the synthetic "
        "Autism_Support_Episodes.csv dataset, which contains 2,551 raw episode logs across 160 individuals "
        "aged 4 to 34. We selected association rule mining instead of a black-box classifier because it "
        "produces explicit IF-THEN rules that staff and caregivers can read directly. Each rule is evaluated "
        "with standard interestingness measures, including support, confidence, lift, conviction, and Zhang's "
        "metric, so the strength and direction of each pattern remain transparent."
    )

    add_h2(doc, "1.2 Review of Related Research")
    add_body_p(
        doc,
        "Previous data mining research on autism-related datasets draws mainly on screening questionnaires, "
        "wearable physiological sensors, sensory profile surveys, and clinical reviews. Table 1 compares four "
        "empirical studies and one review paper with our work."
    )

    add_table_title(doc, "Table 1: Comparison of Related Autism Data Mining Studies")
    lit_rows = [
        [
            "Akter et al. (2026)",
            "Q-Chat-10 (toddlers) and AQ-10 (children, adolescents, adults) screening questionnaires.",
            "Association rule mining: Apriori, Predictive Apriori, and Tertius.",
            "Age-specific communication and activity-switching items produced stronger rules than demographic variables.",
            "Similar: uses Apriori to find readable rules. Different: studies static screening risk rather than daily support episodes and strategy outcomes.",
        ],
        [
            "Thabtah, Abdelhamid, & Peebles (2019)",
            "Adult and adolescent ASDTests mobile screening datasets (UCI/Kaggle).",
            "Information Gain, Chi-Square feature selection, and Logistic Regression.",
            "Compact subsets of behavioural screening items reached high classification accuracy with less redundancy.",
            "Similar: values feature selection and interpretability. Different: uses supervised binary classification instead of unsupervised multi-outcome rule mining.",
        ],
        [
            "Thabtah (2019)",
            "Systematic review of autism behavioural and clinical screening datasets.",
            "Comparative review of decision trees, SVMs, ANNs, and rule-based classifiers.",
            "Reported common data quality issues, class imbalance, and the need for transparent rule-based models.",
            "Similar: motivates strict data cleaning and readable rules. Different: focuses on diagnostic screening tools rather than day-to-day support planning.",
        ],
        [
            "Goodwin et al. (2019)",
            "Wrist-worn biosensor streams (EDA, HR/HRV, accelerometry) from 20 autistic youth in inpatient care.",
            "Time-series features with ridge-regularised Logistic Regression.",
            "Predicted aggression toward others 1 minute ahead using 3 prior minutes of signals (mean AUC 0.71 global; 0.84 person-specific).",
            "Similar: analyses events recorded over time. Different: uses wearable signals for short-horizon prediction rather than contextual log associations.",
        ],
        [
            "Lane, Molloy, & Bishop (2014)",
            "Short Sensory Profile (SSP) questionnaires from 228 autistic children.",
            "Model-based clustering (latent profile analysis) across sensory domains.",
            "Identified four distinct sensory subtypes, including taste/smell sensitive and generalised sensitivity profiles.",
            "Similar: treats sensory sensitivity as multi-dimensional. Different: clusters static traits rather than linking sensory flags to triggers and supports.",
        ],
    ]
    add_styled_table(
        doc,
        headers=["Study", "Dataset & Modality", "Techniques", "Key Findings", "Comparison to Our Work"],
        rows=lit_rows,
        col_widths_in=[1.00, 1.25, 1.15, 1.42, 1.45],
        header_size_pt=8.5,
        body_size_pt=8.0,
        pad_tb=3.5,
        pad_lr=3.5,
        bold_cols={0},
    )

    add_body_p(
        doc,
        "Across these studies, two methodological patterns stand out. First, most published work uses "
        "screening questionnaires (Akter et al., 2026; Thabtah et al., 2019) or trait clustering (Lane et al., "
        "2014) to describe stable characteristics, whereas fewer studies mine day-to-day support logs that "
        "connect triggers, environments, and chosen strategies to episode outcomes. Second, even when "
        "time-linked events are studied (Goodwin et al., 2019), the task is usually supervised prediction "
        "from physiological signals rather than exploratory association rule mining on structured caregiver "
        "records."
    )
    add_body_p(
        doc,
        "Our work addresses this gap by applying unsupervised association rule mining to episode-level "
        "support logs that record individual profiles, hierarchical triggers, environmental conditions, "
        "strategies, and caregiver ratings together. Unlike the reviewed papers, we also compare two "
        "preprocessing designs side by side to measure how trigger hierarchy roll-up and domain-based "
        "discretisation change which actionable rules survive minimum support thresholds."
    )

    # ==================== 2. EXPLORATORY QUESTIONS ====================
    add_h1(doc, "2. Formulating Exploratory Questions")
    add_body_p(
        doc,
        "We formulated four exploratory questions that can be tested directly with association rules. "
        "For the primary rule set, only pre-outcome attributes (profile, environment, trigger, and strategy) "
        "appear in the antecedent (IF side), while outcome, caregiver rating, or recovery duration appears "
        "as a single item in the consequent (THEN side)."
    )

    add_h2(doc, "2.1 Q1: Support Strategies for Auditory and Schedule Triggers")
    add_body_p(
        doc,
        "Which support strategies are most strongly associated with an individual settling and receiving "
        "high caregiver ratings (4–5) when distress is triggered by auditory sensory overload or "
        "routine/schedule changes? Staff frequently try different calming strategies during escalating "
        "distress when a clear guide is absent. We expect strategies that directly match the trigger, such "
        "as noise-cancelling headphones for auditory triggers and visual schedules for schedule changes, to "
        "show higher confidence and lift toward Settled and high ratings than generic responses. Identifying "
        "these matches helps schools and therapy centres stock the right tools and apply them quickly."
    )

    add_h2(doc, "2.2 Q2: Combined Environmental Stressors and Meltdowns")
    add_body_p(
        doc,
        "How do combined environmental stressors, specifically loud ambient noise (>70 dB), routine changes, "
        "and activity transitions, associate with meltdown outcomes? An individual may cope with a single "
        "stressor, but several stressors happening together can exceed sensory and planning capacity. We "
        "expect multi-item antecedents combining loud noise, routine disruption, and transitions to show "
        "strong lift toward Outcome=Meltdown. Knowing which combinations carry the highest risk supports "
        "practical planning, such as adding quiet transition windows and advance notice when daily schedules change."
    )

    add_h2(doc, "2.3 Q3: Verbal Reassurance, Caregiver Ratings, and Recovery Time")
    add_body_p(
        doc,
        "Is verbal reassurance associated with low caregiver ratings (1–2) and long recovery times (>30 min), "
        "especially for minimally verbal individuals, individuals with co-occurring anxiety, or episodes in "
        "loud settings? Talking a person through distress is a common instinct for adults, yet spoken "
        "language adds auditory and cognitive demand during overwhelm. We expect rules pairing verbal "
        "reassurance with minimally verbal profiles, anxiety, or loud noise to associate with low ratings "
        "and longer recovery. Checking this pattern can guide staff training toward low-verbal sensory "
        "supports when appropriate."
    )

    add_h2(doc, "2.4 Q4: Sensory Profiles, Crowding, and Shutdown Recovery")
    add_body_p(
        doc,
        "What combinations of sensory sensitivities, crowd levels, and recovery patterns are associated with "
        "quieter withdrawal responses (shutdowns) and extended recovery durations (>30 min)? Because "
        "shutdowns are less visible than meltdowns, they are easily missed in busy rooms. We expect "
        "touch-sensitive individuals in high-crowd settings, even without a routine change, to show high "
        "lift toward Outcome=Shutdown, and we expect low-rated shutdown episodes to take longer than 30 "
        "minutes to calm. Because recovery duration is measured after an episode, the second part of Q4 is "
        "examined separately as a descriptive rule to avoid mixing post-episode items into the main "
        "actionable rule set."
    )

    # ==================== 3. DATA EXPLORATION ====================
    add_h1(doc, "3. Data Exploration")

    add_h2(doc, "3.1 Dataset Structure and Attributes")
    add_body_p(
        doc,
        "The raw file Autism_Support_Episodes.csv contains 2,551 rows and 25 attributes spanning seven "
        "logical groups: identifiers, individual profile, environment, trigger, support strategy, outcome, "
        "and free-text notes. Table 2 summarises each group, its attribute types, and whether its columns "
        "were retained for association rule mining."
    )

    add_table_title(doc, "Table 2: Summary of Dataset Attribute Groups and ARM Inclusion")
    attr_rows = [
        ["Identifiers", "Episode_ID, Date, Person_ID, Centre (4)", "Nominal, Date", "Excluded (IDs, timestamp, constant Centre)"],
        ["Individual Profile", "Age, Gender, Support_Level, Communication, Sensory_Sensitivity, Co_occurring (6)", "Ratio, Ordinal, Nominal, Multi-label", "Retained (6)"],
        ["Environment", "Setting, Time_of_Day, Noise_dB, Crowd_Level, Sleep_Hours, Hours_Since_Meal, Routine_Change, Transition (8)", "Nominal, Ordinal, Interval, Ratio, Binary", "Retained (8)"],
        ["Trigger", "Trigger (Category/Subcategory/Specific path) (1)", "Nominal, hierarchical", "Retained (1; split into L1–L3)"],
        ["Support", "Strategy (7 calming strategies) (1)", "Nominal", "Retained (1)"],
        ["Outcome", "Outcome, Recovery_Minutes, Recovery_Hours, Caregiver_Rating (4)", "Nominal, Ratio, Ordinal", "Retained 3 (dropped Recovery_Hours)"],
        ["Other", "Staff_Notes (1)", "Free text", "Excluded (97.1% empty)"],
    ]
    add_styled_table(
        doc,
        headers=["Group", "Attributes (Count)", "Data Type", "ARM Status"],
        rows=attr_rows,
        col_widths_in=[1.10, 2.52, 1.25, 1.40],
        header_size_pt=8.8,
        body_size_pt=8.3,
        pad_tb=3.5,
        pad_lr=4.0,
        bold_cols={0},
    )

    add_h2(doc, "3.2 Raw Data Quality Audit")
    add_body_p(
        doc,
        "We loaded the CSV strictly as raw strings before automatic type conversion so that disguised "
        "missing values and formatting inconsistencies would remain visible. Five rows were completely "
        "empty (row indices 346, 915, 1707, 1871, and 2100). The full CSV contained 78 extra exact "
        "duplicate rows, or 74 after removing the five blank rows. Across the 2,546 non-empty rows, 143 "
        "repeated Episode_ID values produced 146 extra rows consisting of exact copies and near-duplicates "
        "with small field edits."
    )
    add_body_p(
        doc,
        "Identifier formatting was also inconsistent. Person_ID appeared as 205 raw string variants due "
        "to extra spaces and lowercase letters (for example, \" p067\"), collapsing to exactly 160 "
        "individuals after trimming and uppercasing. When episodes belonging to the same person were "
        "compared, 18 individuals had a single Age typo and 22 had a single conflicting Support_Level, "
        "whereas Gender, Communication, Sensory_Sensitivity, and Co_occurring showed zero conflicts once "
        "labels were standardised."
    )
    add_body_p(
        doc,
        "Missing entries were frequently stored as text placeholders such as N/A, NA, null, unknown, ?, "
        "-, and none. Numeric columns included embedded units (65.9dB, 13 yrs, 7.3hrs, 4 stars, 5/5), "
        "comma decimals (52,5), and impossible sentinel values: Age in {-5, 0, 36, 44, 99, 147, 150, 210}, "
        "Noise_dB in {-20, 0 (54 rows), 250, 310, 999}, Sleep_Hours in {-2, -1, 19, 24, 25, 30}, "
        "Hours_Since_Meal in {-1, 48, 72}, Recovery_Minutes in {-10, 0, 999, 1440}, and Caregiver_Rating "
        "in {0, 6, 7, 10}. Before imputation, Recovery_Minutes and Recovery_Hours had a Pearson correlation "
        "of r = 0.999958, so Recovery_Minutes alone was kept. Among non-empty records, Centre held a single "
        "constant value and Staff_Notes was 97.1% empty. As shown in Figure 1, the most affected substantive "
        "fields were Noise_dB (281 rows, 11.0%), Sleep_Hours (261 rows, 10.3%), Co_occurring (203 rows, "
        "8.0%), and Caregiver_Rating (188 rows, 7.4%)."
    )

    add_figure(
        doc,
        "fig1_data_quality_audit.png",
        "Figure 1: Blank cells, text placeholders, and out-of-range values across raw attributes "
        "(2,546 non-empty rows; 97.1% empty Staff_Notes excluded for scale).",
        width_in=6.10,
    )

    add_h2(doc, "3.3 Key Distributions, Patterns, and Variable Suitability")
    add_body_p(
        doc,
        "After removing blank rows and merging duplicate Episode_ID records, 2,400 unique episodes remained "
        "across 160 individuals. The mean age at the individual level (n = 160) is 14.88 years (SD = 6.66), "
        "while the episode-level mean age (n = 2,400) is 14.99 years (SD = 6.66). Figure 2 summarises the "
        "cleaned episode distributions across six panels."
    )
    add_body_p(
        doc,
        "In Figure 2(a), Settled accounts for 1,032 episodes (43.0%), Meltdown for 906 (37.8%), and "
        "Shutdown for 462 (19.3%). Figure 2(b) shows a clear recovery-time difference: shutdown episodes "
        "had a median recovery duration of 34.0 minutes (mean 37.4 min), compared with 24.0 minutes (mean "
        "27.6 min) for meltdowns and 5.0 minutes (mean 5.5 min) for settled episodes. In Figure 2(c), "
        "Verbal reassurance was the most frequently recorded strategy (n = 579, 24.1%) yet had the lowest "
        "settled proportion at 29.5%, well below the 43.0% overall rate. By contrast, Noise-cancelling "
        "headphones (n = 341, 55.4% settled), Visual schedule (n = 372, 54.3% settled), and Quiet space "
        "(n = 315, 50.2% settled) recorded higher settled proportions."
    )
    add_body_p(
        doc,
        "Ambient noise varied substantially by setting in Figure 2(d). Median noise levels rose from "
        "50.2 dB at Home and 55.1 dB at the Clinic to 66.0 dB in Classrooms, 72.2 dB on Playgrounds, "
        "77.6 dB on Public transport, and 79.5 dB in Shopping malls. This strong gradient supports using "
        "setting-specific medians when imputing missing Noise_dB values. Figures 2(e) and 2(f) show how "
        "outcomes shift across top-level trigger categories and confirm that multiple sensory sensitivities "
        "co-occur within the same person, motivating multi-hot encoding for Sensory_Sensitivity."
    )

    add_figure(
        doc,
        "fig2_outcome_and_distributions.png",
        "Figure 2: Cleaned dataset overview (n = 2,400): (a) outcome proportions, (b) recovery duration by "
        "outcome, (c) settled rate by strategy, (d) ambient noise by setting, (e) outcome mix by trigger "
        "category, and (f) multi-label sensory sensitivity prevalence.",
        width_in=6.15,
    )

    add_body_p(
        doc,
        "Figure 3 presents individual-level profiles (n = 160) alongside the episode-level relationship "
        "between caregiver ratings and outcomes. Figure 3(a) displays the age distribution relative to the "
        "child, teen, and adult thresholds used later in preprocessing, while Figure 3(b) shows the cross-"
        "tabulation of DSM-5 support level and communication style. Figure 3(c) confirms that ratings of "
        "4 and 5 occur almost exclusively with Settled episodes, whereas ratings of 1 and 2 align with "
        "Meltdown and Shutdown. Because Caregiver_Rating and Recovery_Minutes are recorded after the "
        "episode concludes, both variables are excluded from the antecedents of the main actionable rules."
    )

    add_figure(
        doc,
        "fig3_person_and_sensory_profile.png",
        "Figure 3: Individual profiles (n = 160) showing (a) age distribution with developmental cutpoints, "
        "(b) support level versus communication style, and (c) episode-level rating alignment with outcomes.",
        width_in=6.15,
    )

    add_body_p(
        doc,
        "Nineteen substantive attributes were retained for transaction encoding: six profile fields, eight "
        "environmental fields, the hierarchical trigger field, support strategy, and three outcome fields "
        "(Outcome, Recovery_Minutes, and Caregiver_Rating). Six attributes were excluded: Episode_ID, "
        "Person_ID, and Date (identifiers and timestamps), Recovery_Hours (redundant with Recovery_Minutes), "
        "Centre (zero variance), and Staff_Notes (97.1% empty unstructured text)."
    )

    # ==================== 4. DATA PREPROCESSING ====================
    add_h1(doc, "4. Data Preprocessing")

    add_h2(doc, "4.1 Cleaning Pipeline and Justification")
    add_body_p(
        doc,
        "Data cleaning followed six sequential steps to move from 2,551 raw rows to a complete 2,400-row "
        "analytical table with zero missing values in the 22 modelling columns (including split trigger "
        "levels). Table 3 lists each step, the records or fields affected, and the rationale behind each rule."
    )

    add_table_title(doc, "Table 3: Six-Step Data Cleaning Pipeline and Justification")
    clean_rows = [
        ["1. Drop empty rows", "2,551 → 2,546 rows (5 removed)", "Completely blank rows carry no episode information and break downstream joins."],
        ["2. Standardise text and units", "Person_ID (205 → 160); labels; numeric text", "Trimming whitespace, fixing case, mapping placeholders to NaN, and stripping units prevent artificial category splits."],
        ["3. Nullify impossible values", "Age, Noise_dB, Sleep, Meal, Recovery, Rating", "Sentinel and out-of-range readings (e.g., Noise 0 or 999 dB, Recovery 1,440 min) distort averages and quantile cutpoints."],
        ["4. Coalesce duplicate IDs", "2,546 → 2,400 rows (143 duplicate groups)", "Keeping the first non-missing value per field in file order preserves valid fields scattered across duplicate copies."],
        ["5. Reconcile person profiles", "18 Age conflicts; 22 Support_Level conflicts", "Each person's most frequent standardised value resolves single-entry typos across repeated episodes."],
        ["6. Impute and select columns", "48 Strategy, 91 Recovery, 179 Rating filled; 6 cols dropped", "Setting median for noise, global median for sleep and meals, column mode for categories, and outcome median for recovery and rating produce a complete ARM table."],
    ]
    add_styled_table(
        doc,
        headers=["Step", "Records / Fields Affected", "Justification"],
        rows=clean_rows,
        col_widths_in=[1.45, 2.00, 2.82],
        header_size_pt=8.8,
        body_size_pt=8.3,
        pad_tb=3.0,
        pad_lr=4.0,
        bold_cols={0},
        keep_together=True,
    )

    add_body_p(
        doc,
        "In Step 4, 21 of the 143 duplicate Episode_ID groups still disagreed on usable values in at least "
        "one field: 20 differed on Date, 1 on Age, and 2 on Support_Level (with overlap across fields). "
        "Because Date is excluded from mining and modal reconciliation in Step 5 resolves Age and "
        "Support_Level per individual, these conflicts do not block rule mining, though the original "
        "source value remains uncertain."
    )
    add_body_p(
        doc,
        "In Step 6, using outcome-stratified medians to fill 91 missing Recovery_Minutes and 179 missing "
        "Caregiver_Rating entries keeps imputed values realistic relative to the observed episode outcome. "
        "However, that choice can also strengthen measured links between Outcome, Rating, and Recovery. "
        "To check whether our descriptive Q4 finding depends on imputation, Section 6.1 re-computes the Q4 "
        "recovery rule using only non-imputed records. The cleaned export retains IDs, dates, and audit "
        "columns for traceability, while the 22-column modelling table passed to encoding contains zero "
        "missing values."
    )

    add_h2(doc, "4.2 Comparison of Two Preprocessing Strategies")
    add_body_p(
        doc,
        "Association rule mining works on binary transaction items, so the way continuous values are binned "
        "and how trigger paths are grouped directly controls which combinations pass minimum support. We "
        "built and compared two preprocessing strategies on the exact same 2,400 cleaned episodes. Both "
        "strategies apply multi-hot encoding to the five Sensory_Sensitivity flags (Sound, Light, Touch, "
        "Smell, and Texture). Table 4 contrasts the two designs."
    )

    add_table_title(doc, "Table 4: Comparison of Strategy A and Strategy B for Association Rule Mining")
    strat_rows = [
        [
            "Trigger hierarchy",
            "Retained at Level 3 Specific (21 leaf items, e.g., Fire alarm, Queue).",
            "Rolled up to Level 2 Subcategory (9 concepts, e.g., Sensory/Auditory, Change/Schedule). Level 1 Category (5 concepts) run separately to avoid parent-child redundancy.",
        ],
        [
            "Continuous variables",
            "Quantile tertiles (qcut): Noise ≤59.7, 59.8–71.7, >71.7 dB; Recovery ≤8, 9–24, >24 min.",
            "Domain cutoffs in original units: Age 4–11, 12–17, 18–34; Noise ≤55, 56–70, >70 dB; Sleep ≤6.5, 6.6–8.5, >8.5 h; Meal ≤2, 2.1–4, >4 h; Recovery ≤10, 11–30, >30 min.",
        ],
        [
            "Caregiver rating",
            "Exact 5-point scale (Rating=1 to Rating=5).",
            "Grouped into Low (1-2), Neutral (3), and High (4-5).",
        ],
        [
            "Binary item count",
            "85 items (more fragmented).",
            "71 items (more compact).",
        ],
        [
            "Effect on rule discovery",
            "Level 3 triggers average 4.8% support, so Trigger + Strategy + Outcome falls below 3% (0 trigger-linked actionable rules at min_sup = 0.03).",
            "Level 2 triggers average 11.1% support, yielding 63 trigger-linked actionable rules at min_sup = 0.03 with practical cutoffs.",
        ],
    ]
    add_styled_table(
        doc,
        headers=["Design Choice", "Strategy A: Fine-Grained + Quantile", "Strategy B: Hierarchy Roll-Up + Domain"],
        rows=strat_rows,
        col_widths_in=[1.25, 2.41, 2.61],
        header_size_pt=8.8,
        body_size_pt=8.3,
        pad_tb=3.0,
        pad_lr=4.0,
        bold_cols={0},
        keep_together=True,
    )

    add_body_p(
        doc,
        "Figure 4 illustrates the actual quantile versus domain cutpoints for Noise_dB and Recovery_Minutes "
        "alongside the trigger support distributions across Levels 1, 2, and 3. Strategy B keeps threshold "
        "values easy for practitioners to remember (for example, 70 dB for loud environments and 30 minutes "
        "for long recovery) while raising per-trigger support enough for trigger-strategy pairs to be mined."
    )

    add_figure(
        doc,
        "fig4_preprocessing_comparison.png",
        "Figure 4: Comparison of Strategy A (tertiles and 21 specific triggers) and Strategy B (domain "
        "thresholds and 9 trigger subcategories), showing cutpoints and support distributions by trigger level.",
        width_in=6.15,
    )

    # ==================== 5. ASSOCIATION RULE MINING ====================
    add_h1(doc, "5. Association Rule Mining")

    add_h2(doc, "5.1 Algorithm Comparison and Threshold Selection")
    add_body_p(
        doc,
        "We ran both Apriori (breadth-first candidate generation) and FP-Growth (prefix-tree mining without "
        "explicit candidate sets) across five minimum support thresholds (0.03, 0.04, 0.05, 0.07, and 0.10) "
        "with max_len = 4 (up to three antecedent items and one consequent item). To avoid mixing episode "
        "results into predictors, we defined actionable rules as rules whose antecedents contain only "
        "pre-outcome items (profile, environment, trigger, and strategy), whose consequent is a single "
        "target item (Outcome, Rating, or Recov), and that satisfy confidence ≥ 0.45 and lift ≥ 1.25. "
        "Table 5 reports the benchmark results directly from the executed notebook."
    )

    add_table_title(doc, "Table 5: Apriori and FP-Growth Benchmark Across Support Thresholds (max_len = 4)")
    bench_rows = load_benchmark_rows()
    add_styled_table(
        doc,
        headers=[
            "Strategy",
            "Min\nSup",
            "Itemsets",
            "Apriori\n(s)",
            "FP-Growth\n(s)",
            "Match?",
            "All\nRules",
            "Actionable\nRules",
            "Trigger\nRules",
            "Max\nLift",
        ],
        rows=bench_rows,
        col_widths_in=[0.87, 0.50, 0.66, 0.60, 0.71, 0.50, 0.63, 0.74, 0.56, 0.50],
        header_size_pt=8.0,
        body_size_pt=7.9,
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        pad_tb=2.6,
        pad_lr=2.5,
        keep_together=True,
    )
    add_table_note(
        doc,
        "Note: Match? indicates whether Apriori and FP-Growth returned identical frequent itemsets and "
        "supports. Timings are single-run wall-clock seconds in mlxtend 0.25.0."
    )

    add_body_p(
        doc,
        "Both algorithms returned identical frequent itemsets and support values in all ten strategy and "
        "threshold combinations, confirming numerical consistency. In this environment (mlxtend 0.25.0 on "
        "2,400 rows), Apriori ran in 0.104 to 1.030 seconds while FP-Growth ran in 0.481 to 3.466 seconds. "
        "On a larger transaction table FP-Growth generally scales better, but here Apriori's overhead was "
        "lower at the tested thresholds."
    )
    add_body_p(
        doc,
        "For the primary rule run, we lowered minimum support slightly to 0.025 (60 episodes) while keeping "
        "confidence ≥ 0.45 and lift ≥ 1.25. That threshold is still high enough to avoid small random "
        "cells, yet low enough to retain trigger-strategy combinations that just miss the 3% mark. At "
        "min_sup = 0.025, Strategy B produced 1,744 actionable rules (including 131 trigger-linked rules), "
        "compared with 1,160 actionable rules (and only 1 trigger-linked rule) under Strategy A. The "
        "separate Level 1 trigger run under Strategy B produced 1,922 actionable rules (309 trigger-linked). "
        "Here, support measures joint episode frequency, confidence measures the conditional outcome "
        "proportion given the IF clause, lift compares that proportion to the outcome's baseline rate, "
        "conviction measures implication strength against independence, and Zhang's metric scales "
        "association strength from -1 (strong dissociation) to +1 (strong association). Figure 5 plots "
        "runtime scaling and rule counts across both strategies."
    )

    add_figure(
        doc,
        "fig5_algorithm_strategy_comparison.png",
        "Figure 5: (a) Apriori versus FP-Growth runtime across minimum support thresholds; (b) comparison "
        "of actionable and trigger-linked rules produced by Strategy A and Strategy B at min_sup = 0.025.",
        width_in=6.15,
    )

    add_h2(doc, "5.2 Discovered Association Rules")
    add_body_p(
        doc,
        "Table 6 presents the 14 selected rules from the primary mining run (min_sup = 0.025) mapped to "
        "exploratory questions Q1 to Q4. Twelve rules come from the main Strategy B Level 2 actionable set, "
        "one rule (Q1*) comes from the separate Level 1 trigger analysis, and one rule (Q4†) is reported "
        "separately as a descriptive post-episode relationship."
    )

    add_table_title(doc, "Table 6: Selected Association Rules Mapped to Exploratory Questions (min_sup = 0.025)")
    rules_rows = load_report_rules_rows()
    add_styled_table(
        doc,
        headers=["Q", "Antecedent (IF)", "Consequent (THEN)", "Sup", "Conf", "Lift", "Zhang"],
        rows=rules_rows,
        col_widths_in=[0.40, 2.77, 1.30, 0.45, 0.45, 0.43, 0.47],
        header_size_pt=8.2,
        body_size_pt=7.5,
        alignments=[
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        pad_tb=2.8,
        pad_lr=3.0,
        bold_cols={0, 5},
        keep_together=True,
    )
    add_table_note(
        doc,
        "Note: Q1* comes from the separate Strategy B Level 1 trigger run. Q4† is a descriptive rule whose "
        "antecedent contains post-episode fields (Outcome and Rating), so it is kept separate from the "
        "actionable rule set."
    )

    add_body_p(
        doc,
        "Figure 6 places these selected patterns within the wider pool of 1,744 actionable rules under "
        "Strategy B, plotting support against confidence coloured by lift and ranking the highest-lift "
        "rules across settled, meltdown, shutdown, low rating, and long recovery targets."
    )

    add_figure(
        doc,
        "fig6_rules_scatter_and_top_lift.png",
        "Figure 6: (a) Support-confidence-lift distribution of all 1,744 actionable rules under Strategy B; "
        "(b) selected high-lift actionable rules across all five consequent targets.",
        width_in=5.55,
    )

    # ==================== 6. RESULTS DISCUSSION ====================
    add_h1(doc, "6. Results Discussion")

    add_h2(doc, "6.1 Answering the Exploratory Questions")
    q4_sens = load_q4_sensitivity()
    full_row = q4_sens["Full dataset"]
    obs_row = q4_sens["Observed fields"]

    add_body_p(
        doc,
        "For Q1 (trigger-matched supports), rules pairing auditory triggers with noise-cancelling "
        "headphones showed the clearest settled rates. Across auditory-trigger episodes where headphones "
        "were used, 79.6% settled (lift 1.85 against the 43.0% baseline) and 78.8% received high ratings "
        "(4–5, lift 1.83). When no activity transition occurred alongside those two conditions, the settled "
        "proportion rose to 84.1% (lift 1.96, support 0.029). Schedule triggers paired with visual "
        "schedules reached 76.3% settled (lift 1.77, exact confidence 0.7625). In the separate Level 1 "
        "analysis, the broader Change trigger category paired with visual schedules and no routine change "
        "reached 84.3% high ratings (lift 1.96). These patterns match our expectation that tools aligned "
        "directly with the trigger correlate with calmer outcomes."
    )
    add_body_p(
        doc,
        "For Q2 (combined environmental stressors), episodes involving loud noise (>70 dB), a routine "
        "change, and an activity transition together ended in meltdown 73.0% of the time (lift 1.94 "
        "against the 37.8% baseline, support 0.043). Combining routine change and transition with verbal "
        "reassurance yielded 72.4% meltdowns (lift 1.92). Even without specifying noise level, routine "
        "change, transition, and sound sensitivity covered 7.0% of all episodes (168 episodes) with a 65.9% "
        "meltdown rate (lift 1.75). These results indicate that overlapping environmental demands raise "
        "meltdown risk well above the dataset average."
    )
    add_body_p(
        doc,
        "For Q3 (verbal reassurance in context), rules combining verbal reassurance with high-demand "
        "conditions consistently pointed toward lower ratings and longer recovery. With a minimally verbal "
        "profile and sound sensitivity, verbal reassurance yielded 71.2% low ratings (1–2, lift 1.64). "
        "With routine change and transition, low ratings reached 75.9% (lift 1.74). For recovery duration, "
        "verbal reassurance paired with loud noise (>70 dB) and sound sensitivity reached 51.7% long "
        "recovery (>30 min, lift 2.20), and paired with co-occurring anxiety and male profile reached 52.4% "
        "long recovery (lift 2.23). However, these rules show association rather than causation: caregivers "
        "may have reached for verbal reassurance during episodes that were already more intense, so "
        "unmeasured severity can confound the observed outcome."
    )
    add_body_p(
        doc,
        "For Q4 (shutdowns and recovery duration), episodes with high crowd levels, touch sensitivity, and "
        "no routine change ended in shutdown 45.3% of the time (lift 2.35 against the 19.3% baseline). "
        "This suggests that crowded environments alone can be linked to quiet withdrawal even on routine "
        "days. In the separate descriptive rule (Q4†), low-rated shutdown episodes had recovery durations "
        f"above 30 minutes in {int(full_row['IF and THEN'])} of {int(full_row['IF'])} episodes "
        f"({float(full_row['Confidence'])*100:.1f}%, lift {float(full_row['Lift']):.2f}). To verify that "
        "outcome-stratified imputation did not manufacture this result, we restricted the calculation to "
        f"the {int(obs_row['Episodes']):,} episodes where outcome, rating, and recovery were all directly "
        f"recorded. That check gave {int(obs_row['IF and THEN'])} of {int(obs_row['IF'])} episodes "
        f"({float(obs_row['Confidence'])*100:.1f}%, lift {float(obs_row['Lift']):.2f}), confirming that "
        "the long-recovery pattern holds on non-imputed observations."
    )

    add_body_p(
        doc,
        "Figure 7 extends the Q1 comparison across all trigger subcategories and support strategies, "
        "displaying both settled proportions and mean caregiver ratings. Diagonal clusters of higher "
        "values visually echo the rule table, though cell sample sizes vary and smaller cells should be "
        "read with caution."
    )

    add_figure(
        doc,
        "fig7_strategy_trigger_heatmap.png",
        "Figure 7: Settled proportion and mean caregiver rating across trigger subcategories and support "
        "strategies. Cell counts vary across combinations.",
        width_in=6.15,
    )

    add_h2(doc, "6.2 Influence of Preprocessing Choices on Discovered Rules")
    add_body_p(
        doc,
        "Comparing Strategy A and Strategy B shows how preprocessing decisions shape association rule "
        "outputs even when the underlying 2,400 episodes and mining algorithm stay identical. Three "
        "choices had the clearest effect."
    )
    add_body_p(
        doc,
        "First, trigger granularity controlled whether trigger-specific rules could pass support filtering. "
        "At min_sup = 0.03, Strategy A's 21 leaf triggers returned zero trigger-linked actionable rules, "
        "whereas Strategy B's 9 Level 2 subcategories returned 63. At min_sup = 0.025, Strategy A found "
        "only 1 trigger-linked actionable rule while Strategy B found 131. Pooling related leaf triggers "
        "raises joint frequency enough for trigger-strategy patterns to emerge."
    )
    add_body_p(
        doc,
        "Second, continuous discretisation and rating grouping reduced fragmentation while improving "
        "interpretability. Moving from quantile tertiles and exact 1–5 ratings (85 binary items) to domain "
        "cutoffs and 3 rating bands (71 binary items) increased total actionable rules at min_sup = 0.025 "
        "from 1,160 to 1,744. Because trigger roll-up, binning, and rating grouping were changed together "
        "in Strategy B, this benchmark reflects their combined effect rather than isolating each choice."
    )
    add_body_p(
        doc,
        "Third, keeping post-episode items out of primary antecedents prevented circular rules. If "
        "Caregiver_Rating or Outcome were left inside the IF clause alongside pre-episode attributes, the "
        "highest-lift rules would simply echo the strong rating-outcome coupling shown earlier in Figure 3(c). "
        "Separating Q4† preserves readability while keeping the main actionable rule set honest."
    )

    add_figure(
        doc,
        "fig8_rule_network_graph.png",
        "Figure 8: Rule network connecting selected antecedent sets (IF boxes) to consequent targets. "
        "Arrow labels report lift for the full antecedent set together; the dagger marks descriptive rule Q4†.",
        width_in=5.45,
    )

    # ==================== 7. CONCLUSION ====================
    add_h1(doc, "7. Conclusion")

    add_h2(doc, "7.1 Summary of Findings")
    add_body_p(
        doc,
        "This study audited, cleaned, preprocessed, and mined 2,400 synthetic autism support episodes "
        "across 160 individuals. Careful cleaning resolved five blank rows, 143 duplicate Episode_ID "
        "groups, inconsistent ID formatting, text placeholders, embedded units, and sentinel values. "
        "Apriori and FP-Growth produced identical frequent itemsets and supports across all ten benchmark "
        "runs. Concept hierarchy roll-up and domain-guided discretisation (Strategy B) proved far more "
        "effective than fine-grained quantile binning (Strategy A), raising trigger-linked actionable rules "
        "at min_sup = 0.025 from 1 to 131. Across the selected rules, trigger-matched supports aligned with "
        "higher settled rates (up to 84.1%), combined noise, routine change, and transition stressors "
        "aligned with meltdowns (73.0%), verbal reassurance under high auditory load aligned with low ratings "
        "and long recovery (up to 75.9% and 52.4%), and crowded settings with touch sensitivity aligned with "
        "shutdowns (45.3%), with low-rated shutdowns frequently requiring over 30 minutes of recovery."
    )

    add_h2(doc, "7.2 Practical Implications")
    add_body_p(
        doc,
        "These patterns suggest concrete checks that schools, therapy centres, and families can test in "
        "their own support logs. Teams can keep noise-cancelling headphones and visual schedules readily "
        "available for known auditory and schedule triggers, and plan quieter transition buffers on days "
        "with routine changes. Staff may also review whether verbal reassurance is helpful or counterproductive "
        "during loud or minimally verbal episodes. Finally, monitoring crowded environments for quieter "
        "signs of withdrawal and reserving longer low-demand recovery windows after shutdowns can better "
        "match individual needs."
    )

    add_h2(doc, "7.3 Limitations and Future Work")
    add_body_p(
        doc,
        "Several limitations govern how these results should be interpreted. The dataset is synthetic and "
        "contains repeated episodes from the same 160 individuals, so episodes are not statistically "
        "independent. Unmeasured episode severity can confound strategy choice, and missing recovery times "
        "and ratings were imputed using outcome medians. In addition, Strategy B changed trigger "
        "granularity, binning, and rating grouping simultaneously, so individual effects were not isolated. "
        "Confidence and lift describe associations inside this sample rather than causal effects. Future "
        "work should validate candidate rules using person-stratified splits, run ablation tests that vary "
        "one preprocessing choice at a time, audit a wider set of rules strictly on non-imputed records, "
        "and apply sequential pattern mining to study how earlier episodes relate to later ones for the "
        "same individual."
    )

    # ==================== 8. REFERENCES (APA 7TH) ====================
    doc.add_page_break()
    add_h1(doc, "8. References", space_before=0, space_after=8)

    refs = [
        [
            ("Akter, T., Tasnim, F., Hassan, S., Ali, M. H., & Uddin, M. S. (2026). Association rule mining "
             "to detect significant factors of autism spectrum disorder at early stage. ", False, False),
            ("Pertanika Journal of Science & Technology, 34", False, True),
            ("(2), 695–720. https://doi.org/10.47836/pjst.34.2.05", False, False),
        ],
        [
            ("Goodwin, M. S., Mazefsky, C., Ioannidis, S., Erdogmus, D., & Siegel, M. (2019). Predicting "
             "aggression to others in youth with autism using a wearable biosensor. ", False, False),
            ("Autism Research, 12", False, True),
            ("(8), 1286–1296. https://doi.org/10.1002/aur.2151", False, False),
        ],
        [
            ("Lane, A. E., Molloy, C. A., & Bishop, S. L. (2014). Classification of children with autism "
             "spectrum disorder by sensory subtype: A case for sensory-based phenotypes. ", False, False),
            ("Autism Research, 7", False, True),
            ("(3), 322–333. https://doi.org/10.1002/aur.1368", False, False),
        ],
        [
            ("Thabtah, F. (2019). Machine learning in autistic spectrum disorder behavioral research: A "
             "review and ways forward. ", False, False),
            ("Informatics for Health and Social Care, 44", False, True),
            ("(3), 278–297. https://doi.org/10.1080/17538157.2017.1399132", False, False),
        ],
        [
            ("Thabtah, F., Abdelhamid, N., & Peebles, D. (2019). A machine learning autism classification "
             "based on logistic regression analysis. ", False, False),
            ("Health Information Science and Systems, 7", False, True),
            ("(1), 12. https://doi.org/10.1007/s13755-019-0073-5", False, False),
        ],
    ]
    for segs in refs:
        add_rich_p(
            doc,
            segs,
            space_after=10,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            size_pt=12,
            line_spacing=1.5,
            left_indent_in=0.5,
            first_line_indent_in=-0.5,
        )

    # ==================== 9. GROUP CONTRIBUTION DECLARATION (LAST PAGE) ====================
    doc.add_page_break()
    add_h1(doc, "9. Group Contribution Declaration", space_before=0, space_after=8)
    add_body_p(
        doc,
        "In accordance with the CDS6314 Data Mining assignment guidelines, we declare below the genuine "
        "breakdown of tasks and contribution percentages for each group member.",
        space_after=10,
        size_pt=11,
        line_spacing=1.35,
    )

    contrib_rows = [
        [
            "1. Literature Review and Exploratory Question Formulation\n"
            "(Reviewing autism data mining studies; drafting and justifying Q1–Q4)",
            "50%",
            "50%",
            "100%",
        ],
        [
            "2. Data Exploration and Quality Audit (Python)\n"
            "(Raw anomaly detection, summary statistics, and Figures 1–3)",
            "50%",
            "50%",
            "100%",
        ],
        [
            "3. Data Cleaning and Preprocessing Strategies (Python)\n"
            "(Deduplication, profile reconciliation, Strategy A vs. B, and Figure 4)",
            "50%",
            "50%",
            "100%",
        ],
        [
            "4. Association Rule Mining (Apriori and FP-Growth)\n"
            "(Threshold benchmarking, anti-leakage filtering, metrics, and Figures 5–6)",
            "50%",
            "50%",
            "100%",
        ],
        [
            "5. Knowledge Evaluation, Visualisations, and Technical Report\n"
            "(Figures 7–8, discussion, conclusion, APA 7th formatting, and proofreading)",
            "50%",
            "50%",
            "100%",
        ],
        [
            "OVERALL CONTRIBUTION PERCENTAGE",
            "50%",
            "50%",
            "100%",
        ],
    ]
    add_styled_table(
        doc,
        headers=[
            "Major Assignment Task",
            "Member 1\nAziel Tan Zheng Chuan\n(261UC240LY)",
            "Member 2\nSee Wing Kit\n(261UC240PJ)",
            "Task Total",
        ],
        rows=contrib_rows,
        col_widths_in=[2.82, 1.50, 1.25, 0.70],
        header_size_pt=8.8,
        body_size_pt=9.2,
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        pad_tb=6.0,
        pad_lr=5.0,
        total_row_last=True,
    )

    p_gap = doc.add_paragraph()
    p_gap.paragraph_format.space_before = Pt(14)
    p_gap.paragraph_format.space_after = Pt(0)
    p_gap.paragraph_format.line_spacing = 1.0

    # Clean bordered declaration box
    sig_tbl = doc.add_table(rows=2, cols=2)
    set_table_borders(sig_tbl, color=BORDER_HEX, sz="6", outer_color=NAVY_HEX)
    stmt_cell = sig_tbl.rows[0].cells[0].merge(sig_tbl.rows[0].cells[1])
    set_cell_shading(stmt_cell, SIG_BG_HEX)
    set_cell_margins(stmt_cell, top_pt=8, bottom_pt=8, left_pt=10, right_pt=10)
    mark_row_cant_split(sig_tbl.rows[0])
    sp = stmt_cell.paragraphs[0]
    sp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 1.3
    set_run_font(sp.add_run("Declaration Statement: "), size_pt=10.5, bold=True, color=BLACK_RGB)
    set_run_font(
        sp.add_run(
            "We confirm that the contribution percentages listed above accurately reflect each member's "
            "genuine work on this assignment and that this submission follows Multimedia University's "
            "academic integrity and plagiarism policies."
        ),
        size_pt=10.5,
        color=BLACK_RGB,
    )

    members = [
        ("Member 1", "Aziel Tan Zheng Chuan", "261UC240LY", "2 January 2027"),
        ("Member 2", "See Wing Kit", "261UC240PJ", "2 January 2027"),
    ]
    mark_row_cant_split(sig_tbl.rows[1])
    for idx, (label, name, sid, dt) in enumerate(members):
        cell = sig_tbl.rows[1].cells[idx]
        set_cell_shading(cell, SIG_BG_HEX)
        set_cell_margins(cell, top_pt=10, bottom_pt=10, left_pt=12, right_pt=12)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.45
        set_run_font(p.add_run(f"{label}\n"), size_pt=10.5, bold=True, color=NAVY_RGB)
        set_run_font(p.add_run("Name: "), size_pt=10.5, bold=True)
        set_run_font(p.add_run(f"{name}\n"), size_pt=10.5)
        set_run_font(p.add_run("Student ID: "), size_pt=10.5, bold=True)
        set_run_font(p.add_run(f"{sid}\n"), size_pt=10.5)
        set_run_font(p.add_run("Signature (Typed): "), size_pt=10.5, bold=True)
        set_run_font(p.add_run(f"{name}\n"), size_pt=10.5, italic=True)
        set_run_font(p.add_run("Date: "), size_pt=10.5, bold=True)
        set_run_font(p.add_run(dt), size_pt=10.5)

    set_table_fixed_widths(sig_tbl, [3.135, 3.135])

    doc.save(str(DOCX_PATH))
    print(f"Saved DOCX: {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_report()
