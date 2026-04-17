# ingestion/parsers.py
"""Multi-format document parsers. Each converts a file to markdown string."""

import os
import re
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from pptx import Presentation
from openpyxl import load_workbook


def _is_bold_paragraph(para) -> bool:
    """Check if all non-empty runs in a paragraph are bold."""
    runs = [r for r in para.runs if r.text.strip()]
    if not runs:
        return False
    return all(r.bold for r in runs)


def _detect_heading_level(text: str, is_bold: bool, word_style: str) -> int:
    """Detect heading level from text patterns and formatting.
    
    Returns:
        0 = not a heading
        1 = H1 (top-level like "1. Introduction")
        2 = H2 (sub-section like "2.1 Defining IIoT")
        3 = H3 (sub-sub like "2.1.1 Details")
    """
    # Word heading styles take priority
    style = word_style.lower()
    if "heading 1" in style:
        return 1
    if "heading 2" in style:
        return 2
    if "heading 3" in style:
        return 3

    # For "Normal" styled paragraphs: detect numbered headings
    # Only if the line is short (< 100 chars) AND bold
    if len(text) > 100:
        return 0

    # Pattern: "6.4 Common Attack Vectors" or "6.4. Common Attack Vectors"
    if re.match(r'^\d+\.\d+\.\d+\.?\s+\S', text) and is_bold:
        return 3
    if re.match(r'^\d+\.\d+\.?\s+\S', text) and is_bold:
        return 2
    if re.match(r'^\d+\.?\s+[A-Z]', text) and is_bold:
        return 1

    # Bold-only short lines without numbers (like "References", "Student Details:")
    if is_bold and len(text) < 60:
        return 2

    return 0


def parse_pdf(path: str) -> str:
    """Extract text from PDF as markdown with page sections."""
    doc = fitz.open(path)
    sections = []
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            sections.append(f"## Page {i + 1}\n\n{text}")
    doc.close()
    return "\n\n".join(sections)


def parse_docx(path: str) -> str:
    """Extract text from DOCX, detecting headings from:
    1. Word heading styles (Heading 1/2/3)
    2. Bold + numbered patterns (e.g., '6.4 Common Attack Vectors')
    3. Bold + short lines (e.g., 'References')
    
    This handles documents where authors use Normal style for everything.
    """
    doc = DocxDocument(path)
    lines = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        style_name = para.style.name if para.style else "Normal"
        is_bold = _is_bold_paragraph(para)
        level = _detect_heading_level(text, is_bold, style_name)

        if level == 1:
            lines.append(f"# {text}")
        elif level == 2:
            lines.append(f"## {text}")
        elif level == 3:
            lines.append(f"### {text}")
        else:
            lines.append(text)

    return "\n\n".join(lines)


def parse_pptx(path: str) -> str:
    """Extract text from PPTX, one slide per markdown section."""
    prs = Presentation(path)
    sections = []
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    t = para.text.strip()
                    if t:
                        texts.append(t)
        if texts:
            sections.append(f"## Slide {i + 1}\n\n" + "\n".join(texts))
    return "\n\n".join(sections)


def parse_xlsx(path: str) -> str:
    """Extract text from XLSX as markdown tables, one sheet per section."""
    wb = load_workbook(path, data_only=True)
    sections = []

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue

        rows = [r for r in rows if any(c is not None for c in r)]
        if not rows:
            continue

        header = rows[0]
        num_cols = len(header)
        col_names = [str(c).strip() if c is not None else f"Col{i+1}" for i, c in enumerate(header)]

        table_lines = ["| " + " | ".join(col_names) + " |"]
        table_lines.append("| " + " | ".join(["---"] * num_cols) + " |")

        for row in rows[1:]:
            cells = list(row) + [None] * (num_cols - len(row))
            cell_strs = [str(c).strip() if c is not None else "" for c in cells[:num_cols]]
            table_lines.append("| " + " | ".join(cell_strs) + " |")

        sections.append(f"## {sheet_name}\n\n" + "\n".join(table_lines))

    if not sections:
        return f"(Empty spreadsheet: {os.path.basename(path)})"

    return "\n\n".join(sections)


def parse_txt(path: str) -> str:
    """Read plain text file. Handles BOM gracefully."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return f.read()


def parse_any(path: str) -> str:
    """Dispatch to the correct parser based on file extension."""
    ext = os.path.splitext(path)[1].lower()
    parsers = {
        ".pdf": parse_pdf,
        ".docx": parse_docx,
        ".pptx": parse_pptx,
        ".xlsx": parse_xlsx,
        ".xls": parse_xlsx,
        ".txt": parse_txt,
    }
    parser = parsers.get(ext)
    if parser is None:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {list(parsers.keys())}")
    return parser(path)