"""Genera el documento académico de PrevIA en dos formatos:

1. Word (.docx) con portada (logo IPL) y estructura completa.
2. Markdown (.md) para lectura rápida y control de versiones.

Ejecución:
    python build_doc.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import docx.opc.constants
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.config import BASE_DIR, DOCS_DIR
from src.document import DOCUMENT, REPO_LABEL, REPO_URL, SUBTITLE, TITLE

PORTADA = BASE_DIR / "portada.png"
ARQUITECTURA = BASE_DIR / "assets" / "arquitectura.png"

AZUL = RGBColor(0x1B, 0x2A, 0x49)
GRIS = RGBColor(0x44, 0x44, 0x44)


def _fix_encoding() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass


def add_hyperlink(paragraph, url: str, text: str) -> None:
    """Añade un hipervínculo externo clicable a un párrafo de python-docx."""
    part = paragraph.part
    r_id = part.relate_to(
        url,
        docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK,
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")

    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rpr.append(color)

    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)

    new_run.append(rpr)
    text_el = OxmlElement("w:t")
    text_el.text = text
    new_run.append(text_el)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def build_docx(output_path: Path) -> Path:
    doc = Document()

    # Estilos base.
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.font.color.rgb = GRIS

    # ----------------------------------------------------------------- #
    # Portada
    # ----------------------------------------------------------------- #
    if PORTADA.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(str(PORTADA), width=Inches(6.2))
    else:
        # Portada de respaldo si no existe la imagen.
        t = doc.add_paragraph()
        t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = t.add_run("Instituto Profesional IPL")
        r.font.size = Pt(26)
        r.font.bold = True
        r.font.color.rgb = AZUL

    doc.add_page_break()

    # Título del documento.
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = tp.add_run(TITLE)
    tr.font.size = Pt(18)
    tr.font.bold = True
    tr.font.color.rgb = AZUL

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sr = sp.add_run(SUBTITLE)
    sr.font.size = Pt(12)
    sr.font.italic = True
    sr.font.color.rgb = GRIS

    # Enlace al repositorio del proyecto.
    rp = doc.add_paragraph()
    rp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rp_run = rp.add_run("Repositorio del proyecto: ")
    rp_run.font.size = Pt(11)
    rp_run.font.bold = True
    add_hyperlink(rp, REPO_URL, REPO_URL)

    doc.add_paragraph()

    # ----------------------------------------------------------------- #
    # Cuerpo del documento
    # ----------------------------------------------------------------- #
    for kind, content in DOCUMENT:
        if kind == "h1":
            h = doc.add_heading(level=1)
            run = h.add_run(content)
            run.font.color.rgb = AZUL
        elif kind == "h2":
            h = doc.add_heading(level=2)
            run = h.add_run(content)
            run.font.color.rgb = AZUL
        elif kind == "p":
            doc.add_paragraph(content)
        elif kind == "bullet":
            for item in content:
                doc.add_paragraph(item, style="List Bullet")
        elif kind == "refs":
            for text, url in content:
                p = doc.add_paragraph(style="List Bullet")
                add_hyperlink(p, url, text)
        elif kind == "link":
            text, url = content
            p = doc.add_paragraph()
            add_hyperlink(p, url, text)
        elif kind == "table":
            rows = content
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.style = "Light Grid Accent 1"
            for i, row in enumerate(rows):
                for j, cell in enumerate(row):
                    table.rows[i].cells[j].text = cell
            doc.add_paragraph()

    # ----------------------------------------------------------------- #
    # Diagrama de arquitectura (material de apoyo)
    # ----------------------------------------------------------------- #
    doc.add_page_break()
    h = doc.add_heading(level=1)
    run = h.add_run("Anexo: Arquitectura de la solución")
    run.font.color.rgb = AZUL
    if ARQUITECTURA.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(str(ARQUITECTURA), width=Inches(6.2))

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)
    return output_path


def build_markdown(output_path: Path) -> Path:
    lines = [
        f"# {TITLE}",
        "",
        f"*{SUBTITLE}*",
        "",
        f"**Repositorio del proyecto:** [{REPO_URL}]({REPO_URL})",
        "",
    ]
    for kind, content in DOCUMENT:
        if kind == "h1":
            lines += [f"## {content}", ""]
        elif kind == "h2":
            lines += [f"### {content}", ""]
        elif kind == "p":
            lines += [content, ""]
        elif kind == "bullet":
            lines += [f"- {item}" for item in content] + [""]
        elif kind == "refs":
            lines += [f"- [{text}]({url})" for text, url in content] + [""]
        elif kind == "link":
            text, url = content
            lines += [f"[{text}]({url})", ""]
        elif kind == "table":
            header = content[0]
            lines.append("| " + " | ".join(header) + " |")
            lines.append("|" + "---|" * len(header))
            for row in content[1:]:
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def main() -> None:
    _fix_encoding()
    docx_path = build_docx(DOCS_DIR / "Proyecto_Integrador_PrevIA.docx")
    md_path = build_markdown(DOCS_DIR / "proyecto_integrador.md")
    print(f"Documento Word generado: {docx_path}")
    print(f"Documento Markdown generado: {md_path}")


if __name__ == "__main__":
    main()
