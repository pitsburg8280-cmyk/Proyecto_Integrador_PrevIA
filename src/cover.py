"""Generador de la portada del documento PrevIA.

Crea una portada académica en A4 vertical (150 DPI) con el logo oficial de la
universidad y el título correcto del proyecto (sustituye la portada anterior,
que correspondía a otro trabajo).

Ejecución:
    python -m src.cover
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.config import BASE_DIR

LOGO_PATH = BASE_DIR / "logo_ipl.png"
OUTPUT_PATH = BASE_DIR / "portada.png"

# Paleta de color.
AZUL = (27, 42, 73)        # #1B2A49 azul institucional
AZUL_CLARO = (46, 134, 171)  # acento
GRIS = (68, 68, 68)
GRIS_CLARO = (120, 120, 120)
BLANCO = (255, 255, 255)

WIDTH, HEIGHT = 1240, 1754  # A4 a 150 DPI

FONT_DIRS = [Path("C:/Windows/Fonts")]


def _find_font(name_candidates: list[str]) -> str | None:
    for d in FONT_DIRS:
        if not d.exists():
            continue
        for name in name_candidates:
            p = d / name
            if p.exists():
                return str(p)
    return None


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "arial.ttf", "verdana.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "verdana.ttf"]
    )
    path = _find_font(candidates)
    if path:
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    """Parte el texto en líneas que caben en max_width."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=font) <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def build_cover(output_path: Path = OUTPUT_PATH) -> Path:
    img = Image.new("RGB", (WIDTH, HEIGHT), BLANCO)
    draw = ImageDraw.Draw(img)

    # Banda superior institucional.
    band_h = 150
    draw.rectangle([0, 0, WIDTH, band_h], fill=AZUL)
    draw.rectangle([0, band_h, WIDTH, band_h + 10], fill=AZUL_CLARO)

    # Logo centrado, con padding blanco para que resalte sobre la banda.
    logo = Image.open(LOGO_PATH).convert("RGBA")
    logo_w = 200
    ratio = logo.height / logo.width
    logo_h = int(logo_w * ratio)
    logo = logo.resize((logo_w, logo_h), Image.LANCZOS)

    # Caja blanca detrás del logo.
    pad = 24
    box_w = logo_w + 2 * pad
    box_h = logo_h + 2 * pad
    box_x = (WIDTH - box_w) // 2
    box_y = band_h + 50
    draw.rounded_rectangle(
        [box_x, box_y, box_x + box_w, box_y + box_h],
        radius=18,
        fill=BLANCO,
        outline=AZUL_CLARO,
        width=3,
    )
    img.paste(logo, (box_x + pad, box_y + pad), logo)

    y = box_y + box_h + 46

    # Nombre institucional.
    font_inst = _load_font(30, bold=False)
    draw.text((WIDTH // 2, y), "INSTITUTO PROFESIONAL IPL", font=font_inst, fill=AZUL_CLARO, anchor="ma")
    y += 52

    # Etiqueta del proyecto.
    font_label = _load_font(26, bold=True)
    draw.text((WIDTH // 2, y), "PROYECTO INTEGRADOR", font=font_label, fill=GRIS_CLARO, anchor="ma")
    y += 64

    # Título principal.
    font_title = _load_font(96, bold=True)
    draw.text((WIDTH // 2, y), "PrevIA", font=font_title, fill=AZUL, anchor="ma")
    y += 128

    # Subtítulo descriptivo (con salto de línea).
    subtitle = (
        "Sistema inteligente y explicable para la identificación de indicadores "
        "asociados con prediabetes y diabetes mediante aprendizaje automático"
    )
    font_sub = _load_font(34, bold=False)
    sub_lines = _wrap(draw, subtitle, font_sub, WIDTH - 180)
    for line in sub_lines:
        draw.text((WIDTH // 2, y), line, font=font_sub, fill=GRIS, anchor="ma")
        y += 48

    # Línea separadora.
    y += 30
    draw.line([(WIDTH // 2 - 220, y), (WIDTH // 2 + 220, y)], fill=AZUL_CLARO, width=3)
    y += 54

    # Bloque de información.
    font_info = _load_font(30, bold=False)
    info_lines = [
        ("Ingeniería en Inteligencia Artificial", font_info, GRIS),
        ("Modalidad: Prototipo o Producto Digital", font_info, GRIS),
    ]
    for text, font, color in info_lines:
        draw.text((WIDTH // 2, y), text, font=font, fill=color, anchor="ma")
        y += 48

    y += 30
    font_author = _load_font(34, bold=True)
    draw.text((WIDTH // 2, y), "Autor: Álvaro", font=font_author, fill=AZUL, anchor="ma")
    y += 60

    font_year = _load_font(28, bold=False)
    draw.text((WIDTH // 2, y), "2026", font=font_year, fill=GRIS_CLARO, anchor="ma")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)
    return output_path


if __name__ == "__main__":
    p = build_cover()
    print(f"Portada generada: {p}")
