"""Vector figure primitives matching difficulty_signal_dynamics.pdf.

All coordinates and sizes are in points, with the origin at the bottom left.
Text bounds are checked before export; panel IDs refer to data rectangles so
that an axis label from one panel cannot silently cover another panel's data.
"""

import math
import os
from pathlib import Path

import pypdfium2 as pdfium
from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Group, Line, Polygon, Rect, String
from reportlab.lib.colors import Color, HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

BLUE = "#3B82F6"
TEAL = "#2A9D8F"
RED = "#D1495B"
GRID = "#D9D9D9"
INK = "#202124"
SPINE = "#333333"


def _color(value):
    return HexColor(value) if isinstance(value, str) else value


def heat_color(value, limit):
    """Symmetric white-centered scale using the reference blue/red colors."""
    if not math.isfinite(value) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("Heatmap values must be finite and limit positive")
    endpoint = _color(RED if value >= 0 else BLUE)
    fraction = min(abs(value) / limit, 1)
    return Color(*(1 + fraction * (v - 1) for v in (endpoint.red, endpoint.green, endpoint.blue)))


def _register_fonts():
    """Require Arial rather than silently substituting another typeface."""
    if "PaperArial" in pdfmetrics.getRegisteredFontNames():
        return
    candidates = [
        Path("/System/Library/Fonts/Supplemental"),
        Path("/Library/Fonts"),
        Path("/usr/share/fonts/truetype/msttcorefonts"),
    ]
    if os.environ.get("PAPER_ARIAL_FONT_DIR"):
        candidates.insert(0, Path(os.environ["PAPER_ARIAL_FONT_DIR"]).expanduser())
    for folder in candidates:
        for regular, bold in (("Arial.ttf", "Arial Bold.ttf"), ("arial.ttf", "arialbd.ttf")):
            if (folder / regular).is_file() and (folder / bold).is_file():
                pdfmetrics.registerFont(TTFont("PaperArial", str(folder / regular)))
                pdfmetrics.registerFont(TTFont("PaperArialBold", str(folder / bold)))
                return
    raise FileNotFoundError("Arial is required; set PAPER_ARIAL_FONT_DIR to its font directory")


def _intersection(a, b, tolerance=0.2):
    return min(a[2], b[2]) - max(a[0], b[0]) > tolerance and min(a[3], b[3]) - max(a[1], b[1]) > tolerance


class PaperFigure:
    def __init__(self, width_inches, height_inches):
        _register_fonts()
        self.width, self.height = width_inches * 72, height_inches * 72
        self.drawing = Drawing(self.width, self.height)
        self.text_boxes = []
        self.panels = {}

    def register_panel(self, panel_id, rectangle):
        if panel_id in self.panels:
            raise ValueError(f"Duplicate panel ID: {panel_id}")
        x, y, width, height = rectangle
        self.panels[panel_id] = (x, y, x + width, y + height)

    def text(self, x, y, text, size=6.5, anchor="start", bold=False,
             rotation=0, panel="", role="label", color=INK):
        font = "PaperArialBold" if bold else "PaperArial"
        if anchor not in ("start", "middle", "end"):
            raise ValueError(f"Unknown text anchor: {anchor}")
        face = pdfmetrics.getFont(font).face
        missing = {char for char in text if ord(char) not in face.charToGlyph}
        if missing:
            raise ValueError(f"Arial lacks these characters: {missing}")
        string = String(0, 0, text, fontName=font, fontSize=size,
                        textAnchor=anchor, fillColor=_color(color))
        group = Group(string)
        group.translate(x, y)
        group.rotate(rotation)
        self.drawing.add(group)
        width = pdfmetrics.stringWidth(text, font, size)
        dx = {"start": 0, "middle": -width / 2, "end": -width}[anchor]
        ascent, descent = pdfmetrics.getAscentDescent(font, size)
        angle = math.radians(rotation)
        points = [(x + u * math.cos(angle) - v * math.sin(angle),
                   y + u * math.sin(angle) + v * math.cos(angle))
                  for u in (dx, dx + width) for v in (descent, ascent)]
        box = (min(p[0] for p in points), min(p[1] for p in points),
               max(p[0] for p in points), max(p[1] for p in points))
        self.text_boxes.append({"box": box, "text": text, "panel": panel, "role": role})

    def line(self, x1, y1, x2, y2, color=SPINE, width=.6, dash=None):
        self.drawing.add(Line(x1, y1, x2, y2, strokeColor=_color(color),
                              strokeWidth=width, strokeDashArray=dash))

    def scientific_label(self, x, y, base, exponent="-5", suffix=")", size=6.5,
                         anchor="middle", panel="", rotation=0):
        """Typeset scientific units with a true superscript using Arial glyphs."""
        small = size * .7
        pieces = ((base, size, 0), (str(exponent), small, size * .5), (suffix, size, 0))
        widths = [pdfmetrics.stringWidth(text, "PaperArial", font_size)
                  for text, font_size, shift in pieces]
        total = sum(widths)
        left = -{"start": 0, "middle": total / 2, "end": total}[anchor]
        angle = math.radians(rotation)
        for (text, font_size, shift), width in zip(pieces, widths):
            self.text(x + left * math.cos(angle) - shift * math.sin(angle),
                      y + left * math.sin(angle) + shift * math.cos(angle),
                      text, size=font_size, panel=panel, role="units", rotation=rotation)
            left += width

    def rect(self, x, y, w, h, fill=None, stroke=SPINE, width=.6):
        self.drawing.add(Rect(x, y, w, h, fillColor=_color(fill),
                              strokeColor=_color(stroke), strokeWidth=width))

    def marker(self, x, y, kind, color, size=3):
        options = dict(fillColor=_color(color), strokeColor=HexColor("#FFFFFF"), strokeWidth=.35)
        if kind == "o":
            shape = Circle(x, y, size, **options)
        elif kind == "D":
            shape = Polygon([x, y + size * 1.25, x + size, y, x, y - size * 1.25, x - size, y], **options)
        elif kind == "^":
            shape = Polygon([x, y + size * 1.2, x + size, y - size * .8, x - size, y - size * .8], **options)
        elif kind in ("X", "x"):
            a, b = size, size * .38
            shape = Polygon([x-a,y+a-b,x-a+b,y+a,x,y+b,x+a-b,y+a,x+a,y+a-b,
                             x+b,y,x+a,y-a+b,x+a-b,y-a,x,y-b,x-a+b,y-a,x-a,y-a+b,x-b,y], **options)
        else:
            raise ValueError(f"Unknown marker: {kind}")
        self.drawing.add(shape)

    def check_layout(self):
        problems = []
        for item in self.text_boxes:
            x0, y0, x1, y1 = item["box"]
            if x0 < -.2 or y0 < -.2 or x1 > self.width + .2 or y1 > self.height + .2:
                problems.append(f"Text outside page: {item['text']}")
            for panel_id, box in self.panels.items():
                if item["panel"] != panel_id and _intersection(item["box"], box):
                    problems.append(f"Text '{item['text']}' enters panel {panel_id}")
        for index, first in enumerate(self.text_boxes):
            for second in self.text_boxes[index + 1:]:
                if _intersection(first["box"], second["box"]):
                    problems.append(f"Overlapping text: '{first['text']}' / '{second['text']}'")
        if problems:
            raise ValueError("Layout check failed:\n" + "\n".join(problems))
        return {"texts": len(self.text_boxes), "panels": len(self.panels), "overlaps": 0}

    def export(self, output):
        output = Path(output)
        report = self.check_layout()
        output.parent.mkdir(parents=True, exist_ok=True)
        renderPDF.drawToFile(self.drawing, str(output.with_suffix(".pdf")))
        renderSVG.drawToFile(self.drawing, str(output.with_suffix(".svg")))
        with pdfium.PdfDocument(output.with_suffix(".pdf")) as document:
            document[0].render(scale=450 / 72).to_pil().save(output.with_suffix(".png"))
        print(f"Wrote {output}.{{pdf,png,svg}}; layout: {report}")
