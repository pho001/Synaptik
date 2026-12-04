#!/usr/bin/env python3
"""Build genuine path-only SVG artwork from the selected R2 engraving.

Requires Potrace, ImageMagick, HarfBuzz CLI tools, Python 3 and NumPy.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source" / "R2-original.png"
FONT = ROOT / "fonts" / "Cinzel-Variable.ttf"
SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
INK_LEVELS = ((83.3333, "#aaaaaa"), (50.0, "#555555"), (16.6667, "#000000"))
TRACKING = 20.0  # Per-character spacing, in the font's 1000-unit coordinate system.
WORD = "NEUROTIK"


def tag(name: str) -> str:
    return f"{{{SVG}}}{name}"


def run(*args: object) -> bytes:
    return subprocess.check_output([str(arg) for arg in args])


def document(viewbox: str, width: int, height: int, title: str) -> ET.Element:
    root = ET.Element(tag("svg"), {
        "version": "1.1", "width": str(width), "height": str(height),
        "viewBox": viewbox, "role": "img", "aria-labelledby": "title",
    })
    ET.SubElement(root, tag("title"), {"id": "title"}).text = title
    return root


def save(path: Path, root: ET.Element) -> None:
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    rgb = np.frombuffer(run("magick", SOURCE, "-alpha", "off", "-depth", "8", "RGB:-"),
                        dtype=np.uint8).reshape(1024, 1536, 3).astype(np.int16)
    red, green, blue = rgb.transpose(2, 0, 1)
    core_mask = (green - red > 20) & (blue - red > 15) & (green > 70)
    core_y, core_x = np.where(core_mask)
    core_box = [int(core_x.min()), int(core_y.min()),
                int(core_x.max()) + 1, int(core_y.max()) + 1]
    core_rgb = np.median(rgb[core_mask], axis=0).astype(int)
    core_color = "#" + "".join(f"{v:02x}" for v in core_rgb)

    with tempfile.TemporaryDirectory(prefix="neurotik-vectors-") as scratch:
        work = Path(scratch)
        layers = []
        for index, (threshold, color) in enumerate(INK_LEVELS):
            bitmap, traced = work / f"layer-{index}.pbm", work / f"layer-{index}.svg"
            run("magick", SOURCE, "-crop", "1536x800+0+0", "+repage",
                "-colorspace", "gray", "-resize", "400%", "-threshold", f"{threshold}%", bitmap)
            run("potrace", bitmap, "--svg", "--group", "--turdsize", "3",
                "--alphamax", "1", "--opttolerance", "0.15", "--output", traced)
            group = ET.parse(traced).getroot().find(tag("g"))
            assert group is not None
            group.set("fill", color)
            group.set("id", f"engraving-tone-{index + 1}")
            layers.append(group)

        brain = ET.Element(tag("g"), {"id": "brain"})
        engraving = ET.SubElement(brain, tag("g"), {"transform": "scale(0.25)"})
        # An opaque white brain silhouette preserves the engraved highlights on any background.
        largest = max(layers[0].iter(tag("path")), key=lambda p: len(p.get("d", "")))
        outside = re.split(r"[zZ]", largest.get("d", ""), maxsplit=1)[0] + "z"
        paper = ET.SubElement(engraving, tag("g"), {
            "id": "engraving-paper", "fill": "#ffffff",
            "transform": layers[0].get("transform", ""),
        })
        ET.SubElement(paper, tag("path"), {"d": outside})
        for group in layers:
            engraving.append(group)
        x0, y0, x1, y1 = core_box
        ET.SubElement(brain, tag("rect"), {
            "id": "turquoise-core", "x": str(x0), "y": str(y0),
            "width": str(x1 - x0), "height": str(y1 - y0),
            "rx": "0.6", "fill": core_color,
        })

        font_svg = work / "wordmark.svg"
        run("hb-vector", "--variations=wght=900", "--font-size=1000", "--ink",
            "--margin=0", "--background=none", f"--output-file={font_svg}", FONT, WORD)
        font_root = ET.parse(font_svg).getroot()
        bounds = [float(v) for v in font_root.get("viewBox", "").split()]
        glyphs = font_root.find(tag("g"))
        assert glyphs is not None and len(glyphs) == len(WORD)
        for i, glyph in enumerate(glyphs):
            glyph.set("transform", f"translate({i * TRACKING:g},0)")
        xmin, ymin, word_width, word_height = bounds
        word_width += TRACKING * (len(WORD) - 1)
        scale = 1040.0 / word_width
        word_transform = (f"translate(248,820) scale({scale:.10f}) "
                          f"translate({-xmin:g},{-ymin:g})")
        wordmark = ET.Element(tag("g"), {
            "id": "wordmark-outlined", "fill": "#000000", "transform": word_transform,
            "aria-label": WORD,
        })
        wordmark.append(glyphs)

        logo = document("0 0 1536 1024", 1536, 1024,
                        "Neurotik — R2 engraving and Cinzel Black wordmark, all outlines")
        logo.append(copy.deepcopy(brain))
        logo.append(copy.deepcopy(wordmark))
        save(ROOT / "neurotik-r2-outlined.svg", logo)

        emblem = document("363 48 810 754", 810, 754, "Neurotik — standalone R2 brain engraving")
        emblem.append(copy.deepcopy(brain))
        save(ROOT / "neurotik-r2-brain.svg", emblem)

        word_only = document(f"{xmin:g} {ymin:g} {word_width:g} {word_height:g}",
                             1040, round(word_height * scale), "Neurotik — Cinzel Black outlined wordmark")
        word_only.append(copy.deepcopy(glyphs))
        save(ROOT / "neurotik-wordmark-cinzel-black.svg", word_only)

        shaped = json.loads(run("hb-shape", "--variations=wght=900", "--font-size=100000",
                                "--output-format=json", FONT, WORD))
        cursor, xs = 0.0, []
        for i, item in enumerate(shaped):
            xs.append(cursor / 100.0 + item["dx"] / 100.0 + i * TRACKING)
            cursor += item["ax"]

        editable = document("0 0 1536 1024", 1536, 1024,
                            "Neurotik — R2 engraving with editable Cinzel Black text")
        defs = ET.SubElement(editable, tag("defs"))
        ET.SubElement(defs, tag("style"), {"type": "text/css"}).text = (
            "@font-face{font-family:'Cinzel';src:url(data:font/ttf;base64,"
            + base64.b64encode(FONT.read_bytes()).decode("ascii")
            + ") format('truetype');font-weight:400 900;font-style:normal;}"
        )
        editable.append(copy.deepcopy(brain))
        text_group = ET.SubElement(editable, tag("g"), {"transform": word_transform})
        ET.SubElement(text_group, tag("text"), {
            "id": "wordmark-editable", "font-family": "Cinzel", "font-size": "1000",
            "font-weight": "900", "font-style": "normal", "fill": "#000000",
            "x": " ".join(f"{x:g}" for x in xs), "y": "0", "font-kerning": "none",
        }).text = WORD
        save(ROOT / "neurotik-r2-editable.svg", editable)

    stats = {}
    for name in ("neurotik-r2-outlined.svg", "neurotik-r2-brain.svg",
                 "neurotik-wordmark-cinzel-black.svg", "neurotik-r2-editable.svg"):
        file = ROOT / name
        root = ET.parse(file).getroot()
        assert not list(root.iter(tag("image"))), "Unexpected embedded raster"
        if "editable" not in name:
            assert not list(root.iter(tag("text"))), "Expected outlined lettering"
        paths = list(root.iter(tag("path")))
        stats[name] = {
            "bytes": file.stat().st_size, "path_elements": len(paths),
            "closed_contours": sum(len(re.findall(r"[zZ]", p.get("d", ""))) for p in paths),
            "embedded_rasters": 0, "editable_text": "editable" in name,
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        }
    manifest = {
        "project": "Neurotik", "date": "2026-11-22", "source": "source/R2-original.png",
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "font": {"family": "Cinzel", "weight": 900, "style": "Black", "tracking_units": TRACKING,
                 "file": "fonts/Cinzel-Variable.ttf", "license": "fonts/OFL.txt",
                 "source_url": "https://github.com/google/fonts/tree/main/ofl/cinzel",
                 "sha256": hashlib.sha256(FONT.read_bytes()).hexdigest()},
        "brain": {"method": "Potrace cubic Bezier tracing of 4x-upsampled luminance masks",
                  "grayscale_ink_levels": [0, 85, 170, 255], "background": "transparent",
                  "white_highlights": "opaque white silhouette under engraved ink layers",
                  "core_color": core_color, "core_bounds": core_box,
                  "note": "Threshold vectorization approximates raster shading; fine linework is retained as filled contours."},
        "files": stats,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"font": "Cinzel Black 900", "files": stats}, indent=2))


if __name__ == "__main__":
    main()
