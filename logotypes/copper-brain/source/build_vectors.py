#!/usr/bin/env python3
"""Trace the selected copper brain painting into genuine colored SVG paths.

Requires ImageMagick, Potrace, Python 3 and NumPy. The original PNG is the
authoritative painting; the SVG approximates its shading with 64 flat colors.
No bitmap or external font is embedded in the SVG.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'neurotik-copper-brain.png'
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)


def tag(name):
    return f'{{{SVG}}}{name}'


def run(*args):
    return subprocess.check_output([str(arg) for arg in args])


def main():
    width, height = map(int, run('magick', 'identify', '-format', '%w %h', SOURCE).split())
    quantized = np.frombuffer(run('magick', SOURCE, '-alpha', 'off', '+dither',
                                 '-colors', '64', '-depth', '8', 'RGB:-'), dtype=np.uint8)
    pixels = quantized.reshape(height, width, 3)
    palette, inverse, counts = np.unique(pixels.reshape(-1, 3), axis=0,
                                        return_inverse=True, return_counts=True)
    labels = inverse.reshape(height, width)
    background = int(np.argmax(counts))
    color = lambda index: '#' + ''.join(f'{v:02x}' for v in palette[index])
    root = ET.Element(tag('svg'), {'version': '1.1', 'width': str(width), 'height': str(height),
                                  'viewBox': f'0 0 {width} {height}', 'role': 'img',
                                  'aria-labelledby': 'title description'})
    ET.SubElement(root, tag('title'), {'id': 'title'}).text = 'Neurotik — copper induction brain'
    ET.SubElement(root, tag('desc'), {'id': 'description'}).text = (
        'Detailed copper-wound brain with ceramic insulators, engraved brass straps and NEUROTIK lettering. '
        'Vector tracing of the approved painting using 64 colors; all artwork is paths.')
    ET.SubElement(root, tag('rect'), {'width': str(width), 'height': str(height),
                                    'fill': color(background)})
    layers = ET.SubElement(root, tag('g'), {'transform': 'scale(0.5)'})
    contours = 0
    with tempfile.TemporaryDirectory(prefix='neurotik-copper-brain-trace-') as temporary:
        work = Path(temporary)
        for index in np.argsort(np.dot(palette, [.2126, .7152, .0722])):
            if index == background:
                continue
            pbm, enlarged, traced = work/'mask.pbm', work/'large.pbm', work/'traced.svg'
            mask = labels == index
            pbm.write_bytes(f'P4\n{width} {height}\n'.encode('ascii')
                            + np.packbits(mask, axis=1).tobytes())
            run('magick', pbm, '-resize', '200%', '-threshold', '50%', enlarged)
            run('potrace', enlarged, '--svg', '--group', '--turdsize', '2',
                '--alphamax', '1', '--opttolerance', '0.15', '--output', traced)
            group = ET.parse(traced).getroot().find(tag('g'))
            assert group is not None
            group.set('id', f'color-{index}')
            group.set('fill', color(index))
            paths = list(group.iter(tag('path')))
            assert all(set(path.attrib) == {'d'} and path.get('d').startswith('M') for path in paths)
            assert all(not child.attrib for child in group.iter(tag('g')) if child is not group)
            contours += len(paths)
            # Preserve every contour while avoiding hundreds of thousands of redundant DOM nodes.
            for child in list(group):
                group.remove(child)
            ET.SubElement(group, tag('path'), {'d': ' '.join(path.get('d') for path in paths)})
            # Slight overlap prevents antialiasing gaps between adjacent color regions.
            group.set('stroke', color(index))
            group.set('stroke-width', '8')
            group.set('stroke-linejoin', 'round')
            layers.append(group)
    target = ROOT/'neurotik-copper-brain.svg'
    ET.ElementTree(root).write(target, encoding='utf-8', xml_declaration=True)
    assert not list(root.iter(tag('image')))
    assert not list(root.iter(tag('text')))
    manifest = {
        'source': SOURCE.name,
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'svg': target.name,
        'svg_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
        'colors': len(palette),
        'path_elements': len(list(root.iter(tag('path')))),
        'traced_components': contours,
        'embedded_rasters': 0,
        'external_fonts': 0,
        'bytes': target.stat().st_size,
        'method': '64-color quantization, 2x masks, Potrace cubic Bezier contours',
        'note': 'Color tracing approximates the painted gradients; the original PNG is retained.',
    }
    (ROOT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
