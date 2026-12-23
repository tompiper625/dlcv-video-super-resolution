"""Render the A data-design slide from a REDS triplet and its paired controlled sample."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare_data import downsample, read_rgb


PAPER = '#fbfbf8'
INK = '#122c33'
BODY = '#384d50'
ACCENT = '#0b6966'
RULE = '#b9c8c5'
MASK_COLORS = ((255, 168, 42), (28, 188, 215), (222, 74, 150))
TILE = 208
PANEL_X = (615, 895, 1175, 1545)


@lru_cache(maxsize=None)
def font(size, bold):
    names = (('DejaVuSans-Bold.ttf', 'arialbd.ttf', 'LiberationSans-Bold.ttf') if bold
             else ('DejaVuSans.ttf', 'arial.ttf', 'LiberationSans-Regular.ttf'))
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1: the built-in bitmap face can still be enlarged.
        return ImageFont.load_default()


def label(canvas, x, y, value, size=25, fill=BODY, bold=False, right=False):
    face = font(size, bold)
    if isinstance(face, ImageFont.FreeTypeFont):
        ImageDraw.Draw(canvas).text((x, y), value, font=face, fill=fill,
                                    anchor='rt' if right else 'lt')
        return
    bounds = face.getbbox(value)
    width, height = max(1, bounds[2] - bounds[0]), max(1, bounds[3] - bounds[1])
    bitmap = Image.new('L', (width, height))
    ImageDraw.Draw(bitmap).text((-bounds[0], -bounds[1]), value, font=face, fill=255)
    mask = bitmap.resize((round(width * size / 12), round(height * size / 12)),
                         Image.Resampling.NEAREST)
    canvas.paste(fill, (x - mask.width if right else x, y, x if right else x + mask.width,
                        y + mask.height), mask)


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def mask_overlay(target, masks, valid):
    a, b = [np.asarray(image) > 0 for image in masks]
    base = np.array(target, dtype=np.float32)
    for area, color in zip((a & ~b, b & ~a, a & b), MASK_COLORS):
        base[area] = 0.28 * base[area] + 0.72 * np.array(color)
    overlay = Image.fromarray(base.round().astype(np.uint8))
    x0, y0, x1, y1 = valid
    brush = ImageDraw.Draw(overlay)
    brush.rectangle((x0 - 1, y0 - 1, x1, y1), outline=(24, 36, 40), width=3)
    brush.rectangle((x0, y0, x1 - 1, y1 - 1), outline='white', width=1)
    return overlay, float((a | b)[y0:y1, x0:x1].mean())


def panel_row(canvas, y, frames):
    for x, name, image in zip(PANEL_X, ('Previous LR', 'Center LR', 'Next LR', 'Target HR'), frames):
        label(canvas, x, y - 39, name, size=24, bold=True)
        canvas.paste(image.resize((TILE, TILE), Image.Resampling.NEAREST), (x, y))
    brush = ImageDraw.Draw(canvas)
    middle = y + TILE // 2
    brush.line((1431, middle, 1491, middle), fill=ACCENT, width=5)
    brush.polygon(((1487, middle - 10), (1501, middle), (1487, middle + 10)), fill=ACCENT)


def section(canvas, y, title, summary):
    label(canvas, 66, y, title, size=36, bold=True)
    label(canvas, 1854, y + 8, summary, size=25, fill=ACCENT, right=True)
    ImageDraw.Draw(canvas).line((66, y + 49, 1854, y + 49), fill=RULE, width=2)


def build(root, output):
    controlled = root / 'controlled'
    rows = jsonl(controlled / 'manifest.jsonl')
    sources = jsonl(controlled / 'sources.jsonl')
    # Fixed in advance for illustration: first held-out val_sharp ID, largest shift and union.
    source = min((s for s in sources if s['root_key'] == 'reds'), key=lambda s: s['source_id'])
    source_id = source['source_id']
    example = next(r for r in rows if r['meta']['source_id'] == source_id and
                   r['meta']['displacement_lr'] == 7.5 and r['meta']['occlusion_level'] == 0.25)
    samples = jsonl(root / 'manifests/reds/manifest.jsonl')
    triplet = next(r for r in samples if r['meta']['source_id'] == source_id and
                   r['hr_frames'][1] == source['image'] and r['meta']['split'] == 'test')
    reds = root / 'data/reds/val_sharp'
    natural = [read_rgb(reds, path) for path in triplet['hr_frames']]
    box = source['center_crop_xyxy_hr']
    if any(edge % 2 for edge in box):
        raise ValueError('Displayed natural LR crop must align to the HR crop at a factor of two')
    box_lr = tuple(edge // 2 for edge in box)
    natural_lr = [downsample(frame).crop(box_lr) for frame in natural]
    target = read_rgb(controlled, example['hr_center'])
    if not np.array_equal(np.asarray(natural[1].crop(box)), np.asarray(target)):
        raise ValueError('The two rows must use exactly the same center target')
    controlled_lr = [read_rgb(controlled, path) for path in example['lr_frames']]
    masks = []
    for path in example['occlusion_masks']:
        with Image.open(controlled / path) as mask:
            masks.append(mask.convert('L'))
    overlay, union = mask_overlay(target, masks, example['meta']['valid_xyxy_hr'])
    if union != example['meta']['occlusion_level']:
        raise ValueError('Mask coverage differs from its displayed condition')

    canvas = Image.new('RGB', (1920, 1080), PAPER)
    label(canvas, 64, 34, 'Three low-resolution frames, one high-resolution target',
          size=56, fill=INK, bold=True)
    label(canvas, 66, 113, 'Natural video supplies training pairs. A controlled test varies displacement and occlusion on a fixed center frame.',
          size=27)
    groups = json.loads((root / 'manifests/reds/splits.json').read_text(encoding='utf-8'))
    train, val, test = (len(groups[name]) for name in ('train', 'val', 'test'))
    section(canvas, 185, 'Natural video', f'{train + val + test} source clips    |    {train} train    {val} validation    {test} test')
    label(canvas, 66, 257, 'Source frame and crop', size=24, bold=True)
    scene = natural[1].resize((384, 216), Image.Resampling.LANCZOS)
    sx, sy = scene.width / natural[1].width, scene.height / natural[1].height
    locator = tuple(round(v * scale) for v, scale in zip(box, (sx, sy, sx, sy)))
    brush = ImageDraw.Draw(scene)
    brush.rectangle(locator, outline=INK, width=4)
    brush.rectangle(locator, outline='white', width=2)
    canvas.paste(scene, (66, 296))
    panel_row(canvas, 296, [*natural_lr, target])
    numbers = ', '.join(str(int(Path(name).stem)) for name in triplet['hr_frames'])
    label(canvas, 66, 535, f'REDS test clip {source_id}, frames {numbers}.', size=24)
    label(canvas, PANEL_X[0], 535, f'Input crops {natural_lr[0].width} x {natural_lr[0].height} px    |    Target crop {target.width} x {target.height} px    |    Equal display size',
          size=24)

    by_source = Counter(r['meta']['source_id'] for r in rows)
    if len(set(by_source.values())) != 1:
        raise ValueError('Paired comparison requires the same number of conditions per source')
    shifts = {r['meta']['displacement_lr'] for r in rows}
    levels = {r['meta']['occlusion_level'] for r in rows}
    if len(shifts) * len(levels) != next(iter(by_source.values())):
        raise ValueError('Displayed factors do not match the number of paired conditions')
    section(canvas, 594, 'Controlled test',
            f'{len(by_source)} held-out clips   x   {len(shifts)} shifts   x   {len(levels)} occlusion levels   =   {len(rows)} triplets')
    label(canvas, 66, 666, 'Masks on the HR center', size=24, bold=True)
    canvas.paste(overlay.resize((TILE, TILE), Image.Resampling.NEAREST), (66, 705))
    legend = ImageDraw.Draw(canvas)
    for i, (color, name) in enumerate(zip(MASK_COLORS, ('Previous only', 'Next only', 'Both hidden'))):
        y = 724 + i * 44
        legend.rectangle((296, y, 316, y + 20), fill=color)
        label(canvas, 329, y, name, size=23)
    legend.rectangle((296, 856, 316, 876), fill='white', outline=INK, width=2)
    label(canvas, 329, 856, 'Evaluation area', size=23)
    panel_row(canvas, 705, [*controlled_lr, target])
    label(canvas, 66, 939, f'Fixed center from clip {source_id}, frame {int(Path(source["image"]).stem)}.', size=24)
    axis = 'horizontal' if source['axis'] == 'x' else 'vertical'
    displacement = example['meta']['displacement_lr']
    label(canvas, PANEL_X[0], 939, f'{displacement:g} LR px per neighbor ({axis}, opposite directions)    |    {union:.0%} of valid HR area occluded',
          size=23)
    ImageDraw.Draw(canvas).line((66, 997, 1854, 997), fill=RULE, width=2)
    label(canvas, 66, 1020, 'REDS imagery by S. Nah et al., NTIRE 2019 (CC BY 4.0). Crops, downsampling and simulated occlusion by the project team.',
          size=21)
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    output = args.out or args.root / 'a_data_figure.png'
    build(args.root, output)
    print(output)


if __name__ == '__main__':
    main()
