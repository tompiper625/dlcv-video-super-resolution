"""Build the paired motion/occlusion test set from held-out REDS source images."""

import argparse
import hashlib
import json
import random
import re
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw

from prepare_data import downsample, write_manifest


SIZE = 160
VALID = (20, 20, 140, 140)
SHIFTS_HR = (0, 3, 7, 15)
LEVELS = (0, 10, 25)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def collect_sources(args):
    groups = json.loads(args.splits.read_text(encoding='utf-8'))
    used_ids = groups['train'] + groups['val'] + groups['test']
    if not groups['test'] or len(used_ids) != len(set(used_ids)):
        raise ValueError('Expected nonempty test split and disjoint REDS video IDs')
    sources = []
    for clip in sorted(groups['test']):
        frames = sorted(p for p in (args.reds_root / clip).glob('*.png') if p.stem.isdigit())
        if not frames:
            raise ValueError(f'Missing held-out REDS frames for {clip}')
        middle = frames[len(frames) // 2].relative_to(args.reds_root)
        sources.append({'source_id': clip, 'clip_id': clip, 'dataset': 'REDS val_sharp',
                        'root_key': 'reds', 'image': middle.as_posix()})
    if bool(args.extra_sources) != bool(args.extra_root):
        raise ValueError('Supply both --extra-sources and --extra-root together')
    if args.extra_sources:
        for line in args.extra_sources.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            source = json.loads(line)
            if source['source_id'] in used_ids:
                raise ValueError(f'Extra source ID collides with a REDS split: {source}')
            source.setdefault('clip_id', source['source_id'])
            source.setdefault('dataset', 'extra')
            source['root_key'] = 'extra'
            sources.append(source)
    ids = [s['source_id'] for s in sources]
    videos = [(s['dataset'], s['clip_id']) for s in sources]
    if len(set(ids)) != len(ids) or len(set(videos)) != len(videos):
        raise ValueError('Select one image per distinct source ID and video')
    for source in sources:
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', source['source_id']):
            raise ValueError(f'Use a filesystem-safe source ID: {source}')
        image = Path(source['image'])
        if image.is_absolute() or image.drive or '..' in image.parts:
            raise ValueError(f'Expected a relative source image path: {image}')
        source['image'] = image.as_posix()
    return sources


def occluders(source_id, seed):
    """Make two fixed textures and nested, partly overlapping masks in center coordinates."""
    key = hashlib.sha256(f'{seed}/{source_id}'.encode()).digest()
    rng = random.Random(int.from_bytes(key[:8], 'big'))
    cx, cy = rng.randint(58, 102), rng.randint(58, 102)
    transpose = rng.choice((False, True))
    swap_neighbors = rng.choice((False, True))
    yy, xx = np.indices((SIZE, SIZE))
    textures = []
    for _ in range(2):
        color = np.array([rng.randint(35, 225) for _ in range(3)])
        contrast = rng.randint(35, 65)
        period = rng.randint(7, 13)
        phase = rng.randrange(period)
        band = (xx + rng.choice((-1, 1)) * yy + phase) % period < period // 3
        pixels = np.clip(color + contrast * band[..., None], 0, 255)
        textures.append(Image.fromarray(pixels.astype(np.uint8)))

    masks = {}
    # The valid area is 120x120, so these two union rectangles cover exactly 10% and 25%.
    for level, width, height, overlap in ((0, 0, 0, 0), (10, 48, 30, 10), (25, 75, 48, 15)):
        left = cx - width // 2
        top = cy - height // 2
        first = np.zeros((SIZE, SIZE), dtype=np.uint8)
        second = np.zeros_like(first)
        first[top:top + height, left:left + (width + overlap) // 2] = 255
        second[top:top + height, left + (width - overlap) // 2:left + width] = 255
        pair = [first.T, second.T] if transpose else [first, second]
        if swap_neighbors:
            pair.reverse()
        masks[level] = [Image.fromarray(mask.copy()) for mask in pair]
    return masks, textures


def measure_masks(masks):
    a, b = [np.asarray(mask.crop(VALID)) > 0 for mask in masks]
    return {'occlusion_ratio': float((a | b).mean()),
            'one_sided_ratio': float((a ^ b).mean()),
            'both_ratio': float((a & b).mean())}


def prepare_source(output, source, input_path, axis, seed):
    with Image.open(input_path) as original:
        image = original.convert('RGB')
    if min(image.size) < SIZE + 2 * max(SHIFTS_HR):
        raise ValueError(f'Need at least {SIZE + 2 * max(SHIFTS_HR)} pixels on both axes: {input_path}')
    left, top = (image.width - SIZE) // 2, (image.height - SIZE) // 2
    box = (left, top, left + SIZE, top + SIZE)
    source.update({'center_crop_xyxy_hr': list(box), 'source_size_wh': list(image.size),
                   'axis': axis, 'generator_seed': seed})
    source_id = source['source_id']
    relative = Path('images') / source_id
    target = output / relative
    target.mkdir(parents=True)
    center = image.crop(box)
    center.save(target / 'hr_center.png')
    downsample(center).save(target / 'lr_center.png')
    mask_sets, textures = occluders(source_id, seed)
    rows = []
    for level in LEVELS:
        masks = mask_sets[level]
        mask_names = [f'o{level:02d}_mask_{side}.png' for side in ('prev', 'next')]
        for mask, name in zip(masks, mask_names):
            mask.save(target / name)
        ratios = measure_masks(masks)
        for shift in SHIFTS_HR:
            dx, dy = (shift, 0) if axis == 'x' else (0, shift)
            offsets_hr = [(dx, dy), (-dx, -dy)]
            names = []
            for side, (sx, sy), mask, texture in zip(('prev', 'next'), offsets_hr, masks, textures):
                # In the neighbor, a center pixel appears at (x+sx, y+sy).
                frame = image.crop((left - sx, top - sy, left + SIZE - sx, top + SIZE - sy))
                frame.paste(texture, (sx, sy), mask)
                name = f'd{shift:02d}_o{level:02d}_{side}.png'
                downsample(frame).save(target / name)
                names.append(name)
            rows.append({'lr_frames': [(relative / name).as_posix()
                                       for name in (names[0], 'lr_center.png', names[1])],
                         'hr_center': (relative / 'hr_center.png').as_posix(),
                         'occlusion_masks': [(relative / name).as_posix() for name in mask_names],
                         'meta': {'source_id': source_id, 'clip_id': source['clip_id'],
                                  'sample_id': f'controlled_{source_id}_d{shift:02d}_o{level:02d}',
                                  'dataset': 'controlled', 'split': 'test',
                                  'displacement_lr': shift / 2,
                                  'center_to_neighbors_dxdy_lr': [[x / 2, y / 2] for x, y in offsets_hr],
                                  'valid_xyxy_hr': list(VALID), 'occlusion_level': level / 100,
                                  **ratios}})
    return rows


def make_preview(output, rows):
    lookup = {(r['meta']['displacement_lr'], r['meta']['occlusion_level']): r for r in rows}
    canvas = Image.new('RGB', (908, 396), (246, 247, 249))
    draw = ImageDraw.Draw(canvas)
    ink = (30, 38, 48)
    draw.text((10, 8), f"{rows[0]['meta']['source_id']} | LR previous, center, next, then masks in HR center coordinates",
              fill=ink)
    for row, shift in enumerate(SHIFTS_HR):
        y = 60 + 78 * row
        draw.text((9, y + 23), f'{shift / 2:g} LR px', fill=ink)
        for col, level in enumerate(LEVELS):
            x = 69 + col * 279
            if row == 0:
                draw.text((x, 34), f'{level}% masked union', fill=ink)
            record = lookup[(shift / 2, level / 100)]
            tiles = []
            for name in record['lr_frames']:
                with Image.open(output / name) as image:
                    tiles.append(image.convert('RGB'))
            masks = []
            for name in record['occlusion_masks']:
                with Image.open(output / name) as image:
                    masks.append(np.asarray(image) > 0)
            a, b = masks
            colors = np.full((SIZE, SIZE, 3), 32, dtype=np.uint8)
            colors[a], colors[b], colors[a & b] = (240, 140, 52), (61, 177, 198), (197, 101, 188)
            tiles.append(Image.fromarray(colors))
            for i, tile in enumerate(tiles):
                canvas.paste(tile.resize((64, 64), Image.Resampling.NEAREST), (x + 66 * i, y))
    draw.text((69, 374), 'Masks: orange = previous only, cyan = next only, purple = both, dark = visible in both.',
              fill=ink)
    canvas.save(output / 'preview.png')


def build(args):
    sources = collect_sources(args)
    roots = {'reds': args.reds_root, 'extra': args.extra_root}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    parent = args.out.parent.resolve()
    staged = parent / f'.controlled-{uuid4().hex}'
    staged.mkdir()
    try:
        seen_hashes = set()
        records = []
        for index, source in enumerate(sources):
            path = roots[source['root_key']] / source['image']
            digest = file_hash(path)
            if source.get('sha256', digest).lower() != digest:
                raise ValueError(f'Source does not match the recorded SHA-256: {path}')
            if digest in seen_hashes:
                raise ValueError(f'Duplicate source image: {path}')
            seen_hashes.add(digest)
            source['source_sha256'] = digest
            rows = prepare_source(staged, source, path, 'xy'[index % 2], args.seed)
            if index == 0:
                make_preview(staged, rows)
            records.extend(rows)
        write_manifest(staged / 'manifest.jsonl', records)
        write_manifest(staged / 'sources.jsonl', sources)
        if args.out.exists():
            generated = {p.relative_to(staged) for p in staged.rglob('*') if p.is_file()}
            existing = {p.relative_to(args.out) for p in args.out.rglob('*') if p.is_file()}
            if existing != generated or any(file_hash(staged / p) != file_hash(args.out / p) for p in generated):
                raise ValueError(f'Destination differs from regenerated output. Choose a new --out: {args.out}')
        else:
            staged.rename(args.out)
    finally:
        if staged.exists() and staged.resolve().parent == parent:
            shutil.rmtree(staged)
    print(f'{len(sources)} held-out sources, {len(records)} conditions: {args.out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reds-root', required=True, type=Path)
    parser.add_argument('--splits', required=True, type=Path)
    parser.add_argument('--extra-root', type=Path)
    parser.add_argument('--extra-sources', type=Path,
                        help='Optional JSONL with source_id, image (relative path), dataset and clip_id')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seed', default=13, type=int)
    build(parser.parse_args())


if __name__ == '__main__':
    main()
