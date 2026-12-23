"""Build the local VSR fixture or index the extracted REDS val_sharp frames."""

import argparse
import json
import random
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def downsample(image):
    width, height = image.size
    if width % 2 or height % 2:
        raise ValueError(f'2x downsampling requires even dimensions, got {image.size}')
    return image.resize((width // 2, height // 2), Image.Resampling.BICUBIC)


def read_rgb(root, relative_path):
    with Image.open(root / relative_path) as image:
        return image.convert('RGB')


def as_chw(image):
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0


def load_sample(root, record):
    """Return the agreed NumPy sample; tensor conversion is left to the caller."""
    root = Path(root)
    if 'lr_frames' in record:
        low = [read_rgb(root, path) for path in record['lr_frames']]
        center = read_rgb(root, record['hr_center'])
    else:
        frames = [read_rgb(root, path) for path in record['hr_frames']]
        center = frames[1]
        low = [downsample(frame) for frame in frames]
    sample = {'lr': np.stack([as_chw(frame) for frame in low]),
              'hr_center': as_chw(center), 'meta': record['meta']}
    if 'occlusion_masks' in record:
        masks = []
        for path in record['occlusion_masks']:
            with Image.open(root / path) as mask:
                masks.append(np.asarray(mask.convert('L')) > 0)
        sample['occlusion_mask'] = np.stack(masks)
    return sample


def write_manifest(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def draw_background():
    image = Image.new('RGB', (160, 160), (228, 219, 188))
    draw = ImageDraw.Draw(image)
    for y in range(24, 151, 12):
        draw.line((12, y, 150, y), fill=(205, 194, 159), width=1)
    for x in range(23, 151, 9):
        draw.line((x, 20, x + 2, 140), fill=(35, 51, 62), width=3)
        draw.line((x + 2, 21, x + 4, 139), fill=(118, 143, 150), width=1)
    draw.line((15, 51, 145, 55), fill=(52, 64, 72), width=3)
    draw.ellipse((104, 35, 128, 59), fill=(234, 183, 45), outline=(54, 56, 49), width=2)
    return image


def make_fixture(output):
    output.mkdir(parents=True, exist_ok=True)
    source = draw_background()
    frames = [source.crop((left, 16, left + 128, 144)) for left in (13, 16, 19)]
    frames[1].save(output / 'hr_center.png')
    clear_mask = Image.new('L', (128, 128), 0)
    prev_mask = clear_mask.copy()
    box = (36, 38, 77, 89)  # Inclusive bounds in the HR center coordinate system.
    ImageDraw.Draw(prev_mask).rectangle(box, fill=255)
    clear_mask.save(output / 'mask_zero.png')
    prev_mask.save(output / 'mask_prev.png')
    blocked_previous = frames[0].copy()
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(blocked_previous)
    draw.rectangle((x0 + 3, y0, x1 + 3, y1), fill=(176, 54, 68))
    for y in range(y0 + 2, y1 + 1, 6):
        draw.line((x0 + 3, y, x1 + 3, y), fill=(214, 92, 91), width=2)
    low_names = ['lr_prev_clear.png', 'lr_center.png', 'lr_next.png']
    for name, frame in zip(low_names, frames):
        downsample(frame).save(output / name)
    downsample(blocked_previous).save(output / 'lr_prev_blocked.png')
    records = []
    for label, paths, mask in (
        ('clear', low_names, 'mask_zero.png'),
        ('prev_blocked', ['lr_prev_blocked.png', *low_names[1:]], 'mask_prev.png'),
    ):
        records.append({'lr_frames': paths, 'hr_center': 'hr_center.png',
                        'occlusion_masks': [mask, 'mask_zero.png'],
                        'meta': {'source_id': 'synthetic_rail', 'clip_id': 'fixture',
                                 'sample_id': f'rail_shift15_{label}', 'split': 'fixture',
                                 'displacement_lr': 1.5,
                                 'center_to_neighbors_dxdy_lr': [[1.5, 0], [-1.5, 0]],
                                 'occlusion_level': label,
                                 'occlusion_ratio': 0.0 if label == 'clear' else
                                 ((x1 - x0 + 1) * (y1 - y0 + 1)) / (112 * 112),
                                 'valid_xyxy_hr': [8, 8, 120, 120]}})
    write_manifest(output / 'manifest.jsonl', records)
    make_preview(output, records)


def make_preview(output, records):
    canvas = Image.new('RGB', (794, 332), (245, 246, 247))
    draw = ImageDraw.Draw(canvas)
    labels = ('LR previous', 'LR center', 'LR next', 'HR target', 'Prev mask', 'Next mask')
    for i, title in enumerate(labels):
        draw.text((8 + 131 * i, 8), title, fill=(30, 38, 48))
    for row, record in enumerate(records):
        top = 23 + row * 153
        paths = [*record['lr_frames'], record['hr_center'], *record['occlusion_masks']]
        for col, path in enumerate(paths):
            image = read_rgb(output, path).resize((125, 125), Image.Resampling.NEAREST)
            canvas.paste(image, (8 + col * 131, top))
        draw.text((8, top + 128), record['meta']['occlusion_level'], fill=(30, 38, 48))
    canvas.save(output / 'preview.png')


def unpack_reds(archive, output):
    """Install the 30 official sharp sequences in the layout used by load_sample."""
    with zipfile.ZipFile(archive) as zipped:
        frames = [f'{clip:03d}/{frame:08d}.png' for clip in range(30) for frame in range(100)]
        members = [zipped.getinfo(f'val/val_sharp/{frame}') for frame in frames]
        for frame, member in zip(frames, members):
            target = output / frame
            if target.exists():
                if (target.stat().st_size != member.file_size or
                        zlib.crc32(target.read_bytes()) != member.CRC):
                    raise ValueError(f'Existing file differs from archive: {target}')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            pixels = zipped.read(member)  # zipfile also checks the stored CRC.
            tmp = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
            temporary = Path(tmp.name)
            try:
                with tmp:
                    tmp.write(pixels)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    print(f'{len(frames)} REDS frames ready in {output}')


def index_reds(root, output, seed):
    sequences = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        frames = sorted(path for path in folder.glob('*.png') if path.stem.isdigit())
        if frames:
            sequences.append((folder.name, frames))
    if len(sequences) != 30:
        raise ValueError(f'Expected 30 REDS sequences under the directory directly containing '
                         f'the sequence folders, found {len(sequences)} in {root}')
    random.Random(seed).shuffle(sequences)
    records = []
    groups = {}
    for split, group in (('train', sequences[:22]), ('val', sequences[22:26]),
                         ('test', sequences[26:])):
        groups[split] = [source_id for source_id, _ in group]
        for source_id, frames in group:
            for first, center, last in zip(frames, frames[1:], frames[2:]):
                if not int(first.stem) + 1 == int(center.stem) == int(last.stem) - 1:
                    continue
                records.append({'hr_frames': [p.relative_to(root).as_posix()
                                               for p in (first, center, last)],
                                'meta': {'source_id': source_id, 'clip_id': source_id,
                                         'sample_id': f'reds_{source_id}_{center.stem}',
                                         'split': split}})
    write_manifest(output / 'manifest.jsonl', records)
    (output / 'splits.json').write_text(json.dumps({'seed': seed, **groups}, indent=2) + '\n',
                                        encoding='utf-8')
    counts = {split: sum(record['meta']['split'] == split for record in records) for split in groups}
    print(f'Videos: {[len(group) for group in groups.values()]}; windows: {counts}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    fixture = subcommands.add_parser('fixture')
    fixture.add_argument('--out', type=Path, required=True)
    unpack = subcommands.add_parser('unpack-reds')
    unpack.add_argument('--archive', type=Path, required=True)
    unpack.add_argument('--out', type=Path, required=True)
    reds = subcommands.add_parser('reds')
    reds.add_argument('--root', type=Path, required=True)
    reds.add_argument('--out', type=Path, required=True)
    reds.add_argument('--seed', type=int, default=13)
    args = parser.parse_args()
    if args.command == 'fixture':
        make_fixture(args.out)
    elif args.command == 'unpack-reds':
        unpack_reds(args.archive, args.out)
    else:
        index_reds(args.root, args.out, args.seed)


if __name__ == '__main__':
    main()
