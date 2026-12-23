"""Audit the three-frame RGB x2 handoff. Run with --help for portable checks."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageFilter

from prepare_data import load_sample


SHIFTS = (0, 1.5, 3.5, 7.5)
LEVELS = (0, 0.10, 0.25)
SPLIT_COUNTS = {'train': 22, 'val': 4, 'test': 4}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def load_splits(base):
    splits = json.loads((base / 'manifests/reds/splits.json').read_text(encoding='utf-8'))
    videos = [clip for split in SPLIT_COUNTS for clip in splits[split]]
    check(len(set(videos)) == len(videos) == 30, 'Overlapping or incomplete REDS source groups')
    expected = [f'{index:03d}' for index in range(30)]
    random.Random(splits['seed']).shuffle(expected)
    check(videos == expected, 'REDS groups differ from the seed and canonical clip list')
    for split, count in SPLIT_COUNTS.items():
        check(len(splits[split]) == count, f'Unexpected REDS {split} video count')
    return splits


def read_sample(root, record, *, with_masks):
    sample = load_sample(root, record)
    sid = record['meta']['sample_id']
    lr, hr = sample['lr'], sample['hr_center']
    check(lr.ndim == 4 and lr.shape[:2] == (3, 3), f'{sid}: LR frame ordering or dimensions')
    h, w = lr.shape[-2:]
    check(hr.shape == (3, 2*h, 2*w), f'{sid}: incorrect x2 target shape')
    for image in [lr, hr]:
        check(image.dtype == np.float32 and image.min() >= 0 and image.max() <= 1,
              f'{sid}: expected float32 RGB in [0,1]')
    check(('occlusion_mask' in sample) == with_masks, f'{sid}: unexpected mask availability')
    if with_masks:
        masks = sample['occlusion_mask']
        check(masks.dtype == np.bool_ and masks.shape == (2, 2*h, 2*w), f'{sid}: mask shape/dtype')
    return sample


def rgb_bytes(chw):
    return (chw.transpose(1, 2, 0) * 255).round().astype(np.uint8)


def bicubic(image):
    return np.asarray(image.resize((image.width // 2, image.height // 2), Image.Resampling.BICUBIC))


def check_reds(base, root):
    splits = load_splits(base)
    rows = read_rows(base / 'manifests/reds/manifest.jsonl')
    windows = Counter()
    ids = set()
    decoded = set()
    for split in SPLIT_COUNTS:
        for clip in splits[split]:
            frames = {p.name for p in (root / clip).glob('*.png')}
            check(frames == {f'{i:08d}.png' for i in range(100)}, f'{clip}: incomplete sequence')
    for row in rows:
        meta = row['meta']
        sid, split, clip = meta['sample_id'], meta['split'], meta['clip_id']
        check(clip in splits[split] and clip == meta['source_id'], f'{sid}: source crosses split')
        center = int(Path(row['hr_frames'][1]).stem)
        expected = [f'{clip}/{i:08d}.png' for i in range(center - 1, center + 2)]
        check(1 <= center <= 98 and row['hr_frames'] == expected, f'{sid}: frames out of sequence')
        check(sid == f'reds_{clip}_{center:08d}' and sid not in ids, f'{sid}: duplicated/invalid ID')
        ids.add(sid)
        windows[split] += 1
        if split not in decoded:
            sample = read_sample(root, row, with_masks=False)
            check(sample['hr_center'].shape == (3, 720, 1280), f'{sid}: unexpected REDS dimensions')
            for index, path in enumerate(expected):
                with Image.open(root / path) as original:
                    frame = original.convert('RGB')
                    check(np.array_equal(rgb_bytes(sample['lr'][index]), bicubic(frame)),
                          f'{sid}: LR slot {index} failed pixel check')
                    if index == 1:
                        check(np.array_equal(rgb_bytes(sample['hr_center']), frame),
                              f'{sid}: HR target is not the middle frame')
            decoded.add(split)
    check(dict(windows) == {s: 98*n for s, n in SPLIT_COUNTS.items()}, 'Wrong REDS window counts')
    return {'videos': SPLIT_COUNTS, 'frames': 3000, 'windows': dict(windows),
            'unique_window_ids': len(ids), 'decoded_windows': len(decoded), 'seed': splits['seed']}


def check_masks(sample):
    meta, masks = sample['meta'], sample['occlusion_mask']
    sid = meta['sample_id']
    x0, y0, x1, y1 = meta['valid_xyxy_hr']
    h, w = masks.shape[1:]
    check(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, f'{sid}: invalid evaluation rectangle')
    prev, nxt = masks[:, y0:y1, x0:x1]
    ratios = {'occlusion_ratio': (prev | nxt).mean(), 'one_sided_ratio': (prev ^ nxt).mean(),
              'both_ratio': (prev & nxt).mean()}
    for key in ratios:
        if key in meta:
            check(np.isclose(meta[key], ratios[key], atol=1e-7), f'{sid}: incorrect {key}')
    return ratios


def check_clean_geometry(sample):
    """Render from the fixed HR center and compare the common LR interior of both neighbors."""
    lr = sample['lr']
    center = Image.fromarray(rgb_bytes(sample['hr_center']))
    sid = sample['meta']['sample_id']
    check(np.array_equal(bicubic(center), rgb_bytes(lr[1])), f'{sid}: center LR is not paired')
    for slot, flow in zip((0, 2), sample['meta']['center_to_neighbors_dxdy_lr']):
        dx, dy = (int(round(2*v)) for v in flow)
        shifted = Image.new('RGB', center.size)
        shifted.paste(center, (dx, dy))
        expected = bicubic(shifted)
        # Ignore only the boundary where the neighbor sees beyond the stored center.
        margin = (max(abs(dx), abs(dy)) + 1) // 2 + 3
        interior = np.s_[margin:-margin, margin:-margin]
        check(np.array_equal(expected[interior], rgb_bytes(lr[slot])[interior]),
              f'{sid}: clean neighbor slot {slot} has wrong shift/sign/phase')


def check_mask_location(clean, blocked):
    """Changed LR pixels must lie within the translated HR mask plus bicubic filter support."""
    sid = blocked['meta']['sample_id']
    for slot, mask, flow in zip((0, 2), blocked['occlusion_mask'],
                                 blocked['meta']['center_to_neighbors_dxdy_lr']):
        dx, dy = (int(round(2*v)) for v in flow)
        mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
        shifted = Image.new('L', mask_image.size)
        shifted.paste(mask_image, (dx, dy))
        h, w = blocked['lr'].shape[-2:]
        support = shifted.resize((w, h), Image.Resampling.BOX).filter(ImageFilter.MaxFilter(5))
        diff = np.any(clean['lr'][slot] != blocked['lr'][slot], axis=0)
        check(not diff[np.asarray(support) == 0].any(), f'{sid}: LR changes outside neighbor {slot} mask')
        check(diff.any() == mask.any(), f'{sid}: LR response disagrees with neighbor {slot} mask')


def check_fixture(base):
    root = base / 'examples'
    rows = read_rows(root / 'manifest.jsonl')
    samples = {row['meta']['occlusion_level']: read_sample(root, row, with_masks=True) for row in rows}
    check(len(rows) == 2 and set(samples) == {'clear', 'prev_blocked'}, 'Expected paired fixture')
    clean, blocked = samples['clear'], samples['prev_blocked']
    check(not clean['occlusion_mask'].any(), 'Unexpected mask in clear fixture')
    check(blocked['occlusion_mask'][0].any() and not blocked['occlusion_mask'][1].any(),
          'Fixture must block only previous frame')
    check(clean['lr'].shape == (3, 3, 64, 64), 'Fixture dimensions')
    check(np.array_equal(clean['hr_center'], blocked['hr_center']) and
          np.array_equal(clean['lr'][1:], blocked['lr'][1:]), 'Unpaired fixture center/next')
    check_clean_geometry(clean)
    check_masks(clean)
    ratios = check_masks(blocked)
    check_mask_location(clean, blocked)
    return {'samples': len(rows), 'blocked_union_ratio': float(ratios['occlusion_ratio'])}


def check_source(source, roots, test_groups, verify_originals):
    sid, key = source['source_id'], source['root_key']
    check(key in roots, f'{sid}: unknown source root')
    image = Path(source['image'])
    check(not image.is_absolute() and '..' not in image.parts, f'{sid}: source path must be relative')
    check(image.parts == (source['clip_id'], '00000050.png'), f'{sid}: untraceable original frame')
    if key == 'reds':
        check(source['clip_id'] in test_groups,
              f'{sid}: controlled base from outside REDS internal test split')
    else:
        check(int(source['clip_id']) >= 30 and source.get('official_split') == 'train'
              and source.get('project_use') == 'controlled_test_only',
              f'{sid}: extra REDS clip not reserved for controlled test')
        check(source['source_sha256'] == source['sha256'], f'{sid}: provenance hash mismatch')
    path = roots[key] / image
    if not path.is_file():
        check(not verify_originals, f'{sid}: missing original {path}')
        return None
    check(hashlib.sha256(path.read_bytes()).hexdigest() == source['source_sha256'],
          f'{sid}: original SHA-256 differs from trace')
    with Image.open(path) as original:
        crop = source['center_crop_xyxy_hr']
        x0, y0, x1, y1 = crop
        check(0 <= x0 < x1 <= original.width and 0 <= y0 < y1 <= original.height,
              f'{sid}: source crop out of bounds')
        return np.asarray(original.convert('RGB').crop(crop))


def check_conditions(root, source, rows, original_crop):
    sid = source['source_id']
    samples = {}
    for row in rows:
        meta = row['meta']
        shift, level = meta['displacement_lr'], meta['occlusion_level']
        check((shift, level) not in samples, f'{sid}: duplicate condition')
        check(meta['split'] == 'test' and meta['clip_id'] == source['clip_id'],
              f'{sid}: controlled provenance differs from source')
        sample = read_sample(root, row, with_masks=True)
        masks = sample['occlusion_mask']
        check(masks.shape == (2, 160, 160) and meta['valid_xyxy_hr'] == [20, 20, 140, 140],
              f'{sid}: unexpected HR dimensions or valid evaluation rectangle')
        ratios = check_masks(sample)
        check(np.isclose(ratios['occlusion_ratio'], level, atol=1e-7), f'{sid}: mask misses coverage target')
        check(('one_sided_ratio' in meta and 'both_ratio' in meta), f'{sid}: missing region fractions')
        if level == 0:
            check(not masks.any(), f'{sid}: clear condition masks must be empty')
            check_clean_geometry(sample)
        else:
            check(ratios['one_sided_ratio'] > 0 and ratios['both_ratio'] > 0,
                  f'{sid}: missing single/double occlusion pixels')
        samples[shift, level] = sample
    check(set(samples) == {(d, p) for d in SHIFTS for p in LEVELS}, f'{sid}: incomplete 4x3 grid')
    base = samples[0, 0]
    if original_crop is not None:
        check(np.array_equal(rgb_bytes(base['hr_center']), original_crop), f'{sid}: untraceable center crop')
    axis = source['axis']
    check(axis in ('x', 'y'), f'{sid}: unknown shift axis')
    for (shift, level), sample in samples.items():
        meta = sample['meta']
        check(np.array_equal(base['hr_center'], sample['hr_center']) and
              np.array_equal(base['lr'][1], sample['lr'][1]), f'{sid}: center varies by condition')
        check(meta['valid_xyxy_hr'] == base['meta']['valid_xyxy_hr'], f'{sid}: changing valid rectangle')
        check(np.array_equal(samples[0, level]['occlusion_mask'], sample['occlusion_mask']),
              f'{sid}: mask changed with displacement')
        flow = np.asarray(meta['center_to_neighbors_dxdy_lr'])
        axis_index = 0 if axis == 'x' else 1
        check(flow.shape == (2, 2) and np.array_equal(flow[0], -flow[1]) and
              abs(flow[0, axis_index]) == shift and flow[0, 1-axis_index] == 0,
              f'{sid}: flow metadata inconsistent with shift or axis')
        check(np.array_equal(flow, samples[shift, 0]['meta']['center_to_neighbors_dxdy_lr']),
              f'{sid}: flow changes across occlusion levels')
        if level > 0:
            check_mask_location(samples[shift, 0], sample)
    return hashlib.sha256(rgb_bytes(base['hr_center']).tobytes()).hexdigest()


def check_controlled(base, root, source_roots, verify_originals, expect_sources):
    sources = read_rows(root / 'sources.jsonl')
    groups = defaultdict(list)
    ids = set()
    for row in read_rows(root / 'manifest.jsonl'):
        meta = row['meta']
        check(meta['sample_id'] not in ids, f"Duplicate controlled ID: {meta['sample_id']}")
        ids.add(meta['sample_id'])
        groups[meta['source_id']].append(row)
    check(len(sources) == len(groups) and {s['source_id'] for s in sources} == set(groups),
          'Controlled source list does not match sample list')
    check(expect_sources is None or len(sources) == expect_sources, 'Unexpected independent source count')
    test_groups = set(load_splits(base)['test'])
    check({s['clip_id'] for s in sources if s['root_key'] == 'reds'} == test_groups,
          'Missing held-out REDS val_sharp test sources')
    for key in ('source_id', 'source_sha256'):
        check(len({s[key] for s in sources}) == len(sources), f'Duplicate controlled {key}')
    check(len({(s['root_key'], s['clip_id']) for s in sources}) == len(sources),
          'Multiple base images from one REDS clip')
    extra = {s['source_id']: s for s in sources if s['root_key'] == 'extra'}
    if verify_originals and extra:
        inputs = read_rows(base / 'manifests/heldout_sources.jsonl')
        check(len(inputs) == len(extra) and {s['source_id'] for s in inputs} == set(extra),
              'Extra sources differ from held-out download list')
        for source in inputs:
            check(all(extra[source['source_id']].get(k) == v for k, v in source.items()),
                  f"Held-out provenance differs for {source['source_id']}")
    originals = Counter()
    crops = set()
    for source in sources:
        original = check_source(source, source_roots, test_groups, verify_originals)
        if original is not None:
            originals[source['root_key']] += 1
        crops.add(check_conditions(root, source, groups[source['source_id']], original))
    check(len(crops) == len(sources), 'Duplicate target content between controlled sources')
    return {'sources': len(sources), 'samples': len(ids), 'per_source': 12,
            'source_groups': dict(Counter(s['root_key'] for s in sources)),
            'axes': dict(Counter(s['axis'] for s in sources)),
            'originals_hash_and_crop_checked': dict(originals),
            'originals_unavailable': len(sources) - sum(originals.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--reds-root', type=Path, help='Extracted val_sharp sequences')
    parser.add_argument('--extra-root', type=Path, help='Reserved external REDS frame root')
    parser.add_argument('--controlled', type=Path, help='Generated controlled dataset directory')
    parser.add_argument('--expect-sources', type=int, help='Expected number of controlled source clips')
    parser.add_argument('--only', choices=('all', 'reds', 'fixture', 'controlled'), default='all')
    parser.add_argument('--report', type=Path, help='Save successful audit to a JSON file')
    args = parser.parse_args()
    roots = {'reds': args.reds_root or args.base / 'data/reds/val_sharp',
             'extra': args.extra_root or args.base / 'data/heldout'}
    output = {}
    if args.only in ('all', 'reds'):
        output['reds'] = check_reds(args.base, roots['reds'])
    if args.only in ('all', 'fixture'):
        output['fixture'] = check_fixture(args.base)
    if args.only in ('all', 'controlled'):
        output['controlled'] = check_controlled(args.base, args.controlled or args.base / 'controlled',
                                                roots, args.only == 'all', args.expect_sources)
    report = json.dumps({'status': 'passed', **output}, indent=2) + '\n'
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding='utf-8')
    print(report, end='')


if __name__ == '__main__':
    main()
