"""Build the full A handoff and the small fixture-only ZIP from their manifests."""

import argparse
import json
import tempfile
import zipfile
from pathlib import Path


BASE = Path(__file__).resolve().parent
TRIAL_README = """# A 的三帧 2× 联调样例

这个包可单独在 CPU 上用。打开 `examples/preview.png`，上下两行共用中心目标、低清中心和后帧，第二行仅前帧多了一块遮挡。位移为 1.5 个低清像素。

用 Python 3.10+、NumPy、Pillow 9.1+，在解压目录执行以下代码。

```python
import json
from pathlib import Path
from prepare_data import load_sample

root = Path("examples")
for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
    sample = load_sample(root, json.loads(line))
    print(sample["meta"]["sample_id"], sample["lr"].shape, sample["occlusion_mask"].shape)
```

预期输入形状为 `[3,3,64,64]`，高清目标为 `[3,128,128]`。前、后帧的掩码都是高清中心坐标系下的布尔图。在有效区域内，遮挡比例等于至少被一个邻帧遮挡的像素数除以有效区总像素数。用 `python prepare_data.py fixture --out examples` 可重新绘制两组样例。

正式训练清单、600 组受控样本及详细文件字典位于完整交接包 `vsr_A-data.zip`。
"""


def records(relative_path):
    with (BASE / relative_path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sample_files(folder):
    manifest = Path(folder) / 'manifest.jsonl'
    paths = {manifest, Path(folder) / 'preview.png'}
    for row in records(manifest):
        names = [*row['lr_frames'], row['hr_center'], *row['occlusion_masks']]
        paths.update(Path(folder) / name for name in names)
    return paths


def write_package(target, paths, readme=None):
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as package:
            for path in sorted(paths):
                if path.is_absolute() or path.drive or '..' in path.parts:
                    raise ValueError(f'Expected a relative path inside the handoff: {path}')
                package.write(BASE / path, path.as_posix())
            if readme is not None:
                package.writestr('README.md', readme)
        with zipfile.ZipFile(temporary) as package:
            bad = package.testzip()
            if bad is not None:
                raise ValueError(f'CRC failed: {bad}')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'{target.name}: {target.stat().st_size:,} bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path,
                        help='Write both ZIPs to this directory instead of the project handoff folders')
    args = parser.parse_args()
    output = args.out if args.out is not None else BASE.parent / '03_队友交接'
    trial_output = output if args.out is not None else output / '早期联调'
    trial_output.mkdir(parents=True, exist_ok=True)
    fixture = sample_files('examples') | {Path('prepare_data.py')}
    full = fixture | sample_files('controlled') | {Path(name) for name in (
        'README.md', 'prepare_controlled.py', 'fetch_heldout.py', 'verify_data.py',
        'package_handoff.py', 'make_figure.py', 'a_data_figure.png', 'verification.json',
        'manifests/reds/manifest.jsonl', 'manifests/reds/splits.json',
        'manifests/heldout_sources.jsonl', 'controlled/sources.jsonl',
    )}
    for source in records('manifests/heldout_sources.jsonl'):
        full.add(Path('data/heldout') / source['image'])
    write_package(output / 'vsr_A-data.zip', full)
    write_package(trial_output / 'vsr_A-data_trial.zip', fixture, TRIAL_README)


if __name__ == '__main__':
    main()
