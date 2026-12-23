"""Fetch one original REDS PNG per reserved clip using bounded ZIP byte ranges."""

import argparse
import hashlib
import io
import json
import struct
import tempfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE = Path(__file__).resolve().parent
REVISION = "62dc25d16e6f43d2214f1b365023abda86f7a0ae"
ARCHIVE = "train_sharp.zip"
ARCHIVE_URL = f"https://huggingface.co/datasets/snah/REDS/resolve/{REVISION}/{ARCHIVE}"
ARCHIVE_SIZE = 34_261_573_976
MAX_REQUEST = 6 * 1024 * 1024
SOURCE_PAGE = "https://seungjunnah.github.io/Datasets/reds.html"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
FRAME = "00000050.png"


def remote_range(start, length):
    """Reject unbounded responses, including servers that ignore Range headers."""
    if not (0 <= start < ARCHIVE_SIZE and 0 < length <= MAX_REQUEST
            and start + length <= ARCHIVE_SIZE):
        raise ValueError(f"Unexpected range start={start}, length={length}")
    end = start + length - 1
    request = Request(f"{ARCHIVE_URL}?bytes={start}-{end}", headers={
        "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
    })
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                if (response.status != 206 or response.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{ARCHIVE_SIZE}"):
                    raise ValueError(f"Server did not return the requested range {start}-{end}")
                data = response.read(length + 1)
                if len(data) != length:
                    raise OSError(f"Short read for range {start}-{end}")
                return data
        except (HTTPError, URLError, OSError) as exc:
            if attempt == 3 or (isinstance(exc, HTTPError) and exc.code < 500
                                  and exc.code not in (408, 429)):
                raise
            time.sleep(2 ** attempt)


class ArchiveIndex(io.RawIOBase):
    """Minimal seekable reader used by zipfile to locate and parse the ZIP64 index."""

    def __init__(self):
        super().__init__()
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = (0, self.position, ARCHIVE_SIZE)[whence]
        position = base + offset
        if position < 0:
            raise OSError("Negative offset")
        self.position = position
        return position

    def read(self, size=-1):
        remaining = ARCHIVE_SIZE - self.position
        size = min(remaining, size) if size >= 0 else remaining
        if size <= 0:
            return b""
        data = remote_range(self.position, size)
        self.position += len(data)
        return data


def selected_members():
    clips = [f"{30 + (209 * i + 22) // 45:03d}" for i in range(46)]
    with zipfile.ZipFile(ArchiveIndex()) as archive:
        by_clip = {}
        for info in archive.infolist():
            parts = info.filename.split("/")
            if len(parts) >= 2 and parts[-1] == FRAME and parts[-2] in clips:
                if parts[-2] in by_clip:
                    raise ValueError(f"Ambiguous member in clip {parts[-2]}")
                by_clip[parts[-2]] = info
        return [(clip, by_clip[clip]) for clip in clips]


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp_path = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def read_member(info):
    # Original archive has short filenames and small local extra fields. Include
    # space for both in a single bounded request and validate the local header.
    length = min(info.compress_size + 4096, ARCHIVE_SIZE - info.header_offset)
    block = remote_range(info.header_offset, length)
    if block[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP local header for {info.filename}")
    name_len, extra_len = struct.unpack_from("<HH", block, 26)
    name = block[30:30 + name_len].decode("utf-8")
    payload_offset = 30 + name_len + extra_len
    compressed = block[payload_offset:payload_offset + info.compress_size]
    if name != info.filename or len(compressed) != info.compress_size:
        raise ValueError(f"Unexpected ZIP local entry for {info.filename}")
    if info.compress_type == zipfile.ZIP_STORED:
        return compressed
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(compressed, -zlib.MAX_WBITS)
    raise ValueError(f"Unsupported compression for {info.filename}")


def fetch_member(item, output):
    clip, info = item
    relative = f"{clip}/{FRAME}"
    path = output / relative

    def valid(data):
        return (len(data) == info.file_size and data.startswith(b"\x89PNG\r\n\x1a\n")
                and zlib.crc32(data) == info.CRC)

    payload = path.read_bytes() if path.is_file() else b""
    if not valid(payload):
        payload = read_member(info)
        if not valid(payload):
            raise ValueError(f"Size, PNG signature, or CRC mismatch for {info.filename}")
        atomic_write(path, payload)
    return {
        "source_id": f"reds_train_{clip}", "dataset": "REDS", "official_split": "train",
        "project_use": "controlled_test_only", "clip_id": clip,
        "image": relative, "archive": ARCHIVE, "member": info.filename,
        "archive_url": ARCHIVE_URL, "source_url": SOURCE_PAGE, "revision": REVISION,
        "license": "CC BY 4.0", "license_url": LICENSE_URL,
        "bytes": len(payload), "crc32": f"{info.CRC:08x}",
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "data/heldout")
    parser.add_argument("--manifest", type=Path, default=BASE / "manifests/heldout_sources.jsonl")
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    args = parser.parse_args()
    items = selected_members()
    print(f"Selected {len(items)} frames, {sum(i.file_size for _, i in items):,} source bytes",
          flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda item: fetch_member(item, args.out), items))
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    atomic_write(args.manifest, content.encode("utf-8"))
    print(f"Verified {len(records)} original PNGs. Wrote {args.manifest}", flush=True)


if __name__ == "__main__":
    main()
