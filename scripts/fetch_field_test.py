"""Fetch only the seven pinned Video-MME clips plus the annotation parquet."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zlib

INDEX = Path(__file__).resolve().parents[1] / "docs/field-test/files.json"


def checked(path, expected, produce):
    if path.exists():
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"existing file differs: {path}")
        return
    data = produce()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"download failed SHA-256 check: {path.name}")
    with path.open("xb") as f:
        f.write(data)


def extract_member(raw, filename, spec):
    if len(raw) != spec["stop"] - spec["start"] or raw[:4] != b"PK\x03\x04":
        raise ValueError("wrong ZIP byte range")
    name_length, extra = struct.unpack_from("<HH", raw, 26)
    if raw[30:30+name_length] != ("data/" + filename).encode():
        raise ValueError("unexpected ZIP entry")
    offset = 30 + name_length + extra
    payload = raw[offset:offset+spec["compressed"]]
    method = struct.unpack_from("<H", raw, 8)[0]
    if method == 8:
        inflater = zlib.decompressobj(-15)
        payload = inflater.decompress(payload, spec["size"]+1)
        if not inflater.eof:
            raise ValueError("invalid or oversized DEFLATE stream")
    elif method != 0:
        raise ValueError("unsupported ZIP compression")
    if len(payload) != spec["size"]:
        raise ValueError("uncompressed size mismatch")
    return payload


def fetch_member(base, filename, spec):
    start, stop = spec["start"], spec["stop"]
    span = f"{start}-{stop-1}"
    request = Request(base + f"videos_chunked_01.zip?download=true&start={start}",
                      headers={"Range": f"bytes={span}"})
    with urlopen(request, timeout=180) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {span}/"):
            raise ValueError("server did not honor the requested byte range")
        return extract_member(response.read(stop-start+1), filename, spec)


def fetch(dest):
    index = json.loads(INDEX.read_text())
    base = "https://huggingface.co/datasets/lmms-lab/Video-MME/resolve/" + index["revision"] + "/"
    videos = dest / "videos"
    videos.mkdir(exist_ok=True, parents=True)

    def annotations():
        with urlopen(base + "videomme/test-00000-of-00001.parquet", timeout=90) as response:
            return response.read(2_000_000)

    checked(dest / "annotations.parquet", index["parquet_sha256"], annotations)
    for name, spec in index["videos"].items():
        if Path(name).name != name or not name.endswith(".mp4"):
            raise ValueError("invalid file name")
        checked(videos/name, spec["sha256"], lambda: fetch_member(base, name, spec))
        print("Verified", name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", required=True, type=Path)
    fetch(**vars(cli.parse_args()))
