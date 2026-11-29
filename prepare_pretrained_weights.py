"""Prepare the four official ImageNet-1K files in Pweight (setup only).

Existing files are verified. Missing files use resumable HTTP range downloads.
Training, testing, and inference do not call this script or access the network.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent / "Pweight"
SOURCES = {
    "resnet50-0676ba61.pth": "https://download.pytorch.org/models/resnet50-0676ba61.pth",
    "mit_b2_20220624-66e8bf70.pth": "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b2_20220624-66e8bf70.pth",
    "swin_b-68c6b09e.pth": "https://download.pytorch.org/models/swin_b-68c6b09e.pth",
    "resnet18-f37072fd.pth": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
}
CHUNK_BYTES = 8 * 1024 * 1024


def verified_hash(path: Path, filename: str) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    value = digest.hexdigest()
    prefix = filename.rsplit("-", 1)[1].split(".")[0]
    if not value.startswith(prefix):
        raise RuntimeError(f"SHA256 mismatch for {path}: {value}; expected {prefix}")
    return value


def download(url: str, target: Path) -> None:
    partial = target.with_name(target.name + ".partial")
    request = Request(url, headers={"Range": "bytes=0-0"})
    with urlopen(request, timeout=60) as response:
        if response.status != 206:
            # A server without range support is still usable for setup.
            with partial.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            verified_hash(partial, target.name)
            partial.replace(target)
            return
        total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
        response.read()
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > total:
        raise RuntimeError(f"Oversized partial file: {partial}")
    ranges = [(start, min(start + CHUNK_BYTES, total)) for start in range(offset, total, CHUNK_BYTES)]

    def fetch(bounds: tuple[int, int]) -> Path:
        start, stop = bounds
        chunk = target.with_name(f"{target.name}.chunk-{start}")
        if chunk.exists() and chunk.stat().st_size == stop - start:
            return chunk
        for attempt in range(3):
            try:
                request = Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
                with urlopen(request, timeout=60) as response:
                    expected = f"bytes {start}-{stop - 1}/{total}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise RuntimeError(f"Unexpected HTTP range response for {target.name}")
                    with chunk.open("wb") as output:
                        shutil.copyfileobj(response, output, length=256 * 1024)
                if chunk.stat().st_size != stop - start:
                    raise RuntimeError(f"Incomplete HTTP range for {target.name}")
                return chunk
            except Exception:
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")

    print(f"Downloading {target.name}: {total / 1024**2:.1f} MiB, resume at {offset / 1024**2:.1f} MiB", flush=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        jobs = [executor.submit(fetch, bounds) for bounds in ranges]
        for index, job in enumerate(as_completed(jobs), 1):
            job.result()
            print(f"  {target.name}: {index}/{len(jobs)} chunks ready", flush=True)
    chunks = [target.with_name(f"{target.name}.chunk-{start}") for start, _ in ranges]
    with partial.open("ab") as output:
        for chunk in chunks:
            with chunk.open("rb") as source:
                shutil.copyfileobj(source, output)
    verified_hash(partial, target.name)
    partial.replace(target)
    for chunk in target.parent.glob(target.name + ".chunk-*"):
        chunk.unlink()


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, url in SOURCES.items():
        path = ROOT / name
        if not path.is_file():
            download(url, path)
        digest = verified_hash(path, name)
        manifest[name] = {"url": url, "bytes": path.stat().st_size, "sha256": digest}
        print(f"Verified: {name}", flush=True)
    (ROOT / "imagenet_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
