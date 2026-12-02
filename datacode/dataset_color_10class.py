"""Create mask10/ beside each split's mask/, reusing the existing img/.

Run: python datacode/dataset_color_10class.py
Inputs are original class-ID masks (0..10 or 255), not RGB visualization maps.
Only mask10 PNGs and *_10class statistics are written. Splits are not reassigned.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .dataset_color import SOURCE_PALETTE as ORIGINAL_SOURCE_PALETTE
else:
    from dataset_color import SOURCE_PALETTE as ORIGINAL_SOURCE_PALETTE

CLASS_NAMES = ["background", "forest", "grassland", "asphalt_road", "concrete_road",
               "building", "offroad_road", "water", "sand", "ice_snow"]
LABELS = ["background", "forest", "grassland", "asphalt_road", "concrete_road", "building",
          "offroad_road", "water", "sand", "ice_snow"]
LABELS_EN = ["Background", "Forest", "Grassland", "Asphalt road", "Concrete road", "Building", "Off-road", "Water", "Sand", "Ice/snow"]
OLD_TO_NEW = (0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9)
IGNORE_INDEX = 255
IGNORE_COLOR = (255, 0, 255)
PALETTE = dict(enumerate([(0, 0, 0), (0, 100, 0), (124, 252, 0), (70, 70, 70),
                          (190, 190, 190), (220, 20, 60), (139, 69, 19),
                          (0, 120, 255), (255, 215, 0), (230, 250, 255)]))
palette = PALETTE
# Preserve both original source colors: both road colors resolve to new ID 6.
SOURCE_CODE_TO_CLASS = {
    (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]: OLD_TO_NEW[old_id]
    for old_id, rgb in ORIGINAL_SOURCE_PALETTE.items()
}
SCHEMA = "terrain_10class_offroad_v1"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def remap_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype.kind not in "ui":
        raise ValueError("Expected a 2-D integer original class-ID mask")
    invalid = ((mask < 0) | (mask > 10)) & (mask != IGNORE_INDEX)
    if np.any(invalid):
        raise ValueError(f"Invalid original class IDs: {np.unique(mask[invalid]).tolist()}")
    lookup = np.zeros(256, dtype=np.uint8)
    lookup[:11] = OLD_TO_NEW
    lookup[IGNORE_INDEX] = IGNORE_INDEX
    return lookup[mask]


def pil_palette():
    colors = [0] * 768
    for class_id, rgb in PALETTE.items():
        colors[class_id * 3:class_id * 3 + 3] = rgb
    colors[255 * 3:256 * 3] = IGNORE_COLOR
    return colors


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def image_index(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = path.relative_to(folder).with_suffix("").as_posix()
            if key in result:
                raise ValueError(f"Duplicate image key: {key}")
            result[key] = path
    return result


def convert_dataset(data_root: Path, *, overwrite=False):
    data_root = Path(data_root).resolve()
    source_metadata = {Path(r["source_name"]).stem: r for r in read_csv(data_root / "source_split.csv")}
    tile_metadata = {(r["split"], Path(r["tile_name"]).with_suffix("").as_posix()): r for r in read_csv(data_root / "split_manifest.csv")}
    statistics = {"class_schema": SCHEMA, "mask_folder": "mask10", "class_names": CLASS_NAMES,
                  "old_to_new": list(OLD_TO_NEW), "ignore_index": IGNORE_INDEX, "splits": {}}
    all_classes, overviews, sources_output, tiles_output = [], [], [], []
    for split in ("train", "val", "test"):
        base = data_root / split
        masks, images = image_index(base / "mask"), image_index(base / "img")
        if not masks or masks.keys() != images.keys():
            raise ValueError(f"Original img/mask pairing is not one-to-one in {split}")
        output = base / "mask10"
        if not output.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"mask10 must stay inside its split directory: {output}")
        output.mkdir(exist_ok=True)
        extra = set(image_index(output)) - set(masks)
        if extra:
            raise ValueError(f"Unexpected pre-existing mask10 files: {sorted(extra)[:5]}")
        pixels, original_pixels = np.zeros(10, dtype=np.int64), np.zeros(11, dtype=np.int64)
        tile_presence = np.zeros(10, dtype=np.int64)
        source_pixels, source_tiles = {}, {}
        ignored = created = reused = labels_in_tiles = 0
        source_digest = hashlib.sha256()
        for index, (key, mask_path) in enumerate(masks.items(), 1):
            with Image.open(mask_path) as opened:
                original = np.array(opened)
            merged = remap_mask(original)
            with Image.open(images[key]) as image:
                if image.size != (merged.shape[1], merged.shape[0]):
                    raise ValueError(f"Image/mask size mismatch: {images[key]}")
            source_digest.update(key.encode("utf-8"))
            source_digest.update(hashlib.sha256(mask_path.read_bytes()).digest())
            destination = output / Path(key).with_suffix(".png")
            if destination.exists():
                with Image.open(destination) as existing:
                    same = np.array_equal(np.asarray(existing), merged) and existing.mode == "P" and existing.getpalette() == pil_palette()
                if not same and not overwrite:
                    raise FileExistsError(f"Different mask10 already exists: {destination}; use --overwrite to replace mask10 only")
            else:
                same = False
            if same:
                reused += 1
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                image = Image.fromarray(merged, mode="P")
                image.putpalette(pil_palette())
                temporary = destination.with_name(destination.name + ".tmp_10class")
                try:
                    image.save(temporary, format="PNG")
                    temporary.replace(destination)
                finally:
                    if temporary.exists():
                        temporary.unlink()
                created += 1
            counts = np.bincount(merged[merged != IGNORE_INDEX].ravel(), minlength=10)
            old_counts = np.bincount(original[original != IGNORE_INDEX].ravel(), minlength=11)
            pixels += counts
            original_pixels += old_counts
            tile_presence += counts > 0
            ignored += int(np.count_nonzero(merged == IGNORE_INDEX))
            present = np.flatnonzero(counts).tolist()
            labels_in_tiles += len(present)
            source = Path(key).name.split("__", 1)[0]
            metadata = source_metadata.get(source, {})
            if metadata and metadata["split"] != split:
                raise ValueError(f"Source split mismatch: {source}")
            source_pixels.setdefault(source, np.zeros(10, dtype=np.int64))
            source_pixels[source] += counts
            source_tiles[source] = source_tiles.get(source, 0) + 1
            tile = dict(tile_metadata.get((split, key), {}))
            tile.update(tile_name=Path(key).with_suffix(".png").as_posix(), source_name=source + ".png", split=split,
                        tile_label_count=len(present), tile_classes="|".join(map(str, present)))
            # Use a consistent schema even when there is no original manifest.
            tiles_output.append({"tile_name": tile["tile_name"], "source_name": tile["source_name"],
                                 "split": split, "scene": tile.get("scene", metadata.get("scene", "unknown")),
                                 "tile_label_count": len(present), "tile_classes": tile["tile_classes"]})
            if index % 500 == 0 or index == len(masks):
                print(f"[{split}] {index}/{len(masks)} masks, created={created}, reused={reused}", flush=True)
        expected = np.zeros(10, dtype=np.int64)
        np.add.at(expected, np.array(OLD_TO_NEW), original_pixels)
        np.testing.assert_array_equal(pixels, expected)
        overview = {"split": split, "source_count": len(source_pixels), "tile_count": len(masks),
                    "labeled_pixels": int(pixels.sum()), "ignore_pixels": ignored,
                    "average_labels_per_source": float(np.mean([np.count_nonzero(p) for p in source_pixels.values()])),
                    "average_labels_per_tile": labels_in_tiles / len(masks)}
        overviews.append(overview)
        classes = []
        for i in range(10):
            containing = sum(int(p[i] > 0) for p in source_pixels.values())
            row = {"split": split, "class_id": i, "label": LABELS[i], "name": CLASS_NAMES[i],
                   "label_en": LABELS_EN[i], "color_rgb": ",".join(map(str, PALETTE[i])),
                   "pixels": int(pixels[i]), "pixel_percent": 100 * int(pixels[i]) / max(1, int(pixels.sum())),
                   "sources_containing": containing, "source_presence_percent": 100 * containing / len(source_pixels),
                   "tiles_containing": int(tile_presence[i]), "tile_presence_percent": 100 * int(tile_presence[i]) / len(masks)}
            classes.append(row)
            all_classes.append(row)
        for source, counts in sorted(source_pixels.items()):
            metadata = source_metadata.get(source, {})
            sources_output.append({"source_name": source + ".png", "source_number": metadata.get("source_number", source),
                                   "scene": metadata.get("scene", "unknown"), "split": split,
                                   "tile_count": source_tiles[source], "label_count": int(np.count_nonzero(counts)),
                                   "classes": "|".join(map(str, np.flatnonzero(counts)))})
        statistics["splits"][split] = {**overview, "classes": classes, "created": created, "reused": reused,
                                         "original_mask_sha256": source_digest.hexdigest()}
    write_csv(data_root / "class_distribution_10class.csv", all_classes)
    write_csv(data_root / "split_overview_10class.csv", overviews)
    write_csv(data_root / "source_split_10class.csv", sources_output)
    write_csv(data_root / "split_manifest_10class.csv", tiles_output)
    (data_root / "split_stats_10class.json").write_text(json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--overwrite", action="store_true", help="Replace differing mask10 files only; never changes mask or img")
    args = parser.parse_args()
    statistics = convert_dataset(args.data_root, overwrite=args.overwrite)
    print("Complete: " + ", ".join(f"{s}={r['tile_count']}" for s, r in statistics["splits"].items()), flush=True)


if __name__ == "__main__":
    main()
