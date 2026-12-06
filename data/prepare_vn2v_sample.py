"""Download a small VN2V-Weather sample and export YOLO detection labels."""

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError
from PIL import Image

REPO = "vehicle-research/multi-weather_traffic_data"
CLASSES = ("motorbike", "car", "truck", "bus")
YOLO_NAMES = ("motorcycle", "car", "truck", "bus")
LABEL_ALIASES = {"motorcycle": "motorbike", "motor bike": "motorbike"}
SPLITS = {
    "train": ("morning_norain", "morning_rain", "evening_norain"),
    "val": ("evening_rain",),
}


def download(filename, cache):
    return Path(hf_hub_download(REPO, filename, repo_type="dataset", cache_dir=cache, token=True))


def class_name(box):
    name = box.attrib["label"].strip().casefold()
    return LABEL_ALIASES.get(name, name)


def sample_frames(frames, count, rng):
    frames = sorted(frames, key=lambda frame: int(frame.attrib["id"]))
    count = min(count, len(frames))
    for i in range(count):
        bucket = frames[i * len(frames) // count : (i + 1) * len(frames) // count]
        buses = [frame for frame in bucket if any(class_name(box) == "bus" for box in frame.findall("box"))]
        yield rng.choice(buses if buses and i % 3 == 0 else bucket)


def yolo_labels(frame, width, height):
    rows = []
    for box in frame.findall("box"):
        label = class_name(box)
        if label not in CLASSES:
            raise ValueError(f"Unexpected class {label!r} in {frame.attrib['name']}")
        x1, y1, x2, y2 = (float(box.attrib[key]) for key in ("xtl", "ytl", "xbr", "ybr"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid box in {frame.attrib['name']}: {(x1, y1, x2, y2)}")
        xc, yc = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        rows.append((label, f"{CLASSES.index(label)} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}"))
    return rows


def export_frame(frame, stream, images, labels, cache):
    name = PurePosixPath(frame.attrib["name"]).name
    remote = f"{stream}/{name}"
    source = download(remote, cache)
    width, height = int(frame.attrib["width"]), int(frame.attrib["height"])
    with Image.open(source) as image:
        if image.size != (width, height):
            raise ValueError(f"Image size differs from XML for {remote}")
    rows = yolo_labels(frame, width, height)
    image_name = f"{stream}_{name}"
    label_name = Path(image_name).with_suffix(".txt").name
    shutil.copyfile(source, images / image_name)
    (labels / label_name).write_text(
        "".join(f"{row}\n" for _, row in rows), encoding="ascii"
    )
    return remote, Counter(label for label, _ in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("VN2V-Weather") / "sample")
    parser.add_argument("--per-stream", type=int, default=50)
    args = parser.parse_args()
    if args.per_stream < 1:
        parser.error("--per-stream must be positive")
    out = args.out.resolve()
    cache = out.parent / ".hf-cache"
    if (out / "data.yaml").exists():
        parser.error(f"Dataset already prepared: {out}. Choose a new --out path.")
    rng = random.Random(42)
    counts = {split: Counter() for split in SPLITS}
    manifest = {split: [] for split in SPLITS}

    try:
        for split, sessions in SPLITS.items():
            images = out / "images" / split
            labels = out / "labels" / split
            for session in sessions:
                for view in ("before", "after"):
                    stream = f"{session}_{view}"
                    xml = download(f"annotation/{stream}.xml", cache)
                    frames = ET.parse(xml).getroot().findall("image")
                    if not frames:
                        raise ValueError(f"No CVAT image annotations in {xml.name}")
                    images.mkdir(parents=True, exist_ok=True)
                    labels.mkdir(parents=True, exist_ok=True)
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        results = pool.map(
                            lambda frame: export_frame(frame, stream, images, labels, cache),
                            sample_frames(frames, args.per_stream, rng),
                        )
                        for remote, class_counts in results:
                            counts[split].update(class_counts)
                            manifest[split].append(remote)
                    print(f"{split}: completed {stream}", flush=True)
    except GatedRepoError:
        parser.exit(1, "Accept VN2V-Weather access on Hugging Face and run hf auth login.\n")

    report = {
        split: {"images": len(manifest[split]), "boxes": {cls: counts[split][cls] for cls in CLASSES}}
        for split in SPLITS
    }
    (out / "manifest.json").write_text(
        json.dumps({"source": REPO, "license": "CC BY-NC 4.0", "files": manifest,
                    "summary": report}, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        f"path: {json.dumps(out.as_posix(), ensure_ascii=False)}",
        "train: train.txt",
        "val: val.txt",
        "names:",
        *(f"  {i}: {name}" for i, name in enumerate(YOLO_NAMES)),
    ]
    for split, paths in manifest.items():
        listing = [f"./images/{split}/{PurePosixPath(p).parent.name}_{PurePosixPath(p).name}" for p in paths]
        (out / f"{split}.txt").write_text("\n".join(listing) + "\n", encoding="utf-8")
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"YOLO configuration: {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
