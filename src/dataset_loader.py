"""Dataset discovery and annotation parsing.

Nothing here assumes a particular file-naming convention. Images and annotation files are
discovered recursively under data/raw and paired by file stem. Because the Official-SSDD
repository ships several annotation variants (horizontal boxes, rotated boxes, segmentation
masks) that can share the same stems, a scoring rule picks one copy per stem and logs when
duplicates were found. ALWAYS read the report written by `python main.py --stage inspect`.
"""
import logging
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _num(node, tag):
    child = node.find(tag)
    if child is None or child.text is None:
        return None
    try:
        return float(child.text)
    except ValueError:
        return None


def parse_annotation(xml_path):
    """Parse a Pascal-VOC-like XML. Returns (list_of_boxes, (xml_w, xml_h)).

    Supported object encodings -> axis-aligned box (xmin, ymin, xmax, ymax):
      <bndbox> xmin ymin xmax ymax
      <robndbox> cx cy w h angle   (enclosing box of the rotated rectangle)
      <polygon> x1 y1 ... xN yN    (enclosing box of the polygon points)
    """
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    xml_wh = (_num(size, "width"), _num(size, "height")) if size is not None else (None, None)
    boxes = []
    for obj in root.iter("object"):
        label = (obj.findtext("name") or "ship").strip()
        bb, rb, poly = obj.find("bndbox"), obj.find("robndbox"), obj.find("polygon")
        coords, fmt = None, None
        if bb is not None:
            v = [_num(bb, t) for t in ("xmin", "ymin", "xmax", "ymax")]
            if None not in v:
                coords, fmt = v, "bndbox"
        elif rb is not None:
            cx, cy, w, h, ang = (_num(rb, t) for t in ("cx", "cy", "w", "h", "angle"))
            if None not in (cx, cy, w, h, ang):
                if abs(ang) > 2 * math.pi + 1e-6:      # degrees -> radians
                    ang = math.radians(ang)
                c, s = math.cos(ang), math.sin(ang)
                pts = [(cx + dx * c - dy * s, cy + dx * s + dy * c)
                       for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]
                xs, ys = zip(*pts)
                coords, fmt = [min(xs), min(ys), max(xs), max(ys)], "robndbox"
        elif poly is not None:
            xs = [_num(poly, f"x{i}") for i in range(1, 50) if poly.find(f"x{i}") is not None]
            ys = [_num(poly, f"y{i}") for i in range(1, 50) if poly.find(f"y{i}") is not None]
            if xs and len(xs) == len(ys) and None not in xs + ys:
                coords, fmt = [min(xs), min(ys), max(xs), max(ys)], "polygon"
        if coords is not None:
            boxes.append(dict(xmin=coords[0], ymin=coords[1], xmax=coords[2], ymax=coords[3],
                              label=label, fmt=fmt))
    return boxes, xml_wh


def _img_score(p: Path):
    s = str(p).lower()
    score = 0
    score += 2 if "jpegimages" in s else 0
    score += 1 if p.suffix.lower() in (".jpg", ".jpeg") else 0
    score -= 3 if any(k in s for k in ("seg", "mask", "label", "gt")) else 0
    return score


def _xml_score(p: Path):
    s = str(p).lower()
    return (2 if "bbox" in s else 0) + (1 if "annotation" in s else 0) - (2 if "rbox" in s else 0)


def discover_dataset(raw_dir):
    """Return (images_df, boxes_df, report_dict). Image paths are stored relative to raw_dir."""
    raw_dir = Path(raw_dir)
    img_files = [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]
    xml_files = [p for p in raw_dir.rglob("*.xml")]
    if not img_files or not xml_files:
        raise FileNotFoundError(f"Found {len(img_files)} images and {len(xml_files)} XML files in {raw_dir}. "
                                "Download/unzip SSDD into data/raw first (see README).")

    def pick(files, scorer):
        by_stem, dup = {}, 0
        for p in sorted(files):
            by_stem.setdefault(p.stem, []).append(p)
        chosen = {}
        for stem, cands in by_stem.items():
            if len(cands) > 1:
                dup += 1
            chosen[stem] = max(cands, key=lambda c: (scorer(c), -len(str(c))))
        return chosen, dup

    imgs, dup_i = pick(img_files, _img_score)
    xmls, dup_x = pick(xml_files, _xml_score)
    common = sorted(set(imgs) & set(xmls))
    report = dict(n_image_files=len(img_files), n_xml_files=len(xml_files),
                  stems_with_duplicate_images=dup_i, stems_with_duplicate_xml=dup_x,
                  images_without_xml=len(set(imgs) - set(xmls)), xml_without_image=len(set(xmls) - set(imgs)),
                  n_paired=len(common))
    log.info("Discovery: %s", report)

    img_rows, box_rows, degenerate = [], [], 0
    for stem in common:
        im = cv2.imread(str(imgs[stem]), cv2.IMREAD_UNCHANGED)
        if im is None:
            log.warning("Unreadable image %s", imgs[stem]); continue
        h, w = im.shape[:2]
        ch = 1 if im.ndim == 2 else im.shape[2]
        boxes, (xw, xh) = parse_annotation(xmls[stem])
        kept = 0
        for b in boxes:
            x0, y0 = max(0.0, b["xmin"]), max(0.0, b["ymin"])
            x1, y1 = min(float(w), b["xmax"]), min(float(h), b["ymax"])
            if x1 - x0 < 2 or y1 - y0 < 2:
                degenerate += 1; continue
            box_rows.append(dict(box_id=f"{stem}_b{kept}", image_id=stem, xmin=x0, ymin=y0, xmax=x1, ymax=y1,
                                 w=x1 - x0, h=y1 - y0, label=b["label"], fmt=b["fmt"]))
            kept += 1
        img_rows.append(dict(image_id=stem, image_path=imgs[stem].relative_to(raw_dir).as_posix(),
                             ann_path=xmls[stem].relative_to(raw_dir).as_posix(), width=w, height=h,
                             channels=ch, dtype=str(im.dtype), xml_width=xw, xml_height=xh, n_boxes=kept))
    images_df, boxes_df = pd.DataFrame(img_rows), pd.DataFrame(box_rows)
    report["degenerate_boxes_dropped"] = degenerate
    report["images_with_zero_boxes"] = int((images_df.n_boxes == 0).sum())
    return images_df, boxes_df, report
