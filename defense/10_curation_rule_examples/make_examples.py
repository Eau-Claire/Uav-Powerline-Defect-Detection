"""Dựng ảnh minh họa cho từng rule curation (A, C, D, E, G, H) để mở khi hội đồng hỏi.

Nguồn: artifacts/curation_log/changes.csv (ảnh nào bị rule nào tác động),
nhãn raw finding_nemo_raw_6cls, data/label_audit/sam_tighten/sam_boxes.csv (box SAM của rule H).
Rule A và H vẽ TRƯỚC (đỏ) | SAU (xanh); rule loại ảnh/box (C, D, E, G) vẽ nhãn raw kèm lý do.
Chạy: python defense/10_curation_rule_examples/make_examples.py [--n 8]
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/finding_nemo_raw_6cls"
LOG = ROOT / "artifacts/curation_log/changes.csv"
SAM = ROOT / "data/label_audit/sam_tighten/sam_boxes.csv"
OUT = Path(__file__).resolve().parent
NAMES = ["insulator", "insulator_broken", "insulator_flashover", "bird_nest", "foreign_object", "broken_strand"]
BIRD_NEST, FOREIGN_OBJECT, INSULATOR = 3, 4, 0
SIDE = 640

RULES = {
    "A_hflip": ("A_bird_nest_flip", "Rule A: bird_nest box mirrored, x_new = 1 - x_old"),
    "H_tighten": ("H_sam_tighten_insulator", "Rule H: SAM 2.1 tightens insulator box (0.50 <= IoU < 0.85, inside original)"),
    "C_person": ("C_person_as_foreign_object", "Rule C: person labelled as foreign_object / synthetic person paste -> removed"),
    "D_syn_fo": ("D_synthetic_foreign_object", "Rule D: synthetic foreign_object image the audit model never fits -> image removed"),
    "E_quarantine": ("E_quarantine", "Rule E: model-unseen broken_strand/foreign_object, reviewer quarantined -> image removed"),
    "G_review": ("G_contact_sheet_review", "Rule G: foreign_object box dropped after contact-sheet review"),
}


def load_labels(split, image):
    path = RAW / "labels" / split / (Path(image).stem + ".txt")
    if not path.exists():
        return []
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return [(int(r[0]), *map(float, r[1:5])) for r in rows]


def draw(img, boxes, color):
    canvas = img.copy()
    pen = ImageDraw.Draw(canvas)
    w, h = canvas.size
    for cls, x, y, bw, bh in boxes:
        x0, y0, x1, y1 = (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h
        pen.rectangle([x0, y0, x1, y1], outline=color, width=3)
        pen.text((x0 + 3, max(0, y0 - 12)), NAMES[cls], fill=color)
    return canvas


def fit(img):
    img = img.convert("RGB")
    img.thumbnail((SIDE, SIDE))
    return img


def panel(left, right, caption):
    width = max(1100, left.width + (right.width + 10 if right else 0))
    board = Image.new("RGB", (width, max(left.height, right.height if right else 0) + 28), "white")
    board.paste(left, (0, 28))
    if right:
        board.paste(right, (left.width + 10, 28))
    ImageDraw.Draw(board).text((6, 8), caption, fill="black")
    return board


def sam_boxes():
    # Chỉ insulator: bản build cuối bỏ foreign_object vì SAM cắt mất dây/đuôi vật thể.
    found = defaultdict(list)
    with SAM.open() as f:
        for r in csv.DictReader(f):
            if int(r["class6"]) == INSULATOR:
                found[(r["split"], r["image"])].append(r)
    return found


def after_boxes(rule, split, image, boxes, sam):
    if rule == "A_hflip":
        return [(c, 1 - x, y, w, h) if c == BIRD_NEST else (c, x, y, w, h) for c, x, y, w, h in boxes]
    if rule == "H_tighten":
        fixed = {(round(float(r["x"]), 4), round(float(r["y"]), 4)): r for r in sam.get((split, image), [])}
        result = []
        for c, x, y, w, h in boxes:
            r = fixed.get((round(x, 4), round(y, 4))) if c == INSULATOR else None
            result.append((c, float(r["sx"]), float(r["sy"]), float(r["sw"]), float(r["sh"])) if r else (c, x, y, w, h))
        return result
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    by_rule = defaultdict(list)
    with LOG.open() as f:
        for r in csv.DictReader(f):
            by_rule[r["rule"]].append(r)
    sam = sam_boxes()
    rng = random.Random(args.seed)

    for rule, (folder, caption) in RULES.items():
        rows = [r for r in by_rule.get(rule, []) if r["split"] == "train"]
        rng.shuffle(rows)
        target = OUT / folder
        target.mkdir(exist_ok=True)
        made = 0
        for r in rows:
            image_path = RAW / "images" / r["split"] / r["image"]
            boxes = load_labels(r["split"], r["image"])
            if not image_path.exists() or not boxes:
                continue
            img = Image.open(image_path)
            after = after_boxes(rule, r["split"], r["image"], boxes, sam)
            if rule == "H_tighten" and after == boxes:
                continue
            if rule == "H_tighten":
                changed = [i for i, (b, a) in enumerate(zip(boxes, after)) if b != a]
                boxes, after = [boxes[i] for i in changed], [after[i] for i in changed]
            before = fit(draw(img, boxes, "red"))
            right = fit(draw(img, after, "lime")) if after else None
            text = f"{caption} | {r['image']} | {r['detail']}" + (" | red = raw, green = curated" if after else " | raw labels")
            panel(before, right, text).save(target / f"{made + 1:02d}_{Path(r['image']).stem}.jpg", quality=88)
            made += 1
            if made >= args.n:
                break
        print(f"{folder}: {made} ảnh (tổng log train: {len(rows)})")


if __name__ == "__main__":
    main()
