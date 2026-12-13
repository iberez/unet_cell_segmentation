"""Evaluate trained U-Nets on sections they were not trained on.

    python3 unet_evaluation_dict.py --cv           # every fold model on its own validation slides (slide split)
    python3 unet_evaluation_dict.py --split val    # one model on its own validation set
    python3 unet_evaluation_dict.py --split test   # one model on its own test set: once, at the very end
    python3 unet_evaluation_dict.py --split train  # one model on its own training set (slide split: writes hard negatives)
    python3 unet_evaluation_dict.py --all --images DIR --masks DIR   # one model on every section of a new brain
    python3 unet_evaluation_dict.py --all --images DIR --masks DIR --sections   # ... only the sections that
                                   # aav_10x_filter.py kept: the "yes" rows of the "kept" column of
                                   # <brain>_aav_10x_filter.csv next to DIR (or --sections PATH for another CSV, or a
                                   # .txt list); results then go to evaluation/all10x_<model>_<time>/

--weights picks the model for --split and --all: a path, or just its name in the models folder ("aav_section").
The model is evaluated with the channel, mask and MULTI_BRAIN setting recorded next to its weights, whatever
unet_training_dict.py is set to now. Without --weights, the model is the one the current settings point to:
models/final.pth when SPLIT_MODE in
unet_training_dict.py is "slide", and models/section.pth when it is "section". Which sections a model
trained, validated and is tested on is read from the .json record saved next to its weights; weights
without one were trained on the original slide split in split_by_slide.json.

Everything that has to match training (file pairing, size check, loaders, normalisation, network,
patch size, the slides) is imported from unet_training_dict.py, which must sit next to this file.

The masks come in two kinds, and each section is scored according to its kind:
    outlines   every cell is drawn as a shape      -> pixel Dice, and cells matched by overlap (IoU)
    dots       every cell is a small fixed marker  -> a marker is matched if a predicted object touches
                                                      it; Dice and outlines mean nothing

Counts are per cell, not per pixel: a true positive (TP) is an annotated cell matched by a predicted object,
a false negative (FN) an annotated cell with no match, and a false positive (FP) a predicted object that
matches no annotated cell. Recall = TP / annotated cells; precision = matched predicted objects / all
predicted objects.

Results go to <data directory>/evaluation/<cv or split>_<date>_<time>/ :
    summary.txt            the numbers printed at the end
    sections.csv           the same counts, one row per section
    slide_stats.csv        the same counts, one row per slide (the PER SLIDE table of the summary)
    false_positives.csv    every false positive: where it is, how big, how far from the nearest annotated cell
    gallery.pdf            close-ups of false negatives, false positives and true positives
    sections_overview.pdf  one page per section showing where the true positives, false negatives and
                           false positives are
    sections_overview_jpegs_overlay.pdf
                           the same pages drawn on the sections' JPEGs at full resolution, if a "jpegs" folder
                           sits next to the section images (or --jpegs names one); JPEGs are matched to sections
                           by name and must have the same size as the section images. The JPEG data is embedded
                           unchanged, so the file is about as large as the JPEGs themselves
    predicted_masks/       the predicted mask of every section as a PNG (0 = background, 255 = cell)

Run on the training slides (--split train), it also writes hard_negatives.csv into the data directory:
the false positives of the current model on the sections it was trained on. unet_training_dict.py reads
that file and draws extra background patches at those places.
"""

import argparse
import contextlib
import csv
import io
import json
import os
import zlib
from datetime import datetime
from glob import glob

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from monai.inferers import sliding_window_inference

import unet_training_dict as tr  # also sets matplotlib's file-only backend and the PDF font settings
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

THRESHOLD = 0.5       # predicted probability above which a pixel counts as cell
SW_BATCH_SIZE = 16    # windows per forward pass (affects speed only)

# Predicted objects that come within this many pixels of the black surround (or of the image border)
# are discarded before scoring. The surround was cut out with a coarse mask, so that edge is artificial.
# Set to 0 to keep everything (and to reproduce the mean Dice of the training log exactly).
EDGE_MARGIN = 8

# Predicted objects smaller than this many pixels are discarded before scoring (0 = keep all). The summary
# prints a table of what larger values would do, so choose it from a validation run. 20 px was chosen from
# the validation run of 8 October: it removed half of the false positives and 5 of 1210 true positives.
MIN_OBJECT_AREA = 20

# A false positive closer than this to an annotated cell (centre to centre) is counted as "near a cell".
NEAR_CELL_DISTANCE = 40

# Outlined cells: an annotated cell and a predicted object are compared by IoU = overlap / union.
FOUND_IOU = 0.1       # an annotated cell counts as a true positive from this IoU up ...
CLOSE_IOU = 0.5       # ... and as a true positive with a closely matching outline from this IoU up

CROP = 128            # side of the gallery close-ups, in pixels
EXAMPLES_PER_ROW = 12
CATEGORIES = [
    "false negative",
    "false positive",
    "true positive, outline differs",
    "true positive, outline matches",
    "true positive (dot marker)",
]
STRUCTURE = np.ones((3, 3), dtype=bool)  # pixels touching at a corner belong to the same object


def annotation_type(cell_areas):
    """'dots' if (nearly) all annotated objects have one and the same size, i.e. are point markers.

    Masks with fewer than three objects cannot be told apart this way and are treated as outlines.
    """
    if len(cell_areas) == 0:
        return "empty"
    _, counts = np.unique(cell_areas, return_counts=True)
    return "dots" if len(cell_areas) >= 3 and counts.max() >= 0.8 * len(cell_areas) else "outlines"


def predict_section(model, image, device):
    """Predicted cell mask (Y, X, bool) for one normalised section (1, Y, X), tiled exactly as in training."""
    with torch.no_grad():
        inputs = torch.from_numpy(image)[None].to(device)  # (1, 1, Y, X)
        logits = sliding_window_inference(inputs, tr.PATCH_SIZE, SW_BATCH_SIZE, model)
        return (torch.sigmoid(logits)[0, 0] > THRESHOLD).cpu().numpy()


def remove_edge_objects(predicted, truth, image):
    """Drop predicted objects that come within EDGE_MARGIN pixels of the black surround or the image border.

    Returns the cleaned mask and three counts: objects removed, how many of those overlapped an
    annotated cell, and how many annotated cells lie in that edge band themselves.
    """
    if EDGE_MARGIN <= 0:
        return predicted, 0, 0, 0
    tissue = (image > 0).view(np.uint8)
    interior = ndimage.minimum_filter(tissue, size=2 * EDGE_MARGIN + 1, mode="constant", cval=0).astype(bool)
    labels, _ = ndimage.label(predicted, structure=STRUCTURE)
    at_edge = np.unique(labels[predicted & ~interior])
    removed = np.isin(labels, at_edge) & predicted
    on_cells = len(np.unique(labels[removed & truth]))
    true_labels, _ = ndimage.label(truth, structure=STRUCTURE)
    cells_at_edge = len(np.unique(true_labels[truth & ~interior]))
    return predicted & ~removed, len(at_edge), on_cells, cells_at_edge


def remove_small_objects(predicted, truth):
    """Drop predicted objects smaller than MIN_OBJECT_AREA pixels.

    Returns the cleaned mask, the number of objects removed, and how many of those overlapped an annotated cell.
    """
    if MIN_OBJECT_AREA <= 0:
        return predicted, 0, 0
    labels, _ = ndimage.label(predicted, structure=STRUCTURE)
    small = np.flatnonzero(np.bincount(labels.ravel())[1:] < MIN_OBJECT_AREA) + 1
    removed = np.isin(labels, small) & predicted
    return predicted & ~removed, len(small), len(np.unique(labels[removed & truth]))


def match_objects(truth, predicted):
    """Compare annotated cells with predicted objects in one section.

    Both masks are split into connected objects. Two comparisons are made:
    - by IoU: every overlapping (cell, object) pair gets an IoU, and pairs are accepted best-first,
      each cell and each object used at most once (one blob over three cells is credited with one);
    - by touch: whether a cell shares any pixel with a predicted object, and how many cells each
      object touches (this is what counts for dot markers, where shapes mean nothing).
    """
    true_labels, n_true = ndimage.label(truth, structure=STRUCTURE)
    pred_labels, n_pred = ndimage.label(predicted, structure=STRUCTURE)
    true_area = np.bincount(true_labels.ravel(), minlength=n_true + 1)
    pred_area = np.bincount(pred_labels.ravel(), minlength=n_pred + 1)

    # overlap of every (cell, object) pair that shares at least one pixel
    both = (true_labels > 0) & (pred_labels > 0)
    codes, intersection = np.unique(
        true_labels[both].astype(np.int64) * (n_pred + 1) + pred_labels[both], return_counts=True
    )
    cell, obj = codes // (n_pred + 1), codes % (n_pred + 1)
    iou = intersection / (true_area[cell] + pred_area[obj] - intersection)

    cell_iou = np.zeros(n_true + 1)             # IoU of each cell with the object matched to it (0 = none)
    cell_object = np.zeros(n_true + 1, dtype=int)
    object_taken = np.zeros(n_pred + 1, dtype=bool)
    for k in np.argsort(-iou):
        if iou[k] < FOUND_IOU:
            break
        if cell_object[cell[k]] == 0 and not object_taken[obj[k]]:
            cell_object[cell[k]], cell_iou[cell[k]], object_taken[obj[k]] = obj[k], iou[k], True

    def centres(labels):
        boxes = ndimage.find_objects(labels)
        return np.array([[(s.start + s.stop) // 2 for s in box] for box in boxes], dtype=int).reshape(-1, 2)

    cell_touched = np.zeros(n_true + 1, dtype=bool)
    cell_touched[cell] = True
    return {
        "n_true": n_true,
        "n_pred": n_pred,
        "cell_area": true_area[1:],                     # per annotated cell
        "cell_iou": cell_iou[1:],
        "matched_object_area": np.where(cell_object[1:] > 0, pred_area[cell_object[1:]], 0),  # 0 if missed
        "cell_touched": cell_touched[1:],               # shares at least one pixel with a predicted object
        "object_area": pred_area[1:],                   # per predicted object
        "object_matched": object_taken[1:],
        "object_cells_touched": np.bincount(obj, minlength=n_pred + 1)[1:],  # annotated cells it overlaps
        "cell_centres": centres(true_labels),           # (row, column)
        "object_centres": centres(pred_labels),
    }


def collect_examples(name, image, truth, predicted, match, verdict, rng, per_category=3):
    """A few close-ups per category from one section, for the gallery."""
    found, close, false_alarm = verdict["found"], verdict["close"], verdict["false_alarm"]
    tag = " [dots]" if verdict["kind"] == "dots" else ""
    with_iou = lambda keep: [(c, f"IoU {i:.2f}") for c, i in zip(match["cell_centres"][keep], match["cell_iou"][keep])]
    candidates = {
        "false negative": [(c, "") for c in match["cell_centres"][~found]],
        "false positive": [(c, "") for c in match["object_centres"][false_alarm]],
    }
    if verdict["kind"] == "dots":
        candidates["true positive (dot marker)"] = [(c, "") for c in match["cell_centres"][found]]
    else:
        candidates["true positive, outline differs"] = with_iou(found & ~close)
        candidates["true positive, outline matches"] = with_iou(close)

    examples = {category: [] for category in CATEGORIES}
    for category, items in candidates.items():
        for k in rng.permutation(len(items))[:per_category]:
            (row, col), note = items[k]
            r0 = int(np.clip(row - CROP // 2, 0, max(truth.shape[0] - CROP, 0)))
            c0 = int(np.clip(col - CROP // 2, 0, max(truth.shape[1] - CROP, 0)))
            window = (slice(r0, r0 + CROP), slice(c0, c0 + CROP))
            examples[category].append(
                {
                    "image": image[window].copy(),
                    "truth": truth[window].copy(),
                    "predicted": predicted[window].copy(),
                    "title": f"{name}{tag}\n{note}".strip(),
                }
            )
    return examples


def save_gallery(examples, path, rng):
    """One row of close-ups per category: annotated outline in green, predicted outline in dashed magenta."""
    fig, axes = plt.subplots(
        len(CATEGORIES), EXAMPLES_PER_ROW, figsize=(2 * EXAMPLES_PER_ROW, 2.3 * len(CATEGORIES)), squeeze=False
    )
    for row, category in enumerate(CATEGORIES):
        chosen = [examples[category][k] for k in rng.permutation(len(examples[category]))[:EXAMPLES_PER_ROW]]
        for col in range(EXAMPLES_PER_ROW):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                row_label = category.replace(", ", ",\n").replace(" (", "\n(")  # two short lines instead of one long one
                ax.set_ylabel(f"{row_label}\n({len(examples[category])} collected)", fontsize=9)
            if col >= len(chosen):
                ax.set_frame_on(False)
                continue
            example = chosen[col]
            low, high = np.percentile(example["image"], [1, 99.8])
            ax.imshow(example["image"], cmap="gray", vmin=low, vmax=max(high, low + 1e-6), interpolation="nearest")
            if example["truth"].any():
                ax.contour(example["truth"], levels=[0.5], colors="lime", linewidths=1.2)
            if example["predicted"].any():
                ax.contour(example["predicted"], levels=[0.5], colors="magenta", linewidths=1.2, linestyles="--")
            ax.set_title(example["title"], fontsize=6)
    fig.suptitle(
        f"{CROP} x {CROP} pixel close-ups (contrast stretched per panel).  "
        "Solid green: annotated cell.  Dashed magenta: predicted cell.",
        fontsize=11,
    )
    fig.savefig(path, transparent=True, bbox_inches="tight")
    plt.close(fig)


# Overview squares: (label, colour as RGB 0-1). Drawn in this order, so false positives end up on top.
MARKER_STYLES = [("true positive", (0.0, 1.0, 0.0)), ("false negative", (1.0, 0.0, 0.0)), ("false positive", (1.0, 0.0, 1.0))]
MARKER_SIDE = 6.3   # points: side of a square (matplotlib marker size 40 = 6.3 pt squared)
MARKER_LINE = 1.2   # points: line width of a square


def overview_title(name, model_name, verdict, dice):
    detail = {"dots": "dot markers", "empty": "empty mask"}.get(verdict["kind"], f"outlined cells, pixel Dice {dice:.2f}")
    return f"{name} [{model_name}]  ({detail})"


def overview_markers(match, verdict):
    """[(label, colour, centres as (row, column) array)] for the true positives, false negatives, false positives."""
    centres = [
        match["cell_centres"][verdict["found"]],
        match["cell_centres"][~verdict["found"]],
        match["object_centres"][verdict["false_alarm"]],
    ]
    return [(label, colour, c) for (label, colour), c in zip(MARKER_STYLES, centres)]


def add_overview_page(pdf, name, image, match, verdict, dice, model_name):
    """One page: the whole section, shrunk, with every annotated cell and predicted object marked."""
    step = max(1, max(image.shape) // 1200)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(image[::step, ::step], cmap="gray", vmin=0, vmax=max(np.percentile(image, 99.9), 1e-6))
    for label, colour, centres in overview_markers(match, verdict):
        ax.scatter(
            centres[:, 1] / step, centres[:, 0] / step, label=f"{label} ({len(centres)})",
            marker="s", facecolors="none", edgecolors=[colour], s=MARKER_SIDE**2, linewidths=MARKER_LINE,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(overview_title(name, model_name, verdict, dice))
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


class JpegOverlayPdf:
    """A PDF of the sections' JPEGs at full resolution, with the overview squares, title and legend on top.

    Each JPEG is embedded byte for byte (no re-compression, no downsampling), so zooming in shows every pixel
    of the original; the squares and text are vector graphics and stay sharp at any zoom. Pages are written
    one at a time, so only one JPEG is in memory. Use as a context manager, or call close().
    """

    IMAGE_SIZE = 612.0   # points: the longer side of the drawn section (8.5 inches, like the matplotlib pages)
    MARGIN = 18.0
    TITLE_BAND = 26.0
    TITLE_SIZE = 11.0
    LEGEND_SIZE = 9.0

    def __init__(self, path):
        self.path = path
        self.file = open(path, "wb")
        self.offsets = {}
        self.page_ids = []
        self.next_id = 5  # 1: catalog, 2: page tree, 3: font, 4: legend transparency
        self.file.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        self._object(3, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        self._object(4, b"<< /Type /ExtGState /ca 0.9 >>")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _object(self, number, body, stream=None):
        self.offsets[number] = self.file.tell()
        self.file.write(f"{number} 0 obj\n".encode() + body)
        if stream is not None:
            self.file.write(b"\nstream\n" + stream + b"\nendstream")
        self.file.write(b"\nendobj\n")

    def _new_id(self):
        self.next_id += 1
        return self.next_id - 1

    @staticmethod
    def _text(s):
        """A PDF string literal (Helvetica, WinAnsi)."""
        s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        return b"(" + s.encode("cp1252", "replace") + b")"

    @staticmethod
    def _text_width(s, size):
        return 0.52 * size * len(s)  # Helvetica is about half an em wide per character on average

    def add_page(self, jpeg_path, title, markers):
        """One page: the JPEG at jpeg_path, with markers = [(label, colour, centres as (row, column))] on top."""
        with Image.open(jpeg_path) as jpeg:
            width, height, mode = jpeg.width, jpeg.height, jpeg.mode
            if mode in ("RGB", "L"):
                with open(jpeg_path, "rb") as f:
                    data = f.read()
            else:  # an unusual JPEG (e.g. CMYK): re-encode once as an RGB JPEG
                buffer = io.BytesIO()
                jpeg.convert("RGB").save(buffer, "JPEG", quality=95)
                data, mode = buffer.getvalue(), "RGB"
        colour_space = b"/DeviceGray" if mode == "L" else b"/DeviceRGB"
        image_id = self._new_id()
        self._object(
            image_id,
            b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s /BitsPerComponent 8 "
            b"/Filter /DCTDecode /Length %d >>" % (width, height, colour_space, len(data)),
            data,
        )

        # geometry, in points: the section fills IMAGE_SIZE along its longer side
        scale = self.IMAGE_SIZE / max(width, height)
        image_w, image_h = width * scale, height * scale
        m = self.MARGIN
        page_w, page_h = image_w + 2 * m, image_h + 2 * m + self.TITLE_BAND
        ops = [b"q %.4f 0 0 %.4f %.4f %.4f cm /Im0 Do Q" % (image_w, image_h, m, m)]

        # squares, centred on the pixels (rows count down from the top, PDF y counts up from the bottom)
        half = MARKER_SIDE / 2
        ops.append(b"%.2f w" % MARKER_LINE)
        for _, (r, g, b), centres in markers:
            if len(centres) == 0:
                continue
            ops.append(b"%.3f %.3f %.3f RG" % (r, g, b))
            for row, col in centres:
                x = m + (col + 0.5) * scale - half
                y = m + (height - row - 0.5) * scale - half
                ops.append(b"%.2f %.2f %.2f %.2f re" % (x, y, MARKER_SIDE, MARKER_SIDE))
            ops.append(b"S")

        # title, centred above the section
        tx = max(m, page_w / 2 - self._text_width(title, self.TITLE_SIZE) / 2)
        ty = m + image_h + (self.TITLE_BAND - self.TITLE_SIZE) / 2 + 2
        ops.append(b"0 g BT /F1 %.1f Tf %.2f %.2f Td %s Tj ET" % (self.TITLE_SIZE, tx, ty, self._text(title)))

        # legend in the upper right corner: white box at 90% opacity, one line per kind of square
        entries = [(f"{label} ({len(centres)})", colour) for label, colour, centres in markers]
        size, line, pad, gap = self.LEGEND_SIZE, self.LEGEND_SIZE * 1.45, 5.0, 6.0
        box_w = pad + MARKER_SIDE + gap + max(self._text_width(t, size) for t, _ in entries) + pad
        box_h = len(entries) * line + 2 * pad - (line - size)
        box_x, box_y = m + image_w - 6 - box_w, m + image_h - 6 - box_h
        ops.append(b"q /GS1 gs 1 g %.2f %.2f %.2f %.2f re f Q" % (box_x, box_y, box_w, box_h))
        ops.append(b"0.8 G 0.5 w %.2f %.2f %.2f %.2f re S %.2f w" % (box_x, box_y, box_w, box_h, MARKER_LINE))
        for i, (text, (r, g, b)) in enumerate(entries):
            baseline = box_y + box_h - pad - size + 1.5 - i * line
            square_y = baseline + size * 0.35 - half
            ops.append(b"%.3f %.3f %.3f RG %.2f %.2f %.2f %.2f re S" % (r, g, b, box_x + pad, square_y, MARKER_SIDE, MARKER_SIDE))
            ops.append(
                b"0 g BT /F1 %.1f Tf %.2f %.2f Td %s Tj ET"
                % (size, box_x + pad + MARKER_SIDE + gap, baseline, self._text(text))
            )

        content = zlib.compress(b"\n".join(ops))
        content_id = self._new_id()
        self._object(content_id, b"<< /Length %d /Filter /FlateDecode >>" % len(content), content)
        page_id = self._new_id()
        self._object(
            page_id,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Resources << /Font << /F1 3 0 R >> "
            b"/ExtGState << /GS1 4 0 R >> /XObject << /Im0 %d 0 R >> >> /Contents %d 0 R >>"
            % (page_w, page_h, image_id, content_id),
        )
        self.page_ids.append(page_id)

    def close(self):
        if self.file.closed:
            return
        kids = b" ".join(b"%d 0 R" % i for i in self.page_ids)
        self._object(2, b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(self.page_ids)))
        self._object(1, b"<< /Type /Catalog /Pages 2 0 R >>")
        xref = self.file.tell()
        count = self.next_id
        self.file.write(b"xref\n0 %d\n0000000000 65535 f \n" % count)
        for number in range(1, count):
            self.file.write(b"%010d 00000 n \n" % self.offsets[number])
        self.file.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (count, xref))
        self.file.close()


def share(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def group_stats(rows, key):
    """Totals per slide (key="slide") or per model (key="model"), as one dict per group, in name order.

    recall = TP / cells; precision = share of predicted objects that match a cell; dice = mean pixel Dice
    over the group's outlined sections. A value that can't be computed is None.
    """
    stats = []
    for value in sorted({row[key] for row in rows}):
        group = [row for row in rows if row[key] == value]
        cells, objects = sum(row["cells"] for row in group), sum(row["objects"] for row in group)
        tp, fn, fp = (sum(row[k] for row in group) for k in ("true_positives", "false_negatives", "false_positives"))
        dice = [row["dice"] for row in group if row["annotation"] == "outlines"]
        stats.append(
            {
                key: value,
                "model": "/".join(sorted({row["model"] for row in group})),
                "sections": len(group),
                "dot_sections": sum(row["annotation"] == "dots" for row in group),
                "cells": cells,
                "objects": objects,
                "true_positives": tp,
                "false_negatives": fn,
                "false_positives": fp,
                "recall": tp / cells if cells else None,
                "precision": (objects - fp) / objects if objects else None,
                "dice": float(np.mean(dice)) if dice else None,
            }
        )
    return stats


def per_group_lines(rows, key, title):
    """A small table with one line per model (key="model") or per slide (key="slide")."""
    width = max([7] + [len(str(row[key])) for row in rows])
    lines = [
        "",
        title,
        f"  {key:<{width}} {'sections':>15}  {'cells':>6}  {'TP':>5}  {'FN':>5}  {'FP':>5}  {'recall':>7}  {'precision':>9}  {'Dice':>5}",
    ]
    for s in group_stats(rows, key):
        sections = f"{s['sections']}" + (f" ({s['dot_sections']} dots)" if s["dot_sections"] else "")
        lines.append(
            f"  {s[key]:<{width}} {sections:>15}  {s['cells']:>6}  {s['true_positives']:>5}  {s['false_negatives']:>5}  "
            f"{s['false_positives']:>5}  {share(s['true_positives'], s['cells']):>7}  "
            f"{share(s['objects'] - s['false_positives'], s['objects']):>9}  "
            + (f"{s['dice']:>5.2f}" if s["dice"] is not None else f"{'-':>5}")
        )
    return lines


def write_slide_stats(rows, path):
    """The per-slide table as a CSV: counts, recall and precision as fractions, mean Dice of outlined sections."""
    columns = ["slide", "model", "sections", "dot_sections", "cells", "objects", "true_positives",
               "false_negatives", "false_positives", "recall", "precision", "dice"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for s in group_stats(rows, "slide"):
            writer.writerow({c: ("" if s[c] is None else round(s[c], 4) if isinstance(s[c], float) else s[c]) for c in columns})


def summarise(rows, pooled, split, weights_path):
    """The text summary, as a list of lines. `pooled` holds per-cell and per-object arrays of the outlined sections."""
    total = lambda group, key: sum(row[key] for row in group)
    by_kind = {kind: [row for row in rows if row["annotation"] == kind] for kind in ("outlines", "dots", "empty")}
    with_cells = by_kind["outlines"] + by_kind["dots"]

    lines = [
        f"evaluated: {split}   weights: {weights_path}   threshold: {THRESHOLD}   edge margin: {EDGE_MARGIN} px"
        f"   minimum object area: {MIN_OBJECT_AREA} px",
        f"channel: raw channel {tr.RAW_CHANNEL}, mask {tr.MASK_KEY}"
        + (f' ("{tr.channel_name()}")' if tr.channel_name() else ""),
        f"sections: {len(rows)}  ({len(by_kind['outlines'])} with outlined cells, {len(by_kind['dots'])} with dot markers, "
        f"{len(by_kind['empty'])} with an empty mask)",
        f"mean Dice per section over all sections with cells: "
        f"{np.mean([row['dice'] for row in with_cells]) if with_cells else float('nan'):.4f}"
        "   (mixes outlines and dots; equals the training-log number only with both filters off)",
    ]
    if EDGE_MARGIN > 0:
        lines.append(
            f"edge filter: {total(rows, 'edge_objects_removed')} predicted objects within {EDGE_MARGIN} px of the black "
            f"surround were discarded; {total(rows, 'edge_objects_on_cells')} of them overlapped an annotated cell; "
            f"{total(rows, 'cells_at_edge')} annotated cells lie in that band"
        )
    if MIN_OBJECT_AREA > 0:
        lines.append(
            f"size filter: {total(rows, 'small_objects_removed')} predicted objects smaller than {MIN_OBJECT_AREA} px "
            f"were discarded; {total(rows, 'small_objects_on_cells')} of them overlapped an annotated cell"
        )

    group = by_kind["outlines"]
    if group:
        cells, objects, found = total(group, "cells"), total(group, "objects"), total(group, "true_positives")
        false_alarms_n = total(group, "false_positives")
        close = total(group, "true_positives_close_outline")
        overlap, both_sizes = total(group, "overlap_pixels"), total(group, "true_pixels") + total(group, "predicted_pixels")
        found_iou = pooled["cell_iou"][pooled["cell_iou"] >= FOUND_IOU]
        lines += [
            "",
            f"SECTIONS WITH OUTLINED CELLS ({len(group)})   (TP: an annotated cell matched by a predicted object, IoU >= {FOUND_IOU})",
            f"  pixels: mean Dice per section {np.mean([row['dice'] for row in group]):.4f}, "
            f"Dice over all their pixels pooled {2 * overlap / max(both_sizes, 1):.4f}",
            f"  annotated cells: {cells}    predicted objects: {objects}",
            f"  true positives (TP):   {found}  (recall {share(found, cells)})",
            f"    of these, outline closely matching (IoU >= {CLOSE_IOU}): {close}  ({share(close, cells)} of annotated cells)",
            f"  false negatives (FN):  {cells - found}  ({share(cells - found, cells)} of annotated cells)",
            f"  false positives (FP):  {false_alarms_n}  ({share(false_alarms_n, objects)} of predicted objects; "
            f"precision {share(objects - false_alarms_n, objects)})",
        ]
        if len(found_iou):
            lines.append(
                f"  outlines of the true positives: mean IoU {found_iou.mean():.2f} (a Dice of "
                f"{np.mean(2 * found_iou / (1 + found_iou)):.2f} per cell); median area annotated "
                f"{np.median(pooled['cell_area'][pooled['cell_iou'] >= FOUND_IOU]):.0f} px, predicted "
                f"{np.median(pooled['matched_object_area'][pooled['cell_iou'] >= FOUND_IOU]):.0f} px"
            )
        if len(pooled["false_alarm_area"]):
            near = int((pooled["false_alarm_distance"] < NEAR_CELL_DISTANCE).sum())
            lines.append(
                f"  median area of a false positive: {np.median(pooled['false_alarm_area']):.0f} px; "
                f"{near} of them lie within {NEAR_CELL_DISTANCE} px of an annotated cell, {false_alarms_n - near} farther away"
            )
        # what a (larger) minimum object area would do, judged from the sizes of today's objects
        found_object_area = pooled["matched_object_area"][pooled["cell_iou"] >= FOUND_IOU]
        false_alarms = false_alarms_n
        lines += [
            f"  what a larger minimum object area would do (objects under {MIN_OBJECT_AREA} px are already gone):",
            "      minimum area     FP left           TP kept",
        ]
        for area in (0, 10, 20, 30, 40, 50, 75, 100):
            left, kept = int((pooled["false_alarm_area"] >= area).sum()), int((found_object_area >= area).sum())
            lines.append(
                f"      {area:>8} px    {left:>6} ({share(left, false_alarms):>6})    {kept:>6} ({share(kept, found):>6})"
            )

    group = by_kind["dots"]
    if group:
        cells, objects, found = total(group, "cells"), total(group, "objects"), total(group, "true_positives")
        fp = total(group, "false_positives")
        lines += [
            "",
            f"SECTIONS WITH DOT MARKERS ({len(group)})   (TP: a marker touched by a predicted object; FP: an object touching no marker)",
            f"  annotated cells: {cells}    predicted objects: {objects}",
            f"  true positives (TP):   {found}  (recall {share(found, cells)})",
            f"  false negatives (FN):  {cells - found}  ({share(cells - found, cells)} of annotated cells)",
            f"  false positives (FP):  {fp}  ({share(fp, objects)} of predicted objects; precision {share(objects - fp, objects)})",
            f"  merged:        {total(group, 'merged_objects')} predicted objects touch more than one marker "
            f"({total(group, 'cells_in_merged_objects')} markers in all)",
        ]

    group = by_kind["empty"]
    if group:
        lines += ["", f"SECTIONS WITH AN EMPTY MASK ({len(group)}): {total(group, 'objects')} predicted objects, all false positives"]

    # how the models and the slides compare (TP counts outlined cells by overlap and dot markers by touch)
    models = sorted({row["model"] for row in rows})
    if len(models) > 1:
        lines += per_group_lines(rows, "model", "PER MODEL (each on its own validation slides; Dice: mean over outlined sections)")
        model_dice = [
            np.mean([row["dice"] for row in rows if row["model"] == m and row["annotation"] == "outlines"])
            for m in models
            if any(row["model"] == m and row["annotation"] == "outlines" for row in rows)
        ]
        if len(model_dice) > 1:
            lines.append(
                f"  across models: Dice {np.mean(model_dice):.3f} +/- {np.std(model_dice, ddof=1):.3f} (mean +/- SD)"
            )
    lines += per_group_lines(rows, "slide", "PER SLIDE (anterior to posterior; Dice: mean over outlined sections)")
    return lines


def check_channel(weights_path, check_brains=True):
    """Stop if the model was trained on another channel or mask than RAW_CHANNEL / MASK_KEY are set to now, or
    (with check_brains) with another MULTI_BRAIN setting, since its sections are then named differently.
    """
    info_path = tr.model_info_path(weights_path)
    if not os.path.exists(info_path):
        return
    with open(info_path) as f:
        info = json.load(f)
    if check_brains and info.get("multi_brain", False) != tr.MULTI_BRAIN:
        raise SystemExit(
            f"{weights_path} was trained with MULTI_BRAIN = {info.get('multi_brain', False)}, but unet_training_dict.py "
            f"has MULTI_BRAIN = {tr.MULTI_BRAIN}: set it there to match the model"
        )
    if "raw_channel" in info and (info["raw_channel"], info["mask_key"]) != (tr.RAW_CHANNEL, tr.MASK_KEY):
        raise SystemExit(
            f"{weights_path} was trained on raw channel {info['raw_channel']} with mask {info['mask_key']}, but "
            f"unet_training_dict.py is set to raw channel {tr.RAW_CHANNEL} with mask {tr.MASK_KEY}: set RAW_CHANNEL "
            "and MASK_KEY there to match the model"
        )


def resolve_weights(name, data_dir):
    """The weights file for --weights: a path, or a model's name in the models folder ("aav_section",
    "aav_section.pth" or its record "aav_section.json")."""
    candidates = [name]
    if name.endswith(".json"):
        candidates = [name[: -len(".json")] + ".pth"]
    if not candidates[0].endswith(".pth"):
        candidates.append(name + ".pth")
    candidates += [os.path.join(data_dir, tr.MODEL_FOLDER, os.path.basename(c)) for c in list(candidates)]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise SystemExit(f"{name} not found (also looked for {', '.join(candidates[1:])})")


# The channel/mask pair without a name in unet_training_dict.CHANNEL_NAMES: its models have no name in front
# (section.pth, final.pth). Used when a model's record predates recording the channel.
UNNAMED_CHANNEL = (0, "BW_I2")


def channel_from_name(weights_path):
    """(raw channel, mask) for a model whose record doesn't name them, from the name in front of its file name:
    "aav_section.pth" -> the pair named "aav" in CHANNEL_NAMES; no name in front ("section.pth") -> UNNAMED_CHANNEL.
    """
    stem = os.path.splitext(os.path.basename(weights_path))[0]
    for pair, name in tr.CHANNEL_NAMES.items():
        if stem.startswith(f"{name}_"):
            return pair
    return UNNAMED_CHANNEL


def adopt_model_settings(weights_path):
    """Set RAW_CHANNEL, MASK_KEY and MULTI_BRAIN to what the model was trained with, as its record says.

    Records written before the channel was recorded name no channel: it is then taken from the model's file name
    (channel_from_name), never from what unet_training_dict.py happens to be set to now, which may be another
    channel. Every model trained before MULTI_BRAIN existed was trained on one brain.
    """
    info = {}
    info_path = tr.model_info_path(weights_path)
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
    before = (tr.RAW_CHANNEL, tr.MASK_KEY, tr.MULTI_BRAIN)
    if "raw_channel" in info:
        tr.RAW_CHANNEL, tr.MASK_KEY = info["raw_channel"], info["mask_key"]
        where = "as recorded with the model"
    else:
        tr.RAW_CHANNEL, tr.MASK_KEY = channel_from_name(weights_path)
        where = ("from the model's file name (its record doesn't name its channel; add \"raw_channel\" and "
                 f"\"mask_key\" to {info_path} to make it explicit)")
    tr.MULTI_BRAIN = bool(info.get("multi_brain", False))
    print(
        f"model {weights_path}: raw channel {tr.RAW_CHANNEL}, mask {tr.MASK_KEY}"
        + (f' ("{tr.channel_name()}")' if tr.channel_name() else "")
        + f", {'several brains' if tr.MULTI_BRAIN else 'one brain'}; channel and mask {where}"
    )
    if (tr.RAW_CHANNEL, tr.MASK_KEY, tr.MULTI_BRAIN) != before:
        print(
            f"NOTE: unet_training_dict.py is set to raw channel {before[0]}, mask {before[1]}, MULTI_BRAIN = {before[2]}; "
            "this evaluation uses the model's settings instead"
        )


def results_label(args, model_name):
    """Name of the results folder, before the time: cv_aav, val_aav_section, all_aav_section, test_section, ..."""
    if args.cv:
        return "_".join(["cv"] + tr.output_tags())
    if args.all and getattr(args, "sections", None) is not None:
        return f"all10x_{model_name}"   # only the sections the 10x AAV filter kept
    return f"{'all' if args.all else args.split}_{model_name}"


def sets_of_model(weights_path, images, segs, data_dir):
    """The training, validation and test sections of a model, from the record saved next to its weights.

    Returns ({"train": [...], "val": [...], "test": [...]}, split mode). Records of slide-split runs list
    slides, records of section-split runs list sections; weights without a record were trained on the
    original slide split in SPLIT_FILE.
    """
    info = {}
    info_path = tr.model_info_path(weights_path)
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)

    if "train_sections" in info:
        sets = {name: tr.files_for_sections(images, segs, info[f"{name}_sections"]) for name in ("train", "val", "test")}
        for name, files in sets.items():
            if len(files) != len(info[f"{name}_sections"]):
                print(f"WARNING: {len(info[name + '_sections']) - len(files)} {name} sections of this model were not found")
        return sets, "section"

    if "train_slides" in info:
        slides = {name: info[f"{name}_slides"] for name in ("train", "val", "test")}
    else:
        assignment = tr.slide_assignment(images, os.path.join(data_dir, tr.data_file(tr.SPLIT_FILE)))
        slides = {name: sorted(s for s, part in assignment.items() if part == name) for name in ("train", "val", "test")}
    return {name: tr.files_for_slides(images, segs, slides[name]) for name in slides}, "slide"


def jpeg_key(name):
    """A section name in a form that matches its JPEG: "S001.tif_section_2_f" and "S001_tif_section_2_f" agree."""
    return name.lower().replace(".", "_")


def find_jpegs(images, jpeg_folder=None):
    """(folder, {jpeg_key: path}) for the sections' JPEGs, or (None, {}) if there is no JPEG folder.

    Without jpeg_folder, looks for a folder called "jpegs" next to the folder of section images, then inside it.
    """
    if jpeg_folder is None:
        image_folder = os.path.dirname(os.path.abspath(images[0]))
        candidates = [os.path.join(os.path.dirname(image_folder), "jpegs"), os.path.join(image_folder, "jpegs")]
        jpeg_folder = next((c for c in candidates if os.path.isdir(c)), None)
        if jpeg_folder is None:
            return None, {}
    elif not os.path.isdir(jpeg_folder):
        raise SystemExit(f"{jpeg_folder} is not a folder")
    paths = [p for p in glob(os.path.join(jpeg_folder, "*")) if os.path.splitext(p)[1].lower() in (".jpg", ".jpeg")]
    return jpeg_folder, {jpeg_key(os.path.splitext(os.path.basename(p))[0]): p for p in paths}


def jpeg_fits(path, shape):
    """Whether the JPEG at path has the size of a section image of shape (rows, columns).

    Section images are sometimes trimmed by a pixel at the bottom or right to match their mask
    (check_pair_shapes), so the JPEG may be that much larger; a bigger difference means another image.
    """
    with Image.open(path) as jpeg:  # reads the header only
        width, height = jpeg.size
    rows, cols = shape
    return 0 <= height - rows <= tr.SHAPE_TOLERANCE and 0 <= width - cols <= tr.SHAPE_TOLERANCE


def pairs_in_folders(image_folder, mask_folder):
    """Image/mask pairs from two folders (a new brain), matched by name and size-checked exactly as in training."""
    for folder in (image_folder, mask_folder):
        if not os.path.isdir(folder):
            raise SystemExit(f"{folder} is not a folder")
    images = sorted(glob(os.path.join(image_folder, "*.tiff")))
    segs = sorted(glob(os.path.join(mask_folder, "*.mat")))
    print(f"len images: {len(images)}")
    print(f"len segs: {len(segs)}")
    images, segs = tr.pair_by_name(images, segs)
    return tr.check_pair_shapes(images, segs)


def kept_sections(path, image_folder):
    """The sections aav_10x_filter.py kept: rows of its CSV whose "kept" column is "yes".

    path None means the default, <brain>_aav_10x_filter.csv in the folder that holds the image folder (where the
    filter writes it). A .txt file is read as a list of section names, one per line.
    """
    if path is None:
        folder = os.path.basename(os.path.abspath(image_folder))
        brain = folder.split("_raw_input")[0].removesuffix("_single_section") or folder
        path = os.path.join(os.path.dirname(os.path.abspath(image_folder)), f"{brain}_aav_10x_filter.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"--sections: {path} not found (run aav_10x_filter.py on these images first, or give the "
                         "path of its CSV)")
    if path.endswith(".txt"):
        with open(path) as f:
            names = {line.strip() for line in f if line.strip()}
    else:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or "section" not in rows[0] or "kept" not in rows[0]:
            raise SystemExit(f"--sections: {path} has no 'section' and 'kept' columns")
        names = {row["section"] for row in rows if row["kept"].strip().lower() == "yes"}
    if not names:
        raise SystemExit(f"--sections: {path} keeps no sections")
    return names, path


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained U-Nets on sections they were not trained on.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--cv", action="store_true", help="every fold model on its own validation slides")
    which.add_argument("--split", choices=["val", "test", "train"], help="one model (--weights) on these slides of its own")
    which.add_argument("--all", action="store_true", help="one model (--weights) on every section in --images / --masks")
    parser.add_argument("--images", help="with --all: the folder of section images (.tiff), e.g. of a new brain")
    parser.add_argument("--masks", help="with --all: the folder of their masks (.mat)")
    parser.add_argument(
        "--jpegs",
        help='folder of the sections\' JPEGs for sections_overview_jpegs_overlay.pdf (default: a "jpegs" folder '
        "next to the section images, if there is one)",
    )
    parser.add_argument(
        "--weights",
        help=f"model for --split and --all: a path or a name in {tr.MODEL_FOLDER}/ (e.g. aav_section); evaluated with "
        "the channel and mask it was trained on (default: the model the settings in unet_training_dict.py point to)",
    )
    parser.add_argument(
        "--sections", nargs="?", const="", default=None, metavar="CSV",
        help="with --all: evaluate only the sections aav_10x_filter.py kept (its CSV's \"kept\" column, or a .txt list "
        "of names). Without a path: <brain>_aav_10x_filter.csv in the folder that holds --images",
    )
    args = parser.parse_args()
    if args.sections is not None and not args.all:
        parser.error("--sections goes with --all")
    if args.cv and args.weights:
        parser.error("--weights goes with --split or --all; --cv always uses the fold models")
    if args.all and not (args.images and args.masks):
        parser.error("--all needs --images and --masks")
    if (args.images or args.masks) and not args.all:
        parser.error("--images and --masks go with --all")

    data_dir = tr.DATA_DIR  # where the trained models are
    if not args.cv:
        # one model: evaluate it with the channel, mask and brain setting it was trained with
        if args.weights:
            weights = resolve_weights(args.weights, data_dir)
        else:
            default_run = "section" if tr.SPLIT_MODE == "section" else "final"
            weights = tr.model_path(data_dir, default_run)
            if not os.path.exists(weights):
                how = "python3 unet_training_dict.py" + ("" if default_run == "section" else " --final")
                raise SystemExit(f"{weights} not found: train it first ({how}), or name a model with --weights")
        adopt_model_settings(weights)

    if args.all:
        # a new brain: every image/mask pair in the two folders given
        images, segs = pairs_in_folders(args.images, args.masks)
        if args.sections is not None:
            keep, sections_file = kept_sections(args.sections or None, args.images)
            paired = {tr.section_name(image) for image in images}
            pairs = [(i, s) for i, s in zip(images, segs) if tr.section_name(i) in keep]
            if not pairs:
                raise SystemExit(f"--sections: none of the {len(keep)} kept sections in {sections_file} has an "
                                 "image/mask pair here")
            images, segs = map(list, zip(*pairs))
            print(f"--sections: {len(images)} of {len(paired)} sections, as kept in {sections_file}")
            without_pair = sorted(keep - paired)
            if without_pair:
                print(f"  kept but without an image/mask pair, so not evaluated: {', '.join(without_pair)}")
    else:
        # the same pairing and size check as in training
        images, segs = tr.list_pairs(data_dir)

    # (model name, weights, sections to evaluate with those weights)
    jobs, mode = [], "slide"
    if args.cv:
        _, folds = tr.load_folds(images, data_dir)
        for k in range(len(folds)):
            weights = tr.model_path(data_dir, f"fold{k}")
            if not os.path.exists(weights):
                raise SystemExit(f"{weights} not found: run python3 unet_training_dict.py --fold {k} first")
            check_channel(weights)
            jobs.append((f"fold{k}", weights, sets_of_model(weights, images, segs, data_dir)[0]["val"]))
        label = "cross-validation, each fold model on its own validation slides"
        weights_label = os.path.join(data_dir, tr.MODEL_FOLDER, tr.tagged(f"fold0 ... fold{len(folds) - 1}"))
        model_name = None
    else:
        model_name = os.path.splitext(os.path.basename(weights))[0]
        if args.all:
            # every section counts: none of them was seen in training
            files = [{"image": image, "label": seg} for image, seg in zip(images, segs)]
            label = f"all sections in {os.path.abspath(args.images)}"
            if args.sections is not None:
                label = (f"the {len(files)} sections kept by the 10x AAV filter ({os.path.basename(sections_file)}) "
                         f"in {os.path.abspath(args.images)}")
        else:
            sets, mode = sets_of_model(weights, images, segs, data_dir)
            files = sets[args.split]
            if not files:
                raise SystemExit(f"{weights} has no {args.split} sections (the final model trains on every non-test slide)")
            if args.split == "test":
                print("NOTE: this evaluates the TEST set. Do it once, at the end.")
            label = f"{args.split} set of the {mode} split"
        jobs.append((model_name, weights, files))
        weights_label = weights

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_label = results_label(args, model_name)
    # results of a new brain go next to its image folder; everything else into the data directory
    results_root = os.path.dirname(os.path.abspath(args.images)) if args.all else data_dir
    out_dir = os.path.join(results_root, "evaluation", f"{run_label}_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(os.path.join(out_dir, "predicted_masks"))
    rng = np.random.default_rng(0)
    examples = {category: [] for category in CATEGORIES}
    pooled = {"cell_iou": [], "cell_area": [], "matched_object_area": [], "false_alarm_area": [], "false_alarm_distance": []}
    rows, false_alarm_rows = [], []  # `pooled` covers the outlined sections only

    # the sections' JPEGs, if there are any: the overview pages are drawn on them a second time
    jpeg_folder, jpeg_paths = find_jpegs(images, args.jpegs)
    jpeg_drawn, jpeg_missing, jpeg_wrong_size = [], [], []
    if jpeg_folder:
        print(f"JPEGs: {len(jpeg_paths)} in {jpeg_folder}; the overview will also be drawn on them")
    else:
        print('JPEGs: no "jpegs" folder next to the section images, so no JPEG overlay')

    n_sections = sum(len(files) for _, _, files in jobs)
    print(f"evaluating {n_sections} sections on {device}...")
    number = 0
    jpeg_pdf_path = os.path.join(out_dir, "sections_overview_jpegs_overlay.pdf")
    with PdfPages(os.path.join(out_dir, "sections_overview.pdf")) as overview, (
        JpegOverlayPdf(jpeg_pdf_path) if jpeg_folder else contextlib.nullcontext()
    ) as jpeg_overview:
        for model_name, weights, files in jobs:
            model = tr.build_model().to(device)
            model.load_state_dict(torch.load(weights, map_location=device))
            model.eval()
            for item in files:
                number += 1
                name = tr.section_key(item["image"])
                image = tr.load_and_normalize_section(item["image"])  # (1, Y, X), as the network saw it in training
                truth = tr.load_mask(item["label"])[0] > 0.5           # (Y, X) bool
                predicted = predict_section(model, image, device)     # (Y, X) bool
                image = image[0]
                predicted, edge_removed, edge_on_cells, cells_at_edge = remove_edge_objects(predicted, truth, image)
                predicted, small_removed, small_on_cells = remove_small_objects(predicted, truth)

                match = match_objects(truth, predicted)
                kind = annotation_type(match["cell_area"])
                if kind == "dots":  # point markers: judge by position only
                    found = match["cell_touched"]
                    close = np.zeros(match["n_true"], dtype=bool)
                    false_alarm = match["object_cells_touched"] == 0
                else:               # outlined cells (or an empty mask): judge by overlap
                    found = match["cell_iou"] >= FOUND_IOU
                    close = match["cell_iou"] >= CLOSE_IOU
                    false_alarm = ~match["object_matched"]
                verdict = {"kind": kind, "found": found, "close": close, "false_alarm": false_alarm}

                overlap = int((truth & predicted).sum())
                true_pixels, predicted_pixels = int(truth.sum()), int(predicted.sum())
                dice = 2 * overlap / (true_pixels + predicted_pixels) if true_pixels else float("nan")
                merged = match["object_cells_touched"] > 1
                rows.append(
                    {
                        "section": name,
                        "slide": tr.slide_of(item["image"]),
                        "model": model_name,
                        "annotation": kind,
                        "cells": match["n_true"],
                        "objects": match["n_pred"],
                        "true_positives": int(found.sum()),
                        "true_positives_close_outline": int(close.sum()),
                        "false_negatives": int((~found).sum()),
                        "false_positives": int(false_alarm.sum()),
                        "dice": dice,
                        "true_pixels": true_pixels,
                        "predicted_pixels": predicted_pixels,
                        "overlap_pixels": overlap,
                        "merged_objects": int(merged.sum()),
                        "cells_in_merged_objects": int(match["object_cells_touched"][merged].sum()),
                        "edge_objects_removed": edge_removed,
                        "edge_objects_on_cells": edge_on_cells,
                        "cells_at_edge": cells_at_edge,
                        "small_objects_removed": small_removed,
                        "small_objects_on_cells": small_on_cells,
                    }
                )
                # every false alarm: position, size, and distance to the nearest annotated cell (centre to centre)
                alarm_centres, alarm_areas = match["object_centres"][false_alarm], match["object_area"][false_alarm]
                if match["n_true"] and len(alarm_centres):
                    alarm_distances = cKDTree(match["cell_centres"]).query(alarm_centres)[0]
                else:
                    alarm_distances = np.full(len(alarm_centres), np.inf)
                for (row, col), area, distance in zip(alarm_centres, alarm_areas, alarm_distances):
                    false_alarm_rows.append(
                        {
                            "section": name,
                            "slide": tr.slide_of(item["image"]),
                            "model": model_name,
                            "annotation": kind,
                            "row": int(row),
                            "col": int(col),
                            "area_px": int(area),
                            "distance_to_cell_px": round(float(distance), 1),
                        }
                    )

                if kind == "outlines":
                    for key in ("cell_iou", "cell_area", "matched_object_area"):
                        pooled[key].append(match[key])
                    pooled["false_alarm_area"].append(alarm_areas)
                    pooled["false_alarm_distance"].append(alarm_distances)

                for category, new in collect_examples(name, image, truth, predicted, match, verdict, rng).items():
                    examples[category] += new
                add_overview_page(overview, name, image, match, verdict, dice, model_name)
                if jpeg_overview is not None:
                    jpeg_path = jpeg_paths.get(jpeg_key(tr.section_name(item["image"])))
                    if jpeg_path is None:
                        jpeg_missing.append(name)
                    elif not jpeg_fits(jpeg_path, image.shape):
                        jpeg_wrong_size.append(name)
                    else:
                        jpeg_overview.add_page(
                            jpeg_path, overview_title(name, model_name, verdict, dice), overview_markers(match, verdict)
                        )
                        jpeg_drawn.append(name)
                Image.fromarray(predicted.astype(np.uint8) * 255).save(os.path.join(out_dir, "predicted_masks", f"{name}.png"))
                print(
                    f"  {number}/{n_sections} {name} [{kind}, {model_name}]: {match['n_true']} cells: "
                    f"TP {rows[-1]['true_positives']}, FN {rows[-1]['false_negatives']}, FP {rows[-1]['false_positives']}; "
                    f"{edge_removed} edge objects discarded"
                )

    with open(os.path.join(out_dir, "sections.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_slide_stats(rows, os.path.join(out_dir, "slide_stats.csv"))
    save_gallery(examples, os.path.join(out_dir, "gallery.pdf"), rng)

    alarm_files = [os.path.join(out_dir, "false_positives.csv")]
    # false alarms on a slide-split model's own training slides are the hard negatives for the next training
    # run; a section-split model trained on parts of every slide, so its false alarms are kept out of that file
    write_hard_negatives = args.split == "train" and mode == "slide"
    if write_hard_negatives:
        alarm_files.append(os.path.join(data_dir, tr.tagged(tr.HARD_NEGATIVE_FILE)))
    for path in alarm_files:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["section", "slide", "model", "annotation", "row", "col", "area_px", "distance_to_cell_px"]
            )
            writer.writeheader()
            writer.writerows(false_alarm_rows)

    pooled = {key: np.concatenate(parts) if parts else np.array([]) for key, parts in pooled.items()}
    lines = summarise(rows, pooled, label, weights_label)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nresults saved in {out_dir}")
    if jpeg_folder:
        print(f"JPEG overlay: {len(jpeg_drawn)} of {n_sections} sections drawn on their JPEG")
        for problem, names in (("no JPEG found", jpeg_missing), ("JPEG of a different size, skipped", jpeg_wrong_size)):
            if names:
                print(f"  {problem} ({len(names)}): {', '.join(names[:10])}{' ...' if len(names) > 10 else ''}")
        if not jpeg_drawn:
            if os.path.exists(jpeg_pdf_path):
                os.remove(jpeg_pdf_path)  # an empty PDF is no use
            print("  no JPEG matched any section, so sections_overview_jpegs_overlay.pdf was not kept")
    if write_hard_negatives:
        print(
            f"{len(false_alarm_rows)} false positives on the training slides written to {alarm_files[-1]}; "
            "unet_training_dict.py will use them as hard negatives"
        )
    elif args.split == "train":
        print(f"{tr.tagged(tr.HARD_NEGATIVE_FILE)} left unchanged: hard negatives are only taken from slide-split models")


if __name__ == "__main__":
    main()
