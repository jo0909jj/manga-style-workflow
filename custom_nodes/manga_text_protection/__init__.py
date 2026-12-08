import inspect
import json
import logging
import os
import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch


_SESSIONS = {}


def colored_bubble_mask(rgb, bounds, margin):
    x1, y1, x2, y2 = bounds
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sample = hsv[y1:y2, x1:x2]
    saturated = sample[(sample[:, :, 1] > 110) & (sample[:, :, 2] > 120), 0]
    if saturated.size < 8:
        return None
    hue = int(np.bincount(saturated, minlength=180).argmax())
    height, width = rgb.shape[:2]
    search = max(margin, 2 * max(x2 - x1, y2 - y1))
    rx1, ry1 = max(0, x1 - search), max(0, y1 - search)
    rx2, ry2 = min(width, x2 + search), min(height, y2 + search)
    region = hsv[ry1:ry2, rx1:rx2]
    difference = np.abs(region[:, :, 0].astype(np.int16) - hue)
    difference = np.minimum(difference, 180 - difference)
    lines = ((difference <= 8) & (region[:, :, 1] > 100) & (region[:, :, 2] > 100)).astype(np.uint8)
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    text_area = (x2 - x1) * (y2 - y1)
    center = ((x1 + x2) / 2 - rx1, (y1 + y2) / 2 - ry1)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        bx, by, bw, bh = cv2.boundingRect(contour)
        if (text_area * 1.2 <= area <= text_area * 20
                and bx <= x1 - rx1 + 4 and by <= y1 - ry1 + 4
                and bx + bw >= x2 - rx1 - 4 and by + bh >= y2 - ry1 - 4
                and cv2.pointPolygonTest(contour, center, False) >= 0):
            candidates.append((area, contour))
    if not candidates:
        return None
    bubble = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
    cv2.drawContours(bubble, [min(candidates, key=lambda item: item[0])[1]], -1, 1, -1)
    bubble = cv2.dilate(bubble, np.ones((5, 5), np.uint8))
    return rx1, ry1, rx2, ry2, bubble


def detect_text_mask(image, model_path, confidence, padding, balloon_mask=None, uncontained_padding=50, feather=20,
                     dialogue_only=False):
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
        raise ValueError("Manga text detection requires one RGB image.")
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Manga text detector model not found: {model_path}")
    session = _SESSIONS.get(model_path)
    if session is None:
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        _SESSIONS[model_path] = session

    rgb = (image[0, :, :, :3].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
    height, width = rgb.shape[:2]
    balloons = None
    if balloon_mask is not None:
        if balloon_mask.shape[-2:] != (height, width):
            raise ValueError("Balloon mask dimensions must match the source image.")
        balloons = balloon_mask[0].detach().cpu().numpy()
    if dialogue_only:
        if balloons is None:
            raise ValueError("Dialogue text protection requires a speech-balloon mask.")
        binary = (balloons > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(binary)
        cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
        balloons = filled.astype(np.float32)
    ratio = min(1024 / width, 1024 / height)
    scaled_w, scaled_h = round(width * ratio), round(height * ratio)
    left = round((1024 - scaled_w) / 2 - 0.1)
    top = round((1024 - scaled_h) / 2 - 0.1)
    resized = cv2.resize(rgb, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    padded = np.full((1024, 1024, 3), 114, dtype=np.uint8)
    padded[top:top + scaled_h, left:left + scaled_w] = resized
    inputs = padded.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    pred = session.run(None, {session.get_inputs()[0].name: inputs})[0][0].T
    scores = pred[:, 4:6].max(axis=1)
    keep = scores >= confidence
    pred, scores = pred[keep], scores[keep]
    xywh = pred[:, :4]
    boxes = np.column_stack((xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                             xywh[:, 2], xywh[:, 3]))
    selected = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), confidence, 0.45)
    mask = np.zeros((height, width), dtype=np.float32)
    regions = []
    for i in np.asarray(selected).flatten():
        x, y, w, h = boxes[i]
        bx1 = max(0, int(np.floor((x - left) / ratio)))
        by1 = max(0, int(np.floor((y - top) / ratio)))
        bx2 = min(width, int(np.ceil((x + w - left) / ratio)))
        by2 = min(height, int(np.ceil((y + h - top) / ratio)))
        if bx2 <= bx1 or by2 <= by1:
            continue
        inside_balloon = balloons is not None and balloons[by1:by2, bx1:bx2].mean() >= 0.5
        if dialogue_only and not inside_balloon:
            continue
        envelope = None if inside_balloon else colored_bubble_mask(rgb, (bx1, by1, bx2, by2), uncontained_padding)
        if envelope is not None:
            rx1, ry1, rx2, ry2, bubble = envelope
            expanded = bubble.astype(np.float32)
            if feather:
                blurred = cv2.GaussianBlur(expanded, (0, 0), sigmaX=max(1, feather / 3))
                expanded = np.maximum(expanded, blurred)
            mask[ry1:ry2, rx1:rx2] = np.maximum(mask[ry1:ry2, rx1:rx2], expanded)
            mask[by1:by2, bx1:bx2] = 1.0
            regions.append((rx1, ry1, rx2, ry2))
            continue
        margin = padding if inside_balloon else max(padding, uncontained_padding)
        x1 = max(0, bx1 - margin)
        y1 = max(0, by1 - margin)
        x2 = min(width, bx2 + margin)
        y2 = min(height, by2 + margin)
        if x2 > x1 and y2 > y1:
            if feather:
                dx = np.minimum(np.arange(x2 - x1) + 1, np.arange(x2 - x1, 0, -1))
                dy = np.minimum(np.arange(y2 - y1) + 1, np.arange(y2 - y1, 0, -1))
                fade = np.minimum(dy[:, None], dx[None, :]).astype(np.float32) / feather
                mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], np.minimum(fade, 1))
            else:
                mask[y1:y2, x1:x2] = 1.0
            mask[by1:by2, bx1:bx2] = 1.0
            regions.append((x1, y1, x2, y2))
    if dialogue_only:
        mask *= balloons
    return torch.from_numpy(mask[None]), regions


class MangaTextProtection:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "confidence": ("FLOAT", {"default": 0.05, "min": 0.01, "max": 1.0, "step": 0.01}),
                "padding": ("INT", {"default": 12, "min": 0, "max": 100}),
                "uncontained_padding": ("INT", {"default": 50, "min": 0, "max": 200}),
                "feather": ("INT", {"default": 20, "min": 0, "max": 100}),
            },
            "optional": {
                "balloon_mask": ("MASK",),
            }
        }

    RETURN_TYPES = ("MASK", "INT")
    RETURN_NAMES = ("text_mask", "detected_regions")
    FUNCTION = "detect"
    CATEGORY = "image/manga"

    def detect(self, image, confidence, padding, uncontained_padding, feather, balloon_mask=None):
        import folder_paths

        model = Path(folder_paths.models_dir) / "manga_text" / "manga_text_detector_v0.onnx"
        mask, regions = detect_text_mask(image, str(model), confidence, padding, balloon_mask, uncontained_padding, feather)
        print(f"MangaTextProtection: detected {len(regions)} text regions.")
        return mask, len(regions)


class MangaDialogueTextProtection:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "balloon_mask": ("MASK",),
                "confidence": ("FLOAT", {"default": 0.05, "min": 0.01, "max": 1.0, "step": 0.01}),
                "padding": ("INT", {"default": 12, "min": 0, "max": 100}),
                "feather": ("INT", {"default": 8, "min": 0, "max": 100}),
            }
        }

    RETURN_TYPES = ("MASK", "INT")
    RETURN_NAMES = ("dialogue_mask", "detected_regions")
    FUNCTION = "detect"
    CATEGORY = "image/manga"

    def detect(self, image, balloon_mask, confidence, padding, feather):
        import folder_paths

        model = Path(folder_paths.models_dir) / "manga_text" / "manga_text_detector_v0.onnx"
        mask, regions = detect_text_mask(image, str(model), confidence, padding, balloon_mask,
                                         padding, feather, dialogue_only=True)
        print(f"MangaDialogueTextProtection: detected {len(regions)} dialogue text regions.")
        return mask, len(regions)


class MangaGuardLabel:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seg_elt": ("SEG_ELT",),
                "image": ("IMAGE",),
                "label": ("STRING", {"forceInput": True}),
                "min_visible_fraction": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "guard"
    CATEGORY = "image/manga"

    def guard(self, seg_elt, image, label, min_visible_fraction):
        height, width = image.shape[1:3]
        x1, y1, x2, y2 = seg_elt.bbox
        edge_clipped = x1 <= 1 or y1 <= 1 or x2 >= width - 1 or y2 >= height - 1
        if edge_clipped and (y2 - y1) / height < min_visible_fraction and label.strip().upper() == "YES":
            print("MangaGuardLabel: routing small page-edge fragment to conservative Qwen editing.")
            return ("FRAGMENT",)
        return (label,)


class MangaRequireTarget:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"segs": ("SEGS",)}}

    RETURN_TYPES = ("SEGS",)
    FUNCTION = "require"
    CATEGORY = "image/manga"

    def require(self, segs):
        if not segs[1]:
            raise ValueError("No target character was recognized; check the reference image and identity prompt.")
        return (segs,)


class MangaManualSupplement:
    """Add hand-painted characters that automatic recognition missed to the target SEGS."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segs": ("SEGS",),
                "image": ("IMAGE",),
                "manual_mask": ("MASK",),
                "text_protection": ("MASK",),
                "crop_factor": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 3.0, "step": 0.1}),
                "min_area": ("INT", {"default": 256, "min": 1, "max": 1000000, "step": 1}),
                "join_distance": ("INT", {"default": 15, "min": 1, "max": 200, "step": 1}),
            }
        }

    RETURN_TYPES = ("SEGS", "MASK")
    RETURN_NAMES = ("supplemented_targets", "manual_override")
    FUNCTION = "supplement"
    CATEGORY = "image/manga"

    @staticmethod
    def _seg_class(segs):
        if segs[1]:
            return type(segs[1][0])
        from impact.core import SEG
        return SEG

    def supplement(self, segs, image, manual_mask, text_protection, crop_factor, min_area, join_distance):
        height, width = image.shape[1:3]
        empty = torch.zeros((1, height, width), dtype=torch.float32)
        if manual_mask is None or float(manual_mask.max()) <= 0:
            return (segs, empty)

        mask = manual_mask.reshape((-1,) + tuple(manual_mask.shape[-2:]))[:1].float()
        if tuple(mask.shape[-2:]) != (height, width):
            mask = torch.nn.functional.interpolate(mask[:, None], size=(height, width), mode="nearest")[:, 0]
        painted = mask[0].cpu().numpy() > 0.5

        text = text_protection.reshape((-1,) + tuple(text_protection.shape[-2:]))[:1].float()
        if tuple(text.shape[-2:]) == (height, width):
            painted &= text[0].cpu().numpy() <= 0.5
        if not painted.any():
            return (segs, empty)

        covered = np.zeros((height, width), dtype=bool)
        for seg in segs[1]:
            x1, y1, x2, y2 = [int(v) for v in seg.crop_region]
            covered[y1:y2, x1:x2] |= np.asarray(seg.cropped_mask)[: y2 - y1, : x2 - x1] > 0.5

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join_distance, join_distance))
        joined = cv2.morphologyEx(painted.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        count, labels = cv2.connectedComponents(joined)

        seg_class = self._seg_class(segs)
        added = list(segs[1])
        override = np.zeros((height, width), dtype=np.float32)
        for index in range(1, count):
            component = (labels == index) & painted
            area = int(component.sum())
            if area < min_area:
                continue
            override[component] = 1.0
            # Painting over an already selected character only widens its protection exemption.
            if (component & covered).sum() / area >= 0.8:
                continue
            ys, xs = np.nonzero(component)
            bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
            half_w = max((bx2 - bx1) * crop_factor, 64) / 2
            half_h = max((by2 - by1) * crop_factor, 64) / 2
            x1, y1 = max(0, int(cx - half_w)), max(0, int(cy - half_h))
            x2, y2 = min(width, int(cx + half_w)), min(height, int(cy + half_h))
            cropped_mask = component[y1:y2, x1:x2].astype(np.float32)
            cropped_image = image[:, y1:y2, x1:x2, :]
            added.append(seg_class(cropped_image, cropped_mask, 1.0, [x1, y1, x2, y2], [bx1, by1, bx2, by2], "YES", None))

        print(f"MangaManualSupplement: added {len(added) - len(segs[1])} hand-painted character(s).")
        return ((segs[0], added), torch.from_numpy(override)[None])


_FACE_MODELS = {}
_FACE_CACHE = {}


def detect_faces(image, model_name, confidence):
    import folder_paths
    from ultralytics import YOLO

    path = None
    try:
        path = folder_paths.get_full_path("ultralytics_bbox", model_name)
    except Exception:
        path = None
    if not path:
        path = str(Path(folder_paths.models_dir) / "ultralytics" / "bbox" / model_name)
    if path not in _FACE_MODELS:
        _FACE_MODELS[path] = YOLO(path)
    rgb = (image[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    key = (path, confidence, rgb.shape, hash(rgb[::7, ::7].tobytes()))
    if key not in _FACE_CACHE:
        result = _FACE_MODELS[path].predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), conf=confidence, verbose=False)[0]
        _FACE_CACHE.clear()
        _FACE_CACHE[key] = result.boxes.xyxy.cpu().numpy().tolist()
    return _FACE_CACHE[key]


class MangaLowConfidenceGuard:
    """Low-confidence person detections are only accepted when they contain a face."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seg_elt": ("SEG_ELT",),
                "image": ("IMAGE",),
                "label": ("STRING", {"forceInput": True}),
                "trusted_confidence": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01}),
                "face_model": ("STRING", {"default": "face_yolov8m.pt"}),
                "face_confidence": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "guard"
    CATEGORY = "image/manga"

    def guard(self, seg_elt, image, label, trusted_confidence, face_model, face_confidence):
        if label.strip().upper() != "YES":
            return (label,)
        confidence = float(np.max(np.asarray(seg_elt.confidence, dtype=np.float32)))
        if confidence >= trusted_confidence:
            return (label,)
        x1, y1, x2, y2 = [float(v) for v in seg_elt.bbox]
        for fx1, fy1, fx2, fy2 in detect_faces(image, face_model, face_confidence):
            cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return (label,)
        print(f"MangaLowConfidenceGuard: rejected low-confidence detection {confidence:.2f} without a visible face.")
        return ("NO",)


class MangaDedupeSEGS:
    """Drop duplicate detections produced by a low detection threshold."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segs": ("SEGS",),
                "iou_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "containment_threshold": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_area_ratio": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("SEGS",)
    FUNCTION = "dedupe"
    CATEGORY = "image/manga"

    def dedupe(self, segs, iou_threshold, containment_threshold, min_area_ratio):
        def score(seg):
            return float(np.max(np.asarray(seg.confidence, dtype=np.float32)))

        def area(b):
            return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

        kept = []
        for seg in sorted(segs[1], key=score, reverse=True):
            b = [float(v) for v in seg.bbox]
            duplicate = False
            for other in kept:
                o = [float(v) for v in other.bbox]
                iw = max(0.0, min(b[2], o[2]) - max(b[0], o[0]))
                ih = max(0.0, min(b[3], o[3]) - max(b[1], o[1]))
                inter = iw * ih
                union = area(b) + area(o) - inter
                smaller = min(area(b), area(o))
                larger = max(area(b), area(o))
                if union > 0 and inter / union >= iou_threshold:
                    duplicate = True
                # A small box inside a much larger one is usually another character, not a duplicate.
                elif smaller > 0 and inter / smaller >= containment_threshold and smaller / larger >= min_area_ratio:
                    duplicate = True
                if duplicate:
                    break
            if not duplicate:
                kept.append(seg)
        print(f"MangaDedupeSEGS: kept {len(kept)} of {len(segs[1])} character detections.")
        return ((segs[0], kept),)


class MangaDeferredTagger:
    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        return nodes.NODE_CLASS_MAPPINGS["WD14Tagger|pysssss"].INPUT_TYPES()

    RETURN_TYPES = ("STRING",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "tag"
    CATEGORY = "image/manga"

    def tag(self, **kwargs):
        import nodes
        tagger = nodes.NODE_CLASS_MAPPINGS["WD14Tagger|pysssss"]()
        return tagger.tag(**kwargs)["result"]


class MangaDeferredScale:
    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        return nodes.NODE_CLASS_MAPPINGS["ImageScaleToTotalPixelsX"].INPUT_TYPES()

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("image", "width", "height")
    FUNCTION = "upscale"
    CATEGORY = "image/manga"

    def upscale(self, **kwargs):
        import nodes
        scaler = nodes.NODE_CLASS_MAPPINGS["ImageScaleToTotalPixelsX"]()
        return scaler.upscale(**kwargs)["result"]


def _get_seg_class(segs=None):
    if segs is not None and len(segs) >= 2 and segs[1]:
        return type(segs[1][0])
    from impact.core import SEG
    return SEG


def _make_crop_region(width, height, bbox, crop_factor):
    bx1, by1, bx2, by2 = [float(v) for v in bbox]
    bw = max(2.0, bx2 - bx1)
    bh = max(2.0, by2 - by1)
    cx = (bx1 + bx2) / 2.0
    cy = (by1 + by2) / 2.0
    half_w = max(bw * crop_factor, 16.0) / 2.0
    half_h = max(bh * crop_factor, 16.0) / 2.0
    x1 = max(0, int(np.floor(cx - half_w)))
    y1 = max(0, int(np.floor(cy - half_h)))
    x2 = min(width, int(np.ceil(cx + half_w)))
    y2 = min(height, int(np.ceil(cy + half_h)))
    if x2 <= x1 + 1:
        x2 = min(width, x1 + 2)
        x1 = max(0, x2 - 2)
    if y2 <= y1 + 1:
        y2 = min(height, y1 + 2)
        y1 = max(0, y2 - 2)
    return [x1, y1, x2, y2]


def _seg_to_full_mask(seg, height, width):
    x1, y1, x2, y2 = [int(v) for v in seg.crop_region]
    mask = seg.cropped_mask
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask, dtype=np.float32).squeeze()
    full = np.zeros((height, width), dtype=np.float32)
    h = min(max(0, y2 - y1), mask.shape[0] if mask.ndim >= 2 else 0, max(0, height - y1))
    w = min(max(0, x2 - x1), mask.shape[1] if mask.ndim >= 2 else 0, max(0, width - x1))
    if h > 0 and w > 0 and x1 >= 0 and y1 >= 0:
        full[y1:y1 + h, x1:x1 + w] = mask[:h, :w]
    return full


def _detect_panel_boxes(segm_detector, image, frame_threshold, frame_label, panel_padding, fallback_tiling=False):
    height, width = image.shape[1:3]
    page_area = float(height * width)
    frames = []
    if segm_detector is not None and frame_label.strip():
        want = {s.strip().lower() for s in frame_label.split(",") if s.strip()}
        raw_frames = segm_detector.detect(image, frame_threshold, 0, 1.0, 32)[1]
        for seg in raw_frames:
            if str(seg.label).strip().lower() not in want:
                continue
            bx1, by1, bx2, by2 = [int(round(float(v))) for v in seg.bbox]
            px1 = max(0, bx1 - panel_padding)
            py1 = max(0, by1 - panel_padding)
            px2 = min(width, bx2 + panel_padding)
            py2 = min(height, by2 + panel_padding)
            area = (px2 - px1) * (py2 - py1)
            # Skip tiny false panels or panels essentially equal to the full page.
            if (px2 - px1) >= 64 and (py2 - py1) >= 64 and area < page_area * 0.85:
                frames.append((px1, py1, px2, py2))
    # Only treat as a multi-panel page when at least 2 distinct panels exist.
    if len(frames) < 2:
        frames = []
    # Sort panels in reading order (top-to-bottom, right-to-left for manga).
    frames.sort(key=lambda b: (b[1] // max(1, height // 6), -b[0]))
    if not frames and fallback_tiling and min(height, width) >= 640:
        # Optional 2x2 overlapping tiles (off by default to avoid chopping full-page illustrations).
        ox = int(width * 0.12)
        oy = int(height * 0.12)
        mx, my = width // 2, height // 2
        frames = [
            (0, 0, min(width, mx + ox), min(height, my + oy)),
            (max(0, mx - ox), 0, width, min(height, my + oy)),
            (0, max(0, my - oy), min(width, mx + ox), height),
            (max(0, mx - ox), max(0, my - oy), width, height),
        ]
    return frames


class MangaPanelCharacterDetector:
    """Detect characters on both the full page and inside each detected manga panel to reduce missed small/complex poses."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segm_detector": ("SEGM_DETECTOR",),
                "image": ("IMAGE",),
                "character_threshold": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 1.0, "step": 0.01}),
                "frame_threshold": ("FLOAT", {"default": 0.25, "min": 0.01, "max": 1.0, "step": 0.01}),
                "crop_factor": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 3.0, "step": 0.1}),
                "drop_size": ("INT", {"default": 10, "min": 1, "max": 1000, "step": 1}),
                "panel_padding": ("INT", {"default": 16, "min": 0, "max": 128, "step": 1}),
                "character_label": ("STRING", {"default": "character"}),
                "frame_label": ("STRING", {"default": "frame"}),
                "fallback_tiling": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("SEGS",)
    RETURN_NAMES = ("characters",)
    FUNCTION = "detect"
    CATEGORY = "image/manga"

    def detect(self, segm_detector, image, character_threshold, frame_threshold, crop_factor,
               drop_size, panel_padding, character_label, frame_label, fallback_tiling):
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("MangaPanelCharacterDetector requires a single page image.")
        height, width = image.shape[1:3]
        want_char = {s.strip().lower() for s in character_label.split(",") if s.strip()}

        # 1. Full-page detection (captures large / cross-panel characters)
        full_segs = segm_detector.detect(image, character_threshold, 0, crop_factor, drop_size)
        seg_class = _get_seg_class(full_segs)
        collected = [
            seg for seg in full_segs[1]
            if not want_char or str(seg.label).strip().lower() in want_char
        ]
        full_count = len(collected)

        # 2. Panel-level detection (higher effective resolution for small/crowded panels)
        panels = _detect_panel_boxes(segm_detector, image, frame_threshold, frame_label,
                                     panel_padding, fallback_tiling=fallback_tiling)
        panel_hits = 0
        for px1, py1, px2, py2 in panels:
            panel_img = image[:, py1:py2, px1:px2, :]
            if panel_img.shape[1] < 32 or panel_img.shape[2] < 32:
                continue
            local_segs = segm_detector.detect(panel_img, character_threshold, 0, 1.0, drop_size)[1]
            for seg in local_segs:
                if want_char and str(seg.label).strip().lower() not in want_char:
                    continue
                lx1, ly1, lx2, ly2 = [float(v) for v in seg.bbox]
                gx1 = max(0.0, min(float(width), lx1 + px1))
                gy1 = max(0.0, min(float(height), ly1 + py1))
                gx2 = max(0.0, min(float(width), lx2 + px1))
                gy2 = max(0.0, min(float(height), ly2 + py1))
                if (gx2 - gx1) <= drop_size or (gy2 - gy1) <= drop_size:
                    continue

                # Map local mask back to full-page mask
                lcx1, lcy1, lcx2, lcy2 = [int(v) for v in seg.crop_region]
                lmask = seg.cropped_mask
                if isinstance(lmask, torch.Tensor):
                    lmask = lmask.detach().cpu().numpy()
                lmask = np.asarray(lmask, dtype=np.float32).squeeze()

                crop_region = _make_crop_region(width, height, [gx1, gy1, gx2, gy2], crop_factor)
                cx1, cy1, cx2, cy2 = crop_region
                new_mask = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.float32)

                # Paste local cropped_mask into global coordinate frame then slice crop_region
                g_mx1, g_my1 = px1 + lcx1, py1 + lcy1
                g_mx2 = g_mx1 + (lmask.shape[1] if lmask.ndim >= 2 else 0)
                g_my2 = g_my1 + (lmask.shape[0] if lmask.ndim >= 2 else 0)

                ix1, iy1 = max(cx1, g_mx1), max(cy1, g_my1)
                ix2, iy2 = min(cx2, g_mx2), min(cy2, g_my2)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                new_mask[iy1 - cy1:iy2 - cy1, ix1 - cx1:ix2 - cx1] = lmask[
                    iy1 - g_my1:iy2 - g_my1, ix1 - g_mx1:ix2 - g_mx1
                ]
                if float(new_mask.max()) <= 0.1:
                    continue

                cropped_img = image[:, cy1:cy2, cx1:cx2, :]
                collected.append(seg_class(
                    cropped_img,
                    new_mask,
                    seg.confidence,
                    crop_region,
                    [gx1, gy1, gx2, gy2],
                    seg.label,
                    None,
                ))
                panel_hits += 1

        logging.info(
            "MangaPanelCharacterDetector: %d full-page + %d panel detections across %d panels.",
            full_count, panel_hits, len(panels),
        )
        return (((height, width), collected),)


def _vlm_generate_text(clip, prompt, image, max_length=256):
    tok_kwargs = {"image": image, "skip_template": False, "min_length": 1}
    try:
        tok_sig = inspect.signature(clip.tokenize)
        if "thinking" in tok_sig.parameters:
            tok_kwargs["thinking"] = False
    except Exception:
        pass
    try:
        tokens = clip.tokenize(prompt, **tok_kwargs)
    except TypeError:
        tokens = clip.tokenize(prompt, image=image)

    gen_kwargs = {"do_sample": False, "max_length": max_length}
    try:
        gen_sig = inspect.signature(clip.generate)
        if "mtp" in gen_sig.parameters:
            gen_kwargs["mtp"] = True
    except Exception:
        pass
    try:
        generated_ids = clip.generate(tokens, **gen_kwargs)
    except TypeError:
        generated_ids = clip.generate(tokens, do_sample=False, max_length=max_length)

    text = clip.decode(generated_ids)
    _, sep, after = text.partition("</think>")
    return (after if sep else text).strip()


def _parse_grounding_boxes(text, panel_w, panel_h):
    raw_boxes = []
    # Try JSON array extraction first
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        coords = item.get("bbox_2d") or item.get("bbox") or item.get("box")
                        if isinstance(coords, (list, tuple)) and len(coords) == 4:
                            raw_boxes.append([float(v) for v in coords])
                    elif isinstance(item, (list, tuple)) and len(item) == 4:
                        raw_boxes.append([float(v) for v in item])
        except Exception:
            pass

    if not raw_boxes:
        for m in re.finditer(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", text):
            raw_boxes.append([float(m.group(i)) for i in range(1, 5)])

    if not raw_boxes:
        return []

    # Auto-detect normalized 0..1000 vs pixel coordinates
    max_val = max(max(b) for b in raw_boxes)
    is_norm = max_val <= 1000.5

    result = []
    for x1, y1, x2, y2 in raw_boxes:
        if is_norm:
            x1 = x1 / 1000.0 * panel_w
            y1 = y1 / 1000.0 * panel_h
            x2 = x2 / 1000.0 * panel_w
            y2 = y2 / 1000.0 * panel_h
        x1, x2 = sorted((max(0.0, min(float(panel_w), x1)), max(0.0, min(float(panel_w), x2))))
        y1, y2 = sorted((max(0.0, min(float(panel_h), y1)), max(0.0, min(float(panel_h), y2))))
        if (x2 - x1) >= 24.0 and (y2 - y1) >= 24.0:
            result.append((x1, y1, x2, y2))
    return result


class MangaVLMTargetGrounding:
    """Use Qwen-VL per panel to locate target character appearances missed by YOLO segmentation."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "image": ("IMAGE",),
                "targets": ("SEGS",),
                "other_characters": ("SEGS",),
                "segm_detector": ("SEGM_DETECTOR",),
                "target_description": ("STRING", {"multiline": True, "default": ""}),
                "enabled": ("BOOLEAN", {"default": True}),
                "frame_threshold": ("FLOAT", {"default": 0.25, "min": 0.01, "max": 1.0, "step": 0.01}),
                "panel_padding": ("INT", {"default": 16, "min": 0, "max": 128, "step": 1}),
                "crop_factor": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 3.0, "step": 0.1}),
                "iou_skip_threshold": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 0.95, "step": 0.05}),
                "other_overlap_skip": ("FLOAT", {"default": 0.65, "min": 0.1, "max": 1.0, "step": 0.05}),
                "min_visible_fraction": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
                "max_length": ("INT", {"default": 256, "min": 32, "max": 1024, "step": 16}),
            }
        }

    RETURN_TYPES = ("SEGS", "INT")
    RETURN_NAMES = ("targets", "grounded_added")
    FUNCTION = "ground"
    CATEGORY = "image/manga"

    def ground(self, clip, image, targets, other_characters, segm_detector, target_description,
               enabled, frame_threshold, panel_padding, crop_factor, iou_skip_threshold,
               other_overlap_skip, min_visible_fraction, max_length):
        if not enabled or not target_description.strip():
            return (targets, 0)
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("MangaVLMTargetGrounding requires a single page image.")

        height, width = image.shape[1:3]
        seg_class = _get_seg_class(targets)
        existing_items = list(targets[1])
        existing_boxes = [[float(v) for v in seg.bbox] for seg in existing_items]

        target_union = np.zeros((height, width), dtype=bool)
        for seg in existing_items:
            target_union |= _seg_to_full_mask(seg, height, width) > 0.5

        other_union = np.zeros((height, width), dtype=bool)
        for seg in other_characters[1]:
            other_union |= _seg_to_full_mask(seg, height, width) > 0.5

        panels = _detect_panel_boxes(segm_detector, image, frame_threshold, "frame",
                                     panel_padding, fallback_tiling=False)
        if not panels:
            panels = [(0, 0, width, height)]

        prompt = (
            "Locate every visible appearance of the target character in this manga panel.\n"
            f"Target character: {target_description.strip()}\n"
            "Ignore any male characters (men or boys) and ignore other characters who do not match the target.\n"
            "Ignore extreme zoomed-in close-ups with no head visible.\n"
            'Return ONLY a JSON array of 2D bounding boxes in 0-1000 normalized coordinates: [{"bbox_2d": [x1, y1, x2, y2]}].\n'
            "If the target character is not visible in this panel, return []."
        )

        added = 0
        for px1, py1, px2, py2 in panels:
            panel_img = image[:, py1:py2, px1:px2, :]
            pw, ph = px2 - px1, py2 - py1
            if pw < 48 or ph < 48:
                continue
            try:
                reply = _vlm_generate_text(clip, prompt, panel_img, max_length=max_length)
            except Exception as exc:
                logging.warning("MangaVLMTargetGrounding: VLM call failed on panel (%d,%d,%d,%d): %s",
                                px1, py1, px2, py2, exc)
                continue

            boxes = _parse_grounding_boxes(reply, pw, ph)
            for lx1, ly1, lx2, ly2 in boxes:
                gx1 = max(0, int(round(px1 + lx1)))
                gy1 = max(0, int(round(py1 + ly1)))
                gx2 = min(width, int(round(px1 + lx2)))
                gy2 = min(height, int(round(py1 + ly2)))
                bw, bh = gx2 - gx1, gy2 - gy1
                if bw < 24 or bh < 24:
                    continue
                box_area = float(bw * bh)

                # Skip if already matched by an existing target bbox or mask
                duplicate = False
                for ox1, oy1, ox2, oy2 in existing_boxes:
                    iw = max(0.0, min(gx2, ox2) - max(gx1, ox1))
                    ih = max(0.0, min(gy2, oy2) - max(gy1, oy1))
                    inter = iw * ih
                    union = box_area + max(0.0, ox2 - ox1) * max(0.0, oy2 - oy1) - inter
                    if union > 0 and (inter / union) >= iou_skip_threshold:
                        duplicate = True
                        break
                if duplicate:
                    continue

                target_cov = float(target_union[gy1:gy2, gx1:gx2].mean())
                if target_cov >= 0.5:
                    continue

                # Skip if box is essentially an already-rejected non-target character
                other_cov = float(other_union[gy1:gy2, gx1:gx2].mean())
                if other_cov >= other_overlap_skip and target_cov < 0.1:
                    continue

                edge_clipped = gx1 <= 1 or gy1 <= 1 or gx2 >= width - 1 or gy2 >= height - 1
                label = "FRAGMENT" if (edge_clipped and (bh / float(height)) < min_visible_fraction) else "YES"

                crop_region = _make_crop_region(width, height, [gx1, gy1, gx2, gy2], crop_factor)
                cx1, cy1, cx2, cy2 = crop_region
                mask = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.float32)
                mask[gy1 - cy1:gy2 - cy1, gx1 - cx1:gx2 - cx1] = 1.0

                existing_items.append(seg_class(
                    image[:, cy1:cy2, cx1:cx2, :],
                    mask,
                    np.array([0.85], dtype=np.float32),
                    crop_region,
                    [float(gx1), float(gy1), float(gx2), float(gy2)],
                    label,
                    None,
                ))
                existing_boxes.append([float(gx1), float(gy1), float(gx2), float(gy2)])
                target_union[gy1:gy2, gx1:gx2] = True
                added += 1

        logging.info("MangaVLMTargetGrounding: added %d missed target(s) across %d panels.", added, len(panels))
        return (((height, width), existing_items), added)


_CTD_SESSIONS = {}
_LAMA_SESSIONS = {}


def _find_manga_text_model(filename):
    candidates = []
    try:
        import folder_paths
        for folder_type in ("manga_text", "onnx"):
            try:
                for base in folder_paths.get_folder_paths(folder_type):
                    candidates.append(Path(base) / filename)
            except Exception:
                pass
        candidates.append(Path(folder_paths.models_dir) / "manga_text" / filename)
    except Exception:
        pass
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _get_ort_session(cache, model_path, num_threads=8):
    sess = cache.get(model_path)
    if sess is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        cache[model_path] = sess
    return sess


def _run_ctd_stroke_mask(rgb, ctd_path):
    """Run comic-text-detector.onnx and return full-resolution [0, 1] pixel-level text stroke probability map,
    gated by YOLO text-block detections (blk) + high-confidence DBNet SFX clusters to eliminate false positives
    on character faces, eyebrows, mouths, and clothing lace."""
    h, w = rgb.shape[:2]
    scale = min(1024.0 / h, 1024.0 / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((1024, 1024, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    inp = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    sess = _get_ort_session(_CTD_SESSIONS, ctd_path)
    outputs = sess.run(None, {sess.get_inputs()[0].name: inp})

    # outputs[0]: blk [1, N, 7], outputs[1]: seg [1, 1, 1024, 1024], outputs[2]: det [1, 2, 1024, 1024]
    seg = outputs[1][0, 0, :nh, :nw]
    seg_full = np.clip(cv2.resize(seg, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(np.float32)

    if len(outputs) >= 3:
        blk = outputs[0][0]
        det = outputs[2][0, 0, :nh, :nw]
        det_full = np.clip(cv2.resize(det, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(np.float32)

        # 1) YOLO text-block gate (conf >= 0.25) covers dialogue, titles, captions cleanly with 0 face/lace noise
        gate = np.zeros((h, w), dtype=np.uint8)
        for b in blk[blk[:, 4] >= 0.25]:
            cx, cy, bw, bh = b[:4]
            pad_x = min(36, max(10, int(round(bw * 0.04 / scale))))
            pad_y = min(36, max(10, int(round(bh * 0.04 / scale))))
            x1 = max(0, int((cx - bw * 0.5) / scale) - pad_x)
            y1 = max(0, int((cy - bh * 0.5) / scale) - pad_y)
            x2 = min(w, int((cx + bw * 0.5) / scale) + pad_x)
            y2 = min(h, int((cy + bh * 0.5) / scale) + pad_y)
            gate[y1:y2, x1:x2] = 1

        # 2) Preserve stylized hand-drawn SFX outside blk only when BOTH seg & DBNet det are strongly confident
        cand = ((seg_full >= 0.30) & (gate == 0)).astype(np.uint8)
        if np.any(cand):
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
            min_sfx_area = max(80, int(h * w * 0.00018))
            for i in range(1, n_lbl):
                if stats[i, cv2.CC_STAT_AREA] < min_sfx_area:
                    continue
                x, y, cw, ch = (
                    stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                    stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT],
                )
                sub_m = lbls[y:y + ch, x:x + cw] == i
                if float(seg_full[y:y + ch, x:x + cw][sub_m].max()) >= 0.88 and float(det_full[y:y + ch, x:x + cw][sub_m].max()) >= 0.55:
                    gate[y:y + ch, x:x + cw][sub_m] = 1

        seg_full = seg_full * gate.astype(np.float32)

    return seg_full


def _run_lama_manga_cropped(rgb, erase_mask_bool, lama_path, pad=56, max_crop=1024):
    """Inpaint only cropped text clusters at native resolution using lama-manga-dynamic.onnx."""
    h, w = rgb.shape[:2]
    out = rgb.copy()
    if not np.any(erase_mask_bool):
        return out, 0

    sess = _get_ort_session(_LAMA_SESSIONS, lama_path)
    # Cluster nearby text regions so each dialogue block / title line is inpainted coherently
    cluster_map = cv2.dilate(erase_mask_bool.astype(np.uint8), np.ones((45, 45), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(cluster_map)
    clusters_run = 0
    for i in range(1, num):
        x, y, cw, ch, area = stats[i]
        if area < 24:
            continue
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + cw + pad)
        y2 = min(h, y + ch + pad)
        crop_rgb = out[y1:y2, x1:x2]
        crop_m = erase_mask_bool[y1:y2, x1:x2].astype(np.float32)
        ch0, cw0 = crop_rgb.shape[:2]

        s = min(1.0, max_crop / float(max(ch0, cw0)))
        rh = max(8, int(round(ch0 * s)))
        rw = max(8, int(round(cw0 * s)))
        ph = ((rh + 7) // 8) * 8
        pw = ((rw + 7) // 8) * 8

        r_rgb = cv2.resize(crop_rgb, (rw, rh), interpolation=cv2.INTER_AREA) if s < 1.0 else crop_rgb
        r_m = (cv2.resize(crop_m, (rw, rh), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.float32) if s < 1.0 else crop_m

        pad_rgb = cv2.copyMakeBorder(r_rgb, 0, ph - rh, 0, pw - rw, cv2.BORDER_REFLECT_101)
        pad_m = cv2.copyMakeBorder(r_m, 0, ph - rh, 0, pw - rw, cv2.BORDER_CONSTANT, value=0.0)

        inp_img = pad_rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        inp_msk = pad_m[None, None].astype(np.float32)
        pred = sess.run(None, {"image": inp_img, "mask": inp_msk})[0][0]
        if float(pred.max()) <= 1.5:
            pred = pred * 255.0
        pred_rgb = np.clip(pred.transpose(1, 2, 0)[:rh, :rw], 0, 255).astype(np.uint8)
        if s < 1.0:
            pred_rgb = cv2.resize(pred_rgb, (cw0, ch0), interpolation=cv2.INTER_LINEAR)

        blend = cv2.GaussianBlur(crop_m, (7, 7), 0)[:, :, None]
        blend = np.maximum(crop_m[:, :, None], blend)
        out[y1:y2, x1:x2] = (pred_rgb * blend + crop_rgb * (1.0 - blend)).clip(0, 255).astype(np.uint8)
        clusters_run += 1

    return out, clusters_run


class MangaTextLayerClean:
    """V11 Layer-Separation Text Cleaner: extracts pixel-level text strokes via comic-text-detector,
    erases text with LaMa-Manga so downstream detection/SAM/SDXL see an unobstructed character,
    and outputs a razor-tight pixel stroke mask to composite crisp original text back at the end."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "restore_mode": ([
                    "all_detected_text",
                    "all_text_and_valid_balloons",
                    "dialogue_only",
                    "erase_only_no_restore",
                ],),
                "clean_before_detect": ("BOOLEAN", {"default": True}),
                "seg_threshold": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.9, "step": 0.01}),
                "stroke_expand": ("INT", {"default": 2, "min": 0, "max": 12, "step": 1}),
                "stroke_feather": ("INT", {"default": 2, "min": 0, "max": 12, "step": 1}),
                "erase_expand": ("INT", {"default": 7, "min": 1, "max": 24, "step": 1}),
                "exclude_watermark_corners": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "balloon_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "MASK")
    RETURN_NAMES = ("clean_image", "text_stroke_mask", "empty_text_block")
    FUNCTION = "process"
    CATEGORY = "image/manga"

    def process(self, image, restore_mode, clean_before_detect, seg_threshold, stroke_expand,
                stroke_feather, erase_expand, exclude_watermark_corners, balloon_mask=None):
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
            raise ValueError("MangaTextLayerClean requires one RGB image.")

        rgb = (image[0, :, :, :3].detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
        h, w = rgb.shape[:2]
        empty_mask = torch.zeros((1, h, w), dtype=torch.float32)

        ctd_path = _find_manga_text_model("comic-text-detector.onnx")
        if not ctd_path:
            raise FileNotFoundError(
                "comic-text-detector.onnx not found in models/manga_text/. "
                "Download from mayocream/comic-text-detector-onnx."
            )

        seg_prob = _run_ctd_stroke_mask(rgb, ctd_path)

        # 1. Build thorough erasing mask (closes hollow character interiors like bold outlined kanji)
        erase_raw = (seg_prob >= max(0.10, seg_threshold - 0.08)).astype(np.uint8)
        erase_closed = cv2.morphologyEx(erase_raw, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
        # Fill completely enclosed interior holes inside outlined glyphs
        cnts, _ = cv2.findContours(erase_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_glyph_area = float(h * w) * 0.12
        for cnt in cnts:
            if cv2.contourArea(cnt) <= max_glyph_area:
                cv2.drawContours(erase_closed, [cnt], -1, 1, cv2.FILLED)
        if erase_expand > 0:
            k = 2 * erase_expand + 1
            erase_dilated = cv2.dilate(erase_closed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        else:
            erase_dilated = erase_closed
        erase_bool = erase_dilated > 0

        # 2. Build razor-tight pixel stroke mask for final restoration
        stroke_raw = (seg_prob >= seg_threshold).astype(np.uint8)
        # Close tiny 3px gaps inside stroked glyphs so outlined kanji stay solid
        stroke_raw = cv2.morphologyEx(stroke_raw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if stroke_expand > 0:
            sk = 2 * stroke_expand + 1
            stroke_mask = cv2.dilate(stroke_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sk, sk))).astype(np.float32)
        else:
            stroke_mask = stroke_raw.astype(np.float32)

        if exclude_watermark_corners:
            # Optional: skip tiny bottom-left/right corner watermarks from restoration
            wm_h, wm_w = int(h * 0.05), int(w * 0.22)
            stroke_mask[h - wm_h:, :wm_w] = 0.0
            stroke_mask[h - wm_h:, w - wm_w:] = 0.0

        def _valid_balloons_mask(require_light_interior=False):
            if balloon_mask is None:
                return np.zeros((h, w), dtype=np.float32)
            bm = balloon_mask.reshape((-1,) + tuple(balloon_mask.shape[-2:]))[:1][0].detach().cpu().numpy()
            if bm.shape != (h, w):
                bm = cv2.resize(bm, (w, h), interpolation=cv2.INTER_NEAREST)
            binary = (bm > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid = np.zeros_like(binary)
            page_area = float(h * w)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV) if require_light_interior else None
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 100 or area > page_area * 0.45:
                    continue
                if require_light_interior:
                    tmp = np.zeros_like(binary)
                    cv2.drawContours(tmp, [cnt], -1, 1, cv2.FILLED)
                    # A genuine speech bubble must contain detected text AND have a bright neutral interior
                    if not np.any((tmp > 0) & erase_bool):
                        continue
                    bg_pixels = (tmp > 0) & (~erase_bool)
                    if int(bg_pixels.sum()) < 32:
                        bg_pixels = tmp > 0
                    mean_v = float(hsv[bg_pixels, 2].mean())
                    mean_s = float(hsv[bg_pixels, 1].mean())
                    if mean_v < 220.0 or mean_s > 25.0:
                        continue
                cv2.drawContours(valid, [cnt], -1, 1, cv2.FILLED)
            return valid.astype(np.float32)

        # Filter or union with valid speech balloons depending on restore_mode
        if restore_mode == "dialogue_only":
            stroke_mask *= _valid_balloons_mask(require_light_interior=False)
        elif restore_mode == "all_text_and_valid_balloons":
            # Keeps genuine white dialogue balloons spotless AND floats non-bubble titles as crisp pixel strokes
            stroke_mask = np.maximum(stroke_mask, _valid_balloons_mask(require_light_interior=True))
        elif restore_mode == "erase_only_no_restore":
            stroke_mask[:] = 0.0

        if stroke_feather > 0 and float(stroke_mask.max()) > 0.0:
            fk = 2 * stroke_feather + 1
            soft = cv2.GaussianBlur(stroke_mask, (fk, fk), 0)
            stroke_mask = np.maximum(stroke_mask, soft)
        stroke_mask = np.clip(stroke_mask, 0.0, 1.0).astype(np.float32)

        # 3. Clean page with LaMa-Manga so YOLO / SAM 2.1 / Canny / SDXL see uninterrupted art
        clean_rgb = rgb
        clusters = 0
        if clean_before_detect and np.any(erase_bool):
            lama_path = _find_manga_text_model("lama-manga-dynamic.onnx") or _find_manga_text_model("lama-manga.onnx")
            if lama_path:
                clean_rgb, clusters = _run_lama_manga_cropped(rgb, erase_bool, lama_path)
            else:
                logging.warning("MangaTextLayerClean: lama-manga-dynamic.onnx not found; returning original image.")

        clean_tensor = torch.from_numpy(clean_rgb.astype(np.float32) / 255.0)[None]
        logging.info(
            "MangaTextLayerClean: mode=%s, cleaned %d cluster(s), restore_cov=%.2f%%.",
            restore_mode, clusters, float((stroke_mask > 0.5).mean() * 100.0),
        )
        return (clean_tensor, torch.from_numpy(stroke_mask[None]), empty_mask)


class MangaPanelSplit:
    """V12 Whole-Panel Splitter: outputs each manga panel (or the full page if <=1 panel) as SEGS
    for mask-free, seam-free unified artist-style redrawing."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segm_detector": ("SEGM_DETECTOR",),
                "image": ("IMAGE",),
                "panel_mode": (["auto_panels", "full_page"],),
                "frame_threshold": ("FLOAT", {"default": 0.25, "min": 0.01, "max": 1.0, "step": 0.01}),
                "border_inset": ("INT", {"default": 3, "min": 0, "max": 32, "step": 1}),
                "min_panel_fraction": ("FLOAT", {"default": 0.03, "min": 0.005, "max": 0.5, "step": 0.005}),
                "frame_label": ("STRING", {"default": "frame"}),
            }
        }

    RETURN_TYPES = ("SEGS", "INT")
    RETURN_NAMES = ("panels", "panel_count")
    FUNCTION = "split"
    CATEGORY = "image/manga"

    def split(self, segm_detector, image, panel_mode, frame_threshold, border_inset,
              min_panel_fraction, frame_label):
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("MangaPanelSplit requires a single page image.")
        h, w = image.shape[1:3]
        page_area = float(h * w)
        seg_class = _get_seg_class()

        boxes = []
        if panel_mode == "auto_panels" and segm_detector is not None and frame_label.strip():
            want = {s.strip().lower() for s in frame_label.split(",") if s.strip()}
            raw = segm_detector.detect(image, frame_threshold, 0, 1.0, 32)[1]
            candidates = []
            for seg in raw:
                if str(seg.label).strip().lower() not in want:
                    continue
                x1, y1, x2, y2 = [int(round(float(v))) for v in seg.bbox]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                area = (x2 - x1) * (y2 - y1)
                if (x2 - x1) >= 64 and (y2 - y1) >= 64 and page_area * min_panel_fraction <= area < page_area * 0.90:
                    conf = float(np.max(np.asarray(seg.confidence, dtype=np.float32)))
                    candidates.append((conf, x1, y1, x2, y2))

            # Deduplicate heavily overlapping panel boxes
            candidates.sort(key=lambda item: item[0], reverse=True)
            for conf, x1, y1, x2, y2 in candidates:
                dup = False
                a1 = float((x2 - x1) * (y2 - y1))
                for ox1, oy1, ox2, oy2 in boxes:
                    iw = max(0, min(x2, ox2) - max(x1, ox1))
                    ih = max(0, min(y2, oy2) - max(y1, oy1))
                    inter = float(iw * ih)
                    union = a1 + float((ox2 - ox1) * (oy2 - oy1)) - inter
                    if union > 0 and inter / union >= 0.6:
                        dup = True
                        break
                if not dup:
                    boxes.append((x1, y1, x2, y2))

        # Fall back to single full-page panel if full_page mode or fewer than 2 sub-panels detected
        if len(boxes) < 2:
            boxes = [(0, 0, w, h)]
            inset = 0
        else:
            boxes.sort(key=lambda b: (b[1] // max(1, h // 6), -b[0]))
            inset = border_inset

        panel_segs = []
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            ix1 = min(x2 - 8, x1 + inset) if x1 > 0 else x1
            iy1 = min(y2 - 8, y1 + inset) if y1 > 0 else y1
            ix2 = max(ix1 + 8, x2 - inset) if x2 < w else x2
            iy2 = max(iy1 + 8, y2 - inset) if y2 < h else y2
            crop_img = image[:, iy1:iy2, ix1:ix2, :]
            mask = np.ones((iy2 - iy1, ix2 - ix1), dtype=np.float32)
            panel_segs.append(seg_class(
                crop_img,
                mask,
                np.array([1.0], dtype=np.float32),
                [ix1, iy1, ix2, iy2],
                [float(ix1), float(iy1), float(ix2), float(iy2)],
                f"panel_{idx + 1}",
                None,
            ))

        logging.info("MangaPanelSplit: mode=%s -> %d panel(s).", panel_mode, len(panel_segs))
        return (((h, w), panel_segs), len(panel_segs))


_UNCENSORED_VL_CACHE = {}
_UNCENSORED_VL_CAPTION_CACHE = {}


def _resolve_hf_local_snapshot(model_id):
    import os
    if os.path.isdir(model_id):
        return model_id
    cache_name = "models--" + model_id.replace("/", "--")
    hub_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub", cache_name, "snapshots")
    if os.path.isdir(hub_dir):
        snaps = sorted(
            [os.path.join(hub_dir, d) for d in os.listdir(hub_dir) if os.path.isdir(os.path.join(hub_dir, d))],
            key=os.path.getmtime,
            reverse=True,
        )
        if snaps:
            return snaps[0]
    return model_id


class MangaUncensoredVLCaption:
    """Uncensored local Qwen3-VL captioner (default: drguolai/Qwen3-VL-8B-NSFW-Caption-V4.5, 4-bit NF4)."""

    @classmethod
    def INPUT_TYPES(cls):
        default_sys = (
            "You are an uncensored, factual visual captioner paired with a ControlNet lineart adapter "
            "for anime/manga redrawing. Write 1-2 short, direct English sentences (35-70 words) covering "
            "ONLY clearly visible facts: camera angle (close-up, side view, from above, etc.), exact number "
            "and gender of characters, high-level pose and physical contact or sexual action, exact clothing "
            "items and exact colors (or explicit nudity), facial expression and gaze direction, and exact "
            "background color/elements. CRITICAL RULES: (1) NEVER specify 'left hand' or 'right hand' or "
            "detailed limb coordinates — let the ControlNet lineart control exact limb placement. "
            "(2) NEVER use uncertain words like 'possibly', 'presumably', 'appears to', or 'looks like'. "
            "(3) NEVER mention art style, comic panels, speech bubbles, text, or sound effects. "
            "(4) NEVER invent unseen objects or extra people."
        )
        default_usr = (
            "State the camera view, character count and gender, exact clothing colors, physical action/contact, "
            "facial expression, and background concisely in factual English without specifying left/right hands or guessing."
        )
        return {
            "required": {
                "image": ("IMAGE",),
                "model_id": ("STRING", {"default": "drguolai/Qwen3-VL-8B-NSFW-Caption-V4.5"}),
                "system_prompt": ("STRING", {"multiline": True, "default": default_sys}),
                "user_prompt": ("STRING", {"multiline": True, "default": default_usr}),
                "max_new_tokens": ("INT", {"default": 160, "min": 32, "max": 512, "step": 16}),
                "max_image_size": ("INT", {"default": 768, "min": 384, "max": 1280, "step": 64}),
                "quantization": (["4bit_nf4", "bf16_auto"], {"default": "4bit_nf4"}),
                "unload_mode": (["keep_loaded", "unload_after_run"], {"default": "keep_loaded"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("caption",)
    FUNCTION = "caption"
    CATEGORY = "image/manga"

    def _load_vlm(self, model_id, quantization):
        import gc
        import os
        import comfy.model_management as mm
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

        cache_key = (model_id, quantization)
        if cache_key in _UNCENSORED_VL_CACHE:
            return _UNCENSORED_VL_CACHE[cache_key]

        # Clear any previously cached VLM and ask ComfyUI to free VRAM before loading
        if _UNCENSORED_VL_CACHE:
            _UNCENSORED_VL_CACHE.clear()
            gc.collect()
        mm.unload_all_models()
        mm.soft_empty_cache()

        resolved = _resolve_hf_local_snapshot(model_id)
        local_only = os.path.isdir(resolved)
        logging.info("MangaUncensoredVLCaption: loading %s (quant=%s, local=%s)...", resolved, quantization, local_only)

        processor = AutoProcessor.from_pretrained(resolved, local_files_only=local_only)
        if quantization == "4bit_nf4":
            from transformers import BitsAndBytesConfig
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                resolved,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                dtype=torch.bfloat16,
                local_files_only=local_only,
            )
        else:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                resolved,
                device_map="auto",
                dtype=torch.bfloat16,
                local_files_only=local_only,
            )
        model.eval()
        _UNCENSORED_VL_CACHE[cache_key] = (model, processor)
        return model, processor

    def caption(self, image, model_id, system_prompt, user_prompt,
                max_new_tokens, max_image_size, quantization, unload_mode):
        import gc
        import hashlib
        from PIL import Image
        import comfy.model_management as mm

        img_np = (image[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np, mode="RGB")
        pil_img.thumbnail((int(max_image_size), int(max_image_size)), Image.LANCZOS)

        sig = hashlib.sha1(
            pil_img.tobytes()
            + f"|{model_id}|{system_prompt}|{user_prompt}|{max_new_tokens}|{max_image_size}".encode("utf-8")
        ).hexdigest()
        if sig in _UNCENSORED_VL_CAPTION_CACHE:
            cached = _UNCENSORED_VL_CAPTION_CACHE[sig]
            logging.info("MangaUncensoredVLCaption: cache hit (%d chars).", len(cached))
            return (cached,)

        model, processor = self._load_vlm(model_id, quantization)

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt.strip()}]})
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": user_prompt.strip() or "Describe this image explicitly and concisely in English."},
            ],
        })

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
        gen_ids = out_ids[:, inputs["input_ids"].shape[1]:]
        text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        _, sep, after = text.partition("</think>")
        text = (after if sep else text).strip()

        del inputs, out_ids, gen_ids
        if unload_mode == "unload_after_run":
            _UNCENSORED_VL_CACHE.clear()
            del model, processor
            gc.collect()
            mm.soft_empty_cache()

        if len(_UNCENSORED_VL_CAPTION_CACHE) > 256:
            _UNCENSORED_VL_CAPTION_CACHE.clear()
        _UNCENSORED_VL_CAPTION_CACHE[sig] = text
        logging.info("MangaUncensoredVLCaption: %s", text[:240])
        return (text,)


_DEPTH_V2_CACHE = {}


class MangaDepthAnythingV2:
    """Fast local Depth Anything V2 depth map generator (white=near, black=far) for Anima LLLite Depth."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_id": ([
                    "depth-anything/Depth-Anything-V2-Small-hf",
                    "depth-anything/Depth-Anything-V2-Base-hf",
                    "depth-anything/Depth-Anything-V2-Large-hf",
                ], {"default": "depth-anything/Depth-Anything-V2-Small-hf"}),
                "invert": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("depth_image",)
    FUNCTION = "estimate"
    CATEGORY = "image/manga"

    def estimate(self, image, model_id, invert):
        from PIL import Image
        import torch.nn.functional as F
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        import comfy.model_management as mm

        device = mm.get_torch_device()
        if model_id not in _DEPTH_V2_CACHE:
            logging.info("MangaDepthAnythingV2: loading %s...", model_id)
            proc = AutoImageProcessor.from_pretrained(model_id)
            mdl = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
            _DEPTH_V2_CACHE[model_id] = (proc, mdl)
        proc, mdl = _DEPTH_V2_CACHE[model_id]
        if next(mdl.parameters()).device != device:
            mdl = mdl.to(device)

        out_list = []
        for idx in range(image.shape[0]):
            h, w = int(image.shape[1]), int(image.shape[2])
            img_np = (image[idx].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np, mode="RGB")
            inputs = proc(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                pred = mdl(**inputs).predicted_depth
            pred = F.interpolate(pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False).squeeze(0).squeeze(0)
            p_min = float(pred.min().item())
            p_max = float(pred.max().item())
            norm = (pred - p_min) / max(1e-6, p_max - p_min)
            norm = norm.clamp(0.0, 1.0)
            if invert:
                norm = 1.0 - norm
            rgb = norm.unsqueeze(-1).repeat(1, 1, 3).detach().cpu().float()
            out_list.append(rgb)

        return (torch.stack(out_list, dim=0),)


_QWEN4_VL_CAPTION_CACHE = {}
_QWEN4_SERVER_LOCK = None
_QWEN4_MANAGED_SERVER = {"proc": None, "key": None, "port": 18188, "log_file": None}


def _get_qwen4_lock():
    global _QWEN4_SERVER_LOCK
    if _QWEN4_SERVER_LOCK is None:
        import threading
        _QWEN4_SERVER_LOCK = threading.Lock()
    return _QWEN4_SERVER_LOCK


def _stop_qwen4_managed_server():
    proc = _QWEN4_MANAGED_SERVER.get("proc")
    if proc is not None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
        except Exception:
            pass
    lf = _QWEN4_MANAGED_SERVER.get("log_file")
    if lf is not None:
        try:
            lf.close()
        except Exception:
            pass
    _QWEN4_MANAGED_SERVER["proc"] = None
    _QWEN4_MANAGED_SERVER["key"] = None
    _QWEN4_MANAGED_SERVER["log_file"] = None


import atexit as _qwen4_atexit
_qwen4_atexit.register(_stop_qwen4_managed_server)


def _strip_qwen_thinking(raw_text):
    import re
    text = (raw_text or "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("<think>"):
        text = text[len("<think>"):].strip()
    return text


class MangaQwen4VLCaption:
    """Uncensored local Qwen4-35B-A3B multimodal captioner via llama.cpp.
    Default mode runs a managed low-VRAM resident llama-server (-cmoe, ~4GB VRAM, ~9.5s/new image)
    leaving ~12GB VRAM free for Anima 2.0B so Anima NEVER needs to unload between runs!"""

    PRESET_SC117 = "Qwen4-35B-A3B-abliterated (SC117 UD-IQ4_XS, High Fidelity)"
    PRESET_ATOMIC = "Qwen4-35B-A3B-Uncensored (AtomicChat AD-IQ4_XS, Scale 1.8)"

    MODE_RESIDENT_FAST = "resident_low_vram_fast (~4GB VRAM, ~9.5s/img, keeps Anima)"
    MODE_RESIDENT_ULTRA = "resident_ultralow_vram (~3GB VRAM, ~16.5s/img, keeps Anima)"
    MODE_ON_DEMAND_CLI = "on_demand_cli (0GB resident VRAM, ~22s/img, unloads Anima)"
    MODE_EXTERNAL_API = "external_server_api (connect to server_url)"

    @classmethod
    def INPUT_TYPES(cls):
        default_sys = (
            "You are an uncensored, factual visual captioner generating an image-to-image prompt for an anime "
            "illustration model paired with Canny and Depth ControlNet. Describe ONLY what is explicitly visible "
            "in 2-4 concise, natural English sentences. Explicitly state: camera angle and framing, who is on "
            "top/bottom or front/back, exact body and head facing direction (facing viewer, facing away/from "
            "behind, side profile, looking back over shoulder), clear pose and physical or sexual contact, "
            "visible clothing colors or nudity, facial expression, and background setting/lighting. STRICT RULES: "
            "(1) NEVER invent or guess cropped or off-screen heads, faces, expressions, or limbs; if a person is "
            "mostly cropped out of frame, describe only the visible parts. (2) Completely ignore and NEVER mention "
            "speech bubbles, text, Chinese/Japanese characters, sound effects, manga borders, speed lines, or "
            "mosaic/black-bar censoring. (3) NEVER use uncertain words like 'possibly', 'presumably', or 'appears to'. "
            "(4) Output ONLY the final caption paragraph, with no labels or markdown."
        )
        default_usr = (
            "Write an accurate, uncensored visual description of the characters, exact pose, body and head facing "
            "direction, camera angle, clothing or nudity, expression, and visible setting for anime redrawing."
        )
        return {
            "required": {
                "image": ("IMAGE",),
                "model_preset": ([cls.PRESET_SC117, cls.PRESET_ATOMIC], {"default": cls.PRESET_SC117}),
                "run_mode": ([
                    cls.MODE_RESIDENT_FAST,
                    cls.MODE_RESIDENT_ULTRA,
                    cls.MODE_ON_DEMAND_CLI,
                    cls.MODE_EXTERNAL_API,
                ], {"default": cls.MODE_RESIDENT_FAST}),
                "deploy_dir": ("STRING", {"default": r"PATH_TO_QWEN4_DEPLOY_DIR"}),
                "system_prompt": ("STRING", {"multiline": True, "default": default_sys}),
                "user_prompt": ("STRING", {"multiline": True, "default": default_usr}),
                "max_new_tokens": ("INT", {"default": 768, "min": 128, "max": 2048, "step": 64}),
                "image_min_tokens": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 128}),
                "max_image_size": ("INT", {"default": 1024, "min": 512, "max": 1536, "step": 64}),
                "use_cache": ("BOOLEAN", {"default": True}),
                "server_url": ("STRING", {"default": "http://127.0.0.1:8080/v1/chat/completions"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("caption",)
    FUNCTION = "caption"
    CATEGORY = "image/manga"

    def _resolve_paths(self, model_preset, deploy_dir):
        import os
        root = deploy_dir.strip()
        cli_path = os.path.join(root, "llama-cpp", "llama-mtmd-cli.exe")
        srv_path = os.path.join(root, "llama-cpp", "llama-server.exe")
        mmproj_path = os.path.join(root, "models", "Qwen4-35B-A3B-abliterated-UD-GGUF", "mmproj-BF16.gguf")
        if model_preset == self.PRESET_ATOMIC:
            model_path = os.path.join(
                root, "models", "AtomicChat-Qwen4-35B-A3B-Uncensored-GGUF",
                "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf",
            )
            ncmoe, moe_cache = "28", "3584"
        else:
            model_path = os.path.join(
                root, "models", "Qwen4-35B-A3B-abliterated-UD-GGUF", "UD-IQ4_XS",
                "Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf",
            )
            ncmoe, moe_cache = "22", "2816"
        return cli_path, srv_path, model_path, mmproj_path, ncmoe, moe_cache

    def _free_comfy_vram(self):
        import gc
        import comfy.model_management as mm
        if _UNCENSORED_VL_CACHE:
            _UNCENSORED_VL_CACHE.clear()
        for k, (proc, mdl) in list(_DEPTH_V2_CACHE.items()):
            try:
                mdl.to("cpu")
            except Exception:
                pass
        gc.collect()
        mm.unload_all_models()
        mm.soft_empty_cache()

    def _ensure_resident_server(self, model_preset, run_mode, deploy_dir, image_min_tokens):
        import os
        import subprocess
        import tempfile
        import time
        import urllib.request

        _, srv_path, model_path, mmproj_path, _, _ = self._resolve_paths(model_preset, deploy_dir)
        for label, path in [("llama-server.exe", srv_path), ("model GGUF", model_path), ("mmproj-BF16.gguf", mmproj_path)]:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"MangaQwen4VLCaption: missing {label} at {path}")

        mmproj_on_cpu = (run_mode == self.MODE_RESIDENT_ULTRA)
        key = (model_path, mmproj_path, int(image_min_tokens), mmproj_on_cpu)
        port = _QWEN4_MANAGED_SERVER["port"]
        health_url = f"http://127.0.0.1:{port}/health"
        api_url = f"http://127.0.0.1:{port}/v1/chat/completions"

        with _get_qwen4_lock():
            proc = _QWEN4_MANAGED_SERVER.get("proc")
            if proc is not None and proc.poll() is None and _QWEN4_MANAGED_SERVER.get("key") == key:
                try:
                    with urllib.request.urlopen(health_url, timeout=2) as r:
                        if r.status == 200:
                            return api_url
                except Exception:
                    pass

            _stop_qwen4_managed_server()

            # Only free ComfyUI VRAM ONCE during initial server startup if free VRAM is below needed headroom
            need_gb = 3.8 if mmproj_on_cpu else 5.2
            try:
                if torch.cuda.is_available():
                    free_b, _ = torch.cuda.mem_get_info()
                    if free_b < need_gb * (1024 ** 3):
                        logging.info(
                            "MangaQwen4VLCaption: free VRAM %.2f GB < %.1f GB for resident server startup; clearing cache once...",
                            free_b / (1024 ** 3), need_gb,
                        )
                        self._free_comfy_vram()
            except Exception:
                pass

            cmd = [
                srv_path,
                "-m", model_path,
                "--mmproj", mmproj_path,
                "--no-warmup",
                "--jinja",
                "--image-min-tokens", str(int(image_min_tokens)),
                "-ot", "per_layer_token_embd=CPU",
                "-lm", "mmap",
                "-lzm", "on",
                "--fit", "off",
                "-ngl", "99",
                "-cmoe",
                "-c", "4096",
                "-np", "1",
                "-b", "2048",
                "-ub", "512",
                "-fa", "on",
                "-ctk", "q8_0",
                "-ctv", "q8_0",
                "-t", "8",
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", "2",
                "--host", "127.0.0.1",
                "--port", str(port),
            ]
            if mmproj_on_cpu:
                cmd.append("--no-mmproj-offload")

            log_path = os.path.join(tempfile.gettempdir(), "comfy_qwen4_resident.log")
            log_f = open(log_path, "w", encoding="utf-8", errors="replace")
            kwargs = {}
            if hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            logging.info("MangaQwen4VLCaption: starting resident low-VRAM server (%s, port=%d)...", run_mode, port)
            t0 = time.time()
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=log_f, **kwargs)
            _QWEN4_MANAGED_SERVER["proc"] = proc
            _QWEN4_MANAGED_SERVER["key"] = key
            _QWEN4_MANAGED_SERVER["log_file"] = log_f

            for _ in range(180):
                if proc.poll() is not None:
                    log_f.flush()
                    try:
                        with open(log_path, "r", encoding="utf-8", errors="replace") as rf:
                            tail = rf.read()[-800:]
                    except Exception:
                        tail = ""
                    _stop_qwen4_managed_server()
                    raise RuntimeError(f"MangaQwen4VLCaption resident server exited (code {proc.returncode}): {tail}")
                try:
                    with urllib.request.urlopen(health_url, timeout=2) as r:
                        if r.status == 200:
                            logging.info("MangaQwen4VLCaption: resident server ready in %.1fs (port %d).", time.time() - t0, port)
                            return api_url
                except Exception:
                    time.sleep(0.5)

            _stop_qwen4_managed_server()
            raise RuntimeError("MangaQwen4VLCaption: timed out waiting for resident server startup.")

    def _call_server_api(self, pil_img, server_url, system_prompt, user_prompt, max_new_tokens):
        import base64
        import io
        import json
        import urllib.request

        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": user_prompt.strip() or "Describe this image accurately in English."},
            ],
        })
        payload = json.dumps({
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": int(max_new_tokens),
        }).encode("utf-8")
        req = urllib.request.Request(
            server_url.strip(),
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        content = data["choices"][0]["message"].get("content", "")
        return _strip_qwen_thinking(content)

    def _run_mtmd_cli(self, pil_img, model_preset, deploy_dir, system_prompt, user_prompt,
                      max_new_tokens, image_min_tokens):
        import os
        import subprocess
        import tempfile

        cli_path, _, model_path, mmproj_path, ncmoe, moe_cache = self._resolve_paths(model_preset, deploy_dir)
        for label, path in [("llama-mtmd-cli.exe", cli_path), ("model GGUF", model_path), ("mmproj-BF16.gguf", mmproj_path)]:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"MangaQwen4VLCaption: missing {label} at {path}")

        _stop_qwen4_managed_server()
        self._free_comfy_vram()

        tmp_fd, tmp_img = tempfile.mkstemp(prefix="qwen4_vl_", suffix=".png")
        os.close(tmp_fd)
        try:
            pil_img.save(tmp_img, format="PNG")
            cmd = [
                cli_path,
                "-m", model_path,
                "--mmproj", mmproj_path,
                "--no-mmproj-offload",
                "--no-warmup",
                "--image-min-tokens", str(int(image_min_tokens)),
                "--jinja",
                "-ot", "per_layer_token_embd=CPU",
                "-lm", "mmap",
                "-lzm", "on",
                "--fit", "off",
                "-ngl", "99",
                "-ncmoe", ncmoe,
                "--moe-cache-mib", moe_cache,
                "--moe-cache-cpu-share", "0.95",
                "-c", "4096",
                "-b", "2048",
                "-ub", "512",
                "-fa", "on",
                "-ctk", "q8_0",
                "-ctv", "q8_0",
                "-t", "8",
                "--temp", "0.1",
                "-n", str(int(max_new_tokens)),
                "-sys", system_prompt.strip(),
                "--image", tmp_img,
                "-p", user_prompt.strip() or "Describe this image accurately in English.",
            ]
            kwargs = {}
            if hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            logging.info("MangaQwen4VLCaption: running CLI %s (ncmoe=%s, min_tokens=%d)...", model_preset, ncmoe, int(image_min_tokens))
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                **kwargs,
            )
            if res.returncode != 0:
                tail = (res.stderr or "")[-600:]
                raise RuntimeError(f"MangaQwen4VLCaption failed (exit {res.returncode}): {tail}")
            return _strip_qwen_thinking(res.stdout)
        finally:
            try:
                os.remove(tmp_img)
            except OSError:
                pass

    def caption(self, image, model_preset, run_mode, deploy_dir, system_prompt, user_prompt,
                max_new_tokens, image_min_tokens, max_image_size, use_cache, server_url):
        import hashlib
        import time
        from PIL import Image

        img_np = (image[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np, mode="RGB")
        pil_img.thumbnail((int(max_image_size), int(max_image_size)), Image.LANCZOS)

        sig = hashlib.sha1(
            pil_img.tobytes()
            + f"|{model_preset}|{system_prompt}|{user_prompt}|{max_new_tokens}|{image_min_tokens}|{max_image_size}".encode("utf-8")
        ).hexdigest()
        if use_cache and sig in _QWEN4_VL_CAPTION_CACHE:
            cached = _QWEN4_VL_CAPTION_CACHE[sig]
            logging.info("MangaQwen4VLCaption: cache hit (%d chars).", len(cached))
            return (cached,)

        t0 = time.time()
        if run_mode == self.MODE_EXTERNAL_API:
            text = self._call_server_api(pil_img, server_url, system_prompt, user_prompt, max_new_tokens)
        elif run_mode in (self.MODE_RESIDENT_FAST, self.MODE_RESIDENT_ULTRA):
            api_url = self._ensure_resident_server(model_preset, run_mode, deploy_dir, image_min_tokens)
            text = self._call_server_api(pil_img, api_url, system_prompt, user_prompt, max_new_tokens)
        else:
            text = self._run_mtmd_cli(
                pil_img, model_preset, deploy_dir, system_prompt, user_prompt,
                max_new_tokens, image_min_tokens,
            )

        if len(_QWEN4_VL_CAPTION_CACHE) > 256:
            _QWEN4_VL_CAPTION_CACHE.clear()
        _QWEN4_VL_CAPTION_CACHE[sig] = text
        logging.info("MangaQwen4VLCaption: done in %.1fs (%s) -> %s", time.time() - t0, run_mode, text[:260])
        return (text,)


_QWEN4_V13_ROUTER_CACHE = {}
_V13_ROUTER_CACHE_VERSION = "v13_fh2"


def _resolve_v13_cache_root(cache_dir="", source_file_path=""):
    import folder_paths
    c = (cache_dir or "").strip()
    if c:
        return c
    sf = (source_file_path or "").strip()
    if sf:
        parent = os.path.dirname(sf)
        if parent:
            return os.path.join(parent, ".v13_cache")
    return os.path.join(folder_paths.get_output_directory(), ".v13_cache")


def _panel_sha1_from_tensor(image):
    import hashlib
    arr = (image[0, :, :, :3].detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
    h, w = arr.shape[:2]
    # Fast deterministic content hash (dimensions + full RGB bytes)
    return hashlib.sha1(f"{w}x{h}|".encode("ascii") + arr.tobytes()).hexdigest()


def _flatten_str(val):
    if val is None:
        return ""
    if isinstance(val, list):
        return ", ".join(str(x).strip() for x in val if str(x).strip())
    return str(val).strip()


def _box_iou_norm(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 1e-6 else 0.0


class MangaQwen4GenderRouter(MangaQwen4VLCaption):
    """V13 1v1 Manga Panel & Face Gender Router using local Qwen4-35B-A3B.

    Classifies each panel into FEMALE_ONLY / MALE_ONLY / BOTH / NO_CHAR, extracts
    factual clothing state + separate female/male facial expressions, builds both
    Stage 1 (NoctQA/Qwen-2.1) clothing-faithful prompt and Stage 2/3 prompts
    (SDXL booru tags OR fluent Anima natural language), and pre-classifies YOLO
    face crops on BOTH panels while Qwen4 is hot in memory.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt_style": (["sdxl_booru", "anima_natural"], {"default": "sdxl_booru"}),
                "faceless_male_mode": ("BOOLEAN", {"default": True}),
                "model_preset": (
                    [cls.PRESET_SC117, cls.PRESET_ATOMIC],
                    {"default": cls.PRESET_SC117},
                ),
                "run_mode": (
                    [
                        cls.MODE_RESIDENT_FAST,
                        cls.MODE_RESIDENT_ULTRA,
                        cls.MODE_ON_DEMAND_CLI,
                        cls.MODE_EXTERNAL_API,
                    ],
                    {"default": cls.MODE_RESIDENT_FAST},
                ),
                "deploy_dir": (
                    "STRING",
                    {"default": r"PATH_TO_QWEN4_DEPLOY_DIR"},
                ),
                "female_prefix": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "1girl, solo, "
                            "masterpiece, best quality, absurdres, highres, very aesthetic, detailed eyes, "
                            "soft warm skin shading, shiny glossy skin, huge breasts, plumpy body"
                        ),
                    },
                ),
                "male_prefix": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "1boy, male focus, young man, masculine anime face, short dark hair, "
                            "masterpiece, best quality, absurdres, highres, very aesthetic, clean anime lineart, detailed shading"
                        ),
                    },
                ),
                "both_prefix": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "1boy, 1girl, couple, masterpiece, best quality, absurdres, highres, "
                            "very aesthetic, delicate colored lineart, soft warm painterly skin shading, glossy highlights, detailed eyes"
                        ),
                    },
                ),
                "no_char_prefix": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "no humans, masterpiece, best quality, absurdres, highres, very aesthetic, detailed background",
                    },
                ),
                "base_negative": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "earrings, safe_neg, bad quality, worst quality, worst detail, sketch, censor, "
                            "score_5, score_4, score_3_down, ugly, poorly drawn face, blurry, blurry face, "
                            "blurry eyes, poorly drawn eyes, patreon, artist name, borders, toolbars, hands, "
                            "english text, text, text bubble, monochrome, mosaic censorship, censored, greyscale, bar censor"
                        ),
                    },
                ),
                "female_denoise": ("FLOAT", {"default": 0.40, "min": 0.10, "max": 0.80, "step": 0.01}),
                "male_denoise": ("FLOAT", {"default": 0.34, "min": 0.10, "max": 0.80, "step": 0.01}),
                "both_denoise": ("FLOAT", {"default": 0.40, "min": 0.10, "max": 0.80, "step": 0.01}),
                "no_char_denoise": ("FLOAT", {"default": 0.34, "min": 0.10, "max": 0.80, "step": 0.01}),
                "face_model": ("STRING", {"default": "face_yolov8m.pt"}),
                "face_confidence": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.90, "step": 0.05}),
                "image_min_tokens": ("INT", {"default": 512, "min": 256, "max": 1536, "step": 128}),
                "max_image_size": ("INT", {"default": 896, "min": 512, "max": 1536, "step": 64}),
                "use_cache": ("BOOLEAN", {"default": True}),
                "server_url": ("STRING", {"default": "http://127.0.0.1:8080/v1/chat/completions"}),
            },
            "optional": {
                "cache_dir": ("STRING", {"default": ""}),
                "source_file_path": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = (
        "STRING", "STRING", "STRING", "STRING",
        "STRING", "STRING", "STRING",
        "FLOAT", "BOOLEAN", "STRING", "STRING",
    )
    RETURN_NAMES = (
        "panel_type", "stage1_prompt", "global_positive", "global_negative",
        "female_face_pos", "male_face_pos", "male_face_neg",
        "stage2_denoise", "use_female_lora", "face_gender_map", "debug_info",
    )
    FUNCTION = "route"
    CATEGORY = "image/manga"

    def _call_router_api(self, pil_img, server_url, system_prompt, user_prompt, max_new_tokens, json_mode=False):
        import base64
        import io
        import json
        import urllib.request

        buf = io.BytesIO()
        pil_img.convert("RGB").save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": user_prompt.strip()},
            ],
        })
        body = {
            "messages": messages,
            "temperature": 0.05,
            "top_p": 0.9,
            "max_tokens": int(max_new_tokens),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            server_url.strip(),
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = data["choices"][0]["message"]
        content = msg.get("content", "") or ""
        return _strip_qwen_thinking(content)

    def _run_qwen(self, pil_img, model_preset, run_mode, deploy_dir, image_min_tokens, server_url, sys_p, usr_p, max_tokens, json_mode=False):
        if run_mode == self.MODE_EXTERNAL_API:
            return self._call_router_api(pil_img, server_url, sys_p, usr_p, max_tokens, json_mode=json_mode)
        elif run_mode in (self.MODE_RESIDENT_FAST, self.MODE_RESIDENT_ULTRA):
            api_url = self._ensure_resident_server(model_preset, run_mode, deploy_dir, image_min_tokens)
            return self._call_router_api(pil_img, api_url, sys_p, usr_p, max_tokens, json_mode=json_mode)
        else:
            return self._run_mtmd_cli(pil_img, model_preset, deploy_dir, sys_p, usr_p, max_tokens, image_min_tokens)

    def route(
        self, image, prompt_style, faceless_male_mode, model_preset, run_mode, deploy_dir,
        female_prefix, male_prefix, both_prefix, no_char_prefix, base_negative,
        female_denoise, male_denoise, both_denoise, no_char_denoise,
        face_model, face_confidence, image_min_tokens, max_image_size, use_cache, server_url,
        cache_dir="", source_file_path="",
    ):
        import hashlib
        import json
        import re
        import time
        from PIL import Image

        img_np = (image[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        full_h, full_w = img_np.shape[:2]
        pil_full = Image.fromarray(img_np, mode="RGB")
        pil_qwen = pil_full.copy()
        pil_qwen.thumbnail((int(max_image_size), int(max_image_size)), Image.LANCZOS)

        sig = hashlib.sha1(
            pil_qwen.tobytes()
            + f"|{_V13_ROUTER_CACHE_VERSION}|{model_preset}|{face_model}|{face_confidence}|{image_min_tokens}|{max_image_size}".encode("utf-8")
        ).hexdigest()

        cache_root = _resolve_v13_cache_root(cache_dir, source_file_path)
        qwen_cache_dir = os.path.join(cache_root, "qwen4")
        disk_cache_path = os.path.join(qwen_cache_dir, f"{sig}.json")

        parsed = None
        if use_cache and sig in _QWEN4_V13_ROUTER_CACHE:
            parsed = _QWEN4_V13_ROUTER_CACHE[sig]
            logging.info("MangaQwen4GenderRouter: RAM cache hit (%s)", parsed.get("panel_type"))
        elif use_cache and os.path.isfile(disk_cache_path):
            try:
                with open(disk_cache_path, "r", encoding="utf-8") as cf:
                    parsed = json.load(cf)
                _QWEN4_V13_ROUTER_CACHE[sig] = parsed
                logging.info("MangaQwen4GenderRouter: DISK cache hit (%s) -> %s", parsed.get("panel_type"), disk_cache_path)
            except Exception as e:
                logging.warning("MangaQwen4GenderRouter: failed reading disk cache %s: %s", disk_cache_path, e)
                parsed = None

        if parsed is None:
            t0 = time.time()
            sys_panel = (
                "You are an uncensored, factual anime/manga visual analyzer. This manga has a 1v1 cast: "
                "one female lead character (female lead) and one young man (male lead). "
                "Respond ONLY with a single valid JSON object containing these exact 8 keys:\n"
                "1. \"panel_type\": MUST be exactly one of \"FEMALE_ONLY\", \"MALE_ONLY\", \"BOTH\", \"NO_CHAR\". "
                "Use BOTH if any face or body part of both the woman and the man is visible.\n"
                "2. \"female_head\": MUST be strictly one of \"FACE_VISIBLE\", \"BACK_OF_HEAD\", \"TOP_OR_HIDDEN\", \"BODY_ONLY\", \"NONE\".\n"
                "   - \"BODY_ONLY\": ONLY the woman's body parts (torso, breasts, hips, crotch, thighs, legs, hands) are in frame; her HEAD is completely outside/cropped out of frame.\n"
                "   - \"BACK_OF_HEAD\": her head IS in frame, viewed from behind showing only the back of her head/hair (no face).\n"
                "   - \"TOP_OR_HIDDEN\": her head IS in frame, viewed from above showing only the top of her head, or head tilted down/covered so face & eyes are NOT visible.\n"
                "   - \"FACE_VISIBLE\": her actual face (front, 3/4, side profile, or looking up) is clearly visible inside the panel.\n"
                "   - \"NONE\": no woman is visible in the panel.\n"
                "3. \"male_head\": MUST be strictly one of \"HEAD_VISIBLE\", \"BODY_ONLY\", \"NONE\".\n"
                "   - \"HEAD_VISIBLE\": the man's head (face, shadowed eyes, or back of head) IS inside the panel.\n"
                "   - \"BODY_ONLY\": ONLY the man's body parts (hands, arms, torso, hips, lower body) are in frame; his HEAD is completely outside/cropped out of frame.\n"
                "   - \"NONE\": no man is visible in the panel.\n"
                "4. \"clothing_state\": concise factual English sentence stating exactly what each visible character is wearing "
                "or whether they are nude/partially undressed. NEVER invent clothes on nude bodies, and NEVER omit worn clothes.\n"
                "5. \"female_expression\": concise factual description of ONLY the woman's eyes (wide open, half-lidded, or tightly closed — "
                "NEVER say closed eyes if her irises/pupils are visible!), gaze, brows, mouth, and blush "
                "(MUST be empty string \"\" unless female_head is FACE_VISIBLE!).\n"
                "6. \"male_expression\": concise factual description of ONLY the man's eyes (or shadowed/hidden eyes), brows, and mouth "
                "(MUST be empty string \"\" unless male_head is HEAD_VISIBLE!).\n"
                "7. \"booru_tags\": 8-16 comma-separated booru tags for pose, camera angle (include head_out_of_frame if heads are cropped out, "
                "from_behind/back_of_head if from behind), clothing/nudity, and background ONLY (no text/speech bubble tags).\n"
                "8. \"natural_scene\": 2-3 fluent, vivid natural English sentences describing the exact framing (explicitly state if heads are "
                "cropped out of frame or viewed from behind/above), pose, physical interaction, clothing or nudity, lighting, and background "
                "without mentioning speech bubbles, text, or borders."
            )
            raw = self._run_qwen(
                pil_qwen, model_preset, run_mode, deploy_dir, image_min_tokens, server_url,
                sys_panel, "Analyze this manga panel and output ONLY the JSON object.", 512, json_mode=True,
            )
            obj = {}
            m = re.search(r"\{.*\}", raw, flags=re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                except Exception:
                    obj = {}
            if not obj:
                logging.warning("MangaQwen4GenderRouter: JSON parse failed! raw=%r", raw[:300])

            ptype = _flatten_str(obj.get("panel_type", "")).upper()
            if ptype not in ("FEMALE_ONLY", "MALE_ONLY", "BOTH", "NO_CHAR"):
                ptype = "FEMALE_ONLY" if not obj else "BOTH"

            fhead = _flatten_str(obj.get("female_head", obj.get("female_view", ""))).upper()
            if ptype in ("MALE_ONLY", "NO_CHAR"):
                fhead = "NONE"
            elif fhead not in ("FACE_VISIBLE", "BACK_OF_HEAD", "TOP_OR_HIDDEN", "BODY_ONLY"):
                fhead = "FACE_VISIBLE"

            mhead = _flatten_str(obj.get("male_head", "")).upper()
            if ptype in ("FEMALE_ONLY", "NO_CHAR"):
                mhead = "NONE"
            elif mhead not in ("HEAD_VISIBLE", "BODY_ONLY"):
                mhead = "HEAD_VISIBLE"

            clothing_state = _flatten_str(obj.get("clothing_state", ""))
            fem_expr = _flatten_str(obj.get("female_expression", ""))
            male_expr = _flatten_str(obj.get("male_expression", ""))
            booru_tags = _flatten_str(obj.get("booru_tags", ""))
            natural_scene = _flatten_str(obj.get("natural_scene", ""))

            # Pre-detect faces via YOLO BEFORE finalizing self-consistency guards
            try:
                boxes = detect_faces(image, face_model, float(face_confidence))
            except Exception as e:
                logging.warning("MangaQwen4GenderRouter: face detection failed: %s", e)
                boxes = []

            # Self-consistency guards for female_head (catches body-only close-ups & back/top views even if Qwen4 slips)
            f_check_str = f"{fem_expr} {booru_tags} {natural_scene}".lower()
            if fhead == "FACE_VISIBLE" and ptype in ("FEMALE_ONLY", "BOTH"):
                if not fem_expr and len(boxes) == 0:
                    # Empty expression AND 0 YOLO faces -> face is definitely NOT visible!
                    if any(kw in f_check_str for kw in ("from_behind", "back_of_head", "viewed from behind", "back of her head")):
                        fhead = "BACK_OF_HEAD"
                    elif any(kw in f_check_str for kw in ("top of head", "top of her head", "hair", "head down")):
                        fhead = "TOP_OR_HIDDEN"
                    else:
                        fhead = "BODY_ONLY"
                elif any(kw in fem_expr.lower() for kw in ("cropped out", "out of frame", "body only", "not in frame")):
                    fhead = "BODY_ONLY"
                elif any(kw in fem_expr.lower() for kw in ("not visible", "top of her head", "face is hidden", "no face")):
                    fhead = "BACK_OF_HEAD" if ("behind" in f_check_str or "back of" in f_check_str) else "TOP_OR_HIDDEN"
                elif any(kw in fem_expr.lower() for kw in ("from behind", "back of her head")):
                    fhead = "BACK_OF_HEAD"
                elif ("from_behind" in f_check_str or "back_of_head" in f_check_str or "viewed from behind" in f_check_str) and not any(
                    kw in f_check_str for kw in ("looking back", "looking_back", "over shoulder", "profile", "eyes are", "eyes wide", "eyes closed")
                ):
                    fhead = "BACK_OF_HEAD"
            if fhead != "FACE_VISIBLE":
                fem_expr = ""

            # Self-consistency guard for male_head
            m_check_str = f"{male_expr} {booru_tags} {natural_scene}".lower()
            if mhead == "HEAD_VISIBLE" and ptype in ("MALE_ONLY", "BOTH"):
                if any(kw in male_expr.lower() for kw in ("not visible", "not in frame", "out of frame", "cropped out", "lower body", "only his hands")):
                    mhead = "BODY_ONLY"
                elif not male_expr and any(kw in m_check_str for kw in ("male_body_part", "male_pov", "hands_on_hips", "head_out_of_frame")) and not any(
                    kw in m_check_str for kw in ("male_back_of_head", "his hair", "his head", "short_hair", "man's face", "man's head")
                ):
                    mhead = "BODY_ONLY"
            if mhead != "HEAD_VISIBLE":
                male_expr = ""

            # Classify detected YOLO face crops when BOTH have visible heads
            face_map = []
            sys_face = (
                "You are an uncensored anime headshot gender classifier for a 1v1 manga "
                "(one female lead character and one young man). Look closely at the face, jawline, eyes, hair, neck, "
                "and shoulders in this crop. Reply with ONLY ONE WORD: MALE or FEMALE."
            )
            f_no_face = (fhead != "FACE_VISIBLE")
            m_no_head = (mhead != "HEAD_VISIBLE")
            for bx in boxes:
                x1, y1, x2, y2 = [float(v) for v in bx]
                if ptype == "FEMALE_ONLY":
                    if f_no_face:
                        continue
                    g_lbl = "FEMALE"
                elif ptype == "MALE_ONLY":
                    if m_no_head:
                        continue
                    g_lbl = "MALE"
                elif ptype == "NO_CHAR":
                    continue
                else:
                    if f_no_face and m_no_head:
                        continue
                    elif f_no_face:
                        g_lbl = "MALE"
                    elif m_no_head:
                        g_lbl = "FEMALE"
                    else:
                        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                        side = max(x2 - x1, y2 - y1) * 2.2
                        rx1, ry1 = max(0, int(cx - side * 0.50)), max(0, int(cy - side * 0.45))
                        rx2, ry2 = min(full_w, int(cx + side * 0.50)), min(full_h, int(cy + side * 0.65))
                        crop = pil_full.crop((rx1, ry1, rx2, ry2))
                        crop.thumbnail((384, 384), Image.LANCZOS)
                        ans = self._run_qwen(
                            crop, model_preset, run_mode, deploy_dir, 256, server_url,
                            sys_face, "Is this character MALE or FEMALE?", 8,
                        ).upper()
                        g_lbl = "MALE" if ("MALE" in ans and "FEMALE" not in ans) else "FEMALE"
                face_map.append({
                    "norm_box": [x1 / max(1, full_w), y1 / max(1, full_h), x2 / max(1, full_w), y2 / max(1, full_h)],
                    "gender": g_lbl,
                })

            parsed = {
                "panel_type": ptype,
                "female_head": fhead,
                "male_head": mhead,
                "clothing_state": clothing_state,
                "female_expression": fem_expr,
                "male_expression": male_expr,
                "booru_tags": booru_tags,
                "natural_scene": natural_scene,
                "face_map": face_map,
            }
            if len(_QWEN4_V13_ROUTER_CACHE) > 256:
                _QWEN4_V13_ROUTER_CACHE.clear()
            _QWEN4_V13_ROUTER_CACHE[sig] = parsed
            if use_cache:
                try:
                    os.makedirs(qwen_cache_dir, exist_ok=True)
                    tmp_p = disk_cache_path + ".tmp"
                    with open(tmp_p, "w", encoding="utf-8") as cf:
                        json.dump(parsed, cf, ensure_ascii=False, indent=2)
                    os.replace(tmp_p, disk_cache_path)
                except Exception as e:
                    logging.warning("MangaQwen4GenderRouter: failed writing disk cache %s: %s", disk_cache_path, e)
            logging.info(
                "MangaQwen4GenderRouter: done in %.1fs -> %s | FHead=%s MHead=%s (faces=%d) | cloth=%s",
                time.time() - t0, ptype, fhead, mhead, len(face_map), clothing_state[:100],
            )

        ptype = parsed["panel_type"]
        fhead = parsed.get("female_head", parsed.get("female_view", "FACE_VISIBLE"))
        mhead = parsed.get("male_head", "NONE" if ptype in ("FEMALE_ONLY", "NO_CHAR") else "HEAD_VISIBLE")
        f_back = (fhead == "BACK_OF_HEAD")
        f_top_hidden = (fhead == "TOP_OR_HIDDEN")
        f_body_only = (fhead == "BODY_ONLY")
        f_no_face = (fhead != "FACE_VISIBLE")
        m_body_only = (mhead == "BODY_ONLY")
        m_has_head = (mhead == "HEAD_VISIBLE")
        all_body_only = (
            (ptype == "FEMALE_ONLY" and f_body_only)
            or (ptype == "MALE_ONLY" and m_body_only)
            or (ptype == "BOTH" and f_body_only and m_body_only)
        )

        clothing_state = parsed["clothing_state"]
        fem_expr = parsed["female_expression"]
        male_expr = parsed["male_expression"]
        booru_tags = parsed["booru_tags"]
        natural_scene = parsed["natural_scene"]
        face_map_payload = {
            "skip_male": bool(faceless_male_mode or not m_has_head),
            "skip_female": bool(f_no_face),
            "faces": parsed["face_map"],
        }
        face_map_json = json.dumps(face_map_payload, ensure_ascii=False)

        # Helper to strip eye/face/hair tags from prefixes when face/head is NOT visible
        def _strip_head_tags(s, strip_hair=False):
            s = re.sub(r",?\s*\(?detailed eyes\)?", "", s, flags=re.I)
            s = re.sub(r",?\s*\(?black eyes\)?", "", s, flags=re.I)
            s = re.sub(r",?\s*EyesHD", "", s, flags=re.I)
            s = re.sub(r",?\s*with black eyes", "", s, flags=re.I)
            s = re.sub(r",?\s*masculine anime face", "", s, flags=re.I)
            s = re.sub(r",?\s*masculine jawline", "", s, flags=re.I)
            if strip_hair:
                s = re.sub(r",?\s*(?:short\s+)?(?:black|dark)\s+hair", "", s, flags=re.I)
                s = re.sub(r",?\s*black-haired", "", s, flags=re.I)
            return re.sub(r",\s*,+", ",", s).strip(" ,")

        # Stage 1 prompt: clothing-faithful & framing/view-faithful for NoctQA_V1 / Qwen-2.1-UC
        cloth_clause = f" Strictly match the exact clothing or nudity shown: {clothing_state}." if clothing_state else ""
        view_clauses = []
        if all_body_only:
            view_clauses.append(
                " CRITICAL: This is a body-part close-up where NO heads are inside the frame — strictly preserve the "
                "exact cropped body framing and NEVER draw, squeeze in, or hallucinate any head, face, hair, or eyes."
            )
        else:
            if f_body_only and ptype in ("FEMALE_ONLY", "BOTH"):
                view_clauses.append(
                    " CRITICAL: The woman's head is completely outside the frame (only her body parts are shown) — "
                    "NEVER draw or squeeze in a female head, face, or eyes."
                )
            elif f_back and ptype in ("FEMALE_ONLY", "BOTH"):
                view_clauses.append(
                    " CRITICAL: The woman is viewed strictly from behind — show ONLY the back of her head and black hair "
                    "facing away; NEVER turn her head around and NEVER draw a face, eyes, or nose on the back of her head."
                )
            elif f_top_hidden and ptype in ("FEMALE_ONLY", "BOTH"):
                view_clauses.append(
                    " CRITICAL: From this overhead/top-down or occluded angle, the woman's face and eyes are NOT visible "
                    "(showing only the top of her black-haired head, head tilted down, or hidden) — "
                    "strictly keep the exact camera angle and NEVER tilt her head up or draw a face or eyes."
                )

            if m_body_only and ptype in ("MALE_ONLY", "BOTH"):
                view_clauses.append(
                    " The man's head is completely outside the frame (only his body/hands are visible) — "
                    "do NOT draw or invent a male head."
                )
            elif faceless_male_mode and m_has_head and ptype == "MALE_ONLY":
                view_clauses.append(
                    " Keep the male character strictly faceless with his eyes hidden beneath dark bangs and heavy "
                    "upper-face shadow (classic faceless male protagonist — do NOT draw visible eyes on the man), "
                    "while keeping his exact clothes unchanged."
                )
            elif faceless_male_mode and m_has_head and ptype == "BOTH":
                if f_no_face:
                    view_clauses.append(
                        " Keep the male character faceless with eyes hidden by shadow/bangs, and keep both characters' exact clothes unchanged."
                    )
                else:
                    view_clauses.append(
                        " Keep ONLY the male character faceless with his eyes hidden beneath dark bangs and shadow "
                        "(do NOT draw visible eyes on the man), while keeping the woman's eyes completely clear, unobstructed, "
                        "and expressive, and keeping both characters' exact clothes unchanged."
                    )

        view_clause = "".join(view_clauses)
        any_visible_face = (fhead == "FACE_VISIBLE") or (m_has_head and not faceless_male_mode)
        expr_s1 = ", and vivid original facial expressions" if any_visible_face else ""
        stage1_prompt = (
            "A high-detail full-color anime illustration redrawing this manga panel with clean natural white-balanced lighting "
            f"(no sepia or yellow tint), accurate human anatomy, soft painterly shading{expr_s1}. "
            "Strictly preserve the exact pose, limb positions, body proportions, gender of each character, hairstyle, background, "
            f"and composition.{cloth_clause}{view_clause}"
        )

        anti_female_neg = (
            "1girl, girl, woman, female, milf, breasts, cleavage, lipstick, makeup, "
            "long eyelashes, feminine face, feminine body, blushing heavily"
        )
        faceless_male_neg = ", visible eyes, detailed eyes, shiny eyes, blue eyes, pupils" if (faceless_male_mode and m_has_head) else ""
        if all_body_only:
            no_face_neg = ", head, face, eyes, nose, mouth, hair, portrait, looking at viewer"
        elif f_body_only:
            no_face_neg = ", female head, woman's face, eyes, looking at viewer, portrait"
        elif f_no_face:
            no_face_neg = ", facing viewer, looking back, looking at viewer, visible face, eyes, nose, mouth, front view of face"
        else:
            no_face_neg = ""
        male_body_neg = ", head, face, eyes, nose, mouth, portrait" if m_body_only else ""

        male_neg_full = f"{base_negative.strip()}, {anti_female_neg}{faceless_male_neg}{male_body_neg}"
        female_neg_full = f"{base_negative.strip()}, crying, tears{no_face_neg}"

        eff_female_prefix = _strip_head_tags(female_prefix, strip_hair=f_body_only) if f_no_face else female_prefix.strip()
        eff_male_prefix = _strip_head_tags(male_prefix, strip_hair=True) if m_body_only else male_prefix.strip()
        eff_both_prefix = _strip_head_tags(both_prefix, strip_hair=all_body_only) if (f_no_face or all_body_only) else both_prefix.strip()

        if prompt_style == "anima_natural":
            if all_body_only:
                framing_nat = " Tight body-part close-up with all heads completely cropped out of frame; do not draw any head, face, or eyes."
            elif f_body_only:
                framing_nat = " The woman's head is completely cropped out of frame, showing only her body."
            elif f_back:
                framing_nat = " The woman is viewed strictly from behind, showing only the back of her black-haired head facing away with no visible face or eyes."
            elif f_top_hidden:
                framing_nat = " From this overhead or occluded angle, the woman's face and eyes are not visible, showing only the top of her black-haired head without turning toward the camera."
            else:
                framing_nat = ""

            if m_body_only:
                male_nat = " The man's head is completely out of frame, showing only his body or hands."
            elif faceless_male_mode and m_has_head:
                if ptype == "BOTH" and not f_no_face:
                    male_nat = " Only the young man has his eyes hidden under bangs and shadow, while the woman's eyes remain completely clear and unobstructed."
                else:
                    male_nat = " The young man remains faceless with his eyes hidden under dark bangs and upper-face shadow, wearing his exact same clothes."
            else:
                male_nat = ""

            if ptype == "FEMALE_ONLY":
                expr_s = framing_nat if f_no_face else (f" Her facial expression clearly shows {fem_expr}." if fem_expr else "")
                global_pos = f"{eff_female_prefix} {natural_scene}{expr_s}".strip()
                global_neg = female_neg_full
                s2_dn = float(female_denoise)
                use_f_lora = True
            elif ptype == "MALE_ONLY":
                expr_s = "" if (faceless_male_mode or m_body_only) else (f" His facial expression clearly shows {male_expr}." if male_expr else "")
                global_pos = f"{eff_male_prefix} {natural_scene}{male_nat}{expr_s}".strip()
                global_neg = male_neg_full
                s2_dn = float(male_denoise)
                use_f_lora = False
            elif ptype == "BOTH":
                extra_nat = framing_nat if all_body_only else f"{framing_nat}{male_nat}"
                global_pos = f"{eff_both_prefix} {natural_scene}{extra_nat}".strip()
                global_neg = f"{base_negative.strip()}{no_face_neg}"
                s2_dn = float(both_denoise)
                use_f_lora = False
            else:
                global_pos = f"{no_char_prefix.strip()} {natural_scene}".strip()
                global_neg = f"{base_negative.strip()}, 1girl, 1boy, person, face, woman, man"
                s2_dn = float(no_char_denoise)
                use_f_lora = False

            f_expr_clause = f" Her facial expression clearly shows {fem_expr}." if fem_expr else ""
            m_expr_clause = f" His facial expression clearly shows {male_expr}." if male_expr else ""
            female_face_pos = (
                f"{female_prefix.strip()} Close-up anime portrait of the female lead character.{f_expr_clause}"
            )
            male_face_pos = (
                f"{male_prefix.strip()} Close-up anime portrait of the young man with short dark hair and masculine jawline.{m_expr_clause}"
            )
        else:
            faceless_tags = "faceless male, shaded face, hair over eyes, eyes hidden by shadow" if (faceless_male_mode and m_has_head) else ""
            if all_body_only:
                view_tags = "head out of frame, headless, cropped body focus, no face"
            elif f_body_only:
                view_tags = "head out of frame, body focus, no visible face"
            elif f_back:
                view_tags = "from behind, back of head, facing away, hair from behind, no visible face"
            elif f_top_hidden:
                view_tags = "no visible face, hidden face, top of head, head down"
            else:
                view_tags = ""

            if ptype == "FEMALE_ONLY":
                parts = [eff_female_prefix, view_tags, booru_tags, "" if f_no_face else fem_expr]
                global_pos = ", ".join(p for p in parts if p)
                global_neg = female_neg_full
                s2_dn = float(female_denoise)
                use_f_lora = True
            elif ptype == "MALE_ONLY":
                m_view = "head out of frame, headless, body focus" if m_body_only else faceless_tags
                parts = [eff_male_prefix, m_view, booru_tags, "" if (faceless_male_mode or m_body_only) else male_expr]
                global_pos = ", ".join(p for p in parts if p)
                global_neg = male_neg_full
                s2_dn = float(male_denoise)
                use_f_lora = False
            elif ptype == "BOTH":
                parts = [eff_both_prefix, view_tags, booru_tags]
                global_pos = ", ".join(p for p in parts if p)
                global_neg = f"{base_negative.strip()}{no_face_neg}"
                s2_dn = float(both_denoise)
                use_f_lora = False
            else:
                parts = [no_char_prefix.strip(), booru_tags]
                global_pos = ", ".join(p for p in parts if p)
                global_neg = f"{base_negative.strip()}, 1girl, 1boy, person, face, woman, man"
                s2_dn = float(no_char_denoise)
                use_f_lora = False

            female_face_pos = ", ".join(p for p in [female_prefix.strip(), fem_expr] if p)
            male_face_pos = ", ".join(p for p in [male_prefix.strip(), male_expr] if p)

        f_cnt = sum(1 for x in parsed["face_map"] if x["gender"] == "FEMALE")
        m_cnt = sum(1 for x in parsed["face_map"] if x["gender"] == "MALE")
        debug_info = (
            f"[{ptype} | F={fhead} | M={mhead}] LoRA_F={use_f_lora} | dn={s2_dn:.2f} | FacelessM={faceless_male_mode} | Faces(F={f_cnt}, M={m_cnt})\n"
            f"Cloth: {clothing_state}\n"
            f"F_Expr: {fem_expr}\n"
            f"M_Expr: {male_expr}\n"
            f"Global: {global_pos[:260]}"
        )
        return (
            ptype, stage1_prompt, global_pos, global_neg,
            female_face_pos, male_face_pos, male_neg_full,
            s2_dn, use_f_lora, face_map_json, debug_info,
        )


class MangaUnloadQwen4Server:
    """Stops the resident Qwen4-35B llama-server after Pass 1 finishes so Stage 1 gets full VRAM."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "unload_qwen4": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "run"
    CATEGORY = "image/manga"

    def run(self, text, unload_qwen4):
        if unload_qwen4:
            _stop_qwen4_managed_server()
        return (text,)


class MangaRouteModelClip:
    """Switches between Female-LoRA branch and Neutral/Male branch based on router boolean."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "use_female_branch": ("BOOLEAN", {"forceInput": True}),
                "female_model": ("MODEL",),
                "female_clip": ("CLIP",),
                "neutral_model": ("MODEL",),
                "neutral_clip": ("CLIP",),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "switch"
    CATEGORY = "image/manga"

    def switch(self, use_female_branch, female_model, female_clip, neutral_model, neutral_clip):
        if use_female_branch:
            return (female_model, female_clip)
        return (neutral_model, neutral_clip)


class MangaSplitFaceSEGSByGender:
    """Splits face SEGS into (female_segs, male_segs) in <1ms using Pass 1 Qwen4 face_gender_map."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segs": ("SEGS",),
                "panel_type": ("STRING", {"forceInput": True}),
                "face_gender_map": ("STRING", {"forceInput": True}),
            }
        }

    RETURN_TYPES = ("SEGS", "SEGS")
    RETURN_NAMES = ("female_segs", "male_segs")
    FUNCTION = "split"
    CATEGORY = "image/manga"

    def split(self, segs, panel_type, face_gender_map):
        import json

        shape, items = segs
        empty = (shape, [])
        ptype = str(panel_type).strip().upper()

        skip_male = False
        skip_female = False
        fmap = []
        try:
            raw_obj = json.loads(face_gender_map) if face_gender_map else []
            if isinstance(raw_obj, dict):
                skip_male = bool(raw_obj.get("skip_male", False))
                skip_female = bool(raw_obj.get("skip_female", False))
                fmap = raw_obj.get("faces", []) or []
            elif isinstance(raw_obj, list):
                fmap = raw_obj
        except Exception:
            fmap = []

        if not items or ptype == "NO_CHAR":
            return (empty, empty)
        if ptype == "FEMALE_ONLY":
            return (empty if skip_female else segs, empty)
        if ptype == "MALE_ONLY":
            return (empty, empty if skip_male else segs)

        h, w = max(1, int(shape[0])), max(1, int(shape[1]))
        fem_items, male_items = [], []
        for seg in items:
            x1, y1, x2, y2 = [float(v) for v in seg.bbox]
            nb = (x1 / w, y1 / h, x2 / w, y2 / h)
            best_g, best_score = "FEMALE", -1e9
            for entry in fmap:
                eb = entry.get("norm_box")
                if not eb or len(eb) != 4:
                    continue
                sc = _box_iou_norm(nb, eb)
                if sc <= 0.0:
                    cx1, cy1 = (nb[0] + nb[2]) * 0.5, (nb[1] + nb[3]) * 0.5
                    cx2, cy2 = (eb[0] + eb[2]) * 0.5, (eb[1] + eb[3]) * 0.5
                    sc = -((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)
                if sc > best_score:
                    best_score = sc
                    best_g = str(entry.get("gender", "FEMALE")).upper()
            if best_g == "MALE":
                if not skip_male:
                    male_items.append(seg)
            else:
                if not skip_female:
                    fem_items.append(seg)

        return ((shape, fem_items), (shape, male_items))


class MangaStage1QwenSelector:
    """Clean 2-option dropdown to switch Stage 1 between NoctQA_V1 (default) and Qwen-2.1-UC,
    automatically outputting the matched ColorMatch strength and stage1_name for disk caching.
    """

    NOCT_MODEL = "NoctQA_V1_int8_convrot.safetensors"
    UC_MODEL = "qwen-image-2.1-UC-fp8.safetensors"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stage1_model": ([cls.NOCT_MODEL, cls.UC_MODEL], {"default": cls.NOCT_MODEL}),
                "weight_dtype": (["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"], {"default": "default"}),
                "noct_colormatch_strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "uc_colormatch_strength": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MODEL", "FLOAT", "STRING")
    RETURN_NAMES = ("model", "colormatch_strength", "stage1_name")
    FUNCTION = "load"
    CATEGORY = "image/manga"

    def load(self, stage1_model, weight_dtype, noct_colormatch_strength, uc_colormatch_strength):
        import nodes as comfy_nodes

        loader = comfy_nodes.NODE_CLASS_MAPPINGS["UNETLoader"]()
        (model,) = loader.load_unet(unet_name=stage1_model, weight_dtype=weight_dtype)
        cm = float(noct_colormatch_strength) if stage1_model == self.NOCT_MODEL else float(uc_colormatch_strength)
        return (model, cm, stage1_model)


def _stage1_slug(name):
    s = (name or "noctqa").lower()
    if "noct" in s:
        return "noctqa"
    if "uc" in s:
        return "qwen21uc"
    return "".join(c if c.isalnum() else "_" for c in os.path.splitext(s)[0])[:24]


class MangaSaveStage1Cache:
    """Saves Stage 1 (NoctQA_V1 / Qwen-2.1-UC) redrawn panel PNG into <manga_dir>/.v13_cache/stage1/."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "orig_panel": ("IMAGE",),
                "stage1_image": ("IMAGE",),
                "stage1_name": ("STRING", {"default": "NoctQA_V1_int8_convrot.safetensors"}),
            },
            "optional": {
                "cache_dir": ("STRING", {"default": ""}),
                "source_file_path": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("stage1_image", "cache_path")
    FUNCTION = "save_cache"
    CATEGORY = "image/manga"

    def save_cache(self, orig_panel, stage1_image, stage1_name, cache_dir="", source_file_path=""):
        from PIL import Image

        sha = _panel_sha1_from_tensor(orig_panel)
        slug = _stage1_slug(stage1_name)
        s1_dir = os.path.join(_resolve_v13_cache_root(cache_dir, source_file_path), "stage1")
        os.makedirs(s1_dir, exist_ok=True)
        out_path = os.path.join(s1_dir, f"{slug}_{sha}.png")
        arr = (stage1_image[0, :, :, :3].detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
        tmp_p = out_path + ".tmp.png"
        Image.fromarray(arr, mode="RGB").save(tmp_p, format="PNG")
        os.replace(tmp_p, out_path)
        logging.info("MangaSaveStage1Cache: saved %s (%dx%d)", out_path, arr.shape[1], arr.shape[0])
        return (stage1_image, out_path)


class MangaLoadStage1Cache:
    """Loads pre-rendered Stage 1 PNG from <manga_dir>/.v13_cache/stage1/ in <20ms with ZERO NoctQA/Qwen VRAM."""

    NOCT_MODEL = "NoctQA_V1_int8_convrot.safetensors"
    UC_MODEL = "qwen-image-2.1-UC-fp8.safetensors"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "orig_panel": ("IMAGE",),
                "stage1_model": ([cls.NOCT_MODEL, cls.UC_MODEL], {"default": cls.NOCT_MODEL}),
                "noct_colormatch_strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "uc_colormatch_strength": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "cache_dir": ("STRING", {"default": ""}),
                "source_file_path": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("stage1_image", "colormatch_strength")
    FUNCTION = "load_cache"
    CATEGORY = "image/manga"

    def load_cache(self, orig_panel, stage1_model, noct_colormatch_strength, uc_colormatch_strength, cache_dir="", source_file_path=""):
        from PIL import Image

        sha = _panel_sha1_from_tensor(orig_panel)
        slug = _stage1_slug(stage1_model)
        s1_dir = os.path.join(_resolve_v13_cache_root(cache_dir, source_file_path), "stage1")
        path = os.path.join(s1_dir, f"{slug}_{sha}.png")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Stage 1 快取檔不存在：{path}\n"
                f"請先執行 Phase 2 (manga_auto_workflow_v13_batch_2_stage1.json) 產生 {stage1_model} 的底圖快取！"
            )
        im = Image.open(path).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr)[None]
        cm = float(noct_colormatch_strength) if stage1_model == self.NOCT_MODEL else float(uc_colormatch_strength)
        logging.info("MangaLoadStage1Cache: HIT %s (%dx%d)", path, im.width, im.height)
        return (tensor, cm)


class MangaSaveImagePath:
    """Saves image(s) directly to any normal Windows absolute directory path (e.g. D:\\manga\\out)
    while also showing a live preview inside ComfyUI."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "output_dir": (
                    "STRING",
                    {"default": r"PATH_TO_OUTPUT_DIR"},
                ),
                "filename_prefix": ("STRING", {"default": "v13_page"}),
                "format": (["png", "webp", "jpg"], {"default": "png"}),
                "quality": ("INT", {"default": 95, "min": 60, "max": 100, "step": 1}),
                "overwrite": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "source_filename": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "image/manga"

    def save(self, images, output_dir, filename_prefix, format, quality, overwrite, source_filename=""):
        import time
        import folder_paths
        from PIL import Image

        out_dir = (output_dir or "").strip() or folder_paths.get_output_directory()
        os.makedirs(out_dir, exist_ok=True)
        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)

        ext = format.lower()
        pil_fmt = {"png": "PNG", "webp": "WEBP", "jpg": "JPEG"}[ext]
        src_stem = os.path.splitext(os.path.basename((source_filename or "").strip()))[0]
        base_stem = src_stem if src_stem else ((filename_prefix or "v13_page").strip() or "v13_page")

        ui_images = []
        last_saved = ""
        n_batch = int(images.shape[0])
        for i in range(n_batch):
            arr = (images[i, :, :, :3].detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
            pil = Image.fromarray(arr, mode="RGB")

            if src_stem and n_batch == 1 and overwrite:
                out_path = os.path.join(out_dir, f"{base_stem}.{ext}")
            elif src_stem and n_batch == 1 and not os.path.exists(os.path.join(out_dir, f"{base_stem}.{ext}")):
                out_path = os.path.join(out_dir, f"{base_stem}.{ext}")
            else:
                idx = 1
                while True:
                    cand = os.path.join(out_dir, f"{base_stem}_{idx:04d}.{ext}")
                    if overwrite and i == 0 and idx == 1:
                        out_path = cand
                        break
                    if not os.path.exists(cand):
                        out_path = cand
                        break
                    idx += 1

            save_kwargs = {}
            if pil_fmt in ("WEBP", "JPEG"):
                save_kwargs["quality"] = int(quality)
            pil.save(out_path, format=pil_fmt, **save_kwargs)
            last_saved = out_path
            logging.info("MangaSaveImagePath: saved -> %s", out_path)

            # Save temp preview so ComfyUI displays the image right on the node
            prev_name = f"v13_prev_{int(time.time() * 1000)}_{i}.png"
            pil.save(os.path.join(temp_dir, prev_name), format="PNG")
            ui_images.append({"filename": prev_name, "subfolder": "", "type": "temp"})

        return {"ui": {"images": ui_images}, "result": (last_saved,)}


class MangaBatchPhaseDone:
    """Lightweight output sink for Phase 1 (Qwen4 cache) and Phase 2 (Stage 1 cache) batch runs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "status_text": ("STRING", {"forceInput": True}),
                "phase_label": ("STRING", {"default": "Phase Done"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "finish"
    OUTPUT_NODE = True
    CATEGORY = "image/manga"

    def finish(self, status_text, phase_label):
        msg = f"[{phase_label}] {status_text}"
        logging.info("MangaBatchPhaseDone: %s", msg[:240])
        return {"ui": {"text": [msg]}}


NODE_CLASS_MAPPINGS = {
    "MangaTextProtection": MangaTextProtection,
    "MangaDialogueTextProtection": MangaDialogueTextProtection,
    "MangaTextLayerClean": MangaTextLayerClean,
    "MangaPanelSplit": MangaPanelSplit,
    "MangaGuardLabel": MangaGuardLabel,
    "MangaRequireTarget": MangaRequireTarget,
    "MangaDeferredTagger": MangaDeferredTagger,
    "MangaDeferredScale": MangaDeferredScale,
    "MangaDedupeSEGS": MangaDedupeSEGS,
    "MangaLowConfidenceGuard": MangaLowConfidenceGuard,
    "MangaManualSupplement": MangaManualSupplement,
    "MangaPanelCharacterDetector": MangaPanelCharacterDetector,
    "MangaVLMTargetGrounding": MangaVLMTargetGrounding,
    "MangaUncensoredVLCaption": MangaUncensoredVLCaption,
    "MangaQwen4VLCaption": MangaQwen4VLCaption,
    "MangaDepthAnythingV2": MangaDepthAnythingV2,
    "MangaQwen4GenderRouter": MangaQwen4GenderRouter,
    "MangaUnloadQwen4Server": MangaUnloadQwen4Server,
    "MangaRouteModelClip": MangaRouteModelClip,
    "MangaSplitFaceSEGSByGender": MangaSplitFaceSEGSByGender,
    "MangaStage1QwenSelector": MangaStage1QwenSelector,
    "MangaSaveStage1Cache": MangaSaveStage1Cache,
    "MangaLoadStage1Cache": MangaLoadStage1Cache,
    "MangaSaveImagePath": MangaSaveImagePath,
    "MangaBatchPhaseDone": MangaBatchPhaseDone,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MangaTextProtection": "Manga Text Protection",
    "MangaDialogueTextProtection": "Manga Dialogue Text Protection",
    "MangaTextLayerClean": "Manga Text Layer Clean & Stroke Mask (V11)",
    "MangaPanelSplit": "Manga Panel Split (V12 Whole-Panel)",
    "MangaGuardLabel": "Manga Fragment Guard",
    "MangaRequireTarget": "Manga Require Target",
    "MangaDeferredTagger": "Manga Deferred Tagger",
    "MangaDeferredScale": "Manga Deferred Scale",
    "MangaDedupeSEGS": "Manga Dedupe Detections",
    "MangaLowConfidenceGuard": "Manga Low-Confidence Face Guard",
    "MangaManualSupplement": "Manga Manual Mask Supplement",
    "MangaPanelCharacterDetector": "Manga Panel Character Detector (V9)",
    "MangaVLMTargetGrounding": "Manga VLM Target Grounding (V9)",
    "MangaUncensoredVLCaption": "Manga Uncensored VL Caption (Qwen3-VL-NSFW)",
    "MangaQwen4VLCaption": "Manga Qwen4-35B-A3B VL Caption (llama.cpp)",
    "MangaDepthAnythingV2": "Manga Depth Anything V2 (Anima LLLite Depth)",
    "MangaQwen4GenderRouter": "Manga Qwen4-35B 1v1 Gender & Prompt Router (V13)",
    "MangaUnloadQwen4Server": "Manga Unload Qwen4 Server (V13 VRAM Free)",
    "MangaRouteModelClip": "Manga Conditional Model & CLIP Switch (V13)",
    "MangaSplitFaceSEGSByGender": "Manga Split Face SEGS by 1v1 Gender (V13)",
    "MangaStage1QwenSelector": "Manga Stage 1 Qwen Selector (NoctQA / UC)",
    "MangaSaveStage1Cache": "Manga Save Stage 1 Disk Cache (V13 Phase 2)",
    "MangaLoadStage1Cache": "Manga Load Stage 1 Disk Cache (V13 Phase 3)",
    "MangaSaveImagePath": "Manga Save Image (Normal Windows Path)",
    "MangaBatchPhaseDone": "Manga Batch Phase Cache Sink (V13)",
}
