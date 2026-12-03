import inspect
import json
import logging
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
    """Run comic-text-detector.onnx and return full-resolution [0, 1] pixel-level text stroke probability map."""
    h, w = rgb.shape[:2]
    scale = min(1024.0 / h, 1024.0 / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((1024, 1024, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    inp = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    sess = _get_ort_session(_CTD_SESSIONS, ctd_path)
    outputs = sess.run(None, {sess.get_inputs()[0].name: inp})
    # Output index 1 is 'seg' [1, 1, 1024, 1024]
    seg = outputs[1][0, 0, :nh, :nw]
    seg_full = cv2.resize(seg, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(seg_full, 0.0, 1.0).astype(np.float32)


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
}
