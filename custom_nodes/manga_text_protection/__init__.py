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


NODE_CLASS_MAPPINGS = {
    "MangaTextProtection": MangaTextProtection,
    "MangaDialogueTextProtection": MangaDialogueTextProtection,
    "MangaGuardLabel": MangaGuardLabel,
    "MangaRequireTarget": MangaRequireTarget,
    "MangaDeferredTagger": MangaDeferredTagger,
    "MangaDeferredScale": MangaDeferredScale,
    "MangaDedupeSEGS": MangaDedupeSEGS,
    "MangaLowConfidenceGuard": MangaLowConfidenceGuard,
    "MangaManualSupplement": MangaManualSupplement,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MangaTextProtection": "Manga Text Protection",
    "MangaDialogueTextProtection": "Manga Dialogue Text Protection",
    "MangaGuardLabel": "Manga Fragment Guard",
    "MangaRequireTarget": "Manga Require Target",
    "MangaDeferredTagger": "Manga Deferred Tagger",
    "MangaDeferredScale": "Manga Deferred Scale",
    "MangaDedupeSEGS": "Manga Dedupe Detections",
    "MangaLowConfidenceGuard": "Manga Low-Confidence Face Guard",
    "MangaManualSupplement": "Manga Manual Mask Supplement",
}
