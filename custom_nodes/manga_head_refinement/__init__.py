import logging

import numpy as np
import torch
from segment_anything import SamPredictor


class MangaRefineTargetHeads:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "targets": ("SEGS",),
                "other_characters": ("SEGS",),
                "image": ("IMAGE",),
                "face_detector": ("BBOX_DETECTOR",),
                "sam_model": ("SAM_MODEL",),
                "face_confidence": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 1.0, "step": 0.01}),
                "sam_min_score": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("SEGS", "MASK")
    RETURN_NAMES = ("targets", "head_regions")
    FUNCTION = "refine"
    CATEGORY = "image/manga"

    def refine(self, targets, other_characters, image, face_detector, sam_model, face_confidence, sam_min_score):
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
            raise ValueError("Manga head refinement requires one RGB image.")
        height, width = image.shape[1:3]
        if tuple(targets[0]) != (height, width) or tuple(other_characters[0]) != (height, width):
            raise ValueError("Character masks must match the page dimensions.")
        if not hasattr(sam_model, "sam_wrapper") or not hasattr(sam_model.sam_wrapper, "model"):
            raise ValueError("Connect an Impact Pack SAMLoader using a SAM 1 model.")

        def page_mask(seg):
            x1, y1, x2, y2 = map(int, seg.crop_region)
            mask = seg.cropped_mask
            if isinstance(mask, torch.Tensor):
                mask = mask.detach().cpu().numpy()
            mask = np.asarray(mask, dtype=np.float32).squeeze()
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height) or mask.shape != (y2 - y1, x2 - x1):
                raise ValueError("Invalid character crop or mask dimensions.")
            full = np.zeros((height, width), dtype=np.float32)
            full[y1:y2, x1:x2] = mask
            return full

        target_masks = [page_mask(seg) for seg in targets[1]]
        other_masks = [page_mask(seg) for seg in other_characters[1]]
        result_masks = [mask.copy() for mask in target_masks]
        refined = np.zeros((height, width), dtype=np.float32)
        faces = face_detector.detect(image, face_confidence, 0, 1.0, 10)[1]
        wrapper = sam_model.sam_wrapper
        prepared = False
        predictor = None

        try:
            for face in faces:
                x1, y1, x2, y2 = [int(round(v)) for v in face.bbox]
                x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
                if x2 <= x1 or y2 <= y1 or not target_masks:
                    continue
                scores = [
                    float((mask[y1:y2, x1:x2] > 0.5).mean()) if seg.label.strip().upper() == "YES" else 0.0
                    for seg, mask in zip(targets[1], target_masks)
                ]
                best = int(np.argmax(scores))
                other_score = max((float((m[y1:y2, x1:x2] > 0.5).mean()) for m in other_masks), default=0.0)
                if scores[best] < 0.35 or other_score >= scores[best] * 0.75:
                    logging.info("Manga head refinement: skipped ambiguous face %s", face.bbox)
                    continue
                if predictor is None:
                    wrapper.prepare_device()
                    prepared = True
                    predictor = SamPredictor(wrapper.model)
                    rgb = (image[0, :, :, :3].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
                    predictor.set_image(rgb, "RGB")

                fw, fh = x2 - x1, y2 - y1
                bounds = np.array([max(0, x1 - 0.25 * fw), max(0, y1 - 0.55 * fh),
                                   min(width, x2 + 0.25 * fw), min(height, y2 + 0.4 * fh)])
                point = np.array([[(x1 + x2) / 2, y1 + 0.15 * fh]])
                masks, quality, _ = predictor.predict(point_coords=point, point_labels=np.array([1]),
                                                       box=bounds, multimask_output=True)
                index = int(np.argmax(quality))
                if float(quality[index]) < sam_min_score:
                    logging.info("Manga head refinement: skipped low-quality SAM mask %.3f", quality[index])
                    continue
                head = masks[index].copy()
                bx1, by1, bx2, by2 = bounds.astype(int)
                head[:by1] = False
                head[by2:] = False
                head[:, :bx1] = False
                head[:, bx2:] = False
                if not np.any(head & (target_masks[best] > 0.5)):
                    logging.info("Manga head refinement: skipped mask without target overlap")
                    continue
                result_masks[best] = np.maximum(result_masks[best], head.astype(np.float32))
                refined[by1:by2, bx1:bx2] = 1.0
        finally:
            if prepared:
                wrapper.release_device()

        result = []
        for seg, before, after in zip(targets[1], target_masks, result_masks):
            if np.array_equal(before, after):
                result.append(seg)
                continue
            ys, xs = np.nonzero(after > 0.5)
            ox1, oy1, ox2, oy2 = map(int, seg.crop_region)
            x1, y1 = min(ox1, int(xs.min())), min(oy1, int(ys.min()))
            x2, y2 = max(ox2, int(xs.max()) + 1), max(oy2, int(ys.max()) + 1)
            bbox = [min(int(seg.bbox[0]), int(xs.min())), min(int(seg.bbox[1]), int(ys.min())),
                    max(int(seg.bbox[2]), int(xs.max()) + 1), max(int(seg.bbox[3]), int(ys.max()) + 1)]
            result.append(seg._replace(cropped_image=image[:, y1:y2, x1:x2, :],
                                       cropped_mask=after[y1:y2, x1:x2],
                                       crop_region=[x1, y1, x2, y2], bbox=bbox))
        logging.info("Manga head refinement: refined %d of %d target crops",
                     sum(not np.array_equal(a, b) for a, b in zip(target_masks, result_masks)), len(target_masks))
        return (targets[0], result), torch.from_numpy(refined[None])


NODE_CLASS_MAPPINGS = {"MangaRefineTargetHeads": MangaRefineTargetHeads}
NODE_DISPLAY_NAME_MAPPINGS = {"MangaRefineTargetHeads": "Manga Refine Target Heads"}
