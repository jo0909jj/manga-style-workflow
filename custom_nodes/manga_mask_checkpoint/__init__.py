import logging
import os

import cv2
import numpy as np
import torch
from PIL import Image

import folder_paths
from comfy_execution.graph_utils import ExecutionBlocker

MODE_PAUSE = "1 - pause after detection"
MODE_EDITED = "2 - generate with edited mask"


def _page_mask(mask, height, width):
    mask = mask.reshape((-1,) + tuple(mask.shape[-2:]))[:1].float()
    if tuple(mask.shape[-2:]) != (height, width):
        mask = torch.nn.functional.interpolate(mask[:, None], size=(height, width), mode="nearest")[:, 0]
    return mask[0].cpu().numpy()


def _seg_page_mask(seg, height, width):
    x1, y1, x2, y2 = [int(v) for v in seg.crop_region]
    mask = seg.cropped_mask
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask, dtype=np.float32).squeeze()
    full = np.zeros((height, width), dtype=bool)
    full[y1:y2, x1:x2] = mask[: y2 - y1, : x2 - x1] > 0.5
    return full


class MangaMaskCheckpoint:
    """Stop after detection so the mask can be edited, then generate from the edited mask."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": ([MODE_PAUSE, MODE_EDITED],),
                "segs": ("SEGS",),
                "fragments": ("SEGS",),
                "image": ("IMAGE",),
                "auto_mask": ("MASK",),
                "fragment_mask": ("MASK",),
                "text_protection": ("MASK",),
                "file_name": ("STRING", {"default": "manga_v6_edit_mask.png"}),
                "crop_factor": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 3.0, "step": 0.1}),
                "min_area": ("INT", {"default": 64, "min": 1, "max": 1000000, "step": 1}),
                "join_distance": ("INT", {"default": 15, "min": 1, "max": 200, "step": 1}),
            },
            "optional": {
                "edited_image": ("IMAGE", {"lazy": True}),
                "edited_mask": ("MASK", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("SEGS", "SEGS", "MASK")
    RETURN_NAMES = ("targets", "fragments", "used_mask")
    FUNCTION = "run"
    CATEGORY = "image/manga"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, mode, **kwargs):
        return float("nan") if mode == MODE_PAUSE else False

    @staticmethod
    def _seg_class(segs):
        if segs[1]:
            return type(segs[1][0])
        from impact.core import SEG
        return SEG

    def check_lazy_status(self, mode, edited_image=None, edited_mask=None, **kwargs):
        if mode == MODE_PAUSE:
            return []
        return [name for name, value in (("edited_image", edited_image), ("edited_mask", edited_mask))
                if value is None]

    def run(self, mode, segs, fragments, image, auto_mask, fragment_mask, text_protection,
            file_name, crop_factor, min_area, join_distance, edited_image=None, edited_mask=None):
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("Manga mask checkpoint requires one page image.")
        height, width = image.shape[1:3]
        name = os.path.basename(file_name.strip()) or "manga_v6_edit_mask.png"
        if not name.lower().endswith(".png"):
            name += ".png"

        if mode == MODE_PAUSE:
            auto = _page_mask(auto_mask, height, width) > 0.5
            rgb = np.clip(image[0, :, :, :3].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            # LoadImage reads MASK as 1 - alpha, so painted pixels are stored as transparent.
            alpha = np.where(auto, 0, 255).astype(np.uint8)
            path = os.path.join(folder_paths.get_input_directory(), name)
            Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(path)
            logging.info("Manga mask checkpoint: saved editable mask to %s; generation paused.", path)
            used = torch.from_numpy(auto.astype(np.float32))[None]
            blocked = ExecutionBlocker(None)
            return {"ui": {"text": [f"Mask saved to input/{name}. Edit it, switch mode to 2 and run again."],
                           "manga_mask_file": [name]},
                    "result": (blocked, blocked, used)}

        if edited_image is None or edited_mask is None:
            raise ValueError("Mode 2 requires both outputs from node 5: connect IMAGE to edited_image "
                             "and MASK to edited_mask, then Save your changes in MaskEditor.")
        if edited_image.ndim != 4 or tuple(edited_image.shape[1:3]) != (height, width):
            raise ValueError(f"The edited mask image is not this page. Run mode 1 first, then load input/{name} "
                             "in the editable mask node and edit it.")
        diff = (edited_image[0, :, :, :3].float().cpu() - image[0, :, :, :3].float().cpu()).abs().mean().item()
        if diff > 0.03:
            raise ValueError(f"The edited mask image does not match this page. Run mode 1 for this page, then "
                             f"reload input/{name} in the editable mask node.")

        painted = _page_mask(edited_mask, height, width) > 0.5
        painted &= _page_mask(text_protection, height, width) <= 0.5
        painted &= _page_mask(fragment_mask, height, width) <= 0.5
        if not painted.any():
            raise ValueError("The edited mask is empty. Paint the characters to change, then Save in MaskEditor.")

        originals = [(seg, _seg_page_mask(seg, height, width)) for seg in segs[1]]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join_distance, join_distance))
        joined = cv2.morphologyEx(painted.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        count, labels = cv2.connectedComponents(joined)

        assigned = [np.zeros((height, width), dtype=bool) for _ in originals]
        new_parts = []
        for index in range(1, count):
            component = (labels == index) & painted
            if int(component.sum()) < min_area:
                continue
            overlaps = [int((component & mask).sum()) for _, mask in originals]
            if overlaps and max(overlaps) > 0:
                assigned[int(np.argmax(overlaps))] |= component
            else:
                new_parts.append(component)

        result = []
        for (seg, _), mask in zip(originals, assigned):
            if not mask.any():
                continue
            ys, xs = np.nonzero(mask)
            ox1, oy1, ox2, oy2 = [int(v) for v in seg.crop_region]
            x1, y1 = min(ox1, int(xs.min())), min(oy1, int(ys.min()))
            x2, y2 = max(ox2, int(xs.max()) + 1), max(oy2, int(ys.max()) + 1)
            result.append(seg._replace(cropped_image=image[:, y1:y2, x1:x2, :],
                                       cropped_mask=mask[y1:y2, x1:x2].astype(np.float32),
                                       crop_region=[x1, y1, x2, y2],
                                       bbox=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]))

        seg_class = self._seg_class(segs)
        for component in new_parts:
            ys, xs = np.nonzero(component)
            bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
            half_w = max((bx2 - bx1) * crop_factor, 64) / 2
            half_h = max((by2 - by1) * crop_factor, 64) / 2
            x1, y1 = max(0, int(cx - half_w)), max(0, int(cy - half_h))
            x2, y2 = min(width, int(cx + half_w)), min(height, int(cy + half_h))
            result.append(seg_class(image[:, y1:y2, x1:x2, :], component[y1:y2, x1:x2].astype(np.float32),
                                    1.0, [x1, y1, x2, y2], [bx1, by1, bx2, by2], "YES", None))

        logging.info("Manga mask checkpoint: generating %d edited appearance(s), %d newly painted.",
                     len(result), len(new_parts))
        used = np.zeros((height, width), dtype=np.float32)
        for seg in result:
            used[_seg_page_mask(seg, height, width)] = 1.0
        return {"ui": {"text": [f"Using edited mask: {len(result)} appearance(s)."]},
                "result": ((segs[0], result), fragments, torch.from_numpy(used)[None])}


NODE_CLASS_MAPPINGS = {"MangaMaskCheckpoint": MangaMaskCheckpoint}
NODE_DISPLAY_NAME_MAPPINGS = {"MangaMaskCheckpoint": "Manga Mask Checkpoint (pause / edit)"}
WEB_DIRECTORY = "./web"
