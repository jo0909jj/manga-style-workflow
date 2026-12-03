# Manga Style Transfer Workflow (ComfyUI V12)

Automated ComfyUI workflows (V12 & V12 Batch) for converting full manga pages into a unified target artist style using SDXL + LoRA, **without manual masking**, while keeping dialogue balloons and original typography sharp and intact.

> **Note:** This repository contains no manga images, masks, model weights, checkpoints, LoRAs, or personal prompts. All prompt fields, model selectors, and input paths in the workflow JSON files have been cleared — fill in your own models and prompts before running.

## What's New in V12

- **One-Click Fully Automated Pipeline (43 nodes, down from 116 in V8):** Eliminates per-character VLM classification, SAM refinement, seam blending, and manual mask editing by redrawing complete panels in a unified artist style.
- **Layer-Separation Text Preservation (`MangaTextLayerClean`):** Uses pixel-level text stroke segmentation (`comic-text-detector.onnx`) + manga-tuned LaMa inpainting (`lama-manga-dynamic.onnx`) to cleanly erase text before redrawing, so typography never truncates masks or interferes with Canny/SDXL, and then composites sharp original text strokes and valid white dialogue balloons back onto the finished artwork.
- **Smart Whole-Panel Splitting (`MangaPanelSplit`):** Automatically detects manga panel frames (`auto_panels`) to redraw multi-panel pages at high resolution per panel while keeping crisp black panel borders and gutters intact, and automatically falls back to single-pass redraw for single-panel covers/splashes. Can also be switched to `full_page` in one click.
- **Cross-Panel Color & Style Stability:** Combines a fixed seed, Canny ControlNet structural guidance, moderate denoise, `FaceDetailer` / `handDetailer` / `RealESRGAN_x2plus`, and `ColorMatchV2` to keep color temperature and palette consistent across panels.
- **Folder Batch Processing (`V12 Batch`):** Uses `Sequential Image Loader (folder)` with one-click `Queue all` to process an entire manga folder automatically while preserving original page filenames.

## Workflows Included

- [`workflow/manga_auto_workflow_v12.json`](workflow/manga_auto_workflow_v12.json) — Single-page fully automated style transfer.
- [`workflow/manga_auto_workflow_v12_batch.json`](workflow/manga_auto_workflow_v12_batch.json) — Whole-folder batch style transfer (auto-stops after the last page and preserves original filenames).

## Pipeline Overview

1. **Text Layer Separation (`MangaTextLayerClean`):** Extracts a pixel-accurate text stroke mask via `comic-text-detector.onnx` and cleans text from the artwork via `lama-manga-dynamic.onnx`.
2. **Smart Panel Splitting (`MangaPanelSplit`):** Splits multi-panel pages into individual panel crops (insetting slightly to preserve original black frame borders) or treats single-panel covers as one full-page crop.
3. **Unified SDXL Redraw:** Scales each panel to ~2.0 MP, extracts scene/pose tags with WD14 Tagger, and redraws using your SDXL checkpoint, style LoRAs, Canny ControlNet, `FaceDetailer`, a second refinement pass, `handDetailer`, and `RealESRGAN_x2plus`.
4. **Color Stabilization (`ColorMatchV2`):** Gently aligns the redrawn panel palette with the clean source panel to prevent color drift across panels.
5. **Reassembly & Text Restoration:** Stitches redrawn panels back into the page layout and composites sharp original text strokes (and verified white speech balloons) over the final output.

## Requirements

### ComfyUI & Third-Party Custom Nodes
Install via ComfyUI Manager:
- [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) & [ComfyUI-Impact-Subpack](https://github.com/ltdrdata/ComfyUI-Impact-Subpack)
- [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) (provides `ColorMatchV2`)
- [ComfyUI-Easy-Use](https://github.com/yolain/ComfyUI-Easy-Use)
- [rgthree-comfy](https://github.com/rgthree/rgthree-comfy)
- [ComfyUI-WD14-Tagger](https://github.com/pythongosssss/ComfyUI-WD14-Tagger)
- [Scale Image to Total Pixels Advanced](https://github.com/BigStationW/ComfyUi-Scale-Image-to-Total-Pixels-Advanced)
- [sequential-image-loader](https://github.com/search?q=sequential-image-loader+comfyui) *(required for `manga_auto_workflow_v12_batch.json`)*

### Repository Custom Node & Python Dependencies
- Copy `custom_nodes/manga_text_protection` into your `ComfyUI/custom_nodes/` directory and restart ComfyUI.
- Python packages (install in ComfyUI's own Python environment): `opencv-python`, `numpy`, `onnxruntime`, `Pillow`, `torch`, `ultralytics`.

### Models (Not Included)
Place the required models into your ComfyUI `models/` directory:

| Purpose | Folder | Model |
| :--- | :--- | :--- |
| Pixel-level text stroke detector | `models/manga_text/` | `comic-text-detector.onnx` ([mayocream/comic-text-detector-onnx](https://huggingface.co/mayocream/comic-text-detector-onnx)) |
| Manga text cleaner (inpainting) | `models/manga_text/` | `lama-manga-dynamic.onnx` ([ogkalu/lama-manga-onnx-dynamic](https://huggingface.co/ogkalu/lama-manga-onnx-dynamic)) |
| Manga panel & bubble segmentation | `models/ultralytics/segm/` | `manga_page_element_safe_conversion.pt` |
| Face & hand detection | `models/ultralytics/bbox/` | `face_yolov8m.pt`, `hand_yolov8s.pt` |
| Detailer SAM | `models/sams/` | `sam_vit_b_01ec64.pth` |
| Upscaler | `models/upscale_models/` | `RealESRGAN_x2plus.pth` |
| Style generation | `models/checkpoints/`, `models/loras/`, `models/controlnet/` | Your own SDXL checkpoint, style LoRAs, and compatible SDXL Canny ControlNet |

## Setup & Usage

1. Install the third-party nodes and models listed above, copy `custom_nodes/manga_text_protection` to `ComfyUI/custom_nodes/`, and restart ComfyUI.
2. Import `workflow/manga_auto_workflow_v12.json` (single page) or `workflow/manga_auto_workflow_v12_batch.json` (folder batch).
3. Select your local SDXL checkpoint (Node `#4`), style LoRAs (Node `#58`), SDXL Canny ControlNet (Node `#46`), and enter your positive/negative prompts (Nodes `#55`, `#57`).
4. **Single Page (`V12`):** Select a manga page in Node 1 and click **Run**. Results are saved to `output/manga_auto/v12_page`.
5. **Batch Folder (`V12 Batch`):** Click **Browse for folder...** in Node 1, verify `Next: 1 / N`, and click **Queue all**. Results are saved to `output/manga_auto/v12_batch/` preserving original filenames.

## Useful Tuning Knobs

- **Text Preservation Mode (Node `#196`):**
  - `all_text_and_valid_balloons` *(default)*: Restores verified white dialogue balloons plus pixel-accurate strokes for non-bubble titles/text.
  - `all_detected_text`: Restores pixel-level text strokes only (useful when you want stylized bubble interiors).
  - `dialogue_only`: Restores text inside detected dialogue balloons only and lets SDXL redraw over-body titles/SFX.
  - `erase_only_no_restore`: Erases all text and redraws cleanly without restoring text (useful for clean textless covers).
- **Panel Mode (Node `#201`):** Switch between `auto_panels` (high-detail per panel) and `full_page` (redraw entire page in one pass).
- **Style vs. Color Fidelity:**
  - Node `#3` `denoise`: `0.50–0.60` recommended for color manga; `0.68–0.75` for black-and-white manga.
  - Node `#202` `ColorMatchV2` `strength`: `0.35` default (`0.0` disables color matching; higher values lock closer to original colors).

## Notes & Limitations

- Text cleaning and restoration depend on `comic-text-detector.onnx`; heavily stylized hand-drawn sound effects may not be detected as text.
- This repository is a bring-your-own-models/prompts workflow template; results depend on your chosen SDXL checkpoint, LoRAs, and prompt settings.
