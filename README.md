# Manga Style Transfer Workflow (ComfyUI V12 / V13 / V13 Anima)

Automated ComfyUI workflows (**V12**, **V13 SDXL**, **V13 Anima**, and **V13 3-Phase Zero-Unload Batch**) for converting full manga pages into a unified target artist style **without manual masking**, while solving **complex multi-character pose collapse**, **1v1 cross-gender LoRA contamination**, **back-of-head / top-down / body-only face hallucination**, and **dialogue/typography preservation**.

> **Note:** This repository contains no manga images, masks, model weights, checkpoints, LoRAs, or personal prompts. All prompt fields, model selectors, and local paths in the workflow JSON files have been cleared — fill in your own models, local paths, and prompts before running.

---

## What's New in V13 / V13 Anima

- **Two-Stage Anti-Collapse Architecture (`NoctQA_V1` / `Qwen-2.1-UC` → Low-Denoise SDXL or Anima):**
  - **Stage 1 (`MangaStage1QwenSelector`):** Clean 2-option dropdown switching between `NoctQA_V1_int8_convrot.safetensors` *(default)* and `qwen-image-2.1-UC-fp8.safetensors`, automatically outputting the matched `ColorMatchV2` strength (`0.25` for NoctQA, `0.20` for UC). Native multimodal `image_1` attention resolves complex overlapping limbs, perspective, and clothing occlusion with zero anatomy collapse.
  - **Stage 2 & 3 (SDXL or Anima):** Low-denoise (`~0.44` female/couple, `~0.34` male) native checkpoint style & skin transfer without rigid Canny/Depth locking, followed by gender-isolated per-face `DetailerForEach` and `HandDetailer`.
- **1v1 Gender & Symmetric Framing Router (`MangaQwen4GenderRouter` + `MangaRouteModelClip` + `MangaSplitFaceSEGSByGender`):**
  - Uses local `Qwen4-35B-A3B` (`llama.cpp`) to classify every panel into `FEMALE_ONLY`, `MALE_ONLY`, `BOTH`, or `NO_CHAR` and automatically toggles character LoRAs so male-only panels never feminize and couple panels never bleed LoRA features across genders.
  - **Symmetric Head/View Matrix (`female_head` & `male_head`):** Handles `FACE_VISIBLE`, `BACK_OF_HEAD`, `TOP_OR_HIDDEN` (overhead/top-down without fighting camera angle), `BODY_ONLY` (head cropped out of frame — strips head/eye/hair tags and blocks head hallucination), and `faceless_male_mode` (keeps classic shadow-over-eyes faceless male protagonist and skips male face detailing in `0ms`).
  - Supports both `sdxl_booru` (concise tag prompts for SDXL) and `anima_natural` (smooth natural-language English for Anima's `qwen_3_06b` encoder).
  - Auto-unloads `Qwen4-35B` (`MangaUnloadQwen4Server`) after Pass 1 so single-GPU 16 GB VRAM cards (e.g. RTX 5080) get full headroom for Stage 1 and Stage 2.
- **Zero-False-Positive Text Layer Separation (`MangaTextLayerClean` Upgrade):**
  - Gates `comic-text-detector.onnx` pixel stroke segmentation (`seg`) with YOLO text-block detections (`blk`) + high-confidence DBNet SFX clusters, eliminating false-positive ink specks on character faces, eyebrows, and clothing lace while keeping sharp typography and speech balloons.
- **3-Phase Zero-Unload Whole-Folder Batch Pipeline (`.v13_cache/`):**
  - Stores human-readable Qwen4 routing JSON and lossless Stage 1 PNG caches inside `<manga_folder>/.v13_cache/`.
  - Processes an entire 40+ page folder while loading each heavy model **only once** (`Phase 1: Qwen4` → `Phase 2: NoctQA/UC` → `Phase 3: SDXL or Anima`), with **SDXL and Anima sharing the exact same Phase 1 & Phase 2 caches**.
- **Normal Windows Absolute Path Saver (`MangaSaveImagePath`):**
  - Save directly to any standard directory path (e.g. `D:\manga\output_v13_sdxl`) with automatic folder creation, original page filename preservation in batch mode (`0001.png`, `0002.png`…), and live node thumbnail previews.

---

## Workflows Included

### V13 / V13 Anima (Recommended)
| Workflow | Purpose |
| :--- | :--- |
| [`workflow/manga_auto_workflow_v13.json`](workflow/manga_auto_workflow_v13.json) | **V13 SDXL Single-Page** — Two-stage anti-collapse + 1v1 gender/framing router + native SDXL skin texture + `.v13_cache` + normal-path saver. |
| [`workflow/manga_auto_workflow_v13_anima.json`](workflow/manga_auto_workflow_v13_anima.json) | **V13 Anima Single-Page** — Same V13 architecture using fluent natural-language prompts (`anima_natural`) for Anima (`qwen_3_06b`). |
| [`workflow/manga_auto_workflow_v13_batch_1_qwen4.json`](workflow/manga_auto_workflow_v13_batch_1_qwen4.json) | **Batch Phase 1 / 3** — Loads `Qwen4-35B` once for the entire folder and writes `<manga_folder>/.v13_cache/qwen4/`. |
| [`workflow/manga_auto_workflow_v13_batch_2_stage1.json`](workflow/manga_auto_workflow_v13_batch_2_stage1.json) | **Batch Phase 2 / 3** — Reads Phase 1 cache in `0ms`, unloads Qwen4, loads `NoctQA_V1` (or `Qwen-2.1-UC`) once, writes `<manga_folder>/.v13_cache/stage1/`. |
| [`workflow/manga_auto_workflow_v13_batch_3_sdxl.json`](workflow/manga_auto_workflow_v13_batch_3_sdxl.json) | **Batch Phase 3A (SDXL)** — Reads Phase 1 & 2 caches with zero Qwen VRAM, loads SDXL once for the entire folder, saves with original filenames. |
| [`workflow/manga_auto_workflow_v13_batch_3_anima.json`](workflow/manga_auto_workflow_v13_batch_3_anima.json) | **Batch Phase 3B (Anima)** — Shares the exact same Phase 1 & 2 caches, loads Anima once for the entire folder, saves with original filenames. |

### Legacy V12 (Single-Stage Canny SDXL)
- [`workflow/manga_auto_workflow_v12.json`](workflow/manga_auto_workflow_v12.json) — Single-page SDXL style transfer with layer-separated text restoration.
- [`workflow/manga_auto_workflow_v12_batch.json`](workflow/manga_auto_workflow_v12_batch.json) — Folder batch SDXL style transfer using `SequentialImageLoader`.

---

## Requirements

### ComfyUI & Third-Party Custom Nodes
Install via ComfyUI Manager:
- [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) & [ComfyUI-Impact-Subpack](https://github.com/ltdrdata/ComfyUI-Impact-Subpack)
- [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) (provides `ColorMatchV2`)
- [ComfyUI-Easy-Use](https://github.com/yolain/ComfyUI-Easy-Use) *(V12)*
- [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) *(V12)*
- [ComfyUI-WD14-Tagger](https://github.com/pythongosssss/ComfyUI-WD14-Tagger) *(V12)*
- [Scale Image to Total Pixels Advanced](https://github.com/BigStationW/ComfyUi-Scale-Image-to-Total-Pixels-Advanced)
- [sequential-image-loader](https://github.com/search?q=sequential-image-loader+comfyui) *(required for all Batch workflows)*

### Repository Custom Node & Python Dependencies
- Copy `custom_nodes/manga_text_protection` into `ComfyUI/custom_nodes/` and restart ComfyUI.
- Python packages (in ComfyUI's Python environment): `opencv-python`, `numpy`, `onnxruntime`, `Pillow`, `torch`, `ultralytics`.

### Models (Not Included)
| Purpose | Folder | Model |
| :--- | :--- | :--- |
| Pixel-level text stroke detector | `models/manga_text/` | `comic-text-detector.onnx` ([mayocream/comic-text-detector-onnx](https://huggingface.co/mayocream/comic-text-detector-onnx)) |
| Manga text cleaner (inpainting) | `models/manga_text/` | `lama-manga-dynamic.onnx` ([ogkalu/lama-manga-onnx-dynamic](https://huggingface.co/ogkalu/lama-manga-onnx-dynamic)) |
| Manga panel & bubble segmentation | `models/ultralytics/segm/` | `manga_page_element_safe_conversion.pt` |
| Face & hand detection | `models/ultralytics/bbox/` | `face_yolov8m.pt`, `hand_yolov8s.pt` |
| Detailer SAM | `models/sams/` | `sam_vit_b_01ec64.pth` |
| Local VLM router *(V13)* | Local `llama.cpp` dir | `Qwen4-35B-A3B` GGUF + `mmproj-BF16.gguf` + `llama-server.exe` |
| Stage 1 multimodal base *(V13)* | `models/diffusion_models/`, `models/text_encoders/`, `models/vae/` | `NoctQA_V1_int8_convrot.safetensors` / `qwen-image-2.1-UC-fp8.safetensors`, `qwen3vl_8b_int8_convrot.safetensors`, `qwen_image_2.1_vae_bf16.safetensors` |
| Upscalers | `models/upscale_models/` | `RealESRGAN_x2plus.pth` *(SDXL)*, `RealESRGAN_x4plus_anime_6B.pth` *(Anima)* |
| Stage 2/3 style generation | `models/checkpoints/`, `models/diffusion_models/`, `models/loras/` | Your own SDXL or Anima checkpoint and character/style LoRAs |

---

## Quick Start (V13 3-Phase Batch)

1. Copy `custom_nodes/manga_text_protection` into `ComfyUI/custom_nodes/` and restart ComfyUI.
2. Open **`manga_auto_workflow_v13_batch_1_qwen4.json`**, set `#10 SequentialImageLoader` to your manga folder (`index = 0`, `control_after_generate = increment`), set `#20 deploy_dir` to your `llama.cpp` Qwen4 folder, set **Batch Count = total pages**, and click **Run**.
3. Open **`manga_auto_workflow_v13_batch_2_stage1.json`**, point `#10` to the same folder, select `NoctQA_V1` or `Qwen-2.1-UC` in `#30`, set **Batch Count = total pages**, and click **Run**.
4. Open **`manga_auto_workflow_v13_batch_3_sdxl.json`** (or **`_anima.json`**), select your checkpoint & LoRAs, fill in your prompts on `#20`, set your output folder path in `#78 MangaSaveImagePath`, set **Batch Count = total pages**, and click **Run**.
5. To switch between SDXL and Anima on the same manga, simply run Step 4 with the other Phase 3 workflow — Phase 1 and Phase 2 caches are reused automatically.
