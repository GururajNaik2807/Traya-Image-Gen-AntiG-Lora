# Traya AI Creative Studio
# Traya-Image-Gen-AntiG-Lora

Repository: `https://github.com/GururajNaik2807/Traya-Image-Gen-AntiG-Lora.git`

A modular, reproducible, Kaggle-GPU-based AI image-generation and LoRA fine-tuning system built for **Traya**. It generates two distinct brand asset categories from one shared **Stable Diffusion XL 1.0** (`stabilityai/stable-diffusion-xl-base-1.0`) base model with two independently trained LoRA adapters:

1. **Traya Banner Studio (`traya_banner` / `cleartraya_banner`)** — Premium, strictly text-free 16:9 haircare and skincare campaign photography (`1024x576` native -> `1920x1080` WebP, quality `82`).
2. **Traya Infographic Studio (`traya_infographic` / `cleartraya_infographic`)** — Minimal 3:4 educational haircare and scalp-science diagrams (`768x1024` native -> `1080x1440` WebP, quality `90`), separating illustration generation from exact programmatic Pillow typography.

---

## START HERE (First-Time Users)

1. **Open the project in Antigravity IDE**: Open the folder `Traya-Image-Gen`. You do **not** need a local GPU on your Windows laptop.
2. **Test locally on CPU**: Verify everything works locally using the mock pipeline (`scripts/run_mock_pipeline.py`) and `pytest` (no SDXL download required).
3. **Prepare your datasets**: Add Traya's licensed reference photos and `.txt` captions into `datasets/banners/` and `datasets/infographics/`, then run `scripts/validate_datasets.py`.
4. **Move to Kaggle GPU**: Upload the project, datasets, and `notebooks/traya_ai_creative_studio.ipynb` to Kaggle, enable **GPU T4 x2**, run the GPU compatibility check, train each LoRA separately, and generate WebP assets!

---

## 1. What Traya AI Creative Studio Does

- Trains **two strictly isolated LoRA adapters** (`traya_banner` and `traya_infographic`) without ever mixing datasets or trigger words.
- Loads **one shared SDXL 1.0 base model** in FP16 and dynamically switches only the active adapter (`set_adapters`) during generation.
- Enforces **explicit training confirmation** (`CONFIRM_TRAINING = True`) so notebooks never train accidentally on startup.
- Guards generation with **clear missing-adapter errors** rather than silently training or fabricating outputs.
- Handles **upscaling, infographic text composition, optional genuine product photo compositing, 3–5 word `.webp` naming, duplicate protection, and strict per-image VRAM cleanup**.

---

## 2. Project Architecture

```text
Traya-Image-Gen/
├── configs/
│   ├── studio_config.yaml           # Shared SDXL model, adapter paths, asset specs, memory flags
│   ├── banner_training.yaml         # Independent Banner LoRA training & SD 1.5 fallback config
│   └── infographic_training.yaml    # Independent Infographic LoRA training & SD 1.5 fallback config
├── datasets/
│   ├── banners/{images,captions}/   # Isolated Banner dataset (trigger: cleartraya_banner)
│   └── infographics/{images,captions}/ # Isolated Infographic dataset (trigger: cleartraya_infographic)
├── prompts/
│   ├── banner_prompts.json          # Independent text-free editorial photography templates
│   └── infographic_prompts.json     # Independent diagram templates + separate text specs
├── src/traya_studio/
│   ├── config.py                    # Typed configs, validation, asset-type routing
│   ├── dataset.py                   # Readability, SHA-256/dHash dedup, aspect buckets, caption sync
│   ├── prompts.py                   # Prompt builder, claim/text guardrails, metadata
│   ├── naming.py                    # 3-5 word lowercase hyphenated .webp naming & collision safety
│   ├── upscaling.py                 # Aspect-preserving Lanczos upscaling to exact final sizes
│   ├── webp_exporter.py             # Pillow WebP export (quality 82/90, lossless option, verification)
│   ├── compositor.py                # 4 infographic layouts with overflow checks + product photo composite
│   ├── memory.py                    # cleanup_memory(), VRAM/RAM/disk telemetry
│   ├── environment.py               # Read-only startup report & GPU compatibility diagnostic
│   ├── sdxl_pipeline.py             # Shared SDXL loader, single-adapter switching, MockSDXLEngine
│   ├── generator.py                 # Sequential 1-image-at-a-time pipeline, previews, manifests
│   └── trainer.py                   # Independent Diffusers SDXL LoRA trainers + explicit SD 1.5 fallback
├── notebooks/
│   └── traya_ai_creative_studio.ipynb
├── scripts/
│   ├── validate_datasets.py
│   ├── run_mock_pipeline.py
│   └── kaggle_gpu_smoke_test.py
├── tests/                           # CPU-only pytest suite
└── docs/
    └── KAGGLE_DEPLOYMENT_GUIDE.md
```

---

## 3. Requirements & Licensing

- **Local Development (CPU-only)**: Python `>= 3.10` and `requirements-local.txt` (`pillow`, `pyyaml`, `numpy`, `pytest`, `nbformat`).
- **Kaggle Execution (GPU)**: Kaggle Notebook with **T4 (16 GB)** or **T4 x2** and pinned GPU packages in `requirements-kaggle.txt` (`diffusers==0.31.0`, `transformers==4.46.3`, `accelerate==1.1.1`, `peft==0.13.2`, `safetensors==0.4.5`, `bitsandbytes==0.44.1`).
- **Model License Check**: `stabilityai/stable-diffusion-xl-base-1.0` uses the **CreativeML Open RAIL++-M License**. Commercial usage is permitted subject to the use-based restrictions in Attachment A. Review license terms and verify your exact Hugging Face `model_revision` commit SHA in `configs/studio_config.yaml` before production deployment.

---

## 4. Opening the Project in Antigravity IDE

1. Launch **Antigravity** and open `c:\Work-Programs\Traya-Image-Gen`.
2. Create the lightweight local virtual environment (CPU packages only — no PyTorch or SDXL weights downloaded):
   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements-local.txt
   ```
3. Run the automated CPU test suite and mock pipeline:
   ```powershell
   .venv\Scripts\pytest.exe
   .venv\Scripts\python.exe scripts\run_mock_pipeline.py
   ```

---

## 5. Preparing Datasets

- Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`.
- **Banner images** go into `datasets/banners/images/` (landscape editorial photography, minimum `640x360`, aspect ratio `1.15–2.60`).
- **Infographic diagrams** go into `datasets/infographics/images/` (portrait minimal scientific illustrations, minimum `480x640`, aspect ratio `0.45–0.95`).
- Do **not** include copyrighted competitor assets or images without usage rights.
- Reference images are **never** blindly cropped into squares; the preprocessor assigns each image to the closest aspect-ratio bucket in `configs/*_training.yaml` and preserves composition.

---

## 6. Creating & Managing Captions

- Each image `example.jpg` must have a matching UTF-8 text file `captions/example.txt`.
- Use `cleartraya_banner` exclusively in `datasets/banners/captions/`.
- Use `cleartraya_infographic` exclusively in `datasets/infographics/captions/`.
- Empty captions and cross-contaminated triggers are automatically rejected.
- You can edit `.txt` files directly or use `traya_studio.dataset.create_starter_captions` and `update_caption`.
- Validate locally before uploading:
  ```powershell
  .venv\Scripts\python.exe scripts\validate_datasets.py --asset-type all
  ```
  This generates `dataset_manifest.json` and `dataset_report.json` inside each dataset folder.

---

## 7. Uploading Code & Datasets to Kaggle

1. Push local project updates to GitHub (`main` branch of `https://github.com/GururajNaik2807/Traya-Image-Gen-AntiG-Lora.git`) so Kaggle notebooks with Internet enabled can pull the latest code automatically via `GITHUB_REPO_URL`.
2. Zip or upload `datasets/banners/` as a private Kaggle Dataset (e.g., `traya-banner-dataset`).
3. Upload `datasets/infographics/` as a separate private Kaggle Dataset (e.g., `traya-infographic-dataset`).
4. *(Optional offline alternative)* Upload the project code (`configs/`, `prompts/`, `src/`, `scripts/`, `assets/`, `requirements-kaggle.txt`) as `traya-studio-repo`.

---

## 8. Uploading the Unified Notebook

1. On Kaggle, click **Create -> New Notebook -> File -> Import Notebook**.
2. Upload `notebooks/traya_ai_creative_studio.ipynb`.
3. Attach `traya-studio-repo` and your datasets via **+ Add Input**.

---

## 9. Enabling Kaggle GPU & Offline Model Option

1. In Notebook Settings -> **Accelerator**, choose **GPU T4 x2** (or **T4**).
2. For offline model loading (avoiding repeated Hugging Face downloads), attach a Kaggle Dataset containing SDXL 1.0 and set:
   ```python
   MODEL_SOURCE = "local"
   LOCAL_MODEL_PATH = "/kaggle/input/your-sdxl-dataset"
   ```

---

## 10. Training the Banner LoRA (`traya_banner`)

1. In Section 1 of the notebook, set:
   ```python
   MODE = "train"
   ASSET_TYPE = "banner"
   CONFIRM_TRAINING = True
   USE_BENCHMARK_STEPS = True  # Run 100-step benchmark first; set False for 1000 steps
   ```
2. Run Sections 1–5.
3. The trainer runs `run_gpu_compatibility_test()`, validates `datasets/banners/`, caches VAE latents and CLIP text embeddings to minimize VRAM, trains UNet LoRA (`rank=16`, `alpha=16`, `batch_size=1`, `grad_accum=4`, FP16, gradient checkpointing, 8-bit AdamW), saves checkpoints every 250 steps, and exports `artifacts/adapters/traya_banner/pytorch_lora_weights.safetensors`.

---

## 11. Training the Infographic LoRA (`traya_infographic`)

1. Restart the Kaggle session (to clear memory cleanly).
2. Set:
   ```python
   MODE = "train"
   ASSET_TYPE = "infographic"
   CONFIRM_TRAINING = True
   ```
3. Run Sections 1–5. Weights export to `artifacts/adapters/traya_infographic/pytorch_lora_weights.safetensors`.

---

## 12. Saving Trained LoRAs as Kaggle Datasets

1. Run **Section 7** of the notebook to create `/kaggle/working/traya_adapters.zip`.
2. Download `traya_adapters.zip` (or click **Save Version -> Output -> New Dataset** directly on Kaggle) and save it as `traya-trained-adapters` containing `traya_banner/` and `traya_infographic/`.

---

## 13. Starting Generation Sessions

1. Attach `traya-trained-adapters` and set `KAGGLE_ADAPTERS_INPUT_DIR = "/kaggle/input/traya-trained-adapters"`.
2. Ensure `MODE = "generate"` and `CONFIRM_TRAINING = False`.
3. Run **Sections 2 & 3** to verify GPU telemetry and confirm both adapters show `available: true` in the startup report (no training or generation happens during initialization).

---

## 14. Generating a Banner

1. Set `ASSET_TYPE = "banner"`, `QUALITY_PRESET = "high"`, `NUMBER_OF_IMAGES = 1`, `SEED = 42`.
2. Optionally set `PRODUCT_CUTOUT_PATH` to a transparent PNG of a genuine Traya bottle to composite it cleanly into the generated scene.
3. Run **Section 6**. Outputs are saved to `outputs/banners/<3-to-5-word-slug>.webp` at `1920x1080` (quality `82`), with a small preview at `outputs/previews/banner-preview.jpg`.

---

## 15. Generating an Infographic

1. Set `ASSET_TYPE = "infographic"`, `QUALITY_PRESET = "high"`, `NUMBER_OF_IMAGES = 1`.
2. Supply exact verified educational text via `text_spec` (or use template defaults in `prompts/infographic_prompts.json`) and optional `INFOGRAPHIC_LOGO_PATH`.
3. Run **Section 6**. The pipeline generates a text-free `768x1024` scientific diagram, upscales to `1080x1440`, validates layout bounds, composites exact Pillow typography, and exports `.webp` (quality `90`, or lossless with `LOSSLESS_WEBP = True`).

---

## 16. Downloading WebP Outputs

- Run **Section 7** to bundle `outputs/` into `/kaggle/working/traya_outputs.zip`.
- Open the Kaggle **Output** panel and download `traya_outputs.zip`, or download individual `.webp` files directly from `outputs/banners/` and `outputs/infographics/`.

---

## 17. Resuming Interrupted Training

Set `RESUME_FROM_CHECKPOINT` in Section 1 to the last saved checkpoint folder:
```python
RESUME_FROM_CHECKPOINT = "artifacts/checkpoints/traya_banner/checkpoint-500"
```
Then run with `MODE = "train"` and `CONFIRM_TRAINING = True`.

---

## 18. Troubleshooting GPU Memory Errors

- Always keep `batch_size = 1` and `NUMBER_OF_IMAGES` reasonable (images generate sequentially with `cleanup_memory()` after each export).
- Do not assume `T4 x2` gives 32 GB pooled VRAM; each GPU has 16 GB.
- If SDXL training hits OOM:
  1. Restart the Kaggle kernel to clear stale notebook variables.
  2. Lower the highest bucket sizes in `configs/banner_training.yaml` / `configs/infographic_training.yaml`.
  3. Only if SDXL cannot fit after diagnostics, explicitly set `ALLOW_SD15_FALLBACK = True` to run the SD 1.5 fallback configuration.

---

## 19. Avoiding Unnecessary GPU Usage

- Validate datasets (`scripts/validate_datasets.py`) and test prompt/layout/export changes (`pytest`) **locally on CPU** before starting a Kaggle GPU session.
- Keep `MODE = "generate"` when testing setup cells; startup initialization never triggers training or inference.
- Attach base weights and trained LoRAs as Kaggle Datasets rather than re-downloading or retraining every session.

---

## 20. Updating Datasets & Retraining Adapters

1. Add new images/captions to `datasets/banners/` or `datasets/infographics/`.
2. Re-run `scripts/validate_datasets.py` locally to verify zero duplicates, valid aspect ratios, and proper trigger words.
3. Upload the updated dataset version to Kaggle.
4. Run an isolated training session (`MODE = "train"`, `CONFIRM_TRAINING = True`) for the updated adapter only, then update your `traya-trained-adapters` Kaggle Dataset.

For the full step-by-step Kaggle checklist, see [KAGGLE_DEPLOYMENT_GUIDE.md](docs/KAGGLE_DEPLOYMENT_GUIDE.md).
