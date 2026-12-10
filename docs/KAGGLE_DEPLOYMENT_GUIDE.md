# Kaggle Deployment & Operations Guide

This guide walks through the exact workflow to deploy **Traya AI Creative Studio** on Kaggle GPU notebooks without requiring any local GPU.

---

## Step 1: Prepare & Validate Datasets Locally (Windows Laptop)

1. Place **Banner** reference photos (`JPG`, `JPEG`, `PNG`, or `WebP`) in `datasets/banners/images/` and matching `.txt` captions in `datasets/banners/captions/`.
   - Every banner caption must include the trigger word `cleartraya_banner`.
2. Place **Infographic** reference diagrams in `datasets/infographics/images/` and matching `.txt` captions in `datasets/infographics/captions/`.
   - Every infographic caption must include the trigger word `cleartraya_infographic`.
3. Run the local CPU validator before uploading:

```powershell
.venv\Scripts\python.exe scripts\validate_datasets.py --asset-type all
```

Fix any reported corrupted files, low-resolution images, extreme aspect ratios, empty captions, or cross-contaminated trigger words.

---

## Step 2: Sync Code & Upload Datasets to Kaggle

1. **GitHub Code Sync (Recommended)**: Push your project to `https://github.com/GururajNaik2807/Traya-Image-Gen-AntiG-Lora.git` (`main`). When **Internet** is enabled on Kaggle, the notebook automatically clones/pulls this repository if `KAGGLE_PROJECT_INPUT_DIR` is not attached.
2. **Private Kaggle Datasets** (keep brand reference images private):
   - **`traya-banner-dataset`**: Upload `datasets/banners/` (`images/` and `captions/`).
   - **`traya-infographic-dataset`**: Upload `datasets/infographics/` (`images/` and `captions/`).
   - *(Optional Offline Repo Dataset)* **`traya-studio-repo`**: Upload `configs/`, `prompts/`, `src/`, `scripts/`, `assets/`, `requirements-kaggle.txt` if running with Internet **Off**.
   - *(Optional Offline Base Model)* **`sdxl-base-1-0`**: Attach an existing Kaggle Dataset containing `stabilityai/stable-diffusion-xl-base-1.0` for offline loading.

---

## Step 3: Upload the Notebook & Enable GPU

1. On Kaggle, go to **Code -> New Notebook -> File -> Import Notebook** and upload `notebooks/traya_ai_creative_studio.ipynb`.
2. In the right-hand **Notebook Options** panel:
   - **Accelerator**: Select **GPU T4 x2** (or **GPU P100** / **T4**). Note: two T4 GPUs do not pool VRAM into 32 GB; training uses single-GPU memory management (16 GB baseline).
   - **Internet**: Enable **On** if downloading `stabilityai/stable-diffusion-xl-base-1.0` from Hugging Face, or **Off** when using an attached local `sdxl-base-1-0` Kaggle Dataset (`MODEL_SOURCE = "local"`).
   - **Persistence**: Enable **Files only** if you want `/kaggle/working/` preserved across restarts.
3. Click **+ Add Input** and attach `traya-studio-repo` and the dataset(s) you need.

---

## Step 4: First GPU Compatibility Test (Before Training)

In Section 1 (**Control Panel**) of the notebook:

1. Keep `MODE = "generate"` and `CONFIRM_TRAINING = False`.
2. Set `KAGGLE_PROJECT_INPUT_DIR = "/kaggle/input/traya-studio-repo"`.
3. Run **Section 2 (Setup)**, **Section 3 (Startup Initialization Report)**, and **Section 4 (GPU Compatibility Diagnostic & Dataset Validation)**.
4. Inspect the printed JSON report:
   - Verify `cuda_available: true`.
   - Verify `total_vram_gb >= 14.5` and `fp16_tensor_test_passed: true`.
   - Verify `dataset_report.is_ready_for_training: true`.

*(Optional CLI check in Kaggle Terminal)*:

```bash
python scripts/kaggle_gpu_smoke_test.py --asset-type banner
```

---

## Step 5: Train Banner LoRA (`traya_banner`)

1. Ensure `KAGGLE_BANNER_DATASET_DIR = "/kaggle/input/traya-banner-dataset"` is set in Section 1.
2. Set:
   - `MODE = "train"`
   - `ASSET_TYPE = "banner"`
   - `CONFIRM_TRAINING = True`
   - `USE_BENCHMARK_STEPS = True` *(recommended for your first 100-step timing/memory benchmark; set `False` for full ~1000-step training)*.
3. Run **Section 1 -> Section 5**.
4. Trained weights are saved to `artifacts/adapters/traya_banner/pytorch_lora_weights.safetensors`, alongside `adapter_metadata.json`, `loss_history.json`, and `artifacts/validation/traya_banner/`.
5. Run **Section 7** to package `traya_adapters.zip`, then save the trained adapter as a Kaggle Dataset (e.g., `traya-trained-adapters`).
6. **Restart the Kaggle session** (or clear GPU memory) before training the second adapter so VRAM starts completely clean.

---

## Step 6: Train Infographic LoRA (`traya_infographic`)

1. Ensure `KAGGLE_INFO_DATASET_DIR = "/kaggle/input/traya-infographic-dataset"` is set.
2. Set:
   - `MODE = "train"`
   - `ASSET_TYPE = "infographic"`
   - `CONFIRM_TRAINING = True`
3. Run **Section 1 -> Section 5**.
4. Trained weights are saved to `artifacts/adapters/traya_infographic/pytorch_lora_weights.safetensors`.
5. Update your `traya-trained-adapters` Kaggle Dataset so it contains both `traya_banner/` and `traya_infographic/` subfolders.

---

## Step 7: Generation Sessions & Downloading Outputs

1. Attach `traya-trained-adapters` and set `KAGGLE_ADAPTERS_INPUT_DIR = "/kaggle/input/traya-trained-adapters"`.
2. In Section 1 (**Control Panel**):
   - Set `MODE = "generate"` and `CONFIRM_TRAINING = False`.
   - Choose `ASSET_TYPE = "banner"` or `"infographic"`.
   - Choose `QUALITY_PRESET = "high"`, `NUMBER_OF_IMAGES = 1` (or more, generated one by one), `SEED = 42`.
3. Run **Sections 1, 2, 3, 6, and 7**.
4. Download `traya_outputs.zip` (or individual `.webp` files from `/kaggle/working/traya-ai-creative-studio/outputs/`) via the Kaggle **Output** tab on the right sidebar.

---

## Step 8: Resuming Interrupted Training & Fallback Guidance

- **Resume from checkpoint**: Set `RESUME_FROM_CHECKPOINT = "artifacts/checkpoints/traya_banner/checkpoint-500"` (or whichever checkpoint step was saved) and run with `MODE = "train"` and `CONFIRM_TRAINING = True`.
- **If SDXL training hits CUDA OOM**:
  1. Confirm no other notebook cells hold GPU tensors; restart session if needed.
  2. Reduce `aspect_buckets` resolution in `configs/banner_training.yaml` or `configs/infographic_training.yaml`.
  3. Only if SDXL cannot fit after diagnostics, explicitly opt in to the SD 1.5 fallback by setting `ALLOW_SD15_FALLBACK = True`. The system will never switch base models silently.
