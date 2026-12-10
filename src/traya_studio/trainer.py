"""Independent SDXL LoRA training workflows (Banner & Infographic) with SD 1.5 explicit fallback."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from PIL import Image

from traya_studio.config import RuntimeExecutionConfig, TrainingConfig, load_training_config
from traya_studio.dataset import (
    DatasetReport,
    ImageRecord,
    preprocess_image_to_bucket,
    validate_dataset,
)
from traya_studio.environment import GPUCompatibilityReport, run_gpu_compatibility_test
from traya_studio.logging_utils import get_logger
from traya_studio.memory import cleanup_memory, get_primary_vram_mb

logger = get_logger(__name__)


class TrainingError(RuntimeError):
    """Raised when training preconditions, dataset readiness, or GPU execution fails."""


@dataclass
class TrainingPlan:
    """Validated pre-flight plan before allocating GPU resources for LoRA training."""

    asset_type: str
    adapter_name: str
    trigger_word: str
    dataset_dir: str
    output_dir: str
    checkpoint_dir: str
    max_train_steps: int
    lora_rank: int
    lora_alpha: int
    train_batch_size: int
    gradient_accumulation_steps: int
    valid_image_count: int
    bucket_distribution: Dict[str, int]
    resume_checkpoint: Optional[str]
    using_sd15_fallback: bool
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingResult:
    """Recorded metrics and artifact paths produced by an executed training run."""

    adapter_name: str
    asset_type: str
    base_model_id: str
    model_revision: Optional[str]
    used_sd15_fallback: bool
    total_steps_completed: int
    final_loss: Optional[float]
    mean_loss: Optional[float]
    steps_per_second: float
    total_duration_sec: float
    peak_vram_mb: Optional[float]
    adapter_weights_path: str
    metadata_path: str
    loss_history_path: str
    validation_images: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def prepare_training_plan(
    runtime_cfg: RuntimeExecutionConfig,
    project_root: Optional[Path] = None,
    use_sd15_fallback: bool = False,
) -> Tuple[TrainingConfig, List[ImageRecord], DatasetReport, TrainingPlan]:
    """Validate training confirmation, load isolated dataset, and build an explicit training plan."""
    runtime_cfg.validate()
    if runtime_cfg.mode != "train":
        raise TrainingError("prepare_training_plan requires runtime_cfg.mode == 'train'.")
    if not runtime_cfg.confirm_training:
        raise TrainingError(
            "Explicit training confirmation required: set CONFIRM_TRAINING = True."
        )

    train_cfg = load_training_config(runtime_cfg.asset_type, project_root=project_root)
    dataset_dir = train_cfg.resolve_path(train_cfg.dataset_dir)
    records, report = validate_dataset(
        dataset_dir=dataset_dir,
        trigger_word=train_cfg.trigger_word,
        preprocessing_cfg=train_cfg.dataset_preprocessing,
        write_artifacts=True,
    )

    if not report.is_ready_for_training:
        raise TrainingError(
            f"Dataset for '{train_cfg.asset_type}' at {dataset_dir} is not ready for training. "
            f"valid={report.valid_count}, corrupted={len(report.corrupted_files)}, "
            f"missing_captions={len(report.missing_captions)}, empty_captions={len(report.empty_captions)}, "
            f"cross_contaminated={len(report.cross_contaminated_captions)}."
        )

    steps = (
        int(train_cfg.training["benchmark_steps"])
        if runtime_cfg.use_benchmark_steps
        else int(train_cfg.training["max_train_steps"])
    )
    warnings: List[str] = []
    if report.missing_trigger_captions:
        warnings.append(
            f"{len(report.missing_trigger_captions)} caption(s) lack trigger word '{train_cfg.trigger_word}' "
            "and will have it prepended during training."
        )
    if report.exact_duplicates or report.near_duplicates:
        warnings.append(
            f"Detected {len(report.exact_duplicates)} exact and {len(report.near_duplicates)} near duplicate(s)."
        )

    plan = TrainingPlan(
        asset_type=train_cfg.asset_type,
        adapter_name=train_cfg.adapter_name,
        trigger_word=train_cfg.trigger_word,
        dataset_dir=str(dataset_dir),
        output_dir=str(train_cfg.resolve_path(train_cfg.output_dir)),
        checkpoint_dir=str(train_cfg.resolve_path(train_cfg.checkpoint_dir)),
        max_train_steps=steps,
        lora_rank=int(train_cfg.lora["rank"]),
        lora_alpha=int(train_cfg.lora["alpha"]),
        train_batch_size=int(train_cfg.training["train_batch_size"]),
        gradient_accumulation_steps=int(train_cfg.training["gradient_accumulation_steps"]),
        valid_image_count=len(records),
        bucket_distribution=dict(report.bucket_distribution),
        resume_checkpoint=runtime_cfg.resume_from_checkpoint,
        using_sd15_fallback=use_sd15_fallback,
        warnings=warnings,
    )
    return train_cfg, records, report, plan


def _format_caption(caption: str, trigger_word: str) -> str:
    stripped = caption.strip()
    if trigger_word.lower() not in stripped.lower():
        return f"{trigger_word}, {stripped}"
    return stripped


def _compute_sdxl_time_ids(
    original_size: Tuple[int, int],
    crop_top_left: Tuple[int, int],
    target_size: Tuple[int, int],
    device: Any,
    dtype: Any,
) -> Any:
    import torch  # type: ignore

    add_time_ids = list(original_size + crop_top_left + target_size)
    return torch.tensor([add_time_ids], device=device, dtype=dtype)


def _save_training_artifacts_meta(
    output_dir: Path,
    train_cfg: TrainingConfig,
    result_dict: Dict[str, Any],
    loss_history: List[Dict[str, Any]],
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_export_path = output_dir / "training_config_snapshot.yaml"
    cfg_export = {
        "adapter_name": train_cfg.adapter_name,
        "asset_type": train_cfg.asset_type,
        "trigger_word": train_cfg.trigger_word,
        "base_model_id": train_cfg.base_model_id,
        "model_revision": train_cfg.model_revision,
        "lora": train_cfg.lora,
        "training": train_cfg.training,
        "dataset_preprocessing": train_cfg.dataset_preprocessing,
    }
    cfg_export_path.write_text(yaml.safe_dump(cfg_export, sort_keys=False), encoding="utf-8")

    loss_path = output_dir / "loss_history.json"
    loss_path.write_text(json.dumps({"steps": loss_history}, indent=2), encoding="utf-8")

    meta_path = output_dir / "adapter_metadata.json"
    meta_path.write_text(json.dumps(result_dict, indent=2), encoding="utf-8")
    return meta_path, loss_path


class LoRATrainer:
    """Executes isolated SDXL LoRA training with checkpointing, diagnostics, and explicit fallback."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = (project_root or Path.cwd()).resolve()

    def train(
        self,
        runtime_cfg: RuntimeExecutionConfig,
    ) -> TrainingResult:
        """Run independent LoRA training for `runtime_cfg.asset_type` after compatibility check."""
        compat: GPUCompatibilityReport = run_gpu_compatibility_test()
        if not compat.cuda_available:
            raise TrainingError(
                f"Cannot train LoRA without CUDA GPU. Diagnostics: {compat.diagnostics}"
            )

        train_cfg, records, _, plan = prepare_training_plan(
            runtime_cfg=runtime_cfg,
            project_root=self.project_root,
            use_sd15_fallback=False,
        )

        logger.info(
            "Starting SDXL LoRA training for '%s' (%d valid images, %d steps).",
            plan.adapter_name,
            plan.valid_image_count,
            plan.max_train_steps,
        )

        try:
            return self._run_sdxl_lora(train_cfg, records, plan, runtime_cfg)
        except Exception as exc:
            err_msg = str(exc)
            is_oom = "out of memory" in err_msg.lower()
            cleanup_memory()
            diag = (
                f"SDXL LoRA training failed for '{train_cfg.adapter_name}': {type(exc).__name__}: {err_msg}\n"
                f"Compatibility report: {compat.diagnostics}\n"
            )
            if is_oom:
                diag += (
                    "Recommended actions:\n"
                    "  1. Reduce aspect_buckets resolution in the training YAML.\n"
                    "  2. Ensure no other models are loaded in VRAM.\n"
                    "  3. To explicitly switch to the SD 1.5 fallback configuration, set ALLOW_SD15_FALLBACK = True.\n"
                )
            if not runtime_cfg.allow_sd15_fallback:
                raise TrainingError(
                    diag + "Silent model fallback is disabled (ALLOW_SD15_FALLBACK=False)."
                ) from exc

            logger.warning("Explicitly running SD 1.5 fallback training after SDXL error: %s", err_msg)
            return self._run_sd15_fallback_lora(train_cfg, records, plan, runtime_cfg)

    def _create_optimizer(self, params: Any, train_cfg: TrainingConfig) -> Tuple[Any, bool]:
        import torch  # type: ignore

        lr = float(train_cfg.training["learning_rate"])
        use_8bit = bool(train_cfg.training.get("use_8bit_adam", True))
        if use_8bit:
            try:
                import bitsandbytes as bnb  # type: ignore

                return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=1e-2), True
            except Exception as exc:
                logger.warning("8-bit AdamW unavailable (%s); using standard torch.optim.AdamW.", exc)
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-2), False

    def _run_sdxl_lora(
        self,
        train_cfg: TrainingConfig,
        records: List[ImageRecord],
        plan: TrainingPlan,
        runtime_cfg: RuntimeExecutionConfig,
    ) -> TrainingResult:
        import numpy as np  # type: ignore
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
        from diffusers import (  # type: ignore
            AutoencoderKL,
            DDPMScheduler,
            StableDiffusionXLPipeline,
            UNet2DConditionModel,
        )
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict  # type: ignore
        from safetensors.torch import load_file, save_file  # type: ignore
        from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer  # type: ignore

        device = torch.device("cuda")
        torch.manual_seed(int(train_cfg.training.get("seed", 42)))
        dtype = torch.float16 if train_cfg.training.get("mixed_precision", "fp16") == "fp16" else torch.float32
        local_only = runtime_cfg.model_source == "local"
        model_ref = (
            runtime_cfg.local_model_path
            if (local_only and runtime_cfg.local_model_path)
            else train_cfg.base_model_id
        )

        # Stage 1: Cache VAE latents & CLIP text embeddings, then unload VAE & text encoders before UNet training
        vae_ref = train_cfg.vae_fix_id if (train_cfg.vae_fix_id and not local_only) else model_ref
        vae_kwargs: Dict[str, Any] = {"torch_dtype": dtype, "local_files_only": local_only}
        if vae_ref == model_ref:
            vae_kwargs["subfolder"] = "vae"
        vae = AutoencoderKL.from_pretrained(vae_ref, **vae_kwargs).to(device)
        vae.requires_grad_(False)
        vae.eval()

        tok_1 = CLIPTokenizer.from_pretrained(model_ref, subfolder="tokenizer", local_files_only=local_only)
        tok_2 = CLIPTokenizer.from_pretrained(model_ref, subfolder="tokenizer_2", local_files_only=local_only)
        te_1 = CLIPTextModel.from_pretrained(model_ref, subfolder="text_encoder", torch_dtype=dtype, local_files_only=local_only).to(device)
        te_2 = CLIPTextModelWithProjection.from_pretrained(model_ref, subfolder="text_encoder_2", torch_dtype=dtype, local_files_only=local_only).to(device)
        te_1.requires_grad_(False)
        te_2.requires_grad_(False)
        te_1.eval()
        te_2.eval()

        cached_items: List[Dict[str, Any]] = []
        with torch.no_grad():
            for rec in records:
                with Image.open(rec.image_path) as raw_img:
                    prepped = preprocess_image_to_bucket(
                        raw_img,
                        rec.assigned_bucket,
                        center_crop=bool(train_cfg.dataset_preprocessing.get("center_crop_within_bucket", True)),
                    )
                arr = np.array(prepped).astype(np.float32) / 127.5 - 1.0
                pixel_tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
                latents = vae.encode(pixel_tensor).latent_dist.sample() * vae.config.scaling_factor
                latents = latents.detach().cpu()

                prompt_text = _format_caption(rec.caption, train_cfg.trigger_word)
                ids_1 = tok_1(prompt_text, padding="max_length", max_length=tok_1.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
                ids_2 = tok_2(prompt_text, padding="max_length", max_length=tok_2.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
                out_1 = te_1(ids_1, output_hidden_states=True)
                out_2 = te_2(ids_2, output_hidden_states=True)
                prompt_embeds = torch.cat([out_1.hidden_states[-2], out_2.hidden_states[-2]], dim=-1).detach().cpu()
                pooled_embeds = out_2[0].detach().cpu()

                cached_items.append(
                    {
                        "latents": latents,
                        "prompt_embeds": prompt_embeds,
                        "pooled_embeds": pooled_embeds,
                        "orig_size": (rec.width, rec.height),
                        "target_size": rec.assigned_bucket,
                    }
                )
                prepped.close()
                del pixel_tensor

        del vae, te_1, te_2
        cleanup_memory()

        # Stage 2: Load UNet + attach PEFT LoRA
        unet_kwargs: Dict[str, Any] = {
            "subfolder": "unet",
            "torch_dtype": dtype,
            "local_files_only": local_only,
        }
        if dtype == torch.float16 and not local_only:
            unet_kwargs["variant"] = "fp16"
        unet = UNet2DConditionModel.from_pretrained(model_ref, **unet_kwargs).to(device)
        resolved_revision = getattr(unet.config, "_commit_hash", None) or train_cfg.model_revision

        if train_cfg.training.get("gradient_checkpointing", True):
            unet.enable_gradient_checkpointing()

        lora_cfg = LoraConfig(
            r=int(train_cfg.lora["rank"]),
            lora_alpha=int(train_cfg.lora["alpha"]),
            lora_dropout=float(train_cfg.lora.get("dropout", 0.05)),
            init_lora_weights="gaussian",
            target_modules=list(train_cfg.lora["target_modules"]),
        )
        unet = get_peft_model(unet, lora_cfg)
        unet.train()

        start_step = 0
        if plan.resume_checkpoint:
            ckpt_file = Path(plan.resume_checkpoint) / "pytorch_lora_weights.safetensors"
            if not ckpt_file.exists():
                raise TrainingError(f"Checkpoint weights not found: {ckpt_file}")
            state = load_file(str(ckpt_file))
            set_peft_model_state_dict(unet, state)
            state_meta_path = Path(plan.resume_checkpoint) / "training_state.json"
            if state_meta_path.exists():
                start_step = int(json.loads(state_meta_path.read_text(encoding="utf-8")).get("global_step", 0))
            logger.info("Resumed LoRA weights from %s at step %d.", ckpt_file, start_step)

        trainable_params = [p for p in unet.parameters() if p.requires_grad]
        optimizer, used_8bit = self._create_optimizer(trainable_params, train_cfg)
        noise_scheduler = DDPMScheduler.from_pretrained(model_ref, subfolder="scheduler", local_files_only=local_only)

        grad_accum = int(train_cfg.training["gradient_accumulation_steps"])
        max_steps = plan.max_train_steps
        warmup_steps = int(train_cfg.training.get("lr_warmup_steps", 50))
        base_lr = float(train_cfg.training["learning_rate"])
        noise_offset = float(train_cfg.training.get("noise_offset", 0.0))
        ckpt_interval = int(train_cfg.training.get("checkpointing_steps", 250))

        def lr_lambda(step_idx: int) -> float:
            if step_idx < warmup_steps and warmup_steps > 0:
                return float(step_idx + 1) / float(warmup_steps)
            progress = min(1.0, float(step_idx - warmup_steps) / float(max(1, max_steps - warmup_steps)))
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.cuda.amp.GradScaler(enabled=(dtype == torch.float16))

        output_dir = Path(plan.output_dir)
        checkpoint_root = Path(plan.checkpoint_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_root.mkdir(parents=True, exist_ok=True)

        loss_history: List[Dict[str, Any]] = []
        torch.cuda.reset_peak_memory_stats()
        t_start = time.perf_counter()
        global_step = start_step
        data_idx = 0

        while global_step < max_steps:
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(grad_accum):
                sample = cached_items[data_idx % len(cached_items)]
                data_idx += 1

                latents = sample["latents"].to(device=device, dtype=dtype)
                noise = torch.randn_like(latents)
                if noise_offset > 0:
                    noise = noise + noise_offset * torch.randn(
                        (latents.shape[0], latents.shape[1], 1, 1),
                        device=device,
                        dtype=dtype,
                    )
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=device,
                    dtype=torch.long,
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                prompt_embeds = sample["prompt_embeds"].to(device=device, dtype=dtype)
                pooled_embeds = sample["pooled_embeds"].to(device=device, dtype=dtype)
                time_ids = _compute_sdxl_time_ids(
                    sample["orig_size"], (0, 0), sample["target_size"], device=device, dtype=dtype
                )

                with torch.cuda.amp.autocast(enabled=(dtype == torch.float16)):
                    model_pred = unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=prompt_embeds,
                        added_cond_kwargs={"text_embeds": pooled_embeds, "time_ids": time_ids},
                    ).sample
                    loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean") / grad_accum

                scaler.scale(loss).backward()
                accum_loss += float(loss.detach().item())

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, float(train_cfg.training.get("max_grad_norm", 1.0)))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1

            loss_history.append(
                {
                    "step": global_step,
                    "loss": round(accum_loss, 6),
                    "lr": round(scheduler.get_last_lr()[0], 8),
                    "vram_allocated_mb": get_primary_vram_mb().get("allocated_mb"),
                }
            )

            if global_step % 25 == 0 or global_step == max_steps:
                logger.info(
                    "[%s] Step %d/%d | loss=%.5f | lr=%.2e",
                    train_cfg.adapter_name,
                    global_step,
                    max_steps,
                    accum_loss,
                    scheduler.get_last_lr()[0],
                )

            if ckpt_interval > 0 and (global_step % ckpt_interval == 0) and global_step < max_steps:
                ckpt_dir = checkpoint_root / f"checkpoint-{global_step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                lora_state = get_peft_model_state_dict(unet)
                save_file(lora_state, str(ckpt_dir / "pytorch_lora_weights.safetensors"))
                (ckpt_dir / "training_state.json").write_text(
                    json.dumps({"global_step": global_step, "loss": accum_loss}, indent=2),
                    encoding="utf-8",
                )

        total_duration = round(time.perf_counter() - t_start, 4)
        peak_vram = get_primary_vram_mb().get("max_allocated_mb")
        steps_ran = max(1, global_step - start_step)
        steps_per_sec = round(steps_ran / max(0.001, total_duration), 4)

        # Export final adapter in Diffusers-compatible safetensors format
        unwrapped_lora = get_peft_model_state_dict(unet)
        # Convert PEFT keys to Diffusers UNet LoRA format cleanly via save_lora_weights
        unet_lora_dict = {f"unet.{k}": v.detach().cpu() for k, v in unwrapped_lora.items()}
        final_weights_path = output_dir / "pytorch_lora_weights.safetensors"
        StableDiffusionXLPipeline.save_lora_weights(
            save_directory=str(output_dir),
            unet_lora_layers=unet_lora_dict,
            safe_serialization=True,
        )

        del unet, optimizer, scheduler, scaler, cached_items
        cleanup_memory()

        val_images = self._generate_validation_samples(
            train_cfg=train_cfg,
            adapter_dir=output_dir,
            model_ref=model_ref,
            local_only=local_only,
            dtype=dtype,
        )

        losses = [entry["loss"] for entry in loss_history]
        result = TrainingResult(
            adapter_name=train_cfg.adapter_name,
            asset_type=train_cfg.asset_type,
            base_model_id=train_cfg.base_model_id,
            model_revision=resolved_revision,
            used_sd15_fallback=False,
            total_steps_completed=global_step,
            final_loss=losses[-1] if losses else None,
            mean_loss=round(sum(losses) / len(losses), 6) if losses else None,
            steps_per_second=steps_per_sec,
            total_duration_sec=total_duration,
            peak_vram_mb=peak_vram,
            adapter_weights_path=str(final_weights_path),
            metadata_path="",
            loss_history_path="",
            validation_images=val_images,
        )
        meta_payload = result.to_dict()
        meta_payload["used_8bit_adam"] = used_8bit
        meta_payload["completed_utc"] = datetime.now(timezone.utc).isoformat()
        meta_path, loss_path = _save_training_artifacts_meta(output_dir, train_cfg, meta_payload, loss_history)
        result.metadata_path = str(meta_path)
        result.loss_history_path = str(loss_path)
        return result

    def _generate_validation_samples(
        self,
        train_cfg: TrainingConfig,
        adapter_dir: Path,
        model_ref: str,
        local_only: bool,
        dtype: Any,
    ) -> List[str]:
        """Generate quick post-training validation previews one at a time and release VRAM."""
        import torch  # type: ignore
        from diffusers import StableDiffusionXLPipeline  # type: ignore

        val_cfg = train_cfg.validation
        prompts = list(val_cfg.get("prompts", []))
        if not prompts:
            return []

        val_dir = train_cfg.resolve_path(train_cfg.validation_output_dir)
        val_dir.mkdir(parents=True, exist_ok=True)
        saved: List[str] = []

        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_ref,
            torch_dtype=dtype,
            use_safetensors=True,
            local_files_only=local_only,
        ).to("cuda")
        pipe.enable_vae_slicing()
        pipe.load_lora_weights(str(adapter_dir), weight_name="pytorch_lora_weights.safetensors")

        try:
            for idx, prompt in enumerate(prompts):
                gen = torch.Generator(device="cuda").manual_seed(42 + idx)
                img = pipe(
                    prompt=prompt,
                    negative_prompt=val_cfg.get("negative_prompt", ""),
                    num_inference_steps=int(val_cfg.get("num_inference_steps", 24)),
                    guidance_scale=float(val_cfg.get("guidance_scale", 7.0)),
                    width=int(val_cfg.get("width", 1024)),
                    height=int(val_cfg.get("height", 576)),
                    generator=gen,
                ).images[0]
                out_file = val_dir / f"validation_{idx + 1}.jpg"
                img.convert("RGB").save(out_file, format="JPEG", quality=85)
                img.close()
                saved.append(str(out_file))
                cleanup_memory()
        finally:
            del pipe
            cleanup_memory()
        return saved

    def _run_sd15_fallback_lora(
        self,
        train_cfg: TrainingConfig,
        records: List[ImageRecord],
        plan: TrainingPlan,
        runtime_cfg: RuntimeExecutionConfig,
    ) -> TrainingResult:
        """Explicitly opted-in SD 1.5 LoRA training fallback when SDXL cannot fit on GPU."""
        import numpy as np  # type: ignore
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
        from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel  # type: ignore
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict  # type: ignore
        from transformers import CLIPTextModel, CLIPTokenizer  # type: ignore

        fb = train_cfg.sd15_fallback
        fb_model = str(fb.get("base_model_id", "stable-diffusion-v1-5/stable-diffusion-v1-5"))
        fb_buckets = [(int(w), int(h)) for w, h in fb.get("aspect_buckets", [(512, 512)])]
        device = torch.device("cuda")
        dtype = torch.float16

        vae = AutoencoderKL.from_pretrained(fb_model, subfolder="vae", torch_dtype=dtype).to(device)
        tok = CLIPTokenizer.from_pretrained(fb_model, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(fb_model, subfolder="text_encoder", torch_dtype=dtype).to(device)
        vae.requires_grad_(False)
        te.requires_grad_(False)

        cached: List[Dict[str, Any]] = []
        with torch.no_grad():
            for rec in records:
                from traya_studio.dataset import select_aspect_bucket

                bucket = select_aspect_bucket(rec.width, rec.height, fb_buckets)
                with Image.open(rec.image_path) as raw_img:
                    prepped = preprocess_image_to_bucket(raw_img, bucket, center_crop=True)
                arr = np.array(prepped).astype(np.float32) / 127.5 - 1.0
                px = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
                latents = (vae.encode(px).latent_dist.sample() * vae.config.scaling_factor).detach().cpu()
                ids = tok(
                    _format_caption(rec.caption, train_cfg.trigger_word),
                    padding="max_length",
                    max_length=tok.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(device)
                embeds = te(ids)[0].detach().cpu()
                cached.append({"latents": latents, "embeds": embeds})
                prepped.close()

        del vae, te
        cleanup_memory()

        unet = UNet2DConditionModel.from_pretrained(fb_model, subfolder="unet", torch_dtype=dtype).to(device)
        unet.enable_gradient_checkpointing()
        unet = get_peft_model(
            unet,
            LoraConfig(
                r=int(fb.get("lora_rank", 16)),
                lora_alpha=int(fb.get("lora_alpha", 16)),
                target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            ),
        )
        optimizer, used_8bit = self._create_optimizer([p for p in unet.parameters() if p.requires_grad], train_cfg)
        scheduler_ddpm = DDPMScheduler.from_pretrained(fb_model, subfolder="scheduler")
        scaler = torch.cuda.amp.GradScaler(enabled=True)

        grad_accum = int(fb.get("gradient_accumulation_steps", 4))
        max_steps = min(plan.max_train_steps, int(fb.get("max_train_steps", 1000)))
        loss_history: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        idx = 0

        for step in range(1, max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            accum = 0.0
            for _ in range(grad_accum):
                item = cached[idx % len(cached)]
                idx += 1
                latents = item["latents"].to(device=device, dtype=dtype)
                noise = torch.randn_like(latents)
                ts = torch.randint(0, scheduler_ddpm.config.num_train_timesteps, (1,), device=device, dtype=torch.long)
                noisy = scheduler_ddpm.add_noise(latents, noise, ts)
                with torch.cuda.amp.autocast(enabled=True):
                    pred = unet(noisy, ts, encoder_hidden_states=item["embeds"].to(device=device, dtype=dtype)).sample
                    loss = F.mse_loss(pred.float(), noise.float()) / grad_accum
                scaler.scale(loss).backward()
                accum += float(loss.detach().item())
            scaler.step(optimizer)
            scaler.update()
            loss_history.append({"step": step, "loss": round(accum, 6)})

        duration = round(time.perf_counter() - t0, 4)
        output_dir = Path(plan.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        lora_dict = {f"unet.{k}": v.detach().cpu() for k, v in get_peft_model_state_dict(unet).items()}
        StableDiffusionPipeline.save_lora_weights(save_directory=str(output_dir), unet_lora_layers=lora_dict)

        del unet, optimizer, scaler, cached
        cleanup_memory()

        losses = [x["loss"] for x in loss_history]
        result = TrainingResult(
            adapter_name=train_cfg.adapter_name,
            asset_type=train_cfg.asset_type,
            base_model_id=fb_model,
            model_revision=None,
            used_sd15_fallback=True,
            total_steps_completed=max_steps,
            final_loss=losses[-1] if losses else None,
            mean_loss=round(sum(losses) / len(losses), 6) if losses else None,
            steps_per_second=round(max_steps / max(0.001, duration), 4),
            total_duration_sec=duration,
            peak_vram_mb=get_primary_vram_mb().get("max_allocated_mb"),
            adapter_weights_path=str(output_dir / "pytorch_lora_weights.safetensors"),
            metadata_path="",
            loss_history_path="",
        )
        meta_payload = result.to_dict()
        meta_payload["used_8bit_adam"] = used_8bit
        meta_payload["completed_utc"] = datetime.now(timezone.utc).isoformat()
        meta_path, loss_path = _save_training_artifacts_meta(output_dir, train_cfg, meta_payload, loss_history)
        result.metadata_path = str(meta_path)
        result.loss_history_path = str(loss_path)
        return result
