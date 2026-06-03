import argparse
import csv
import gc
import json
import re
import time
from datetime import datetime
from pathlib import Path

import torch
from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    LCMScheduler,
    PNDMScheduler,
    StableDiffusionPipeline,
)


BASELINE_SCHEDULERS = {
    "pndm": PNDMScheduler,
    "ddim": DDIMScheduler,
    "euler": EulerDiscreteScheduler,
    "dpm": DPMSolverMultistepScheduler,
}


DEFAULT_PROMPTS = [
    {
        "id": "portrait",
        "category": "portrait",
        "prompt": "a realistic portrait photo of a young scientist wearing a white lab coat in a modern laboratory, natural skin texture, soft studio lighting, sharp focus",
        "negative_prompt": "low quality, blurry, distorted face, bad anatomy, extra fingers, watermark, text",
    },
    {
        "id": "animal",
        "category": "animal",
        "prompt": "a red fox sitting in fresh snow in a quiet pine forest, detailed fur, natural wildlife photography, shallow depth of field",
        "negative_prompt": "low quality, blurry, deformed animal, extra legs, cartoon, watermark, text",
    },
    {
        "id": "landscape",
        "category": "landscape",
        "prompt": "a wide mountain valley at sunrise with a clear river, golden light on snowy peaks, realistic landscape photography, high detail",
        "negative_prompt": "low quality, blurry, oversaturated, noisy, distorted horizon, watermark, text",
    },
    {
        "id": "complex_scene",
        "category": "complex_scene",
        "prompt": "a busy futuristic city street at night with pedestrians, neon signs, rain reflections, flying vehicles, detailed architecture, cinematic realism",
        "negative_prompt": "low quality, blurry, messy composition, unreadable text, distorted buildings, watermark",
    },
    {
        "id": "bright_image",
        "category": "extreme_bright",
        "prompt": "a bright white minimalist kitchen filled with strong morning sunlight, clean marble surfaces, reflective metal details, high key photography",
        "negative_prompt": "low quality, blurry, dark, underexposed, dirty surfaces, watermark, text",
    },
    {
        "id": "dark_image",
        "category": "extreme_dark",
        "prompt": "a dark medieval library lit only by a few candles, deep shadows, old wooden shelves, mysterious atmosphere, realistic low key photography",
        "negative_prompt": "low quality, blurry, overexposed, flat lighting, noisy, watermark, text",
    },
    {
        "id": "multi_object",
        "category": "multi_object",
        "prompt": "a wooden table with a red apple, a blue ceramic cup, a silver key, an open notebook, and a small green plant, realistic still life photography",
        "negative_prompt": "low quality, blurry, missing objects, extra objects, distorted shapes, watermark, text",
    },
]


CSV_FIELDS = [
    "experiment_name",
    "run_id",
    "mode",
    "prompt_id",
    "category",
    "prompt",
    "negative_prompt",
    "seed",
    "steps",
    "scheduler",
    "guidance_scale",
    "lora_scale",
    "width",
    "height",
    "dtype",
    "device",
    "success",
    "elapsed_seconds",
    "peak_allocated_gb",
    "peak_reserved_gb",
    "allocated_after_gb",
    "reserved_after_gb",
    "image_path",
    "json_path",
    "error",
    "created_at",
]


def parse_int_list(text):
    values = []
    for part in text.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one integer.")
    return values


def parse_mode_list(text):
    values = []
    for part in text.split(","):
        part = part.strip()
        if part:
            if part not in {"baseline", "lcm_lora"}:
                raise argparse.ArgumentTypeError("Modes must be baseline,lcm_lora or one of them.")
            values.append(part)
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one mode.")
    return values


def parse_args():
    parser = argparse.ArgumentParser(description="Batch compare SD1.5 baseline and SD1.5 + LCM-LoRA.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/data4/songxinshuai/models/sd15/stable-diffusion-v1-5",
        help="Local SD1.5 model directory containing model_index.json.",
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        default="/data4/songxinshuai/models/lora/lcm-lora-sdv1-5",
        help="Local LCM-LoRA directory or safetensors file.",
    )
    parser.add_argument(
        "--lora-weight-name",
        type=str,
        default="pytorch_lora_weights.safetensors",
        help="LoRA weight file name when --lora-path is a directory.",
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        default="prompts/stage4_prompts.json",
        help="JSON list containing id, category, prompt, and negative_prompt fields.",
    )
    parser.add_argument("--experiment-name", type=str, default="stage4_compare", help="Name used for output folders.")
    parser.add_argument("--modes", type=parse_mode_list, default=["baseline", "lcm_lora"], help="baseline,lcm_lora")
    parser.add_argument("--baseline-steps", type=parse_int_list, default=[50, 20, 8, 4], help="Comma-separated steps.")
    parser.add_argument("--lcm-steps", type=parse_int_list, default=[2, 4, 8], help="Comma-separated steps.")
    parser.add_argument("--seeds", type=parse_int_list, default=[1234, 2024, 3407], help="Comma-separated seeds.")
    parser.add_argument("--prompt-limit", type=int, default=None, help="Use only the first N prompts for a smoke test.")
    parser.add_argument("--baseline-scheduler", choices=sorted(BASELINE_SCHEDULERS), default="pndm")
    parser.add_argument("--baseline-guidance-scale", type=float, default=7.5)
    parser.add_argument("--lcm-guidance-scale", type=float, default=1.0)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--dtype", choices=["fp16", "fp32", "bf16"], default="fp16")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index after CUDA_VISIBLE_DEVICES remapping.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference for debugging only.")
    parser.add_argument("--attention-slicing", action="store_true", help="Reduce VRAM at the cost of speed.")
    parser.add_argument("--warmup", type=int, default=0, help="Warmup generations per mode, not written to CSV.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate images even if JSON already exists.")
    parser.add_argument("--show-progress", action="store_true", help="Show Diffusers per-step progress bars.")
    parser.add_argument("--output-root", type=str, default="outputs/batch")
    parser.add_argument("--csv-dir", type=str, default="results/csv")
    return parser.parse_args()


def slugify(text, max_len=80):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:max_len] or "text"


def dtype_from_name(name, device):
    if device.type == "cpu":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def gb(num_bytes):
    if num_bytes is None:
        return None
    return num_bytes / 1024**3


def load_prompts(path):
    path = Path(path)
    if not path.exists():
        return DEFAULT_PROMPTS

    with path.open("r", encoding="utf-8") as f:
        prompts = json.load(f)

    required = {"id", "category", "prompt", "negative_prompt"}
    for item in prompts:
        missing = required - set(item)
        if missing:
            raise ValueError(f"Prompt entry is missing fields {sorted(missing)}: {item}")
    return prompts


def resolve_lora(lora_path_text, weight_name):
    lora_path = Path(lora_path_text)
    if lora_path.is_file():
        return lora_path, None

    weight_path = lora_path / weight_name
    if not weight_path.exists():
        raise FileNotFoundError(f"Cannot find LoRA weight file: {weight_path}")
    return lora_path, weight_name


def get_device(args):
    if args.cpu:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use --cpu only for debugging, not for GPU benchmark results.")
    return torch.device(f"cuda:{args.gpu}")


def memory_snapshot(device):
    if device.type != "cuda":
        return {
            "allocated_after_gb": None,
            "reserved_after_gb": None,
            "peak_allocated_gb": None,
            "peak_reserved_gb": None,
        }
    return {
        "allocated_after_gb": gb(torch.cuda.memory_allocated(device)),
        "reserved_after_gb": gb(torch.cuda.memory_reserved(device)),
        "peak_allocated_gb": gb(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_gb": gb(torch.cuda.max_memory_reserved(device)),
    }


def build_pipe(args, device, mode):
    model_path = Path(args.model_path)
    if not (model_path / "model_index.json").exists():
        raise FileNotFoundError(f"Cannot find model_index.json in {model_path}")

    pipe = StableDiffusionPipeline.from_pretrained(
        str(model_path),
        torch_dtype=dtype_from_name(args.dtype, device),
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    )

    if mode == "baseline":
        pipe.scheduler = BASELINE_SCHEDULERS[args.baseline_scheduler].from_config(pipe.scheduler.config)
    elif mode == "lcm_lora":
        lora_path, lora_weight_name = resolve_lora(args.lora_path, args.lora_weight_name)
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        if lora_weight_name is None:
            pipe.load_lora_weights(str(lora_path))
        else:
            pipe.load_lora_weights(str(lora_path), weight_name=lora_weight_name)
        pipe.fuse_lora(lora_scale=args.lora_scale)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=not args.show_progress)
    if args.attention_slicing:
        pipe.enable_attention_slicing()
    return pipe


def run_warmup(pipe, args, device, mode):
    if args.warmup <= 0:
        return

    steps = min(args.baseline_steps if mode == "baseline" else args.lcm_steps)
    guidance_scale = args.baseline_guidance_scale if mode == "baseline" else args.lcm_guidance_scale
    generator_device = device.type if device.type == "cuda" else "cpu"

    for i in range(args.warmup):
        generator = torch.Generator(device=generator_device).manual_seed(900000 + i)
        with torch.inference_mode():
            _ = pipe(
                prompt="a simple warmup image",
                negative_prompt="low quality, blurry",
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                width=args.width,
                height=args.height,
                generator=generator,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def make_paths(args, mode, prompt_item, seed, steps):
    output_dir = Path(args.output_root) / args.experiment_name / mode / prompt_item["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{mode}_{prompt_item['id']}_{steps}steps_seed{seed}"
    return output_dir / f"{stem}.png", output_dir / f"{stem}.json"


def existing_row(json_path):
    with json_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    row = {field: metadata.get(field) for field in CSV_FIELDS}
    memory = metadata.get("memory") or {}
    row["peak_allocated_gb"] = memory.get("peak_allocated_gb")
    row["peak_reserved_gb"] = memory.get("peak_reserved_gb")
    row["allocated_after_gb"] = memory.get("allocated_after_gb")
    row["reserved_after_gb"] = memory.get("reserved_after_gb")
    return row


def run_one(pipe, args, device, mode, prompt_item, seed, steps, run_id):
    image_path, json_path = make_paths(args, mode, prompt_item, seed, steps)

    if json_path.exists() and image_path.exists() and not args.overwrite:
        row = existing_row(json_path)
        row["run_id"] = run_id
        return row

    generator_device = device.type if device.type == "cuda" else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    guidance_scale = args.baseline_guidance_scale if mode == "baseline" else args.lcm_guidance_scale
    scheduler = args.baseline_scheduler if mode == "baseline" else "lcm"
    created_at = datetime.now().isoformat(timespec="seconds")

    row = {
        "experiment_name": args.experiment_name,
        "run_id": run_id,
        "mode": mode,
        "prompt_id": prompt_item["id"],
        "category": prompt_item["category"],
        "prompt": prompt_item["prompt"],
        "negative_prompt": prompt_item["negative_prompt"],
        "seed": seed,
        "steps": steps,
        "scheduler": scheduler,
        "guidance_scale": guidance_scale,
        "lora_scale": args.lora_scale if mode == "lcm_lora" else None,
        "width": args.width,
        "height": args.height,
        "dtype": args.dtype if device.type == "cuda" else "fp32",
        "device": str(device),
        "success": False,
        "elapsed_seconds": None,
        "peak_allocated_gb": None,
        "peak_reserved_gb": None,
        "allocated_after_gb": None,
        "reserved_after_gb": None,
        "image_path": str(image_path),
        "json_path": str(json_path),
        "error": "",
        "created_at": created_at,
    }

    try:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        start = time.perf_counter()
        with torch.inference_mode():
            result = pipe(
                prompt=prompt_item["prompt"],
                negative_prompt=prompt_item["negative_prompt"],
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                width=args.width,
                height=args.height,
                generator=generator,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start

        result.images[0].save(image_path)
        memory = memory_snapshot(device)

        row["success"] = True
        row["elapsed_seconds"] = elapsed
        row["peak_allocated_gb"] = memory["peak_allocated_gb"]
        row["peak_reserved_gb"] = memory["peak_reserved_gb"]
        row["allocated_after_gb"] = memory["allocated_after_gb"]
        row["reserved_after_gb"] = memory["reserved_after_gb"]

    except Exception as exc:
        memory = memory_snapshot(device)
        row["error"] = repr(exc)
        row["peak_allocated_gb"] = memory["peak_allocated_gb"]
        row["peak_reserved_gb"] = memory["peak_reserved_gb"]
        row["allocated_after_gb"] = memory["allocated_after_gb"]
        row["reserved_after_gb"] = memory["reserved_after_gb"]

    metadata = dict(row)
    metadata["model_path"] = args.model_path
    metadata["lora_path"] = args.lora_path if mode == "lcm_lora" else None
    metadata["lora_weight_name"] = args.lora_weight_name if mode == "lcm_lora" else None
    metadata["memory"] = {
        "allocated_after_gb": row["allocated_after_gb"],
        "reserved_after_gb": row["reserved_after_gb"],
        "peak_allocated_gb": row["peak_allocated_gb"],
        "peak_reserved_gb": row["peak_reserved_gb"],
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return row


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in CSV_FIELDS})


def count_jobs(prompts, args):
    total = 0
    if "baseline" in args.modes:
        total += len(prompts) * len(args.seeds) * len(args.baseline_steps)
    if "lcm_lora" in args.modes:
        total += len(prompts) * len(args.seeds) * len(args.lcm_steps)
    return total


def main():
    args = parse_args()
    prompts = load_prompts(args.prompts_file)
    if args.prompt_limit is not None:
        prompts = prompts[: args.prompt_limit]

    device = get_device(args)
    csv_path = Path(args.csv_dir) / f"{args.experiment_name}.csv"
    rows = []
    total = count_jobs(prompts, args)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    done = 0

    print(f"Experiment: {args.experiment_name}")
    print(f"Device: {device}")
    print(f"Prompts: {len(prompts)}, seeds: {args.seeds}")
    print(f"Modes: {args.modes}")
    print(f"Total images: {total}")
    print(f"CSV: {csv_path}")

    for mode in args.modes:
        print(f"\nLoading pipeline for mode={mode}")
        pipe = build_pipe(args, device, mode)
        run_warmup(pipe, args, device, mode)

        steps_list = args.baseline_steps if mode == "baseline" else args.lcm_steps
        for prompt_item in prompts:
            for seed in args.seeds:
                for steps in steps_list:
                    done += 1
                    print(
                        f"[{done}/{total}] mode={mode} prompt={prompt_item['id']} "
                        f"seed={seed} steps={steps}"
                    )
                    row = run_one(pipe, args, device, mode, prompt_item, seed, steps, run_id)
                    rows.append(row)
                    write_csv(csv_path, rows)
                    if row["success"]:
                        print(
                            f"  ok time={float(row['elapsed_seconds']):.3f}s "
                            f"peak={row['peak_allocated_gb']} GB"
                        )
                    else:
                        print(f"  failed error={row['error']}")

        del pipe
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(csv_path, rows)
    success_count = sum(1 for row in rows if row.get("success") is True)
    print(f"\nDone. Success: {success_count}/{len(rows)}")
    print(f"CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
