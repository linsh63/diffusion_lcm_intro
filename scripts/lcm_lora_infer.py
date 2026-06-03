import argparse
import gc
import json
import re
import time
from datetime import datetime
from pathlib import Path

import torch
from diffusers import LCMScheduler, StableDiffusionPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Run SD1.5 + LCM-LoRA inference and save image plus metadata.")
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
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt.")
    parser.add_argument("--negative-prompt", type=str, default="", help="Negative prompt.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--steps", type=int, default=4, help="Number of denoising steps, typically 2, 4, or 8 for LCM.")
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
        help="LCM-LoRA usually uses 1.0. Values above 1.0 enable stronger classifier-free guidance.",
    )
    parser.add_argument("--lora-scale", type=float, default=1.0, help="Scale used when fusing LoRA weights.")
    parser.add_argument("--width", type=int, default=512, help="Generated image width.")
    parser.add_argument("--height", type=int, default=512, help="Generated image height.")
    parser.add_argument("--dtype", choices=["fp16", "fp32", "bf16"], default="fp16", help="Inference dtype.")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    parser.add_argument("--attention-slicing", action="store_true", help="Enable attention slicing to reduce VRAM.")
    parser.add_argument("--no-fuse-lora", action="store_true", help="Keep LoRA unfused instead of merging it into UNet layers.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/lcm_lora",
        help="Directory for generated images and JSON metadata.",
    )
    return parser.parse_args()


def slugify(text, max_len=60):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:max_len] or "prompt"


def dtype_from_name(name, device):
    if device.type == "cpu":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def gb(num_bytes):
    return num_bytes / 1024**3


def resolve_lora(args):
    lora_path = Path(args.lora_path)
    if lora_path.is_file():
        return lora_path, None

    weight_path = lora_path / args.lora_weight_name
    if not weight_path.exists():
        raise FileNotFoundError(
            f"Cannot find LoRA weight file: {weight_path}. "
            "Please check --lora-path and --lora-weight-name."
        )
    return lora_path, args.lora_weight_name


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.steps not in (2, 4, 8):
        print(f"Warning: LCM-LoRA is usually tested with 2, 4, or 8 steps. Current --steps={args.steps}.")

    if not (model_path / "model_index.json").exists():
        raise FileNotFoundError(
            f"Cannot find model_index.json in {model_path}. "
            "Please check whether SD1.5 was downloaded into the expected directory."
        )

    lora_path, lora_weight_name = resolve_lora(args)

    if args.cpu:
        device = torch.device("cpu")
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use --cpu only for debugging, not for GPU benchmark results.")
    else:
        device = torch.device(f"cuda:{args.gpu}")

    torch_dtype = dtype_from_name(args.dtype, device)
    generator_device = device.type if device.type == "cuda" else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(args.seed)

    pipe = StableDiffusionPipeline.from_pretrained(
        str(model_path),
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    )
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

    if lora_weight_name is None:
        pipe.load_lora_weights(str(lora_path))
    else:
        pipe.load_lora_weights(str(lora_path), weight_name=lora_weight_name)

    fused_lora = not args.no_fuse_lora
    if fused_lora:
        pipe.fuse_lora(lora_scale=args.lora_scale)

    pipe = pipe.to(device)

    if args.attention_slicing:
        pipe.enable_attention_slicing()

    gc.collect()
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    result = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        width=args.width,
        height=args.height,
        generator=generator,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    image = result.images[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"lcm_lora_{args.steps}steps_seed{args.seed}_{slugify(args.prompt)}_{timestamp}"
    image_path = output_dir / f"{stem}.png"
    json_path = output_dir / f"{stem}.json"
    image.save(image_path)

    if device.type == "cuda":
        memory = {
            "allocated_after_gb": gb(torch.cuda.memory_allocated(device)),
            "reserved_after_gb": gb(torch.cuda.memory_reserved(device)),
            "peak_allocated_gb": gb(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_gb": gb(torch.cuda.max_memory_reserved(device)),
        }
    else:
        memory = {
            "allocated_after_gb": None,
            "reserved_after_gb": None,
            "peak_allocated_gb": None,
            "peak_reserved_gb": None,
        }

    metadata = {
        "mode": "lcm_lora",
        "model_path": str(model_path),
        "lora_path": str(lora_path),
        "lora_weight_name": lora_weight_name,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "seed": args.seed,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "lora_scale": args.lora_scale,
        "fused_lora": fused_lora,
        "width": args.width,
        "height": args.height,
        "scheduler": "lcm",
        "dtype": args.dtype if device.type == "cuda" else "fp32",
        "device": str(device),
        "attention_slicing": args.attention_slicing,
        "elapsed_seconds": elapsed,
        "memory": memory,
        "image_path": str(image_path),
        "json_path": str(json_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Saved image: {image_path}")
    print(f"Saved metadata: {json_path}")
    print(f"Elapsed: {elapsed:.3f} s")
    if device.type == "cuda":
        print(f"Peak allocated VRAM: {memory['peak_allocated_gb']:.3f} GB")
        print(f"Peak reserved VRAM: {memory['peak_reserved_gb']:.3f} GB")


if __name__ == "__main__":
    main()
