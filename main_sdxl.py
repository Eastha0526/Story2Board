import argparse

import os
from pathlib import Path

import torch
from story2board_pipeline_xl import Story2BoardPipelineXL
from attention_store import AttentionStore
from story2board_transformer_xl import Story2BoardTransformerXL
from diffusers import (
    EulerAncestralDiscreteScheduler,
    DDIMScheduler, 
    DPMSolverMultistepScheduler,
    DPMSolverSinglestepScheduler
)

def save_storyboard_panels(images, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    def split_image(image):
        width, height = image.size
        top_half = image.crop((0, 0, width, height // 2))
        bottom_half = image.crop((0, height // 2, width, height))
        return top_half, bottom_half

    panel_index = 0

    for i, image in enumerate(images):
        top, bottom = split_image(image)
        panels = [top, bottom] if i == 0 else [bottom]

        for panel in panels:
            filename = f"image_{panel_index}.png"
            path = os.path.join(output_dir, filename)
            panel.save(path)
            print(f"Saved panel at: {path}")
            panel_index += 1


def run_mutual_story(
    prompts, 
    seed, 
    guidance, 
    n_diff_steps,
    same_noise,
    ravm_mixing_coef,
    first_mixing_block,
    last_mixing_block,
    first_mixing_denoising_step,
    last_mixing_denoising_step,
    dtype,
    height=1024,
    width=1024,
    scheduler='euler_a',
    prediction_type='epsilon',
    device=0,
):
    # Load SDXL model from single file
    # model_path = "/data4/ComfyUI/models/checkpoints/Illustrious-XL-v3.0.safetensors"
    model_path = "/data4/ComfyUI/models/checkpoints/v35-0727-vpred_00001_.safetensors"
    
    # Create custom Story2Board pipeline for SDXL from single file
    pipe = Story2BoardPipelineXL.from_single_file(
        model_path,
        torch_dtype=dtype,
        first_mixing_block=first_mixing_block,
        last_mixing_block=last_mixing_block,
        first_mixing_denoising_step=first_mixing_denoising_step,
        last_mixing_denoising_step=last_mixing_denoising_step,
    )
    
    # Replace the UNet with our custom Story2Board transformer first
    s2b_transformer = Story2BoardTransformerXL(**pipe.unet.config)
    s2b_transformer.load_state_dict(pipe.unet.state_dict())
    pipe.unet = s2b_transformer
    
    # Configure scheduler based on user choice and prediction type
    scheduler_config = pipe.scheduler.config
    scheduler_config["prediction_type"] = prediction_type
    
    if scheduler == 'euler_a':
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(scheduler_config)
    elif scheduler == 'ddim':
        pipe.scheduler = DDIMScheduler.from_config(scheduler_config)
    elif scheduler == 'dpm_solver':
        pipe.scheduler = DPMSolverSinglestepScheduler.from_config(scheduler_config)
    elif scheduler == 'dpm_solver_multistep':
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(scheduler_config)
    
    print(f"Using scheduler: {scheduler} with prediction_type: {prediction_type}")
    
    # Convert device to proper format for pipeline operations
    if isinstance(device, int) and torch.cuda.is_available():
        device_torch = f"cuda:{device}"
        device_str = "cuda"
    elif device == "cpu" or not torch.cuda.is_available():
        device_torch = "cpu"
        device_str = "cpu"
    else:
        device_torch = str(device)
        device_str = str(device).split(':')[0]  # Extract 'cuda' from 'cuda:0'
    
    # Ensure all components are on the correct device and dtype
    pipe = pipe.to(device=device_torch, dtype=dtype)
    
    # Explicitly move all components to ensure they're on the right device
    pipe.vae = pipe.vae.to(device=device_torch, dtype=dtype)
    pipe.text_encoder = pipe.text_encoder.to(device=device_torch, dtype=dtype) 
    pipe.text_encoder_2 = pipe.text_encoder_2.to(device=device_torch, dtype=dtype)
    pipe.unet = pipe.unet.to(device=device_torch, dtype=dtype)
    
    print(f"Pipeline device: {device}")
    print(f"VAE device: {next(pipe.vae.parameters()).device}")
    print(f"UNet device: {next(pipe.unet.parameters()).device}")
    
    # Calculate dimensions for SDXL
    # For SDXL with 1024x1024 images, the actual latent resolution depends on the layer
    # Start with a more reasonable estimate based on actual attention dimensions
    # We'll use a smaller dimension that matches typical SDXL cross-attention
    n_image_tokens = 4096  # This matches what we see in the debug output (2048 per panel)
    
    # SDXL has different architecture - estimate number of transformer blocks
    # SDXL UNet has down_blocks + mid_block + up_blocks
    # Typically: 4 down + 1 mid + 4 up = 9 main blocks, each with ~2-4 transformer layers
    n_transformer_blocks = 32  # Rough estimate for SDXL cross-attention blocks
    
    # SDXL typically has 8-16 attention heads per layer
    n_attn_heads = 8
    
    # SDXL uses second tokenizer with longer sequences (77 tokens)
    n_prompt_tokens = pipe.tokenizer_2.model_max_length

    attention_store = AttentionStore(
        batch_size=len(prompts),
        n_diff_steps=n_diff_steps,
        n_trans_blocks=n_transformer_blocks,
        n_image_tokens=n_image_tokens,
        n_attn_heads=n_attn_heads,
        dtype=dtype,
        device=device_torch,
    )

    # Arguments to be passed to the attention processor
    attention_args = {
        'attn_store': attention_store,
        'n_prompt_tokens': n_prompt_tokens,
        'n_image_tokens': n_image_tokens,
        'ravm_mixing_coef': ravm_mixing_coef,
        'first_mixing_block': first_mixing_block,
        'last_mixing_block': last_mixing_block,
        'first_mixing_denoising_step': first_mixing_denoising_step,
        'last_mixing_denoising_step': last_mixing_denoising_step,
    }
    
    print(f"Using device: {device_torch}, generator device: {device_str}")
    generator = torch.Generator(device_str).manual_seed(seed)
    
    # For storyboard generation, we need double height since we split into top/bottom panels
    generation_height = height * 2
    
    images = pipe(
        prompts,
        guidance_scale=guidance,
        num_inference_steps=n_diff_steps,
        generator=generator,
        height=generation_height,
        width=width,
        joint_attention_kwargs=attention_args,
    ).images
    
    return images


def parse_args():
    parser = argparse.ArgumentParser(description="Generate mutual storyboards with SDXL")
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--guidance', type=float, default=7.5,
                        help='Classifier-free guidance scale (higher values = closer to prompt, lower = more diverse)')
    parser.add_argument('--same_noise', type=bool, default=True,
                        help='Use the same initial noise tensor for all images in the batch')
    parser.add_argument('--ravm_mixing_coef', type=float, default=0.5,
                        help='Mixing coefficient for Reciprocal Attention Value Mixing (RAVM)')
    parser.add_argument('--first_mixing_block', type=int, default=8,
                        help='First transformer block index where RAVM mixing is applied')
    parser.add_argument('--last_mixing_block', type=int, default=24,
                        help='Last transformer block index where RAVM mixing is applied')
    parser.add_argument('--first_mixing_denoising_step', type=int, default=5,
                        help='First denoising step where RAVM mixing is applied')
    parser.add_argument('--last_mixing_denoising_step', type=int, default=35,
                        help='Last denoising step where RAVM mixing is applied')
    parser.add_argument('--n_diff_steps', type=int, default=28,
                        help='Total number of denoising steps')
    parser.add_argument('--height', type=int, default=512,
                        help='Height of generated images in pixels')
    parser.add_argument('--width', type=int, default=512,
                        help='Width of generated images in pixels')
    parser.add_argument('--scheduler', type=str, default='euler_a', 
                        choices=['euler_a', 'ddim', 'dpm_solver', 'dpm_solver_multistep'],
                        help='Scheduler to use for denoising')
    parser.add_argument('--prediction_type', type=str, default='v_prediction', 
                        choices=['epsilon', 'v_prediction', 'sample'],
                        help='Prediction type for the scheduler')
    parser.add_argument('--subject', type=str, required=True,
        help='Main subject of the storyboard.')
    parser.add_argument(
        '--ref_panel_prompt', type=str, required=True,
        help='Prompt describing the reference (top) panel.')
    parser.add_argument(
        '--panel_prompts', nargs='+', type=str, default=[],
        help='List of panel prompts (space-separated).')
    parser.add_argument(
        '--output_dir', type=str, required=True,
        help='Directory where generated images will be saved.')

    args = parser.parse_args()

    # Validate arguments
    if args.first_mixing_denoising_step < 1:
        parser.error("--first_mixing_denoising_step must be at least 1.")

    # Construct full prompts
    args.prompts = [
        f"A storyboard of a {args.subject} {args.ref_panel_prompt} (top) and "
        f"the exact same {args.subject} {panel_prompt} (bottom)"
        for panel_prompt in args.panel_prompts
    ]
    
    return args


if __name__ == '__main__':
    args = parse_args()
    
    print('Beginning SDXL storyboard generation...')
    print(f'{args.prompts=}')

    # Setup output directory
    outputs_dir = Path(args.output_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    storyboard_panels = run_mutual_story(
        prompts=args.prompts,
        seed=args.seed,
        guidance=args.guidance,
        n_diff_steps=args.n_diff_steps,
        same_noise=args.same_noise,
        ravm_mixing_coef=args.ravm_mixing_coef,
        first_mixing_block=args.first_mixing_block,
        last_mixing_block=args.last_mixing_block,
        first_mixing_denoising_step=args.first_mixing_denoising_step,
        last_mixing_denoising_step=args.last_mixing_denoising_step,
        dtype=torch.float16,  # SDXL typically uses float16
        height=args.height,
        width=args.width,
        scheduler=args.scheduler,
        prediction_type=args.prediction_type,
        device=0 if torch.cuda.is_available() else 'cpu',
    )

    save_storyboard_panels(storyboard_panels, output_dir=outputs_dir)    
    print(f'Saved storyboard panels at {args.output_dir}')