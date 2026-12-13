"""User-editable local model and environment paths for MiniMax-H3 FL2VA."""
from pathlib import Path

MODEL_ROOT = Path(r"C:\Users\User\PycharmProjects\pythonProject\models")
OUTPUT_ROOT = Path(r"C:\Users\User\PycharmProjects\pythonProject\outputs\hyperflow_h3")

TRANSFORMER_GGUF = MODEL_ROOT / "diffusion_models" / "minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
TEXT_ENCODER_GGUF = MODEL_ROOT / "text_encoders" / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
CLIP_PROJECTION = MODEL_ROOT / "clip_projections" / "mmh3-4b-ClipProj-v3.1.safetensors"
VIDEO_VAE = MODEL_ROOT / "vae" / "minimax_h3_lightvae_lite_vae_int8_convrot.safetensors"
# The installed MiniMax-H3 LightVAE checkpoint is used for both decode and
# first/last-frame encoding; keep one authoritative local checkpoint path.
VIDEO_ENCODER_VAE = VIDEO_VAE
AUDIO_VAE = MODEL_ROOT / "vae" / "minimax_h3_audio_vae_fp32.safetensors"

DEVICE = "cuda"
ATTENTION_BACKEND = "sdpa"
DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 288
DEFAULT_FPS = 24
DEFAULT_INFERENCE_STEPS = 6

QWEN_BLOCK_INDEX = 24
QWEN_CONTEXT = 512
QWEN_BATCH = 512
QWEN_ADD_BOS = True

VIDEO_TILE_SIZE = 256
VIDEO_TILE_OVERLAP = 64
VIDEO_ENCODER_TILE_SIZE = 128
VIDEO_ENCODER_TILE_OVERLAP = 64
KEYFRAME_POSTERIOR_MODE = "mean"
KEYFRAME_NOISE_AUG = 0.999
KEYFRAME_ENCODE_SEED = 42
QWEN_GPU_LAYERS = -1

# EmptyWorkingSet also evicts resident mmap-backed GGUF weight pages. That
# causes disk page faults during later blocks, so automatic trimming is disabled.
WORKING_SET_TRIM_ENABLED = True
WORKING_SET_TRIM_BLOCK_INTERVAL = 7
