import sys
import os
import numpy as np
import torch
import open_clip
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from PIL import Image, ImageOps, ImageFilter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

from models.projector_v3 import MultimodalProjectorV3, CrossSensorAlignment, fuse_features


device   = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE    = torch.bfloat16

CKPT_DIR = os.path.join(BASE_DIR, "outputs/multimodal_v3/best_checkpoint")

PRE_IMAGE  = os.path.join(BASE_DIR, "bata_explosion_pre_0.png")
POST_IMAGE = os.path.join(BASE_DIR, "bata_explosion_post_0.png")

IS_SAR_POST = True

TASK = "recovery"

UNFREEZE_BLOCKS    = [8, 9, 10, 11]
MAX_NEW_TOKENS     = 512
REPETITION_PENALTY = 1.1


INSTRUCTION = (
    "Carefully analyze differences between pre- and post-disaster images. "
    "Detect even minor structural or environmental changes. "
    "Generate structured report:\n"
)


def sensor_tag(is_sar: bool) -> str:
    if is_sar:
        return "[SENSOR: OPTICAL→SAR]\n"
    return "[SENSOR: OPTICAL→OPTICAL]\n"


def map_task(t: str) -> str:
    t = t.lower().strip()
    if "restoration" in t or "recovery" in t:
        return "### TASK: DISASTER RESTORATION ADVICE ###\n"
    return "### TASK: DISASTER CAPTION ###\n"


def preprocess_sar(pil_img: Image.Image) -> Image.Image:
    img_gray = ImageOps.grayscale(pil_img)
    img_desp = img_gray.filter(ImageFilter.MedianFilter(size=3))
    arr      = np.array(img_desp, dtype=np.float32)
    arr      = np.log1p(arr)
    lo, hi   = np.percentile(arr, 1), np.percentile(arr, 99)
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    arr     = np.clip(arr * 255, 0, 255).astype(np.uint8)
    arr_rgb = np.stack([arr, arr, arr], axis=-1)
    return Image.fromarray(arr_rgb, mode="RGB")


def lstrip_prefix(s: str, prefix: str) -> str:
    return s[len(prefix):] if s.startswith(prefix) else s


print("=" * 55)
print("  TEST PIPELINE — SAR MODALITY AWARE")
print("=" * 55)
print(f"  Device    : {device}")
print(f"  Dtype     : {DTYPE}")
print(f"  Ckpt dir  : {CKPT_DIR}")
print(f"  Post type : {'SAR' if IS_SAR_POST else 'Optical'}")
print(f"  Task      : {map_task(TASK).strip()}")
print("=" * 55 + "\n")


_required_inference = ["lora", "projector_v3.pt", "adapters.pt", "clip_partial.pt"]
all_ok = True
print("Checkpoint files:")
for r in _required_inference:
    exists = os.path.exists(os.path.join(CKPT_DIR, r))
    if not exists:
        all_ok = False
    print(f"  [{'OK' if exists else 'MISSING'}] {r}")
if not all_ok:
    print("\nERROR: Missing required checkpoint files. Aborting.")
    sys.exit(1)
print()


print("Loading CLIP...")
clip_model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-16", pretrained="openai"
)
clip_model = clip_model.float().to(device)

missing, unexpected = clip_model.load_state_dict(
    torch.load(
        os.path.join(CKPT_DIR, "clip_partial.pt"),
        map_location=device,
        weights_only=True,
    ),
    strict=False,
)
clip_model.eval()
print(f"  CLIP fine-tuned blocks loaded  "
      f"(missing={len(missing)}, extra={len(unexpected)})")
print("  CLIP ready (float32)\n")


print("Loading optical/SAR adapters...")
alignment = CrossSensorAlignment().to(device).float()
alignment.load_state_dict(
    torch.load(
        os.path.join(CKPT_DIR, "adapters.pt"),
        map_location=device,
        weights_only=True,
    )
)
alignment.eval()
print("  Adapters ready (float32)\n")


print("Loading Projector V3...")
projector = MultimodalProjectorV3().to(device).to(DTYPE)
projector.load_state_dict(
    torch.load(
        os.path.join(CKPT_DIR, "projector_v3.pt"),
        map_location=device,
        weights_only=True,
    )
)
projector.eval()
print("  Projector V3 ready\n")


print("Loading LLM + LoRA...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-1.5B-Instruct")
tokenizer.pad_token = tokenizer.eos_token

llm = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2-1.5B-Instruct",
    torch_dtype=DTYPE,
).to(device)
llm = PeftModel.from_pretrained(llm, os.path.join(CKPT_DIR, "lora"))
llm.eval()
print("  LLM + LoRA ready\n")


def load_image(path: str, is_sar: bool) -> torch.Tensor:
    with Image.open(path) as img:
        if is_sar:
            img = preprocess_sar(img)
            label = "SAR (3-stage pipeline)"
        else:
            img = img.convert("RGB")
            label = "Optical (RGB)"
        tensor = preprocess(img).unsqueeze(0).to(device)
    print(f"  {label:<30}  {os.path.basename(path)}")
    return tensor

print("Loading images...")
pre_img  = load_image(PRE_IMAGE,  is_sar=False)
post_img = load_image(POST_IMAGE, is_sar=IS_SAR_POST)
print()


with torch.no_grad():
    h_pre  = clip_model.encode_image(pre_img.float())
    h_post = clip_model.encode_image(post_img.float())

assert h_pre.shape  == (1, 512), f"CLIP dim error pre:  {h_pre.shape}"
assert h_post.shape == (1, 512), f"CLIP dim error post: {h_post.shape}"
print(f"CLIP features : {h_pre.shape} each")

with torch.no_grad():
    f_pre, f_post = alignment(
        h_pre, h_post, torch.tensor([IS_SAR_POST], dtype=torch.bool)
    )
    fusion_feat = fuse_features(f_pre, f_post)

assert fusion_feat.shape == (1, 1536), f"Fusion dim error: {fusion_feat.shape}"
print(f"Adapter       : pre -> A_opt, post -> {'A_sar' if IS_SAR_POST else 'A_opt'}, L2-normalised")
print(f"Fusion shape  : {fusion_feat.shape}  [pre | post | post - pre]")
print(f"Diff norm     : {(f_post - f_pre).norm().item():.4f}\n")


with torch.no_grad():
    with torch.amp.autocast("cuda", dtype=DTYPE):
        proj_feat = projector(fusion_feat)

print(f"Projected shape: {proj_feat.shape}\n")


tag         = sensor_tag(IS_SAR_POST)
task_str    = map_task(TASK)
full_prompt = tag + task_str + INSTRUCTION

print("Prompt structure:")
print(f"  sensor_tag  : {repr(tag)}")
print(f"  task        : {repr(task_str)}")
print(f"  instruction : {repr(INSTRUCTION[:60])}...")
print()


with torch.no_grad():
    with torch.amp.autocast("cuda", dtype=DTYPE):
        tokens      = tokenizer(full_prompt, return_tensors="pt").to(device)
        text_embeds = llm.get_input_embeddings()(tokens.input_ids)

        inputs_embeds  = torch.cat([proj_feat, text_embeds], dim=1)
        attention_mask = torch.ones(
            inputs_embeds.shape[:2], device=device, dtype=torch.long
        )

print(f"Sequence : {inputs_embeds.shape[1]} tokens total  "
      f"(visual={proj_feat.shape[1]}, text={text_embeds.shape[1]})\n")
print(f"Token budget  : {MAX_NEW_TOKENS}\n")


print("Generating...\n")
with torch.no_grad():
    with torch.amp.autocast("cuda", dtype=DTYPE):
        output = llm.generate(
            inputs_embeds      = inputs_embeds,
            attention_mask     = attention_mask,
            max_new_tokens     = MAX_NEW_TOKENS,
            do_sample          = False,
            repetition_penalty = REPETITION_PENALTY,
        )


decoded = tokenizer.decode(output[0], skip_special_tokens=True).strip()

for fragment in [
    "[SENSOR: OPTICAL→SAR]\n",
    "[SENSOR: OPTICAL→OPTICAL]\n",
    tag,
    "### TASK: DISASTER RESTORATION ADVICE ###\n",
    "### TASK: DISASTER CAPTION ###\n",
    task_str,
    INSTRUCTION,
    "Generate structured report:\n",
]:
    decoded = lstrip_prefix(decoded, fragment)
decoded = decoded.strip()


print("=" * 55)
print(f"  TASK     : {task_str.strip()}")
print(f"  SENSOR   : {'OPTICAL → SAR (radar)' if IS_SAR_POST else 'OPTICAL → OPTICAL'}")
print(f"  CKPT     : best_checkpoint/")
print(f"  BUDGET   : {MAX_NEW_TOKENS} tokens")
print("=" * 55)
print()
print(decoded)
print()
print("=" * 55)
