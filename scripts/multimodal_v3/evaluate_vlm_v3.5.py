import sys
import os
import json
import numpy as np
import torch
import open_clip
from tqdm import tqdm
from PIL import Image, ImageOps, ImageFilter
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

from models.projector_v3 import MultimodalProjectorV3, CrossSensorAlignment, fuse_features


TEST_JSON  = os.path.join(BASE_DIR, "data/test.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs/multimodal_v3")
CKPT_DIR   = os.path.join(OUTPUT_DIR, "best_checkpoint")
PRED_FILE  = os.path.join(OUTPUT_DIR, "test_predictions_v4.json")

DTYPE              = torch.bfloat16
UNFREEZE_BLOCKS    = [8, 9, 10, 11]
MAX_NEW_TOKENS     = 512
REPETITION_PENALTY = 1.1

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Config] Device={device}  Dtype={DTYPE}")
print(f"[Config] Checkpoint={CKPT_DIR}")
print(f"[Config] Output={PRED_FILE}\n")

os.makedirs(OUTPUT_DIR, exist_ok=True)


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


_required = ["lora", "projector_v3.pt", "adapters.pt", "clip_partial.pt"]
print("Checkpoint files:")
all_ok = True
for r in _required:
    exists = os.path.exists(os.path.join(CKPT_DIR, r))
    print(f"  [{'OK' if exists else 'MISSING'}] {r}")
    if not exists:
        all_ok = False
if not all_ok:
    print("\nERROR: Missing checkpoint files. Aborting.")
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
print(f"  Fine-tuned blocks loaded (missing={len(missing)}, extra={len(unexpected)})")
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
print("  Projector V3 ready (bfloat16)\n")


print("Loading LLM + LoRA...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-1.5B-Instruct")
tokenizer.pad_token = tokenizer.eos_token

llm = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2-1.5B-Instruct",
    torch_dtype=DTYPE,
).to(device)

llm = PeftModel.from_pretrained(llm, os.path.join(CKPT_DIR, "lora"))
llm.eval()
print("  LLM + LoRA ready (bfloat16)\n")


with open(TEST_JSON) as f:
    test_data = json.load(f)

print(f"[Data] Test samples: {len(test_data)}\n")


results = []
skipped = 0
sar_count = 0

for item in tqdm(test_data, desc="Generating predictions"):
    try:
        pre_rel  = item["pre_image_path"].replace("\\", os.sep)
        post_rel = item["post_image_path"].replace("\\", os.sep)

        pre_path  = os.path.join(BASE_DIR, "data", pre_rel)
        post_path = os.path.join(BASE_DIR, "data", post_rel)

        if not os.path.exists(pre_path) or not os.path.exists(post_path):
            skipped += 1
            continue

        post_type = item.get("post_image_type", "Optical").strip().upper()
        is_sar    = (post_type == "SAR")
        if is_sar:
            sar_count += 1

        with Image.open(pre_path) as img:
            pre_tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)

        with Image.open(post_path) as img:
            if is_sar:
                post_tensor = preprocess(preprocess_sar(img)).unsqueeze(0).to(device)
            else:
                post_tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)

        with torch.no_grad():
            h_pre  = clip_model.encode_image(pre_tensor.float())
            h_post = clip_model.encode_image(post_tensor.float())
            f_pre, f_post = alignment(
                h_pre, h_post, torch.tensor([is_sar], dtype=torch.bool)
            )
            fusion = fuse_features(f_pre, f_post)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=DTYPE):
                proj = projector(fusion)

                tag      = sensor_tag(is_sar)
                task_str = map_task(item.get("task", "disaster caption"))
                prompt   = tag + task_str + INSTRUCTION

                tokens      = tokenizer(prompt, return_tensors="pt").to(device)
                text_embeds = llm.get_input_embeddings()(tokens.input_ids)

                inputs_embeds  = torch.cat([proj, text_embeds], dim=1)
                attention_mask = torch.ones(
                    inputs_embeds.shape[:2], device=device, dtype=torch.long
                )

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=DTYPE):
                output = llm.generate(
                    inputs_embeds      = inputs_embeds,
                    attention_mask     = attention_mask,
                    max_new_tokens     = MAX_NEW_TOKENS,
                    do_sample          = False,
                    repetition_penalty = REPETITION_PENALTY,
                )

        pred = tokenizer.decode(output[0], skip_special_tokens=True).strip()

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
            pred = lstrip_prefix(pred, fragment)
        pred = pred.strip()

        task_lower = item.get("task", "").lower()
        if "restoration" in task_lower or "recovery" in task_lower:
            expected_keys = ["IMMEDIATE_RECOVERY:", "LONG_TERM_RECOVERY:"]
        else:
            expected_keys = ["BUILDING:", "ROAD:", "CONCLUSION:"]

        missing_keys = [k for k in expected_keys if k not in pred]

        if not pred:
            tqdm.write(f"  [WARN] Empty prediction for item index "
                       f"{len(results) + skipped}")
        elif missing_keys:
            tqdm.write(f"  [WARN] Prediction missing sections "
                       f"{missing_keys} (len={len(pred)} chars)")

        ground_truth = (
            item.get("ground_truth")
            or item.get("training_answer")
            or ""
        )

        results.append({
            "task":         item.get("task", "").strip(),
            "is_sar":       is_sar,
            "ground_truth": ground_truth.strip(),
            "prediction":   pred,
            "sections_ok":  len(missing_keys) == 0,
        })

    except Exception as e:
        tqdm.write(f"  [ERROR] {e}")
        skipped += 1


with open(PRED_FILE, "w") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

optical_count = len(results) - sar_count
sections_ok   = sum(1 for r in results if r["sections_ok"])
sections_warn = len(results) - sections_ok

print(f"\nPREDICTIONS SAVED")
print(f"  File           : {PRED_FILE}")
print(f"  Evaluated      : {len(results)}")
print(f"    Optical      : {optical_count}")
print(f"    SAR          : {sar_count}")
print(f"  Skipped        : {skipped}")
print(f"  Sections OK    : {sections_ok} / {len(results)}")
if sections_warn:
    print(f"  [WARN] {sections_warn} predictions missing expected section headers.")
    print(f"         Check outputs for truncated or empty predictions.")
print(f"\n  Load with: json.load(open('{PRED_FILE}'))")
