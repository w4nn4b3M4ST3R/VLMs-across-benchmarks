import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
import gc
import time
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import wandb
from collections import defaultdict
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, AutoModel
from accelerate import Accelerator
from huggingface_hub import login

# Credentials are read from environment variables; never hard-code them.
HF_TOKEN = os.getenv("HF_TOKEN")
WANDB_API_KEY = os.getenv("WANDB_API_KEY")
if not WANDB_API_KEY:
    os.environ.setdefault("WANDB_MODE", "disabled")
if HF_TOKEN:
    login(token=HF_TOKEN)
if WANDB_API_KEY:
    wandb.login(key=WANDB_API_KEY)


torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False

def safe_load_dataset(*args, **kwargs):
    max_retries = 5
    for attempt in range(max_retries):
        try:
            return load_dataset(*args, **kwargs)
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[Network] Error from Hugging Face. Retrying ({attempt+1}/{max_retries})...")
                time.sleep(10)
            else:
                raise e

# ---------- Tiện ích ----------
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter + 1e-8)

def heatmap_to_bbox(heatmap_2d, threshold=0.5):
    binary = (heatmap_2d > threshold).astype(np.uint8)
    rows, cols = np.nonzero(binary)
    if len(rows) == 0:
        y, x = np.unravel_index(heatmap_2d.argmax(), heatmap_2d.shape)
        return [x / heatmap_2d.shape[1], y / heatmap_2d.shape[0],
                x / heatmap_2d.shape[1], y / heatmap_2d.shape[0]]
    x1 = cols.min() / heatmap_2d.shape[1]
    x2 = cols.max() / heatmap_2d.shape[1]
    y1 = rows.min() / heatmap_2d.shape[0]
    y2 = rows.max() / heatmap_2d.shape[0]

    x1 = np.clip(x1, 0.0, 1.0)
    y1 = np.clip(y1, 0.0, 1.0)
    x2 = np.clip(x2, 0.0, 1.0)
    y2 = np.clip(y2, 0.0, 1.0)

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    
    return [x1, y1, x2, y2]

# ========== ENGINE ==========
class Engine:
    def __init__(self, processor, accelerator, num_samples=None, batch_size=512):
        self.processor = processor
        self.accelerator = accelerator
        self.num_samples = num_samples
        self.BATCH_SIZE = batch_size

    def _load_dataset_with_limit(self, dataset_name, **kwargs):
        if self.num_samples is not None and 'split' in kwargs:
            split = kwargs.pop('split')
            kwargs['split'] = f"{split}[:{self.num_samples}]"
            kwargs['token'] = True
        return safe_load_dataset(dataset_name, **kwargs)

    def get_eval_split(self, dataset_split):
        if self.num_samples is not None:
            num_samples = min(self.num_samples, len(dataset_split))
            return dataset_split.select(range(num_samples))
        return dataset_split

    def _extract_embeds(self, features, model, modality):
        if isinstance(features, torch.Tensor):
            return features
        if hasattr(features, 'text_embeds') and modality == 'text':
            return features.text_embeds
        if hasattr(features, 'image_embeds') and modality == 'vision':
            return features.image_embeds
        if hasattr(features, 'pooler_output') and features.pooler_output is not None:
            return features.pooler_output
        elif hasattr(features, 'last_hidden_state'):
            if modality == "text":
                return features.last_hidden_state[:, 0, :]
            else:
                return features.last_hidden_state.mean(dim=1)
        else:
            return features[0]

    def _can_extract_patch_tokens(self, model, processor, device):
        try:
            dummy_img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
            img_inputs = processor(images=dummy_img, return_tensors="pt").to(device)
            unwrapped = self.accelerator.unwrap_model(model)
            patch_tokens = self._get_patch_tokens(unwrapped, img_inputs)
            return patch_tokens is not None
        except Exception:
            return False

    def _clean_class_name(self, name):
        name = str(name)
        # Loại bỏ tiền tố chỉ số đánh số thứ tự ví dụ '001.Black_footed_Albatross'
        if "." in name and name.split(".")[0].strip().isdigit():
            name = name.split(".", 1)[-1]
        return name.replace("_", " ").strip()

    # ========== 1. STANDARD RETRIEVAL ==========
    @torch.no_grad()
    def run_standard_retrieval(self, model, device, dataset_name="coco_5k"):
        if self.accelerator.is_main_process:
            print(f"  [Eval] Running Standard Retrieval: {dataset_name}...")

        if dataset_name == "coco_5k":
            repo_id = "nlphuji/mscoco_2014_5k_test_image_text_retrieval"
            split = "test"
        elif dataset_name == "flickr_1k":
            repo_id = "nlphuji/flickr_1k_test_image_text_retrieval"
            split = "test"
        else:
            raise ValueError("dataset_name must be 'coco_5k' or 'flickr_1k'")

        dataset = self._load_dataset_with_limit(repo_id, split=split, trust_remote_code=True)
        eval_split = self.get_eval_split(dataset)
        process_split = eval_split.shard(
            num_shards=self.accelerator.num_processes,
            index=self.accelerator.process_index
        )

        unwrapped = self.accelerator.unwrap_model(model)
        unwrapped.eval()

        local_img_feats, local_text_feats, local_image_ids = [], [], []
        batch_imgs, batch_txts, batch_ids = [], [], []
        embed_dim = None

        def process_current_batch(imgs, txts, ids):
            nonlocal embed_dim
            max_len = getattr(unwrapped.config.text_config, "max_position_embeddings", 77) if hasattr(unwrapped.config, 'text_config') else 77
            img_inputs = self.processor(images=imgs, return_tensors="pt").to(device)
            txt_inputs = self.processor(text=txts, return_tensors="pt", padding="max_length", truncation=True, max_length=max_len).to(device)

            with torch.amp.autocast(device_type=device.type):
                v_feat = unwrapped.get_image_features(**img_inputs)
                t_feat = unwrapped.get_text_features(**txt_inputs)
                
                v_emb = self._extract_embeds(v_feat, unwrapped, "vision")
                t_emb = self._extract_embeds(t_feat, unwrapped, "text")
                
                v_emb = F.normalize(v_emb, dim=-1, eps=1e-5)
                t_emb = F.normalize(t_emb, dim=-1, eps=1e-5)

            if embed_dim is None:
                embed_dim = v_emb.shape[-1]

            local_img_feats.append(v_emb.cpu())
            local_text_feats.append(t_emb.cpu())
            local_image_ids.extend(ids)

        for item in tqdm(process_split, desc=f"Retrieval {dataset_name}",
                         disable=not self.accelerator.is_local_main_process):
            image = item["image"].convert("RGB")
            img_id = int(str(item["cocoid"]).replace(",", "")) if dataset_name == "coco_5k" else int(item["imgid"][0])
            captions = item["caption"]
            if not isinstance(captions, list):
                captions = [captions]

            for caption in captions:
                caption = str(caption).strip()
                if not caption:
                    continue
                batch_imgs.append(image)
                batch_txts.append(caption)
                batch_ids.append(img_id)

                if len(batch_imgs) >= self.BATCH_SIZE:
                    process_current_batch(batch_imgs, batch_txts, batch_ids)
                    batch_imgs.clear(); batch_txts.clear(); batch_ids.clear()

        if batch_imgs:
            process_current_batch(batch_imgs, batch_txts, batch_ids)
            batch_imgs.clear(); batch_txts.clear(); batch_ids.clear()

        if len(local_img_feats) == 0:
            if embed_dim is None:
                return {}
            local_img_feats_tensor = torch.zeros(0, embed_dim, device=device)
            local_text_feats_tensor = torch.zeros(0, embed_dim, device=device)
            local_image_ids_tensor = torch.zeros(0, dtype=torch.long, device=device)
        else:
            local_img_feats_tensor = torch.cat(local_img_feats, dim=0).to(device)
            local_text_feats_tensor = torch.cat(local_text_feats, dim=0).to(device)
            local_image_ids_tensor = torch.tensor(local_image_ids, device=device)

        self.accelerator.wait_for_everyone()
        padded_imgs = self.accelerator.pad_across_processes(local_img_feats_tensor, dim=0, pad_index=0.0)
        padded_txts = self.accelerator.pad_across_processes(local_text_feats_tensor, dim=0, pad_index=0.0)
        padded_ids = self.accelerator.pad_across_processes(
            local_image_ids_tensor.float().unsqueeze(-1), dim=0, pad_index=-1
        )

        gathered_imgs = self.accelerator.gather(padded_imgs)
        gathered_txts = self.accelerator.gather(padded_txts)
        gathered_ids = self.accelerator.gather(padded_ids).squeeze(-1).long()

        local_len = torch.tensor([local_img_feats_tensor.shape[0]], device=device)
        gathered_lens = self.accelerator.gather(local_len).cpu().tolist()

        mask = torch.zeros(gathered_imgs.shape[0], dtype=torch.bool, device=device)
        pad_len = gathered_imgs.shape[0] // self.accelerator.num_processes
        start = 0
        for l in gathered_lens:
            mask[start: start + l] = True
            start += pad_len

        all_img_feats = gathered_imgs[mask]
        all_text_feats = gathered_txts[mask]
        all_image_ids = gathered_ids[mask]

        if self.accelerator.is_main_process:
            all_image_ids_np = all_image_ids.cpu().numpy()
            all_img_feats_np = all_img_feats.cpu().numpy()
            all_text_feats_np = all_text_feats.cpu().numpy()

            unique_img_ids, inv = np.unique(all_image_ids_np, return_inverse=True)
            num_images = len(unique_img_ids)
            
            img_feats = np.zeros((num_images, all_img_feats_np.shape[-1]), dtype=np.float32)
            img_to_cap = defaultdict(list)
            all_captions = []
            cap_idx = 0
            
            for idx, (img_id, inv_idx) in enumerate(zip(all_image_ids_np, inv)):
                if img_feats[inv_idx].sum() == 0:
                    img_feats[inv_idx] = all_img_feats_np[idx]
                all_captions.append(all_text_feats_np[idx])
                img_to_cap[inv_idx].append(cap_idx)
                cap_idx += 1
                
            all_captions = np.array(all_captions)
            img_feats_t = torch.from_numpy(img_feats).to(device)
            all_captions_t = torch.from_numpy(all_captions).to(device)
            
            i2t_r1, i2t_r5, i2t_r10 = 0.0, 0.0, 0.0
            t2i_r1, t2i_r5, t2i_r10 = 0.0, 0.0, 0.0
            CHUNK_SIZE = 1024
            
            for start_idx in range(0, num_images, CHUNK_SIZE):
                end_idx = min(start_idx + CHUNK_SIZE, num_images)
                chunk_img = img_feats_t[start_idx:end_idx]
                sim = torch.matmul(chunk_img, all_captions_t.T)
                _, topk_idx = sim.topk(10, dim=-1)
                topk_idx = topk_idx.cpu().numpy()
                
                for i, i_idx in enumerate(range(start_idx, end_idx)):
                    gt = img_to_cap[i_idx]
                    top10 = topk_idx[i]
                    if any(g in top10[:1] for g in gt): i2t_r1 += 1
                    if any(g in top10[:5] for g in gt): i2t_r5 += 1
                    if any(g in top10[:10] for g in gt): i2t_r10 += 1

            i2t_r1 = (i2t_r1 / num_images) * 100.0
            i2t_r5 = (i2t_r5 / num_images) * 100.0
            i2t_r10 = (i2t_r10 / num_images) * 100.0

            num_captions = len(all_captions)
            cap_to_img = np.zeros(num_captions, dtype=np.int32)
            for i_idx, caps in img_to_cap.items():
                for c in caps:
                    cap_to_img[c] = i_idx
                    
            for start_idx in range(0, num_captions, CHUNK_SIZE):
                end_idx = min(start_idx + CHUNK_SIZE, num_captions)
                chunk_cap = all_captions_t[start_idx:end_idx]
                sim = torch.matmul(chunk_cap, img_feats_t.T)
                _, topk_idx = sim.topk(10, dim=-1)
                topk_idx = topk_idx.cpu().numpy()
                
                for i, c_idx in enumerate(range(start_idx, end_idx)):
                    gt = cap_to_img[c_idx]
                    top10 = topk_idx[i]
                    if gt in top10[:1]: t2i_r1 += 1
                    if gt in top10[:5]: t2i_r5 += 1
                    if gt in top10[:10]: t2i_r10 += 1

            t2i_r1 = (t2i_r1 / num_captions) * 100.0
            t2i_r5 = (t2i_r5 / num_captions) * 100.0
            t2i_r10 = (t2i_r10 / num_captions) * 100.0

            mean_r = (i2t_r1 + i2t_r5 + i2t_r10 + t2i_r1 + t2i_r5 + t2i_r10) / 6.0
            metrics = {
                f"{dataset_name}_I2T_R1": i2t_r1, f"{dataset_name}_I2T_R5": i2t_r5, f"{dataset_name}_I2T_R10": i2t_r10,
                f"{dataset_name}_T2I_R1": t2i_r1, f"{dataset_name}_T2I_R5": t2i_r5, f"{dataset_name}_T2I_R10": t2i_r10,
                f"{dataset_name}_Mean_Recall": mean_r
            }
            print(f"  -> {dataset_name} | Mean Recall: {mean_r:.2f}% | I2T R@1: {i2t_r1:.2f}% | T2I R@1: {t2i_r1:.2f}%")
            return metrics
            
        return {}

    # ========== 2. RefCOCOg ZERO-SHOT LOCALIZATION ==========
    def _get_patch_tokens(self, unwrapped_model, img_inputs):
        if hasattr(unwrapped_model, '_orig_mod'):
            unwrapped_model = unwrapped_model._orig_mod

        if hasattr(unwrapped_model, 'vision_model'):
            vision_model = unwrapped_model.vision_model
            if hasattr(vision_model, '_orig_mod'):
                vision_model = vision_model._orig_mod
                
            outputs = vision_model(**img_inputs, output_hidden_states=True, return_dict=True)
            last_hidden = None
            if hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state is not None:
                last_hidden = outputs.last_hidden_state
            elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                last_hidden = outputs.hidden_states[-1]
            elif isinstance(outputs, tuple):
                last_hidden = outputs[0]
                
            if last_hidden is not None:
                if hasattr(vision_model, 'vision_model') and hasattr(vision_model.vision_model, 'post_layernorm'):
                    last_hidden = vision_model.vision_model.post_layernorm(last_hidden)
                elif hasattr(vision_model, 'post_layernorm'):
                    last_hidden = vision_model.post_layernorm(last_hidden)
                
                if hasattr(unwrapped_model, 'visual_projection'):
                    last_hidden = unwrapped_model.visual_projection(last_hidden)
                
                if hasattr(unwrapped_model.config, 'vision_config') and hasattr(unwrapped_model.config.vision_config, 'patch_size'):
                    patch_size = unwrapped_model.config.vision_config.patch_size
                    h, w = img_inputs['pixel_values'].shape[2], img_inputs['pixel_values'].shape[3]
                    expected_patches = (h // patch_size) * (w // patch_size)
                    patch_tokens = last_hidden[:, 1:, :] if last_hidden.shape[1] == expected_patches + 1 else last_hidden
                else:
                    seq_len = last_hidden.shape[1]
                    patch_tokens = last_hidden[:, 1:, :] if int((seq_len - 1)**0.5)**2 == seq_len - 1 else last_hidden
                    
                return F.normalize(patch_tokens, dim=-1, eps=1e-5)
        
        try:
            with torch.no_grad():
                outputs = unwrapped_model.get_image_features(**img_inputs, output_hidden_states=True, return_dict=True)
            if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                last_hidden = outputs.hidden_states[-1]
                seq_len = last_hidden.shape[1]
                patch_tokens = last_hidden[:, 1:, :] if int((seq_len - 1)**0.5)**2 == seq_len - 1 else last_hidden
                return F.normalize(patch_tokens, dim=-1, eps=1e-5)
        except Exception:
            pass
            
        return None

    @torch.no_grad()
    def run_refcoco_grounding(self, model, device):
        if self.accelerator.is_main_process:
            print("  [Eval] RefCOCOg Zero-Shot Localization...", flush=True)
    
        dataset = safe_load_dataset("lmms-lab/RefCOCOg", split="val", trust_remote_code=True)
        eval_split = self.get_eval_split(dataset)
        process_split = eval_split.shard(num_shards=self.accelerator.num_processes, index=self.accelerator.process_index)
    
        unwrapped = self.accelerator.unwrap_model(model)
        pointing_correct, total_samples, iou_sum, skipped = 0, 0, 0.0, 0
    
        for item in tqdm(process_split, desc="RefCOCOg", disable=not self.accelerator.is_local_main_process):
            try:
                image = item["image"].convert("RGB")
                orig_w, orig_h = image.size
                x, y, w, h = item["bbox"]
                gt_bbox = [x / orig_w, y / orig_h, (x + w) / orig_w, (y + h) / orig_h]
    
                if "answer" in item and isinstance(item["answer"], list):
                    caption = str(item["answer"][0])
                elif "text" in item:
                    caption = str(item["text"]) if not isinstance(item["text"], list) else str(item["text"][0])
                elif "sentences" in item:
                    caption = str(item["sentences"][0]["raw"])
                else:
                    caption = "object"
    
                max_len = getattr(unwrapped.config.text_config, "max_position_embeddings", 77) if hasattr(unwrapped.config, 'text_config') else 77
                txt_inputs = self.processor(text=caption, return_tensors="pt", padding="max_length", truncation=True, max_length=max_len).to(device)
    
                with torch.amp.autocast(device_type=device.type):
                    txt_feat = unwrapped.get_text_features(**txt_inputs)
                    txt_emb = F.normalize(self._extract_embeds(txt_feat, unwrapped, "text"), dim=-1, eps=1e-5)
    
                img_inputs = self.processor(images=image, return_tensors="pt").to(device)
                patch_tokens = self._get_patch_tokens(unwrapped, img_inputs)
                if patch_tokens is None:
                    skipped += 1; continue
    
                sim = torch.matmul(patch_tokens, txt_emb.T).squeeze(0).squeeze(-1)
                n_patches = sim.shape[0]
                patch_size = int(n_patches ** 0.5)
                if patch_size * patch_size != n_patches:
                    skipped += 1; continue
    
                heatmap = sim.reshape(1, 1, patch_size, patch_size).to(torch.float32)
                heatmap_up = F.interpolate(heatmap, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
                heatmap_up = heatmap_up.squeeze().cpu().numpy()
                heatmap_up = (heatmap_up - heatmap_up.min()) / (heatmap_up.max() - heatmap_up.min() + 1e-8)
    
                max_idx = np.unravel_index(heatmap_up.argmax(), heatmap_up.shape)
                pred_y, pred_x = max_idx[0] / orig_h, max_idx[1] / orig_w
    
                if not (0.0 <= pred_x <= 1.0 and 0.0 <= pred_y <= 1.0):
                    skipped += 1; continue
    
                if (gt_bbox[0] <= pred_x <= gt_bbox[2]) and (gt_bbox[1] <= pred_y <= gt_bbox[3]):
                    pointing_correct += 1
    
                pred_box = heatmap_to_bbox(heatmap_up, threshold=0.5)
                if any(not (0.0 <= v <= 1.0) for v in pred_box):
                    skipped += 1; continue
    
                iou_sum += compute_iou(gt_bbox, pred_box)
                total_samples += 1
            except Exception:
                skipped += 1
                continue
    
        self.accelerator.wait_for_everyone()
        pointing_tensor = torch.tensor(pointing_correct, device=device)
        total_tensor = torch.tensor(total_samples, device=device)
        iou_tensor = torch.tensor(iou_sum, device=device)
    
        gathered_pointing = self.accelerator.reduce(pointing_tensor, reduction="sum").item()
        gathered_total = self.accelerator.reduce(total_tensor, reduction="sum").item()
        gathered_iou = self.accelerator.reduce(iou_tensor, reduction="sum").item()
    
        if self.accelerator.is_main_process and gathered_total > 0:
            pointing_acc = gathered_pointing / gathered_total * 100.0
            mean_iou = gathered_iou / gathered_total
            print(f"  -> RefCOCOg Done! Evaluated: {gathered_total} | Pointing Acc: {pointing_acc:.2f}% | mIoU: {mean_iou:.4f}", flush=True)
            return {"RefCOCOg_ZeroShot_Pointing": pointing_acc, "RefCOCOg_ZeroShot_mIoU": mean_iou}
    
        return {"RefCOCOg_ZeroShot_Pointing": 0.0, "RefCOCOg_ZeroShot_mIoU": 0.0}

    # ========== 3. ZERO-SHOT CLASSIFICATION & TEMPLATES ==========
    IMAGENET_TEMPLATES = [
        "a bad photo of a {}.", "a photo of many {}.", "a sculpture of a {}.",
        "a photo of the hard to see {}.", "a low resolution photo of the {}.",
        "a rendering of a {}.", "graffiti of a {}.", "a bad photo of the {}.",
        "a cropped photo of the {}.", "a tattoo of a {}.", "the embroidered {}.",
        "a photo of a hard to see {}.", "a bright photo of a {}.", "a photo of a clean {}.",
        "a photo of a dirty {}.", "a dark photo of the {}.", "a drawing of a {}.",
        "a photo of my {}.", "the plastic {}.", "a photo of the cool {}.",
        "a close-up photo of a {}.", "a black and white photo of the {}.",
        "a painting of the {}.", "a painting of a {}.", "a pixelated photo of the {}.",
        "a sculpture of the {}.", "a bright photo of the {}.", "a cropped photo of a {}.",
        "a plastic {}.", "a photo of the dirty {}.", "a jpeg corrupted photo of a {}.",
        "a blurry photo of the {}.", "a photo of the {}.", "a good photo of the {}.",
        "a rendering of the {}.", "a {} in a video game.", "a photo of one {}.",
        "a doodle of a {}.", "a close-up photo of the {}.", "a photo of a {}.",
        "the origami {}.", "the {} in a video game.", "a sketch of the {}.",
        "a doodle of the {}.", "a origami {}.", "a low resolution photo of a {}.",
        "the toy {}.", "a rendition of the {}.", "a photo of the clean {}.",
        "a photo of a large {}.", "a rendition of a {}.", "a photo of a nice {}.",
        "a photo of a weird {}.", "a blurry photo of a {}.", "a cartoon {}.",
        "art of a {}.", "a sketch of a {}.", "a embroidered {}.",
        "a pixelated photo of a {}.", "itap of the {}.", "a jpeg corrupted photo of the {}.",
        "a good photo of a {}.", "a plushie {}.", "a photo of the nice {}.",
        "a photo of the small {}.", "a photo of the weird {}.", "the cartoon {}.",
        "art of the {}.", "a drawing of the {}.", "a photo of the large {}.",
        "a black and white photo of a {}.", "the plushie {}.", "a dark photo of a {}.",
        "itap of a {}.", "graffiti of the {}.", "a toy {}.", "itap of my {}.",
        "a photo of a cool {}.", "a photo of a small {}.", "a tattoo of the {}.",
    ]

    CIFAR_TEMPLATES = [
        "a photo of a {}.",
        "a blurry photo of a {}.",
        "a close-up photo of a {}.",
        "a bright photo of a {}.",
    ]

    CALTECH101_TEMPLATES = [
        "a photo of a {}.", "a painting of a {}.", "a sketch of a {}.", "a drawing of a {}.",
        "a cartoon of a {}.", "a blurry photo of a {}.", "a good photo of a {}.",
        "a close-up photo of a {}.", "a black and white photo of a {}.", "a rendering of a {}.",
    ]

    FOOD101_TEMPLATES = [
        "a photo of {}, a type of food.",
        "a photo of the delicious {}.",
        "a photo of a {}.",
        "a close-up photo of {}.",
        "a good photo of the {}.",
    ]

    CUB_TEMPLATES = [
        "a photo of a {}, a type of bird.",
        "a photo of the {} bird.",
        "a photo of a {}.",
        "a close-up photo of a {}.",
        "a bright photo of a {}.",
    ]

    CARS_TEMPLATES = [
        "a photo of a {}.",
        "a photo of the {}.",
        "a photo of a {}, a type of car.",
        "a close-up photo of the {}.",
        "a photo of the cool {}.",
    ]

    AIRCRAFT_TEMPLATES = [
        "a photo of a {}, a type of aircraft.",
        "a photo of a {}, a type of airplane.",
        "a photo of the {}.",
        "a close-up photo of the {}.",
    ]

    PETS_TEMPLATES = [
        "a photo of a {}, a type of pet.",
        "a photo of the {} breed.",
        "a close-up photo of a {}.",
        "a photo of a {}.",
    ]

    FLOWERS_TEMPLATES = [
        "a photo of a {}, a type of flower.",
        "a photo of the {} flower.",
        "a close-up photo of a {}.",
        "a photo of a {}.",
    ]

    @torch.no_grad()
    def compute_ensemble_text_embeddings(self, model, class_names, templates, device):
        unwrapped = self.accelerator.unwrap_model(model)
        max_len = getattr(unwrapped.config.text_config, "max_position_embeddings", 77) if hasattr(unwrapped.config, 'text_config') else 77
        all_embs = []
        for class_name in class_names:
            clean_name = self._clean_class_name(class_name)
            texts = [template.format(clean_name) for template in templates]
            inputs = self.processor(text=texts, return_tensors="pt", padding="max_length", truncation=True, max_length=max_len).to(device)
            with torch.amp.autocast(device_type=device.type):
                text_feat = unwrapped.get_text_features(**inputs)
                text_emb = self._extract_embeds(text_feat, unwrapped, "text")
                text_emb = F.normalize(text_emb, dim=-1, eps=1e-5)
            class_emb = text_emb.mean(dim=0, keepdim=True)
            class_emb = F.normalize(class_emb, dim=-1, eps=1e-5)
            all_embs.append(class_emb)
        return torch.cat(all_embs, dim=0)

    @torch.no_grad()
    def run_zero_shot_classification(self, model, device, dataset_name="imagenet-1k"):
        if self.accelerator.is_main_process:
            print(f"  [Eval] Zero-shot Classification: {dataset_name}...")

        # Standard datasets
        if dataset_name == "imagenet-1k":
            dataset = self._load_dataset_with_limit("ILSVRC/imagenet-1k", split="validation", data_files={"validation": "data/validation-*.parquet"}, trust_remote_code=True, verification_mode="no_checks")
            class_names = dataset.features["label"].names
            templates = self.IMAGENET_TEMPLATES
            image_key, label_key = "image", "label"
        elif dataset_name == "caltech101":
            dataset = self._load_dataset_with_limit("dpdl-benchmark/caltech101", split="test", trust_remote_code=True)
            class_names = dataset.features["label"].names
            templates = self.CALTECH101_TEMPLATES
            image_key, label_key = "image", "label"
        elif dataset_name == "cifar10":
            dataset = self._load_dataset_with_limit("uoft-cs/cifar10", split="test", trust_remote_code=True)
            class_names = dataset.features["label"].names
            templates = self.CIFAR_TEMPLATES
            image_key, label_key = "img", "label"
        elif dataset_name == "cifar100":
            dataset = self._load_dataset_with_limit("uoft-cs/cifar100", split="test", trust_remote_code=True)
            class_names = dataset.features["fine_label"].names
            templates = self.CIFAR_TEMPLATES
            image_key, label_key = "img", "fine_label"

        # Fine-grained benchmarks
        elif dataset_name == "food101":
            dataset = self._load_dataset_with_limit("ethz/food101", split="validation", trust_remote_code=True)
            class_names = dataset.features["label"].names
            templates = self.FOOD101_TEMPLATES
            image_key, label_key = "image", "label"
        elif dataset_name == "cub200":
            dataset = self._load_dataset_with_limit("Donghyun99/CUB-200-2011", split="test", trust_remote_code=True)
            class_names = dataset.features["label"].names
            templates = self.CUB_TEMPLATES
            image_key, label_key = "image", "label"
        elif dataset_name == "stanford_cars":
            dataset = self._load_dataset_with_limit("tanganke/stanford_cars", split="test", trust_remote_code=True)
            class_names = dataset.features["label"].names
            templates = self.CARS_TEMPLATES
            image_key, label_key = "image", "label"
        elif dataset_name == "fgvc_aircraft":
            dataset = self._load_dataset_with_limit("Donghyun99/FGVC-Aircraft", split="test", trust_remote_code=True)
            class_names = dataset.features["label"].names
            templates = self.AIRCRAFT_TEMPLATES
            image_key, label_key = "image", "label"
        elif dataset_name == "oxford_pet":
            dataset = self._load_dataset_with_limit("timm/oxford-iiit-pet", split="test", trust_remote_code=True)
            class_names = dataset.features["label"].names
            templates = self.PETS_TEMPLATES
            image_key, label_key = "image", "label"
        elif dataset_name == "oxford_flowers102":
            dataset = self._load_dataset_with_limit("dpdl-benchmark/oxford_flowers102", split="test", trust_remote_code=True)
            class_names = dataset.features["label"].names
            templates = self.FLOWERS_TEMPLATES
            image_key, label_key = "image", "label"
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")

        text_embs = self.compute_ensemble_text_embeddings(model, class_names, templates, device)
        eval_split = self.get_eval_split(dataset)
        process_split = eval_split.shard(num_shards=self.accelerator.num_processes, index=self.accelerator.process_index)

        correct, total = 0, 0
        unwrapped = self.accelerator.unwrap_model(model)
        batch_imgs, batch_labels = [], []

        for item in tqdm(process_split, desc=f"ZS-{dataset_name}", disable=not self.accelerator.is_local_main_process):
            image = item[image_key].convert("RGB")
            label = item[label_key]
            batch_imgs.append(image)
            batch_labels.append(label)

            if len(batch_imgs) >= self.BATCH_SIZE:
                img_inputs = self.processor(images=batch_imgs, return_tensors="pt").to(device)
                with torch.amp.autocast(device_type=device.type):
                    img_feat = unwrapped.get_image_features(**img_inputs)
                    img_emb = self._extract_embeds(img_feat, unwrapped, "vision")
                    img_emb = F.normalize(img_emb, dim=-1, eps=1e-5)

                logits = torch.matmul(img_emb, text_embs.T)
                preds = logits.argmax(dim=-1)
                for gt, pred in zip(batch_labels, preds):
                    if pred.item() == gt:
                        correct += 1
                    total += 1

                batch_imgs.clear()
                batch_labels.clear()

        if batch_imgs:
            img_inputs = self.processor(images=batch_imgs, return_tensors="pt").to(device)
            with torch.amp.autocast(device_type=device.type):
                img_feat = unwrapped.get_image_features(**img_inputs)
                img_emb = self._extract_embeds(img_feat, unwrapped, "vision")
                img_emb = F.normalize(img_emb, dim=-1, eps=1e-5)
            logits = torch.matmul(img_emb, text_embs.T)
            preds = logits.argmax(dim=-1)
            for gt, pred in zip(batch_labels, preds):
                if pred.item() == gt:
                    correct += 1
                total += 1

        correct_tensor = torch.tensor(correct, device=device)
        total_tensor = torch.tensor(total, device=device)
        gathered_correct = self.accelerator.reduce(correct_tensor, reduction="sum").item()
        gathered_total = self.accelerator.reduce(total_tensor, reduction="sum").item()

        acc = (gathered_correct / gathered_total * 100.0) if gathered_total > 0 else 0.0
        if self.accelerator.is_main_process:
            print(f"  -> {dataset_name} Top-1 Accuracy: {acc:.2f}%")
        return {f"{dataset_name}_Top1": acc}


# ===================== MAIN EXECUTION =====================
def execute_baselines():
    accelerator = Accelerator()
    device = accelerator.device

    NUM_SAMPLES = None

    BASELINE_MODELS = {
        "CLIP-B/16": "openai/clip-vit-base-patch16",
        "CLIP-L/14": "openai/clip-vit-large-patch14",
        "SigLIP-B/16": "google/siglip-base-patch16-224",
        "SigLIP-L/16": "google/siglip-large-patch16-256",
        "SigLIP2-B/16": "google/siglip2-base-patch16-224",
        "SigLIP2-L/16": "google/siglip2-large-patch16-256",
        "OpenCLIP-L/14": "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
        "MetaCLIP-B/16": "facebook/metaclip-b16-400m",
        "MetaCLIP-L/14": "facebook/metaclip-l14-400m",
        "MetaCLIP2-B/16": "facebook/metaclip-2-worldwide-b16",
        "MetaCLIP2-L/14": "facebook/metaclip-2-worldwide-l14",
        
        "SigLIP-So400m/14": "google/siglip-so400m-patch14-384",
        "SigLIP2-So400m/14": "google/siglip2-so400m-patch14-384",
        "DFN5B-H/14": "apple/DFN5B-CLIP-ViT-H-14-378",
    }

    MODEL_BATCH_SIZES = {
        "CLIP-B/16": 1536,
        "SigLIP-B/16": 1536,
        "SigLIP2-B/16": 1536,
        "OpenCLIP-B/16": 1536,
        "MetaCLIP-B/16": 1536,
        "MetaCLIP2-B/16": 1536,
        
        "CLIP-L/14": 768,
        "SigLIP-L/16": 768,
        "SigLIP2-L/16": 768,
        "OpenCLIP-L/14": 768,
        "MetaCLIP-L/14": 768,
        "MetaCLIP2-L/14": 768,
        
        "SigLIP-So400m/14": 192,
        "SigLIP2-So400m/14": 192,
        "DFN5B-H/14": 128,
        "OpenCLIP-bigG/14": 2,
        "MetaCLIP-H/14": 8,
        "MetaCLIP2-G/14": 4,
    }

    RETRIEVAL_DATASETS = ["coco_5k", "flickr_1k"]
    STANDARD_CLS_DATASETS = ["imagenet-1k", "caltech101", "cifar10", "cifar100"]
    FINEGRAINED_DATASETS = [
        "food101",
        "cub200",
        "stanford_cars",
        "fgvc_aircraft",
        "oxford_pet",
        "oxford_flowers102"
    ]

    if accelerator.is_main_process:
        wandb.init(project="CR-VLM", name="baselines-L-finegrained")
        models_list = []
        chart_metrics = defaultdict(list)
        retrieval_rows = defaultdict(list)
        standard_cls_rows = []
        finegrained_cls_rows = []
        ground_rows = []

    for name, path in BASELINE_MODELS.items():
        if accelerator.is_main_process:
            print(f"\n{'='*80}\nDEPLOYING BASELINE: {name} ({path})\n{'='*80}", flush=True)

        processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, use_fast=False)
        model = AutoModel.from_pretrained(path, trust_remote_code=True, token=HF_TOKEN if HF_TOKEN else None).to(device)
        model.eval()

        bs = MODEL_BATCH_SIZES.get(name, 512)
        engine = Engine(processor, accelerator, num_samples=NUM_SAMPLES, batch_size=bs)

        # 1. Standard Retrieval
        retrieval_results = {}
        for ds in RETRIEVAL_DATASETS:
            ret = engine.run_standard_retrieval(model, device, ds)
            retrieval_results[ds] = ret
            torch.cuda.empty_cache(); gc.collect()

        # 2. RefCOCOg Zero-Shot Localization
        grounding = {}
        if engine._can_extract_patch_tokens(model, processor, device):
            grounding = engine.run_refcoco_grounding(model, device)
        else:
            if accelerator.is_main_process:
                print(f"  [!] WARNING: Model {name} does not support patch extraction. Skipping grounding.")
        torch.cuda.empty_cache(); gc.collect()

        # 3. Standard Classification
        std_cls_results = {}
        for ds in STANDARD_CLS_DATASETS:
            res = engine.run_zero_shot_classification(model, device, ds)
            std_cls_results[ds] = res
            torch.cuda.empty_cache(); gc.collect()

        # 4. Fine-Grained Classification
        fg_cls_results = {}
        for ds in FINEGRAINED_DATASETS:
            res = engine.run_zero_shot_classification(model, device, ds)
            fg_cls_results[ds] = res
            torch.cuda.empty_cache(); gc.collect()

        if accelerator.is_main_process:
            models_list.append(name)

            for ds in RETRIEVAL_DATASETS:
                if retrieval_results[ds]:
                    chart_metrics[f"Summary/{ds}_MeanR"].append(round(retrieval_results[ds].get(f"{ds}_Mean_Recall", 0.0), 2))
                    for m in ["I2T_R1", "I2T_R5", "I2T_R10", "T2I_R1", "T2I_R5", "T2I_R10"]:
                        chart_metrics[f"Retrieval/{m}"].append(round(retrieval_results[ds].get(f"{ds}_{m}", 0.0), 2))

            for ds in STANDARD_CLS_DATASETS:
                if std_cls_results[ds]:
                    score = round(std_cls_results[ds].get(f"{ds}_Top1", 0.0), 2)
                    chart_metrics[f"Summary/{ds}_Top1"].append(score)
                    chart_metrics[f"StandardClassification/{ds}"].append(score)

            fg_scores = []
            for ds in FINEGRAINED_DATASETS:
                if fg_cls_results[ds]:
                    score = round(fg_cls_results[ds].get(f"{ds}_Top1", 0.0), 2)
                    chart_metrics[f"FineGrained/{ds}_Top1"].append(score)
                    fg_scores.append(score)
            
            if fg_scores:
                chart_metrics["Summary/FineGrained_Mean_Top1"].append(round(float(np.mean(fg_scores)), 2))

            chart_metrics["Summary/RefCOCOg_Pointing"].append(round(grounding.get("RefCOCOg_ZeroShot_Pointing", 0.0), 2))
            chart_metrics["Summary/RefCOCOg_mIoU"].append(round(grounding.get("RefCOCOg_ZeroShot_mIoU", 0.0), 4))

            # Logging rows
            for ds in RETRIEVAL_DATASETS:
                metrics = retrieval_results.get(ds, {})
                row = [name] + [round(metrics.get(f"{ds}_{m}", 0.0), 2)
                                for m in ["I2T_R1", "I2T_R5", "I2T_R10", "T2I_R1", "T2I_R5", "T2I_R10", "Mean_Recall"]]
                retrieval_rows[ds].append(row)

            standard_cls_rows.append([name] + [round(std_cls_results[ds].get(f"{ds}_Top1", 0.0), 2) for ds in STANDARD_CLS_DATASETS if std_cls_results[ds]])
            finegrained_cls_rows.append([name] + [round(fg_cls_results[ds].get(f"{ds}_Top1", 0.0), 2) for ds in FINEGRAINED_DATASETS if fg_cls_results[ds]])
            ground_rows.append([name, round(grounding.get("RefCOCOg_ZeroShot_Pointing", 0.0), 2), round(grounding.get("RefCOCOg_ZeroShot_mIoU", 0.0), 4)])

            # Terminal printout
            print(f"\n[{name}] Evaluation Summary:")
            print("-" * 60)
            print("  STANDARD RETRIEVAL:")
            for ds in RETRIEVAL_DATASETS:
                if ds in retrieval_results and retrieval_results[ds]:
                    res = retrieval_results[ds]
                    print(f"    {ds.upper()} | Mean: {res.get(f'{ds}_Mean_Recall', 0):.2f}% | I2T R@1: {res.get(f'{ds}_I2T_R1', 0):.2f}% | T2I R@1: {res.get(f'{ds}_T2I_R1', 0):.2f}%")

            if grounding:
                print("  ZERO-SHOT GROUNDING (RefCOCOg):")
                print(f"    Pointing Acc: {grounding.get('RefCOCOg_ZeroShot_Pointing', 0):.2f}% | mIoU: {grounding.get('RefCOCOg_ZeroShot_mIoU', 0):.4f}")

            print("  STANDARD ZERO-SHOT CLASSIFICATION:")
            for ds in STANDARD_CLS_DATASETS:
                if ds in std_cls_results and std_cls_results[ds]:
                    print(f"    {ds.ljust(18)}: {std_cls_results[ds].get(f'{ds}_Top1', 0):.2f}%")

            print("  FINE-GRAINED ZERO-SHOT CLASSIFICATION:")
            for ds in FINEGRAINED_DATASETS:
                if ds in fg_cls_results and fg_cls_results[ds]:
                    print(f"    {ds.ljust(18)}: {fg_cls_results[ds].get(f'{ds}_Top1', 0):.2f}%")
            if fg_scores:
                print(f"    {'Mean Fine-Grained'.ljust(18)}: {np.mean(fg_scores):.2f}%")
            print("=" * 80 + "\n", flush=True)

        del model, processor
        torch.cuda.empty_cache(); gc.collect()

    if accelerator.is_main_process:
        final_logs = {}
        for ds, rows in retrieval_rows.items():
            cols = ["Model"] + [f"{ds}_{m}" for m in ["I2T_R1", "I2T_R5", "I2T_R10", "T2I_R1", "T2I_R5", "T2I_R10", "Mean_Recall"]]
            final_logs[f"Table/{ds}"] = wandb.Table(columns=cols, data=rows)

        std_cols = ["Model"] + [f"{ds}_Top1" for ds in STANDARD_CLS_DATASETS if any(standard_cls_rows)]
        final_logs["Table/StandardClassification"] = wandb.Table(columns=std_cols, data=standard_cls_rows)

        fg_cols = ["Model"] + [f"{ds}_Top1" for ds in FINEGRAINED_DATASETS if any(finegrained_cls_rows)]
        final_logs["Table/FineGrainedClassification"] = wandb.Table(columns=fg_cols, data=finegrained_cls_rows)

        ground_cols = ["Model", "RefCOCOg_ZeroShot_Pointing", "RefCOCOg_ZeroShot_mIoU"]
        final_logs["Table/RefCOCOg_ZeroShotLoc"] = wandb.Table(columns=ground_cols, data=ground_rows)

        for metric_name, scores in chart_metrics.items():
            tmp_table = wandb.Table(data=list(zip(models_list, scores)), columns=["Model", "Score"])
            chart_title = metric_name.split("/")[-1]
            final_logs[metric_name] = wandb.plot.bar(tmp_table, "Model", "Score", title=chart_title)

        wandb.log(final_logs)
        wandb.finish()
        print("\nEvaluation complete. Results logged to W&B.", flush=True)


if __name__ == "__main__":
    execute_baselines()
