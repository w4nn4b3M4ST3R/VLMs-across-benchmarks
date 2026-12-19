import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

import ast
import gc
import re
import time
import zlib
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from datasets import load_dataset
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, AutoModel
from accelerate import Accelerator
from huggingface_hub import login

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

COCO_VAL_DIR = os.getenv(
    "COCO_VAL_DIR",
    "/kaggle/input/datasets/awsaf49/coco-2017-dataset/coco2017/val2017"
)

def safe_load_dataset(*args, **kwargs):
    max_retries = 5
    for attempt in range(max_retries):
        try:
            return load_dataset(*args, **kwargs)
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[Network] Error from Hugging Face. Retrying ({attempt + 1}/{max_retries})...")
                time.sleep(10)
            else:
                raise e

class Engine:
    def __init__(self, processor, accelerator, num_samples=None):
        self.processor = processor
        self.accelerator = accelerator
        self.num_samples = num_samples
        self.BATCH_SIZE = 512

    def _load_dataset_with_limit(self, dataset_name, **kwargs):
        if self.num_samples is not None and 'split' in kwargs:
            split = kwargs.pop('split')
            kwargs['split'] = f"{split}[:{self.num_samples}]"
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


    @torch.inference_mode()
    def compute_batched_similarity(self, model, images_list, texts_per_image, device):
        torch.cuda.reset_peak_memory_stats()
        unwrapped_model = self.accelerator.unwrap_model(model)
    
        flat_texts = [txt for sublist in texts_per_image for txt in sublist]
        repeats = [len(txts) for txts in texts_per_image]
    
        inputs_v = self.processor(images=images_list, return_tensors="pt").to(device)
        inputs_t = self.processor(text=flat_texts, return_tensors="pt", padding=True, truncation=True).to(device)
    
        with torch.amp.autocast(device_type=device.type):
            raw_image_features = unwrapped_model.get_image_features(**inputs_v)
            raw_text_features = unwrapped_model.get_text_features(**inputs_t)
    
            image_embeds = self._extract_embeds(raw_image_features, unwrapped_model, "vision")
            text_embeds = self._extract_embeds(raw_text_features, unwrapped_model, "text")
    
            image_embeds = F.normalize(image_embeds, dim=-1, eps=1e-5)
            text_embeds = F.normalize(text_embeds, dim=-1, eps=1e-5)
    
            image_embeds_expanded = torch.repeat_interleave(image_embeds, torch.tensor(repeats, device=device), dim=0)
            sim_flat = (image_embeds_expanded * text_embeds).sum(-1)
    
        sims_list = []
        t_norm_list = []
        idx = 0
        for rep in repeats:
            sims_list.append(sim_flat[idx : idx + rep])
            t_norm_list.append(text_embeds[idx : idx + rep])
            idx += rep
    
        del inputs_v, inputs_t, image_embeds_expanded, sim_flat
    
        return sims_list, t_norm_list

    def run_scpp(self, model, device):
        if self.accelerator.is_main_process:
            print("  [Eval] Running SC++...")
        subsets = ["replace_attribute", "replace_object", "replace_relation", "swap_atribute", "swap_object"]
        scores = {}
        for subset in subsets:
            dataset_split = self._load_dataset_with_limit(
                "Aman-J/SugarCrepe_pp", name=subset, split="train", token=HF_TOKEN if HF_TOKEN else None
            )
            eval_split = self.get_eval_split(dataset_split)
            process_split = eval_split.shard(num_shards=self.accelerator.num_processes,
                                             index=self.accelerator.process_index)
            batch_imgs, batch_texts = [], []
            local_correct_itt, local_correct_ttt, local_total = 0, 0, 0

            def process_scpp_batch():
                nonlocal local_correct_itt, local_correct_ttt, local_total
                if not batch_imgs:
                    return
                sims_list, t_norm_list = self.compute_batched_similarity(model, batch_imgs, batch_texts, device)
                for sims, T_norm in zip(sims_list, t_norm_list):
                    score_p1, score_p2, score_n = sims[0].item(), sims[1].item(), sims[2].item()
                    if score_p1 > score_n and score_p2 > score_n:
                        local_correct_itt += 1
                    ttt_p1_p2 = (T_norm[0] * T_norm[1]).sum(-1).item()
                    ttt_p1_n  = (T_norm[0] * T_norm[2]).sum(-1).item()
                    ttt_p2_n  = (T_norm[1] * T_norm[2]).sum(-1).item()
                    if ttt_p1_p2 > ttt_p1_n and ttt_p1_p2 > ttt_p2_n:
                        local_correct_ttt += 1
                    local_total += 1
                batch_imgs.clear(); batch_texts.clear()
                del sims_list, t_norm_list
                gc.collect()

            for item in tqdm(process_split, desc=f"SC++: {subset}", leave=False,
                             disable=not self.accelerator.is_local_main_process):
                img_path = os.path.join(COCO_VAL_DIR, str(item["filename"]))
                if not os.path.exists(img_path):
                    continue
                batch_imgs.append(Image.open(img_path).convert('RGB'))
                batch_texts.append([item['caption'], item['caption2'], item['negative_caption']])
                if len(batch_imgs) >= self.BATCH_SIZE:
                    process_scpp_batch()
            process_scpp_batch()

            c_itt = self.accelerator.reduce(torch.tensor(local_correct_itt, device=device), reduction="sum").item()
            c_ttt = self.accelerator.reduce(torch.tensor(local_correct_ttt, device=device), reduction="sum").item()
            t_all = self.accelerator.reduce(torch.tensor(local_total, device=device), reduction="sum").item()
            scores[f"{subset}_ITT"] = (c_itt / t_all) * 100.0 if t_all > 0 else 0.0
            scores[f"{subset}_TTT"] = (c_ttt / t_all) * 100.0 if t_all > 0 else 0.0
            del eval_split, process_split, dataset_split
            gc.collect()

        itt_keys = [k for k in scores if "ITT" in k]
        ttt_keys = [k for k in scores if "TTT" in k]
        scores["Mean_ITT"] = sum(scores[k] for k in itt_keys) / len(itt_keys) if itt_keys else 0.0
        scores["Mean_TTT"] = sum(scores[k] for k in ttt_keys) / len(ttt_keys) if ttt_keys else 0.0
        return scores

    def run_aro(self, model, device):
        if self.accelerator.is_main_process:
            print("  [Eval] Running ARO...")
    
        aro_maps = {
            "VG_Attribute":   "gowitheflow/ARO-Visual-Attribution",
            "VG_Relation":    "gowitheflow/ARO-Visual-Relation",
            "COCO_Order":     "gowitheflow/ARO-COCO-order",
            "Flickr_Order":   "gowitheflow/ARO-Flickr-Order",
        }
        scores = {}
        rank = self.accelerator.process_index
    
        for task_name, repo_id in aro_maps.items():
            if self.accelerator.is_main_process:
                print(f"  [ARO] Loading {task_name}...")
            dataset_split = self._load_dataset_with_limit(repo_id, split="test", token=HF_TOKEN if HF_TOKEN else None)
            eval_split = self.get_eval_split(dataset_split)
            process_split = eval_split.shard(num_shards=self.accelerator.num_processes, index=rank)
    
            batch_imgs, batch_texts, batch_keys = [], [], []
            local_results_keys = []
            local_results_correct = []  

            def process_aro_batch():
                if not batch_imgs:
                    return
                try:
                    sims_list, _ = self.compute_batched_similarity(model, batch_imgs, batch_texts, device)
                    
                    for sims, key in zip(sims_list, batch_keys):
                        is_correct = 1 if torch.argmax(sims).item() == 0 else 0
                        local_results_keys.append(key)
                        local_results_correct.append(is_correct)
                except Exception as e:
                    print(f"[Rank {rank}] Error in process_aro_batch: {e}")
                    for _ in batch_keys:
                        local_results_keys.append("__DUMMY__")
                        local_results_correct.append(0)
                finally:
                    batch_imgs.clear(); batch_texts.clear(); batch_keys.clear()
                    if 'sims_list' in locals():
                        del sims_list
                    gc.collect()
    
            for item in tqdm(process_split, desc=f"ARO: {task_name}", leave=False,
                             disable=not self.accelerator.is_local_main_process):
                try:
                    image_data = item.get("image", item.get("images"))
                    if image_data is None:
                        continue
                    image_data = image_data.convert("RGB")
    
                    if task_name in ("VG_Attribute", "VG_Relation"):
                        bbox = item.get("bbox")
                        if bbox is not None:
                            x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
                            image_data = image_data.crop((x, y, x + w, y + h))
    
                    if task_name == "VG_Attribute":
                        attrs = item.get("attributes", ["unknown", "unknown"])
                        if isinstance(attrs, str):
                            attrs = ast.literal_eval(attrs)
                        group_key = f"{attrs[0]}_{attrs[1]}" if isinstance(attrs, list) and len(attrs) >= 2 else "unknown"
                    elif task_name == "VG_Relation":
                        group_key = item.get("relation_name", "unknown")
                    else:
                        group_key = "global"
    
                    if task_name in ("COCO_Order", "Flickr_Order"):
                        pos = str(item["correct_caption"])
                        negs = []
                        for i in range(1, 5):
                            hard_key = f"hard_text_{i}"
                            if hard_key in item and item[hard_key] is not None:
                                negs.append(str(item[hard_key]))
                        batch_texts.append([pos] + negs)
                        batch_imgs.append(image_data)
                        batch_keys.append(group_key)
                    else:
                        true = str(item["true_caption"])
                        false = str(item["false_caption"])
                        batch_texts.append([true, false])
                        batch_imgs.append(image_data)
                        batch_keys.append(group_key)
    
                    if len(batch_imgs) >= self.BATCH_SIZE:
                        process_aro_batch()
    
                except Exception as e:
                    if self.accelerator.is_local_main_process:
                        print(f"[Rank {rank}] Skipping item due to error: {e}")
                    local_results_keys.append("__DUMMY__")
                    local_results_correct.append(0)
    
            process_aro_batch()
            del eval_split, process_split, dataset_split
            gc.collect()
    
            if len(local_results_correct) == 0:
                local_results_correct.append(0)
                local_results_keys.append("__DUMMY__")
    
            def encode_str(s):
                return zlib.crc32(s.encode("utf-8"))
    
            dummy_key = encode_str("__DUMMY__")
            local_keys_int = [encode_str(k) for k in local_results_keys]
    
            local_correct_t = torch.tensor(local_results_correct, device=device, dtype=torch.long)
            local_keys_t = torch.tensor(local_keys_int, device=device, dtype=torch.long)
    
            local_correct_t = self.accelerator.pad_across_processes(local_correct_t, dim=0, pad_index=0)
            local_keys_t = self.accelerator.pad_across_processes(local_keys_t, dim=0, pad_index=dummy_key)
    
            gathered_correct = self.accelerator.gather(local_correct_t).cpu().tolist()
            gathered_keys_int = self.accelerator.gather(local_keys_t).cpu().tolist()
    
            filtered = [(int(k), int(c)) for k, c in zip(gathered_keys_int, gathered_correct) if k != dummy_key]
    
            if not filtered:
                task_score = 0.0
            else:
                keys_clean, correct_clean = zip(*filtered)
                if task_name in ("VG_Attribute", "VG_Relation"):
                    group_stats = defaultdict(lambda: {"correct": 0, "total": 0})
                    for k, c in zip(keys_clean, correct_clean):
                        group_stats[k]["correct"] += c
                        group_stats[k]["total"] += 1
                    valid_group_accuracies = []
                    for k, stats in group_stats.items():
                        if task_name == "VG_Attribute" and stats["total"] < 25:
                            continue
                        if stats["total"] > 0:
                            valid_group_accuracies.append(stats["correct"] / stats["total"])
                    if valid_group_accuracies:
                        task_score = (sum(valid_group_accuracies) / len(valid_group_accuracies)) * 100.0
                    else:
                        tot = len(correct_clean)
                        cor = sum(correct_clean)
                        task_score = (cor / tot * 100.0) if tot > 0 else 0.0
                else:
                    tot = len(correct_clean)
                    cor = sum(correct_clean)
                    task_score = (cor / tot * 100.0) if tot > 0 else 0.0
    
            scores[task_name] = task_score
            if self.accelerator.is_main_process:
                print(f"  [ARO] {task_name}: {task_score:.2f}")
    
        scores["Mean"] = sum(scores.values()) / len(scores) if scores else 0.0
        return scores

    def run_winoground(self, model, device):
        if self.accelerator.is_main_process:
            print("  [Eval] Running Winoground...")
        scores = {"Text_Acc": 0.0, "Image_Acc": 0.0, "Group_Acc": 0.0}

        dataset_split = self._load_dataset_with_limit("facebook/winoground", split="test", token=HF_TOKEN if HF_TOKEN else None)
        eval_split = self.get_eval_split(dataset_split)
        local_tc, local_ic, local_gc, local_tot = 0, 0, 0, 0
        process_split = eval_split.shard(num_shards=self.accelerator.num_processes,
                                         index=self.accelerator.process_index)

        batch_img0, batch_img1, batch_texts = [], [], []

        def process_wino_batch():
            nonlocal local_tc, local_ic, local_gc, local_tot
            if not batch_img0:
                return
            sims_0, _ = self.compute_batched_similarity(model, batch_img0, batch_texts, device)
            sims_1, _ = self.compute_batched_similarity(model, batch_img1, batch_texts, device)
            for s0, s1 in zip(sims_0, sims_1):
                text_ok = (s0[0] > s0[1]) and (s1[1] > s1[0])
                image_ok = (s0[0] > s1[0]) and (s1[1] > s0[1])
                if text_ok:
                    local_tc += 1
                if image_ok:
                    local_ic += 1
                if text_ok and image_ok:
                    local_gc += 1
                local_tot += 1
            batch_img0.clear(); batch_img1.clear(); batch_texts.clear()
            del sims_0, sims_1
            gc.collect()

        for item in tqdm(process_split, desc="Winoground", leave=False,
                         disable=not self.accelerator.is_local_main_process):
            batch_img0.append(item['image_0'].convert('RGB'))
            batch_img1.append(item['image_1'].convert('RGB'))
            batch_texts.append([item['caption_0'], item['caption_1']])
            if len(batch_img0) >= self.BATCH_SIZE:
                process_wino_batch()
        process_wino_batch()
        del eval_split, process_split, dataset_split
        gc.collect()

        tc = self.accelerator.reduce(torch.tensor(local_tc, device=device), reduction="sum").item()
        ic = self.accelerator.reduce(torch.tensor(local_ic, device=device), reduction="sum").item()
        gc_score = self.accelerator.reduce(torch.tensor(local_gc, device=device), reduction="sum").item()
        tot = self.accelerator.reduce(torch.tensor(local_tot, device=device), reduction="sum").item()

        scores["Text_Acc"] = (tc / tot) * 100.0 if tot > 0 else 0.0
        scores["Image_Acc"] = (ic / tot) * 100.0 if tot > 0 else 0.0
        scores["Group_Acc"] = (gc_score / tot) * 100.0 if tot > 0 else 0.0
        scores["Mean"] = scores["Group_Acc"]
        return scores

    def run_cv_bench(self, model, device):
        if self.accelerator.is_main_process:
            print("  [Eval] Running CV-Bench...")
        subsets = ["2D", "3D"]
        source_stats = defaultdict(lambda: {'c': 0, 't': 0})
        scores = {}

        for subset in subsets:
            dataset_split = self._load_dataset_with_limit(
                "nyu-visionx/CV-Bench", name=subset, split="test", token=HF_TOKEN if HF_TOKEN else None
            )
            eval_split = self.get_eval_split(dataset_split)
            process_split = eval_split.shard(num_shards=self.accelerator.num_processes,
                                             index=self.accelerator.process_index)
            batch_imgs, batch_texts, batch_meta = [], [], []

            def process_cv_batch():
                if not batch_imgs:
                    return
                sims_list, _ = self.compute_batched_similarity(model, batch_imgs, batch_texts, device)
                for sims, meta in zip(sims_list, batch_meta):
                    best_idx = torch.argmax(sims).item()
                    ans = meta['answer']
                    choices = meta['choices']
                    is_correct = 0

                    m = re.search(r'\(?\s*([A-E])\s*\)?', ans, re.IGNORECASE)
                    if m:
                        true_idx = ord(m.group(1).upper()) - 65
                        if 0 <= true_idx < len(choices) and best_idx == true_idx:
                            is_correct = 1
                    else:
                        try:
                            true_idx = int(ans.strip())
                            if 0 <= true_idx < len(choices) and best_idx == true_idx:
                                is_correct = 1
                        except ValueError:
                            pred_text = str(choices[best_idx]).strip().lower()
                            ans_clean = str(ans).strip().lower()
                            if pred_text == ans_clean:
                                is_correct = 1
                            elif ans_clean == chr(65 + best_idx).lower():
                                is_correct = 1

                    source_stats[meta['source']]['c'] += is_correct
                    source_stats[meta['source']]['t'] += 1
                batch_imgs.clear(); batch_texts.clear(); batch_meta.clear()
                del sims_list
                gc.collect()

            for item in tqdm(process_split, desc=f"CV-Bench: {subset}", leave=False,
                             disable=not self.accelerator.is_local_main_process):
                q = str(item['question']).strip()
                choices = item['choices']
                answer_raw = item['answer']
                batch_imgs.append(item['image'].convert('RGB'))
                batch_texts.append([f"Question: {q} Answer: {choice}." for choice in choices])
                batch_meta.append({'source': item['source'], 'answer': answer_raw, 'choices': choices})
                if len(batch_imgs) >= self.BATCH_SIZE:
                    process_cv_batch()
            process_cv_batch()
            del eval_split, process_split, dataset_split
            gc.collect()

        final_stats = {}
        for src in ['ADE20K', 'COCO', 'Omni3D']:
            c_sum = self.accelerator.reduce(torch.tensor(source_stats[src]['c'], device=device), reduction="sum").item()
            t_sum = self.accelerator.reduce(torch.tensor(source_stats[src]['t'], device=device), reduction="sum").item()
            final_stats[src] = (c_sum / t_sum * 100.0) if t_sum > 0 else 0.0

        acc_ade = final_stats['ADE20K']
        acc_coco = final_stats['COCO']
        acc_omni = final_stats['Omni3D']
        acc_2d = (acc_ade + acc_coco) / 2
        acc_3d = acc_omni

        scores['ADE20K'] = acc_ade
        scores['COCO'] = acc_coco
        scores['Omni3D'] = acc_omni
        scores['Acc_2D'] = acc_2d
        scores['Acc_3D'] = acc_3d
        scores["Accuracy"] = (acc_2d + acc_3d) / 2
        return scores

    def run_mmvp(self, model, device):
        if self.accelerator.is_main_process:
            print("  [Eval] Running MMVP...")
        dataset_split = self._load_dataset_with_limit("hunarbatra/MMVP", split="train", token=HF_TOKEN if HF_TOKEN else None)
        eval_split = self.get_eval_split(dataset_split)
    
        categories = [
            'Orientation and Direction', 'Presence of Specific Features',
            'State and Condition', 'Quantity and Count',
            'Positional and Relational Context', 'Color and Appearance',
            'Structural Characteristics', 'Texts', 'Viewpoint and Perspective'
        ]
    
        pairs = []
        for i in range(0, len(eval_split) - 1, 2):
            item1 = eval_split[i]
            item2 = eval_split[i + 1]
            pair_idx = i // 2
            cat_idx = min(pair_idx // 15, len(categories) - 1)
            cat_name = categories[cat_idx]
            pairs.append((item1, item2, cat_name))
    
        process_split = pairs[self.accelerator.process_index :: self.accelerator.num_processes]
    
        batch_img1, batch_img2, batch_text1, batch_text2 = [], [], [], []
        batch_gt1, batch_gt2, batch_cat = [], [], []
        local_cat_correct = defaultdict(int)
        local_cat_total = defaultdict(int)
    
        def process_mmvp_batch():
            if not batch_img1:
                return
            unwrapped_model = self.accelerator.unwrap_model(model)
            logit_scale = getattr(unwrapped_model, 'logit_scale', None)
            temperature = logit_scale.exp().item() if logit_scale is not None else 1.0
    
            all_imgs = batch_img1 + batch_img2
            texts_per_pair = [[t1, t2] for t1, t2 in zip(batch_text1, batch_text2)]
            all_texts = texts_per_pair + texts_per_pair
    
            sims_list, _ = self.compute_batched_similarity(model, all_imgs, all_texts, device)
            n = len(batch_img1)
            for i in range(n):
                s_img1_t1 = sims_list[i][0].item()
                s_img1_t2 = sims_list[i][1].item()
                s_img2_t1 = sims_list[n + i][0].item()
                s_img2_t2 = sims_list[n + i][1].item()

                pred1 = "img1" if s_img1_t1 > s_img2_t1 else "img2"
                pred2 = "img1" if s_img1_t2 > s_img2_t2 else "img2"
    
                gt1, gt2 = batch_gt1[i], batch_gt2[i]
                is_correct = 1 if (pred1 == gt1 and pred2 == gt2) else 0
                cat = batch_cat[i]
                local_cat_correct[cat] += is_correct
                local_cat_total[cat] += 1
    
            batch_img1.clear(); batch_img2.clear(); batch_text1.clear(); batch_text2.clear()
            batch_gt1.clear(); batch_gt2.clear(); batch_cat.clear()
            del sims_list
            gc.collect()
    
        for item1, item2, cat_name in tqdm(process_split, desc="MMVP", leave=False,
                                           disable=not self.accelerator.is_local_main_process):
            try:
                def extract_statement(item):
                    full_text = str(item['text']).strip()
                    options_str = str(item['Options']).strip()
                    match = re.search(r'\([Aa]\)\s*(.*?)\s*\([Bb]\)\s*(.*)', options_str)
                    if match:
                        opt_a, opt_b = match.group(1).strip(), match.group(2).strip()
                    else:
                        opt_a, opt_b = "yes", "no"
                    statement = opt_a if str(item['label']).lower() == 'a' else opt_b
                    return f"a photo of {statement}"
    
                batch_img1.append(item1['image'].convert('RGB'))
                batch_img2.append(item2['image'].convert('RGB'))
                batch_text1.append(extract_statement(item1))
                batch_text2.append(extract_statement(item2))
                batch_gt1.append("img1")
                batch_gt2.append("img2")
                batch_cat.append(cat_name)
                if len(batch_img1) >= self.BATCH_SIZE // 2:
                    process_mmvp_batch()
            except Exception as e:
                continue
    
        process_mmvp_batch()
        del eval_split, process_split, dataset_split
        gc.collect()
    
        scores = {}
        for cat in categories:
            corr_t = torch.tensor(local_cat_correct[cat], dtype=torch.float, device=device)
            tot_t = torch.tensor(local_cat_total[cat], dtype=torch.float, device=device)
            corr_sum = self.accelerator.reduce(corr_t, reduction="sum").item()
            tot_sum = self.accelerator.reduce(tot_t, reduction="sum").item()
            scores[cat] = (corr_sum / tot_sum * 100.0) if tot_sum > 0 else 0.0
    
        global_corr = sum(local_cat_correct.values())
        global_tot = sum(local_cat_total.values())
        global_corr_t = torch.tensor(global_corr, dtype=torch.float, device=device)
        global_tot_t = torch.tensor(global_tot, dtype=torch.float, device=device)
        global_corr_sum = self.accelerator.reduce(global_corr_t, reduction="sum").item()
        global_tot_sum = self.accelerator.reduce(global_tot_t, reduction="sum").item()
        scores["Accuracy"] = (global_corr_sum / global_tot_sum * 100.0) if global_tot_sum > 0 else 0.0
    
        return scores

    @staticmethod
    def letterbox_image(image, target_size):
        orig_w, orig_h = image.size
        scale = min(target_size[0] / orig_w, target_size[1] / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        pad_w = (target_size[0] - new_w) // 2
        pad_h = (target_size[1] - new_h) // 2
        new_image = Image.new('RGB', target_size, (124, 116, 104))
        new_image.paste(image, (pad_w, pad_h))
        return new_image

    def run_blink(self, model, device):
        if self.accelerator.is_main_process:
            print("  [Eval] Running BLINK...")
        subsets = [
            "Object_Localization", "Spatial_Relation", "Counting", "Relative_Depth", "Relative_Reflectance",
            "Visual_Correspondence", "Semantic_Correspondence", "Functional_Correspondence", "Multi-view_Reasoning",
            "Art_Style", "Visual_Similarity", "IQ_Test", "Jigsaw", "Forensic_Detection"
        ]
        scores = {}

        blink_batch_size = 16

        def get_img_from_choice(c_txt, item):
            txt = str(c_txt).lower().strip()
            if "first" in txt or "image 1" in txt or "image_1" in txt or "image1" in txt:
                return item.get('image_1')
            if "second" in txt or "image 2" in txt or "image_2" in txt or "image2" in txt:
                return item.get('image_2')
            if "third" in txt or "image 3" in txt or "image_3" in txt or "image3" in txt:
                return item.get('image_3')
            if "fourth" in txt or "image 4" in txt or "image_4" in txt or "image4" in txt:
                return item.get('image_4')
            return item.get('image_1')

        for subset in subsets:
            dataset_split = self._load_dataset_with_limit("BLINK-Benchmark/BLINK", name=subset, split="val", token=HF_TOKEN if HF_TOKEN else None)
            local_correct, local_total = 0, 0
            eval_split = self.get_eval_split(dataset_split)
            process_split = eval_split.shard(num_shards=self.accelerator.num_processes,
                                             index=self.accelerator.process_index)

            batch_imgs, batch_texts, batch_meta = [], [], []
            batch_all_imgs, batch_num_choices, batch_true_idx = [], [], []

            def process_blink_i2i_batch():
                nonlocal local_correct, local_total
                if not batch_all_imgs:
                    return
                unwrapped_model = self.accelerator.unwrap_model(model)
                inputs_v = self.processor(images=batch_all_imgs, return_tensors="pt").to(device)
                with torch.amp.autocast(device_type=device.type):
                    img_feat = unwrapped_model.get_image_features(**inputs_v)
                    img_embeds = self._extract_embeds(img_feat, unwrapped_model, "vision")
                    if len(img_embeds.shape) > 1 and img_embeds.shape[1] > 1 and len(img_embeds.shape) == 3:
                        img_embeds = img_embeds.mean(dim=1)
                    img_embeds = F.normalize(img_embeds, dim=-1, eps=1e-5)

                idx = 0
                for n_choices, true_idx in zip(batch_num_choices, batch_true_idx):
                    ref_emb = img_embeds[idx]
                    choice_embs = img_embeds[idx + 1: idx + 1 + n_choices]
                    sims = (ref_emb.unsqueeze(0) * choice_embs).sum(-1)
                    if int(sims.argmax().item()) == true_idx:
                        local_correct += 1
                    local_total += 1
                    idx += 1 + n_choices

                batch_all_imgs.clear()
                batch_num_choices.clear()
                batch_true_idx.clear()
                del inputs_v, img_feat, img_embeds
                gc.collect()

            def process_blink_i2t_batch():
                nonlocal local_correct, local_total
                if not batch_imgs:
                    return
                sims_list, _ = self.compute_batched_similarity(model, batch_imgs, batch_texts, device)
                for sims, true_idx in zip(sims_list, batch_meta):
                    if int(torch.argmax(sims).item()) == true_idx:
                        local_correct += 1
                    local_total += 1
                batch_imgs.clear()
                batch_texts.clear()
                batch_meta.clear()
                del sims_list
                gc.collect()

            for item in tqdm(process_split, desc=f"BLINK: {subset}", leave=False,
                             disable=not self.accelerator.is_local_main_process):
                try:
                    if 'answer' not in item or item['answer'] is None or str(item['answer']).strip() == "":
                        continue
                    choices = ast.literal_eval(item['choices']) if isinstance(item['choices'], str) else item['choices']
                    answer_str = str(item['answer']).strip().upper()
                    true_letter = re.sub(r'[^A-Z]', '', answer_str)
                    if not true_letter:
                        continue
                    true_idx = ord(true_letter[0]) - 65
                    question_text = str(item.get('question', '')).strip()

                    if subset in ["Art_Style", "Visual_Similarity", "IQ_Test", "Jigsaw"]:
                        img_ref = item.get('image_1')
                        if img_ref is None or isinstance(img_ref, str):
                            continue
                        img_ref = img_ref.convert('RGB')
                        c_pieces = [get_img_from_choice(c, item) for c in choices]
                        if any(p is None or isinstance(p, str) for p in c_pieces):
                            continue
                        batch_all_imgs.append(img_ref)
                        batch_all_imgs.extend([p.convert('RGB') for p in c_pieces])
                        batch_num_choices.append(len(c_pieces))
                        batch_true_idx.append(true_idx)
                        if len(batch_all_imgs) >= blink_batch_size * 2:
                            process_blink_i2i_batch()

                    elif subset == "Forensic_Detection":
                        pieces = [get_img_from_choice(c, item) for c in choices]
                        if any(p is None or isinstance(p, str) for p in pieces):
                            continue
                        choice_imgs = [p.convert('RGB') for p in pieces]
                        sim_scores, _ = self.compute_batched_similarity(
                            model, choice_imgs, [[question_text]] * len(choice_imgs), device
                        )
                        sims_tensor = torch.cat(sim_scores)
                        if int(torch.argmax(sims_tensor).item()) == true_idx:
                            local_correct += 1
                        local_total += 1
                        del choice_imgs, sim_scores, sims_tensor

                    elif subset in ["Visual_Correspondence", "Semantic_Correspondence",
                                    "Functional_Correspondence", "Multi-view_Reasoning"]:
                        raw_imgs = [item.get(f'image_{i}') for i in range(1, 5)]
                        imgs = [img.convert('RGB') for img in raw_imgs if img is not None and not isinstance(img, str)]
                        if len(imgs) == 0:
                            continue
                        if len(imgs) > 1:
                            if len(imgs) <= 2:
                                r_imgs = [self.letterbox_image(img, (112, 224)) for img in imgs]
                                img_concat = Image.new('RGB', (224, 224), (124, 116, 104))
                                img_concat.paste(r_imgs[0], (0, 0))
                                img_concat.paste(r_imgs[1], (112, 0))
                            else:
                                target_size = (112, 112)
                                r_imgs = [self.letterbox_image(img, target_size) for img in imgs]
                                img_concat = Image.new('RGB', (224, 224), (124, 116, 104))
                                img_concat.paste(r_imgs[0], (0, 0))
                                if len(r_imgs) > 1: img_concat.paste(r_imgs[1], (112, 0))
                                if len(r_imgs) > 2: img_concat.paste(r_imgs[2], (0, 112))
                                if len(r_imgs) > 3: img_concat.paste(r_imgs[3], (112, 112))
                        else:
                            img_concat = imgs[0]
                        batch_imgs.append(img_concat)
                        batch_texts.append(
                            [f"Question: {question_text.lower()} Answer: {str(c).strip()}." for c in choices]
                        )
                        batch_meta.append(true_idx)
                        if len(batch_imgs) >= blink_batch_size:
                            process_blink_i2t_batch()
                        del raw_imgs, imgs

                    else:
                        batch_imgs.append(item['image_1'].convert('RGB'))
                        batch_texts.append(
                            [f"Question: {question_text.lower()} Answer: {str(c).strip()}." for c in choices]
                        )
                        batch_meta.append(true_idx)
                        if len(batch_imgs) >= blink_batch_size:
                            process_blink_i2t_batch()

                except Exception as e:
                    continue

            process_blink_i2i_batch()
            process_blink_i2t_batch()
            del eval_split, process_split, dataset_split
            gc.collect()

            c = self.accelerator.reduce(torch.tensor(local_correct, device=device), reduction="sum").item()
            t = self.accelerator.reduce(torch.tensor(local_total, device=device), reduction="sum").item()
            if t > 0:
                scores[f"{subset}_val"] = (c / t) * 100.0

        valid_scores = [v for k, v in scores.items() if "_val" in k]
        scores["Mean"] = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0
        return scores


def execute_baselines():
    accelerator = Accelerator()
    device = accelerator.device

    NUM_SAMPLES = None

    BASELINE_MODELS = {
        "CLIP-B/16": "openai/clip-vit-base-patch16",
        "CLIP-L/14": "openai/clip-vit-large-patch14",
        "SigLIP-B/16": "google/siglip-base-patch16-224",
        "SigLIP-L/16": "google/siglip-large-patch16-256",
        "SigLIP-So400m/14": "google/siglip-so400m-patch14-384",
        "SigLIP2-B/16": "google/siglip2-base-patch16-224",
        "SigLIP2-L/16": "google/siglip2-large-patch16-256",
        "SigLIP2-So400m/14": "google/siglip2-so400m-patch14-384",
        "OpenCLIP-L/14": "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
        "MetaCLIP-B/16": "facebook/metaclip-b16-400m",
        "MetaCLIP-L/14": "facebook/metaclip-l14-400m",
        "MetaCLIP2-B/16": "facebook/metaclip-2-worldwide-b16",
        "MetaCLIP2-L/14": "facebook/metaclip-2-worldwide-l14",
        "DFN5B-H/14": "apple/DFN5B-CLIP-ViT-H-14-378",
    }

    if accelerator.is_main_process:
        wandb.init(project="CR-VLM", name="baselines-L")
        models_list = []
        chart_metrics = defaultdict(list)

    for name, path in BASELINE_MODELS.items():
        if accelerator.is_main_process:
            print(f"\n" + "="*80)
            print(f"DEPLOYING BASELINE: {name} ({path})")
            print("="*80)

        processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        model = AutoModel.from_pretrained(path, trust_remote_code=True, token=HF_TOKEN if HF_TOKEN else None).to(device)
        model.eval()

        engine = Engine(processor, accelerator, num_samples=NUM_SAMPLES)

        scpp = engine.run_scpp(model, device)
        if accelerator.is_main_process:
            print("\n--- SC++ ---")
            for k, v in scpp.items(): print(f"  {k}: {v:.2f}")
        torch.cuda.empty_cache(); gc.collect()

        aro = engine.run_aro(model, device)
        if accelerator.is_main_process:
            print("\n--- ARO ---")
            for k, v in aro.items(): print(f"  {k}: {v:.2f}")
        torch.cuda.empty_cache(); gc.collect()

        wino = engine.run_winoground(model, device)
        if accelerator.is_main_process:
            print("\n--- Winoground ---")
            for k, v in wino.items(): print(f"  {k}: {v:.2f}")
        torch.cuda.empty_cache(); gc.collect()

        cvb = engine.run_cv_bench(model, device)
        if accelerator.is_main_process:
            print("\n--- CV-Bench ---")
            for k, v in cvb.items(): print(f"  {k}: {v:.2f}")
        torch.cuda.empty_cache(); gc.collect()

        mmvp = engine.run_mmvp(model, device)
        if accelerator.is_main_process:
            print("\n--- MMVP ---")
            if isinstance(mmvp, dict):
                for k, v in mmvp.items(): print(f"  {k}: {v:.2f}")
        torch.cuda.empty_cache(); gc.collect()

        blink = engine.run_blink(model, device)
        if accelerator.is_main_process:
            print("\n--- BLINK ---")
            for k, v in blink.items(): print(f"  {k}: {v:.2f}")
        torch.cuda.empty_cache(); gc.collect()

        if accelerator.is_main_process:
            models_list.append(name)

            chart_metrics["Summary/SC++_ITT"].append(round(scpp.get('Mean_ITT', 0.0), 2))
            chart_metrics["Summary/SC++_TTT"].append(round(scpp.get('Mean_TTT', 0.0), 2))
            chart_metrics["Summary/ARO"].append(round(aro.get('Mean', 0.0), 2))
            chart_metrics["Summary/Winoground"].append(round(wino.get('Group_Acc', 0.0), 2))
            chart_metrics["Summary/CVBench"].append(round(cvb.get('Accuracy', 0.0), 2))
            chart_metrics["Summary/MMVP"].append(round(mmvp.get('Accuracy', 0.0), 2) if isinstance(mmvp, dict) else round(mmvp, 2))
            chart_metrics["Summary/BLINK"].append(round(blink.get('Mean', 0.0), 2))

            scpp_subs = ["replace_attribute", "replace_object", "replace_relation", "swap_atribute", "swap_object"]
            for s in scpp_subs:
                chart_metrics[f"SC++_ITT/{s}"].append(round(scpp.get(f"{s}_ITT", 0.0), 2))
                chart_metrics[f"SC++_TTT/{s}"].append(round(scpp.get(f"{s}_TTT", 0.0), 2))

            aro_subs = ["VG_Attribute", "VG_Relation", "COCO_Order", "Flickr_Order"]
            for s in aro_subs:
                chart_metrics[f"ARO/{s}"].append(round(aro.get(s, 0.0), 2))

            cvb_subs = ["ADE20K", "COCO", "Omni3D", "Acc_2D", "Acc_3D"]
            for s in cvb_subs:
                chart_metrics[f"CVBench/{s}"].append(round(cvb.get(s, 0.0), 2))

            chart_metrics["Winoground/Text_Acc"].append(round(wino.get("Text_Acc", 0.0), 2))
            chart_metrics["Winoground/Image_Acc"].append(round(wino.get("Image_Acc", 0.0), 2))

            mmvp_cats = [
                'Orientation and Direction', 'Presence of Specific Features',
                'State and Condition', 'Quantity and Count',
                'Positional and Relational Context', 'Color and Appearance',
                'Structural Characteristics', 'Texts', 'Viewpoint and Perspective'
            ]
            if isinstance(mmvp, dict):
                for cat in mmvp_cats:
                    chart_metrics[f"MMVP/{cat}"].append(round(mmvp.get(cat, 0.0), 2))

            blink_subs = [
                "Object_Localization", "Spatial_Relation", "Counting", "Relative_Depth", "Relative_Reflectance",
                "Visual_Correspondence", "Semantic_Correspondence", "Functional_Correspondence", "Multi-view_Reasoning",
                "Art_Style", "Visual_Similarity", "IQ_Test", "Jigsaw", "Forensic_Detection"
            ]
            for s in blink_subs:
                chart_metrics[f"BLINK/{s}"].append(round(blink.get(f"{s}_val", 0.0), 2))

            scpp_table = wandb.Table(columns=["Model"] + [f"{s}_ITT" for s in scpp_subs] + ["Mean_ITT"] +
                                    [f"{s}_TTT" for s in scpp_subs] + ["Mean_TTT"])
            scpp_row = [name] + [round(scpp.get(f"{s}_ITT", 0.0), 2) for s in scpp_subs] + \
                       [round(scpp.get('Mean_ITT', 0.0), 2)] + \
                       [round(scpp.get(f"{s}_TTT", 0.0), 2) for s in scpp_subs] + \
                       [round(scpp.get('Mean_TTT', 0.0), 2)]
            scpp_table.add_data(*scpp_row)

            aro_table = wandb.Table(columns=["Model"] + aro_subs + ["Mean"])
            aro_row = [name] + [round(aro.get(s, 0.0), 2) for s in aro_subs] + [round(aro.get('Mean', 0.0), 2)]
            aro_table.add_data(*aro_row)

            cvb_table = wandb.Table(columns=["Model"] + cvb_subs + ["Accuracy"])
            cvb_row = [name] + [round(cvb.get(s, 0.0), 2) for s in cvb_subs] + [round(cvb.get('Accuracy', 0.0), 2)]
            cvb_table.add_data(*cvb_row)

            wino_table = wandb.Table(columns=["Model", "Text_Acc", "Image_Acc", "Group_Acc"])
            wino_table.add_data(name, round(wino.get("Text_Acc", 0.0), 2),
                                round(wino.get("Image_Acc", 0.0), 2),
                                round(wino.get("Group_Acc", 0.0), 2))

            blink_table = wandb.Table(columns=["Model"] + blink_subs + ["Mean"])
            blink_row = [name] + [round(blink.get(f"{s}_val", 0.0), 2) for s in blink_subs] + [round(blink.get('Mean', 0.0), 2)]
            blink_table.add_data(*blink_row)

            mmvp_table = wandb.Table(columns=["Model"] + mmvp_cats + ["Accuracy"])
            if isinstance(mmvp, dict):
                mmvp_row = [name] + [round(mmvp.get(cat, 0.0), 2) for cat in mmvp_cats] + [round(mmvp.get('Accuracy', 0.0), 2)]
                mmvp_table.add_data(*mmvp_row)
            
            final_logs = {
                "Table/SCPP": scpp_table,
                "Table/ARO": aro_table,
                "Table/CVBench": cvb_table,
                "Table/Winoground": wino_table,
                "Table/BLINK": blink_table,
                "Table/MMVP": mmvp_table,
            }

            for metric_name, scores in chart_metrics.items():
                tmp_table = wandb.Table(data=list(zip(models_list, scores)), columns=["Model", "Score"])
                chart_title = metric_name.split("/")[-1]
                final_logs[metric_name] = wandb.plot.bar(tmp_table, "Model", "Score", title=chart_title)

            wandb.log(final_logs)

        del model, processor
        torch.cuda.empty_cache(); gc.collect()

    if accelerator.is_main_process:
        wandb.finish()

if __name__ == "__main__":
    execute_baselines()
