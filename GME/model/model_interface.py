
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import json
from sklearn.mixture import GaussianMixture

import logging
import math
import base64
from io import BytesIO
import requests
from PIL import Image

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 1000 * 28 * 28
MAX_RATIO = 200


def round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)

    if max(h_bar, w_bar) / min(h_bar, w_bar) > MAX_RATIO:
        logging.warning(
            f"Absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(h_bar, w_bar) / min(h_bar, w_bar)}"
        )
        if h_bar > w_bar:
            h_bar = w_bar * MAX_RATIO
        else:
            w_bar = h_bar * MAX_RATIO
    return h_bar, w_bar


def fetch_image(image: str | Image.Image, size_factor: int = IMAGE_FACTOR) -> Image.Image:
    image_obj = None
    if isinstance(image, Image.Image):
        image_obj = image
    elif image.startswith("http://") or image.startswith("https://"):
        image_obj = Image.open(requests.get(image, stream=True).raw)
    elif image.startswith("file://"):
        image_obj = Image.open(image[7:])
    elif image.startswith("data:image"):
        if "base64," in image:
            _, base64_data = image.split("base64,", 1)
            data = base64.b64decode(base64_data)
            image_obj = Image.open(BytesIO(data))
    else:
        image_obj = Image.open(image)
    if image_obj is None:
        raise ValueError(f"Unrecognized image input, support local path, http url, base64 and PIL.Image, got {image}")
    image = image_obj.convert("RGB")
    
    width, height = image.size
    resized_height, resized_width = smart_resize(
        height,
        width,
        factor=size_factor,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
    )
    image = image.resize((resized_width, resized_height))

    return image


class ModelInterface(pl.LightningModule):
    def __init__(
        self,
        base_model=None,
        processor=None,
        learning_rate: float = 1e-5,
        weight_decay: float = 0.01,
        temperature: float = 0.07,
        optimizer_type: str = "adamw",
        scheduler_type: str = "cosine",
        warmup_steps: int = 100,
        max_epochs: int = 10,
        round_num: int = 1,
        max_length = 400,
        normalize: bool = True,
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['base_model', 'processor'])
        
        if base_model is not None:
            self.model = base_model
            self.add_module('model', self.model)
        else:
            raise ValueError("base_model不能为None")
            
        if processor is not None:
            self.processor = processor
        else:
            raise ValueError("processor不能为None")
        
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.temperature = temperature
        self.optimizer_type = optimizer_type
        self.scheduler_type = scheduler_type
        self.warmup_steps = warmup_steps
        self.max_epochs = max_epochs
        self.round_num = round_num
        self.max_length = max_length
        self.normalize = normalize
        self.defualt_instruction = 'You are a helpful assistant.'
        self.sep = ' '
        
        self.all_query_embeddings = []
        self.all_positive_embeddings = []
        self.all_negative_embeddings = []
        self.all_positives_count = []
        self.all_negatives_count = []
        
        self.high_loss_count = 0
        self.high_loss_stats = {
            'total_samples': 0,
            'high_loss_samples': 0,
            'epoch': self.max_epochs - 1,
            'round': self.round_num
        }
        
        self.sample_losses = []
        self.sample_data = []

    def gme_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        pooling_mask: Optional[torch.LongTensor] = None,
        **kwargs
    ) -> torch.Tensor:
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        text_model = getattr(base.model, "language_model", base.model)
        vision_model = getattr(base, "visual", None)
        if vision_model is None:
            vision_model = base.model.visual
        if inputs_embeds is None:
            inputs_embeds = base.get_input_embeddings()(input_ids)
            if pixel_values is not None:
                pixel_values = pixel_values.type(next(vision_model.parameters()).dtype)
                image_embeds = vision_model(pixel_values, grid_thw=image_grid_thw).to(inputs_embeds.device)
                image_mask = input_ids == base.config.image_token_id
                inputs_embeds[image_mask] = image_embeds.to(inputs_embeds.dtype)
            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        outputs = text_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
        )

        pooling_mask = attention_mask if pooling_mask is None else pooling_mask
        left_padding = (pooling_mask[:, -1].sum() == pooling_mask.shape[0])
        if left_padding:
            embeddings = outputs.last_hidden_state[:, -1]
        else:
            sequence_lengths = pooling_mask.sum(dim=1) - 1
            batch_size = outputs.last_hidden_state.shape[0]
            embeddings = outputs.last_hidden_state[torch.arange(
                batch_size, device=outputs.last_hidden_state.device
            ), sequence_lengths]
        if self.normalize:
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.contiguous()

    def embed_batch(self, texts: list[str], images: list[Image.Image], is_query=True, instruction=None, **kwargs):
        device = next(self.model.model.parameters()).device
        
        input_texts, input_images = list(), list()
        for t, i in zip(texts, images):
            if not is_query or instruction is None:
                instruction = self.defualt_instruction
            input_str = ''
            if i is not None:
                input_str += '<|vision_start|><|image_pad|><|vision_end|>'
                i = fetch_image(i)
                input_images.append(i)
            if t is not None:
                input_str += t
            msg = f'<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{input_str}<|im_end|>\n<|im_start|>assistant\n<|endoftext|>'
            input_texts.append(msg)

        inputs = self.processor(
            text=input_texts,
            images=input_images or None,
            padding="longest",
            truncation=True,
            max_length=400,
            return_tensors='pt'
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        if self.training:
            embeddings = self.gme_forward(**inputs)
        else:
            with torch.no_grad():
                embeddings = self.gme_forward(**inputs)
        return embeddings
        
    def generate_embeddings(self, data_item):
        text = data_item.get("text", "")
        image = data_item.get("image", None)
        
        texts = [text] if text else [None]
        images = [image] if image else [None]
        
        embeddings = self.embed_batch(texts=texts, images=images)
        
        return embeddings.squeeze(0)
        
    def forward(self, batch):
        queries = batch['query']
        positives = batch['positives']
        negatives = batch['negatives']
        
        query_embeddings = []
        positive_embeddings = []
        negative_embeddings = []
        positives_count = []
        negatives_count = []
        
        for i, query_data in enumerate(queries):
            query_emb = self.generate_embeddings(query_data)
            query_embeddings.append(query_emb)
            
            curr_positives = positives[i]
            curr_negatives = negatives[i]
            
            positives_count.append(len(curr_positives))
            negatives_count.append(len(curr_negatives))
            
            for pos_data in curr_positives:
                pos_emb = self.generate_embeddings(pos_data)
                positive_embeddings.append(pos_emb)
            
            for neg_data in curr_negatives:
                neg_emb = self.generate_embeddings(neg_data)
                negative_embeddings.append(neg_emb)
        
        query_embeddings = torch.stack(query_embeddings)
        positive_embeddings = torch.stack(positive_embeddings) if positive_embeddings else torch.zeros((0, query_embeddings.size(1)), device=query_embeddings.device)
        negative_embeddings = torch.stack(negative_embeddings) if negative_embeddings else torch.zeros((0, query_embeddings.size(1)), device=query_embeddings.device)
        
        return {
            'query_embeddings': query_embeddings,
            'positive_embeddings': positive_embeddings,
            'negative_embeddings': negative_embeddings,
            'positives_count': positives_count,
            'negatives_count': negatives_count
        }
    
    def _compute_info_nce_loss(self, query_emb, positive_embs, negative_embs):
        query_emb = F.normalize(query_emb, dim=1)
        positive_embs = F.normalize(positive_embs, dim=1)
        negative_embs = F.normalize(negative_embs, dim=1)
        
        batch_losses = []
        
        start_pos = 0
        start_neg = 0
        
        for idx, (pos_count, neg_count) in enumerate(zip(self.positives_count, self.negatives_count)):
            q_emb = query_emb[idx].unsqueeze(0)
            
            p_embs = positive_embs[start_pos:start_pos + pos_count]
            n_embs = negative_embs[start_neg:start_neg + neg_count]
            
            start_pos += pos_count
            start_neg += neg_count
            
            pos_logits = torch.mm(q_emb, p_embs.t()) / self.temperature
            
            neg_logits = torch.mm(q_emb, n_embs.t()) / self.temperature
            
            logits = torch.cat([pos_logits, neg_logits], dim=1)
            
            labels = torch.zeros(1, dtype=torch.long, device=logits.device)
            
            for pos_idx in range(pos_count):
                pos_labels = torch.tensor([pos_idx], dtype=torch.long, device=logits.device)
                item_loss = F.cross_entropy(logits, pos_labels)
                batch_losses.append(item_loss)
        
        loss = torch.stack(batch_losses).mean()
        return loss
    
    def training_step(self, batch, batch_idx):
        embeddings = self(batch)
        query_embeddings = embeddings['query_embeddings']
        positive_embeddings = embeddings['positive_embeddings']
        negative_embeddings = embeddings['negative_embeddings']
        
        self.positives_count = embeddings['positives_count']
        self.negatives_count = embeddings['negatives_count']
        
        loss = self._compute_info_nce_loss(query_embeddings, positive_embeddings, negative_embeddings)
        
        if self.current_epoch == self.max_epochs - 1:
            for i, q in enumerate(batch['query']):
                query_idx = batch.get('query_idx', [None] * len(batch['query']))[i]
                if not query_idx and 'query_idx' in batch and i < len(batch['query_idx']):
                    query_idx = batch['query_idx'][i]
                
                sample_info = {
                    'query_idx': query_idx,
                    'loss': loss.item()
                }
                self.sample_losses.append(loss.item())
                self.sample_data.append(sample_info)
            
            if loss > 0.5:
                self.high_loss_count += 1
        
        self.log('train_loss', loss, prog_bar=True)
        has_val_dataloader = False
        if hasattr(self.trainer, 'datamodule'):
            try:
                has_val_dataloader = self.trainer.datamodule.val_dataloader() is not None
            except:
                pass
        
        if not has_val_dataloader:
            q_emb = F.normalize(query_embeddings, dim=1)
            p_emb = F.normalize(positive_embeddings, dim=1)
            n_emb = F.normalize(negative_embeddings, dim=1)
            
            accuracy = self._compute_accuracy(q_emb, p_emb, n_emb)
            self.log('train_accuracy', accuracy, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        pass

    def on_validation_epoch_end(self):
        pass
    
    def _compute_accuracy(self, queries, positives, negatives):
        pos_sim = torch.mm(queries, positives.t())
        neg_sim = torch.mm(queries, negatives.t())
        
        max_pos_sim, _ = pos_sim.max(dim=1)
        max_neg_sim, _ = neg_sim.max(dim=1)
        
        correct = (max_pos_sim > max_neg_sim).float().sum().item()
        total = queries.size(0)
        
        return correct / total if total > 0 else 0
    
    def configure_optimizers(self):
        
        if self.optimizer_type.lower() == 'adam':
            optimizer = Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        else:
            optimizer = AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        
        if self.scheduler_type.lower() == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=self.max_epochs, eta_min=1e-6)
            scheduler_config = {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1
            }
        else:
            monitor_metric = 'train_loss'
            
            try:
                if hasattr(self.trainer, 'datamodule') and self.trainer.datamodule.val_dataloader() is not None:
                    monitor_metric = 'val_loss'
            except:
                pass
                
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
            scheduler_config = {
                'scheduler': scheduler,
                'interval': 'epoch',
                'monitor': monitor_metric,
                'frequency': 1
            }
        
        param_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"优化器将更新 {param_count:,} 个可训练参数")
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': scheduler_config
        }
    
    def save_embeddings(self, save_dir='embeddings'):
        os.makedirs(save_dir, exist_ok=True)
        pass
    
    def print_parameter_info(self):
        print("="*50)
        print("模型参数信息:")
        
        interface_params = list(self.parameters())
        interface_trainable = sum(p.numel() for p in interface_params if p.requires_grad)
        print(f"ModelInterface总参数: {sum(p.numel() for p in interface_params):,}")
        print(f"ModelInterface可训练参数: {interface_trainable:,}")
        
        if self.model is not None and hasattr(self.model, 'parameters'):
            base_params = list(self.model.parameters())
            base_trainable = sum(p.numel() for p in base_params if p.requires_grad)
            print(f"Base模型总参数: {sum(p.numel() for p in base_params):,}")
            print(f"Base模型可训练参数: {base_trainable:,}")
        else:
            print("Base模型: 无参数或未正确设置")
        
        print("="*50)

    def on_train_epoch_end(self):
        if self.current_epoch == self.max_epochs - 1:
            self.high_loss_stats['high_loss_samples'] = self.high_loss_count
            self.high_loss_stats['total_samples'] = self.trainer.num_training_batches * self.trainer.train_dataloader.batch_size
            
            stats_dir = os.environ.get("GMM_STATS_DIR", "stats")
            high_low_dir = os.environ.get("GMM_HIGH_LOW_DIR", "data")
            
            os.makedirs(stats_dir, exist_ok=True)
            os.makedirs(high_low_dir, exist_ok=True)
            
            output_file = os.path.join(stats_dir, "high_loss_stats.json")
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(self.high_loss_stats, f, ensure_ascii=False, indent=2)
            
            print(f"\n轮次 {self.round_num} 最后一个epoch统计信息:")
            print(f"总样本数: {self.high_loss_stats['total_samples']}")
            print(f"高loss样本数(>0.5): {self.high_loss_stats['high_loss_samples']}")
            print(f"高loss样本比例: {self.high_loss_stats['high_loss_samples']/self.high_loss_stats['total_samples']*100:.2f}%")
            
            if len(self.sample_losses) > 0:
                print(f"使用高斯混合模型对样本进行分类...")
                X = np.array(self.sample_losses).reshape(-1, 1)
                
                if len(X) >= 2 and np.unique(X).size >= 2:
                    gmm = GaussianMixture(n_components=2, random_state=42)
                    gmm.fit(X)
                    labels = gmm.predict(X)
                    means = gmm.means_.flatten()
                    high_loss_cluster = int(np.argmax(means))
                else:
                    # A single/distinct loss cannot identify two GMM components.
                    labels = np.zeros(len(X), dtype=int)
                    high_loss_cluster = 1

                low_loss_query_idxs = []
                high_loss_query_idxs = []
                
                for i, label in enumerate(labels):
                    sample = self.sample_data[i]
                    query_idx = sample.get('query_idx')
                    
                    if query_idx is not None:
                        if label == high_loss_cluster:
                            high_loss_query_idxs.append(query_idx)
                        else:
                            low_loss_query_idxs.append(query_idx)
                
                low_loss_file = os.path.join(high_low_dir, "low_loss_query_idxs.json")
                high_loss_file = os.path.join(high_low_dir, "high_loss_query_idxs.json")
                
                with open(low_loss_file, 'w', encoding='utf-8') as f:
                    json.dump(low_loss_query_idxs, f, ensure_ascii=False)
                
                with open(high_loss_file, 'w', encoding='utf-8') as f:
                    json.dump(high_loss_query_idxs, f, ensure_ascii=False)
                
                print(f"GMM分类完成:")
                print(f"低loss样本数: {len(low_loss_query_idxs)}")
                print(f"高loss样本数: {len(high_loss_query_idxs)}")
                print(f"Query索引已保存至: {low_loss_file} 和 {high_loss_file}")
                print(f"可使用utils.py中的extract_samples_by_query_idx方法提取完整格式的数据")