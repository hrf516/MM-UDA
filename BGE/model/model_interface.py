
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
from bge_interface import BGEInterface
import logging

logger = logging.getLogger(__name__)


class ModelInterface(pl.LightningModule):
    def __init__(
        self,
        bge_model=None,
        model_name: str = "BAAI/BGE-VL-MLLM-S1",
        learning_rate: float = 1e-5,
        weight_decay: float = 0.01,
        temperature: float = 0.07,
        optimizer_type: str = "adamw",
        scheduler_type: str = "cosine",
        warmup_steps: int = 100,
        max_epochs: int = 10,
        round_num: int = 1,
        normalize: bool = True,
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['bge_model'])
        
        if bge_model is not None:
            self.bge_model = bge_model
        else:
            print(f"Initializing BGE model: {model_name}")
            self.bge_model = BGEInterface(
                model_name=model_name,
                device="cuda" if torch.cuda.is_available() else "cpu"
            )
        
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.temperature = temperature
        self.optimizer_type = optimizer_type
        self.scheduler_type = scheduler_type
        self.warmup_steps = warmup_steps
        self.max_epochs = max_epochs
        self.round_num = round_num
        self.normalize = normalize
        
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
        
        if hasattr(self.bge_model, 'model') and hasattr(self.bge_model.model, 'parameters'):
            self.model = self.bge_model.model
        else:
            self.dummy_param = nn.Parameter(torch.zeros(1))

    def generate_embeddings(self, data_item, is_query=False):
        text = data_item.get("text", "")
        image = data_item.get("image", None)
        
        try:
            if image is not None and text:
                embeddings = self.bge_model.get_fused_embeddings(
                    texts=[text], images=[image], is_query=is_query,
                    batch_size=1, show_progress_bar=False
                )
            elif image is not None:
                embeddings = self.bge_model.get_image_embeddings(
                    images=[image],
                    is_query=is_query,
                    batch_size=1,
                    show_progress_bar=False
                )
            else:
                embeddings = self.bge_model.get_text_embeddings(
                    texts=[text],
                    is_query=is_query,
                    batch_size=1,
                    show_progress_bar=False
                )
            
            if embeddings.shape[0] > 0:
                torch.cuda.empty_cache()
                return embeddings[0]
            else:
                raise RuntimeError("BGE returned no embedding for a training sample")
                
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
        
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
            query_emb = self.generate_embeddings(query_data, is_query=True)
            query_embeddings.append(query_emb)
            
            curr_positives = positives[i]
            curr_negatives = negatives[i]
            
            positives_count.append(len(curr_positives))
            negatives_count.append(len(curr_negatives))
            
            for pos_data in curr_positives:
                pos_emb = self.generate_embeddings(pos_data, is_query=False)
                if pos_emb != None:
                    positive_embeddings.append(pos_emb)
            
            for neg_data in curr_negatives:
                neg_emb = self.generate_embeddings(neg_data, is_query=False)
                if neg_emb != None:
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
        if positives.shape[0] == 0 or negatives.shape[0] == 0:
            return 0.0
            
        pos_sim = torch.mm(queries, positives.t())
        neg_sim = torch.mm(queries, negatives.t())
        
        max_pos_sim, _ = pos_sim.max(dim=1)
        max_neg_sim, _ = neg_sim.max(dim=1)
        
        correct = (max_pos_sim > max_neg_sim).float().sum().item()
        total = queries.size(0)
        
        return correct / total if total > 0 else 0
    
    def configure_optimizers(self):
        if hasattr(self, 'model') and hasattr(self.model, 'parameters'):
            model_params = list(self.model.parameters())
        else:
            model_params = [self.dummy_param]
        
        if self.optimizer_type.lower() == 'adam':
            optimizer = Adam(model_params, lr=self.learning_rate, weight_decay=self.weight_decay)
        else:
            optimizer = AdamW(model_params, lr=self.learning_rate, weight_decay=self.weight_decay)
        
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
        
        param_count = sum(p.numel() for p in model_params if p.requires_grad)
        print(f"Optimizer will update {param_count:,} trainable parameters")
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': scheduler_config
        }
    
    def save_embeddings(self, save_dir='embeddings'):
        os.makedirs(save_dir, exist_ok=True)
        pass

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
            
            print(f"\nRound {self.round_num} last epoch statistics:")
            print(f"Total samples: {self.high_loss_stats['total_samples']}")
            print(f"High loss samples (>0.5): {self.high_loss_stats['high_loss_samples']}")
            print(f"High loss sample ratio: {self.high_loss_stats['high_loss_samples']/self.high_loss_stats['total_samples']*100:.2f}%")
            
            if len(self.sample_losses) > 0:
                print(f"Using Gaussian Mixture Model to classify samples...")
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
                
                print(f"GMM classification completed:")
                print(f"Low loss samples: {len(low_loss_query_idxs)}")
                print(f"High loss samples: {len(high_loss_query_idxs)}")
                print(f"Query indices saved to: {low_loss_file} and {high_loss_file}")
                print(f"Use extract_samples_by_query_idx method in utils.py to extract full format data")