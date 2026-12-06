import random
import torch
from torch.utils.data import Dataset
import json
import os
from pathlib import Path
from PIL import Image

class TandiDataset(Dataset):
    def __init__(self, data_path, processor=None):
        self.data = []
        
        if isinstance(data_path, str):
            with open(data_path, "r", encoding="utf-8") as f:
                training_data = json.load(f)
        else:
            training_data = data_path
        
        for query_item in training_data:
            query_metadata = query_item['query_metadata']
            query_data = self._extract_data(query_metadata)
            
            query_idx = query_item.get('query_idx', -1)
            
            positive_samples = query_item['positive_samples']
            negative_samples = query_item['negative_samples']
            
            positive_data = []
            for pos_sample in positive_samples:
                positive_metadata = pos_sample['metadata']
                pos_data = self._extract_data(positive_metadata)
                positive_data.append(pos_data)
            
            negative_data = []
            for neg_sample in negative_samples:
                negative_metadata = neg_sample['metadata']
                neg_data = self._extract_data(negative_metadata)
                negative_data.append(neg_data)
            
            self.data.append({
                "query": query_data,
                "positives": positive_data,
                "negatives": negative_data,
                "query_idx": query_idx
            })
    
    def _extract_data(self, metadata):
        item_type = metadata.get('type', '')
        
        if item_type == 'text':
            content = metadata.get('content', metadata.get('text', ''))
            return {
                "text": content,
                "image": None
            }
        elif item_type == 'image':
            image_path = metadata.get('path', metadata.get('image_url', ''))
            text_content = metadata.get('content', metadata.get('text', ''))
            
            image = None
            if image_path and os.path.exists(image_path):
                try:
                    image = Image.open(image_path).convert('RGB')
                except Exception as e:
                    print(f"无法加载图像 {image_path}: {e}")
                    image = None
            elif image_path and (image_path.startswith('http://') or image_path.startswith('https://')):
                image = image_path
            
            return {
                "text": text_content if text_content else "",
                "image": image
            }
        elif item_type in ('hybrid', 'fused'):
            content = metadata.get('content', metadata.get('text', ''))
            image_path = metadata.get('path', metadata.get('image_url', ''))
            text_content = metadata.get('content', metadata.get('text', ''))
            
            image = None
            if image_path and os.path.exists(image_path):
                try:
                    image = Image.open(image_path).convert('RGB')
                except Exception as e:
                    print(f"无法加载图像 {image_path}: {e}")
                    image = None
            elif image_path and (image_path.startswith('http://') or image_path.startswith('https://')):
                image = image_path

            return {
                "text": content,
                "image": image
            }
        elif item_type == 'video':
            video_path = metadata.get('path', metadata.get('video_url', ''))
            text_content = metadata.get('content', metadata.get('text', f'视频: {video_path}'))
            
            return {
                "text": text_content,
                "image": None
            }
        else:
            content = str(metadata.get('content', ''))
            return {
                "text": content,
                "image": None
            }
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx] 