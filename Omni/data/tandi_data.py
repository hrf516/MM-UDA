import random
import torch
from torch.utils.data import Dataset
from utils import text_message_template, image_message_template, video_message_template , hybrid_message_template
import json
import os
from pathlib import Path

class TandiDataset(Dataset):
    def __init__(self, data_path, processor):
        self.processor = processor
        self.data = []
        
        if isinstance(data_path, str):
            with open(data_path, "r", encoding="utf-8") as f:
                training_data = json.load(f)
        else:
            training_data = data_path
        
        for query_item in training_data:
            query_metadata = query_item['query_metadata']
            query_message = self._create_message(query_metadata)
            
            positive_samples = query_item['positive_samples']
            negative_samples = query_item['negative_samples']
            
            positive_messages = []
            for pos_sample in positive_samples:
                positive_metadata = pos_sample['metadata']
                positive_message = self._create_message(positive_metadata)
                positive_messages.append(positive_message)
            
            negative_messages = []
            for neg_sample in negative_samples:
                negative_metadata = neg_sample['metadata']
                negative_message = self._create_message(negative_metadata)
                negative_messages.append(negative_message)
            
            self.data.append({
                "query": query_message,
                "positives": positive_messages,
                "negatives": negative_messages,
                "query_idx": query_item.get("query_idx", -1)
            })
    
    def _create_message(self, metadata):
        item_type = metadata.get('type', '')
        
        if item_type == 'text':
            content = metadata.get('content', metadata.get('text', ''))
            return text_message_template(content)
        elif item_type == 'image':
            image_path = metadata.get('path', metadata.get('image_url', ''))
            if not os.path.exists(image_path) and 'image_data' in metadata:
                pass
            return image_message_template(image_path)
        elif item_type == 'video':
            video_path = metadata.get('path', metadata.get('video_url', ''))
            return video_message_template(video_path)
        elif item_type in ('hybrid', 'fused'):
            content = metadata.get('content', metadata.get('text', ''))
            image_path = metadata.get('path', metadata.get('image_url', ''))
            return hybrid_message_template(content, image_path)
        else:
            content = str(metadata.get('content', ''))
            return text_message_template(content)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx] 