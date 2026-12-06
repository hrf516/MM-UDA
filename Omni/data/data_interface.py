from transformers.utils import is_flash_attn_2_available

import inspect
import importlib
import pickle as pkl
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
import json
import os
import torch
import random
from transformers import AutoProcessor, AutoTokenizer, Qwen2_5OmniThinkerForConditionalGeneration
from qwen_omni_utils import process_mm_info
from utils import generate_embeddings
from peft import PeftModel


class DInterface(pl.LightningDataModule):

    def __init__(self, num_workers=8,
                 dataset='',
                 model_path=None,
                 lora_path=None,
                 train_data_path=None,
                 val_data_path=None,
                 test_data_path=None,
                 max_length=1024,
                 **kwargs):
        super().__init__()
        self.num_workers = num_workers
        self.dataset = dataset
        self.kwargs = kwargs
        self.batch_size = kwargs.get('batch_size', 1)
        self.model_path = model_path
        self.lora_path = lora_path
        self.train_data_path = train_data_path
        self.val_data_path = val_data_path
        self.test_data_path = test_data_path
        self.max_length = max_length
        
        self.model = kwargs.get('model', None)  
        self.processor = kwargs.get('processor', None)
        self.tokenizer = self.processor.tokenizer if self.processor else None
        
        self.is_lm_task = kwargs.get('is_lm_task', False)
        
        if not self.is_lm_task:
            self.load_data_module()
        elif self.model is None or self.processor is None:
            self.init_processor_and_model()

    def init_processor_and_model(self):
        if self.model_path:
            print(f"Loading processor from {self.model_path}")
            self.processor = AutoProcessor.from_pretrained(
                self.model_path, 
                trust_remote_code=True
            )
            self.tokenizer = self.processor.tokenizer
            
            print(f"Loading base model from {self.model_path}")
            base_model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                self.model_path,
                attn_implementation="flash_attention_2" if is_flash_attn_2_available() else "sdpa",
                device_map="auto",
                torch_dtype=torch.bfloat16
            )
            
            if self.lora_path:
                print(f"Loading LoRA weights from {self.lora_path}")
                self.model = PeftModel.from_pretrained(
                    base_model,
                    self.lora_path,
                    device_map="auto"
                ).eval()
            else:
                self.model = base_model
            
            print("Model loading completed")


    def setup(self, stage=None):
        if self.is_lm_task:
            if stage == 'fit' or stage is None:
                if self.train_data_path:
                    self.trainset = self.prepare_lm_dataset(self.train_data_path)
                if self.val_data_path:
                    self.valset = self.prepare_lm_dataset(self.val_data_path)
                
            if (stage == 'test' or stage is None) and self.test_data_path:
                self.testset = self.prepare_lm_dataset(self.test_data_path)

    def prepare_lm_dataset(self, data_path):    
        print(f"Loading data from {data_path}")
        if isinstance(data_path, str):
            with open(data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        else:
            data = data_path
        
        module_name = self.dataset if self.dataset else 'tandi_data'
        try:
            module = importlib.import_module(f'data.{module_name}')
            dataset_class = getattr(module, 'TandiDataset')
            return dataset_class(data, self.processor)
        except (ImportError, AttributeError) as e:
            print(f"Error loading dataset: {e}")
            raise

    def train_dataloader(self):
        return DataLoader(
            self.trainset, 
            batch_size=self.batch_size, 
            num_workers=self.num_workers, 
            shuffle=True,
            pin_memory=False,
            collate_fn=OmniCollater(processor=self.processor, model=self.model, train=True)
        )

    def val_dataloader(self):
        if not hasattr(self, 'valset') or self.valset is None:
            return None
        return DataLoader(
            self.valset, 
            batch_size=self.batch_size, 
            num_workers=self.num_workers, 
            shuffle=False,
            pin_memory=False,
            collate_fn=OmniCollater(processor=self.processor, model=self.model, train=True)
        )

    def test_dataloader(self):
        if not hasattr(self, 'testset') or self.testset is None:
            return None
        return DataLoader(
            self.testset, 
            batch_size=self.batch_size, 
            num_workers=self.num_workers, 
            shuffle=False,
            pin_memory=False,
            collate_fn=OmniCollater(processor=self.processor, model=self.model, train=False)
        )

    def load_data_module(self):
        name = self.dataset
        camel_name = ''.join([i.capitalize() for i in name.split('_')])
        try:
            self.data_module = getattr(importlib.import_module(
                '.'+name, package=__package__), camel_name)
        except:
            raise ValueError(
                f'Invalid Dataset File Name or Invalid Class Name data.{name}.{camel_name}')

    def instancialize(self, **other_args):
        class_args = inspect.getargspec(self.data_module.__init__).args[1:]
        inkeys = self.kwargs.keys()
        args1 = {}
        for arg in class_args:
            if arg in inkeys:
                args1[arg] = self.kwargs[arg]
        args1.update(other_args)
        return self.data_module(**args1)

class OmniCollater:
    def __init__(self,
                 processor=None,
                 model=None,
                 train=False,
                 batch_process=True):
        self.processor = processor
        self.model = model
        self.train = train
        self.batch_process = batch_process
        
        self.generate_embeddings = generate_embeddings

    def __call__(self, batch):
        queries = [item["query"] for item in batch]
        
        query_idxs = [item.get("query_idx", None) for item in batch]
        
        all_positives = []
        all_negatives = []
        
        for item in batch:
            positives = item["positives"]
            negatives = item["negatives"]
            
            all_positives.append(positives)
            all_negatives.append(negatives)
        
        return {
            "query": queries,
            "positives": all_positives,
            "negatives": all_negatives,
            "query_idx": query_idxs
        }