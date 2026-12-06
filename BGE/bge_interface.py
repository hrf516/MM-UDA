from transformers.utils import is_flash_attn_2_available
import torch
from transformers import AutoModel
from PIL import Image
import logging
import numpy as np
from typing import List, Union, Optional
from tqdm import tqdm

logger = logging.getLogger(__name__)

class BGEInterface:
    
    def __init__(self, model_name: str = "BAAI/BGE-VL-MLLM-S1", device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self._load_model()
    
    def _load_model(self):
        try:
            logger.info(f"开始加载BGE模型: {self.model_name}")
            
            self.model = AutoModel.from_pretrained(
                self.model_name, 
                trust_remote_code=True,
                attn_implementation="flash_attention_2" if is_flash_attn_2_available() else "sdpa",
                torch_dtype=torch.bfloat16,
                device_map="cuda:0"
            )
            self.model.eval()
            self.model.to(self.device)
            
            with torch.set_grad_enabled(self.model.training and torch.is_grad_enabled()):
                self.model.set_processor(self.model_name)
            
            logger.info("BGE模型加载完成")
            
        except Exception as e:
            logger.error(f"加载BGE模型失败: {str(e)}")
            raise
    
    def get_text_embeddings(self, 
                           texts: List[str], 
                           instruction: Optional[str] = None,
                           is_query: bool = False,
                           batch_size: int = 8,
                           show_progress_bar: bool = True) -> torch.Tensor:
        if batch_size is None or batch_size <= 0:
            batch_size = 8
            logger.warning(f"batch_size 参数无效，使用默认值 {batch_size}")
            
        all_embeddings = []
        
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        iterator = tqdm(range(total_batches), desc="生成文本嵌入") if show_progress_bar else range(total_batches)
        
        for batch_idx in iterator:
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, len(texts))
            batch_texts = texts[batch_start:batch_end]
            
            try:
                with torch.set_grad_enabled(self.model.training and torch.is_grad_enabled()):
                    batch_embeddings = []
                    for text in batch_texts:
                        mode = "q" if is_query else "c"
                        
                        if is_query and instruction:
                            inputs = self.model.data_process(
                                text=text,
                                q_or_c=mode,
                                task_instruction=instruction
                            )
                        else:
                            inputs = self.model.data_process(
                                text=text,
                                q_or_c=mode
                            )
                        
                        embedding = self.model(**inputs, output_hidden_states=True)[:, -1, :]
                        embedding = torch.nn.functional.normalize(embedding, dim=-1)
                        batch_embeddings.append(embedding)
                    
                    if batch_embeddings:
                        batch_tensor = torch.cat(batch_embeddings, dim=0)
                        all_embeddings.append(batch_tensor)
                        
            except Exception as e:
                logger.error(f"处理文本批次 {batch_idx+1} 时出错: {str(e)}")
                raise
        
        if all_embeddings:
            return torch.cat(all_embeddings, dim=0)
        else:
            return torch.empty(0, 0)
    
    def get_image_embeddings(self, 
                           images: List[Union[str, Image.Image]], 
                           instruction: Optional[str] = None,
                           is_query: bool = False,
                           batch_size: int = 4,
                           show_progress_bar: bool = True) -> torch.Tensor:
        if batch_size is None or batch_size <= 0:
            batch_size = 4
            logger.warning(f"batch_size 参数无效，使用默认值 {batch_size}")
            
        all_embeddings = []
        
        total_batches = (len(images) + batch_size - 1) // batch_size
        
        iterator = tqdm(range(total_batches), desc="生成图像嵌入") if show_progress_bar else range(total_batches)
        
        for batch_idx in iterator:
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, len(images))
            batch_images = images[batch_start:batch_end]
            
            try:
                with torch.set_grad_enabled(self.model.training and torch.is_grad_enabled()):
                    processed_images = []
                    for img in batch_images:
                        if isinstance(img, str):
                            processed_images.append(img)
                        else:
                            logger.warning(f"BGE模型只支持图像路径字符串，跳过PIL Image对象")
                    
                    if processed_images:
                        mode = "q" if is_query else "c"
                        
                        if is_query and instruction:
                            inputs = self.model.data_process(
                                images=processed_images,
                                q_or_c=mode,
                                task_instruction=instruction
                            )
                        else:
                            inputs = self.model.data_process(
                                images=processed_images,
                                q_or_c=mode
                            )
                        
                        embeddings = self.model(**inputs, output_hidden_states=True)[:, -1, :]
                        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
                        all_embeddings.append(embeddings)
                        
            except Exception as e:
                logger.error(f"处理图像批次 {batch_idx+1} 时出错: {str(e)}")
                raise
        
        if all_embeddings:
            return torch.cat(all_embeddings, dim=0)
        else:
            return torch.empty(0, 0)
    
    def get_fused_embeddings(self, 
                           texts: List[str],
                           images: List[Union[str, Image.Image, None]], 
                           instruction: Optional[str] = None,
                           is_query: bool = False,
                           batch_size: int = 4,
                           show_progress_bar: bool = True) -> torch.Tensor:
        if batch_size is None or batch_size <= 0:
            batch_size = 4
            logger.warning(f"batch_size 参数无效，使用默认值 {batch_size}")
            
        all_embeddings = []
        
        assert len(texts) == len(images), "文本和图像数量必须一致"
        
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        iterator = tqdm(range(total_batches), desc="生成融合嵌入") if show_progress_bar else range(total_batches)
        
        for batch_idx in iterator:
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, len(texts))
            batch_texts = texts[batch_start:batch_end]
            batch_images = images[batch_start:batch_end]
            
            try:
                with torch.set_grad_enabled(self.model.training and torch.is_grad_enabled()):
                    batch_embeddings = []
                    
                    for text, img in zip(batch_texts, batch_images):
                        processed_img = None
                        if img is not None:
                            if isinstance(img, str):
                                processed_img = img
                            else:
                                logger.warning(f"BGE模型只支持图像路径字符串，跳过PIL Image对象")
                        
                        mode = "q" if is_query else "c"
                        
                        if processed_img is not None:
                            if is_query and instruction:
                                inputs = self.model.data_process(
                                    text=text,
                                    images=processed_img,
                                    q_or_c=mode,
                                    task_instruction=instruction
                                )
                            else:
                                inputs = self.model.data_process(
                                    text=text,
                                    images=processed_img,
                                    q_or_c=mode
                                )
                        else:
                            if is_query and instruction:
                                inputs = self.model.data_process(
                                    text=text,
                                    q_or_c=mode,
                                    task_instruction=instruction
                                )
                            else:
                                inputs = self.model.data_process(
                                    text=text,
                                    q_or_c=mode
                                )
                        
                        embedding = self.model(**inputs, output_hidden_states=True)[:, -1, :]
                        embedding = torch.nn.functional.normalize(embedding, dim=-1)
                        batch_embeddings.append(embedding)
                    
                    if batch_embeddings:
                        batch_tensor = torch.cat(batch_embeddings, dim=0)
                        all_embeddings.append(batch_tensor)
                        
            except Exception as e:
                logger.error(f"处理融合嵌入批次 {batch_idx+1} 时出错: {str(e)}")
                raise
        
        if all_embeddings:
            return torch.cat(all_embeddings, dim=0)
        else:
            return torch.empty(0, 0) 