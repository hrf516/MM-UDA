import os
import sys
import torch
import numpy as np
import json
import pickle
import logging
from tqdm import tqdm
import random
import faiss
from pathlib import Path
import argparse



log_dir = "finetune_data/comparative"
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(log_dir, "data_generation.log")),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class ModelComparisonDataPreparation:
    def __init__(self, 
                 base_model_path,
                 finetuned_model_path,
                 finetuned_lora_path=None,
                 base_model_embeddings_dir="./embeddings/base_model",
                 finetuned_model_embeddings_dir="./embeddings/finetuned_model",
                 image_dir="./posters_cleaned",
                 batch_size=10000,
                 text_query_ratio=0.5,
                 selection_count=500,
                 output_file="finetune_data/comparative/training_pairs.json",
                 w_base=0.4,
                 w_sim=0.6,
                 random_seed=42,
                 round_num=1):
        self.base_model_path = base_model_path
        self.finetuned_model_path = finetuned_model_path
        self.finetuned_lora_path = finetuned_lora_path
        self.base_model_embeddings_dir = base_model_embeddings_dir
        self.finetuned_model_embeddings_dir = finetuned_model_embeddings_dir
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.text_query_ratio = text_query_ratio
        self.selection_count = selection_count
        self.output_file = output_file
        self.random_seed = random_seed
        self.round_num = round_num
        self.w_base = w_base
        self.w_sim = w_sim
        
        self.min_sim = 1.0
        self.max_sim = 0.0
        
        self.negative_start_idx = 3 - (round_num-1)*2
        self.negative_interval = 2
        self.negative_count = 5
        self.negative_end_idx = self.negative_start_idx + (self.negative_count - 1) * self.negative_interval + 1
        logger.info(f"负样本将从第{self.negative_start_idx}名开始，每隔{self.negative_interval}名选择一个，共选择{self.negative_count}个")
        
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(random_seed)
        
        self.text_embeddings = []
        self.text_metadata = []
        self.image_embeddings = []
        self.image_metadata = []
        
        self.ft_text_embeddings = []
        self.ft_text_metadata = []
        self.ft_image_embeddings = []
        self.ft_image_metadata = []
        
        self.base_text_embeddings = []
        self.base_text_metadata = []
        self.base_image_embeddings = []
        self.base_image_metadata = []
        
        self.training_pairs = []
        
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    

    def load_embeddings(self):
        logger.info(f"从目录加载基础模型嵌入向量数据库: {self.base_model_embeddings_dir}")
        
        base_text_embeddings_path = os.path.join(self.base_model_embeddings_dir, "text_embeddings.pkl")
        base_text_metadata_path = os.path.join(self.base_model_embeddings_dir, "text_metadata.json")
        if os.path.exists(base_text_embeddings_path) and os.path.exists(base_text_metadata_path):
            try:
                with open(base_text_embeddings_path, "rb") as f:
                    self.base_text_embeddings = pickle.load(f)
                with open(base_text_metadata_path, "r", encoding="utf-8") as f:
                    base_text_metadata = json.load(f)
                    self.text_metadata = base_text_metadata
                    self.base_text_metadata = base_text_metadata
                logger.info(f"加载了 {len(self.base_text_embeddings)} 个基础模型文本嵌入")
            except Exception as e:
                logger.error(f"加载基础模型文本嵌入时出错: {str(e)}")
                self.base_text_embeddings = []
                self.base_text_metadata = []
        else:
            logger.warning(f"基础模型文本嵌入文件不存在: {base_text_embeddings_path}")
            self.base_text_embeddings = []
            self.base_text_metadata = []
        
        base_image_embeddings_path = os.path.join(self.base_model_embeddings_dir, "image_embeddings.pkl")
        base_image_metadata_path = os.path.join(self.base_model_embeddings_dir, "image_metadata.json")
        if os.path.exists(base_image_embeddings_path) and os.path.exists(base_image_metadata_path):
            try:
                with open(base_image_embeddings_path, "rb") as f:
                    self.base_image_embeddings = pickle.load(f)
                with open(base_image_metadata_path, "r", encoding="utf-8") as f:
                    base_image_metadata = json.load(f)
                    self.image_metadata = base_image_metadata
                    self.base_image_metadata = base_image_metadata
                logger.info(f"加载了 {len(self.base_image_embeddings)} 个基础模型图片嵌入")
            except Exception as e:
                logger.error(f"加载基础模型图片嵌入时出错: {str(e)}")
                self.base_image_embeddings = []
                self.base_image_metadata = []
        else:
            logger.warning(f"基础模型图片嵌入文件不存在: {base_image_embeddings_path}")
            self.base_image_embeddings = []
            self.base_image_metadata = []
            
        logger.info(f"从目录加载微调模型嵌入向量数据库: {self.finetuned_model_embeddings_dir}")
        
        ft_text_embeddings_path = os.path.join(self.finetuned_model_embeddings_dir, "text_embeddings.pkl")
        ft_text_metadata_path = os.path.join(self.finetuned_model_embeddings_dir, "text_metadata.json")
        if os.path.exists(ft_text_embeddings_path) and os.path.exists(ft_text_metadata_path):
            try:
                with open(ft_text_embeddings_path, "rb") as f:
                    self.ft_text_embeddings = pickle.load(f)
                with open(ft_text_metadata_path, "r", encoding="utf-8") as f:
                    ft_text_metadata = json.load(f)
                self.ft_text_metadata = ft_text_metadata
                if len(ft_text_metadata) != len(self.text_metadata):
                    logger.warning(f"微调模型文本元数据与基础模型不一致: {len(ft_text_metadata)} vs {len(self.text_metadata)}")
                logger.info(f"加载了 {len(self.ft_text_embeddings)} 个微调模型文本嵌入")
            except Exception as e:
                logger.error(f"加载微调模型文本嵌入时出错: {str(e)}")
                self.ft_text_embeddings = []
                self.ft_text_metadata = []
        else:
            logger.warning(f"微调模型文本嵌入文件不存在: {ft_text_embeddings_path}")
            self.ft_text_embeddings = []
            self.ft_text_metadata = []
        
        ft_image_embeddings_path = os.path.join(self.finetuned_model_embeddings_dir, "image_embeddings.pkl")
        ft_image_metadata_path = os.path.join(self.finetuned_model_embeddings_dir, "image_metadata.json")
        if os.path.exists(ft_image_embeddings_path) and os.path.exists(ft_image_metadata_path):
            try:
                with open(ft_image_embeddings_path, "rb") as f:
                    self.ft_image_embeddings = pickle.load(f)
                with open(ft_image_metadata_path, "r", encoding="utf-8") as f:
                    ft_image_metadata = json.load(f)
                self.ft_image_metadata = ft_image_metadata
                if len(ft_image_metadata) != len(self.image_metadata):
                    logger.warning(f"微调模型图片元数据与基础模型不一致: {len(ft_image_metadata)} vs {len(self.image_metadata)}")
                logger.info(f"加载了 {len(self.ft_image_embeddings)} 个微调模型图片嵌入")
            except Exception as e:
                logger.error(f"加载微调模型图片嵌入时出错: {str(e)}")
                self.ft_image_embeddings = []
                self.ft_image_metadata = []
        else:
            logger.warning(f"微调模型图片嵌入文件不存在: {ft_image_embeddings_path}")
            self.ft_image_embeddings = []
            self.ft_image_metadata = []
            
        self.text_embeddings = self.ft_text_embeddings
        self.image_embeddings = self.ft_image_embeddings
    
    def build_faiss_indices(self):
        logger.info("为基础模型和微调模型的文本和图片嵌入构建FAISS索引")
        
        if self.base_text_embeddings:
            self.base_text_embeddings_array = np.vstack(self.base_text_embeddings).astype(np.float32)
            text_embedding_dim = self.base_text_embeddings_array.shape[1]
            
            self.base_text_faiss_index = faiss.IndexFlatIP(text_embedding_dim)
            faiss.normalize_L2(self.base_text_embeddings_array)
            self.base_text_faiss_index.add(self.base_text_embeddings_array)
            logger.info(f"构建了基础模型文本FAISS索引，包含 {len(self.base_text_embeddings)} 个向量")
        else:
            self.base_text_faiss_index = None
            self.base_text_embeddings_array = None
            logger.warning("没有基础模型文本嵌入，无法构建FAISS索引")
        
        if self.base_image_embeddings:
            self.base_image_embeddings_array = np.vstack(self.base_image_embeddings).astype(np.float32)
            image_embedding_dim = self.base_image_embeddings_array.shape[1]
            
            self.base_image_faiss_index = faiss.IndexFlatIP(image_embedding_dim)
            faiss.normalize_L2(self.base_image_embeddings_array)
            self.base_image_faiss_index.add(self.base_image_embeddings_array)
            logger.info(f"构建了基础模型图片FAISS索引，包含 {len(self.base_image_embeddings)} 个向量")
        else:
            self.base_image_faiss_index = None
            self.base_image_embeddings_array = None
            logger.warning("没有基础模型图片嵌入，无法构建FAISS索引")
            
        if self.ft_text_embeddings:
            self.ft_text_embeddings_array = np.vstack(self.ft_text_embeddings).astype(np.float32)
            text_embedding_dim = self.ft_text_embeddings_array.shape[1]
            
            self.ft_text_faiss_index = faiss.IndexFlatIP(text_embedding_dim)
            faiss.normalize_L2(self.ft_text_embeddings_array)
            self.ft_text_faiss_index.add(self.ft_text_embeddings_array)
            logger.info(f"构建了微调模型文本FAISS索引，包含 {len(self.ft_text_embeddings)} 个向量")
        else:
            self.ft_text_faiss_index = None
            self.ft_text_embeddings_array = None
            logger.warning("没有微调模型文本嵌入，无法构建FAISS索引")
        
        if self.ft_image_embeddings:
            self.ft_image_embeddings_array = np.vstack(self.ft_image_embeddings).astype(np.float32)
            image_embedding_dim = self.ft_image_embeddings_array.shape[1]
            
            self.ft_image_faiss_index = faiss.IndexFlatIP(image_embedding_dim)
            faiss.normalize_L2(self.ft_image_embeddings_array)
            self.ft_image_faiss_index.add(self.ft_image_embeddings_array)
            logger.info(f"构建了微调模型图片FAISS索引，包含 {len(self.ft_image_embeddings)} 个向量")
        else:
            self.ft_image_faiss_index = None
            self.ft_image_embeddings_array = None
            logger.warning("没有微调模型图片嵌入，无法构建FAISS索引")
            
        self.text_faiss_index = self.ft_text_faiss_index
        self.text_embeddings_array = self.ft_text_embeddings_array
        self.image_faiss_index = self.ft_image_faiss_index
        self.image_embeddings_array = self.ft_image_embeddings_array
    
    def select_queries(self):
        text_indices = [i for i, meta in enumerate(self.ft_text_metadata)]
        image_indices = [i for i, meta in enumerate(self.ft_image_metadata)]
        
        n_text_queries = min(int(self.batch_size * self.text_query_ratio), len(text_indices))
        n_image_queries = min(self.batch_size - n_text_queries, len(image_indices))
        
        text_queries = random.sample(text_indices, n_text_queries) if text_indices else []
        image_queries = random.sample(image_indices, n_image_queries) if image_indices else []
        
        text_queries_with_type = [(idx, "text") for idx in text_queries]
        image_queries_with_type = [(idx, "image") for idx in image_queries]
        all_queries = text_queries_with_type + image_queries_with_type
        
        logger.info(f"选择了 {len(all_queries)} 个查询样本 (文本: {len(text_queries)}, 图像: {len(image_queries)})")
        return all_queries
    

    def retrieve_with_models(self, query_idx, query_type):
        try:
            if query_type == "text":
                if query_idx >= len(self.base_text_embeddings) or query_idx >= len(self.ft_text_embeddings):
                    logger.warning(f"文本查询索引 {query_idx} 超出范围，跳过")
                    return None, None, None, None
                
                text_content = self.ft_text_metadata[query_idx].get("text", "")
                if not text_content:
                    logger.warning(f"文本查询 {query_idx} 没有内容，跳过")
                    return None, None, None, None
                
                base_embedding = self.base_text_embeddings[query_idx]
                ft_embedding = self.ft_text_embeddings[query_idx]
                
                base_target_faiss_index = self.base_image_faiss_index
                base_target_embeddings_array = self.base_image_embeddings_array
                base_target_metadata = self.base_image_metadata
                ft_target_faiss_index = self.ft_image_faiss_index
                ft_target_embeddings_array = self.ft_image_embeddings_array
                ft_target_metadata = self.ft_image_metadata
                
                if base_target_faiss_index is None or ft_target_faiss_index is None:
                    logger.warning("一个或两个模型的图片FAISS索引缺失，无法进行检索")
                    return None, None, None, None
            
            elif query_type == "image":
                if query_idx >= len(self.base_image_embeddings) or query_idx >= len(self.ft_image_embeddings):
                    logger.warning(f"图片查询索引 {query_idx} 超出范围，跳过")
                    return None, None, None, None
                
                image_path = self.ft_image_metadata[query_idx].get("path", "")
                if not image_path:
                    filename = self.ft_image_metadata[query_idx].get("filename", "")
                    if filename and hasattr(self, 'image_dir'):
                        image_path = os.path.join(self.image_dir, filename)
                
                base_embedding = self.base_image_embeddings[query_idx]
                ft_embedding = self.ft_image_embeddings[query_idx]
                
                base_target_faiss_index = self.base_text_faiss_index
                base_target_embeddings_array = self.base_text_embeddings_array
                base_target_metadata = self.base_text_metadata
                ft_target_faiss_index = self.ft_text_faiss_index
                ft_target_embeddings_array = self.ft_text_embeddings_array
                ft_target_metadata = self.ft_text_metadata
                
                if base_target_faiss_index is None or ft_target_faiss_index is None:
                    logger.warning("一个或两个模型的文本FAISS索引缺失，无法进行检索")
                    return None, None, None, None
            
            else:
                logger.warning(f"不支持的查询类型: {query_type}")
                return None, None, None, None
            
            if isinstance(base_embedding, torch.Tensor):
                base_embedding_np = base_embedding.float().detach().cpu().numpy()
            else:
                base_embedding_np = np.array(base_embedding, dtype=np.float32)
            base_embedding_np = base_embedding_np.reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(base_embedding_np)
            
            if isinstance(ft_embedding, torch.Tensor):
                ft_embedding_np = ft_embedding.float().detach().cpu().numpy()
            else:
                ft_embedding_np = np.array(ft_embedding, dtype=np.float32)
            ft_embedding_np = ft_embedding_np.reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(ft_embedding_np)
            
            k = max(1500, self.negative_end_idx + 50)
            base_scores, base_indices = base_target_faiss_index.search(base_embedding_np, min(k, base_target_faiss_index.ntotal))
            ft_scores, ft_indices = ft_target_faiss_index.search(ft_embedding_np, min(k, ft_target_faiss_index.ntotal))
            
            base_results = []
            for i in range(min(k, len(base_indices[0]))):
                idx = int(base_indices[0][i])
                score = float(base_scores[0][i])
                base_results.append({
                    'idx': idx,
                    'score': score,
                    'metadata': base_target_metadata[idx]
                })
            
            ft_results = []
            for i in range(min(k, len(ft_indices[0]))):
                idx = int(ft_indices[0][i])
                score = float(ft_scores[0][i])
                ft_results.append({
                    'idx': idx,
                    'score': score,
                    'metadata': ft_target_metadata[idx]
                })
            
            if query_type == "text":
                query_metadata = self.ft_text_metadata[query_idx]
                query_content = text_content
            else:
                query_metadata = self.ft_image_metadata[query_idx]
                query_content = image_path
            
            return query_metadata, query_content, base_results, ft_results
            
        except Exception as e:
            logger.error(f"处理查询 {query_idx} 时出错: {str(e)}")
            return None, None, None, None
    
    def calculate_base_ranking_reward(self, base_results, ft_results):
        if not base_results or not ft_results:
            return 0.0
        
        base_top10 = [result['idx'] for result in base_results[:10]]
        ft_top10 = [result['idx'] for result in ft_results[:10]]
        
        overlap_items = []
        base_positions = {}
        
        for pos, item_id in enumerate(base_top10):
            base_positions[item_id] = pos
        
        for ft_pos, item_id in enumerate(ft_top10):
            if item_id in base_positions:
                base_pos = base_positions[item_id]
                overlap_items.append((item_id, base_pos, ft_pos))
        
        if not overlap_items:
            return 0.0
        
        total_position_weight = sum(1.0 / (i + 1) for i in range(10))
        
        overlap_weight_sum = 0.0
        for _, base_pos, _ in overlap_items:
            position_weight = 1.0 / ((base_pos + 1)** 2)
            overlap_weight_sum += position_weight
        
        weighted_overlap_ratio = overlap_weight_sum / total_position_weight
        
        total_weighted_displacement_score = 0.0
        total_weight = 0.0
        
        for _, base_pos, ft_pos in overlap_items:
            displacement = abs(base_pos - ft_pos)
            
            displacement_score = 1 - (displacement / 9.0)
            
            weight = 1.0 / ((base_pos + 1) ** 2)
            
            total_weighted_displacement_score += displacement_score * weight
            total_weight += weight
        
        avg_weighted_displacement_score = total_weighted_displacement_score / total_weight if total_weight > 0 else 0
        
        base_reward = weighted_overlap_ratio * avg_weighted_displacement_score
        
        return base_reward

    def calculate_similarity_reward(self, similarity):
        if self.max_sim - self.min_sim <= 0:
            return 0.5
        
        sim_reward = (similarity - self.min_sim) / (self.max_sim - self.min_sim)
        
        sim_reward = max(0.0, min(1.0, sim_reward))
        
        return sim_reward

    def update_similarity_range(self, batch_similarities, expand_factor=0.05):
        if not batch_similarities:
            return
        
        batch_min = min(batch_similarities)
        batch_max = max(batch_similarities)
        
        range_size = self.max_sim - self.min_sim
        
        expand_amount = range_size * expand_factor if range_size > 0 else 0.01
        
        self.min_sim = min(self.min_sim, batch_min - expand_amount)
        self.max_sim = max(self.max_sim, batch_max + expand_amount)
        
        logger.info(f"相似度范围更新为: [{self.min_sim:.4f}, {self.max_sim:.4f}]")

    def calculate_reward(self, base_results, ft_results):
        base_reward = self.calculate_base_ranking_reward(base_results, ft_results)
        
        top1_similarity = ft_results[0]['score'] if ft_results and len(ft_results) > 0 else 0
        
        sim_reward = self.calculate_similarity_reward(top1_similarity)
        
        reward = self.w_base * base_reward + self.w_sim * sim_reward
        
        component_scores = {
            "base_reward": base_reward,
            "sim_reward": sim_reward
        }
        
        return reward, component_scores
    
    def select_top_samples(self, query_results, n=500):
        sorted_results = sorted(query_results, key=lambda x: x['reward'], reverse=True)
        
        selected_samples = sorted_results[:min(n, len(sorted_results))]
        logger.info(f"从 {len(query_results)} 个候选中选择了 {len(selected_samples)} 个高奖励样本")
        
        return selected_samples
    
    def generate_training_data(self, selected_samples):
        training_data = []
        
        for sample in tqdm(selected_samples, desc="生成训练数据"):
            query_metadata = sample['query_metadata']
            query_type = sample['query_type']
            ft_results = sample['ft_results']
            
            if len(ft_results) < self.negative_end_idx:
                logger.warning(f"结果数量不足：{len(ft_results)} < {self.negative_end_idx}，跳过")
                continue
            
            positive_samples = []
            result = ft_results[0]
            positive_samples.append({
                'idx': result['idx'],
                'metadata': result['metadata'],
                'similarity': result['score'],
                'confidence': 0.9
            })
            
            negative_samples = []
            for i in range(self.negative_count):
                idx = self.negative_start_idx + i * self.negative_interval
                if idx >= len(ft_results):
                    break
                result = ft_results[idx]
                negative_samples.append({
                    'idx': result['idx'],
                    'metadata': result['metadata'],
                    'similarity': result['score'],
                    'confidence': 0.1
                })
            
            if len(negative_samples) < self.negative_count:
                logger.warning(f"负样本数量不足：{len(negative_samples)} < {self.negative_count}，跳过")
                continue
            
            training_item = {
                'query_idx': sample['query_idx'],
                'query_metadata': query_metadata,
                'query_type': query_type,
                'positive_samples': positive_samples,
                'negative_samples': negative_samples
            }
            
            training_data.append(training_item)
        
        return training_data
    
    def save_training_data(self):
        if not self.training_pairs:
            logger.warning("没有训练数据可保存")
            return
        
        try:
            from data_preparation import convert_numpy_types
            training_pairs_json_serializable = convert_numpy_types(self.training_pairs)
            
            with open(self.output_file, "w", encoding="utf-8") as f:
                json.dump(training_pairs_json_serializable, f, ensure_ascii=False, indent=2)
            
            logger.info(f"训练数据已保存至 {self.output_file}")
        except Exception as e:
            logger.error(f"保存训练数据时出错: {str(e)}")
    
    def cleanup_models_and_cache(self):
        logger.info("开始清理嵌入数据和缓存...")
        
        try:
            embedding_attrs = [
                'base_text_embeddings', 'base_image_embeddings',
                'ft_text_embeddings', 'ft_image_embeddings',
                'text_embeddings', 'image_embeddings',
                'base_text_metadata', 'base_image_metadata',
                'ft_text_metadata', 'ft_image_metadata',
                'text_metadata', 'image_metadata',
                'base_text_embeddings_array', 'base_image_embeddings_array',
                'ft_text_embeddings_array', 'ft_image_embeddings_array',
                'text_embeddings_array', 'image_embeddings_array',
                'base_text_faiss_index', 'base_image_faiss_index',
                'ft_text_faiss_index', 'ft_image_faiss_index',
                'text_faiss_index', 'image_faiss_index'
            ]
            
            for attr in embedding_attrs:
                if hasattr(self, attr):
                    setattr(self, attr, None)
            
            logger.info("已清理嵌入向量和FAISS索引")
            
            import gc
            gc.collect()
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                logger.info("已清理CUDA缓存")
            
            logger.info("嵌入数据和缓存清理完成")
            
        except Exception as e:
            logger.error(f"清理嵌入数据和缓存时出错: {str(e)}")
    
    def run_pipeline(self, num_batches=1):
        import time
        start_time = time.time()
        
        self.load_embeddings()
        
        self.build_faiss_indices()
        
        for batch in range(num_batches):
            logger.info(f"处理批次 {batch+1}/{num_batches}")
            
            queries = self.select_queries()
            
            all_similarities = []
            query_results = []
            
            logger.info("使用预生成的嵌入进行检索...")
            for i, (query_idx, query_type) in enumerate(tqdm(queries, desc="处理查询")):
                query_metadata, query_content, base_results, ft_results = self.retrieve_with_models(query_idx, query_type)
                
                if query_metadata is None or base_results is None or ft_results is None:
                    continue
                
                if ft_results and len(ft_results) > 0:
                    top1_similarity = ft_results[0]['score']
                    all_similarities.append(top1_similarity)
                
                query_results.append({
                    'query_idx': query_idx,
                    'query_type': query_type,
                    'query_metadata': query_metadata,
                    'query_content': query_content,
                    'base_results': base_results,
                    'ft_results': ft_results,
                    'top1_similarity': top1_similarity
                })
            
            logger.info(f"检索阶段完成，成功处理了 {len(query_results)} 个查询")
            
            logger.info("更新相似度范围...")
            self.update_similarity_range(all_similarities)
            
            logger.info("计算奖励分数...")
            for result in tqdm(query_results, desc="计算奖励"):
                reward, component_scores = self.calculate_reward(result['base_results'], result['ft_results'])
                
                result['reward'] = reward
                result['component_scores'] = component_scores
                del result['top1_similarity']
            
            logger.info(f"奖励计算完成")
            
            selected_samples = self.select_top_samples(query_results, self.selection_count)
            
            batch_training_data = self.generate_training_data(selected_samples)
            
            self.training_pairs.extend(batch_training_data)
            
            logger.info(f"批次 {batch+1} 完成，累计生成了 {len(self.training_pairs)} 条训练数据")
        
        self.save_training_data()
        
        end_time = time.time()
        total_time = end_time - start_time
        
        logger.info("="*60)
        logger.info(f"数据生成完成，总共生成了 {len(self.training_pairs)} 条训练数据")
        logger.info(f"总耗时: {total_time:.2f} 秒")
        logger.info("="*60)
        
        self.cleanup_models_and_cache()
        
        return self.training_pairs

def main():
    parser = argparse.ArgumentParser(description="基于模型比较的数据生成流程")
    parser.add_argument("--base_model_path", type=str, default="./models/Qwen2.5-OmniEmbed-v0.1",
                       help="基础模型路径")
    parser.add_argument("--finetuned_model_path", type=str, default="./finetune/finetune_models_new/round_2/merged_model",
                       help="微调模型路径")
    parser.add_argument("--finetuned_lora_path", type=str, default=None,
                       help="微调模型LoRA权重路径（可选）")
    parser.add_argument("--base_model_embeddings_dir", type=str, default="./embeddings/base_model",
                       help="基础模型嵌入向量目录")
    parser.add_argument("--finetuned_model_embeddings_dir", type=str, default="./embeddings/finetuned_model",
                       help="微调模型嵌入向量目录")
    parser.add_argument("--image_dir", type=str, default="./posters_cleaned",
                       help="图像文件目录")
    parser.add_argument("--batch_size", type=int, default=10000,
                       help="每批处理的查询数量")
    parser.add_argument("--text_query_ratio", type=float, default=0.5,
                       help="文本查询的比例")
    parser.add_argument("--selection_count", type=int, default=500,
                       help="每批选择的数据数量")
    parser.add_argument("--num_batches", type=int, default=1,
                       help="要处理的批次数量")
    parser.add_argument("--output_file", type=str, default="finetune_data/comparative/training_pairs.json",
                       help="输出文件路径")
    parser.add_argument("--w_base", type=float, default=0.4,
                       help="基础奖励权重")
    parser.add_argument("--w_sim", type=float, default=0.6,
                       help="相似度权重")
    
    args = parser.parse_args()
    
    total_weight = args.w_base + args.w_sim
    if abs(total_weight - 1.0) > 1e-6:
        logger.warning(f"权重之和 ({total_weight}) 不为1，将进行归一化")
        args.w_base /= total_weight
        args.w_sim /= total_weight
    
    data_generator = ModelComparisonDataPreparation(
        base_model_path=args.base_model_path,
        finetuned_model_path=args.finetuned_model_path,
        finetuned_lora_path=args.finetuned_lora_path,
        base_model_embeddings_dir=args.base_model_embeddings_dir,
        finetuned_model_embeddings_dir=args.finetuned_model_embeddings_dir,
        image_dir=args.image_dir,
        batch_size=args.batch_size,
        text_query_ratio=args.text_query_ratio,
        selection_count=args.selection_count,
        output_file=args.output_file,
        w_base=args.w_base,
        w_sim=args.w_sim
    )
    
    data_generator.run_pipeline(num_batches=args.num_batches)

if __name__ == "__main__":
    main()