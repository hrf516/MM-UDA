import os
import sys
import torch
import numpy as np
from numpy import integer as np_int
import pickle
import json
import logging
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import faiss
import math
import gc
from tqdm import tqdm
from collections import defaultdict
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import generate_embeddings, text_message_template, image_message_template

os.makedirs("finetune_data/tandi", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("finetune_data/tandi/data_preparation.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def convert_numpy_types(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    else:
        return obj

class UnsupervisedDataPreparation:
    def __init__(self, 
                 embeddings_dir="./embeddings/base",
                 pos_similarity_threshold=0.85,
                 neg_similarity_threshold=0.65,
                 neg_similarity_threshold_lower=0.55,
                 target_data_count=2000,
                 initial_query_batch=500,
                 random_seed=42,
                 output_file=None):
        self.embeddings_dir = embeddings_dir
        self.pos_similarity_threshold = pos_similarity_threshold
        self.neg_similarity_threshold = neg_similarity_threshold
        self.neg_similarity_threshold_lower = neg_similarity_threshold_lower
        self.target_data_count = target_data_count
        self.initial_query_batch = initial_query_batch
        self.random_seed = random_seed
        self.output_file = output_file
        
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        self.text_embeddings = []
        self.text_metadata = []
        self.image_embeddings = []
        self.image_metadata = []
        self.all_embeddings = []
        self.all_metadata = []
        
        self.training_pairs = []
        
        self.load_data()
    
    def load_data(self):
        logger.info("Loading data...")
        
        if os.path.exists(os.path.join(self.embeddings_dir, "text_embeddings.pkl")):
            with open(os.path.join(self.embeddings_dir, "text_embeddings.pkl"), "rb") as f:
                self.text_embeddings = pickle.load(f)
            with open(os.path.join(self.embeddings_dir, "text_metadata.json"), "r", encoding="utf-8") as f:
                self.text_metadata = json.load(f)
            logger.info(f"Loaded {len(self.text_embeddings)} text embeddings")
        
        if os.path.exists(os.path.join(self.embeddings_dir, "image_embeddings.pkl")):
            with open(os.path.join(self.embeddings_dir, "image_embeddings.pkl"), "rb") as f:
                self.image_embeddings = pickle.load(f)
            with open(os.path.join(self.embeddings_dir, "image_metadata.json"), "r", encoding="utf-8") as f:
                self.image_metadata = json.load(f)
            logger.info(f"Loaded {len(self.image_embeddings)} image embeddings")
        
        self.all_embeddings = self.text_embeddings + self.image_embeddings
        self.all_metadata = self.text_metadata + self.image_metadata
        logger.info(f"Combined {len(self.all_embeddings)} embeddings")
            
        logger.info("Data loading completed")
    
    def compute_similarity_matrix(self):
        logger.info("Preparing embedding vectors for fast similarity search...")
        embeddings_array = np.vstack(self.all_embeddings).astype(np.float32)
        
        n_samples = len(self.all_embeddings)
        embedding_dim = embeddings_array.shape[1]
        
        logger.info(f"Number of embeddings: {n_samples}, dimension: {embedding_dim}")
        
        faiss_index = faiss.IndexFlatIP(embedding_dim)
        
        faiss.normalize_L2(embeddings_array)
        
        faiss_index.add(embeddings_array)
        
        def get_similarities(idx, k=None):
            if isinstance(idx, np_int):
                idx = int(idx)
            
            query_vector = embeddings_array[idx:idx+1]
            
            if k is None or k >= n_samples:
                sim_scores = np.zeros(n_samples)
                batch_size = 10000
                for i in range(0, n_samples, batch_size):
                    end_idx = min(i + batch_size, n_samples)
                    batch_vectors = embeddings_array[i:end_idx]
                    batch_sims = np.dot(query_vector, batch_vectors.T).flatten()
                    sim_scores[i:end_idx] = batch_sims
                return sim_scores
            else:
                k = min(k, n_samples)
                sims, indices = faiss_index.search(query_vector, k)
                return sims[0], indices[0]
        
        class SimilarityFunction:
            def __init__(self, get_similarities_func, embeddings_array):
                self.get_similarities = get_similarities_func
                self.embeddings_array = embeddings_array
                self.n_samples = len(embeddings_array)
            
            def __getitem__(self, indices):
                if isinstance(indices, tuple) and len(indices) == 2:
                    row_idx, col_idx = indices
                    
                    if (isinstance(row_idx, (int, np_int)) and 
                        isinstance(col_idx, (int, np_int))):
                        if isinstance(row_idx, np_int):
                            row_idx = int(row_idx)
                        if isinstance(col_idx, np_int):
                            col_idx = int(col_idx)
                        return float(np.dot(self.embeddings_array[row_idx], self.embeddings_array[col_idx]))
                    
                    elif isinstance(row_idx, (int, np_int)) and (hasattr(col_idx, '__iter__') or isinstance(col_idx, np.ndarray)):
                        if isinstance(col_idx, range) or isinstance(col_idx, list):
                            col_idx = list(col_idx)
                        
                        if isinstance(col_idx, np.ndarray):
                            if len(col_idx) == 0:
                                return np.array([])
                                
                            query_vector = self.embeddings_array[row_idx:row_idx+1]
                            batch_vectors = self.embeddings_array[col_idx]
                            return np.dot(query_vector, batch_vectors.T).flatten()
                        else:
                            similarities = self.get_similarities(row_idx)
                            return similarities[col_idx]
                    
                    else:
                        raise NotImplementedError(f"Unsupported index type: row_idx type={type(row_idx)}, col_idx type={type(col_idx)}")
                
                elif isinstance(indices, (int, np_int)):
                    if isinstance(indices, np_int):
                        indices = int(indices)
                    return self.get_similarities(indices)
                
                else:
                    raise NotImplementedError(f"Unsupported index type: indices type={type(indices)}")
        
        logger.info("FAISS index construction completed")
        
        return SimilarityFunction(get_similarities, embeddings_array)
    
    def compute_confidence_scores_gpu(self, candidate_indices, similarity_matrix, query_idx):
        import torch
        from scipy.stats import kurtosis
        
        logger.info(f"Using PyTorch GPU acceleration to compute confidence scores for {len(candidate_indices)} candidate samples...")
        n_samples = similarity_matrix.n_samples
        confidence_scores = {}
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            logger.warning("GPU not found, will use CPU for computation")
        
        stats_sample_size = min(20000, n_samples // 4)
        random_indices = np.random.choice(n_samples, stats_sample_size, replace=False)
        
        query_similarities = torch.tensor([similarity_matrix[query_idx, idx] for idx in candidate_indices], 
                                         device=device)
        
        embeddings_array = similarity_matrix.embeddings_array
        candidate_embeddings = torch.tensor(embeddings_array[candidate_indices], device=device)
        random_embeddings = torch.tensor(embeddings_array[random_indices], device=device)
        
        batch_similarities = torch.mm(candidate_embeddings, random_embeddings.t())
        
        variance = torch.var(batch_similarities, dim=1).cpu().numpy()
        
        batch_similarities_cpu = batch_similarities.cpu().numpy()
        kurt = np.apply_along_axis(kurtosis, 1, batch_similarities_cpu)
        
        pos_mask = batch_similarities > self.pos_similarity_threshold
        neg_mask = batch_similarities < self.neg_similarity_threshold
        pos_ratio = torch.sum(pos_mask, dim=1).float() / batch_similarities.shape[1]
        neg_ratio = torch.sum(neg_mask, dim=1).float() / batch_similarities.shape[1]
        pos_ratio = pos_ratio.cpu().numpy()
        neg_ratio = neg_ratio.cpu().numpy()
        
        query_similarities_cpu = query_similarities.cpu().numpy()
        
        for i, candidate_idx in enumerate(candidate_indices):
            query_similarity = query_similarities_cpu[i]
            is_positive = query_similarity >= self.pos_similarity_threshold
            sim_factor = query_similarity if is_positive else (1 - query_similarity)
            
            if is_positive:
                confidence = (0.3 * sim_factor + 0.3 * (1 - variance[i]) + 
                             0.2 * max(0, kurt[i]) / 5 + 0.2 * pos_ratio[i])
            else:
                confidence = (0.3 * sim_factor + 0.3 * (1 - variance[i]) + 
                             0.2 * max(0, kurt[i]) / 5 + 0.2 * neg_ratio[i])
            
            confidence = max(0, min(1, confidence))
            confidence_scores[candidate_idx] = confidence
        
        del candidate_embeddings, random_embeddings, batch_similarities
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return confidence_scores
    
    def select_query_samples(self, batch_size=None):
        if batch_size is None:
            batch_size = self.initial_query_batch
            
        n_samples = len(self.all_embeddings)
        
        text_indices = [i for i, meta in enumerate(self.all_metadata) if meta.get('type') == 'text']
        image_indices = [i for i, meta in enumerate(self.all_metadata) if meta.get('type') == 'image']
        
        n_text_queries = min(batch_size // 2, len(text_indices))
        n_image_queries = min(batch_size - n_text_queries, len(image_indices))
        
        text_queries = random.sample(text_indices, n_text_queries)
        image_queries = random.sample(image_indices, n_image_queries)
        
        query_indices = text_queries + image_queries
        
        logger.info(f"Selected {len(query_indices)} query samples (text: {len(text_queries)}, image: {len(image_queries)})")
        return query_indices
    
    def select_training_samples(self, similarity_matrix):
        logger.info("Selecting training samples...")
        n_samples = len(self.all_embeddings)
        training_data = []
        
        gc.collect()
        
        processed_count = 0
        success_count = 0
        
        processed_indices = set()
        
        while len(training_data) < self.target_data_count:
            remaining_count = self.target_data_count - len(training_data)
            
            batch_size = min(max(int(remaining_count * 2), self.initial_query_batch), 5000)
            
            logger.info(f"Currently have {len(training_data)} samples, target {self.target_data_count}, selecting {batch_size} queries for this batch")
            
            all_candidates = self.select_query_samples(batch_size)
            query_indices = [idx for idx in all_candidates if idx not in processed_indices]
            
            if not query_indices:
                logger.warning("No more unprocessed query samples, cannot reach target data count")
                break
            
            total_batch_queries = len(query_indices)
            batch_success_count = 0
            
            for query_idx in tqdm(query_indices, desc=f"Processing batch (target:{self.target_data_count})", total=total_batch_queries):
                processed_indices.add(query_idx)
                
                query_metadata = self.all_metadata[query_idx]
                query_type = query_metadata.get('type', '')
                
                logger.info(f"Query sample {query_idx} - Computing similarity...")
                similarities = similarity_matrix[query_idx]
                
                gc.collect()
                
                positive_candidates = np.where((similarities >= self.pos_similarity_threshold) & 
                                              (np.arange(n_samples) != query_idx))[0]
                
                if len(positive_candidates) == 0:
                    logger.info(f"Query {query_idx} found no positive sample candidates, skipping")
                    continue
                
                if len(positive_candidates) > 10000:
                    logger.info(f"Query {query_idx} - Too many positive candidates ({len(positive_candidates)}), selecting top 10000 by similarity")
                    pos_similarities = similarities[positive_candidates]
                    top_indices = np.argsort(pos_similarities)[-10000:]
                    positive_candidates = positive_candidates[top_indices]
                    
                target_neg_samples = 100000
                negative_candidates = []
                
                check_batch_size = 500000
                max_batches = 2
                
                sample_indices = np.random.choice(n_samples, min(check_batch_size * max_batches, n_samples), replace=False)
                
                try:
                    logger.info(f"Query sample {query_idx} - Computing similarity for {len(sample_indices)} samples")
                    sample_similarities = similarity_matrix[query_idx, sample_indices]
                    
                    neg_mask = (sample_similarities <= self.neg_similarity_threshold) & \
                               (sample_similarities >= self.neg_similarity_threshold_lower)
                    negative_candidates = sample_indices[neg_mask]
                    
                    logger.info(f"Query sample {query_idx} - Found {len(negative_candidates)} negative sample candidates within similarity range")
                    
                except Exception as e:
                    logger.warning(f"Batch negative sample search failed, switching to batch-by-batch search: {e}")
                    
                    for batch_idx in range(max_batches):
                        start_idx = batch_idx * check_batch_size
                        if start_idx >= len(sample_indices):
                            break
                            
                        end_idx = min(start_idx + check_batch_size, len(sample_indices))
                        batch_indices = sample_indices[start_idx:end_idx].tolist()
                        
                        try:
                            batch_similarities = similarity_matrix[query_idx, batch_indices]
                            
                            for i, sim in enumerate(batch_similarities):
                                if self.neg_similarity_threshold_lower <= sim <= self.neg_similarity_threshold:
                                    negative_candidates.append(batch_indices[i])
                            
                        except Exception as e2:
                            logger.warning(f"Batch negative sample search failed: {e2}, trying individual calculation")
                            for idx in batch_indices:
                                try:
                                    sim = float(similarity_matrix[query_idx, idx])
                                    if self.neg_similarity_threshold_lower <= sim <= self.neg_similarity_threshold:
                                        negative_candidates.append(idx)
                                except:
                                    continue
                        
                        if len(negative_candidates) >= target_neg_samples:
                            logger.info(f"Query sample {query_idx} - Found {len(negative_candidates)} negative sample candidates")
                            break
                
                negative_candidates = np.array(negative_candidates)
                
                if len(negative_candidates) <= 1:
                    logger.info(f"Query {query_idx} found insufficient negative sample candidates, skipping")
                    continue
                    
                if len(negative_candidates) > 50000:
                    logger.info(f"Query {query_idx} - Too many negative candidates ({len(negative_candidates)}), randomly sampling to limit to 50000")
                    negative_candidates = np.random.choice(negative_candidates, 50000, replace=False)
                
                pos_candidates_confidence = self.compute_confidence_scores_gpu(
                    positive_candidates, similarity_matrix, query_idx)
                neg_candidates_confidence = self.compute_confidence_scores_gpu(
                    negative_candidates, similarity_matrix, query_idx)
                
                
                if len(positive_candidates) == 0 or len(negative_candidates) == 0:
                    logger.info(f"Query {query_idx} has insufficient positive/negative sample candidates, skipping")
                    del pos_candidates_confidence
                    del neg_candidates_confidence
                    gc.collect()
                    continue
                
                neg_text_samples = []
                neg_image_samples = []
                
                batch_size = 5000
                for i in range(0, len(negative_candidates), batch_size):
                    batch_end = min(i + batch_size, len(negative_candidates))
                    batch_indices = negative_candidates[i:batch_end]
                    
                    for idx in batch_indices:
                        try:
                            sample_type = self.all_metadata[idx].get('type', '')
                            if sample_type == 'text':
                                neg_text_samples.append(idx)
                            elif sample_type == 'image':
                                neg_image_samples.append(idx)
                        except Exception as e:
                            logger.warning(f"Error processing sample {idx}: {e}")
                
                if len(neg_text_samples) == 0 and len(neg_image_samples) == 0:
                    logger.info(f"Query {query_idx} has no negative samples of any modality, skipping")
                    del pos_candidates_confidence
                    del neg_candidates_confidence
                    gc.collect()
                    continue
                
                sorted_pos_indices = sorted(positive_candidates, 
                                    key=lambda i: pos_candidates_confidence[i], reverse=True)
                
                if neg_text_samples:
                    neg_text_samples = sorted(neg_text_samples, 
                                          key=lambda i: neg_candidates_confidence[i])
                
                if neg_image_samples:
                    neg_image_samples = sorted(neg_image_samples, 
                                           key=lambda i: neg_candidates_confidence[i])
                
                pos_text_samples = []
                pos_image_samples = []

                for idx in sorted_pos_indices:
                    sample_type = self.all_metadata[idx].get('type', '')
                    if sample_type == 'text' and len(pos_text_samples) < 3:
                        pos_text_samples.append(idx)
                    elif sample_type == 'image' and len(pos_image_samples) < 3:
                        pos_image_samples.append(idx)
                    
                    if len(pos_text_samples) >= 3 and len(pos_image_samples) >= 3:
                        break

                selected_pos = pos_text_samples + pos_image_samples

                pos_confidence_dict = {}
                neg_confidence_dict = {}

                for idx in selected_pos:
                    pos_confidence_dict[idx] = float(pos_candidates_confidence[idx])

                selected_neg_text = neg_text_samples[:min(len(neg_text_samples), 5)]
                selected_neg_image = neg_image_samples[:min(len(neg_image_samples), 5)]

                for idx in selected_neg_text:
                    neg_confidence_dict[idx] = float(neg_candidates_confidence[idx])

                for idx in selected_neg_image:
                    neg_confidence_dict[idx] = float(neg_candidates_confidence[idx])
                
                del pos_candidates_confidence
                del neg_candidates_confidence
                gc.collect()
                
                positive_samples = []
                for pos_idx in selected_pos:
                    positive_samples.append({
                        'idx': pos_idx,
                        'metadata': self.all_metadata[pos_idx],
                        'similarity': float(similarities[pos_idx]),
                        'confidence': pos_confidence_dict[pos_idx]
                    })
                
                negative_samples = []
                for neg_text_idx in selected_neg_text:
                    negative_samples.append({
                        'idx': neg_text_idx,
                        'metadata': self.all_metadata[neg_text_idx],
                        'similarity': float(similarities[neg_text_idx]),
                        'confidence': neg_confidence_dict[neg_text_idx]
                    })
                    
                for neg_image_idx in selected_neg_image:
                    negative_samples.append({
                        'idx': neg_image_idx,
                        'metadata': self.all_metadata[neg_image_idx],
                        'similarity': float(similarities[neg_image_idx]),
                        'confidence': neg_confidence_dict[neg_image_idx]
                    })
                
                training_data.append({
                    'query_idx': query_idx,
                    'query_metadata': query_metadata,
                    'query_type': query_type,
                    'positive_samples': positive_samples,
                    'negative_samples': negative_samples
                })
                
                success_count += 1
                batch_success_count += 1
                
                if len(training_data) >= self.target_data_count:
                    logger.info(f"Reached target data count {self.target_data_count}, ending processing early")
                    break
                
                if batch_success_count % 10 == 0 or len(training_data) % 50 == 0:
                    pos_text_count = len([s for s in positive_samples if s['metadata']['type'] == 'text'])
                    pos_image_count = len([s for s in positive_samples if s['metadata']['type'] == 'image'])
                    neg_text_count = len([s for s in negative_samples if s['metadata']['type'] == 'text'])
                    neg_image_count = len([s for s in negative_samples if s['metadata']['type'] == 'image'])
                    
                    logger.info(f"Current progress: Generated {len(training_data)}/{self.target_data_count} samples ({len(training_data)/self.target_data_count*100:.1f}%)")
                    logger.info(f"This batch processed: {batch_success_count}/{total_batch_queries} queries")
                    logger.info(f"Recent sample modality statistics:")
                    logger.info(f"  - Positive samples: text {pos_text_count}, image {pos_image_count}")
                    logger.info(f"  - Negative samples: text {neg_text_count}, image {neg_image_count}")
                    
                    gc.collect()
                
                processed_count += 1
                if processed_count % 50 == 0:
                    gc.collect()
            
            if batch_success_count > 0:
                logger.info(f"Current batch completed, successfully generated {batch_success_count} samples, total {len(training_data)}/{self.target_data_count}")
            else:
                logger.warning(f"Current batch failed to generate valid data, consider adjusting similarity thresholds")
        
        logger.info(f"Data generation completed, generated {len(training_data)} training samples in total (target: {self.target_data_count})")
        
        total_pos_text = sum(len([s for s in item['positive_samples'] if s['metadata']['type'] == 'text']) 
                            for item in training_data)
        total_pos_image = sum(len([s for s in item['positive_samples'] if s['metadata']['type'] == 'image']) 
                             for item in training_data)
        total_neg_text = sum(len([s for s in item['negative_samples'] if s['metadata']['type'] == 'text']) 
                            for item in training_data)
        total_neg_image = sum(len([s for s in item['negative_samples'] if s['metadata']['type'] == 'image']) 
                             for item in training_data)

        logger.info("\nFinal modality statistics:")
        logger.info(f"Total positive samples: {total_pos_text + total_pos_image}")
        logger.info(f"  - Text: {total_pos_text} ({total_pos_text/max(1, total_pos_text + total_pos_image)*100:.1f}%)")
        logger.info(f"  - Image: {total_pos_image} ({total_pos_image/max(1, total_pos_text + total_pos_image)*100:.1f}%)")
        logger.info(f"Total negative samples: {total_neg_text + total_neg_image}")
        logger.info(f"  - Text: {total_neg_text} ({total_neg_text/max(1, total_neg_text + total_neg_image)*100:.1f}%)")
        logger.info(f"  - Image: {total_neg_image} ({total_neg_image/max(1, total_neg_text + total_neg_image)*100:.1f}%)")

        self.training_pairs = training_data
        gc.collect()
        
        return training_data
    
    def visualize_embeddings(self, output_path="finetune/embedding_visualization.png"):
        logger.info("Visualization function disabled")
        return
        
            
        
        
        
        
        
        
        
        
            
            
        
        
    
    def save_training_data(self, output_file="finetune_data/tandi/training_pairs.json"):
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        training_pairs_json_serializable = convert_numpy_types(self.training_pairs)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(training_pairs_json_serializable, f, ensure_ascii=False, indent=2)
        logger.info(f"Training data saved to {output_file}")
    
    def run_pipeline(self):
        similarity_matrix = self.compute_similarity_matrix()
        
        self.select_training_samples(similarity_matrix)
        
        
        self.save_training_data(self.output_file)
        
        return self.training_pairs

def check_faiss():
    try:
        import faiss
        return True
    except ImportError:
        logger.error("FAISS library not found, which is required for large-scale data processing.")
        logger.error("Please install FAISS using the following commands:")
        logger.error("  For CPU version: pip install faiss-cpu")
        logger.error("  For GPU version: pip install faiss-gpu")
        logger.error("For more information, visit: https://github.com/facebookresearch/faiss/wiki/Getting-started")
        return False

if __name__ == "__main__":
    if not check_faiss():
        sys.exit(1)
        
    import argparse
    parser = argparse.ArgumentParser(description="Prepare training data for unsupervised domain adaptation")
    parser.add_argument("--pos_threshold", type=float, default=0.85, 
                       help="Positive sample similarity threshold")
    parser.add_argument("--neg_threshold", type=float, default=0.68, 
                       help="Negative sample similarity upper threshold")
    parser.add_argument("--neg_threshold_lower", type=float, default=0.58,
                       help="Negative sample similarity lower threshold")
    parser.add_argument("--max_samples", type=int, default=8,
                       help="Maximum samples per query")
    parser.add_argument("--target_data_count", type=int, default=2000,
                       help="Target number of training data samples to generate")
    parser.add_argument("--initial_query_batch", type=int, default=5000,
                       help="Initial query batch size")
    parser.add_argument("--embeddings_dir", type=str, default="./embeddings/Steam",
                       help="Embeddings directory")
    parser.add_argument("--output_file", type=str, default="./finetune_data/Steam/training_pairs.json",
                       help="Output file path")
    args = parser.parse_args()
    
    data_prep = UnsupervisedDataPreparation(
        pos_similarity_threshold=args.pos_threshold,
        neg_similarity_threshold=args.neg_threshold,
        neg_similarity_threshold_lower=args.neg_threshold_lower,
        target_data_count=args.target_data_count,
        initial_query_batch=args.initial_query_batch,
        embeddings_dir=args.embeddings_dir,
        output_file=args.output_file
    )
    
    data_prep.run_pipeline() 