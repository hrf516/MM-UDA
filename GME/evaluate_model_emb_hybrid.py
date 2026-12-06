import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import sys
import numpy as np
import pandas as pd
import json
import pickle
import logging
from tqdm import tqdm
from pathlib import Path
import argparse
import faiss
import torch
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("model_evaluation_hybrid.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def load_base_model_and_processor(model_path, min_image_tokens=256, max_image_tokens=1280):
    from transformers import AutoModelForVision2Seq, AutoProcessor
    
    logger.info(f"Loading base model, model path: {model_path}")
    
    base_model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="cuda:0",
    )
    base_model.eval()
    
    logger.info("Base model loaded")
    
    min_pixels = min_image_tokens * 28 * 28
    max_pixels = max_image_tokens * 28 * 28
    processor = AutoProcessor.from_pretrained(
        model_path, 
        min_pixels=min_pixels, 
        max_pixels=max_pixels,
        use_fast=True
    )
    processor.tokenizer.padding_side = 'right'
    
    logger.info("Processor loaded")
    
    return base_model, processor

def create_gme_model(base_model, processor, max_length=1800):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gme_inference import GmeQwen2VL
    
    logger.info("Creating GME model instance")
    gme_model = GmeQwen2VL(
        base_model=base_model,
        processor=processor,
        max_length=max_length
    )
    logger.info("GME model created")
    return gme_model

def load_fused_embeddings(embeddings_dir):
    logger.info(f"Loading fused embedding database from directory: {embeddings_dir}")
    
    fused_embeddings = []
    fused_metadata = []
    
    fused_embeddings_path = os.path.join(embeddings_dir, "fused_embeddings.pkl")
    fused_metadata_path = os.path.join(embeddings_dir, "fused_metadata.json")
    
    if not os.path.exists(fused_embeddings_path) or not os.path.exists(fused_metadata_path):
        logger.error(f"Fused embedding files do not exist: {fused_embeddings_path} or {fused_metadata_path}")
        return None, None
    
    try:
        with open(fused_embeddings_path, "rb") as f:
            fused_embeddings = pickle.load(f)
        with open(fused_metadata_path, "r", encoding="utf-8") as f:
            fused_metadata = json.load(f)
        logger.info(f"Loaded {len(fused_embeddings)} fused embeddings")
    except Exception as e:
        logger.error(f"Error loading fused embeddings: {str(e)}")
        return None, None
    
    return fused_embeddings, fused_metadata

def load_query_dataset(query_file_path):
    logger.info(f"Loading query dataset: {query_file_path}")
    try:
        with open(query_file_path, "r", encoding="utf-8") as f:
            query_data = json.load(f)
        
        logger.info(f"Successfully loaded query dataset, total {len(query_data)} records")
        return query_data
    except Exception as e:
        logger.error(f"Error loading query dataset: {str(e)}")
        return []

def build_faiss_index(fused_embeddings):
    logger.info("Building FAISS index for fused embeddings")
    
    if not fused_embeddings:
        logger.error("No fused embedding data")
        return None, None
    
    embeddings_array = np.vstack(fused_embeddings).astype(np.float32)
    embedding_dim = embeddings_array.shape[1]
    logger.info(f"Fused embedding count: {len(fused_embeddings)}, dimension: {embedding_dim}")
    
    faiss_index = faiss.IndexFlatIP(embedding_dim)
    faiss.normalize_L2(embeddings_array)
    faiss_index.add(embeddings_array)
    logger.info("FAISS index built")
    
    return faiss_index, embeddings_array

def generate_query_embeddings(model, query_data, batch_size=16, instruction=None):
    logger.info(f"Starting query embedding generation, total {len(query_data)} queries")
    
    query_embeddings = []
    valid_indices = []
    
    total_batches = (len(query_data) + batch_size - 1) // batch_size
    
    for batch_idx in tqdm(range(total_batches), desc="Generating query embeddings"):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(query_data))
        batch_data = query_data[batch_start:batch_end]
        
        batch_queries = []
        batch_valid_indices = []
        
        for i, item in enumerate(batch_data):
            query = item.get('query', '')
            if query and query.strip():
                batch_queries.append(query)
                batch_valid_indices.append(batch_start + i)
        
        if not batch_queries:
            logger.warning(f"No valid queries in batch {batch_idx+1}/{total_batches}")
            continue
        
        try:
            if instruction:
                batch_embedding = model.get_text_embeddings(
                    texts=batch_queries,
                    instruction=instruction,
                    batch_size=len(batch_queries),
                    show_progress_bar=False
                )
            else:
                batch_embedding = model.get_text_embeddings(
                    texts=batch_queries,
                    batch_size=len(batch_queries),
                    show_progress_bar=False
                )
            
            for i in range(len(batch_queries)):
                query_embeddings.append(batch_embedding[i].float().detach().cpu().numpy())
                valid_indices.append(batch_valid_indices[i])
            
            logger.info(f"Processed batch {batch_idx+1}/{total_batches}, {len(batch_queries)} queries")
            
        except Exception as e:
            logger.error(f"Error processing batch {batch_idx+1}: {str(e)}")
            continue
    
    logger.info(f"Query embedding generation completed, {len(query_embeddings)} valid embeddings")
    return query_embeddings, valid_indices

def calculate_hit_ratio(ranks, k_values=[1, 3, 5, 10]):
    hit_ratios = {}
    total = len(ranks)
    
    for k in k_values:
        hits = sum(1 for rank in ranks if rank < k)
        hit_ratio = hits / total if total > 0 else 0
        hit_ratios[f"Hit@{k}"] = hit_ratio
    
    return hit_ratios

def evaluate_model(query_data, query_embeddings, valid_indices, fused_metadata, faiss_index):
    logger.info("Starting model performance evaluation")
    
    id_to_idx = {}
    for i, item in enumerate(fused_metadata):
        item_id = str(item.get("id", ""))
        if item_id:
            id_to_idx[item_id] = i
    
    logger.info(f"Created {len(id_to_idx)} ID to index mappings")
    
    all_ranks = []
    failed_queries = []
    
    for i, query_idx in enumerate(tqdm(valid_indices, desc="Evaluating queries")):
        query_item = query_data[query_idx]
        answer_id = str(query_item.get('id', ''))
        
        if not answer_id:
            logger.warning(f"Query {query_idx} has no answer ID, skipping")
            continue
        
        try:
            query_embedding = query_embeddings[i].reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(query_embedding)
            
            k = 100
            scores, indices = faiss_index.search(query_embedding, k)
            
            correct_idx = id_to_idx.get(answer_id)
            
            if correct_idx is None:
                logger.warning(f"Correct answer ID {answer_id} not in database, skipping this query")
                failed_queries.append({
                    'query_idx': query_idx,
                    'answer_id': answer_id,
                    'query': query_item.get('query', '')
                })
                continue
            
            rank = -1
            for j, idx in enumerate(indices[0]):
                if idx == correct_idx:
                    rank = j
                    break
            
            if rank == -1:
                logger.warning(f"Correct answer not in top {k} results, setting rank to {k}")
                rank = k
            
            all_ranks.append(rank)
            
        except Exception as e:
            logger.error(f"Error processing query {query_idx}: {str(e)}")
            continue
    
    k_values = [1, 3, 5, 10]
    hit_ratios = calculate_hit_ratio(all_ranks, k_values)
    
    results = {
        "overall_performance": hit_ratios,
        "processed_samples": len(all_ranks),
        "failed_samples": len(failed_queries),
        "total_queries": len(valid_indices),
        "failed_query_details": failed_queries[:10]
    }
    
    return results

def main():
    parser = argparse.ArgumentParser(description="Hybrid modal retrieval evaluation script")
    parser.add_argument("--model_path", type=str, default="../models/gme-Qwen2-VL-7B-Instruct",
                        help="GME model path")
    parser.add_argument("--embeddings_dir", type=str, default="./embeddings/Letterboxd",
                        help="Fused embedding directory")
    parser.add_argument("--query_file", type=str, default="../finetune_data/test_data/test_dataset_hybrid.json",
                        help="Query file path")
    parser.add_argument("--output_file", type=str, default="./evaluate/Letterboxd_enhanced_train/evaluation_results_hybrid_base.json",
                        help="Evaluation results output file path")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Query embedding generation batch size")
    parser.add_argument("--instruction", type=str, default=None,
                        help="Query embedding instruction")
    
    args = parser.parse_args()
    
    logger.info("Loading GME model...")
    base_model, processor = load_base_model_and_processor(args.model_path)
    gme_model = create_gme_model(base_model, processor)
    
    fused_embeddings, fused_metadata = load_fused_embeddings(args.embeddings_dir)
    
    if fused_embeddings is None or fused_metadata is None:
        logger.error("Unable to load fused embedding database, exiting")
        return
    
    faiss_index, embeddings_array = build_faiss_index(fused_embeddings)
    
    if faiss_index is None:
        logger.error("Unable to build FAISS index, exiting")
        return
    
    query_data = load_query_dataset(args.query_file)
    
    if not query_data:
        logger.error("Unable to load query dataset, exiting")
        return
    
    query_embeddings, valid_indices = generate_query_embeddings(
        gme_model, 
        query_data, 
        batch_size=args.batch_size,
        instruction=args.instruction
    )
    
    if not query_embeddings:
        logger.error("Unable to generate query embeddings, exiting")
        return
    
    results = evaluate_model(
        query_data,
        query_embeddings,
        valid_indices,
        fused_metadata,
        faiss_index
    )
    
    logger.info("\n=== Hybrid Modal Retrieval Evaluation Results ===")
    logger.info(f"Total queries: {results['total_queries']}")
    logger.info(f"Processed samples: {results['processed_samples']}")
    logger.info(f"Failed samples: {results['failed_samples']}")
    
    logger.info("\nOverall performance:")
    for metric, value in results['overall_performance'].items():
        logger.info(f"{metric}: {value*100:.2f}%")
    
    output_dir = os.path.dirname(args.output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Created output directory: {output_dir}")
    
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"Evaluation results saved to: {args.output_file}")

if __name__ == "__main__":
    main()