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

def load_base_model_and_processor(model_path, lora_path=None, min_image_tokens=256, max_image_tokens=1280):
    from transformers import AutoModelForVision2Seq, AutoProcessor
    
    logger.info(f"Starting to load base model, model path: {model_path}")
    
    base_model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="cuda:0",
    )
    
    if lora_path is not None and os.path.exists(lora_path):
        from peft import PeftModel
        logger.info(f"Loading LoRA weights, path: {lora_path}")
        base_model = PeftModel.from_pretrained(base_model, lora_path)
        logger.info("LoRA weights loaded")
    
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

def build_separate_faiss_indices(text_embeddings, image_embeddings):
    logger.info("Building separate FAISS indices for text and image embeddings")
    
    text_faiss_index, text_embeddings_array = None, None
    image_faiss_index, image_embeddings_array = None, None
    
    if text_embeddings:
        text_embeddings_array = np.vstack(text_embeddings).astype(np.float32)
        text_dim = text_embeddings_array.shape[1]
        logger.info(f"Number of text embeddings: {len(text_embeddings)}, dimension: {text_dim}")
        
        text_faiss_index = faiss.IndexFlatIP(text_dim)
        faiss.normalize_L2(text_embeddings_array)
        text_faiss_index.add(text_embeddings_array)
        logger.info("Text FAISS index built")
    
    if image_embeddings:
        image_embeddings_array = np.vstack(image_embeddings).astype(np.float32)
        image_dim = image_embeddings_array.shape[1]
        logger.info(f"Number of image embeddings: {len(image_embeddings)}, dimension: {image_dim}")
        
        image_faiss_index = faiss.IndexFlatIP(image_dim)
        faiss.normalize_L2(image_embeddings_array)
        image_faiss_index.add(image_embeddings_array)
        logger.info("Image FAISS index built")
    
    return text_faiss_index, text_embeddings_array, image_faiss_index, image_embeddings_array


def load_text_and_image_embeddings(embeddings_dir):
    logger.info(f"Loading text and image embedding database from directory: {embeddings_dir}")
    
    text_embeddings = []
    text_metadata = []
    image_embeddings = []
    image_metadata = []
    
    text_embeddings_path = os.path.join(embeddings_dir, "text_embeddings_name.pkl")
    text_metadata_path = os.path.join(embeddings_dir, "text_metadata_name.json")
    
    if os.path.exists(text_embeddings_path) and os.path.exists(text_metadata_path):
        try:
            with open(text_embeddings_path, "rb") as f:
                text_embeddings = pickle.load(f)
            with open(text_metadata_path, "r", encoding="utf-8") as f:
                text_metadata = json.load(f)
            logger.info(f"Loaded {len(text_embeddings)} text embeddings (name)")
        except Exception as e:
            logger.error(f"Error loading text embeddings: {str(e)}")
    else:
        logger.warning(f"Text embedding file does not exist: {text_embeddings_path}")
    
    image_embeddings_path = os.path.join(embeddings_dir, "image_embeddings.pkl")
    image_metadata_path = os.path.join(embeddings_dir, "image_metadata.json")
    
    if os.path.exists(image_embeddings_path) and os.path.exists(image_metadata_path):
        try:
            with open(image_embeddings_path, "rb") as f:
                image_embeddings = pickle.load(f)
            with open(image_metadata_path, "r", encoding="utf-8") as f:
                image_metadata = json.load(f)
            logger.info(f"Loaded {len(image_embeddings)} image embeddings")
        except Exception as e:
            logger.error(f"Error loading image embeddings: {str(e)}")
    else:
        logger.warning(f"Image embedding file does not exist: {image_embeddings_path}")
    
    return text_embeddings, text_metadata, image_embeddings, image_metadata


def load_text_and_image_embeddings_for_cross_modal(embeddings_dir):
    logger.info(f"Loading cross-modal retrieval embedding database from directory: {embeddings_dir}")
    
    text_embeddings = []
    text_metadata = []
    image_embeddings = []
    image_metadata = []
    
    text_embeddings_path = os.path.join(embeddings_dir, "text_embeddings.pkl")
    text_metadata_path = os.path.join(embeddings_dir, "text_metadata.json")
    
    if os.path.exists(text_embeddings_path) and os.path.exists(text_metadata_path):
        try:
            with open(text_embeddings_path, "rb") as f:
                text_embeddings = pickle.load(f)
            with open(text_metadata_path, "r", encoding="utf-8") as f:
                text_metadata = json.load(f)
            logger.info(f"Loaded {len(text_embeddings)} text embeddings (for cross-modal retrieval)")
        except Exception as e:
            logger.error(f"Error loading text embeddings: {str(e)}")
    else:
        logger.warning(f"Text embedding file does not exist: {text_embeddings_path}")
    
    image_embeddings_path = os.path.join(embeddings_dir, "image_embeddings.pkl")
    image_metadata_path = os.path.join(embeddings_dir, "image_metadata.json")
    
    if os.path.exists(image_embeddings_path) and os.path.exists(image_metadata_path):
        try:
            with open(image_embeddings_path, "rb") as f:
                image_embeddings = pickle.load(f)
            with open(image_metadata_path, "r", encoding="utf-8") as f:
                image_metadata = json.load(f)
            logger.info(f"Loaded {len(image_embeddings)} image embeddings (for cross-modal retrieval)")
        except Exception as e:
            logger.error(f"Error loading image embeddings: {str(e)}")
    else:
        logger.warning(f"Image embedding file does not exist: {image_embeddings_path}")
    
    return text_embeddings, text_metadata, image_embeddings, image_metadata


def load_fused_embeddings(embeddings_dir):
    logger.info(f"Loading fused embedding database from directory: {embeddings_dir}")
    
    fused_embeddings = []
    fused_metadata = []
    
    fused_embeddings_path = os.path.join(embeddings_dir, "fused_embeddings.pkl")
    fused_metadata_path = os.path.join(embeddings_dir, "fused_metadata.json")
    
    if not os.path.exists(fused_embeddings_path) or not os.path.exists(fused_metadata_path):
        logger.error(f"Fused embedding file does not exist: {fused_embeddings_path} or {fused_metadata_path}")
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
        
        logger.info(f"Successfully loaded query dataset, {len(query_data)} entries")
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
    logger.info(f"Number of fused embeddings: {len(fused_embeddings)}, dimension: {embedding_dim}")
    
    faiss_index = faiss.IndexFlatIP(embedding_dim)
    faiss.normalize_L2(embeddings_array)
    faiss_index.add(embeddings_array)
    logger.info("FAISS index built")
    
    return faiss_index, embeddings_array

def generate_query_embeddings(model, query_data, batch_size=16, instruction=None):
    logger.info(f"Starting to generate query embeddings, {len(query_data)} queries total")
    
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

def calculate_mrr(ranks):
    reciprocal_ranks = [1.0 / (rank + 1) for rank in ranks]
    mrr = np.mean(reciprocal_ranks)
    return mrr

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
    mrr = calculate_mrr(all_ranks) if all_ranks else 0.0
    
    results = {
        "overall_performance": hit_ratios,
        "MRR": mrr,
        "average_rank": float(np.mean(all_ranks)) if all_ranks else 0.0,
        "median_rank": float(np.median(all_ranks)) if all_ranks else 0.0,
        "processed_samples": len(all_ranks),
        "failed_samples": len(failed_queries),
        "total_queries": len(valid_indices),
        "failed_query_details": failed_queries[:10]
    }
    
    return results


def evaluate_text_retrieval(query_data, query_embeddings, valid_indices, text_metadata, text_faiss_index):
    logger.info("Starting text retrieval performance evaluation")
    
    if text_faiss_index is None:
        logger.warning("No text index, skipping text retrieval evaluation")
        return None
    
    text_id_to_idx = {}
    for i, item in enumerate(text_metadata):
        item_id = str(item.get("id", ""))
        if item_id:
            text_id_to_idx[item_id] = i
    
    logger.info(f"Created {len(text_id_to_idx)} text ID to index mappings")
    
    all_ranks = []
    failed_queries = []
    
    for i, query_idx in enumerate(tqdm(valid_indices, desc="Evaluating text retrieval")):
        query_item = query_data[query_idx]
        answer_id = str(query_item.get('id', ''))
        
        if not answer_id:
            continue
        
        try:
            query_embedding = query_embeddings[i].reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(query_embedding)
            
            k = 100
            scores, indices = text_faiss_index.search(query_embedding, k)
            
            correct_idx = text_id_to_idx.get(answer_id)
            
            if correct_idx is None:
                failed_queries.append({'query_idx': query_idx, 'answer_id': answer_id})
                continue
            
            rank = k
            for j, idx in enumerate(indices[0]):
                if idx == correct_idx:
                    rank = j
                    break
            
            all_ranks.append(rank)
            
        except Exception as e:
            logger.error(f"Error processing query {query_idx}: {str(e)}")
            continue
    
    k_values = [1, 3, 5, 10]
    hit_ratios = calculate_hit_ratio(all_ranks, k_values)
    mrr = calculate_mrr(all_ranks) if all_ranks else 0.0
    
    return {
        "performance": hit_ratios,
        "MRR": mrr,
        "average_rank": float(np.mean(all_ranks)) if all_ranks else 0.0,
        "median_rank": float(np.median(all_ranks)) if all_ranks else 0.0,
        "processed_samples": len(all_ranks),
        "failed_samples": len(failed_queries)
    }


def evaluate_image_retrieval(query_data, query_embeddings, valid_indices, image_metadata, image_faiss_index):
    logger.info("Starting image retrieval performance evaluation")
    
    if image_faiss_index is None:
        logger.warning("No image index, skipping image retrieval evaluation")
        return None
    
    image_id_to_idx = {}
    for i, item in enumerate(image_metadata):
        item_id = str(item.get("id", ""))
        if item_id:
            image_id_to_idx[item_id] = i
        filename = item.get("filename", "")
        if filename:
            filename_no_ext = os.path.splitext(filename)[0]
            image_id_to_idx[filename_no_ext] = i
    
    logger.info(f"Created {len(image_id_to_idx)} image ID to index mappings")
    
    all_ranks = []
    failed_queries = []
    
    for i, query_idx in enumerate(tqdm(valid_indices, desc="Evaluating image retrieval")):
        query_item = query_data[query_idx]
        answer_id = str(query_item.get('id', ''))
        
        if not answer_id:
            continue
        
        try:
            query_embedding = query_embeddings[i].reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(query_embedding)
            
            k = 100
            scores, indices = image_faiss_index.search(query_embedding, k)
            
            correct_idx = image_id_to_idx.get(answer_id)
            if correct_idx is None:
                answer_id_no_ext = os.path.splitext(answer_id)[0]
                correct_idx = image_id_to_idx.get(answer_id_no_ext)
            
            if correct_idx is None:
                failed_queries.append({'query_idx': query_idx, 'answer_id': answer_id})
                continue
            
            rank = k
            for j, idx in enumerate(indices[0]):
                if idx == correct_idx:
                    rank = j
                    break
            
            all_ranks.append(rank)
            
        except Exception as e:
            logger.error(f"Error processing query {query_idx}: {str(e)}")
            continue
    
    k_values = [1, 3, 5, 10]
    hit_ratios = calculate_hit_ratio(all_ranks, k_values)
    mrr = calculate_mrr(all_ranks) if all_ranks else 0.0
    
    return {
        "performance": hit_ratios,
        "MRR": mrr,
        "average_rank": float(np.mean(all_ranks)) if all_ranks else 0.0,
        "median_rank": float(np.median(all_ranks)) if all_ranks else 0.0,
        "processed_samples": len(all_ranks),
        "failed_samples": len(failed_queries)
    }


def create_cross_modal_query_mapping(text_metadata, image_metadata):
    logger.info("Creating cross-modal retrieval query to embedding mapping")
    
    text_query_map = {}
    if text_metadata:
        for i, metadata in enumerate(text_metadata):
            text_content = metadata.get('text', '')
            if text_content:
                text_query_map[text_content] = i
            text_id = metadata.get('id', '')
            if text_id:
                text_query_map[str(text_id)] = i
    
    image_query_map = {}
    if image_metadata:
        for i, metadata in enumerate(image_metadata):
            full_path = metadata.get('path', '')
            if full_path:
                image_query_map[full_path] = i
            filename = metadata.get('filename', '')
            if filename:
                image_query_map[filename] = i
                filename_no_ext = os.path.splitext(filename)[0]
                image_query_map[filename_no_ext] = i
            item_id = metadata.get('id', '')
            if item_id:
                image_query_map[str(item_id)] = i
    
    logger.info(f"Created {len(text_query_map)} text query mappings and {len(image_query_map)} image query mappings")
    return text_query_map, image_query_map


def evaluate_cross_modal_retrieval(test_data, text_embeddings_array, text_metadata, 
                                    image_embeddings_array, image_metadata,
                                    text_faiss_index, image_faiss_index,
                                    text_query_map, image_query_map):
    logger.info("Starting cross-modal retrieval evaluation (text-to-image, image-to-text)")
    
    text_id_to_idx = {str(item.get("id", "")): i for i, item in enumerate(text_metadata) if item.get("id")}
    image_id_to_idx = {}
    for i, item in enumerate(image_metadata):
        item_id = str(item.get("id", ""))
        if item_id:
            image_id_to_idx[item_id] = i
        filename = item.get("filename", "")
        if filename:
            filename_no_ext = os.path.splitext(filename)[0]
            image_id_to_idx[filename_no_ext] = i
    
    all_ranks = []
    text_query_ranks = []
    image_query_ranks = []
    failed_queries = []
    
    for test_item in tqdm(test_data, desc="Evaluating cross-modal retrieval"):
        query = test_item.get("query", "")
        answer_id = str(test_item.get("answer", ""))
        query_type = test_item.get("metadata", {}).get("type", "")
        
        if not query or not answer_id:
            continue
        
        try:
            query_embedding = None
            
            if query_type == "text":
                query_idx = text_query_map.get(query)
                if query_idx is None:
                    for text_content, idx in text_query_map.items():
                        if query in text_content or text_content in query:
                            query_idx = idx
                            break
                
                if query_idx is None:
                    failed_queries.append({'query': query[:50], 'reason': 'Text query not found'})
                    continue
                
                query_embedding = text_embeddings_array[query_idx]
                target_faiss_index = image_faiss_index
                target_id_to_idx = image_id_to_idx
                
                if target_faiss_index is None:
                    continue
                    
            elif query_type == "image":
                query_idx = None
                for key in [query, os.path.basename(query), os.path.splitext(os.path.basename(query))[0]]:
                    if key in image_query_map:
                        query_idx = image_query_map[key]
                        break
                
                if query_idx is None:
                    failed_queries.append({'query': query[:50], 'reason': 'Image query not found'})
                    continue
                
                query_embedding = image_embeddings_array[query_idx]
                target_faiss_index = text_faiss_index
                target_id_to_idx = text_id_to_idx
                
                if target_faiss_index is None:
                    continue
            else:
                continue
            
            query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(query_embedding)
            
            k = 100
            scores, indices = target_faiss_index.search(query_embedding, k)
            
            correct_idx = target_id_to_idx.get(answer_id)
            if correct_idx is None:
                answer_id_no_ext = os.path.splitext(answer_id)[0]
                correct_idx = target_id_to_idx.get(answer_id_no_ext)
            
            if correct_idx is None:
                failed_queries.append({'answer_id': answer_id, 'reason': 'Answer ID not found'})
                continue
            
            rank = k
            for j, idx in enumerate(indices[0]):
                if idx == correct_idx:
                    rank = j
                    break
            
            all_ranks.append(rank)
            if query_type == "text":
                text_query_ranks.append(rank)
            elif query_type == "image":
                image_query_ranks.append(rank)
                
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            continue
    
    k_values = [1, 3, 5, 10]
    overall_hit_ratios = calculate_hit_ratio(all_ranks, k_values)
    text_hit_ratios = calculate_hit_ratio(text_query_ranks, k_values) if text_query_ranks else {}
    image_hit_ratios = calculate_hit_ratio(image_query_ranks, k_values) if image_query_ranks else {}
    
    overall_mrr = calculate_mrr(all_ranks) if all_ranks else 0.0
    text_mrr = calculate_mrr(text_query_ranks) if text_query_ranks else 0.0
    image_mrr = calculate_mrr(image_query_ranks) if image_query_ranks else 0.0
    
    return {
        "overall_performance": overall_hit_ratios,
        "overall_MRR": overall_mrr,
        "text_to_image_performance": text_hit_ratios,
        "text_to_image_MRR": text_mrr,
        "image_to_text_performance": image_hit_ratios,
        "image_to_text_MRR": image_mrr,
        "processed_samples": len(all_ranks),
        "text_query_samples": len(text_query_ranks),
        "image_query_samples": len(image_query_ranks),
        "failed_samples": len(failed_queries),
        "average_rank": float(np.mean(all_ranks)) if all_ranks else 0.0,
        "median_rank": float(np.median(all_ranks)) if all_ranks else 0.0
    }


def main():
    parser = argparse.ArgumentParser(description="Hybrid modality retrieval evaluation script - GME model version")
    parser.add_argument("--model_path", type=str, default="../models/gme-Qwen2-VL-7B-Instruct",
                        help="GME model path (base model path)")
    parser.add_argument("--lora_path", type=str, default=None,
                        help="LoRA weights path (optional, loads base model + LoRA if provided)")
    parser.add_argument("--embeddings_dir", type=str, default="./embeddings/Letterboxd",
                        help="Fused embeddings directory")
    parser.add_argument("--query_file", type=str, default="../finetune_data/test_data/test_dataset_hybrid.json",
                        help="Query file path")
    parser.add_argument("--cross_modal_test_file", type=str, default="../finetune_data/test_data/test_dataset.json",
                        help="Cross-modal retrieval test dataset file path")
    parser.add_argument("--output_file", type=str, default="./evaluate/ev_new/letterboxd_base.json",
                        help="Evaluation results output file path")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Query embedding generation batch size")
    parser.add_argument("--instruction", type=str, default=None,
                        help="Query embedding instruction")
    
    args = parser.parse_args()
    
    logger.info("Loading GME model...")
    base_model, processor = load_base_model_and_processor(args.model_path, lora_path=args.lora_path)
    gme_model = create_gme_model(base_model, processor)
    
    fused_embeddings, fused_metadata = load_fused_embeddings(args.embeddings_dir)
    
    faiss_index = None
    embeddings_array = None
    if fused_embeddings is not None and fused_metadata is not None:
        faiss_index, embeddings_array = build_faiss_index(fused_embeddings)
        if faiss_index is None:
            logger.warning("Unable to build fused embedding FAISS index, skipping fused embedding evaluation")
    else:
        logger.warning("Fused embedding database not found, skipping fused embedding evaluation")
    
    text_embeddings, text_metadata, image_embeddings, image_metadata = load_text_and_image_embeddings(args.embeddings_dir)
    
    if not text_embeddings and not image_embeddings:
        logger.error("Unable to load text and image embedding database, exiting")
        return
    
    text_faiss_index, text_embeddings_array, image_faiss_index, image_embeddings_array = build_separate_faiss_indices(text_embeddings, image_embeddings)
    
    cross_text_embeddings, cross_text_metadata, cross_image_embeddings, cross_image_metadata = load_text_and_image_embeddings_for_cross_modal(args.embeddings_dir)
    
    cross_text_faiss_index, cross_text_embeddings_array, cross_image_faiss_index, cross_image_embeddings_array = build_separate_faiss_indices(cross_text_embeddings, cross_image_embeddings)
    
    cross_text_query_map, cross_image_query_map = create_cross_modal_query_mapping(cross_text_metadata, cross_image_metadata)
    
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
    
    logger.info("Query embedding generation completed, releasing model GPU memory...")
    del gme_model
    del base_model
    del processor
    torch.cuda.empty_cache()
    logger.info("Model GPU memory released")
    
    fused_results = None
    if faiss_index is not None and fused_metadata is not None:
        logger.info("Starting fused embedding retrieval evaluation...")
        fused_results = evaluate_model(
            query_data,
            query_embeddings,
            valid_indices,
            fused_metadata,
            faiss_index
        )
    else:
        logger.warning("Skipping fused embedding retrieval evaluation")
    
    text_results = evaluate_text_retrieval(
        query_data,
        query_embeddings,
        valid_indices,
        text_metadata,
        text_faiss_index
    )
    
    image_results = evaluate_image_retrieval(
        query_data,
        query_embeddings,
        valid_indices,
        image_metadata,
        image_faiss_index
    )
    
    cross_modal_results = None
    if os.path.exists(args.cross_modal_test_file):
        cross_modal_test_data = load_query_dataset(args.cross_modal_test_file)
        if cross_modal_test_data and cross_text_embeddings_array is not None and cross_image_embeddings_array is not None:
            cross_modal_results = evaluate_cross_modal_retrieval(
                cross_modal_test_data,
                cross_text_embeddings_array, cross_text_metadata,
                cross_image_embeddings_array, cross_image_metadata,
                cross_text_faiss_index, cross_image_faiss_index,
                cross_text_query_map, cross_image_query_map
            )
    else:
        logger.warning(f"Cross-modal retrieval test file does not exist: {args.cross_modal_test_file}")
    
    results = {
        "fused_embedding_retrieval": fused_results,
        "text_retrieval": text_results,
        "image_retrieval": image_results,
        "cross_modal_retrieval": cross_modal_results
    }
    
    logger.info("\n" + "="*60)
    logger.info("Hybrid Modality Retrieval Evaluation Results - GME Model")
    logger.info("="*60)
    
    if fused_results:
        logger.info("\n[Fused Embedding Retrieval]")
        logger.info(f"Total queries: {fused_results['total_queries']}")
        logger.info(f"Processed samples: {fused_results['processed_samples']}")
        logger.info(f"Failed samples: {fused_results['failed_samples']}")
        logger.info(f"Average rank: {fused_results['average_rank']:.2f}")
        logger.info(f"Median rank: {fused_results['median_rank']:.2f}")
        logger.info(f"MRR: {fused_results['MRR']:.4f}")
        logger.info("Performance:")
        for metric, value in fused_results['overall_performance'].items():
            logger.info(f"  {metric}: {value*100:.2f}%")
    else:
        logger.info("\n[Fused Embedding Retrieval]")
        logger.info("Not evaluated (fused embedding data does not exist)")
    
    if text_results:
        logger.info("\n[Text Retrieval]")
        logger.info(f"Processed samples: {text_results['processed_samples']}")
        logger.info(f"Failed samples: {text_results['failed_samples']}")
        logger.info(f"Average rank: {text_results['average_rank']:.2f}")
        logger.info(f"MRR: {text_results['MRR']:.4f}")
        logger.info("Performance:")
        for metric, value in text_results['performance'].items():
            logger.info(f"  {metric}: {value*100:.2f}%")
    
    if image_results:
        logger.info("\n[Image Retrieval]")
        logger.info(f"Processed samples: {image_results['processed_samples']}")
        logger.info(f"Failed samples: {image_results['failed_samples']}")
        logger.info(f"Average rank: {image_results['average_rank']:.2f}")
        logger.info(f"MRR: {image_results['MRR']:.4f}")
        logger.info("Performance:")
        for metric, value in image_results['performance'].items():
            logger.info(f"  {metric}: {value*100:.2f}%")
    
    if cross_modal_results:
        logger.info("\n[Cross-Modal Retrieval]")
        logger.info(f"Processed samples: {cross_modal_results['processed_samples']}")
        logger.info(f"Text query samples: {cross_modal_results['text_query_samples']}")
        logger.info(f"Image query samples: {cross_modal_results['image_query_samples']}")
        logger.info(f"Failed samples: {cross_modal_results['failed_samples']}")
        logger.info(f"Average rank: {cross_modal_results['average_rank']:.2f}")
        logger.info(f"Overall MRR: {cross_modal_results['overall_MRR']:.4f}")
        logger.info("Overall performance:")
        for metric, value in cross_modal_results['overall_performance'].items():
            logger.info(f"  {metric}: {value*100:.2f}%")
        if cross_modal_results['text_to_image_performance']:
            logger.info(f"Text-to-image MRR: {cross_modal_results['text_to_image_MRR']:.4f}")
            logger.info("Text-to-image performance:")
            for metric, value in cross_modal_results['text_to_image_performance'].items():
                logger.info(f"  {metric}: {value*100:.2f}%")
        if cross_modal_results['image_to_text_performance']:
            logger.info(f"Image-to-text MRR: {cross_modal_results['image_to_text_MRR']:.4f}")
            logger.info("Image-to-text performance:")
            for metric, value in cross_modal_results['image_to_text_performance'].items():
                logger.info(f"  {metric}: {value*100:.2f}%")
    
    output_dir = os.path.dirname(args.output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Created output directory: {output_dir}")
    
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"\nEvaluation results saved to: {args.output_file}")
    logger.info("="*60)

if __name__ == "__main__":
    main()