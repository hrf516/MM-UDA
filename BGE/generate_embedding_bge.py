import torch
import os
os.environ["TOKENIZERS_PARALLELISM"] = "False"
import argparse
import pandas as pd
import numpy as np
from PIL import Image
from bge_interface import BGEInterface
from tqdm import tqdm
import pickle
import logging
import json
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("embedding_generation_bge.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def load_model(model_name="BAAI/BGE-VL-MLLM-S1", device="cuda"):
    logger.info(f"Starting to load BGE model, model name: {model_name}")
    
    bge_model = BGEInterface(model_name=model_name, device=device)
    
    logger.info("BGE model loading completed")
    return bge_model

def create_directories(output_dir="embeddings"):
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Directory created successfully: {output_dir}")
    return output_dir

def load_existing_embeddings(output_dir, embedding_type):
    embeddings_file = f"{output_dir}/{embedding_type}_embeddings.pkl"
    metadata_file = f"{output_dir}/{embedding_type}_metadata.json"
    
    embeddings = []
    metadata = []
    processed_ids = set()
    
    if os.path.exists(embeddings_file) and os.path.exists(metadata_file):
        try:
            with open(embeddings_file, "rb") as f:
                embeddings = pickle.load(f)
            
            with open(metadata_file, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            
            for meta in metadata:
                if 'processing_id' in meta:
                    processed_ids.add(meta['processing_id'])
            
            logger.info(f"Loaded {len(embeddings)} existing {embedding_type} embeddings")
        except Exception as e:
            logger.warning(f"Error loading existing embeddings: {str(e)}, will generate from scratch")
            embeddings = []
            metadata = []
            processed_ids = set()
    
    return embeddings, metadata, processed_ids

def incremental_save_embeddings(embeddings, metadata, output_dir, embedding_type):
    embeddings_file = f"{output_dir}/{embedding_type}_embeddings.pkl"
    metadata_file = f"{output_dir}/{embedding_type}_metadata.json"
    
    try:
        with open(embeddings_file, "wb") as f:
            pickle.dump(embeddings, f)
        
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Incremental save successful: {len(embeddings)} {embedding_type} embeddings")
    except Exception as e:
        logger.error(f"Incremental save failed: {str(e)}")

def generate_text_embeddings_with_name(model, csv_file="./movies_cleaned.csv", batch_size=8, output_dir="embeddings", 
                            instruction=None, is_query=False, save_interval=1000):
    logger.info(f"Starting to process text embeddings, data source: {csv_file}, batch size: {batch_size}, save interval: {save_interval}")
    try:
        text_embeddings, valid_metadata, processed_ids = load_existing_embeddings(output_dir, 'text', use_name_suffix=True)
        
        df = pd.read_csv(csv_file)
        
        if 'description' not in df.columns:
            logger.error(f"'description' column not found in CSV file")
            return None
        
        pending_texts = []
        pending_metadata = []
        
        for _, row in df.iterrows():
            name = row['name']
            description = row['description']
                
            if pd.isna(name) and pd.isna(description):
                    continue
                
            name_str = str(name).strip() if not pd.isna(name) and str(name).strip() else ""
            desc_str = str(description).strip() if not pd.isna(description) and str(description).strip() else ""
                
            if not name_str and not desc_str:
                continue
                
            if name_str and desc_str:
                combined_text = f"Name: {name_str}\nDescription: {desc_str}"
            elif name_str:
                combined_text = f"Name: {name_str}"
            else:
                combined_text = f"Description: {desc_str}"
            
            processing_id = f"text_{row.get('id', len(text_embeddings) + len(pending_texts))}"
            
            if processing_id in processed_ids:
                continue
            
            pending_texts.append(combined_text)
            metadata = {
                'id': str(row.get('id', f"text_{len(text_embeddings) + len(pending_texts) - 1}")),
                'type': 'text',
                'name': row.get('name', ''),
                'text': combined_text,
                'processing_id': processing_id
            }
            pending_metadata.append(metadata)
        
        if not pending_texts:
            logger.info("All text data has been processed")
            return text_embeddings, valid_metadata
        
        logger.info(f"Processed: {len(text_embeddings)} texts, pending: {len(pending_texts)} texts")
        
        total_pending = len(pending_texts)
        for start_idx in tqdm(range(0, total_pending, batch_size), desc="Generating text embeddings"):
            end_idx = min(start_idx + batch_size, total_pending)
            batch_texts = pending_texts[start_idx:end_idx]
            batch_metadata = pending_metadata[start_idx:end_idx]
            
            batch_embeddings_tensor = model.get_text_embeddings(
                texts=batch_texts,
                instruction=instruction,
                is_query=is_query,
                batch_size=batch_size,
                show_progress_bar=False
            )
            
            for i in range(batch_embeddings_tensor.shape[0]):
                text_embeddings.append(batch_embeddings_tensor[i].float().detach().cpu().numpy())
                valid_metadata.append(batch_metadata[i])
            
            if len(text_embeddings) % save_interval < batch_size:
                incremental_save_embeddings(text_embeddings, valid_metadata, output_dir, 'text', use_name_suffix=True)
        
        with open(f"{output_dir}/text_embeddings_name.pkl", "wb") as f:
            pickle.dump(text_embeddings, f)
        
        with open(f"{output_dir}/text_metadata_name.json", "w", encoding="utf-8") as f:
            json.dump(valid_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Text embedding generation completed, total {len(text_embeddings)} valid embeddings")
        return text_embeddings, valid_metadata
    
    except Exception as e:
        logger.error(f"Error generating text embeddings: {str(e)}")
        if text_embeddings:
            incremental_save_embeddings(text_embeddings, valid_metadata, output_dir, 'text', use_name_suffix=True)
        return None

def generate_text_embeddings(model, csv_file="./movies_cleaned.csv", batch_size=8, output_dir="embeddings", 
                            instruction=None, is_query=False, save_interval=1000):
    logger.info(f"Starting to process text embeddings, data source: {csv_file}, batch size: {batch_size}, save interval: {save_interval}")
    try:
        text_embeddings, valid_metadata, processed_ids = load_existing_embeddings(output_dir, 'text')
        
        df = pd.read_csv(csv_file)
        
        if 'description' not in df.columns:
            logger.error(f"'description' column not found in CSV file")
            return None
        
        pending_texts = []
        pending_metadata = []
        
        for _, row in df.iterrows():
            text = row['description']
            if pd.isna(text) or text.strip() == "":
                continue
            
            processing_id = f"text_{row.get('id', len(text_embeddings) + len(pending_texts))}"
            
            if processing_id in processed_ids:
                continue
            
            pending_texts.append(text)
            metadata = {
                'id': str(row.get('id', f"text_{len(text_embeddings) + len(pending_texts) - 1}")),
                'type': 'text',
                'name': row.get('name', ''),
                'text': text,
                'processing_id': processing_id
            }
            pending_metadata.append(metadata)
        
        if not pending_texts:
            logger.info("All text data has been processed")
            return text_embeddings, valid_metadata
        
        logger.info(f"Processed: {len(text_embeddings)} texts, pending: {len(pending_texts)} texts")
        
        total_pending = len(pending_texts)
        for start_idx in tqdm(range(0, total_pending, batch_size), desc="Generating text embeddings"):
            end_idx = min(start_idx + batch_size, total_pending)
            batch_texts = pending_texts[start_idx:end_idx]
            batch_metadata = pending_metadata[start_idx:end_idx]
            
            batch_embeddings_tensor = model.get_text_embeddings(
                texts=batch_texts,
                instruction=instruction,
                is_query=is_query,
                batch_size=batch_size,
                show_progress_bar=False
            )
            
            for i in range(batch_embeddings_tensor.shape[0]):
                text_embeddings.append(batch_embeddings_tensor[i].float().detach().cpu().numpy())
                valid_metadata.append(batch_metadata[i])
            
            if len(text_embeddings) % save_interval < batch_size:
                incremental_save_embeddings(text_embeddings, valid_metadata, output_dir, 'text')
        
        with open(f"{output_dir}/text_embeddings.pkl", "wb") as f:
            pickle.dump(text_embeddings, f)
        
        with open(f"{output_dir}/text_metadata.json", "w", encoding="utf-8") as f:
            json.dump(valid_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Text embedding generation completed, total {len(text_embeddings)} valid embeddings")
        return text_embeddings, valid_metadata
    
    except Exception as e:
        logger.error(f"Error generating text embeddings: {str(e)}")
        if text_embeddings:
            incremental_save_embeddings(text_embeddings, valid_metadata, output_dir, 'text')
        return None

def generate_image_embeddings(model, image_dir="./posters_cleaned", batch_size=4, output_dir="embeddings", 
                             instruction=None, is_query=False, save_interval=1000):
    logger.info(f"Starting to process image embeddings, data source directory: {image_dir}, batch size: {batch_size}, save interval: {save_interval}")
    try:
        image_embeddings, image_metadata, processed_ids = load_existing_embeddings(output_dir, 'image')
        
        os.makedirs(image_dir, exist_ok=True)
        
        image_files = [f for f in os.listdir(image_dir) 
                      if os.path.isfile(os.path.join(image_dir, f)) and 
                      f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
        
        if not image_files:
            logger.warning(f"No image files found in directory {image_dir}")
            return None
        
        logger.info(f"Found {len(image_files)} image files")
        
        pending_images = []
        pending_metadata = []
        
        for i, img_file in enumerate(image_files):
            file_basename = os.path.splitext(img_file)[0]
            processing_id = f"image_{file_basename}"
            
            if processing_id in processed_ids:
                continue
            
            image_path = os.path.join(image_dir, img_file)
            pending_images.append(image_path)
            metadata = {
                'id': f"image_{i}",
                'type': 'image',
                'filename': img_file,
                'path': image_path,
                'processing_id': processing_id
            }
            pending_metadata.append(metadata)
        
        if not pending_images:
            logger.info("All image data has been processed")
            return image_embeddings, image_metadata
        
        logger.info(f"Processed: {len(image_embeddings)} images, pending: {len(pending_images)} images")
        
        total_pending = len(pending_images)
        for start_idx in tqdm(range(0, total_pending, batch_size), desc="Generating image embeddings"):
            end_idx = min(start_idx + batch_size, total_pending)
            batch_images = pending_images[start_idx:end_idx]
            batch_metadata = pending_metadata[start_idx:end_idx]
            
            batch_embeddings_tensor = model.get_image_embeddings(
                images=batch_images,
                instruction=instruction,
                is_query=is_query,
                batch_size=batch_size,
                show_progress_bar=False
            )
            
            for i in range(batch_embeddings_tensor.shape[0]):
                image_embeddings.append(batch_embeddings_tensor[i].float().detach().cpu().numpy())
                image_metadata.append(batch_metadata[i])
            
            if len(image_embeddings) % save_interval < batch_size:
                incremental_save_embeddings(image_embeddings, image_metadata, output_dir, 'image')
        
        with open(f"{output_dir}/image_embeddings.pkl", "wb") as f:
            pickle.dump(image_embeddings, f)
        
        with open(f"{output_dir}/image_metadata.json", "w", encoding="utf-8") as f:
            json.dump(image_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Image embedding generation completed, total {len(image_embeddings)} valid embeddings")
        return image_embeddings, image_metadata
    
    except Exception as e:
        logger.error(f"Error generating image embeddings: {str(e)}")
        if image_embeddings:
            incremental_save_embeddings(image_embeddings, image_metadata, output_dir, 'image')
        return None

def generate_fused_embeddings(model, csv_file="./movies_cleaned.csv", image_dir="./posters_cleaned", 
                            batch_size=4, output_dir="embeddings", instruction=None, is_query=False, save_interval=1000):
    logger.info(f"Starting to process fused embeddings, text source: {csv_file}, image source: {image_dir}, batch size: {batch_size}, save interval: {save_interval}")
    try:
        fused_embeddings, valid_metadata, processed_ids = load_existing_embeddings(output_dir, 'fused')
        
        df = pd.read_csv(csv_file)
        
        if 'description' not in df.columns:
            logger.error(f"'description' column not found in CSV file")
            return None
        
        pending_texts = []
        pending_images = []
        pending_metadata = []
        
        for _, row in df.iterrows():
            text = row['description']
            if pd.isna(text) or text.strip() == "":
                continue
            
            processing_id = f"fused_{row.get('id', len(fused_embeddings) + len(pending_texts))}"
            
            if processing_id in processed_ids:
                continue
            
            image_path = None
            if 'id' in row:
                possible_files = [f"{row['id']}.jpg", f"{row['id']}.png", f"{row['id']}.jpeg"]
                for filename in possible_files:
                    img_path = os.path.join(image_dir, filename)
                    if os.path.exists(img_path):
                        try:
                            test_img = Image.open(img_path)
                            test_img.close()
                            image_path = img_path
                            break
                        except Exception as e:
                            logger.warning(f"Cannot open image {img_path}: {str(e)}")
                            continue
            
            pending_texts.append(text)
            pending_images.append(image_path)
            metadata = {
                'id': str(row.get('id', f"fused_{len(fused_embeddings) + len(pending_texts) - 1}")),
                'type': 'fused',
                'name': row.get('name', ''),
                'text': text,
                'has_image': image_path is not None,
                'image_path': image_path,
                'processing_id': processing_id
            }
            pending_metadata.append(metadata)
        
        if not pending_texts:
            logger.info("All fused data has been processed")
            return fused_embeddings, valid_metadata
        
        logger.info(f"Processed: {len(fused_embeddings)} fused embeddings, pending: {len(pending_texts)}, of which {sum(1 for img in pending_images if img is not None)} have corresponding images")
        
        total_pending = len(pending_texts)
        for start_idx in tqdm(range(0, total_pending, batch_size), desc="Generating fused embeddings"):
            end_idx = min(start_idx + batch_size, total_pending)
            batch_texts = pending_texts[start_idx:end_idx]
            batch_images = pending_images[start_idx:end_idx]
            batch_metadata = pending_metadata[start_idx:end_idx]
            
            batch_embeddings_tensor = model.get_fused_embeddings(
                texts=batch_texts,
                images=batch_images,
                instruction=instruction,
                is_query=is_query,
                batch_size=batch_size,
                show_progress_bar=False
            )
            
            for i in range(batch_embeddings_tensor.shape[0]):
                fused_embeddings.append(batch_embeddings_tensor[i].float().detach().cpu().numpy())
                valid_metadata.append(batch_metadata[i])
            
            if len(fused_embeddings) % save_interval < batch_size:
                incremental_save_embeddings(fused_embeddings, valid_metadata, output_dir, 'fused')
        
        with open(f"{output_dir}/fused_embeddings.pkl", "wb") as f:
            pickle.dump(fused_embeddings, f)
        
        with open(f"{output_dir}/fused_metadata.json", "w", encoding="utf-8") as f:
            json.dump(valid_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Fused embedding generation completed, total {len(fused_embeddings)} valid embeddings")
        return fused_embeddings, valid_metadata
    
    except Exception as e:
        logger.error(f"Error generating fused embeddings: {str(e)}")
        if fused_embeddings:
            incremental_save_embeddings(fused_embeddings, valid_metadata, output_dir, 'fused')
        return None

def combine_all_embeddings(output_dir="embeddings"):
    logger.info("Starting to combine embeddings from all modalities")
    
    all_embeddings = []
    all_metadata = []
    
    try:
        if os.path.exists(f"{output_dir}/text_embeddings.pkl"):
            with open(f"{output_dir}/text_embeddings.pkl", "rb") as f:
                text_embeddings = pickle.load(f)
            
            with open(f"{output_dir}/text_metadata.json", "r", encoding="utf-8") as f:
                text_metadata = json.load(f)
                
            all_embeddings.extend(text_embeddings)
            all_metadata.extend(text_metadata)
            logger.info(f"Loaded {len(text_embeddings)} text embeddings")
    except Exception as e:
        logger.error(f"Error loading text embeddings: {str(e)}")
    
    try:
        if os.path.exists(f"{output_dir}/image_embeddings.pkl"):
            with open(f"{output_dir}/image_embeddings.pkl", "rb") as f:
                image_embeddings = pickle.load(f)
            
            with open(f"{output_dir}/image_metadata.json", "r", encoding="utf-8") as f:
                image_metadata = json.load(f)
                
            all_embeddings.extend(image_embeddings)
            all_metadata.extend(image_metadata)
            logger.info(f"Loaded {len(image_embeddings)} image embeddings")
    except Exception as e:
        logger.error(f"Error loading image embeddings: {str(e)}")
    
    try:
        if os.path.exists(f"{output_dir}/fused_embeddings.pkl"):
            with open(f"{output_dir}/fused_embeddings.pkl", "rb") as f:
                fused_embeddings = pickle.load(f)
            
            with open(f"{output_dir}/fused_metadata.json", "r", encoding="utf-8") as f:
                fused_metadata = json.load(f)
                
            all_embeddings.extend(fused_embeddings)
            all_metadata.extend(fused_metadata)
            logger.info(f"Loaded {len(fused_embeddings)} fused embeddings")
    except Exception as e:
        logger.error(f"Error loading fused embeddings: {str(e)}")
    
    if all_embeddings:
        with open(f"{output_dir}/all_embeddings.pkl", "wb") as f:
            pickle.dump(all_embeddings, f)
        
        with open(f"{output_dir}/all_metadata.json", "w", encoding="utf-8") as f:
            json.dump(all_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Successfully combined and saved {len(all_embeddings)} embeddings")
    else:
        logger.warning("No embedding data found, cannot combine")
    
    return all_embeddings, all_metadata

def parse_args():
    parser = argparse.ArgumentParser(description="Generate multimodal embeddings using BGE model")
    
    parser.add_argument("--model_name", type=str, default="./Letterboxd_Enhanced_train/models/round_1/merged_model/",
                        help="BGE model name")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device type")
    parser.add_argument("--gpu_id", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                        help="GPU device ID")
    
    parser.add_argument("--output_dir", type=str, default="./Letterboxd_Enhanced_train/data/embeddings/round_1/",
                        help="Embedding output directory")
    
    parser.add_argument("--save_interval", type=int, default=1000,
                        help="Auto-save interval (number of embeddings)")
    
    parser.add_argument("--generate_text", action="store_true",
                        help="Whether to generate text embeddings")
    parser.add_argument("--csv_file", type=str, default="../movies_cleaned.csv",
                        help="CSV file path")
    parser.add_argument("--text_batch_size", type=int, default=8,
                        help="Text batch size")
    parser.add_argument("--text_instruction", type=str, default=None,
                        help="Text embedding instruction")
    parser.add_argument("--text_is_query", action="store_true",
                        help="Whether text is in query mode")
    
    parser.add_argument("--generate_image", action="store_true",
                        help="Whether to generate image embeddings")
    parser.add_argument("--image_dir", type=str, default="../posters_cleaned",
                        help="Image directory path")
    parser.add_argument("--image_batch_size", type=int, default=8,
                        help="Image batch size")
    parser.add_argument("--image_instruction", type=str, default=None,
                        help="Image embedding instruction")
    parser.add_argument("--image_is_query", action="store_true",
                        help="Whether image is in query mode")
    
    parser.add_argument("--generate_fused", action="store_true",
                        help="Whether to generate fused embeddings")
    parser.add_argument("--fused_batch_size", type=int, default=8,
                        help="Fused embedding batch size")
    parser.add_argument("--fused_instruction", type=str, default=None,
                        help="Fused embedding instruction")
    parser.add_argument("--fused_is_query", action="store_true",
                        help="Whether fused embedding is in query mode")
    
    parser.add_argument("--combine", action="store_true", default=True,
                        help="Whether to combine all embeddings")
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    
    logger.info("Starting to generate embeddings using BGE model")
    logger.info(f"Auto-save interval: every {args.save_interval} embeddings")
    
    output_dir = create_directories(args.output_dir)
    
    model = load_model(args.model_name, args.device)
    
    if args.generate_text:
        text_result = generate_text_embeddings(
            model,
            csv_file=args.csv_file, 
            batch_size=args.text_batch_size,
            output_dir=output_dir,
            instruction=args.text_instruction,
            is_query=args.text_is_query,
            save_interval=args.save_interval
        )
    
    if args.generate_image:
        image_result = generate_image_embeddings(
            model,
            image_dir=args.image_dir, 
            batch_size=args.image_batch_size,
            output_dir=output_dir,
            instruction=args.image_instruction,
            is_query=args.image_is_query,
            save_interval=args.save_interval
        )
    
    if args.generate_fused:
        fused_result = generate_fused_embeddings(
            model,
            csv_file=args.csv_file,
            image_dir=args.image_dir,
            batch_size=args.fused_batch_size,
            output_dir=output_dir,
            instruction=args.fused_instruction,
            is_query=args.fused_is_query,
            save_interval=args.save_interval
        )
    
    if args.combine:
        combined_result = combine_all_embeddings(output_dir)
    
    logger.info("BGE embedding generation task completed")

if __name__ == "__main__":
    main()