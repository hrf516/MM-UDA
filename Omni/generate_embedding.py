from transformers.utils import is_flash_attn_2_available
import torch
import os
import argparse
import pandas as pd
import numpy as np
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from qwen_omni_utils import process_mm_info
from utils_batch import generate_embeddings_batch, text_message_template, image_message_template, video_message_template, batch_text_message_template, batch_image_message_template, batch_video_message_template
from PIL import Image
from tqdm import tqdm
import pickle
import logging
import json
from pathlib import Path
from peft import PeftModel

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("embedding_generation.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class QwenAudioWarningFilter(logging.Filter):
    def filter(self, record):
        return not (record.levelno == logging.WARNING and 
                   "System prompt modified, audio output may not work" in record.getMessage())

logging.getLogger('root').addFilter(QwenAudioWarningFilter())

def load_model(model_path):
    logger.info(f"Starting model loading, model path: {model_path}")
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_path,
        attn_implementation="flash_attention_2" if is_flash_attn_2_available() else "sdpa",
        device_map="cuda:0",
        torch_dtype=torch.bfloat16
    ).eval()
    logger.info("Model loading completed")
    return model, processor

def create_directories(output_dir="embeddings"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("image", exist_ok=True)
    os.makedirs("video", exist_ok=True)
    logger.info(f"Directories created successfully: {output_dir}, image, video")
    return output_dir

def generate_text_embeddings_with_name(model, processor, csv_file="./movies_cleaned.csv", batch_size=8, output_dir="embeddings"):
    logger.info(f"Starting text embedding processing, data source: {csv_file}, batch size: {batch_size}")
    try:
        df = pd.read_csv(csv_file)
        
        if 'description' not in df.columns:
            logger.error(f"'description' column not found in CSV file")
            return None
        
        text_embeddings = []
        text_metadata = []
        
        total_rows = len(df)
        total_batches = (total_rows + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="Text embedding batch generation"):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, total_rows)
            batch_df = df.iloc[batch_start:batch_end]
            
            batch_texts = []
            valid_indices = []
            
            for i, (_, row) in enumerate(batch_df.iterrows()):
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

                if not pd.isna(combined_text) and combined_text.strip() != "":
                    batch_texts.append(combined_text)
                    valid_indices.append(i)
            
            if not batch_texts:
                logger.info(f"No valid text in batch {batch_idx+1}/{total_batches}, skipping")
                continue
            
            try:
                batch_messages = batch_text_message_template(batch_texts)
                batch_embedding = generate_embeddings_batch(model, processor, batch_messages, batch=True)
                
                for i, embed_idx in enumerate(valid_indices):
                    row = batch_df.iloc[embed_idx]
                    text_embeddings.append(batch_embedding[i].float().detach().cpu().numpy())
                    metadata = {
                        'id': str(row.get('id', f"text_{batch_start + embed_idx}")),
                        'type': 'text',
                        'name': row.get('name', ''),
                        'text': batch_texts[i]
                    }
                    text_metadata.append(metadata)
                
                logger.info(f"Processed batch {batch_idx+1}/{total_batches}, {len(batch_texts)} valid texts")
                
            except Exception as e:
                logger.error(f"Error processing batch {batch_idx+1}: {str(e)}")
        
        with open(f"{output_dir}/text_embeddings_name.pkl", "wb") as f:
            pickle.dump(text_embeddings, f)
        
        with open(f"{output_dir}/text_metadata_name.json", "w", encoding="utf-8") as f:
            json.dump(text_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Text embedding generation completed, {len(text_embeddings)} valid embeddings")
        return text_embeddings, text_metadata
    
    except Exception as e:
        logger.error(f"Error generating text embeddings: {str(e)}")
        return None

def generate_text_embeddings(model, processor, csv_file="./movies_cleaned.csv", batch_size=8, output_dir="embeddings"):
    logger.info(f"Starting text embedding processing, data source: {csv_file}, batch size: {batch_size}")
    try:
        df = pd.read_csv(csv_file)
        
        if 'description' not in df.columns:
            logger.error(f"'description' column not found in CSV file")
            return None
        
        text_embeddings = []
        text_metadata = []
        
        total_rows = len(df)
        total_batches = (total_rows + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="Text embedding batch generation"):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, total_rows)
            batch_df = df.iloc[batch_start:batch_end]
            
            batch_texts = []
            valid_indices = []
            
            for i, (_, row) in enumerate(batch_df.iterrows()):
                text = row['description']
                if not pd.isna(text) and text.strip() != "":
                    batch_texts.append(text)
                    valid_indices.append(i)
            
            if not batch_texts:
                logger.info(f"No valid text in batch {batch_idx+1}/{total_batches}, skipping")
                continue
            
            try:
                batch_messages = batch_text_message_template(batch_texts)
                batch_embedding = generate_embeddings_batch(model, processor, batch_messages, batch=True)
                
                for i, embed_idx in enumerate(valid_indices):
                    row = batch_df.iloc[embed_idx]
                    text_embeddings.append(batch_embedding[i].float().detach().cpu().numpy())
                    metadata = {
                        'id': str(row.get('id', f"text_{batch_start + embed_idx}")),
                        'type': 'text',
                        'name': row.get('name', ''),
                        'text': batch_texts[i]
                    }
                    text_metadata.append(metadata)
                
                logger.info(f"Processed batch {batch_idx+1}/{total_batches}, {len(batch_texts)} valid texts")
                
            except Exception as e:
                logger.error(f"Error processing batch {batch_idx+1}: {str(e)}")
        
        with open(f"{output_dir}/text_embeddings.pkl", "wb") as f:
            pickle.dump(text_embeddings, f)
        
        with open(f"{output_dir}/text_metadata.json", "w", encoding="utf-8") as f:
            json.dump(text_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Text embedding generation completed, {len(text_embeddings)} valid embeddings")
        return text_embeddings, text_metadata
    
    except Exception as e:
        logger.error(f"Error generating text embeddings: {str(e)}")
        return None

def generate_image_embeddings(model, processor, image_dir="./posters_cleaned", batch_size=4, output_dir="embeddings"):
    logger.info(f"Starting image embedding processing, source directory: {image_dir}, batch size: {batch_size}")
    try:
        os.makedirs(image_dir, exist_ok=True)
        
        image_files = [f for f in os.listdir(image_dir) 
                      if os.path.isfile(os.path.join(image_dir, f)) and 
                      f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
        
        if not image_files:
            logger.warning(f"No image files found in directory {image_dir}")
            return None
        
        image_embeddings = []
        image_metadata = []
        
        total_images = len(image_files)
        total_batches = (total_images + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="Image embedding batch generation"):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, total_images)
            batch_files = image_files[batch_start:batch_end]
            
            batch_image_paths = [os.path.join(image_dir, img_file) for img_file in batch_files]
            
            try:
                batch_messages = batch_image_message_template(batch_image_paths)
                batch_embedding = generate_embeddings_batch(model, processor, batch_messages, batch=True)
                
                for i, img_file in enumerate(batch_files):
                    image_path = batch_image_paths[i]
                    image_embeddings.append(batch_embedding[i].float().detach().cpu().numpy())
                    metadata = {
                        'id': f"image_{batch_start + i}",
                        'type': 'image',
                        'filename': img_file,
                        'path': image_path
                    }
                    image_metadata.append(metadata)
                
                logger.info(f"Processed batch {batch_idx+1}/{total_batches}, {len(batch_files)} images")
                
            except Exception as e:
                logger.error(f"Error processing batch {batch_idx+1}: {str(e)}")
        
        with open(f"{output_dir}/image_embeddings.pkl", "wb") as f:
            pickle.dump(image_embeddings, f)
        
        with open(f"{output_dir}/image_metadata.json", "w", encoding="utf-8") as f:
            json.dump(image_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Image embedding generation completed, {len(image_embeddings)} valid embeddings")
        return image_embeddings, image_metadata
    
    except Exception as e:
        logger.error(f"Error generating image embeddings: {str(e)}")
        return None

def generate_video_embeddings(model, processor, video_dir="./MovieChat/cut_videos/", batch_size=2, output_dir="embeddings"):
    logger.info(f"Starting video embedding processing, source directory: {video_dir}, batch size: {batch_size}")
    try:
        os.makedirs(video_dir, exist_ok=True)
        
        video_files = [f for f in os.listdir(video_dir) 
                      if os.path.isfile(os.path.join(video_dir, f)) and 
                      f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm'))]
        
        if not video_files:
            logger.warning(f"No video files found in directory {video_dir}")
            return None
        
        video_embeddings = []
        video_metadata = []
        
        total_videos = len(video_files)
        total_batches = (total_videos + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="Video embedding batch generation"):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, total_videos)
            batch_files = video_files[batch_start:batch_end]
            
            batch_video_paths = [os.path.join(video_dir, vid_file) for vid_file in batch_files]
            
            try:
                batch_messages = batch_video_message_template(batch_video_paths)
                batch_embedding = generate_embeddings_batch(model, processor, batch_messages, batch=True)
                
                for i, vid_file in enumerate(batch_files):
                    video_path = batch_video_paths[i]
                    video_embeddings.append(batch_embedding[i].float().detach().cpu().numpy())
                    metadata = {
                        'id': f"video_{batch_start + i}",
                        'type': 'video',
                        'filename': vid_file,
                        'path': video_path
                    }
                    video_metadata.append(metadata)
                
                logger.info(f"Processed batch {batch_idx+1}/{total_batches}, {len(batch_files)} videos")
                
            except Exception as e:
                logger.error(f"Error processing batch {batch_idx+1}: {str(e)}")
        
        with open(f"{output_dir}/video_embeddings.pkl", "wb") as f:
            pickle.dump(video_embeddings, f)
        
        with open(f"{output_dir}/video_metadata.json", "w", encoding="utf-8") as f:
            json.dump(video_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Video embedding generation completed, {len(video_embeddings)} valid embeddings")
        return video_embeddings, video_metadata
    
    except Exception as e:
        logger.error(f"Error generating video embeddings: {str(e)}")
        return None

def generate_fused_embeddings(model, processor, csv_file="./movies_cleaned.csv", image_dir="./posters_cleaned", 
                            batch_size=4, output_dir="embeddings"):
    logger.info(f"Starting fused embedding processing (text + image), text source: {csv_file}, image source: {image_dir}, batch size: {batch_size}")
    try:
        df = pd.read_csv(csv_file)
        
        if 'name' not in df.columns or 'description' not in df.columns:
            logger.error(f"'name' or 'description' column not found in CSV file")
            return None
        
        fused_embeddings = []
        fused_metadata = []
        
        total_rows = len(df)
        total_batches = (total_rows + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="Fused embedding batch generation"):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, total_rows)
            batch_df = df.iloc[batch_start:batch_end]
            
            batch_messages = []
            valid_indices = []
            
            for i, (_, row) in enumerate(batch_df.iterrows()):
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
                
                image_path = None
                if 'id' in row:
                    possible_files = [f"{row['id']}.jpg", f"{row['id']}.png", f"{row['id']}.jpeg", f"{row['id']}.webp"]
                    for filename in possible_files:
                        img_path = os.path.join(image_dir, filename)
                        if os.path.exists(img_path):
                            try:
                                Image.open(img_path).convert('RGB')
                                image_path = img_path
                                break
                            except Exception as e:
                                logger.warning(f"Cannot open image {img_path}: {str(e)}")
                                continue
                
                content = [{'type': 'text', 'text': combined_text}]
                if image_path:
                    content.append({'type': 'image', 'image': image_path})
                
                message = [{'role': 'user', 'content': content}]
                batch_messages.append(message)
                valid_indices.append(i)
            
            if not batch_messages:
                logger.info(f"No valid data in batch {batch_idx+1}/{total_batches}, skipping")
                continue
            
            try:
                batch_embedding = generate_embeddings_batch(model, processor, batch_messages, batch=True)
                
                for i, embed_idx in enumerate(valid_indices):
                    row = batch_df.iloc[embed_idx]
                    fused_embeddings.append(batch_embedding[i].float().detach().cpu().numpy())
                    
                    name_str = str(row['name']).strip() if not pd.isna(row['name']) and str(row['name']).strip() else ""
                    desc_str = str(row['description']).strip() if not pd.isna(row['description']) and str(row['description']).strip() else ""
                    
                    if name_str and desc_str:
                        text_content = f"Name: {name_str}\nDescription: {desc_str}"
                    elif name_str:
                        text_content = f"Name: {name_str}"
                    else:
                        text_content = f"Description: {desc_str}"
                    
                    has_image = False
                    if 'id' in row:
                        possible_files = [f"{row['id']}.jpg", f"{row['id']}.png", f"{row['id']}.jpeg", f"{row['id']}.webp"]
                        for filename in possible_files:
                            if os.path.exists(os.path.join(image_dir, filename)):
                                has_image = True
                                break
                    
                    metadata = {
                        'id': str(row.get('id', f"fused_{batch_start + embed_idx}")),
                        'type': 'fused',
                        'name': row.get('name', ''),
                        'text': text_content,
                        'has_image': has_image
                    }
                    fused_metadata.append(metadata)
                
                logger.info(f"Processed batch {batch_idx+1}/{total_batches}, {len(batch_messages)} fused embeddings")
                
            except Exception as e:
                logger.error(f"Error processing batch {batch_idx+1}: {str(e)}")
        
        with open(f"{output_dir}/fused_embeddings.pkl", "wb") as f:
            pickle.dump(fused_embeddings, f)
        
        with open(f"{output_dir}/fused_metadata.json", "w", encoding="utf-8") as f:
            json.dump(fused_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Fused embedding generation completed, {len(fused_embeddings)} valid embeddings")
        return fused_embeddings, fused_metadata
    
    except Exception as e:
        logger.error(f"Error generating fused embeddings: {str(e)}")
        return None

def combine_all_embeddings(output_dir="embeddings"):
    logger.info("Starting to merge all modality embeddings")
    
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
        if os.path.exists(f"{output_dir}/video_embeddings.pkl"):
            with open(f"{output_dir}/video_embeddings.pkl", "rb") as f:
                video_embeddings = pickle.load(f)
            
            with open(f"{output_dir}/video_metadata.json", "r", encoding="utf-8") as f:
                video_metadata = json.load(f)
                
            all_embeddings.extend(video_embeddings)
            all_metadata.extend(video_metadata)
            logger.info(f"Loaded {len(video_embeddings)} video embeddings")
    except Exception as e:
        logger.error(f"Error loading video embeddings: {str(e)}")
    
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
        
        logger.info(f"Successfully merged and saved {len(all_embeddings)} embeddings")
    else:
        logger.warning("No embedding data found, cannot merge")
    
    return all_embeddings, all_metadata

def parse_args():
    parser = argparse.ArgumentParser(description="Generate multimodal embeddings")
    
    parser.add_argument("--model_path", type=str, default="./Letterboxd_enhanced_hybrid/edition1/models/round_1/merged_model/",
                        help="Model path")
    parser.add_argument("--gpu_id", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                        help="GPU device ID")
    
    parser.add_argument("--output_dir", type=str, default="./Letterboxd_enhanced_hybrid/edition1/data/embeddings/round_1/",
                        help="Embedding output directory")
    
    parser.add_argument("--generate_text", action="store_true",
                        help="Whether to generate text embeddings")
    parser.add_argument("--csv_file", type=str, default="./movies_cleaned_raw.csv",
                        help="CSV file path")
    parser.add_argument("--text_batch_size", type=int, default=4,
                        help="Text batch size")
    
    parser.add_argument("--generate_image", action="store_true",
                        help="Whether to generate image embeddings")
    parser.add_argument("--image_dir", type=str, default="./posters_cleaned",
                        help="Image directory path")
    parser.add_argument("--image_batch_size", type=int, default=8,
                        help="Image batch size")
    
    parser.add_argument("--generate_video", action="store_true",
                        help="Whether to generate video embeddings")
    parser.add_argument("--video_dir", type=str, default="./MovieChat/cut_videos/",
                        help="Video directory path")
    parser.add_argument("--video_batch_size", type=int, default=2,
                        help="Video batch size")
    
    parser.add_argument("--generate_fused", action="store_true",
                        help="Whether to generate fused embeddings (text + image)")
    parser.add_argument("--fused_batch_size", type=int, default=1,
                        help="Fused embedding batch size")
    
    parser.add_argument("--combine", action="store_true",
                        help="Whether to merge all embeddings")
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    
    logger.info("Starting embedding generation")
    
    output_dir = create_directories(args.output_dir)
    
    model, processor = load_model(args.model_path)
    
    if args.generate_fused:
        fused_result = generate_fused_embeddings(
            model, processor,
            csv_file=args.csv_file,
            image_dir=args.image_dir,
            batch_size=args.fused_batch_size,
            output_dir=output_dir
        )
        
    if args.generate_text:
        text_result = generate_text_embeddings(
            model, processor, 
            csv_file=args.csv_file, 
            batch_size=args.text_batch_size,
            output_dir=output_dir
        )
    
    if args.generate_image:
        image_result = generate_image_embeddings(
            model, processor, 
            image_dir=args.image_dir, 
            batch_size=args.image_batch_size,
            output_dir=output_dir
        )
    
    if args.generate_video:
        video_result = generate_video_embeddings(
            model, processor, 
            video_dir=args.video_dir, 
            batch_size=args.video_batch_size,
            output_dir=output_dir
        )
    

    
    if args.combine:
        combined_result = combine_all_embeddings(output_dir)
    
    logger.info("Embedding generation task completed")

if __name__ == "__main__":
    main() 