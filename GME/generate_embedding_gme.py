import torch
import os
os.environ["TOKENIZERS_PARALLELISM"] = "False"
import argparse
import pandas as pd
import numpy as np
from PIL import Image
from gme_inference import GmeQwen2VL
from tqdm import tqdm
import pickle
import logging
import json
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("embedding_generation_gme.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def load_base_model_and_processor(model_path, min_image_tokens=256, max_image_tokens=800):
    from transformers import AutoModelForVision2Seq, AutoProcessor
    import torch
    
    logger.info(f"开始加载基础模型，模型路径: {model_path}")
    
    base_model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="cuda:0",
    )

    base_model.eval()
    
    logger.info("基础模型加载完成")
    
    min_pixels = min_image_tokens * 28 * 28
    max_pixels = max_image_tokens * 28 * 28
    processor = AutoProcessor.from_pretrained(
        model_path, 
        min_pixels=min_pixels, 
        max_pixels=max_pixels,
        use_fast=True
    )
    processor.tokenizer.padding_side = 'right'
    
    logger.info("Processor加载完成")
    
    return base_model, processor

def create_gme_model(base_model, processor, max_length=300):
    logger.info("创建GME模型实例")
    gme_model = GmeQwen2VL(
        base_model=base_model,
        processor=processor,
        max_length=max_length
    )
    logger.info("GME模型创建完成")
    return gme_model

def load_model(model_path, max_length=1800):
    logger.info(f"开始加载完整GME模型，模型路径: {model_path}")
    
    base_model, processor = load_base_model_and_processor(model_path)
    gme_model = create_gme_model(base_model, processor, max_length=max_length)
    
    logger.info("完整GME模型加载完成")
    return gme_model

def create_directories(output_dir="embeddings"):
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"创建目录成功: {output_dir}, image, video")
    return output_dir

def generate_text_embeddings_with_name(model, csv_file="./movies_cleaned.csv", batch_size=8, output_dir="embeddings", instruction=None):
    logger.info(f"开始处理文本嵌入，数据源: {csv_file}，批处理大小: {batch_size}")
    try:
        df = pd.read_csv(csv_file)
        
        if 'description' not in df.columns:
            logger.error(f"CSV文件中没有找到'description'列")
            return None
        
        text_embeddings = []
        text_metadata = []
        
        total_rows = len(df)
        total_batches = (total_rows + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="文本嵌入批量生成"):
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
                logger.info(f"批次 {batch_idx+1}/{total_batches} 中没有有效文本，跳过")
                continue
            
            try:
                if instruction:
                    batch_embedding = model.get_text_embeddings(
                        texts=batch_texts,
                        instruction=instruction,
                        batch_size=len(batch_texts),
                        show_progress_bar=False
                    )
                else:
                    batch_embedding = model.get_text_embeddings(
                        texts=batch_texts,
                        batch_size=len(batch_texts),
                        show_progress_bar=False
                    )
                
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
                
                logger.info(f"已处理批次 {batch_idx+1}/{total_batches}，共 {len(batch_texts)} 个有效文本")
                
            except Exception as e:
                logger.error(f"处理批次 {batch_idx+1} 时出错: {str(e)}")
        
        with open(f"{output_dir}/text_embeddings_name.pkl", "wb") as f:
            pickle.dump(text_embeddings, f)
        
        with open(f"{output_dir}/text_metadata_name.json", "w", encoding="utf-8") as f:
            json.dump(text_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"文本嵌入生成完成，共 {len(text_embeddings)} 个有效嵌入")
        return text_embeddings, text_metadata
    
    except Exception as e:
        logger.error(f"生成文本嵌入时发生错误: {str(e)}")
        return None

def generate_text_embeddings(model, csv_file="./movies_cleaned.csv", batch_size=8, output_dir="embeddings", instruction=None):
    logger.info(f"开始处理文本嵌入，数据源: {csv_file}，批处理大小: {batch_size}")
    try:
        df = pd.read_csv(csv_file)
        
        if 'description' not in df.columns:
            logger.error(f"CSV文件中没有找到'description'列")
            return None
        
        text_embeddings = []
        text_metadata = []
        
        total_rows = len(df)
        total_batches = (total_rows + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="文本嵌入批量生成"):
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
                logger.info(f"批次 {batch_idx+1}/{total_batches} 中没有有效文本，跳过")
                continue
            
            try:
                if instruction:
                    batch_embedding = model.get_text_embeddings(
                        texts=batch_texts,
                        instruction=instruction,
                        batch_size=len(batch_texts),
                        show_progress_bar=False
                    )
                else:
                    batch_embedding = model.get_text_embeddings(
                        texts=batch_texts,
                        batch_size=len(batch_texts),
                        show_progress_bar=False
                    )
                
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
                
                logger.info(f"已处理批次 {batch_idx+1}/{total_batches}，共 {len(batch_texts)} 个有效文本")
                
            except Exception as e:
                logger.error(f"处理批次 {batch_idx+1} 时出错: {str(e)}")
        
        with open(f"{output_dir}/text_embeddings.pkl", "wb") as f:
            pickle.dump(text_embeddings, f)
        
        with open(f"{output_dir}/text_metadata.json", "w", encoding="utf-8") as f:
            json.dump(text_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"文本嵌入生成完成，共 {len(text_embeddings)} 个有效嵌入")
        return text_embeddings, text_metadata
    
    except Exception as e:
        logger.error(f"生成文本嵌入时发生错误: {str(e)}")
        return None

def generate_image_embeddings(model, image_dir="./posters_cleaned", batch_size=4, output_dir="embeddings", instruction=None, is_query=True):
    logger.info(f"开始处理图片嵌入，数据源目录: {image_dir}，批处理大小: {batch_size}")
    try:
        os.makedirs(image_dir, exist_ok=True)
        
        image_files = [f for f in os.listdir(image_dir) 
                      if os.path.isfile(os.path.join(image_dir, f)) and 
                      f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
        
        if not image_files:
            logger.warning(f"在目录 {image_dir} 中没有找到图片文件")
            return None
        
        image_embeddings = []
        image_metadata = []
        
        total_images = len(image_files)
        total_batches = (total_images + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="图片嵌入批量生成"):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, total_images)
            batch_files = image_files[batch_start:batch_end]
            
            try:
                batch_images = []
                for img_file in batch_files:
                    img_path = os.path.join(image_dir, img_file)
                    try:
                        img = Image.open(img_path).convert('RGB')
                        batch_images.append(img)
                    except Exception as e:
                        logger.warning(f"无法打开图片 {img_path}: {str(e)}")
                        continue
                
                if not batch_images:
                    logger.warning(f"批次 {batch_idx+1}/{total_batches} 中没有有效图片")
                    continue
                
                if instruction:
                    batch_embedding = model.get_image_embeddings(
                        images=batch_images,
                        instruction=instruction,
                        is_query=is_query,
                        batch_size=len(batch_images),
                        show_progress_bar=False
                    )
                else:
                    batch_embedding = model.get_image_embeddings(
                        images=batch_images,
                        is_query=is_query,
                        batch_size=len(batch_images),
                        show_progress_bar=False
                    )
                
                for i, img_file in enumerate(batch_files[:len(batch_images)]):
                    image_path = os.path.join(image_dir, img_file)
                    image_embeddings.append(batch_embedding[i].float().detach().cpu().numpy())
                    metadata = {
                        'id': f"image_{batch_start + i}",
                        'type': 'image',
                        'filename': img_file,
                        'path': image_path
                    }
                    image_metadata.append(metadata)
                
                logger.info(f"已处理批次 {batch_idx+1}/{total_batches}，共 {len(batch_images)} 张图片")
                
            except Exception as e:
                logger.error(f"处理批次 {batch_idx+1} 时出错: {str(e)}")
        
        with open(f"{output_dir}/image_embeddings.pkl", "wb") as f:
            pickle.dump(image_embeddings, f)
        
        with open(f"{output_dir}/image_metadata.json", "w", encoding="utf-8") as f:
            json.dump(image_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"图片嵌入生成完成，共 {len(image_embeddings)} 个有效嵌入")
        return image_embeddings, image_metadata
    
    except Exception as e:
        logger.error(f"生成图片嵌入时发生错误: {str(e)}")
        return None

def generate_fused_embeddings(model, csv_file="./movies_cleaned.csv", image_dir="./posters_cleaned", 
                            batch_size=4, output_dir="embeddings", instruction=None, is_query=True):
    logger.info(f"开始处理融合嵌入，文本源: {csv_file}，图片源: {image_dir}，批处理大小: {batch_size}")
    try:
        df = pd.read_csv(csv_file)
        
        if 'description' not in df.columns:
            logger.error(f"CSV文件中没有找到'description'列")
            return None
        
        fused_embeddings = []
        fused_metadata = []
        
        total_rows = len(df)
        total_batches = (total_rows + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="融合嵌入批量生成"):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, total_rows)
            batch_df = df.iloc[batch_start:batch_end]
            
            batch_texts = []
            batch_images = []
            valid_indices = []
            
            for i, (_, row) in enumerate(batch_df.iterrows()):
                text = row['description']
                if pd.isna(text) or text.strip() == "":
                    continue
                
                image = None
                if 'id' in row:
                    possible_files = [f"{row['id']}.jpg", f"{row['id']}.png", f"{row['id']}.jpeg"]
                    for filename in possible_files:
                        img_path = os.path.join(image_dir, filename)
                        if os.path.exists(img_path):
                            try:
                                image = Image.open(img_path).convert('RGB')
                                break
                            except Exception as e:
                                logger.warning(f"无法打开图片 {img_path}: {str(e)}")
                                continue
                
                batch_texts.append(text)
                batch_images.append(image)
                valid_indices.append(i)
            
            if not batch_texts:
                logger.info(f"批次 {batch_idx+1}/{total_batches} 中没有有效数据，跳过")
                continue
            
            try:
                if instruction:
                    batch_embedding = model.get_fused_embeddings(
                        texts=batch_texts,
                        images=batch_images,
                        instruction=instruction,
                        is_query=is_query,
                        batch_size=len(batch_texts),
                        show_progress_bar=False
                    )
                else:
                    batch_embedding = model.get_fused_embeddings(
                        texts=batch_texts,
                        images=batch_images,
                        is_query=is_query,
                        batch_size=len(batch_texts),
                        show_progress_bar=False
                    )
                
                for i, embed_idx in enumerate(valid_indices):
                    row = batch_df.iloc[embed_idx]
                    fused_embeddings.append(batch_embedding[i].float().detach().cpu().numpy())
                    metadata = {
                        'id': str(row.get('id', f"fused_{batch_start + embed_idx}")),
                        'type': 'fused',
                        'name': row.get('name', ''),
                        'text': batch_texts[i],
                        'has_image': batch_images[i] is not None
                    }
                    fused_metadata.append(metadata)
                
                logger.info(f"已处理批次 {batch_idx+1}/{total_batches}，共 {len(batch_texts)} 个融合嵌入")
                
            except Exception as e:
                logger.error(f"处理批次 {batch_idx+1} 时出错: {str(e)}")
        
        with open(f"{output_dir}/fused_embeddings.pkl", "wb") as f:
            pickle.dump(fused_embeddings, f)
        
        with open(f"{output_dir}/fused_metadata.json", "w", encoding="utf-8") as f:
            json.dump(fused_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"融合嵌入生成完成，共 {len(fused_embeddings)} 个有效嵌入")
        return fused_embeddings, fused_metadata
    
    except Exception as e:
        logger.error(f"生成融合嵌入时发生错误: {str(e)}")
        return None

def combine_all_embeddings(output_dir="embeddings"):
    logger.info("开始合并所有模态的嵌入")
    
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
            logger.info(f"加载了 {len(text_embeddings)} 个文本嵌入")
    except Exception as e:
        logger.error(f"加载文本嵌入时出错: {str(e)}")
    
    try:
        if os.path.exists(f"{output_dir}/image_embeddings.pkl"):
            with open(f"{output_dir}/image_embeddings.pkl", "rb") as f:
                image_embeddings = pickle.load(f)
            
            with open(f"{output_dir}/image_metadata.json", "r", encoding="utf-8") as f:
                image_metadata = json.load(f)
                
            all_embeddings.extend(image_embeddings)
            all_metadata.extend(image_metadata)
            logger.info(f"加载了 {len(image_embeddings)} 个图片嵌入")
    except Exception as e:
        logger.error(f"加载图片嵌入时出错: {str(e)}")
    
    try:
        if os.path.exists(f"{output_dir}/fused_embeddings.pkl"):
            with open(f"{output_dir}/fused_embeddings.pkl", "rb") as f:
                fused_embeddings = pickle.load(f)
            
            with open(f"{output_dir}/fused_metadata.json", "r", encoding="utf-8") as f:
                fused_metadata = json.load(f)
                
            all_embeddings.extend(fused_embeddings)
            all_metadata.extend(fused_metadata)
            logger.info(f"加载了 {len(fused_embeddings)} 个融合嵌入")
    except Exception as e:
        logger.error(f"加载融合嵌入时出错: {str(e)}")
    
    if all_embeddings:
        with open(f"{output_dir}/all_embeddings.pkl", "wb") as f:
            pickle.dump(all_embeddings, f)
        
        with open(f"{output_dir}/all_metadata.json", "w", encoding="utf-8") as f:
            json.dump(all_metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"成功合并并保存了 {len(all_embeddings)} 个嵌入")
    else:
        logger.warning("没有找到任何嵌入数据，无法合并")
    
    return all_embeddings, all_metadata

def parse_args():
    parser = argparse.ArgumentParser(description="使用GME模型生成多模态嵌入向量")
    
    parser.add_argument("--model_path", type=str, default="./Letterboxd_Enhanced_train/models/round_2/merged_model/",
                        help="GME模型路径或模型名称")
    parser.add_argument("--gpu_id", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                        help="GPU设备ID")
    
    parser.add_argument("--output_dir", type=str, default="./Letterboxd_Enhanced_train/data/embeddings/round_2/",
                        help="嵌入向量输出目录")
    
    parser.add_argument("--generate_text", action="store_true",
                        help="是否生成文本嵌入")
    parser.add_argument("--csv_file", type=str, default="../movies_cleaned.csv",
                        help="CSV文件路径")
    parser.add_argument("--text_batch_size", type=int, default=16,
                        help="文本批处理大小")
    parser.add_argument("--text_instruction", type=str, default=None,
                        help="文本嵌入指令")
    
    parser.add_argument("--generate_image", action="store_true",
                        help="是否生成图片嵌入")
    parser.add_argument("--image_dir", type=str, default="../posters_cleaned",
                        help="图片目录路径")
    parser.add_argument("--image_batch_size", type=int, default=8,
                        help="图片批处理大小")
    parser.add_argument("--image_instruction", type=str, default=None,
                        help="图片嵌入指令")
    parser.add_argument("--image_is_query", action="store_true",
                        help="图片是否为查询模式")
    
    parser.add_argument("--generate_fused", action="store_true",
                        help="是否生成融合嵌入")
    parser.add_argument("--fused_batch_size", type=int, default=4,
                        help="融合嵌入批处理大小")
    parser.add_argument("--fused_instruction", type=str, default=None,
                        help="融合嵌入指令")
    parser.add_argument("--fused_is_query", action="store_true",
                        help="融合嵌入是否为查询模式")
    
    parser.add_argument("--combine", action="store_true", default=True,
                        help="是否合并所有嵌入")
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    import os
    
    logger.info("开始使用GME模型生成嵌入向量")
    
    output_dir = create_directories(args.output_dir)
    
    model = load_model(args.model_path)
    
    if args.generate_text:
        text_result = generate_text_embeddings(
            model,
            csv_file=args.csv_file, 
            batch_size=args.text_batch_size,
            output_dir=output_dir,
            instruction=args.text_instruction
        )
    
    if args.generate_image:
        image_result = generate_image_embeddings(
            model,
            image_dir=args.image_dir, 
            batch_size=args.image_batch_size,
            output_dir=output_dir,
            instruction=args.image_instruction,
            is_query=args.image_is_query
        )
    
    if args.generate_fused:
        fused_result = generate_fused_embeddings(
            model,
            csv_file=args.csv_file,
            image_dir=args.image_dir,
            batch_size=args.fused_batch_size,
            output_dir=output_dir,
            instruction=args.fused_instruction,
            is_query=args.fused_is_query
        )
    
    if args.combine:
        combined_result = combine_all_embeddings(output_dir)
    
    logger.info("GME嵌入生成任务已完成")

if __name__ == "__main__":
    main() 