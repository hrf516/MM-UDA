from transformers.utils import is_flash_attn_2_available

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import argparse
import torch
import multiprocessing
multiprocessing.set_start_method('spawn', force=True)

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from peft import PeftModel

from data.data_interface import DInterface
from model.model_interface import ModelInterface
from generate_embedding import generate_text_embeddings, generate_image_embeddings, generate_text_embeddings_with_name, generate_fused_embeddings
from data_preparation import UnsupervisedDataPreparation
from data_preparation_enhance import ModelComparisonDataPreparation
from utils import extract_samples_by_query_idx, extract_and_merge_low_loss_data

import logging
import json
import gc
from pathlib import Path
import subprocess
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("training_pipeline.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def load_model(model_path):
    logger.info(f"Starting to load model, model path: {model_path}")
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_path,
        attn_implementation="flash_attention_2" if is_flash_attn_2_available() else "sdpa",
        device_map="cuda:0",
        torch_dtype=torch.bfloat16
    ).eval().to('cuda:0')
    logger.info("Model loading completed")
    return model, processor

class QwenAudioWarningFilter(logging.Filter):
    def filter(self, record):
        return not (record.levelno == logging.WARNING and 
                   "System prompt modified, audio output may not work" in record.getMessage())

logging.getLogger('root').addFilter(QwenAudioWarningFilter())

def parse_args():
    parser = argparse.ArgumentParser(description="Multimodal contrastive learning complete training pipeline")
    
    base_output_dir = "./Steam_train"
    enhanced_output_dir = "./Steam_Enhanced_train"
    
    parser.add_argument("--model_path", type=str, default="./models/Qwen2.5-OmniEmbed-v0.1",
                        help="Pretrained model path")
    parser.add_argument("--lora_path", type=str, default=None,
                        help="LoRA finetuning weights path (optional)")
    parser.add_argument("--train_data", type=str, default="./finetune_data/Steam/training_pairs_limited.json",
                        help="Training data path")
    parser.add_argument("--val_data", type=str, default=None,
                        help="Validation data path (optional)")
    parser.add_argument("--test_data", type=str, default=None,
                        help="Test data path (optional)")
    parser.add_argument("--output_dir", type=str, default=os.path.join(base_output_dir, "models"),
                        help="Model output directory")
    parser.add_argument("--dataset", type=str, default="tandi_data",
                        help="Dataset module name")
    
    parser.add_argument("--stage1_base_dir", type=str, default=base_output_dir,
                        help="Stage 1 training base directory")
    parser.add_argument("--base_data_path", type=str, default="./embeddings/Steam",
                        help="Base embedding vector directory path, used for first round training data generation")
    parser.add_argument("--embedding_dir", type=str, default=os.path.join(base_output_dir, "data/embeddings"),
                        help="Generated embedding vector storage directory")
    parser.add_argument("--train_data_dir", type=str, default=os.path.join(base_output_dir, "data/training"),
                        help="Generated training data storage directory")
    
    parser.add_argument("--stage2_base_dir", type=str, default=enhanced_output_dir,
                        help="Stage 2 training base directory")
    parser.add_argument("--main_base_path", type=str, default=base_output_dir,
                        help="Stage 1 trained model base path (for stage 2)")
    
    parser.add_argument("--image_dir", type=str, default="./Steam/cleaned_images_resized",
                        help="Image directory")
    parser.add_argument("--csv_file", type=str, default="./Steam/cleaned_games_data/detailed_description.csv",
                        help="Text data CSV file")
    
    parser.add_argument("--lora_rank", type=int, default=8,
                        help="Rank of LoRA matrix")
    parser.add_argument("--lora_alpha", type=float, default=32,
                        help="LoRA scaling parameter")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                        help="LoRA dropout probability")
    parser.add_argument("--lora_target_modules", type=str, default="q_proj,k_proj,v_proj,o_proj,embed_tokens",
                        help="LoRA target modules, comma separated")
    parser.add_argument("--save_merged_model", action=argparse.BooleanOptionalAction, default=False,
                        help="Whether to save merged complete model at end of training")
    
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size")
    parser.add_argument("--max_epochs", type=int, default=5,
                        help="Maximum training epochs")
    parser.add_argument("--learning_rate", type=float, default=2e-5,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--temperature", type=float, default=0.07,
                        help="InfoNCE temperature coefficient")
    parser.add_argument("--optimizer_type", type=str, default="adamw", choices=["adam", "adamw"],
                        help="Optimizer type")
    parser.add_argument("--scheduler_type", type=str, default="cosine", choices=["cosine", "plateau"],
                        help="Learning rate scheduler type")
    parser.add_argument("--warmup_steps", type=int, default=50,
                        help="Warmup steps")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="Number of data loader worker threads")
    parser.add_argument("--gradient_clip_val", type=float, default=2.0,
                        help="Gradient clipping value")
    
    parser.add_argument("--accelerator", type=str, default="gpu",
                        help="Accelerator type: auto, cpu, gpu, tpu")
    parser.add_argument("--devices", type=int, default=1,
                        help="Number of devices to use")
    parser.add_argument("--precision", type=str, default="bf16-mixed",
                        help="Precision: 32, 16, bf16, bf16-mixed")
    
    
    parser.add_argument("--stage1_num_rounds", type=int, default=3,
                        help="Number of stage 1 training rounds")
    parser.add_argument("--stage2_num_rounds", type=int, default=2,
                        help="Number of stage 2 training rounds")
    
    parser.add_argument("--text_batch_size", type=int, default=2,
                        help="Text embedding generation batch size")
    parser.add_argument("--image_batch_size", type=int, default=4,
                        help="Image embedding generation batch size")
    parser.add_argument("--fused_batch_size", type=int, default=1,
                        help="Fused embedding generation batch size")
    
    parser.add_argument("--batch_size_data", type=int, default=50000,
                        help="Number of queries to process per batch during data generation")
    parser.add_argument("--text_query_ratio", type=float, default=0.5,
                        help="Ratio of text queries")
    parser.add_argument("--selection_count", type=int, default=2000,
                        help="Number of data samples to select per batch")
    parser.add_argument("--num_batches", type=int, default=1,
                        help="Number of batches to process")
    parser.add_argument("--w_base", type=float, default=0.5,
                        help="Base reward weight")
    parser.add_argument("--w_sim", type=float, default=0.5,
                        help="Similarity weight")
    
    return parser.parse_args()

def load_model_and_processor(args):
    print(f"Loading processor from: {args.model_path}")
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True
    )
    
    print(f"Loading base model from: {args.model_path}")
    base_model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model_path,
        attn_implementation="flash_attention_2" if is_flash_attn_2_available() else "sdpa",
        device_map="cuda:0",
        torch_dtype=torch.bfloat16
    ).to('cuda:0')
    
    if args.lora_path is not None:
        from peft import PeftModel
        print(f"Loading LoRA weights from: {args.lora_path}")
        model = PeftModel.from_pretrained(base_model, args.lora_path, is_trainable=True)
    else:
        from peft import LoraConfig, get_peft_model
        
        target_modules = args.lora_target_modules.split(',')
        
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        model = get_peft_model(base_model, lora_config)
        print("Applying LoRA configuration for parameter-efficient fine-tuning")
        model.print_trainable_parameters()
        
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    
    print("Model loading completed")
    return model, processor

def setup_callbacks(args, save_merged=False):
    lr_monitor = LearningRateMonitor(logging_interval="step")
    
    class SaveFinalModelCallback(pl.Callback):
        def on_train_end(self, trainer, pl_module):
            final_ckpt_path = os.path.join(args.output_dir, "checkpoints", "final_model.ckpt")
            os.makedirs(os.path.dirname(final_ckpt_path), exist_ok=True)
            trainer.save_checkpoint(final_ckpt_path)
            print(f"Final model checkpoint saved to: {final_ckpt_path}")
            
            if hasattr(pl_module.model, "save_pretrained"):
                lora_save_path = os.path.join(args.output_dir, "lora_weights")
                os.makedirs(lora_save_path, exist_ok=True)
                pl_module.model.save_pretrained(lora_save_path)
                print(f"LoRA weights saved to: {lora_save_path}")
                
                if hasattr(pl_module, 'processor') and pl_module.processor is not None:
                    pl_module.processor.save_pretrained(lora_save_path)
                
                if save_merged or (hasattr(args, 'save_merged_model') and args.save_merged_model):
                    from peft import PeftModel
                    if isinstance(pl_module.model, PeftModel):
                        merged_save_path = os.path.join(args.output_dir, "merged_model")
                        os.makedirs(merged_save_path, exist_ok=True)
                        print("Merging model...")
                        
                        try:
                            # Export a CPU copy; later rounds still need the active LoRA modules.
                            from copy import deepcopy
                            active_model = pl_module.model
                            original_device = next(active_model.parameters()).device
                            try:
                                active_model.to("cpu")
                                merged_model = deepcopy(active_model).merge_and_unload()
                            finally:
                                active_model.to(original_device)
                            merged_model.save_pretrained(merged_save_path)
                            del merged_model
                            
                            if hasattr(pl_module, 'processor') and pl_module.processor is not None:
                                pl_module.processor.save_pretrained(merged_save_path)
                                
                            print(f"Merged complete model saved to: {merged_save_path}")
                        except Exception as e:
                            print(f"Error occurred while merging model: {str(e)}")
    
    return [lr_monitor, SaveFinalModelCallback()]

def train(args, model=None, processor=None, round_num=1):
    if model is None or processor is None:
        model, processor = load_model_and_processor(args)
    
    data_interface = DInterface(
        dataset=args.dataset,
        model_path=args.model_path,
        lora_path=args.lora_path if hasattr(args, 'lora_path') else None,
        train_data_path=args.train_data,
        val_data_path=None,
        test_data_path=None,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        is_lm_task=True,
        model=model,
        processor=processor
    )
    
    model_interface = ModelInterface(
        model=model,
        processor=processor,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        temperature=args.temperature,
        optimizer_type=args.optimizer_type,
        scheduler_type=args.scheduler_type,
        warmup_steps=args.warmup_steps,
        max_epochs=args.max_epochs,
        round_num=round_num
    )
    
    callbacks = setup_callbacks(args, save_merged=getattr(args, 'save_merged_model', False))
    tb_logger = TensorBoardLogger(save_dir=os.path.join(args.output_dir, "logs"))
    
    trainer_kwargs = {
        "accelerator": args.accelerator,
        "devices": 1,
        "precision": args.precision,
        "max_epochs": args.max_epochs,
        "callbacks": callbacks,
        "logger": tb_logger,
        "gradient_clip_val": args.gradient_clip_val,
        "log_every_n_steps": 10,
        "enable_checkpointing": False,
        "enable_progress_bar": True,
        "enable_model_summary": True,
        "check_val_every_n_epoch": None,
        "limit_val_batches": 0,
    }
    
    logger.info("Note: Validation step disabled, will only save final model at training end")
    
    trainer = pl.Trainer(
        num_sanity_val_steps=0,
        accumulate_grad_batches=16,
        **trainer_kwargs
    )
    
    logger.info("Starting training...")
    model_interface.train()
    trainer.fit(model_interface, datamodule=data_interface, ckpt_path=args.ckpt_path if hasattr(args, 'ckpt_path') else None)
    
    return

def test(args):
    model, processor = load_model_and_processor(args)
    
    data_interface = DInterface(
        dataset=args.dataset,
        model_path=args.model_path,
        lora_path=args.lora_path,
        test_data_path=args.test_data,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        is_lm_task=True,
        model=model,
        processor=processor
    )
    
    if not args.ckpt_path:
        default_ckpt_path = os.path.join(args.output_dir, "checkpoints", "final_model.ckpt")
        if os.path.exists(default_ckpt_path):
            args.ckpt_path = default_ckpt_path
            print(f"Using default final model path: {default_ckpt_path}")
        else:
            print("Error: No checkpoint path provided and default final model path not found")
            return
    
    import re
    round_num = 1
    try:
        match = re.search(r'round_(\d+)', args.ckpt_path)
        if match:
            round_num = int(match.group(1))
            print(f"Round extracted from checkpoint path: {round_num}")
    except:
        print(f"Unable to extract round information from checkpoint path, using default: {round_num}")
    
    print(f"Loading model from checkpoint: {args.ckpt_path}")
    model_interface = ModelInterface.load_from_checkpoint(
        args.ckpt_path,
        model=model,
        processor=processor,
        round_num=round_num
    )
    
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        num_sanity_val_steps=0
    )
    
    print("Starting testing...")
    results = trainer.test(model_interface, datamodule=data_interface)
    print(f"Test results: {results}")
    
    return results


def generate_embeddings_for_round(model, processor, args, round_num, embedding_base_dir=None):
    logger.info(f"Starting to generate embeddings for round {round_num}...")
    
    if embedding_base_dir is None:
        embedding_base_dir = args.embedding_dir
    embedding_dir = os.path.join(embedding_base_dir, f"round_{round_num}")
    os.makedirs(embedding_dir, exist_ok=True)
    
    original_gpu_setting = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    
    if "," in original_gpu_setting:
        gpu_ids = original_gpu_setting.split(",")
        text_gpu = gpu_ids[0].strip()
        image_gpu = gpu_ids[1].strip()
        
        generate_script_path = Path(__file__).parent / "generate_embedding.py"
        
        if hasattr(args, 'current_model_path'):
            model_path_arg = args.current_model_path
        else:
            model_path_arg = args.model_path
            
        image_process = subprocess.Popen([
            sys.executable,
            str(generate_script_path),
            "--output_dir", embedding_dir,
            "--generate_image",
            "--image_dir", args.image_dir,
            "--image_batch_size", str(args.image_batch_size if hasattr(args, 'image_batch_size') else 4),
            "--model_path", model_path_arg,
            "--gpu_id", image_gpu,
        ])
        
        logger.info(f"Started subprocess on GPU {image_gpu} to generate image embeddings")
        
        os.environ["CUDA_VISIBLE_DEVICES"] = text_gpu
        logger.info(f"Generating text embeddings on GPU {text_gpu}")
        
        text_embeddings, text_metadata = generate_text_embeddings(
            model, 
            processor, 
            csv_file=args.csv_file,
            batch_size=args.text_batch_size if hasattr(args, 'text_batch_size') else 1,
            output_dir=embedding_dir
        )
        
        logger.info("Generating text embeddings with name...")
        text_name_embeddings, text_name_metadata = generate_text_embeddings_with_name(
            model,
            processor,
            csv_file=args.csv_file,
            batch_size=args.text_batch_size if hasattr(args, 'text_batch_size') else 1,
            output_dir=embedding_dir
        )
        
        logger.info("Waiting for image embedding generation to complete...")
        image_process.wait()
        logger.info("Image embedding generation completed")
        
        logger.info("Generating fused embeddings...")
        fused_embeddings, fused_metadata = generate_fused_embeddings(
            model,
            processor,
            csv_file=args.csv_file,
            image_dir=args.image_dir,
            batch_size=args.fused_batch_size if hasattr(args, 'fused_batch_size') else 1,
            output_dir=embedding_dir
        )
    else:
        text_embeddings, text_metadata = generate_text_embeddings(
            model, 
            processor, 
            csv_file=args.csv_file,
            batch_size=args.text_batch_size if hasattr(args, 'text_batch_size') else 2,
            output_dir=embedding_dir
        )
        
        logger.info("Generating text embeddings with name...")
        text_name_embeddings, text_name_metadata = generate_text_embeddings_with_name(
            model,
            processor,
            csv_file=args.csv_file,
            batch_size=args.text_batch_size if hasattr(args, 'text_batch_size') else 2,
            output_dir=embedding_dir
        )
        
        image_embeddings, image_metadata = generate_image_embeddings(
            model,
            processor,
            image_dir=args.image_dir,
            batch_size=args.image_batch_size if hasattr(args, 'image_batch_size') else 4,
            output_dir=embedding_dir
        )
        
        logger.info("Generating fused embeddings...")
        fused_embeddings, fused_metadata = generate_fused_embeddings(
            model,
            processor,
            csv_file=args.csv_file,
            image_dir=args.image_dir,
            batch_size=args.fused_batch_size if hasattr(args, 'fused_batch_size') else 1,
            output_dir=embedding_dir
        )
    
    os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting
    
    logger.info(f"Round {round_num} embedding generation completed")
    return embedding_dir



def prepare_training_data_stage1(model, processor, args, embedding_dir, round_num):
    logger.info(f"[Stage 1] Starting to prepare training data for round {round_num}...")
    
    output_file = os.path.join(args.train_data_dir, f"round_{round_num}", "training_pairs.json")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    max_threshold_adjustments = 1 if round_num >= 3 else 1
    
    data_prep = UnsupervisedDataPreparation(
        embeddings_dir=embedding_dir,
        pos_similarity_threshold=0.88,
        neg_similarity_threshold=0.7,
        neg_similarity_threshold_lower=0.63,
        target_data_count=1500,
        initial_query_batch=5000,
        output_file=output_file,
        max_threshold_adjustments=max_threshold_adjustments
    )
    
    training_pairs = data_prep.run_pipeline()
    
    logger.info(f"[Stage 1] Round {round_num} training data preparation completed")
    
    return output_file


def round_train(args, initial_model=None, initial_processor=None):
    logger.info(f"[Stage 1] Starting round training, total rounds: {args.stage1_num_rounds}")
    
    base_dir = args.stage1_base_dir
    os.makedirs(base_dir, exist_ok=True)
    
    models_dir = os.path.join(base_dir, "models")
    data_dir = os.path.join(base_dir, "data")
    embeddings_dir = os.path.join(data_dir, "embeddings")
    training_dir = os.path.join(data_dir, "training")
    processed_dir = os.path.join(data_dir, "processed")
    high_low_dir = os.path.join(processed_dir, "high_low_split")
    stats_dir = os.path.join(processed_dir, "stats")
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(embeddings_dir, exist_ok=True)
    os.makedirs(training_dir, exist_ok=True)
    os.makedirs(high_low_dir, exist_ok=True)
    os.makedirs(stats_dir, exist_ok=True)
    
    original_gpu_setting = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    logger.info(f"original_gpu_setting: {original_gpu_setting}")
    
    if "," in original_gpu_setting:
        gpu_ids = original_gpu_setting.split(",")
        if len(gpu_ids) >= 2:
            logger.info(f"Multi-GPU mode: Detected {len(gpu_ids)} GPUs: {original_gpu_setting}")
    else:
        logger.info(f"Single GPU mode: Using GPU {original_gpu_setting}")

    base_embedding_dir = args.base_data_path
    if not os.path.exists(base_embedding_dir):
        logger.error(f"Error: Base embedding directory not found: {base_embedding_dir}")
        return None, None, None
    
    low_loss_data_history = []
    current_model = initial_model
    current_processor = initial_processor
    
    for round_num in range(1, args.stage1_num_rounds + 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"[Stage 1] Starting round {round_num} training")
        logger.info(f"{'='*60}\n")
        
        round_models_dir = os.path.join(models_dir, f"round_{round_num}")
        round_embeddings_dir = os.path.join(embeddings_dir, f"round_{round_num}")
        round_training_dir = os.path.join(training_dir, f"round_{round_num}")
        round_high_low_dir = os.path.join(high_low_dir, f"round_{round_num}")
        round_stats_dir = os.path.join(stats_dir, f"round_{round_num}")
        
        os.makedirs(round_models_dir, exist_ok=True)
        os.makedirs(round_embeddings_dir, exist_ok=True)
        os.makedirs(round_training_dir, exist_ok=True)
        os.makedirs(round_high_low_dir, exist_ok=True)
        os.makedirs(round_stats_dir, exist_ok=True)
        
        if round_num == 1:
            logger.info(f"First round: Generating training data based on base embeddings...")
            round_args = argparse.Namespace(**vars(args))
            round_args.train_data_dir = training_dir
            train_data_path = prepare_training_data_stage1(None, None, round_args, base_embedding_dir, round_num)
        else:
            logger.info(f"Generating training data based on previous round (round_{round_num-1}) embeddings...")
            prev_embedding_dir = os.path.join(embeddings_dir, f"round_{round_num-1}")
            if not os.path.exists(prev_embedding_dir):
                logger.error(f"Error: Previous round embedding directory not found: {prev_embedding_dir}")
                return None, None, None
            
            round_args = argparse.Namespace(**vars(args))
            round_args.train_data_dir = training_dir
            new_train_data_path = prepare_training_data_stage1(None, None, round_args, prev_embedding_dir, round_num)
            
            if low_loss_data_history:
                with open(new_train_data_path, 'r', encoding='utf-8') as f:
                    new_train_data = json.load(f)
                
                merged_data_path = os.path.join(round_training_dir, "merged_training_pairs.json")
                
                prev_round_num = round_num - 1
                prev_round_training_dir = os.path.join(training_dir, f"round_{prev_round_num}")
                prev_merged_data_path = os.path.join(prev_round_training_dir, "merged_training_pairs.json")
                
                if not os.path.exists(prev_merged_data_path):
                    if prev_round_num == 1:
                        prev_merged_data_path = os.path.join(prev_round_training_dir, "training_pairs.json")
                    else:
                        prev_train_data_path = os.path.join(prev_round_training_dir, "training_pairs.json")
                        if os.path.exists(prev_train_data_path):
                            prev_merged_data_path = prev_train_data_path

                if os.path.exists(prev_merged_data_path):
                    with open(prev_merged_data_path, 'r', encoding='utf-8') as f:
                        prev_train_data = json.load(f)
                    
                    low_loss_samples = extract_samples_by_query_idx(prev_train_data, low_loss_data_history)
                    merged_data = new_train_data + low_loss_samples
                    
                    with open(merged_data_path, 'w', encoding='utf-8') as f:
                        json.dump(merged_data, f, ensure_ascii=False, indent=2)
                    
                    logger.info(f"Merge completed: New data {len(new_train_data)} items + low loss samples {len(low_loss_samples)} items")
                    train_data_path = merged_data_path
                else:
                    train_data_path = new_train_data_path
            else:
                train_data_path = new_train_data_path
        
        round_args = argparse.Namespace(**vars(args))
        round_args.output_dir = round_models_dir
        round_args.train_data = train_data_path
        round_args.max_epochs = args.max_epochs
        round_args.lora_path = None 

        if "," in original_gpu_setting:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0].strip()
        
        if current_model is None or current_processor is None:
            logger.info(f"Loading model for training...")
            current_model, current_processor = load_model_and_processor(round_args)
        else:
            logger.info(f"Reusing model from previous round training...")
        
        os.environ["GMM_HIGH_LOW_DIR"] = round_high_low_dir
        os.environ["GMM_STATS_DIR"] = round_stats_dir
        
        os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting

        train(round_args, model=current_model, processor=current_processor, round_num=round_num)
        
        logger.info(f"[Stage 1] Round {round_num} training completed")
        
        logger.info(f"Round {round_num}: Training completed, starting to generate embeddings for current round model...")
        
        embedding_args = argparse.Namespace(**vars(args))
        embedding_args.embedding_dir = embeddings_dir
        
        if "," in original_gpu_setting:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0].strip()
        
        os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting
        
        current_model.eval()
        embedding_dir_result = generate_embeddings_for_round(current_model, current_processor, embedding_args, round_num, embeddings_dir)
        
        low_loss_idx_file = os.path.join(round_high_low_dir, "low_loss_query_idxs.json")
        if os.path.exists(low_loss_idx_file):
            with open(low_loss_idx_file, 'r', encoding='utf-8') as f:
                low_loss_query_idxs = json.load(f)
            low_loss_data_history = low_loss_query_idxs
            logger.info(f"Loaded low-loss sample query_idx for round {round_num}: {len(low_loss_data_history)} samples")
    
    logger.info("[Stage 1] All rounds of training completed")
    return base_dir, current_model, current_processor



def prepare_comparison_training_data(args, round_num, base_model_path, finetuned_model_path, finetuned_lora_path=None):
    logger.info(f"[Stage 2] Starting comparative training data preparation for round {round_num}...")
    
    stage2_embedding_dir = os.path.join(args.stage2_base_dir, "data/embeddings")
    stage1_embedding_dir = os.path.join(args.main_base_path, "data/embeddings")
    
    if round_num == 1:
        base_model_embeddings_dir = args.base_data_path
        finetuned_model_embeddings_dir = os.path.join(stage1_embedding_dir, "round_3")
    elif round_num <= 4:
        base_model_embeddings_dir = os.path.join(stage1_embedding_dir, f"round_{round_num-1}")
        finetuned_model_embeddings_dir = os.path.join(stage2_embedding_dir, f"round_{round_num-1}")
    else:
        base_round = round_num - 4
        base_model_embeddings_dir = os.path.join(stage2_embedding_dir, f"round_{base_round}")
        finetuned_model_embeddings_dir = os.path.join(stage2_embedding_dir, f"round_{round_num-1}")
        logger.info(f"Round {round_num}: Using enhanced round {base_round} vs enhanced round {round_num-1} for comparison")
    
    if not os.path.exists(base_model_embeddings_dir):
        logger.error(f"Base model embedding directory does not exist: {base_model_embeddings_dir}")
        return None
    
    if not os.path.exists(finetuned_model_embeddings_dir):
        logger.error(f"Finetuned model embedding directory does not exist: {finetuned_model_embeddings_dir}")
        return None
    
    logger.info(f"Using base model embedding directory: {base_model_embeddings_dir}")
    logger.info(f"Using finetuned model embedding directory: {finetuned_model_embeddings_dir}")
    
    output_file = os.path.join(args.stage2_base_dir, "data/training", f"round_{round_num}", "training_pairs.json")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    round_random_seed = 42 + (round_num - 1)
    logger.info(f"Round {round_num} using random seed: {round_random_seed}")
    
    data_prep = ModelComparisonDataPreparation(
        base_model_path=base_model_path,
        finetuned_model_path=finetuned_model_path,
        finetuned_lora_path=finetuned_lora_path,
        base_model_embeddings_dir=base_model_embeddings_dir,
        finetuned_model_embeddings_dir=finetuned_model_embeddings_dir,
        image_dir=args.image_dir,
        batch_size=args.batch_size_data,
        text_query_ratio=args.text_query_ratio,
        selection_count=args.selection_count,
        output_file=output_file,
        w_base=args.w_base,
        w_sim=args.w_sim,
        random_seed=round_random_seed,
        round_num=round_num
    )
    
    training_pairs = data_prep.run_pipeline(num_batches=args.num_batches)
    
    logger.info(f"[Stage 2] Round {round_num} training data preparation completed")
    
    del data_prep
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    return output_file


def enhanced_round_train(args, initial_model=None, initial_processor=None):
    logger.info(f"[Stage 2] Starting enhanced round training, total rounds: {args.stage2_num_rounds}")
    
    base_dir = args.stage2_base_dir
    os.makedirs(base_dir, exist_ok=True)
    
    models_dir = os.path.join(base_dir, "models")
    data_dir = os.path.join(base_dir, "data")
    embeddings_dir = os.path.join(data_dir, "embeddings")
    training_dir = os.path.join(data_dir, "training")
    logs_dir = os.path.join(base_dir, "logs")
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(embeddings_dir, exist_ok=True)
    os.makedirs(training_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    
    original_gpu_setting = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    logger.info(f"original_gpu_setting: {original_gpu_setting}")
    
    if "," in original_gpu_setting:
        gpu_ids = original_gpu_setting.split(",")
        if len(gpu_ids) >= 2:
            logger.info(f"Multi-GPU mode: Detected {len(gpu_ids)} GPUs")
    else:
        logger.info(f"Single GPU mode: Using GPU {original_gpu_setting}")

    logger.info("=== Stage 2 Enhanced Round Training Directory Structure ===")
    logger.info(f"Base directory: {base_dir}")
    logger.info("=====================================")
    
    current_model = initial_model
    current_processor = initial_processor
    
    if current_model is not None:
        logger.info("Using model passed from Stage 1 to continue training")

    for round_num in range(1, args.stage2_num_rounds + 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"[Stage 2] Starting round {round_num} enhanced training")
        logger.info(f"{'='*60}\n")
        
        round_models_dir = os.path.join(models_dir, f"round_{round_num}")
        round_embeddings_dir = os.path.join(embeddings_dir, f"round_{round_num}")
        round_training_dir = os.path.join(training_dir, f"round_{round_num}")
        round_logs_dir = os.path.join(logs_dir, f"round_{round_num}")
        
        os.makedirs(round_models_dir, exist_ok=True)
        os.makedirs(round_embeddings_dir, exist_ok=True)
        os.makedirs(round_training_dir, exist_ok=True)
        os.makedirs(round_logs_dir, exist_ok=True)
        
        stage1_models_dir = os.path.join(args.main_base_path, "models")
        finetuned_lora_path = None
        
        
        os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting
        
        gc.collect()
        torch.cuda.empty_cache()
        
        train_data_path = prepare_comparison_training_data(
            args, 
            round_num
        )
        
        if train_data_path is None or not os.path.exists(train_data_path):
            logger.error(f"Failed to generate training data for round {round_num}")
            continue
        
        if "," in original_gpu_setting:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0].strip()
        
        round_args = argparse.Namespace(**vars(args))
        round_args.output_dir = round_models_dir
        round_args.train_data = train_data_path
        round_args.lora_path = None
        round_args.max_epochs = args.max_epochs
        
        if current_model is None or current_processor is None:
            if round_num == 1:
                stage1_last_round = args.stage1_num_rounds
                stage1_last_model_dir = os.path.join(args.main_base_path, "models", f"round_{stage1_last_round}")
                stage1_merged_model_path = os.path.join(stage1_last_model_dir, "merged_model")
                stage1_lora_path = os.path.join(stage1_last_model_dir, "lora_weights")
                
                if os.path.exists(stage1_merged_model_path):
                    round_args.model_path = stage1_merged_model_path
                    logger.info(f"[Stage 2] Round 1 training: Loading Stage 1 round {stage1_last_round} merged model from disk")
                elif os.path.exists(stage1_lora_path):
                    round_args.model_path = args.model_path
                    round_args.lora_path = stage1_lora_path
                    logger.info(f"[Stage 2] Round 1 training: Loading Stage 1 round {stage1_last_round} base model + LoRA from disk")
                else:
                    logger.error(f"Stage 1 round {stage1_last_round} trained model files not found")
                    return
            else:
                prev_round_model_dir = os.path.join(models_dir, f"round_{round_num-1}")
                prev_merged_model_path = os.path.join(prev_round_model_dir, "merged_model")
                prev_lora_path = os.path.join(prev_round_model_dir, "lora_weights")
                
                if os.path.exists(prev_merged_model_path):
                    round_args.model_path = prev_merged_model_path
                    logger.info(f"[Stage 2] Round {round_num} training: Loading previous round merged model from disk")
                elif os.path.exists(prev_lora_path):
                    round_args.model_path = args.model_path
                    round_args.lora_path = prev_lora_path
                    logger.info(f"[Stage 2] Round {round_num} training: Loading previous round base model + LoRA from disk")
                else:
                    logger.error(f"Round {round_num-1} trained model files not found")
                    return
            
            logger.info(f"Loading model for training...")
            current_model, current_processor = load_model_and_processor(round_args)
        else:
            logger.info(f"Reusing existing model to continue training...")
        
        os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting
        
        train(round_args, model=current_model, processor=current_processor, round_num=round_num)
        
        logger.info(f"[Stage 2] Round {round_num} training completed")
        
        if round_num <= args.stage2_num_rounds:
            logger.info(f"Round {round_num}: Training completed, starting embedding generation...")
            
            if "," in original_gpu_setting:
                embedding_gpu = gpu_ids[0].strip()
                os.environ["CUDA_VISIBLE_DEVICES"] = embedding_gpu
            
            os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting
            
            current_model.eval()
            embedding_dir_result = generate_embeddings_for_round(current_model, current_processor, args, round_num, embeddings_dir)
            
            logger.info(f"Round {round_num}: Embedding generation completed")
    
    logger.info("[Stage 2] All rounds of training completed")
    return base_dir



def full_pipeline(args):
    logger.info("="*80)
    logger.info("Starting complete training pipeline")
    logger.info("="*80)
    
    logger.info("\n" + "="*80)
    logger.info("Starting Stage 1: Unsupervised data preparation training")
    logger.info("="*80 + "\n")
    
    stage1_result, stage1_model, stage1_processor = round_train(args)
    
    if stage1_result is None:
        logger.error("Stage 1 training failed, terminating pipeline")
        return
    
    logger.info("\n" + "="*80)
    logger.info("Stage 1 training completed")
    logger.info("="*80 + "\n")
    
    logger.info("\n" + "="*80)
    logger.info("Starting Stage 2: Comparative enhanced training")
    logger.info("Using model from Stage 1 to continue training, no reload needed")
    logger.info("="*80 + "\n")
    
    stage2_result = enhanced_round_train(args, initial_model=stage1_model, initial_processor=stage1_processor)
    
    if stage2_result is None:
        logger.error("Stage 2 training failed")
        return
    
    logger.info("\n" + "="*80)
    logger.info("Complete training pipeline execution finished")
    logger.info("="*80)
    
    logger.info("\n=== Training Results Summary ===")
    logger.info(f"Stage 1 output directory: {args.stage1_base_dir}")
    logger.info(f"  - Training rounds: {args.stage1_num_rounds}")
    logger.info(f"Stage 2 output directory: {args.stage2_base_dir}")
    logger.info(f"  - Training rounds: {args.stage2_num_rounds}")
    logger.info("=====================")


def main():
    args = parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    full_pipeline(args)


if __name__ == "__main__":
    main()