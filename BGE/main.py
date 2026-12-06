import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import argparse
import torch
import multiprocessing
multiprocessing.set_start_method('spawn', force=True)

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from transformers import AutoProcessor
from peft import PeftModel, LoraConfig, get_peft_model

from data.data_interface import DInterface
from model.model_interface import ModelInterface
from bge_interface import BGEInterface
from generate_embedding_bge import (
    load_model as load_bge_model, 
    combine_all_embeddings,
    generate_text_embeddings,
    generate_image_embeddings,
    generate_text_embeddings_with_name,
    generate_fused_embeddings
)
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

def parse_args():
    parser = argparse.ArgumentParser(description="多模态对比学习完整训练Pipeline - BGE模型版本")
    
    base_output_dir = "./Steam_train"
    enhanced_output_dir = "./Steam_Enhanced_train"
    
    parser.add_argument("--model_path", type=str, default="../models/BGE-VL-MLLM-S2",
                        help="BGE模型名称或路径")
    parser.add_argument("--lora_path", type=str, default=None,
                        help="LoRA微调权重路径（可选）")
    parser.add_argument("--train_data", type=str, default="./finetune_data/Steam/training_pairs_limited.json",
                        help="训练数据路径")
    parser.add_argument("--val_data", type=str, default=None,
                        help="验证数据路径（可选）")
    parser.add_argument("--test_data", type=str, default=None,
                        help="测试数据路径（可选）")
    parser.add_argument("--output_dir", type=str, default=os.path.join(base_output_dir, "models"),
                        help="模型输出目录")
    parser.add_argument("--dataset", type=str, default="tandi_data",
                        help="数据集模块名称")
    
    parser.add_argument("--stage1_base_dir", type=str, default=base_output_dir,
                        help="第一阶段训练基础目录")
    parser.add_argument("--base_data_path", type=str, default="./embeddings/Steam",
                        help="基础嵌入向量目录路径，用于第一轮生成训练数据")
    parser.add_argument("--embedding_dir", type=str, default=os.path.join(base_output_dir, "data/embeddings"),
                        help="生成的嵌入向量存储目录")
    parser.add_argument("--train_data_dir", type=str, default=os.path.join(base_output_dir, "data/training"),
                        help="生成的训练数据存储目录")
    
    parser.add_argument("--stage2_base_dir", type=str, default=enhanced_output_dir,
                        help="第二阶段训练基础目录")
    parser.add_argument("--main_base_path", type=str, default=base_output_dir,
                        help="第一阶段训练的模型基础路径（用于第二阶段）")
    
    parser.add_argument("--image_dir", type=str, default="../Steam/cleaned_images_resized",
                        help="图像目录")
    parser.add_argument("--csv_file", type=str, default="../Steam/cleaned_games_data/detailed_description.csv",
                        help="文本数据CSV文件")
    
    parser.add_argument("--lora_rank", type=int, default=8,
                        help="LoRA矩阵的秩")
    parser.add_argument("--lora_alpha", type=float, default=32,
                        help="LoRA缩放参数")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                        help="LoRA dropout概率")
    parser.add_argument("--lora_target_modules", type=str, default="q_proj,k_proj,v_proj,o_proj,embed_tokens,gate_proj",
                        help="LoRA目标模块，用逗号分隔")
    parser.add_argument("--save_merged_model", action=argparse.BooleanOptionalAction, default=True,
                        help="是否在训练结束时保存合并后的完整模型")
    
    parser.add_argument("--batch_size", type=int, default=1,
                        help="批次大小")
    parser.add_argument("--max_epochs", type=int, default=5,
                        help="最大训练轮数")
    parser.add_argument("--learning_rate", type=float, default=2e-5,
                        help="学习率")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="权重衰减")
    parser.add_argument("--temperature", type=float, default=0.07,
                        help="InfoNCE温度系数")
    parser.add_argument("--optimizer_type", type=str, default="adamw", choices=["adam", "adamw"],
                        help="优化器类型")
    parser.add_argument("--scheduler_type", type=str, default="cosine", choices=["cosine", "plateau"],
                        help="学习率调度器类型")
    parser.add_argument("--warmup_steps", type=int, default=50,
                        help="预热步数")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="数据加载器工作线程数")
    parser.add_argument("--gradient_clip_val", type=float, default=2.0,
                        help="梯度裁剪值")
    
    parser.add_argument("--accelerator", type=str, default="gpu",
                        help="加速器类型: auto, cpu, gpu, tpu")
    parser.add_argument("--devices", type=int, default=1,
                        help="使用的设备数量")
    parser.add_argument("--precision", type=str, default="bf16-mixed",
                        help="精度: 32, 16, bf16, bf16-mixed")
    
    parser.add_argument("--stage1_num_rounds", type=int, default=3,
                        help="第一阶段训练轮次数")
    parser.add_argument("--stage2_num_rounds", type=int, default=2,
                        help="第二阶段训练轮次数")
    
    parser.add_argument("--text_batch_size", type=int, default=8,
                        help="文本嵌入生成批处理大小")
    parser.add_argument("--image_batch_size", type=int, default=16,
                        help="图片嵌入生成批处理大小")
    parser.add_argument("--fused_batch_size", type=int, default=4,
                        help="融合嵌入生成批处理大小")
    
    parser.add_argument("--batch_size_data", type=int, default=50000,
                        help="数据生成时每批处理的查询数量")
    parser.add_argument("--text_query_ratio", type=float, default=0.5,
                        help="文本查询的比例")
    parser.add_argument("--selection_count", type=int, default=2000,
                        help="每批选择的数据数量")
    parser.add_argument("--num_batches", type=int, default=1,
                        help="要处理的批次数量")
    parser.add_argument("--w_base", type=float, default=0.5,
                        help="基础奖励权重")
    parser.add_argument("--w_sim", type=float, default=0.5,
                        help="相似度权重")
    
    return parser.parse_args()


def load_bge_model_with_lora(args):
    logger.info(f"开始加载BGE模型，模型名称: {args.model_path}")
    
    if args.lora_path is not None:
        logger.info(f"基础模型路径: {args.model_path}")
        logger.info(f"LoRA权重路径: {args.lora_path}")
        
        logger.info("加载基础BGE模型...")
        base_bge_model = BGEInterface(model_name=args.model_path, device="cuda")
        
        logger.info(f"应用LoRA权重: {args.lora_path}")
        base_bge_model.model = PeftModel.from_pretrained(
            base_bge_model.model, args.lora_path, is_trainable=True
        )

        return base_bge_model
        
    else:
        logger.info("加载基础BGE模型，然后配置LoRA")
        
        base_bge_model = BGEInterface(model_name=args.model_path, device="cuda")
        
        target_modules = args.lora_target_modules.split(',')
        
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        lora_model = get_peft_model(base_bge_model.model, lora_config)
        logger.info("应用LoRA配置进行参数高效微调")
        lora_model.print_trainable_parameters()
        
        base_bge_model.model = lora_model
        
        return base_bge_model

def setup_callbacks(args, save_merged=False):
    lr_monitor = LearningRateMonitor(logging_interval="step")
    
    class SaveFinalModelCallback(pl.Callback):
        def on_train_end(self, trainer, pl_module):
            final_ckpt_path = os.path.join(args.output_dir, "checkpoints", "final_model.ckpt")
            os.makedirs(os.path.dirname(final_ckpt_path), exist_ok=True)
            trainer.save_checkpoint(final_ckpt_path)
            print(f"最终模型检查点已保存至: {final_ckpt_path}")
            
            if hasattr(pl_module, 'bge_model') and hasattr(pl_module.bge_model, 'model'):
                from peft import PeftModel
                if isinstance(pl_module.bge_model.model, PeftModel):
                    lora_save_path = os.path.join(args.output_dir, "lora_weights")
                    os.makedirs(lora_save_path, exist_ok=True)
                    pl_module.bge_model.model.save_pretrained(lora_save_path)
                    print(f"LoRA权重已保存至: {lora_save_path}")
                    
                    if save_merged or (hasattr(args, 'save_merged_model') and args.save_merged_model):
                        merged_save_path = os.path.join(args.output_dir, "merged_model")
                        os.makedirs(merged_save_path, exist_ok=True)
                        print("正在合并模型...")
                        
                        try:
                            # Export a CPU copy; later rounds still need the active LoRA modules.
                            from copy import deepcopy
                            active_model = pl_module.bge_model.model
                            original_device = next(active_model.parameters()).device
                            try:
                                active_model.to("cpu")
                                merged_model = deepcopy(active_model).merge_and_unload()
                            finally:
                                active_model.to(original_device)
                            merged_model.save_pretrained(merged_save_path)
                            del merged_model
                            
                            if hasattr(pl_module.bge_model, 'processor') and pl_module.bge_model.processor is not None:
                                pl_module.bge_model.processor.save_pretrained(merged_save_path)
                            
                            self._copy_missing_files(args.model_path, merged_save_path)
                            
                            print(f"合并后的完整模型已保存至: {merged_save_path}")
                        except Exception as e:
                            print(f"合并模型时发生错误: {str(e)}")
                else:
                    model_save_path = os.path.join(args.output_dir, "bge_model")
                    os.makedirs(model_save_path, exist_ok=True)
                    
                    try:
                        pl_module.bge_model.model.save_pretrained(model_save_path)
                        
                        if hasattr(pl_module.bge_model, 'processor') and pl_module.bge_model.processor is not None:
                            pl_module.bge_model.processor.save_pretrained(model_save_path)
                        
                        self._copy_missing_files(args.model_path, model_save_path)
                        
                        print(f"BGE模型已保存至: {model_save_path}")
                    except Exception as e:
                        print(f"保存BGE模型时发生错误: {str(e)}")
        
        def _copy_missing_files(self, source_model_path, target_path):
            import shutil
            
            try:
                if not os.path.exists(source_model_path):
                    print(f"警告: 原始模型路径不存在: {source_model_path}")
                    return
                
                print(f"检查并复制缺失文件从 {source_model_path} 到 {target_path}")
                
                for root, dirs, files in os.walk(source_model_path):
                    for file in files:
                        if file.endswith((".safetensors", ".bin", ".pt", ".index.json")):
                            continue
                        source_file = os.path.join(root, file)
                        rel_path = os.path.relpath(source_file, source_model_path)
                        target_file = os.path.join(target_path, rel_path)
                        
                        if not os.path.exists(target_file):
                            os.makedirs(os.path.dirname(target_file), exist_ok=True)
                            shutil.copy2(source_file, target_file)
                            print(f"复制文件: {rel_path}")
                
                print("文件复制完成")
                
            except Exception as e:
                print(f"复制文件时出错: {str(e)}")

    return [lr_monitor, SaveFinalModelCallback()]

def train(args, bge_model=None, round_num=1):
    if bge_model is None:
        bge_model = load_bge_model_with_lora(args)
    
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
        bge_model=bge_model
    )
    
    model_interface = ModelInterface(
        bge_model=bge_model,
        model_name=args.model_path,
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
    
    logger.info("注意：已禁用验证步骤，将只在训练结束时保存最终模型")
    
    trainer = pl.Trainer(
        num_sanity_val_steps=0,
        accumulate_grad_batches=16,
        **trainer_kwargs
    )
    
    logger.info("开始训练...")
    model_interface.train()
    trainer.fit(model_interface, datamodule=data_interface, ckpt_path=args.ckpt_path if hasattr(args, 'ckpt_path') else None)
    
    return

def test(args):
    bge_model = load_bge_model_with_lora(args)
    
    data_interface = DInterface(
        dataset=args.dataset,
        model_path=args.model_path,
        lora_path=args.lora_path,
        test_data_path=args.test_data,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        is_lm_task=True,
        bge_model=bge_model
    )
    
    if not args.ckpt_path:
        default_ckpt_path = os.path.join(args.output_dir, "checkpoints", "final_model.ckpt")
        if os.path.exists(default_ckpt_path):
            args.ckpt_path = default_ckpt_path
            print(f"使用默认的最终模型路径: {default_ckpt_path}")
        else:
            print("错误：未提供检查点路径，且未找到默认的最终模型路径")
            return
    
    import re
    round_num = 1
    try:
        match = re.search(r'round_(\d+)', args.ckpt_path)
        if match:
            round_num = int(match.group(1))
            print(f"从检查点路径提取的轮次: {round_num}")
    except:
        print(f"无法从检查点路径提取轮次信息，使用默认值: {round_num}")
    
    print(f"从检查点加载模型: {args.ckpt_path}")
    model_interface = ModelInterface.load_from_checkpoint(
        args.ckpt_path,
        bge_model=bge_model,
        model_name=args.model_path,
        round_num=round_num
    )
    
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        num_sanity_val_steps=0
    )
    
    print("开始测试...")
    results = trainer.test(model_interface, datamodule=data_interface)
    print(f"测试结果: {results}")
    
    return results


def generate_embeddings_for_round(bge_model, args, round_num, embedding_base_dir=None):
    logger.info(f"开始为轮次 {round_num} 生成嵌入...")
    
    if embedding_base_dir is None:
        embedding_base_dir = args.embedding_dir
    embedding_dir = os.path.join(embedding_base_dir, f"round_{round_num}")
    os.makedirs(embedding_dir, exist_ok=True)
    
    original_gpu_setting = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    
    if "," in original_gpu_setting:
        gpu_ids = original_gpu_setting.split(",")
        text_gpu = gpu_ids[0].strip()
        image_gpu = gpu_ids[1].strip()
        
        generate_script_path = Path(__file__).parent / "generate_embedding_bge.py"
        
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
            "--image_batch_size", str(args.image_batch_size if hasattr(args, 'image_batch_size') else 16),
            "--model_name", model_path_arg,
            "--gpu_id", image_gpu,
        ])
        
        logger.info(f"已在GPU {image_gpu} 上启动子进程生成图片嵌入")
        
        os.environ["CUDA_VISIBLE_DEVICES"] = text_gpu
        logger.info(f"在GPU {text_gpu} 上生成文本嵌入")
        
        text_embeddings, text_metadata = generate_text_embeddings(
            bge_model, 
            csv_file=args.csv_file,
            batch_size=args.text_batch_size if hasattr(args, 'text_batch_size') else 8,
            output_dir=embedding_dir
        )
        
        logger.info("生成带name的文本嵌入...")
        text_name_embeddings, text_name_metadata = generate_text_embeddings_with_name(
            bge_model,
            csv_file=args.csv_file,
            batch_size=args.text_batch_size if hasattr(args, 'text_batch_size') else 8,
            output_dir=embedding_dir
        )
        
        logger.info("等待图片嵌入生成完成...")
        image_process.wait()
        logger.info("图片嵌入生成完成")
        
        logger.info("生成融合嵌入...")
        fused_embeddings, fused_metadata = generate_fused_embeddings(
            bge_model,
            csv_file=args.csv_file,
            image_dir=args.image_dir,
            batch_size=args.fused_batch_size if hasattr(args, 'fused_batch_size') else 4,
            output_dir=embedding_dir
        )
    else:
        text_embeddings, text_metadata = generate_text_embeddings(
            bge_model, 
            csv_file=args.csv_file,
            batch_size=args.text_batch_size if hasattr(args, 'text_batch_size') else 8,
            output_dir=embedding_dir
        )
        
        logger.info("生成带name的文本嵌入...")
        text_name_embeddings, text_name_metadata = generate_text_embeddings_with_name(
            bge_model,
            csv_file=args.csv_file,
            batch_size=args.text_batch_size if hasattr(args, 'text_batch_size') else 8,
            output_dir=embedding_dir
        )
        
        image_embeddings, image_metadata = generate_image_embeddings(
            bge_model,
            image_dir=args.image_dir,
            batch_size=args.image_batch_size if hasattr(args, 'image_batch_size') else 16,
            output_dir=embedding_dir
        )
        
        logger.info("生成融合嵌入...")
        fused_embeddings, fused_metadata = generate_fused_embeddings(
            bge_model,
            csv_file=args.csv_file,
            image_dir=args.image_dir,
            batch_size=args.fused_batch_size if hasattr(args, 'fused_batch_size') else 4,
            output_dir=embedding_dir
        )
    
    os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting
    
    logger.info(f"轮次 {round_num} 嵌入生成完成")
    return embedding_dir



def prepare_training_data_stage1(args, embedding_dir, round_num):
    logger.info(f"[第一阶段] 开始为轮次 {round_num} 准备训练数据...")
    
    output_file = os.path.join(args.train_data_dir, f"round_{round_num}", "training_pairs.json")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    max_threshold_adjustments = 1 if round_num >= 3 else 1
    
    data_prep = UnsupervisedDataPreparation(
        embeddings_dir=embedding_dir,
        pos_similarity_threshold=0.87,
        neg_similarity_threshold=0.70,
        neg_similarity_threshold_lower=0.62,
        target_data_count=1500,
        initial_query_batch=5000,
        output_file=output_file,
        max_threshold_adjustments=max_threshold_adjustments
    )
    
    training_pairs = data_prep.run_pipeline()
    
    logger.info(f"[第一阶段] 轮次 {round_num} 训练数据准备完成")
    
    return output_file


def round_train(args, initial_bge_model=None):
    logger.info(f"[第一阶段] 开始轮次训练，总轮次: {args.stage1_num_rounds}")
    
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
            logger.info(f"多GPU模式: 检测到 {len(gpu_ids)} 张GPU: {original_gpu_setting}")
    else:
        logger.info(f"单GPU模式: 使用GPU {original_gpu_setting}")

    base_embedding_dir = args.base_data_path
    if not os.path.exists(base_embedding_dir):
        logger.error(f"错误：未找到基础嵌入目录: {base_embedding_dir}")
        return None, None
    
    low_loss_data_history = []
    current_bge_model = initial_bge_model
    
    for round_num in range(1, args.stage1_num_rounds + 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"[第一阶段] 开始第 {round_num} 轮训练")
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
            logger.info(f"第一轮：基于基础嵌入生成训练数据...")
            round_args = argparse.Namespace(**vars(args))
            round_args.train_data_dir = training_dir
            train_data_path = prepare_training_data_stage1(round_args, base_embedding_dir, round_num)
        else:
            logger.info(f"基于上一轮（round_{round_num-1}）的嵌入生成训练数据...")
            prev_embedding_dir = os.path.join(embeddings_dir, f"round_{round_num-1}")
            if not os.path.exists(prev_embedding_dir):
                logger.error(f"错误：未找到上一轮的嵌入目录: {prev_embedding_dir}")
                return None, None
            
            round_args = argparse.Namespace(**vars(args))
            round_args.train_data_dir = training_dir
            new_train_data_path = prepare_training_data_stage1(round_args, prev_embedding_dir, round_num)
            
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
                    
                    logger.info(f"合并完成: 新数据 {len(new_train_data)} 条 + 低loss样本 {len(low_loss_samples)} 条")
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
        
        if current_bge_model is None:
            logger.info(f"加载BGE模型用于训练...")
            current_bge_model = load_bge_model_with_lora(round_args)
        else:
            logger.info(f"复用上一轮训练完成的模型...")
        
        os.environ["GMM_HIGH_LOW_DIR"] = round_high_low_dir
        os.environ["GMM_STATS_DIR"] = round_stats_dir
        
        os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting

        train(round_args, bge_model=current_bge_model, round_num=round_num)
        
        logger.info(f"[第一阶段] 第 {round_num} 轮训练完成")
        
        logger.info(f"轮次 {round_num}: 训练完成，开始生成当前轮次模型的嵌入...")
        
        embedding_args = argparse.Namespace(**vars(args))
        embedding_args.embedding_dir = embeddings_dir
        
        if "," in original_gpu_setting:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0].strip()
        
        os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting
        
        current_bge_model.model.eval()
        embedding_dir_result = generate_embeddings_for_round(current_bge_model, embedding_args, round_num, embeddings_dir)
        
        low_loss_idx_file = os.path.join(round_high_low_dir, "low_loss_query_idxs.json")
        if os.path.exists(low_loss_idx_file):
            with open(low_loss_idx_file, 'r', encoding='utf-8') as f:
                low_loss_query_idxs = json.load(f)
            low_loss_data_history = low_loss_query_idxs
            logger.info(f"已加载轮次 {round_num} 的低loss样本query_idx: {len(low_loss_data_history)} 个")
    
    logger.info("[第一阶段] 所有轮次训练已完成")
    return base_dir, current_bge_model



def prepare_comparison_training_data(args, round_num):
    logger.info(f"[第二阶段] 开始为轮次 {round_num} 准备对比式训练数据...")
    
    stage2_embedding_dir = os.path.join(args.stage2_base_dir, "data/embeddings")
    stage1_embedding_dir = os.path.join(args.main_base_path, "data/embeddings")
    
    if round_num == 1:
        base_model_embeddings_dir = args.base_data_path
        finetuned_model_embeddings_dir = os.path.join(stage1_embedding_dir, f"round_{args.stage1_num_rounds}")
    elif round_num <= 4:
        base_model_embeddings_dir = os.path.join(stage1_embedding_dir, f"round_{round_num-1}")
        finetuned_model_embeddings_dir = os.path.join(stage2_embedding_dir, f"round_{round_num-1}")
    else:
        base_round = round_num - 4
        base_model_embeddings_dir = os.path.join(stage2_embedding_dir, f"round_{base_round}")
        finetuned_model_embeddings_dir = os.path.join(stage2_embedding_dir, f"round_{round_num-1}")
        logger.info(f"第{round_num}轮：使用enhanced第{base_round}轮 vs enhanced第{round_num-1}轮进行对比")
    
    if not os.path.exists(base_model_embeddings_dir):
        logger.error(f"基础模型嵌入目录不存在: {base_model_embeddings_dir}")
        return None
    
    if not os.path.exists(finetuned_model_embeddings_dir):
        logger.error(f"微调模型嵌入目录不存在: {finetuned_model_embeddings_dir}")
        return None
    
    logger.info(f"使用基础模型嵌入目录: {base_model_embeddings_dir}")
    logger.info(f"使用微调模型嵌入目录: {finetuned_model_embeddings_dir}")
    
    output_file = os.path.join(args.stage2_base_dir, "data/training", f"round_{round_num}", "training_pairs.json")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    round_random_seed = 42 + (round_num - 1)
    logger.info(f"轮次 {round_num} 使用随机种子: {round_random_seed}")
    
    data_prep = ModelComparisonDataPreparation(
        base_model_path=args.model_path,
        finetuned_model_path=args.model_path,
        finetuned_lora_path=None,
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
    
    logger.info(f"[第二阶段] 轮次 {round_num} 训练数据准备完成")
    
    del data_prep
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    return output_file


def enhanced_round_train(args, initial_bge_model=None):
    logger.info(f"[第二阶段] 开始增强式轮次训练，总轮次: {args.stage2_num_rounds}")
    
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
            logger.info(f"多GPU模式: 检测到 {len(gpu_ids)} 张GPU")
    else:
        logger.info(f"单GPU模式: 使用GPU {original_gpu_setting}")

    logger.info("=== 第二阶段增强式轮次训练目录结构 ===")
    logger.info(f"基础目录: {base_dir}")
    logger.info("=====================================")
    
    current_bge_model = initial_bge_model
    
    if current_bge_model is not None:
        logger.info("使用从第一阶段传递的模型继续训练")

    for round_num in range(1, args.stage2_num_rounds + 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"[第二阶段] 开始第 {round_num} 轮增强训练")
        logger.info(f"{'='*60}\n")
        
        round_models_dir = os.path.join(models_dir, f"round_{round_num}")
        round_embeddings_dir = os.path.join(embeddings_dir, f"round_{round_num}")
        round_training_dir = os.path.join(training_dir, f"round_{round_num}")
        round_logs_dir = os.path.join(logs_dir, f"round_{round_num}")
        
        os.makedirs(round_models_dir, exist_ok=True)
        os.makedirs(round_embeddings_dir, exist_ok=True)
        os.makedirs(round_training_dir, exist_ok=True)
        os.makedirs(round_logs_dir, exist_ok=True)
        
        os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting
        
        gc.collect()
        torch.cuda.empty_cache()
        
        train_data_path = prepare_comparison_training_data(args, round_num)
        
        if train_data_path is None or not os.path.exists(train_data_path):
            logger.error(f"未能成功生成轮次 {round_num} 的训练数据")
            continue
        
        if "," in original_gpu_setting:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0].strip()
        
        round_args = argparse.Namespace(**vars(args))
        round_args.output_dir = round_models_dir
        round_args.train_data = train_data_path
        round_args.lora_path = None
        round_args.max_epochs = args.max_epochs
        
        if current_bge_model is None:
            if round_num == 1:
                stage1_last_round = args.stage1_num_rounds
                stage1_last_model_dir = os.path.join(args.main_base_path, "models", f"round_{stage1_last_round}")
                stage1_merged_model_path = os.path.join(stage1_last_model_dir, "merged_model")
                stage1_lora_path = os.path.join(stage1_last_model_dir, "lora_weights")
                
                if os.path.exists(stage1_merged_model_path):
                    round_args.model_path = stage1_merged_model_path
                    logger.info(f"[第二阶段] 第1轮训练：从磁盘加载第一阶段第{stage1_last_round}轮合并模型")
                elif os.path.exists(stage1_lora_path):
                    round_args.model_path = args.model_path
                    round_args.lora_path = stage1_lora_path
                    logger.info(f"[第二阶段] 第1轮训练：从磁盘加载第一阶段第{stage1_last_round}轮基础模型+LoRA")
                else:
                    logger.error(f"未找到第一阶段第{stage1_last_round}轮训练完成的模型文件")
                    return
            else:
                prev_round_model_dir = os.path.join(models_dir, f"round_{round_num-1}")
                prev_merged_model_path = os.path.join(prev_round_model_dir, "merged_model")
                prev_lora_path = os.path.join(prev_round_model_dir, "lora_weights")
                
                if os.path.exists(prev_merged_model_path):
                    round_args.model_path = prev_merged_model_path
                    logger.info(f"[第二阶段] 第{round_num}轮训练：从磁盘加载上一轮合并模型")
                elif os.path.exists(prev_lora_path):
                    round_args.model_path = args.model_path
                    round_args.lora_path = prev_lora_path
                    logger.info(f"[第二阶段] 第{round_num}轮训练：从磁盘加载上一轮基础模型+LoRA")
                else:
                    logger.error(f"未找到第{round_num-1}轮训练完成的模型文件")
                    return
            
            logger.info(f"加载BGE模型用于训练...")
            current_bge_model = load_bge_model_with_lora(round_args)
        else:
            logger.info(f"复用已有模型继续训练...")
        
        os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting
        
        train(round_args, bge_model=current_bge_model, round_num=round_num)
        
        logger.info(f"[第二阶段] 第 {round_num} 轮训练完成")
        
        if round_num <= args.stage2_num_rounds:
            logger.info(f"轮次 {round_num}: 训练完成，开始生成嵌入向量...")
            
            if "," in original_gpu_setting:
                embedding_gpu = gpu_ids[0].strip()
                os.environ["CUDA_VISIBLE_DEVICES"] = embedding_gpu
            
            os.environ["CUDA_VISIBLE_DEVICES"] = original_gpu_setting
            
            current_bge_model.model.eval()
            embedding_dir_result = generate_embeddings_for_round(current_bge_model, args, round_num, embeddings_dir)
            
            logger.info(f"轮次 {round_num}: 嵌入向量生成完成")
    
    logger.info("[第二阶段] 所有轮次训练已完成")
    return base_dir



def full_pipeline(args):
    logger.info("="*80)
    logger.info("开始运行完整训练Pipeline")
    logger.info("="*80)
    
    logger.info("\n" + "="*80)
    logger.info("开始第一阶段：无监督数据准备训练")
    logger.info("="*80 + "\n")
    
    stage1_result, stage1_bge_model = round_train(args)
    
    if stage1_result is None:
        logger.error("第一阶段训练失败，终止Pipeline")
        return
    
    logger.info("\n" + "="*80)
    logger.info("第一阶段训练完成")
    logger.info("="*80 + "\n")
    
    logger.info("\n" + "="*80)
    logger.info("开始第二阶段：对比式增强训练")
    logger.info("使用第一阶段训练完成的模型继续训练，无需重新加载")
    logger.info("="*80 + "\n")
    
    stage2_result = enhanced_round_train(args, initial_bge_model=stage1_bge_model)
    
    if stage2_result is None:
        logger.error("第二阶段训练失败")
        return
    
    logger.info("\n" + "="*80)
    logger.info("完整训练Pipeline执行完成")
    logger.info("="*80)
    
    logger.info("\n=== 训练结果总结 ===")
    logger.info(f"第一阶段输出目录: {args.stage1_base_dir}")
    logger.info(f"  - 训练轮次: {args.stage1_num_rounds}")
    logger.info(f"第二阶段输出目录: {args.stage2_base_dir}")
    logger.info(f"  - 训练轮次: {args.stage2_num_rounds}")
    logger.info("=====================")


def main():
    args = parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    full_pipeline(args)


if __name__ == "__main__":
    main()