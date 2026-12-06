"""Small GPU smoke with real processors and randomly initialized tiny models.

Run each backend in its own process to isolate their local imports:
  python tests/smoke.py --backend GME --assets /path/to/processor-assets --work-dir /tmp/gme-smoke
Assets are configuration/tokenizer/processor files (and BGE's modeling Python),
downloaded from the model repositories named in README. No pretrained weights
or research datasets are needed. This checks execution, not model quality.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import pickle
import sys
import traceback

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['Omni', 'GME', 'BGE'], required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / args.backend))
    args.assets = args.assets.resolve()
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.work_dir)
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    os.environ['GMM_STATS_DIR'] = str(args.work_dir / 'stats')
    os.environ['GMM_HIGH_LOW_DIR'] = str(args.work_dir / 'selected')

    import numpy as np
    import pandas as pd
    from PIL import Image
    import torch
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoConfig, AutoProcessor

    torch.set_num_threads(2)
    torch.manual_seed(42)
    np.random.seed(42)
    assert torch.cuda.is_available(), 'This smoke is intended to validate the GPU path.'
    device = 'cuda:0'
    results = []


    def check(name, test):
        try:
            detail = test()
            results.append({'test': name, 'status': 'pass', 'detail': detail})
            print('PASS', name, detail or '', flush=True)
        except Exception:
            detail = traceback.format_exc()
            results.append({'test': name, 'status': 'fail', 'detail': detail})
            print('FAIL', name, detail, flush=True)


    def tiny_model():
        asset = args.assets / args.backend
        if args.backend == 'Omni':
            from transformers import Qwen2_5OmniThinkerConfig, Qwen2_5OmniProcessor
            config = Qwen2_5OmniThinkerConfig.from_pretrained(asset)
            processor = Qwen2_5OmniProcessor.from_pretrained(asset)
        else:
            config = AutoConfig.from_pretrained(asset, trust_remote_code=True)
            processor = AutoProcessor.from_pretrained(asset, trust_remote_code=True)
        if args.backend == 'Omni':
            from transformers import Qwen2_5OmniThinkerForConditionalGeneration
            tc = config.text_config
            vc = config.vision_config
            tc.hidden_size = 64
            tc.intermediate_size = 128
            tc.num_hidden_layers = 2
            tc.num_attention_heads = 4
            tc.num_key_value_heads = 2
            tc.head_dim = 16
            tc.rope_scaling = {'rope_type': 'default', 'mrope_section': [2, 2, 4]}
            vc.hidden_size = 64
            vc.out_hidden_size = 64
            vc.intermediate_size = 128
            vc.depth = 2
            vc.num_heads = 4
            vc.fullatt_block_indexes = [0, 1]
            ac = config.audio_config
            ac.d_model = 64
            ac.encoder_attention_heads = 4
            ac.encoder_ffn_dim = 128
            ac.encoder_layers = 2
            ac.output_dim = 64
            config._attn_implementation = 'eager'
            model = Qwen2_5OmniThinkerForConditionalGeneration(config)
            processor.image_processor.min_pixels = 56 * 56
            processor.image_processor.max_pixels = 56 * 56
        elif args.backend == 'GME':
            from transformers import Qwen2VLForConditionalGeneration
            config.hidden_size = 64
            config.intermediate_size = 128
            config.num_hidden_layers = 2
            config.num_attention_heads = 4
            config.num_key_value_heads = 2
            config.rope_scaling = {'rope_type': 'default', 'mrope_section': [2, 2, 4]}
            vc = config.vision_config
            vc.depth = 2
            vc.embed_dim = 64
            vc.hidden_size = 64
            vc.num_heads = 4
            vc.mlp_ratio = 2
            config._attn_implementation = 'eager'
            model = Qwen2VLForConditionalGeneration(config)
            processor.image_processor.min_pixels = 56 * 56
            processor.image_processor.max_pixels = 56 * 56
        else:
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            cls = get_class_from_dynamic_module(config.auto_map['AutoModel'], str(asset))
            tc = config.text_config
            tc.hidden_size = 64
            tc.intermediate_size = 128
            tc.num_hidden_layers = 2
            tc.num_attention_heads = 4
            tc.num_key_value_heads = 2
            tc.head_dim = 16
            vc = config.vision_config
            vc.hidden_size = 64
            vc.intermediate_size = 128
            vc.num_hidden_layers = 2
            vc.num_attention_heads = 4
            vc.image_size = 28
            config.image_grid_pinpoints = [[28, 28]]
            config.image_seq_length = 4
            config._attn_implementation = 'eager'
            model = cls(config)
            processor.image_processor.size = {'shortest_edge': 28}
            processor.image_processor.crop_size = {'height': 28, 'width': 28}
            processor.image_processor.image_grid_pinpoints = [[28, 28]]
            processor.patch_size = 14
            processor.vision_feature_select_strategy = 'default'
            model.processor = processor
        model.config.use_cache = False
        tiny_base = args.work_dir / 'tiny_base'
        model.save_pretrained(tiny_base)
        processor.save_pretrained(tiny_base)
        if args.backend == 'BGE':
            import shutil
            for source in asset.glob('*.py'):
                shutil.copy2(source, tiny_base / source.name)
        processor.tokenizer.padding_side = 'right'
        model = model.to(device)
        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, lora_dropout=0,
                                              target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        if args.backend == 'BGE':
            from bge_interface import BGEInterface
            wrapper = BGEInterface.__new__(BGEInterface)
            wrapper.model_name = str(asset)
            wrapper.device = device
            wrapper.model = model
        elif args.backend == 'GME':
            from gme_inference import GmeQwen2VL
            wrapper = GmeQwen2VL(base_model=model, processor=processor, device=device,
                                 min_image_tokens=4, max_image_tokens=4)
        else:
            wrapper = model
        return model, processor, wrapper


    model, processor, wrapper = tiny_model()
    from data.tandi_data import TandiDataset
    from data.data_interface import DInterface
    from model.model_interface import ModelInterface

    images = args.work_dir / 'images'
    images.mkdir(exist_ok=True)
    for i, color in enumerate(['red', 'green', 'blue']):
        Image.new('RGB', (56, 56), color).save(images / f'{i}.png')

    metadata = [
        {'id': '0', 'type': 'text', 'text': 'A red book'},
        {'id': '1', 'type': 'image', 'path': str(images / '1.png')},
        {'id': '2', 'type': 'hybrid', 'text': 'A blue movie poster', 'path': str(images / '2.png')},
    ]
    samples = [{'query_idx': i, 'query_metadata': item,
                'positive_samples': [{'metadata': metadata[(i + 1) % 3]}],
                'negative_samples': [{'metadata': metadata[(i + 2) % 3]}]}
               for i, item in enumerate(metadata)]
    train_path = args.work_dir / 'training.json'
    train_path.write_text(json.dumps(samples))


    def module():
        common = dict(max_epochs=1, learning_rate=1e-3)
        if args.backend == 'Omni':
            return ModelInterface(model=model, processor=processor, **common)
        if args.backend == 'GME':
            return ModelInterface(base_model=model, processor=processor, **common)
        return ModelInterface(bge_model=wrapper, **common)


    def datamodule(path=train_path, batch_size=1):
        supplied = {'model': model, 'processor': processor} if args.backend == 'Omni' else {
            'gme_model' if args.backend == 'GME' else 'bge_model': wrapper}
        return DInterface(dataset='tandi_data', train_data_path=str(path), num_workers=0,
                          batch_size=batch_size, is_lm_task=True, **supplied)


    def data_test():
        ds = TandiDataset(samples, processor)
        assert [ds[i]['query_idx'] for i in range(3)] == [0, 1, 2]
        if args.backend != 'Omni':
            assert ds[2]['query']['image'] is not None, 'Hybrid sample lost its image'
        dm = datamodule()
        dm.setup('fit')
        batch = next(iter(dm.train_dataloader()))
        assert len(batch['query']) == len(batch['positives']) == 1
        dm.setup('test')  # No test path should be a no-op.
        assert dm.test_dataloader() is None
        return '3 modalities and query IDs retained'


    check('dataset_and_collation', data_test)


    def gradient_test():
        mi = module().to(device).train()
        ds = TandiDataset(samples, processor)
        embeddings = [mi.generate_embeddings(ds[i]['query']) for i in range(3)]
        for embedding in embeddings:
            assert embedding.shape == (64,) and torch.isfinite(embedding).all()
            assert embedding.requires_grad, 'Training embeddings were detached'
        mi.positives_count = [1]
        mi.negatives_count = [1]
        loss = mi._compute_info_nce_loss(*(e.unsqueeze(0) for e in embeddings))
        assert torch.isfinite(loss)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        optimizer.zero_grad()
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)
        optimizer.step()
        assert any(not torch.equal(before[n], p) for n, p in model.named_parameters() if n in before)
        return {'loss': loss.item(), 'lora_updated': True}


    check('forward_backward_optimizer', gradient_test)


    def prompt_and_batch_test():
        model.eval()
        texts = ['A red book', 'A much longer description of a blue adventure movie poster']
        if args.backend == 'Omni':
            from utils_batch import generate_embeddings_batch, batch_text_message_template
            messages = batch_text_message_template(texts)
            rendered = processor.apply_chat_template(messages[0], tokenize=False, add_generation_prompt=True)
            assert texts[0] in (rendered if isinstance(rendered, str) else rendered[0])
            with torch.no_grad():
                batch = generate_embeddings_batch(model, processor, messages, batch=True)
                single = torch.stack([generate_embeddings_batch(model, processor, m) for m in messages])
            torch.testing.assert_close(batch, single, atol=2e-5, rtol=2e-4)
            assert not torch.allclose(batch[0], batch[1]), 'Distinct texts collapsed to the same embedding'
        elif args.backend == 'GME':
            batch = wrapper.embed(texts, [None, Image.open(images / '2.png')])
            assert batch.shape == (2, 64) and torch.isfinite(batch).all()
            mi = module().to(device).eval()
            train_batch = mi.embed_batch(texts, [None, Image.open(images / '2.png')])
            torch.testing.assert_close(batch, train_batch, atol=2e-5, rtol=2e-4)
        else:
            batch = wrapper.get_image_embeddings([str(images / '0.png'), str(images / '1.png')], batch_size=2)
            assert batch.shape == (2, 64) and not batch.requires_grad
        return 'batch shapes, modality handling and pooling'


    check('inference_batch', prompt_and_batch_test)


    def train_and_save_test():
        import main
        old_argv = sys.argv
        sys.argv = ['main.py', '--max_epochs', '1', '--num_workers', '0', '--save_merged_model']
        try:
            train_args = main.parse_args()
        finally:
            sys.argv = old_argv
        assert train_args.max_epochs == 1 and train_args.save_merged_model is True
        single_path = args.work_dir / 'single_training.json'
        single_path.write_text(json.dumps(samples[:1]))
        train_args.model_path = str(args.work_dir / 'tiny_base')
        train_args.train_data = str(single_path)
        train_args.output_dir = str(args.work_dir / 'train_output')
        train_args.precision = '32-true'
        if args.backend == 'Omni':
            main.train(train_args, model=model, processor=processor)
        elif args.backend == 'GME':
            main.train(train_args, gme_model=wrapper)
        else:
            main.train(train_args, bge_model=wrapper)
        ckpt = Path(train_args.output_dir) / 'checkpoints' / 'final_model.ckpt'
        adapter = Path(train_args.output_dir) / 'lora_weights' / 'adapter_config.json'
        assert ckpt.is_file() and adapter.is_file()
        assert (Path(train_args.output_dir) / 'merged_model' / 'config.json').is_file()
        assert any('lora_' in n and p.requires_grad for n, p in model.named_parameters()), 'Merged export destroyed active LoRA'
        chosen = json.loads((args.work_dir / 'selected' / 'low_loss_query_idxs.json').read_text())
        assert chosen == [0], f'Lost the only sample ID: {chosen}'
        return {'optimizer_steps': torch.load(ckpt, map_location='cpu', weights_only=False)['global_step'],
                'checkpoint_and_adapter': True}


    check('one_step_training_checkpoint', train_and_save_test)

    def reload_adapter_test():
        import main
        old_argv = sys.argv
        sys.argv = ['main.py']
        try:
            load_args = main.parse_args()
        finally:
            sys.argv = old_argv
        load_args.model_path = str(args.work_dir / 'tiny_base')
        load_args.lora_path = str(args.work_dir / 'train_output' / 'lora_weights')
        if args.backend == 'BGE':
            loaded_wrapper = main.load_bge_model_with_lora(load_args)
            loaded = loaded_wrapper.model
            mi = ModelInterface(bge_model=loaded_wrapper)
        else:
            loaded_wrapper, loaded_processor = main.load_model_and_processor(load_args)
            loaded = loaded_wrapper if args.backend == 'Omni' else loaded_wrapper.base
            supplied = {'model' if args.backend == 'Omni' else 'base_model': loaded,
                        'processor': loaded_processor}
            mi = ModelInterface(**supplied)
        assert isinstance(loaded, PeftModel)
        assert any('lora_' in n and p.requires_grad for n, p in loaded.named_parameters())
        mi.train()
        emb = mi.generate_embeddings(TandiDataset(samples, processor)[0]['query'])
        assert emb.requires_grad and torch.isfinite(emb).all()
        return 'saved LoRA reloads with trainable parameters and finite embeddings'

    check('adapter_reload_for_next_round', reload_adapter_test)


    def generation_and_retrieval_test():
        model.eval()
        generator_name = {'Omni': 'generate_embedding', 'GME': 'generate_embedding_gme', 'BGE': 'generate_embedding_bge'}[args.backend]
        generator = importlib.import_module(generator_name)
        eval_name = {'Omni': 'evaluate_model_emb_hybrid', 'GME': 'evaluate_model_emb_hybrid_gme', 'BGE': 'evaluate_model_emb_hybrid_bge'}[args.backend]
        evaluator = importlib.import_module(eval_name)
        csv_path = args.work_dir / 'items.csv'
        pd.DataFrame([{'id': i, 'name': color, 'description': f'A {color} book cover'}
                      for i, color in enumerate(['red', 'green', 'blue'])]).to_csv(csv_path, index=False)
        output = args.work_dir / 'embeddings'
        output.mkdir(exist_ok=True)
        prefix = (model, processor) if args.backend == 'Omni' else (wrapper,)
        with torch.no_grad():
            text = generator.generate_text_embeddings(*prefix, csv_file=str(csv_path), batch_size=2, output_dir=str(output))
            image = generator.generate_image_embeddings(*prefix, image_dir=str(images), batch_size=2, output_dir=str(output))
            fused = generator.generate_fused_embeddings(*prefix, csv_file=str(csv_path), image_dir=str(images), batch_size=2, output_dir=str(output))
        for name, pair in [('text', text), ('image', image), ('fused', fused)]:
            assert pair is not None and len(pair[0]) == len(pair[1]) == 3, f'{name}: incomplete embeddings'
            assert np.isfinite(np.vstack(pair[0])).all()
        index, matrix = evaluator.build_faiss_index(fused[0])
        report = evaluator.evaluate_model([{'id': m['id'], 'query': 'smoke'} for m in fused[1]],
                                         matrix.copy(), list(range(3)), fused[1], index)
        assert report['processed_samples'] == 3 and report['overall_performance']['Hit@1'] == 1.0, report
        # Check the first stage's serialized embedding input and similarity search.
        from data_preparation import UnsupervisedDataPreparation
        prep = UnsupervisedDataPreparation(embeddings_dir=str(output), target_data_count=1,
                                          initial_query_batch=3, output_file=str(args.work_dir / 'pairs.json'))
        similarity = prep.compute_similarity_matrix()
        assert np.isclose(similarity[0, 0], 1, atol=1e-5)
        return {'embeddings_per_modality': 3, 'self_retrieval_hit_at_1': 1.0}


    check('embedding_export_and_faiss', generation_and_retrieval_test)

    def preparation_test():
        from data_preparation import UnsupervisedDataPreparation
        from data_preparation_enhance import ModelComparisonDataPreparation
        folder = args.work_dir / 'selection_fixture'
        folder.mkdir(exist_ok=True)
        rng = np.random.default_rng(42)
        fixture_count = 24 if args.backend == 'BGE' else 16
        vectors = rng.normal(size=(fixture_count, 64)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        for kind in ['text', 'image']:
            entries = [{'type': kind, 'id': str(i), 'text': f'Item {i}',
                        'path': str(images / f'{i % 3}.png')} for i in range(fixture_count)]
            with (folder / f'{kind}_embeddings.pkl').open('wb') as out:
                pickle.dump(list(vectors), out)
            (folder / f'{kind}_metadata.json').write_text(json.dumps(entries))
        prep = UnsupervisedDataPreparation(embeddings_dir=str(folder), target_data_count=2,
            initial_query_batch=4, pos_similarity_threshold=0.85, neg_similarity_threshold=0.8,
            neg_similarity_threshold_lower=-1, output_file=str(folder / 'stage1.json'))
        pairs = prep.run_pipeline()
        assert len(pairs) >= 2 and all(x['positive_samples'] and x['negative_samples'] for x in pairs)
        empty = UnsupervisedDataPreparation(embeddings_dir=str(folder), target_data_count=1,
            initial_query_batch=32, pos_similarity_threshold=1.1, output_file=str(folder / 'empty.json'))
        assert empty.run_pipeline() == [], 'No candidates must yield an empty result, not crash'
        enhanced = ModelComparisonDataPreparation(base_model_path='unused', finetuned_model_path='unused',
            base_model_embeddings_dir=str(folder), finetuned_model_embeddings_dir=str(folder),
            image_dir=str(images), batch_size=4, selection_count=2, output_file=str(folder / 'stage2.json'))
        enhanced.load_embeddings()
        enhanced.build_faiss_indices()
        _, _, base_results, tuned_results = enhanced.retrieve_with_models(0, 'text')
        assert len(base_results) == len(tuned_results) == fixture_count, 'FAISS padding leaked into candidates'
        assert all(r['idx'] >= 0 for r in tuned_results)
        pairs2 = enhanced.run_pipeline(num_batches=1)
        assert len(pairs2) == 2 and all(x['positive_samples'] and x['negative_samples'] for x in pairs2)
        return {'stage1_pairs': len(pairs), 'stage2_pairs': len(pairs2), 'empty_candidates': 'handled'}

    check('two_stage_data_preparation', preparation_test)
    report = {'backend': args.backend, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'transformers': transformers.__version__,
              'parameters': sum(p.numel() for p in model.parameters()), 'results': results,
              'peak_gpu_memory_mb': torch.cuda.max_memory_allocated() / 1024**2}
    (args.work_dir / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    sys.exit(any(x['status'] != 'pass' for x in results))


if __name__ == "__main__":
    main()
