import torch
import json
import os
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from qwen_omni_utils import process_mm_info

def generate_embeddings(model, processor, messages):
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    texts = (rendered if isinstance(rendered, str) else rendered[0]) + "<|endoftext|>"
    audio_inputs, image_inputs, video_inputs = process_mm_info(messages, use_audio_in_video=False)
    inputs = processor(
        text=texts,
        audio=audio_inputs,
        images=image_inputs,
        videos=video_inputs,
        return_tensors="pt",
        padding="longest",
        use_audio_in_video=False,
    )
    inputs = inputs.to(model.device).to(model.dtype)

    cache_position = torch.arange(0, inputs['input_ids'].shape[1], device=model.device)
    inputs = model.prepare_inputs_for_generation(**inputs, use_cache=True, cache_position=cache_position)
    model_outputs = model(**inputs, return_dict=True, output_hidden_states=True)

    last_hidden_state = model_outputs.hidden_states[-1]
    positions = torch.arange(inputs["attention_mask"].shape[1], device=last_hidden_state.device)
    last_positions = positions.masked_fill(~inputs["attention_mask"].bool(), -1).max(dim=1).values
    reps = last_hidden_state[torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device), last_positions]
    reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
    
    reps = reps.squeeze(0)
    
    return reps

def text_message_template(text):
    return [{'role': 'user', 'content': [{'type': 'text', 'text': text}]}]

def audio_message_template(audio):
    return [{'role': 'user', 'content': [{'type': 'audio', 'audio': audio}]}]

def image_message_template(image):
    return [{'role': 'user', 'content': [{'type': 'image', 'image': image}]}]

def hybrid_message_template(text,image):
    return [{'role': 'user', 'content': [{'type': 'image', 'image': image},{'type': 'text', 'text': text}]}]

def video_message_template(video):
    return [{'role': 'user', 'content': [{'type': 'video', 'video': video}]}]

def extract_samples_by_query_idx(train_data_path, query_idx_list):
    if isinstance(train_data_path, str):
        with open(train_data_path, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
    else:
        train_data = train_data_path
        
    idx_to_sample = {sample.get('query_idx', -1): sample for sample in train_data}
    
    extracted_samples = []
    for idx in query_idx_list:
        if idx in idx_to_sample:
            extracted_samples.append(idx_to_sample[idx])
            
    print(f"Extracted {len(extracted_samples)} samples from training data, based on {len(query_idx_list)} query_idx")
    return extracted_samples
    

def extract_and_merge_low_loss_data(new_data_path, query_idx_path, output_path=None):
    with open(query_idx_path, 'r', encoding='utf-8') as f:
        low_loss_query_idxs = json.load(f)
        
    print(f"Loaded {len(low_loss_query_idxs)} low-loss sample query_idx")
    
    if isinstance(new_data_path, str):
        with open(new_data_path, 'r', encoding='utf-8') as f:
            new_data = json.load(f)
    else:
        new_data = new_data_path
        
    print(f"Loaded {len(new_data)} new training data entries")
    
    new_data_query_idxs = {item.get('query_idx', -1) for item in new_data}
    
    filtered_low_loss_query_idxs = [idx for idx in low_loss_query_idxs if idx not in new_data_query_idxs]
    
    low_loss_samples = extract_samples_by_query_idx(new_data_path, filtered_low_loss_query_idxs)
    
    print(f"Extracted {len(low_loss_samples)} non-duplicate low-loss samples (filtered {len(low_loss_query_idxs) - len(filtered_low_loss_query_idxs)} duplicate samples)")
    
    merged_data = new_data + low_loss_samples
    
    if output_path:
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(merged_data, f, ensure_ascii=False, indent=2)
            
        print(f"Merged data saved to: {output_path}")
    
    return merged_data