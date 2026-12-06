import torch
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from qwen_omni_utils import process_mm_info

def generate_embeddings_batch(model, processor, messages, batch=False):
    if not batch:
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
    else:
        batch_size = len(messages)
        batch_text_inputs = []
        batch_audio_inputs = []
        batch_image_inputs = []
        batch_video_inputs = []
        
        for msg in messages:
            rendered = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            text = (rendered if isinstance(rendered, str) else rendered[0]) + "<|endoftext|>"
            audio_input, image_input, video_input = process_mm_info(msg, use_audio_in_video=False)
            batch_text_inputs.append(text)
            batch_audio_inputs.extend(audio_input if audio_input else [])
            batch_image_inputs.extend(image_input if image_input else [])
            batch_video_inputs.extend(video_input if video_input else [])
            
        inputs = processor(
            text=batch_text_inputs,
            audio=batch_audio_inputs if batch_audio_inputs else None,
            images=batch_image_inputs if batch_image_inputs else None,
            videos=batch_video_inputs if batch_video_inputs else None,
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
        
        return reps

def text_message_template(text):
    return [{'role': 'user', 'content': [{'type': 'text', 'text': text}]}]

def batch_text_message_template(texts):
    return [[{'role': 'user', 'content': [{'type': 'text', 'text': text}]}] for text in texts]

def audio_message_template(audio):
    return [{'role': 'user', 'content': [{'type': 'audio', 'audio': audio}]}]

def image_message_template(image):
    return [{'role': 'user', 'content': [{'type': 'image', 'image': image}]}]

def batch_image_message_template(images):
    return [[{'role': 'user', 'content': [{'type': 'image', 'image': img}]}] for img in images]

def video_message_template(video):
    return [{'role': 'user', 'content': [{'type': 'video', 'video': video}]}]

def batch_video_message_template(videos):
    return [[{'role': 'user', 'content': [{'type': 'video', 'video': vid}]}] for vid in videos]