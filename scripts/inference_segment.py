import torch
import argparse
import os
import json
import numpy as np
from tqdm import tqdm
from datasets import load_from_disk
from PIL import Image
from legato.models import LegatoModel, LegatoSegmentProcessor
from transformers import AutoProcessor, GenerationConfig
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.mllama.processing_mllama import (
    get_cross_attention_token_mask,
    convert_sparse_cross_attention_mask_to_dense
)
from utils.merge_abc import merge_abc
import torch.multiprocessing as mp
from functools import partial

# --- Global placeholders for worker processes ---
worker_model = None
worker_processor = None
worker_gen_config = None
worker_loaded_gpu_id = None
# -----------------------------------------------

def remove_special_tokens(arrays, special_tokens):
    outputs = []
    for array in arrays:
        outputs.append([tok for tok in array if tok not in special_tokens])
    return outputs

def process_item_on_gpu(item, gpu_id, model_path, processor_path, beam_size, fp16):
    """
    Process a single item on a specific GPU using cached worker resources.
    """
    global worker_model, worker_processor, worker_gen_config, worker_loaded_gpu_id
    
    device = f"cuda:{gpu_id}"

    # --- Lazy Initialization: Load model only if not already loaded on this worker ---
    if worker_model is None or worker_loaded_gpu_id != gpu_id:
        print(f"Initializing model on {device} (Worker PID: {os.getpid()})...")
        
        # Load Model
        _model = LegatoModel.from_pretrained(model_path)
        _model = _model.to(device)
        if fp16:
            _model = _model.half()
        worker_model = _model
        
        # Load Processor
        worker_processor = LegatoSegmentProcessor.from_pretrained(processor_path)
        
        # Setup Generation Config
        worker_gen_config = GenerationConfig(
            max_length=2048, 
            num_beams=beam_size, 
            repetition_penalty=1.1
        )
        
        worker_loaded_gpu_id = gpu_id

    # --- Use the cached global variables ---
    local_model = worker_model
    processor = worker_processor
    generation_config = worker_gen_config
    
    # processor.tokenizer.truncation_side = 'left'
    predicted = []
    
    # ... [Rest of your logic remains exactly the same] ...
    for image_path in item['image_paths']:
        prefix = ''.join(predicted)
        image_path = '/'.join(image_path.split('/')[:-2] + image_path.split('/')[-1:])
        img = Image.open(image_path)

        inputs = processor(
            images=[img],
            prefixes=[prefix],
            return_tensors='pt',
            padding=True,
            truncation=True,
        )

        # Move inputs to the specified device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            outputs = local_model.generate(
                **inputs, 
                generation_config=generation_config, 
                use_model_defaults=False
            )

        generated_tokens = outputs[0][len(inputs["input_ids"][0]):]
        predicted.append(processor.tokenizer.decode(generated_tokens, skip_special_tokens=True))
    
    try:
        merged_prediction = merge_abc(predicted)
    except:
        merged_prediction = ''.join(predicted)
    
    return predicted, merged_prediction

def process_chunk(args_tuple):
    """
    Process a chunk of items on a specific GPU.
    args_tuple: (gpu_id, chunk_items, start_idx, model_path, processor_path, beam_size, fp16)
    Returns list of (predicted, merged_prediction) tuples.
    """
    gpu_id, chunk_items, start_idx, model_path, processor_path, beam_size, fp16 = args_tuple
    
    print(f"GPU {gpu_id}: Processing items {start_idx} to {start_idx + len(chunk_items) - 1} ({len(chunk_items)} items)")
    
    chunk_results = []
    for item in tqdm(chunk_items, desc=f"GPU {gpu_id}"):
        predicted, merged_prediction = process_item_on_gpu(
            item, gpu_id, model_path, processor_path, 
            beam_size, fp16
        )
        chunk_results.append((predicted, merged_prediction))
    
    return chunk_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference script for Legato model. Output to standard output.")
    parser.add_argument("--model_path", type=str, default="guangyangmusic/legato", help="Path to the trained model")
    parser.add_argument("--processor_path", type=str, default=None, help="Path to the processor (tokenizer)")
    parser.add_argument("--image_path", type=str, required=True, help="Path to the input image or directory containing images for inference")
    parser.add_argument("--output_path", type=str, default=None, help="Path to save the predictions")
    parser.add_argument("--beam_size", type=int, default=10, help="Beam size for generation")
    parser.add_argument("--fp16", action='store_true', help="Use fp16 precision for inference")
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs to use for parallel processing. Each GPU will process one item at a time.")

    args = parser.parse_args()

    if args.processor_path is None:
        args.processor_path = args.model_path

    args.image_path = os.path.abspath(args.image_path)

    # Load the image and process it
    dataset = load_from_disk(args.image_path)
    dataset = dataset['test']

    all_predictions = []
    merged_predictions = []

    # Multi-GPU parallel processing
    # Split dataset into chunks, each process handles one chunk
    mp.set_start_method('spawn', force=True)
    items = list(dataset)
    total_items = len(items)
    
    # Calculate chunk size for each GPU
    chunk_size = (total_items + args.num_gpus - 1) // args.num_gpus  # Ceiling division
    
    # Split items into chunks and prepare arguments for each GPU
    chunks = []
    for gpu_id in range(args.num_gpus):
        start_idx = gpu_id * chunk_size
        end_idx = min(start_idx + chunk_size, total_items)
        chunk_items = items[start_idx:end_idx]
        
        if len(chunk_items) > 0:  # Only add non-empty chunks
            chunks.append((
                gpu_id, chunk_items, start_idx,
                args.model_path, args.processor_path, 
                args.beam_size, args.fp16
            ))
    
    # Distribute chunks across GPUs
    with mp.Pool(processes=args.num_gpus) as pool:
        chunk_results_list = pool.map(process_chunk, chunks)
    
    # Flatten and collect results (maintain original order)
    for chunk_results in chunk_results_list:
        for predicted, merged_prediction in chunk_results:
            all_predictions.append(predicted)
            merged_predictions.append(merged_prediction)
    if args.output_path is None:
        args.output_path = os.path.dirname(args.image_path) 

    if os.path.isdir(args.output_path):
        output_file = os.path.join(args.output_path, f"{os.path.basename(args.image_path).split('.')[0]}_{args.model_path.replace('/', '_')}_abc.json")
    else:
        output_file = args.output_path
    with open(output_file, "w") as f:
        json.dump({'abc_transcription': merged_predictions, 'segments_transcription': all_predictions}, f)

    print("Inference completed. Output saved to:", output_file)
