import sys
import torch
import json
import os
import logging
import numpy as np
import torch.distributed as dist
from datasets import load_from_disk
from transformers import (
    Seq2SeqTrainingArguments,
    TrainerState,
    HfArgumentParser, 
    AutoConfig,
    AutoProcessor,
    AutoModel,
    set_seed,
)
from transformers.trainer import TRAINER_STATE_NAME
from accelerate.logging import get_logger
from legato.config import DataArguments, ModelArguments
from legato.models import LegatoConfig, LegatoModel, LegatoSegmentProcessor
from legato.trainer import LegatoTrainer
from legato.metrics import compute_error_rates
from utils.segment_dataset import get_segment_datasets
from transformers.models.mllama.processing_mllama import (
    get_cross_attention_token_mask,
    convert_sparse_cross_attention_mask_to_dense
)
from transformers.feature_extraction_utils import BatchFeature

def main():
    parser = HfArgumentParser((Seq2SeqTrainingArguments, DataArguments, ModelArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        training_args, data_args, model_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        training_args, data_args, model_args = parser.parse_args_into_dataclasses()

    set_seed(training_args.seed)

    logging.basicConfig(level=training_args.log_level.upper(), format='[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s')
    logger = get_logger(__name__)

    torch.set_float32_matmul_precision('high')
    if training_args.torch_compile:
        # Increase the cache size limit to avoid recompilation
        # Large RAM usage may occur if the cache size is too large
        torch._dynamo.config.cache_size_limit = 256

    #### Load dataset
    train_dataset, val_dataset, test_dataset = get_segment_datasets(data_args.dataset_path)

    #### Load model and tokenizer
    set_seed(training_args.seed)

    if model_args.pretrained_model:
        model = AutoModel.from_pretrained(model_args.pretrained_model)
    else:
        config = AutoConfig.from_pretrained(model_args.model_config)
        config._attn_implementation = "sdpa"
        config.torch_dtype = torch.bfloat16
        config.vision_config.torch_dtype = torch.bfloat16
        config.text_config.torch_dtype = torch.bfloat16
        model = LegatoModel(config)

    processor = LegatoSegmentProcessor.from_pretrained("tokenizers/legato-bytes-v4096")
    tokenizer = processor.tokenizer

    # def get_metric_target(examples):
    #     return {
    #         'label_ids': processor(text=examples['transcription'], add_special_tokens=False, verbose=False, truncation=False)['input_ids'],
    #     }

    # if not training_args.do_predict:
    #     metric_targets = dataset['val'].map(
    #         get_metric_target, 
    #         remove_columns=dataset['val'].column_names,
    #         num_proc=training_args.dataloader_num_workers, 
    #         batched=True
    #     ).to_dict()
    # else:
    #     metric_targets = dataset['test'].map(
    #         get_metric_target, 
    #         remove_columns=dataset['test'].column_names,
    #         num_proc=training_args.dataloader_num_workers, 
    #         batched=True
    #     ).to_dict() if 'transcription' in dataset['test'].column_names else None

    # We don't predict image tokens or padding tokens
    tokens_to_mask = torch.tensor([*tokenizer.additional_special_tokens_ids, tokenizer.pad_token_id])
    # all_special_tokens = torch.tensor([tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id, *tokenizer.additional_special_tokens_ids, 0])
    # abc_tokens = torch.tensor([token_id for token_id in tokenizer.get_vocab().values() if token_id not in all_special_tokens])
    tokenizer.truncation_side = 'left'
    image_token_id = tokenizer.convert_tokens_to_ids('<|image|>')

    def collate_fn(examples):
        # data = {}

        # text_kwargs = {
        #     "truncation": True,
        #     "padding": "max_length",
        #     "return_tensors": 'pt',
        #     "return_token_type_ids": False,
        # }

        # image_kwargs = {'max_image_tiles': 4}

        # image_features = processor.image_processor([example['image'] for example in examples], **image_kwargs)
        # num_tiles = image_features.pop("num_tiles")
        # data.update(image_features)
        # n_images_in_images = [0] * len(examples)
        # if num_tiles is not None:
        #     n_images_in_images = [len(num_tile) for num_tile in num_tiles]

        # text = []
        # for n_images, example in zip(n_images_in_images, examples):
        #     tgt = processor.tokenizer.encode(example['target'], add_special_tokens=False, truncation=False, verbose=False)
        #     if len(tgt) + n_images + 3 > 2048:
        #         example['target'] = example['target'][:2048]
        #     text.append(
        #         ((example['prefix'] + processor.bos_token) if example['prefix'] else "") +
        #         ((processor.image_token * n_images + processor.bos_token) if n_images > 0 else "")
        #         + example['target']
        #     )

        # encoding = processor.tokenizer(text,  **text_kwargs)
        # data.update(encoding)
        # if data['input_ids'].shape[1] != 2048:
        #     breakpoint()

        # cross_attention_token_mask = [
        #     get_cross_attention_token_mask(token_ids, processor.image_token_id) for token_ids in encoding["input_ids"]
        # ]
        # cross_attention_mask = convert_sparse_cross_attention_mask_to_dense(
        #     cross_attention_token_mask,
        #     num_tiles=num_tiles,
        #     max_num_tiles=processor.image_processor.max_image_tiles,
        #     length=max(len(input_ids) for input_ids in encoding["input_ids"]),
        # )
        # data["cross_attention_mask"] = cross_attention_mask
        # outputs = BatchFeature(data=data, tensor_type='pt')
        outputs = processor(
            images=[example['image'] for example in examples],
            text=[example['target'] for example in examples],
            prefixes=[example['prefix'] for example in examples],
            padding=True,
            truncation=True,
            return_tensors='pt'
        )
        img_token_idx = (outputs['input_ids'] == image_token_id).long().argmax(dim=-1)
        mask = torch.arange(outputs['input_ids'].shape[1]).repeat(outputs['input_ids'].shape[0], 1) <= img_token_idx.unsqueeze(-1)
        outputs['labels'] = outputs['input_ids'].clone().masked_fill(
            mask, -100
        ) 

        for key in outputs:
            if key == 'pixel_values' or key == 'aspect_ratio_ids' or key == 'aspect_ratio_mask':
                continue
            if outputs[key].shape[1] > 2048:
                print(key)
                breakpoint()
        assert (outputs['input_ids'] == image_token_id).any(dim=-1).all(), f"Image tokens are not masked {outputs['input_ids'].tolist()}"
        return outputs

    # special_tokens = [tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id, -100]
    # def remove_special_tokens(array):
    #     masks = np.isin(array, special_tokens, invert=True)
    #     return [a[mask] for a, mask in zip(array, masks)]

    # def metric_fn(p):
    #     preds = remove_special_tokens(p.predictions)
    #     results = [compute_error_rates(
    #         tokenizer, training_args.dataloader_num_workers, *metric_targets.values(), preds
    #     )] if training_args.process_index == 0 else [None]
    #     dist.broadcast_object_list(results, src=0)
    #     return results[0]

    trainer = LegatoTrainer(
        model=model,
        args=training_args,
        data_collator=collate_fn,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        # compute_metrics=metric_fn
    )

    def _unwrap_and_save_model(trainer, output_dir):
        if trainer.is_world_process_zero():
            logger.info("Unwrapping the model...")
            unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
            logger.info("Model unwrapped.")
            unwrapped_model.save_pretrained(output_dir)
            processor.save_pretrained(output_dir)
            logger.info(f"Model and Processor saved. to {output_dir}")

    #### Train
    if training_args.do_train:
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)

    #### Evaluate
    if training_args.do_eval:
        if not training_args.do_train and not model_args.pretrained_model: # if no training is done and no pretrained model is provided, evaluate all checkpoints
            ckpts = [ckpt for ckpt in os.listdir(training_args.output_dir) if ckpt.startswith("checkpoint")]
            assert len(ckpts) > 0, f"No checkpoints found in {training_args.output_dir}"
            best_ckpt, best_result = None, None
            for ckpt in sorted(ckpts):
                logger.info(f"Evaluating checkpoint {ckpt}...")
                trainer._load_from_checkpoint(os.path.join(training_args.output_dir, ckpt))
                trainer.state = TrainerState.load_from_json(os.path.join(training_args.output_dir, ckpt, TRAINER_STATE_NAME))
                trainer.state.init_training_references(trainer, trainer.state.max_steps, trainer.state.num_train_epochs, None)
                trainer._load_callback_state()
                result = trainer.evaluate()
                if best_result is None or result['eval_SER'] < best_result['eval_SER']:
                    best_result, best_ckpt = result, ckpt
                trainer.log_metrics("eval", result)

            logger.info(f"Best checkpoint: {best_ckpt}")
            trainer._load_from_checkpoint(os.path.join(training_args.output_dir, best_ckpt))

        else:
            best_result = trainer.evaluate()

        _unwrap_and_save_model(trainer, training_args.output_dir)
        final_val_results = {k.replace("eval_", "eval_best_"): v for k, v in best_result.items() if k.startswith("eval_")}
        trainer.log_metrics("best eval", final_val_results)
        trainer.log(final_val_results)

    #### Predict
    if training_args.do_predict:
        outputs = trainer.predict(dataset['test'])

        if trainer.is_world_process_zero():
            abc_outputs = processor.batch_decode(outputs.predictions, skip_special_tokens=True)
            preds = remove_special_tokens(outputs.predictions)
            with open(os.path.join(training_args.output_dir, "test_predictions.json"), "w") as f:
                json.dump({'abc_transcription': abc_outputs, 'tokens': [p.tolist() for p in preds]}, f)

            if metric_targets:
                results = compute_error_rates(
                    tokenizer, training_args.dataloader_num_workers, *metric_targets.values(), preds
                )
                trainer.log_metrics("test", results)
    

if __name__ == "__main__":
    try:
        main()
    finally:
        # Cleanup distributed process group
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()

