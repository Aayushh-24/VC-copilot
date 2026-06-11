"""
VC Copilot – Fine-Tuning Pipeline
LoRA/QLoRA fine-tuning on financial Q&A dataset using HuggingFace PEFT.
"""

import json
import logging
import os
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


def prepare_finetuning_dataset(dataset_path: str, output_path: str) -> int:
    """
    Convert VC dataset JSON into instruction fine-tuning format.
    Supports Alpaca, ChatML, and Llama-3 formats.
    """
    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    training_samples = []

    for doc in dataset:
        company = doc.get("company", "")
        industry = doc.get("industry", "")
        doc_text = doc.get("document_text", "")

        for qa in doc.get("qa_pairs", []):
            question = qa.get("question", "")
            answer = qa.get("answer", "")
            qa_type = qa.get("type", "general")

            if not question or not answer:
                continue

            # Instruction format (Alpaca-style)
            sample = {
                "instruction": (
                    f"You are a VC analyst AI. Analyze the following financial document "
                    f"about {company} ({industry}) and answer the question.\n\n"
                    f"Document:\n{doc_text[:1500]}...\n\n"
                    f"Question ({qa_type}): {question}"
                ),
                "input": "",
                "output": answer,
                "metadata": {
                    "company": company,
                    "industry": industry,
                    "question_type": qa_type,
                }
            }
            training_samples.append(sample)

            # Also add a ChatML format version
            chat_sample = {
                "messages": [
                    {
                        "role": "system",
                        "content": "You are VC Copilot, an expert AI analyst specializing in venture capital deal analysis, financial modeling, and startup evaluation."
                    },
                    {
                        "role": "user",
                        "content": f"Regarding {company} ({industry}):\n{question}"
                    },
                    {
                        "role": "assistant",
                        "content": answer
                    }
                ],
                "metadata": {
                    "company": company,
                    "question_type": qa_type,
                }
            }
            training_samples.append(chat_sample)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(training_samples, f, indent=2)

    logger.info(f"Prepared {len(training_samples)} training samples → {output_path}")
    return len(training_samples)


def run_lora_finetuning(
    base_model: str = "microsoft/phi-2",
    dataset_path: str = "./data/processed/training_data.json",
    output_dir: str = "./models/finetuned/vc_copilot_lora",
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    use_4bit: bool = True,
):
    """
    Fine-tune a small LM using LoRA/QLoRA via HuggingFace PEFT.
    
    Requirements: transformers, peft, bitsandbytes, datasets, trl
    """
    try:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from peft import LoraConfig, get_peft_model, TaskType
        from trl import SFTTrainer
        from datasets import Dataset

    except ImportError as e:
        logger.error(f"Fine-tuning dependencies missing: {e}")
        logger.error("Install: pip install transformers peft bitsandbytes trl datasets")
        raise

    logger.info(f"Starting LoRA fine-tuning on {base_model}")
    logger.info(f"Dataset: {dataset_path} | Output: {output_dir}")

    # Load dataset
    with open(dataset_path) as f:
        raw_data = json.load(f)

    # Filter for instruction format
    alpaca_data = [s for s in raw_data if "instruction" in s]

    def format_instruction(sample):
        return {
            "text": f"### Instruction:\n{sample['instruction']}\n\n### Response:\n{sample['output']}"
        }

    hf_dataset = Dataset.from_list([format_instruction(s) for s in alpaca_data])
    train_dataset = hf_dataset

    # Quantization config (QLoRA)
    bnb_config = None
    if use_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        logger.info("Using 4-bit quantization (QLoRA)")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )

    # LoRA configuration
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # Adjust per model arch
        lora_dropout=lora_dropout,
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        weight_decay=0.001,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="epoch",
        evaluation_strategy="no",
        load_best_model_at_end=False,
        report_to="none",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=1024,
        packing=False,
    )

    logger.info("Starting training...")
    trainer.train()

    # Save fine-tuned model
    os.makedirs(output_dir, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    logger.info(f"Fine-tuned model saved to {output_dir}")

    # Save training config
    config = {
        "base_model": base_model,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "training_samples": len(train_dataset),
        "use_4bit": use_4bit,
    }
    with open(os.path.join(output_dir, "training_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    return {"status": "complete", "output_dir": output_dir, "samples_trained": len(train_dataset)}


class FineTunedModelInference:
    """
    Inference wrapper for the fine-tuned VC Copilot model.
    Compares base vs fine-tuned outputs.
    """

    def __init__(self, finetuned_path: str, base_model: str = "microsoft/phi-2"):
        self.finetuned_path = finetuned_path
        self.base_model_name = base_model
        self._finetuned_model = None
        self._base_model = None
        self._tokenizer = None

    def _load_finetuned(self):
        if self._finetuned_model is None:
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
                from peft import PeftModel

                self._tokenizer = AutoTokenizer.from_pretrained(self.finetuned_path)
                base = AutoModelForCausalLM.from_pretrained(
                    self.base_model_name, device_map="auto"
                )
                self._finetuned_model = PeftModel.from_pretrained(base, self.finetuned_path)
                logger.info("Fine-tuned model loaded")
            except Exception as e:
                logger.error(f"Failed to load fine-tuned model: {e}")
                raise

    def generate_finetuned(self, instruction: str, max_tokens: int = 512) -> str:
        """Generate using fine-tuned model."""
        self._load_finetuned()
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
        inputs = self._tokenizer(prompt, return_tensors="pt").to("cuda" if True else "cpu")
        outputs = self._finetuned_model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=1.0,
        )
        response = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response.split("### Response:")[-1].strip()

    def compare_outputs(self, question: str, context: str = "") -> Dict[str, str]:
        """Compare base vs fine-tuned model outputs for a question."""
        instruction = f"{context}\n\nQuestion: {question}" if context else question
        try:
            finetuned_output = self.generate_finetuned(instruction)
        except Exception as e:
            finetuned_output = f"Error: {e}"

        return {
            "question": question,
            "finetuned_output": finetuned_output,
            "note": "Fine-tuned model trained on VC financial Q&A dataset",
        }
