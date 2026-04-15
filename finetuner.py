# =============================================================================
# finetuner.py — Unit 4: Fine-Tuning Pipeline (PEFT / LoRA)
# =============================================================================
# This module demonstrates how a base LLaMA-class model can be fine-tuned
# on legal compliance datasets using Parameter-Efficient Fine-Tuning (PEFT)
# with Low-Rank Adaptation (LoRA). In the production system, RAG is preferred
# for factual grounding; fine-tuning is used to adapt the model's "tone" and
# "vocabulary" to the EU AI Act's legal register.
# =============================================================================

import os
import json

# ---------------------------------------------------------------------------
# 1. LEGAL COMPLIANCE TRAINING DATA
#    Synthetic instruction-response pairs built from EU AI Act terminology.
#    In a real setting, this would be a curated dataset of legal Q&A pairs.
# ---------------------------------------------------------------------------
LEGAL_TRAINING_SAMPLES = [
    {
        "instruction": "Classify the risk level of a real-time biometric identification system deployed in public spaces.",
        "response": (
            "Under Article 5 of the EU AI Act, real-time remote biometric identification systems used in publicly "
            "accessible spaces are classified as Prohibited/Unacceptable Risk. Such systems are banned except in "
            "narrow law-enforcement exceptions under judicial authorization."
        ),
    },
    {
        "instruction": "What compliance obligations apply to a hiring algorithm that scores CVs for recruitment?",
        "response": (
            "A hiring algorithm is classified as High Risk under Annex III of the EU AI Act. It requires: "
            "(1) a conformity assessment, (2) technical documentation, (3) human oversight mechanisms, "
            "(4) transparency to candidates, and (5) registration in the EU AI database before deployment."
        ),
    },
    {
        "instruction": "Is a chatbot that recommends tourist attractions considered High Risk under the EU AI Act?",
        "response": (
            "No. A tourist recommendation chatbot falls under the Limited Risk category. "
            "Its primary obligation is transparency: users must be informed they are interacting with an AI system. "
            "No conformity assessment or technical documentation is mandated under the EU AI Act for this category."
        ),
    },
    {
        "instruction": "Describe the mitigation steps required for a credit scoring AI system.",
        "response": (
            "A credit scoring system is High Risk (Annex III). Required mitigations include: "
            "(1) explainability mechanisms (users have the right to an explanation), "
            "(2) regular bias audits across demographic groups, "
            "(3) human review of adverse decisions, "
            "(4) data governance policies to prevent discriminatory inputs, "
            "and (5) maintaining detailed audit logs for regulatory inspection."
        ),
    },
    {
        "instruction": "What is the penalty for deploying a prohibited AI system in the EU?",
        "response": (
            "Under Article 99 of the EU AI Act, deploying a prohibited AI system (Article 5 violations) "
            "carries a maximum fine of EUR 35,000,000 or 7% of total worldwide annual turnover, "
            "whichever is higher. Penalties are enforced by national market surveillance authorities."
        ),
    },
    {
        "instruction": "Explain the transparency requirements for AI systems generating deepfake content.",
        "response": (
            "Deepfake-generating AI falls under the Limited Risk category. "
            "Article 50 mandates clear disclosure that the content is AI-generated or manipulated. "
            "This applies to text, audio, image, and video content. Failure to disclose constitutes a "
            "transparency violation punishable by fines up to EUR 15,000,000 or 3% of global turnover."
        ),
    },
]


# ---------------------------------------------------------------------------
# 2. DEMO MODE (Preview without full training)
#    Called from main.py to display the fine-tuning rationale in the report.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
def run_finetuning(model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
    """
    Full fine-tuning pipeline:
      1. Load base model and tokenizer.
      2. Prepare for PEFT training.
      3. Apply LoRA adapters.
      4. Train on EU AI Act samples.
      5. Save the LoRA adapters.

    Args:
        model_name: HuggingFace model identifier. Defaults to TinyLlama
                    for CPU-safe demonstration. Replace with
                    'meta-llama/Meta-Llama-3-8B' for production.
    """
    from datasets import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling,
    )
    from peft import (
        LoraConfig,
        get_peft_model,
        TaskType,
        prepare_model_for_kbit_training,
    )

    # ---------------------------------------------------------------------------
    # LORA CONFIGURATION (Local scope)
    # ---------------------------------------------------------------------------
    LORA_CONFIG = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,                       # Rank of the low-rank matrices
        lora_alpha=16,             # Scaling factor for LoRA weights
        lora_dropout=0.05,         # Dropout for regularization
        target_modules=[           # Inject LoRA into these attention projections
            "q_proj",
            "v_proj",
        ],
        bias="none",
    )

    # ---------------------------------------------------------------------------
    # TRAINING ARGUMENTS (Local scope)
    # ---------------------------------------------------------------------------
    TRAINING_ARGS = TrainingArguments(
        output_dir="./lora_eu_ai_act_output",
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=False,                # Set to True on CUDA GPU
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",          # Disable WandB/TensorBoard for demo
        remove_unused_columns=False,
    )

    print(f"\n🔧 Loading base model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        load_in_8bit=False,    # Set True for 8-bit quantization on GPU
    )

    # Prepare model for PEFT (disables dropout in base layers)
    model = prepare_model_for_kbit_training(model)

    # Apply LoRA adapters on top of the frozen base model
    model = get_peft_model(model, LORA_CONFIG)
    model.print_trainable_parameters()

    print("\n📚 Building legal compliance training dataset...")
    
    # Setup dataset building inline
    PROMPT_TEMPLATE = (
        "### Instruction:\n{instruction}\n\n"
        "### Response:\n{response}"
    )

    def build_dataset(samples: list) -> Dataset:
        formatted = [
            {"text": PROMPT_TEMPLATE.format(**s)} for s in samples
        ]
        return Dataset.from_list(formatted)

    dataset = build_dataset(LEGAL_TRAINING_SAMPLES)

    def tokenize(sample):
        return tokenizer(
            sample["text"],
            truncation=True,
            padding="max_length",
            max_length=512,
        )

    tokenized = dataset.map(tokenize, batched=False)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,             # Causal LM (not masked)
    )

    trainer = Trainer(
        model=model,
        args=TRAINING_ARGS,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    print("\n🚀 Starting LoRA fine-tuning on EU AI Act legal data...")
    trainer.train()

    # Save only the LoRA adapter weights (lightweight, ~10–100 MB)
    adapter_path = "./lora_eu_ai_act_adapter"
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)

    print(f"\n✅ Fine-tuning complete. LoRA adapters saved to: {adapter_path}")
    return adapter_path


# ---------------------------------------------------------------------------
# 6. DEMO MODE (Preview without full training)
#    Called from main.py to display the fine-tuning rationale in the report.
# ---------------------------------------------------------------------------
def get_finetuning_rationale() -> dict:
    """
    Returns a summary of the fine-tuning approach for reporting purposes.
    Used when full training is skipped (resource constraints).
    """
    return {
        "approach": "PEFT with LoRA (Low-Rank Adaptation)",
        "base_model": "TinyLlama-1.1B-Chat (demo) / Meta-Llama-3-8B (production)",
        "training_samples": len(LEGAL_TRAINING_SAMPLES),
        "target_modules": ["q_proj", "v_proj"],
        "lora_rank": 8,
        "lora_alpha": 16,
        "epochs": 3,
        "rationale": (
            "RAG is preferred for factual legal grounding to prevent hallucination. "
            "LoRA fine-tuning adapts the model's output register to produce formally "
            "structured EU AI Act compliance language, improving tone consistency across reports."
        ),
        "dataset_type": "Synthetic EU AI Act instruction-response pairs",
    }


# ---------------------------------------------------------------------------
# 7. ENTRY POINT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  ReguGuard — Unit 4: PEFT/LoRA Fine-Tuning Module")
    print("=" * 60)
    choice = input(
        "\nChoose mode:\n"
        "  [1] Show fine-tuning rationale (no GPU required)\n"
        "  [2] Run full fine-tuning (requires internet + compute)\n"
        "Enter choice (1/2): "
    ).strip()

    if choice == "2":
        run_finetuning()
    else:
        rationale = get_finetuning_rationale()
        print("\n📋 Fine-Tuning Rationale:\n")
        for k, v in rationale.items():
            print(f"  {k:>20}: {v}")
