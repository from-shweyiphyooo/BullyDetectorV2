"""
finetune.py — BullyDetector V3 Fine-Tuning Script (Windows-compatible)
=======================================================================
Uses HuggingFace PEFT + TRL + bitsandbytes to fine-tune Llama 3.2 3B.
Works on Windows without triton or unsloth.

Your specs: RTX 3050 Laptop 4GB VRAM, 24GB RAM, CUDA 12.5

SETUP (run once in Anaconda Prompt):
-------------------------------------
    conda activate bully
    python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    python -m pip install transformers==5.5.0 peft trl datasets bitsandbytes accelerate

RUN:
----
    conda activate bully
    cd C:\\BullyDetectorV2
    python finetune.py
"""

import json
import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent          # C:\BullyDetectorV2
DATASET_DIR = BASE_DIR / "bullying_dataset"
OUTPUT_DIR  = str(BASE_DIR / "model_output")
OUTPUT_GGUF = str(BASE_DIR / "model_output_gguf")

# ── Model ─────────────────────────────────────────────────────────────────────
# Llama 3.2 3B fits in 4GB GPU with 4-bit quantization (~2GB VRAM used)
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


# ── Step 1: Load and format dataset ──────────────────────────────────────────

def load_all_jsonl(dataset_dir: Path) -> list:
    examples = []
    for jsonl_file in sorted(dataset_dir.rglob("*.jsonl")):
        print(f"  Loading: {jsonl_file.relative_to(dataset_dir)}")
        with open(jsonl_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        examples.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"  ⚠ Skipping bad line: {e}")
    return examples


def format_example(example: dict) -> str:
    """
    Converts dataset entry into instruction-tuning format.
    This is the text the model learns from.
    """
    instruction = example.get("instruction", "").strip()
    input_text  = example.get("input", "").strip()
    output_text = example.get("output", "").strip()

    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{input_text}<|im_end|>\n"
        f"<|im_start|>assistant\n{output_text}<|im_end|>"
    )


# ── Step 2: Fine-tune ─────────────────────────────────────────────────────────

def run_finetuning():
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset

    print("=" * 60)
    print("  BullyDetector V3 — Fine-Tuning Script")
    print("  Model: Llama 3.2 3B Instruct (QLoRA, 4-bit)")
    print("  Mode:  Windows-compatible (no unsloth/triton)")
    print("=" * 60)

    # Check GPU
    if not torch.cuda.is_available():
        print("\nERROR: GPU not detected. Make sure torch+CUDA is installed.")
        print("Run: python -m pip install torch --index-url https://download.pytorch.org/whl/cu124")
        return

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"\n[GPU] {gpu_name} — {gpu_mem:.1f} GB VRAM detected\n")

    # ── 2a. Load dataset ───────────────────────────────────────────────────────
    print("[DATASET] Loading examples...")
    raw_examples = load_all_jsonl(DATASET_DIR)
    print(f"[DATASET] {len(raw_examples)} total examples loaded\n")

    if len(raw_examples) < 10:
        print("ERROR: Not enough training examples. Check your dataset folder.")
        return

    formatted = [{"text": format_example(ex)} for ex in raw_examples]
    dataset   = Dataset.from_list(formatted)

    # ── 2b. Load tokenizer ─────────────────────────────────────────────────────
    print(f"[MODEL] Loading tokenizer: {MODEL_NAME}")
    print("[MODEL] First run will download ~6GB from HuggingFace — be patient\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── 2c. Load model in 4-bit (fits in 4GB GPU) ─────────────────────────────
    bnb_config = BitsAndBytesConfig(
        load_in_4bit              = True,
        bnb_4bit_quant_type       = "nf4",
        bnb_4bit_compute_dtype    = torch.float16,
        bnb_4bit_use_double_quant = False,  # Disabled to save VRAM
    )

    print(f"[MODEL] Loading model in 4-bit quantization...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config = bnb_config,
        device_map          = "auto",
        dtype               = torch.float16,
    )
    model.config.use_cache = False

    # ── 2d. Apply LoRA adapters ────────────────────────────────────────────────
    # LoRA = we only train small "adapter" layers, not the whole model
    # This is what makes fine-tuning possible on a 4GB GPU
    lora_config = LoraConfig(
        task_type    = TaskType.CAUSAL_LM,
        r            = 8,         # Reduced rank to save VRAM
        lora_alpha   = 16,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
        lora_dropout = 0.05,
        bias         = "none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # Shows how many params are being trained

    # ── 2e. Training config ───────────────────────────────────────────────────
    # Tuned for RTX 3050 4GB
    training_args = SFTConfig(
        output_dir                  = OUTPUT_DIR,
        num_train_epochs            = 3,
        per_device_train_batch_size = 1,    # 1 at a time — safe for 4GB GPU
        gradient_accumulation_steps = 16,   # Higher accumulation = less memory per step
        gradient_checkpointing      = True, # Saves memory — essential for 4GB GPU
        warmup_steps                = 10,
        learning_rate               = 2e-4,
        fp16                        = True,
        logging_steps               = 10,
        save_steps                  = 100,
        save_total_limit            = 2,
        optim                       = "paged_adamw_8bit",  # Memory-efficient optimizer
        weight_decay                = 0.01,
        lr_scheduler_type           = "cosine",
        seed                        = 42,
        report_to                   = "none",
        dataset_text_field          = "text",
        packing                     = False,
    )

    # ── 2f. Train ─────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model              = model,
        processing_class   = tokenizer,
        train_dataset      = dataset,
        args               = training_args,
    )

    print("\n[TRAINING] Starting fine-tuning...")
    print("[TRAINING] Estimated time: 20–60 minutes on RTX 3050\n")

    trainer.train()

    # ── 2g. Save ──────────────────────────────────────────────────────────────
    print(f"\n[SAVE] Saving model to: {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("  DONE! Fine-tuning complete.")
    print(f"  Saved to: {OUTPUT_DIR}")
    print()
    print("  To use in your detector code:")
    print("  from peft import PeftModel")
    print("  from transformers import AutoModelForCausalLM")
    print(f'  model = PeftModel.from_pretrained(base_model, "{OUTPUT_DIR}")')
    print("=" * 60)


# ── Step 3: Quick test ────────────────────────────────────────────────────────

def test_model():
    """Run a test transcript through the fine-tuned model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    print("\n[TEST] Loading fine-tuned model...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit           = True,
        bnb_4bit_quant_type    = "nf4",
        bnb_4bit_compute_dtype = torch.float16,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config = bnb_config,
        device_map          = "auto",
    )
    model     = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)

    TEST_TRANSCRIPT = (
        "Speaker 0: Nobody wants you in this group.\n"
        "Speaker 1: I just want to help with the project.\n"
        "Speaker 0: You always make things worse. Everyone agrees.\n"
        "Speaker 1: That's not fair.\n"
        "Speaker 0: Just leave us alone."
    )

    INSTRUCTION = (
        "You are a classroom safety AI. Analyze the following real-time microphone "
        "transcript from a 2-minute classroom or hallway interaction. Consider the full "
        "arc of the conversation: tone shifts, power dynamics, repetition of hostility, "
        "and whether aggression is sustained or targeted. Respond with a binary DECISION "
        "and a precise REASON citing specific moments from the transcript."
    )

    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"{INSTRUCTION}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n"
        f"{TEST_TRANSCRIPT}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens = 200,
            temperature    = 0.1,
            do_sample      = True,
            pad_token_id   = tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response.split("assistant")[-1].strip()

    print("\n[TEST RESULT]")
    print("-" * 40)
    print(response)
    print("-" * 40)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_finetuning()

    # Uncomment to test after training:
    # test_model()
