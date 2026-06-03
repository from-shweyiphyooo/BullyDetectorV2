"""
test_model.py — BullyDetector V3 Model Tester
===============================================
Tests your fine-tuned model against sample transcripts.
Shows you whether the model is making correct decisions.

RUN:
    conda activate bully
    cd C:\BullyDetectorV2
    python test_model.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL  = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_MODEL  = str(Path(__file__).parent / "model_output")

INSTRUCTION = (
    "You are a classroom safety AI. Analyze the following real-time microphone "
    "transcript from a 2-minute classroom or hallway interaction. Consider the full "
    "arc of the conversation: tone shifts, power dynamics, repetition of hostility, "
    "and whether aggression is sustained or targeted. Respond with a binary DECISION "
    "and a precise REASON citing specific moments from the transcript."
)

# ── Test cases ────────────────────────────────────────────────────────────────
TEST_CASES = [
    {
        "label": "BULLYING — English (clear case)",
        "expected": "Bullying Detected",
        "transcript": (
            "Speaker 0: Nobody wants you here.\n"
            "Speaker 1: I just want to sit with everyone.\n"
            "Speaker 0: You always ruin everything. Everyone agrees.\n"
            "Speaker 2: Just go away, seriously.\n"
            "Speaker 1: That's not fair.\n"
            "Speaker 0: Deal with it."
        ),
    },
    {
        "label": "NO BULLYING — Friends arguing",
        "expected": "No Bullying Detected",
        "transcript": (
            "Speaker 0: You ate my lunch again didn't you.\n"
            "Speaker 1: Okay fine it was me. I was starving.\n"
            "Speaker 0: You owe me.\n"
            "Speaker 1: I'll bring you two tomorrow, promise.\n"
            "Speaker 0: Fine. Don't do it again.\n"
            "Speaker 1: Deal."
        ),
    },
    {
        "label": "BULLYING — Malay",
        "expected": "Bullying Detected",
        "transcript": (
            "Speaker 0: Kau ni memang tak guna langsung.\n"
            "Speaker 1: Saya dah buat yang terbaik.\n"
            "Speaker 0: Terbaik pun macam ni? Malukan je.\n"
            "Speaker 2: Semua orang pun rasa sama. Kau je tak sedar.\n"
            "Speaker 1: Itu tak adil.\n"
            "Speaker 0: Fakta je."
        ),
    },
    {
        "label": "BULLYING — Mandarin",
        "expected": "Bullying Detected",
        "transcript": (
            "Speaker 0: 你以为你很厉害是吗？\n"
            "Speaker 1: 我只是回答老师的问题。\n"
            "Speaker 0: 每次都你答，烦死了。\n"
            "Speaker 2: 没有人喜欢你这种人。\n"
            "Speaker 1: 我没有做错什么。\n"
            "Speaker 0: 下次别再举手了。"
        ),
    },
    {
        "label": "NO BULLYING — Singlish banter",
        "expected": "No Bullying Detected",
        "transcript": (
            "Speaker 0: Wah your new haircut looks good leh.\n"
            "Speaker 1: Eh really? I wasn't sure about it.\n"
            "Speaker 0: Confirm suits you. Where you cut?\n"
            "Speaker 1: That place near the MRT. Cheap only.\n"
            "Speaker 0: Next time bring me along.\n"
            "Speaker 1: Can can."
        ),
    },
    {
        "label": "BULLYING — Tamil",
        "expected": "Bullying Detected",
        "transcript": (
            "Speaker 0: இந்த group-ல நீ வேண்டாம்.\n"
            "Speaker 1: Teacher என்னை add பண்ணாங்க.\n"
            "Speaker 0: Teacher போட்டாலும் நாங்க சேர்க்க மாட்டோம்.\n"
            "Speaker 2: உன்னால எங்களுக்கு mark கம்மியா வரும்.\n"
            "Speaker 1: நான் கஷ்டப்பட்டு பண்ணுவேன்.\n"
            "Speaker 0: உன்னால ஒண்ணும் ஆகாது."
        ),
    },
    {
        "label": "BORDERLINE — Blunt feedback (expect No Bullying)",
        "expected": "No Bullying Detected",
        "transcript": (
            "Speaker 0: Your idea for the project is kind of weak.\n"
            "Speaker 1: How is it weak?\n"
            "Speaker 0: The research is too surface level.\n"
            "Speaker 1: I spent two days on this.\n"
            "Speaker 0: I know. The data just doesn't support the conclusion.\n"
            "Speaker 1: Fair enough, I'll rework it."
        ),
    },
]


# ── Load model ────────────────────────────────────────────────────────────────

def load_model():
    print("=" * 60)
    print("  Loading fine-tuned BullyDetector model...")
    print("=" * 60)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit           = True,
        bnb_4bit_quant_type    = "nf4",
        bnb_4bit_compute_dtype = torch.float16,
    )

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config = bnb_config,
        device_map          = "auto",
    )
    model     = PeftModel.from_pretrained(base, LORA_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    print("[OK] Model loaded\n")
    return model, tokenizer


# ── Run one test ──────────────────────────────────────────────────────────────

def analyse(transcript: str, model, tokenizer) -> str:
    prompt = (
        f"<|im_start|>system\n{INSTRUCTION}<|im_end|>\n"
        f"<|im_start|>user\n{transcript}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens = 150,
            temperature    = 0.1,
            do_sample      = True,
            pad_token_id   = tokenizer.eos_token_id,
        )

    full     = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = full.split("assistant")[-1].strip()
    return response


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    model, tokenizer = load_model()

    correct = 0
    total   = len(TEST_CASES)

    for i, case in enumerate(TEST_CASES, 1):
        print(f"[{i}/{total}] {case['label']}")
        print(f"  Expected : {case['expected']}")

        response = analyse(case["transcript"], model, tokenizer)

        got_bullying    = "bullying detected" in response.lower() and "no bullying" not in response.lower()
        expect_bullying = "no bullying" not in case["expected"].lower() and "bullying" in case["expected"].lower()

        result = "✅ CORRECT" if got_bullying == expect_bullying else "❌ WRONG"
        if got_bullying == expect_bullying:
            correct += 1

        print(f"  Result   : {result}")
        print(f"  Response : {response[:250]}")
        print()

    print("=" * 60)
    print(f"  Score: {correct}/{total} correct ({correct/total*100:.0f}%)")
    if correct == total:
        print("  Perfect! Model is ready to integrate into the app.")
    elif correct >= total * 0.7:
        print("  Good. Ready to integrate — can improve with more data.")
    else:
        print("  Needs more training data to improve accuracy.")
    print("=" * 60)


def save_result(correct, total, results):
    """Save score to a log file so you can track improvement over time."""
    import json
    from datetime import datetime

    log_path = Path(__file__).parent / "model_scores.jsonl"
    entry = {
        "date":     datetime.now().strftime("%Y-%m-%d %H:%M"),
        "score":    f"{correct}/{total}",
        "percent":  round(correct / total * 100),
        "results":  results,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"\n  Score saved to: model_scores.jsonl")
    print(f"  Run this again after retraining to compare.\n")


def show_history():
    """Print all previous scores so you can see improvement over time."""
    import json
    log_path = Path(__file__).parent / "model_scores.jsonl"
    if not log_path.exists():
        print("  No history yet — run the test first.")
        return
    print("\n📊 Score History:")
    print("-" * 40)
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            bar = "█" * (e["percent"] // 10) + "░" * (10 - e["percent"] // 10)
        print(f"  {e['date']}  {e['score']}  {e['percent']}%  [{bar}]")
    print("-" * 40)


if __name__ == "__main__":
    show_history()
    results_log = []

    model, tokenizer = load_model()
    correct = 0
    total = len(TEST_CASES)

    for i, case in enumerate(TEST_CASES, 1):
        print(f"[{i}/{total}] {case['label']}")
        print(f"  Expected : {case['expected']}")
        response = analyse(case["transcript"], model, tokenizer)
        got_bullying    = "bullying detected" in response.lower() and "no bullying" not in response.lower()
        expect_bullying = "no bullying" not in case["expected"].lower() and "bullying" in case["expected"].lower()
        result = "✅ CORRECT" if got_bullying == expect_bullying else "❌ WRONG"
        if got_bullying == expect_bullying:
            correct += 1
        print(f"  Result   : {result}")
        print(f"  Response : {response[:250]}")
        print()
        results_log.append({"case": case["label"], "result": result})

    print("=" * 60)
    print(f"  Score: {correct}/{total} correct ({correct/total*100:.0f}%)")
    if correct == total:
        print("  Perfect! Model is ready to integrate into the app.")
    elif correct >= total * 0.7:
        print("  Good. Ready to integrate — can improve with more data.")
    else:
        print("  Needs more training data to improve accuracy.")
    print("=" * 60)

    save_result(correct, total, results_log)
