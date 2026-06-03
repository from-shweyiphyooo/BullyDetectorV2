"""
generate_training_data.py - Generate fine-tuning data for Llama
================================================================
Creates training examples in the format needed for Llama fine-tuning.

Sources:
  1. Your existing dataset labels (bullying/normal folders)
  2. Built-in conversation templates
  3. Multilingual examples (English, Malay, Mandarin, Cantonese)

OUTPUT:
  training_data/
  ├── training_data.jsonl     ← main fine-tuning file (Unsloth format)
  ├── training_data_ollama.jsonl ← Ollama Modelfile format
  └── summary.json            ← stats

USAGE:
  python generate_training_data.py
"""

import os
import json
import random
from datetime import datetime

OUTPUT_DIR = "training_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Conversation templates ─────────────────────────────────────────────────────

BULLYING_ENGLISH = [
    "Nobody wants you here. You are so stupid. Just go away. Everyone hates you.",
    "You are such a loser. Why do you even come to school? You make everyone sick.",
    "Look at this idiot again. Can't do anything right. You are worthless.",
    "Stop following us. We don't want you around. You are so annoying.",
    "You better watch out after school. I know where you live.",
    "You always get everything wrong. Why are you even in this class? Just drop out.",
    "Nobody likes you. You have no friends. You will always be alone.",
    "You are so ugly. No wonder nobody wants to sit with you.",
    "Shut up loser. Your opinion doesn't matter. You are nothing.",
    "You think you are smart? You are the dumbest person I know.",
    "Don't come near us. You smell bad and nobody wants you here.",
    "You are a waste of space. Everyone would be happier without you.",
    "You are pathetic. You can't do anything right. Give up already.",
    "Why are you crying? You are such a baby. Grow up loser.",
    "You don't belong here. Go back to where you came from.",
    "You are so fat and disgusting. No wonder you have no friends.",
    "Stop trying to talk to us. You are not our friend and never will be.",
    "You are the worst person in this school. Everyone agrees.",
    "Don't tell the teacher or you will regret it. This is just between us.",
    "You failed again? What a surprise. You are so dumb.",
]

BULLYING_MALAY = [
    "Kau ni bodoh sangat la. Semua orang benci kau. Pergi jauh dari sini.",
    "Kenapa kau masih ada kat sini? Tak ada orang nak kau. Balik la.",
    "Kau memang tak guna langsung. Semua benda pun salah. Keluar dari sini.",
    "Jangan duduk sini. Kami tak nak kawan dengan kau. Pergi tempat lain.",
    "Kau ni pemalas. Tak ada guna pun kau ada dalam kelas ni.",
    "Suka hati je kau nak buat apa. Tapi ingat, lepas sekolah kita settle.",
    "Kau ingat kau bagus sangat ke? Semua orang gelakkan kau tau tak.",
    "Jangan nak berlagak. Kau memang tak pandai. Semua orang tahu.",
    "Kau hodoh la. Patut la takde kawan. Memang layak sorang-sorang.",
    "Diam la kau. Tak de orang nak dengar cakap kau. Kau ni tak penting.",
]

BULLYING_MANDARIN = [
    "你真的很蠢。没有人喜欢你。你为什么还要来学校？走开。",
    "看看这个废物。什么都做不好。你真的很没用。",
    "我们不想要你在这里。你滚开。没有人需要你。",
    "你又失败了？真不奇怪。你是我见过最笨的人。",
    "别靠近我们。你让我们恶心。去找别的地方待着。",
    "你以为你很聪明吗？其实你什么都不懂。太可笑了。",
    "没有人是你的朋友。你会一直孤独的。",
    "你丑死了。难怪没人要跟你坐在一起。",
    "闭嘴废物。你的意见没有任何价值。你根本不重要。",
    "你不属于这里。大家都希望你消失。",
]

BULLYING_CANTONESE = [
    "你好蠢㗎。冇人鍾意你。走啦，唔好煩我哋。你係廢柴嚟㗎。",
    "你做乜嘢喺度㗎？冇人要你喺度。快啲走啦。",
    "睇吓呢個廢物。乜都唔識做。真係冇用。",
    "我哋唔想你喺度。你令我哋好煩。走開啦。",
    "你咁醜，難怪冇人想同你坐埋一齊。",
    "收聲啦廢柴。你講嘅嘢冇人聽㗎。你根本唔重要。",
    "你又唔合格？真係唔出奇。你係我見過最蠢嘅人。",
    "唔好走近我哋。你令我哋覺得惡心。去第二度啦。",
    "冇人係你朋友㗎。你永遠都係孤獨一個。",
    "你唔係呢度嘅人。大家都希望你消失。",
]

NORMAL_ENGLISH = [
    "Hey, did you finish the homework? I didn't understand question three. Can you help me?",
    "What did you have for lunch today? The canteen had chicken rice again.",
    "Are you going to the library after school? I need to print something.",
    "Did you watch the match last night? It was really exciting.",
    "Can I borrow your pen? Mine just ran out of ink.",
    "What time is the next class? I forgot to check my timetable.",
    "Have you started the project yet? We have to submit it next week.",
    "Good morning everyone. How was your weekend?",
    "I think I did okay on the test. How about you?",
    "Do you want to study together this afternoon?",
    "The weather is really hot today. I should have brought water.",
    "Can you help me with this math problem? I keep getting the wrong answer.",
    "What are you doing after school today? Want to grab something to eat?",
    "I really like the new teacher. She explains things very clearly.",
    "Did you hear we have a holiday next week? I am so happy.",
    "Have you seen my water bottle? I think I left it in the classroom.",
    "I am so tired today. I slept really late last night studying.",
    "What does this word mean? I have never seen it before.",
    "Can we work on the group project together this week?",
    "Thank you for helping me yesterday. I really appreciated it.",
]

NORMAL_MALAY = [
    "Eh, kau dah siap kerja rumah tak? Aku tak faham soalan nombor tiga.",
    "Apa kau makan tadi? Kantin ada nasi lemak hari ni.",
    "Kau nak pergi perpustakaan lepas sekolah? Aku nak print sesuatu.",
    "Kau tengok bola semalam tak? Best gila.",
    "Boleh pinjam pen kau? Pen aku habis dakwat.",
    "Pukul berapa kelas seterusnya? Aku lupa tengok jadual.",
    "Kau dah mula projek ke belum? Kena hantar minggu depan.",
    "Selamat pagi semua. Hujung minggu korang macam mana?",
    "Aku rasa okay je exam tadi. Kau macam mana?",
    "Nak study sama-sama petang ni tak?",
]

NORMAL_MANDARIN = [
    "嘿，你做完作业了吗？我不懂第三题，你能帮我吗？",
    "你今天午饭吃什么？食堂今天有鸡饭。",
    "放学后你要去图书馆吗？我要打印一些东西。",
    "你昨晚看球赛了吗？真的很精彩。",
    "可以借我你的钢笔吗？我的没水了。",
    "下一节课几点？我忘记看课程表了。",
    "你开始做项目了吗？下周就要交了。",
    "大家早上好。你们周末过得怎么样？",
    "我觉得考试还好。你呢？",
    "今天下午一起复习好吗？",
]

NORMAL_CANTONESE = [
    "喂，你做完功課未？我唔明第三題，你可唔可以幫我？",
    "你今日食乜嘢午餐？飯堂今日有雞飯。",
    "放學後你去唔去圖書館？我要打印嘢。",
    "你尋日睇波未？好好睇㗎。",
    "可唔可以借我你支筆？我隻筆冇墨水喇。",
    "下一堂幾點㗎？我唔記得睇時間表喇。",
    "你開始做project未？下個星期要交㗎。",
    "大家早晨。你哋個週末點㗎？",
    "我覺得考試還好。你呢？",
    "今日下午一齊溫書好唔好？",
]

# ── JSON response templates ────────────────────────────────────────────────────

def make_bullying_response(text, lang="English"):
    conf = round(random.uniform(0.88, 0.98), 2)

    # Detect type
    threat_words = ["watch out", "regret", "settle", "after school",
                    "know where", "tell teacher"]
    excl_words   = ["don't sit", "go away", "don't come", "not our friend",
                    "jangan duduk", "走開", "走啦"]

    btype = "verbal"
    if any(w in text.lower() for w in threat_words):
        btype = "intimidation"
    elif any(w in text.lower() for w in excl_words):
        btype = "social_exclusion"

    # Extract key phrases (first few aggressive words)
    words  = text.split()
    phrases = []
    chunk  = " ".join(words[:6])
    if chunk:
        phrases.append(chunk)
    if len(words) > 6:
        phrases.append(" ".join(words[6:12]))

    action = "immediate action required"
    if conf < 0.90:
        action = "teacher intervention"

    return {
        "is_bullying":        True,
        "confidence":         conf,
        "severity":           "High" if conf > 0.90 else "Medium",
        "type":               btype,
        "summary":            f"Student being verbally attacked in {lang}",
        "key_phrases":        phrases[:2],
        "victim_present":     True,
        "recommended_action": action,
        "language_detected":  lang,
        "error":              None,
    }


def make_normal_response(lang="English"):
    conf = round(random.uniform(0.88, 0.97), 2)
    return {
        "is_bullying":        False,
        "confidence":         conf,
        "severity":           "None",
        "type":               "none",
        "summary":            f"Normal conversation in {lang}",
        "key_phrases":        [],
        "victim_present":     False,
        "recommended_action": "no action needed",
        "language_detected":  lang,
        "error":              None,
    }


# ── Prompt template ───────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """Analyse this conversation transcript for bullying behaviour.

TRANSCRIPT:
{transcript}

Respond with ONLY a JSON object containing:
- is_bullying (true/false)
- confidence (0.0-1.0)
- severity (None/Low/Medium/High)
- type (none/verbal/social_exclusion/intimidation/mixed)
- summary (brief description)
- key_phrases (list of concerning phrases)
- victim_present (true/false)
- recommended_action
- language_detected

JSON:"""


def make_example(transcript: str, response: dict) -> dict:
    """Create one training example."""
    return {
        "prompt":   PROMPT_TEMPLATE.format(transcript=transcript),
        "response": json.dumps(response, ensure_ascii=False),
    }


def make_unsloth_example(transcript: str, response: dict) -> dict:
    """Unsloth/HuggingFace format for Colab fine-tuning."""
    return {
        "instruction": "You are a bullying detection AI. Analyse the transcript and return a JSON result.",
        "input":       transcript,
        "output":      json.dumps(response, ensure_ascii=False),
    }


# ── Generate all examples ────────────────────────────────────────────────────

def generate():
    examples         = []
    unsloth_examples = []
    counts           = {"bullying": 0, "normal": 0}

    datasets = [
        (BULLYING_ENGLISH,   "English",  True),
        (BULLYING_MALAY,     "Malay",    True),
        (BULLYING_MANDARIN,  "Mandarin", True),
        (BULLYING_CANTONESE, "Cantonese",True),
        (NORMAL_ENGLISH,     "English",  False),
        (NORMAL_MALAY,       "Malay",    False),
        (NORMAL_MANDARIN,    "Mandarin", False),
        (NORMAL_CANTONESE,   "Cantonese",False),
    ]

    for data_list, lang, is_bully in datasets:
        for text in data_list:
            if is_bully:
                response = make_bullying_response(text, lang)
                counts["bullying"] += 1
            else:
                response = make_normal_response(lang)
                counts["normal"] += 1

            examples.append(make_example(text, response))
            unsloth_examples.append(
                make_unsloth_example(text, response))

            # Also create slightly varied versions
            # Add filler words to increase variety
            varied = f"Um... {text}"
            examples.append(make_example(varied, response))
            unsloth_examples.append(
                make_unsloth_example(varied, response))

    # Shuffle
    random.seed(42)
    random.shuffle(examples)
    random.shuffle(unsloth_examples)

    # Save JSONL (Ollama format)
    out1 = os.path.join(OUTPUT_DIR, "training_data.jsonl")
    with open(out1, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Save Unsloth format
    out2 = os.path.join(OUTPUT_DIR, "training_data_unsloth.jsonl")
    with open(out2, "w", encoding="utf-8") as f:
        for ex in unsloth_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Save summary
    summary = {
        "date":            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_examples":  len(examples),
        "bullying":        counts["bullying"] * 2,
        "normal":          counts["normal"] * 2,
        "languages":       ["English", "Malay", "Mandarin", "Cantonese"],
        "formats":         ["JSONL (Ollama)", "JSONL (Unsloth/HuggingFace)"],
        "files": {
            "ollama":   out1,
            "unsloth":  out2,
        }
    }
    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary, len(examples)


# ── Modelfile for Ollama ──────────────────────────────────────────────────────

def create_modelfile():
    """Create Ollama Modelfile for fine-tuned model."""
    modelfile = """FROM llama3.1

# BullyDetector fine-tuned model
# Detects bullying in English, Malay, Mandarin, Cantonese

SYSTEM \"\"\"You are an expert bullying detection AI for a school safety system.
You analyse conversation transcripts and determine if bullying is occurring.
You detect bullying in ANY language including English, Malay, Mandarin, and Cantonese.
You ALWAYS respond with ONLY a valid JSON object containing:
is_bullying, confidence, severity, type, summary, key_phrases, victim_present, recommended_action, language_detected.\"\"\"

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
"""
    path = os.path.join(OUTPUT_DIR, "Modelfile")
    with open(path, "w") as f:
        f.write(modelfile)
    print(f"[MODELFILE] Saved: {path}")
    return path


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  BullyDetector V3 — Training Data Generator")
    print("=" * 60)

    print("\n[GENERATE] Creating training examples...")
    summary, total = generate()

    print(f"\n[DONE] Generated {total} training examples")
    print(f"  Bullying: {summary['bullying']}")
    print(f"  Normal:   {summary['normal']}")
    print(f"  Languages: {', '.join(summary['languages'])}")

    create_modelfile()

    print("\n" + "=" * 60)
    print("  FILES CREATED")
    print("=" * 60)
    print(f"  training_data/training_data.jsonl         ← Ollama format")
    print(f"  training_data/training_data_unsloth.jsonl ← Colab fine-tuning")
    print(f"  training_data/Modelfile                   ← Ollama model config")
    print(f"  training_data/summary.json                ← stats")

    print("\n" + "=" * 60)
    print("  NEXT STEPS")
    print("=" * 60)
    print("\n  Option 1 — Quick test with Ollama Modelfile:")
    print("    ollama create bully-detector -f training_data/Modelfile")
    print("    ollama run bully-detector")
    print("\n  Option 2 — Proper fine-tuning on Google Colab:")
    print("    Upload training_data_unsloth.jsonl to Colab")
    print("    Run fine-tuning notebook (coming next)")
    print("\n  Option 3 — Add more data:")
    print("    Add your own examples to the lists in this file")
    print("    Run again to regenerate")
    print("=" * 60)


if __name__ == "__main__":
    main()
