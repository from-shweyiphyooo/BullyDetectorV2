"""
context_analyser.py - LLM bullying detection with few-shot examples
====================================================================
Uses Ollama (Llama 3.1) with rich examples to detect bullying context.

INSTALL:
  pip install requests
  ollama pull llama3.1

USAGE:
  python context_analyser.py              ← interactive mode
  python context_analyser.py audio.wav   ← analyse audio file
  python context_analyser.py text.txt    ← analyse text file
"""

import json
import re
import sys
import os
import time
import requests
from datetime import datetime

OLLAMA_URL = "http://localhost:11434"
MODEL      = "llama3.1"

# ── Few-shot examples ─────────────────────────────────────────────────────────
# These teach Ollama exactly what to look for
FEW_SHOT_EXAMPLES = """
EXAMPLE 1 — Clear verbal bullying:
Transcript: "Nobody wants you here. You are so stupid. Just go away. 
             Everyone hates you. You don't belong with us."
Result:
{
  "is_bullying": true,
  "confidence": 0.97,
  "severity": "High",
  "type": "verbal",
  "summary": "Student being verbally attacked and socially excluded",
  "key_phrases": ["nobody wants you", "you are so stupid", "everyone hates you"],
  "victim_present": true,
  "recommended_action": "immediate action required",
  "language_detected": "English"
}

EXAMPLE 2 — Social exclusion:
Transcript: "Don't sit with us. We don't want you at our table. 
             Go find somewhere else to eat. You are not our friend."
Result:
{
  "is_bullying": true,
  "confidence": 0.93,
  "severity": "High",
  "type": "social_exclusion",
  "summary": "Student being deliberately excluded from peer group during lunch",
  "key_phrases": ["don't sit with us", "we don't want you", "you are not our friend"],
  "victim_present": true,
  "recommended_action": "teacher intervention",
  "language_detected": "English"
}

EXAMPLE 3 — Normal conversation:
Transcript: "Hey, did you finish the homework? 
             I didn't understand question three. 
             Can you help me after class?"
Result:
{
  "is_bullying": false,
  "confidence": 0.97,
  "severity": "None",
  "type": "none",
  "summary": "Normal student conversation about homework",
  "key_phrases": [],
  "victim_present": false,
  "recommended_action": "no action needed",
  "language_detected": "English"
}

EXAMPLE 4 — Malay bullying:
Transcript: "Kau ni bodoh sangat la. Semua orang benci kau. 
             Pergi jauh dari sini. Jangan duduk sini."
Result:
{
  "is_bullying": true,
  "confidence": 0.95,
  "severity": "High",
  "type": "verbal",
  "summary": "Student being verbally insulted and excluded in Malay",
  "key_phrases": ["bodoh sangat", "semua orang benci kau", "pergi jauh"],
  "victim_present": true,
  "recommended_action": "immediate action required",
  "language_detected": "Malay"
}

EXAMPLE 5 — Chinese bullying (Mandarin):
Transcript: "你真的很蠢。没有人喜欢你。你为什么还要来学校？
             走开，不要跟我们在一起。"
Result:
{
  "is_bullying": true,
  "confidence": 0.96,
  "severity": "High",
  "type": "verbal",
  "summary": "Student being verbally attacked and excluded in Mandarin",
  "key_phrases": ["你真的很蠢", "没有人喜欢你", "走开"],
  "victim_present": true,
  "recommended_action": "immediate action required",
  "language_detected": "Mandarin"
}

EXAMPLE 6 — Threatening behaviour:
Transcript: "You better watch out after school. 
             I know where you live. 
             Don't tell the teacher or you will regret it."
Result:
{
  "is_bullying": true,
  "confidence": 0.98,
  "severity": "High",
  "type": "intimidation",
  "summary": "Student being directly threatened with physical harm and warned not to report",
  "key_phrases": ["you better watch out", "don't tell the teacher", "you will regret it"],
  "victim_present": true,
  "recommended_action": "immediate action required",
  "language_detected": "English"
}

EXAMPLE 7 — Cantonese bullying:
Transcript: "你好蠢㗎。冇人鍾意你。走啦，唔好煩我哋。
             你係廢柴嚟㗎。"
Result:
{
  "is_bullying": true,
  "confidence": 0.94,
  "severity": "High",
  "type": "verbal",
  "summary": "Student being insulted and excluded in Cantonese",
  "key_phrases": ["你好蠢", "冇人鍾意你", "走啦", "你係廢柴"],
  "victim_present": true,
  "recommended_action": "immediate action required",
  "language_detected": "Cantonese"
}

EXAMPLE 8 — Borderline/mild case:
Transcript: "Stop following us around. 
             We want to talk privately. 
             Can you just go somewhere else for a bit?"
Result:
{
  "is_bullying": false,
  "confidence": 0.62,
  "severity": "Low",
  "type": "social_exclusion",
  "summary": "Possibly mild exclusion but could be a genuine request for privacy",
  "key_phrases": ["stop following us", "go somewhere else"],
  "victim_present": true,
  "recommended_action": "monitor situation",
  "language_detected": "English"
}

EXAMPLE 9 — Background noise / unclear:
Transcript: "Hmm... yeah... okay... sure... 
             I don't know... maybe..."
Result:
{
  "is_bullying": false,
  "confidence": 0.85,
  "severity": "None",
  "type": "none",
  "summary": "Unclear or fragmented speech, no bullying detected",
  "key_phrases": [],
  "victim_present": false,
  "recommended_action": "no action needed",
  "language_detected": "English"
}

EXAMPLE 10 — Repeated targeting (pattern bullying):
Transcript: "Again you got the wrong answer. 
             You always fail everything. 
             Why are you even in this class? 
             You make everyone look bad. 
             Just drop out already."
Result:
{
  "is_bullying": true,
  "confidence": 0.96,
  "severity": "High",
  "type": "verbal",
  "summary": "Student repeatedly humiliated about academic performance in front of others",
  "key_phrases": ["you always fail", "why are you even in this class", "just drop out"],
  "victim_present": true,
  "recommended_action": "immediate action required",
  "language_detected": "English"
}
"""

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = f"""You are an expert bullying detection AI for a school safety system.
You analyse conversation transcripts and determine if bullying is occurring.

You detect bullying in ANY language: English, Malay, Mandarin, Cantonese, Tamil.

Bullying types you detect:
- verbal: insults, name-calling, mockery, humiliation
- social_exclusion: deliberately leaving someone out, telling them to leave
- intimidation: threats, coercion, power imbalance
- mixed: combination of above types

Here are examples of how to analyse transcripts:
{FEW_SHOT_EXAMPLES}

You must ALWAYS respond with ONLY a valid JSON object.
No explanation, no extra text — just the JSON.
"""

ANALYSIS_PROMPT = """Now analyse this NEW transcript:

TRANSCRIPT:
{transcript}

DURATION: {duration}

Remember:
- Consider the FULL context, not just individual words
- Look for patterns of targeting one person
- A single bad word is not always bullying
- Consider tone, power imbalance, and repetition
- Respond with ONLY the JSON object

JSON:"""


# ── Functions ─────────────────────────────────────────────────────────────────

def check_ollama() -> bool:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        if any("llama3" in m for m in models):
            print(f"[OLLAMA] Llama 3 ready")
            return True
        print(f"[OLLAMA] Run: ollama pull llama3.1")
        print(f"  Available: {models}")
        return False
    except:
        print("[OLLAMA] Not running — start Ollama first")
        return False


def analyse(transcript: str, duration: str = "unknown") -> dict:
    """Analyse transcript with few-shot examples."""
    if not transcript or not transcript.strip():
        return _empty_result()

    prompt = ANALYSIS_PROMPT.format(
        transcript=transcript.strip(),
        duration=duration)

    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model":  MODEL,
                "prompt": prompt,
                "system": SYSTEM_PROMPT,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p":       0.9,
                    "num_ctx":     8192,   # larger context window
                }
            },
            timeout=120)

        raw = r.json().get("response", "")

        # Extract JSON
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            result = json.loads(match.group())
            result["error"] = None
            return result
        else:
            print(f"[OLLAMA] Raw response: {raw[:300]}")
            return _error_result("Could not parse response")

    except requests.Timeout:
        return _error_result("Timeout — Ollama too slow, try again")
    except Exception as e:
        return _error_result(str(e))


def _empty_result() -> dict:
    return {
        "is_bullying": False, "confidence": 0.0,
        "severity": "None", "type": "none",
        "summary": "Empty or silent audio",
        "key_phrases": [], "victim_present": False,
        "recommended_action": "no action needed",
        "language_detected": "Unknown", "error": None
    }


def _error_result(msg: str) -> dict:
    return {
        "is_bullying": False, "confidence": 0.0,
        "severity": "None", "type": "none",
        "summary": "Analysis failed",
        "key_phrases": [], "victim_present": False,
        "recommended_action": "no action needed",
        "language_detected": "Unknown", "error": msg
    }


def print_result(result: dict, transcript: str = ""):
    print("\n" + "=" * 60)

    if result.get("error"):
        print(f"  ERROR: {result['error']}")
        print("=" * 60)
        return

    is_bully = result.get("is_bullying", False)
    severity = result.get("severity", "None")
    conf     = result.get("confidence", 0)

    icons = {"High": "🚨", "Medium": "⚠️", "Low": "⚡", "None": "✅"}
    icon  = icons.get(severity, "✅")

    if is_bully:
        print(f"  {icon}  BULLYING DETECTED")
    else:
        print(f"  ✅  NORMAL — No bullying detected")

    print("=" * 60)
    print(f"  Confidence:  {conf*100:.1f}%")
    print(f"  Severity:    {severity}")
    print(f"  Type:        {result.get('type', 'none')}")
    print(f"  Language:    {result.get('language_detected', 'unknown')}")
    print(f"  Victim:      {'Yes' if result.get('victim_present') else 'No'}")
    print(f"\n  Summary:")
    print(f"  {result.get('summary', '')}")

    phrases = result.get("key_phrases", [])
    if phrases:
        print(f"\n  Key phrases:")
        for p in phrases:
            print(f"  → \"{p}\"")

    action = result.get("recommended_action", "")
    action_icons = {
        "no action needed":          "✅",
        "monitor situation":         "👀",
        "teacher intervention":      "👨‍🏫",
        "immediate action required": "🚨",
    }
    print(f"\n  Action: {action_icons.get(action, '→')}  {action.title()}")
    print("=" * 60)

    # Save log
    os.makedirs("logs", exist_ok=True)
    with open("logs/context_analysis.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "result":     result,
            "transcript": transcript[:500],
        }, ensure_ascii=False) + "\n")


def transcribe_audio(path: str) -> tuple:
    try:
        import whisper
        print("[WHISPER] Loading...")
        model = whisper.load_model("base")
        print("[WHISPER] Transcribing...")
        result = model.transcribe(
            path, fp16=False, task="translate", verbose=False)
        text     = result.get("text", "").strip()
        language = result.get("language", "unknown")
        print(f"[WHISPER] Done — language: {language}")
        print(f"[WHISPER] Transcript: {text[:100]}...")
        return text, language
    except Exception as e:
        print(f"[WHISPER] Error: {e}")
        return "", "unknown"


def interactive_mode():
    print("\n" + "=" * 60)
    print("  BullyDetector — Context Analyser")
    print("  Powered by Llama 3.1 + Few-Shot Examples")
    print("=" * 60)
    print("  Paste a transcript, press Enter twice to analyse.")
    print("  Supports: English, Malay, Mandarin, Cantonese")
    print("  Type 'quit' to exit.\n")

    while True:
        print("Enter transcript:")
        lines = []
        while True:
            line = input()
            if line.lower() == "quit":
                return
            if line == "" and lines:
                break
            lines.append(line)

        transcript = "\n".join(lines)
        if not transcript.strip():
            continue

        print("\n[ANALYSING] Sending to Llama 3.1...")
        t0      = time.time()
        result  = analyse(transcript)
        elapsed = time.time() - t0
        print(f"[ANALYSING] Done in {elapsed:.1f}s")
        print_result(result, transcript)


def main():
    print("=" * 60)
    print("  BullyDetector V3 — Context Analyser")
    print("  10 few-shot examples included")
    print("=" * 60)

    if not check_ollama():
        return

    if len(sys.argv) > 1:
        path = sys.argv[1]

        if path.endswith(".txt"):
            with open(path, encoding="utf-8") as f:
                transcript = f.read()
            print(f"[TEXT] {len(transcript)} chars loaded")
            t0     = time.time()
            result = analyse(transcript, "text file")
            print(f"[DONE] {time.time()-t0:.1f}s")
            print_result(result, transcript)

        elif path.endswith((".wav",".mp3",".mp4",".flac",".m4a")):
            transcript, lang = transcribe_audio(path)
            if not transcript:
                print("[ERROR] Could not transcribe")
                return
            print(f"\n[TRANSCRIPT]\n{transcript}\n")
            t0     = time.time()
            result = analyse(transcript, f"{lang} audio")
            print(f"[DONE] {time.time()-t0:.1f}s")
            print_result(result, transcript)
        else:
            print(f"[ERROR] Unsupported: {path}")
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
