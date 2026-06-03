# 🛡 BullyDetector V3 — Project Workflow

**Built by:** Shwe Yi (Shwe Yi Phyo Oo)  
**Organisation:** Willoglen Pte Ltd (Internship)  
**Institution:** Temasek Polytechnic — Final Year Computer Engineering  
**Last updated:** June 2026

---

## 🎯 What We Are Trying to Do

Build an AI system that listens to classroom conversations and automatically detects bullying — in real time, across multiple languages, using full conversation context (not just keywords).

**V2 (done):** Detected bullying using keyword matching + ToxicBERT. Limited — missed nuanced bullying.  
**V3 (current):** Understands a full 2-minute conversation before deciding. Much smarter.

---

## 🗣️ Languages Supported

English · Malay · Mandarin · Cantonese · Tamil · Singlish (code-switching)

---

## 🔄 Pipeline (Step by Step)

```
┌─────────────────────────────────────────────────┐
│  STEP 1 — INPUT                                 │
│  🎙 Live microphone  OR  📄 Text transcript     │
└────────────────────┬────────────────────────────┘
                     │
                     ▼ (skip if text input)
┌─────────────────────────────────────────────────┐
│  STEP 2 — SPEECH TO TEXT                        │
│  🤖 Faster-Whisper (medium model)               │
│  Converts audio → text with speaker labels      │
│  Speaker 0: "..." / Speaker 1: "..."            │
└────────────────────┬────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────┐
│  STEP 3 — BUILD 2-MINUTE CONTEXT WINDOW  ★ V3  │
│  Accumulates transcript chunks over ~2 minutes  │
│  KEY POINT: Waits for full context before       │
│  analysing — not just 5-second clips like V2    │
└────────────────────┬────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────┐
│  STEP 4 — AI CONTEXT ANALYSIS                   │
│  🤖 Model: Qwen 2.5 — 1.5B (Fine-tuned)        │
│                                                 │
│  The model looks for:                           │
│  • Power imbalance (2 vs 1)                     │
│  • Repeated targeting of one person             │
│  • Tone shifts (friendly → hostile)             │
│  • Social exclusion patterns                    │
│  • Threats or intimidation                      │
└────────────────────┬────────────────────────────┘
                     │
                     ▼
              ┌──────────────┐
              │  Bullying     │
              │  Detected?    │
              └──────┬───────┘
           YES ◄─────┴─────► NO
           │                  │
           ▼                  ▼
    ┌─────────────┐    ┌─────────────┐
    │  🚨 ALERT   │    │  ✅ SAFE    │
    │  Severity:  │    │  Normal     │
    │  High/Med   │    │  interaction│
    │  Key phrases│    │  Continue   │
    │  flagged    │    │  monitoring │
    └──────┬──────┘    └──────┬──────┘
           └────────┬─────────┘
                    ▼
┌─────────────────────────────────────────────────┐
│  STEP 5 — LOG & DASHBOARD                       │
│  • SQLite database saves every incident         │
│  • Tkinter UI shows live feed                   │
│  • REST API sends alerts to teammates           │
│  • Telegram integration (coming soon)           │
│  • MQTT for real-time team notifications        │
└─────────────────────────────────────────────────┘
```

---

## 🤖 The AI Model (Specifically)

| Detail | Info |
|---|---|
| **Model name** | Qwen 2.5 — 1.5B Instruct |
| **Source** | Hugging Face: `Qwen/Qwen2.5-1.5B-Instruct` |
| **Size** | 1.5 billion parameters |
| **Why this model** | Fits in 4GB GPU (RTX 3050 Laptop), multilingual, open source |
| **Fine-tuning method** | QLoRA (4-bit quantization + LoRA adapters) |
| **Tools used** | PEFT + TRL + bitsandbytes (HuggingFace ecosystem) |
| **Training time** | ~15 minutes on RTX 3050 Laptop |
| **Training hardware** | NVIDIA RTX 3050 Laptop 4GB VRAM, 24GB RAM, CUDA 12.5 |
| **Saved to** | `C:\BullyDetectorV2\model_output\` |

---

## 📂 Training Dataset

| Folder | Content | Count |
|---|---|---|
| `1_actual_bullying_cases` | Real bullying scenarios (English) | 30 |
| `2_friendly_frustrated_interactions` | Normal peer conflicts, not bullying | 20 |
| `3_heavily_stuttered_broken_transcripts` | ASR noise tolerance training | 20 |
| `4_multilingual_bullying` | Malay, Mandarin, Cantonese, Tamil, Singlish | 20 |
| `5_borderline_cases` | Ambiguous cases — teaches nuance | 15 |
| `6_multilingual_friendly` | Non-bullying in all 5 languages | 15 |
| `7_tamil_bullying` | Tamil-specific bullying cases | 15 |
| `8_borderline_extended` | More nuanced borderline cases | 10 |
| **Total** | | **145 examples** |

> **Training result:** Loss dropped from 3.0 → 1.07. Token accuracy improved from 46% → 76%.

---

## 🗂️ Key Files

| File | What it does |
|---|---|
| `main.py` | Starts the app — UI, MQTT, model loading |
| `detector.py` | Core detection pipeline |
| `context_analyser.py` | Sends transcript to the LLM and gets decision |
| `finetune.py` | Script to fine-tune the Qwen model on our dataset |
| `test_model.py` | Tests the fine-tuned model on sample transcripts |
| `alert_server.py` | REST API for teammate access |
| `db.py` | SQLite database — stores all incidents |
| `config.py` | Settings (model paths, thresholds, Telegram, etc.) |

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| UI | Python + Tkinter |
| Speech-to-text | Faster-Whisper (medium) |
| AI model (V2) | ToxicBERT (keyword detection) |
| AI model (V3) | Qwen 2.5 1.5B — fine-tuned |
| Fine-tuning | PEFT + TRL + bitsandbytes (QLoRA) |
| Database | SQLite |
| Messaging | MQTT (Mosquitto) |
| Alert API | REST (Flask-style) |
| Telegram | Integration planned |
| IDE | Visual Studio Code |
| Environment | Anaconda (conda env: `bully`) |

---

## ✅ Progress Status

| Task | Status |
|---|---|
| V2 POC (keyword + ToxicBERT) | ✅ Done |
| Dataset creation (145 examples, 5 languages) | ✅ Done |
| Fine-tune Qwen 2.5 1.5B on dataset | ✅ Done |
| Test fine-tuned model | ✅ Done (7/7 correct) |
| Integrate model into app | 🔲 Next step |
| GitHub backup | 🔲 Pending |
| Telegram alert integration | 🔲 Planned |
| Audio test files from supervisor | 🔲 Waiting |
