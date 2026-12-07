# Offline AI Vision-Powered Live Teleprompter (macOS Apple Silicon)

A **100% offline** multimodal AI teleprompter for vloggers built for **macOS Apple Silicon (PyTorch MPS)** and **OpenCV**.

Instead of transcribing your voice, the webcam watches the live scene in front of you and a fine-tuned Vision-Language Model (`SmolVLM2-500M-Video-Instruct` + LoRA) generates short, natural, spoken-style talking points (12–20 words) displayed in a rolling 2-line HUD at the top of your preview window—while saving a **clean, raw `.mp4`** recording with zero text burned in.

> **Plain-English Guide:** Open [`project_guide/Offline_AI_Teleprompter_Guide.pdf`](project_guide/Offline_AI_Teleprompter_Guide.pdf) for a beginner-friendly walkthrough of the entire project.

---

## Key Features

- **100% Offline Execution:** Runs strictly locally with `local_files_only=True` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`)—zero cloud APIs or network calls after initial model caching.
- **Apple Silicon MPS Optimized:** Uses `torch.float16` on `mps` with `_attn_implementation="eager"`, `PYTORCH_ENABLE_MPS_FALLBACK=1`, and single-frame encoding (`do_image_splitting=False`) for **~0.45s** average latency.
- **Rolling 2-Line Teleprompter HUD:** Keeps the previous line on top and renders the newly generated line below it (dropping the oldest when a 3rd arrives) so slow readers never lose their place.
- **Diverse, Non-Repetitive Generation:** Rotates vlogger angles with controlled sampling (`temperature`, `top_p`, `repetition_penalty`, `no_repeat_ngram_size`) and opener deduplication.
- **Clean Video Recording:** HUD overlay appears only inside `cv2.imshow`; saved `.mp4` files contain only untouched raw camera frames.

---

## Verified Benchmark (50 Held-Out Frames on Apple M4 MPS)

| Metric | Base (`SmolVLM2-500M`) | Fine-Tuned (`models/merged/`) | Delta |
| :--- | ---: | ---: | ---: |
| **12–20 Word Adherence** | 14.0% | **92.0%** | **+78.0%** |
| **Mean Words / Line** | 24.80 | **17.94** | -6.86 |
| **ROUGE-1 (F1)** | 0.1083 | **0.2047** | +0.0964 |
| **ROUGE-L (F1)** | 0.0888 | **0.1669** | +0.0781 |
| **Mean Latency (MPS)** | 0.571s | **0.454s** | -0.117s |
| **P95 Latency (MPS)** | 0.633s | **0.483s** | -0.150s |

---

## Setup & Usage

### 1. Environment
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Base Model (One-Time Setup) & Verify Offline MPS
```bash
python offline_ai_teleprompter/scripts/test_base.py \
  --model-id HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --download
```

### 3. Fine-Tune LoRA & Merge Offline Deployment Model
*(Includes the pre-trained LoRA adapter in `offline_ai_teleprompter/models/finetuned_lora/` and dataset in `offline_ai_teleprompter/dataset/`.)*
```bash
python offline_ai_teleprompter/scripts/train_lora.py
```

### 4. Launch Live Teleprompter
```bash
python offline_ai_teleprompter/app.py
```
**Live Controls:**
- `R`: Start / stop clean `.mp4` recording (`offline_ai_teleprompter/output/`)
- `M`: Switch mode (`casual`, `reporter`, `tech`, `story`)
- `Space`: Refresh talking point immediately
- `P`: Pause / resume automatic AI updates
- `Q` / `Esc`: Quit cleanly

### 5. Benchmark Base vs. Fine-Tuned
```bash
python offline_ai_teleprompter/scripts/evaluate.py
```

---

## Project Structure

```text
├── project_guide/
│   └── Offline_AI_Teleprompter_Guide.pdf
├── requirements.txt
└── offline_ai_teleprompter/
    ├── app.py                     # Dual-thread OpenCV live teleprompter
    ├── dataset/
    │   ├── frames/                # 200 extracted 512x512 scenario frames
    │   ├── train.jsonl            # 150 training pairs
    │   └── test.jsonl             # 50 held-out evaluation frames
    ├── models/
    │   ├── base/                  # Locally cached base VLM (gitignored)
    │   ├── finetuned_lora/        # PEFT LoRA adapter weights
    │   └── merged/                # Merged offline deployment model (gitignored)
    ├── output/                    # Clean .mp4 recordings & eval logs
    └── scripts/
        ├── test_base.py           # Phase 1: Offline MPS inference check
        ├── extract_frames.py      # Phase 2: Video-to-frame extractor (1 frame/2s)
        ├── train_lora.py          # Phase 2: LoRA fine-tuning & weight merging
        └── evaluate.py            # Phase 4: Base vs. Fine-Tuned evaluation
```
