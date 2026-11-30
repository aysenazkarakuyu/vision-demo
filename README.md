# Vision Demo: small detector + small LLM, fully local

Pre-event practice for **CaLLMe Champ, "AI in Small Spaces"** (5 Dec 2026). This is not the hackathon project, just a test of the pattern we may use:

```
photo → YOLO11n (sees, 80 classes) → code (counts, builds a sentence) → Qwen 2.5 3B (explains) → user
```

The app also compares this pipeline with a **vision LLM** (Gemma 3 4B) that looks at the photo directly.

## Run it

Requirements: Python 3.10+, [Ollama](https://ollama.com) running, with the models pulled:

```
ollama pull qwen2.5:3b
ollama pull gemma3:4b
pip install -r requirements.txt
python vision.py
```

Then open the local URL Gradio prints (e.g. http://127.0.0.1:7860). The YOLO weights (`yolo11n.pt`, 5.4 MB) and a sample photo are downloaded automatically on the first run.

## Buttons

| Button | What happens |
|---|---|
| Detect with YOLO | Boxes, labels, confidence, counts |
| Ask Gemma | Gemma 3 4B answers the question by looking at the photo |
| Run both | YOLO and Gemma side by side, with timings |
| **YOLO + Qwen** | The pipeline: YOLO's result becomes a sentence in code, then Qwen answers the question using only that sentence |

## What we measured (ASUS Zenbook A14, Snapdragon X, 16 GB, CPU only)

| | YOLO11n | YOLO + Qwen 2.5 3B | Gemma 3 4B (photo) |
|---|---|---|---|
| Time per photo | ~0.3 s | **~1.5 s** | ~85 s |
| Counting | Correct | Correct (counted by code) | Wrong |

Desk photo test (cup, plush toys, spray bottle, scrunchie, water bottle, ...):
- **YOLO** found the cup, 3 plush toys ("teddy bear") and the spray ("bottle"). It called the scrunchie a "donut" (confidence 0.25, exactly at the threshold). It missed the transparent water bottle and the scissors.
- **Gemma** gave richer names ("hair spray", "cow plush toy"), but said **2 mugs** (there is 1) and **6 toilet paper rolls** (there are none), and counted the cow twice.
- **Qwen**, given the correct list, said the total was **5**, then **7** when we wrote "6 objects" in the prompt. → Every number shown to the user now comes from code; Qwen is told never to do math.

## Lessons

- **Confidence threshold** is a trade-off: high = misses real objects, low = many false detections. 0.25 is a middle point; the right value depends on the use case.
- **Split the work:** a small specialist model to see, code for numbers and decisions, a small LLM only for words.
- An LLM can't know more than the detector tells it (e.g. a "bottle" has no material, so recycling advice is a guess). Important decisions belong in a lookup table in code.
- Gemma is slow because of the **image**, not the model: with text only, it answers in seconds too.

## Windows on ARM notes

- The Microsoft Store Python on Snapdragon is **x64 running under emulation**, so normal x64 wheels (torch, ultralytics) install fine.
- `polars` (used by Gradio tables) crashes with `unknown feature flag: 'sse3'` under emulation. Fix: `os.environ["POLARS_SKIP_CPU_CHECK"] = "1"` before importing gradio (already in `vision.py`).
- If `gradio` isn't recognised as a command, use `python vision.py`.

## Licences

YOLO / Ultralytics is **AGPL-3.0**. Fine for a public demo; check before any commercial use. Focoos models (MIT) are the team's first choice for vision.
