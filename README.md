# Vision Demo: small detector + small LLM, fully local

Pre-event practice for **CaLLMe Champ, "AI in Small Spaces"** (5 Dec 2026). This is not the hackathon project, just a test of the pattern we may use:

```
photo → detector (YOLO11n or Focoos, sees, 80 classes) → code (counts, builds a sentence) → small LLM (explains) → user
```

The app also compares this pipeline with a **vision LLM** (Gemma 3 4B) that looks at the photo directly. Everything runs on the laptop: tested with **Wi-Fi off**.

## Run it

Focoos needs **Python 3.12** (it doesn't install on 3.13), so we use a separate environment, made with [uv](https://docs.astral.sh/uv/):

```
uv venv .venv-focoos --python 3.12
uv pip install --python .venv-focoos -r requirements.txt
```

LLMs (pull/download them in advance, they are big):

```
ollama pull qwen2.5:3b
ollama pull gemma3:4b
```

Optional, LM Studio with Qwen3 4B (server port is `LMSTUDIO_PORT` in `vision.py`, 1235 on our laptop; check with `lms server status`):

```
lms server start
lms load qwen/qwen3-4b
```

Start the app (Windows): `.\run` (`run.bat` runs `vision.py` with the `.venv-focoos` Python). Then open the local URL Gradio prints (e.g. http://127.0.0.1:7860).

On the first run, the YOLO weights (`yolo11n.pt`, 5.4 MB), a sample photo and the Focoos model are downloaded; Focoos is converted to ONNX once (~60 s) and reused.

## The screen

- **Top row:** detector (YOLO / Focoos), LLM (Ollama qwen2.5:3b / LM Studio Qwen3 4B), question.
- **Middle:** the photo and the detections side by side.
- **Detect and explain:** the pipeline. The boxes appear first, then the LLM's explanation (the screen updates in two steps).
- **Compare with Gemma:** the detector's counts and Gemma 3 4B's answer to the same question, each with its time.
- A summary card shows `N objects · X s total · 100% local` (total = detector + LLM); the full table is in "Detection details".
- Choosing Focoos sets the confidence threshold to 0.5 (Focoos scores lower: 0.5 on Focoos ≈ 0.25 on YOLO).

## What we measured (ASUS Zenbook A14, Snapdragon X, 16 GB, CPU only)

| | YOLO11n | Focoos fai-detr-m-coco (ONNX, 480 px) | Detector + qwen2.5:3b | Gemma 3 4B (photo) |
|---|---|---|---|---|
| Time per photo | ~0.3 s | ~1–1.5 s | ~2–7 s | ~40–85 s |
| Counting | Correct | Correct | Correct (counted by code) | Wrong |

Desk photo test (cup, plush toys, spray bottle, scrunchie, water bottle, ...):
- **YOLO** found the cup, 3 plush toys ("teddy bear") and the spray ("bottle"). It called the scrunchie a "donut" (confidence 0.25, exactly at the threshold). It missed the transparent water bottle and the scissors.
- **Focoos** at 0.25 found 18 objects, including 4 "dining table"; at 0.5 it is close to YOLO.
- **Gemma** gave richer names ("hair spray", "cow plush toy"), but said **2 mugs** (there is 1) and **6 toilet paper rolls** (there are none).
- **Qwen**, given the correct list, said the total was **5**, then **7** when we wrote "6 objects" in the prompt. → Every number shown to the user now comes from code; the LLM is told never to do math.
- qwen2.5:3b gave short, direct answers; Qwen3 4B was wordier and a bit slower.

## Lessons

- **Confidence threshold** is a trade-off: high = misses real objects, low = many false detections. The right value depends on the model and the use case.
- **Split the work:** a small specialist model to see, code for numbers and decisions, a small LLM only for words.
- An LLM can't know more than the detector tells it (e.g. a "bottle" has no material, so recycling advice is a guess). Important decisions belong in a lookup table in code. Fine-tuning the detector (Focoos) on our own objects is the real fix.
- Gemma is slow because of the **image**, not the model: with text only, it answers in seconds too.
- **RAM is the limit on 16 GB:** loading three LLMs at once (a startup warm-up) took memory to 93% and slowed everything down. Instead: press each button once just before the demo; `ollama stop gemma3:4b` frees ~3 GB.

## Windows on ARM notes

- The Python we use on Snapdragon is **x64 running under emulation**, so normal x64 wheels (torch, ultralytics, onnxruntime) install fine.
- `polars` (used by Gradio tables) crashes with `unknown feature flag: 'sse3'` under emulation. Fix: `os.environ["POLARS_SKIP_CPU_CHECK"] = "1"` before importing gradio (already in `vision.py`).

## Licences

YOLO / Ultralytics is **AGPL-3.0**. Fine for a public demo; check before any commercial use. Focoos models (MIT) are the team's first choice for vision.
