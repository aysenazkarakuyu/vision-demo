"""
Vision Compare: YOLO (small, fast detector) vs Gemma 3 4B (vision LLM).

Upload a photo, then:
  - "Detect with YOLO"   -> boxes + labels + counts (fast, fixed 80 classes)
  - "Ask Gemma"          -> free-text answer to any question (slow, flexible)
  - "Run both"           -> side by side, with timings
  - "YOLO + Qwen"        -> pipeline: YOLO sees, code counts, Qwen 2.5 3B explains

Run with:  python vision.py   (or: gradio vision.py, auto-reloads on save)
"""

import os

# Windows-on-ARM fix: our Python is x64 running under emulation, and the
# "polars" library (used inside Gradio tables) refuses to start because it
# doesn't recognise the emulated CPU. This skips that check.
# Must be set BEFORE gradio / polars are imported.
os.environ["POLARS_SKIP_CPU_CHECK"] = "1"

import time
import urllib.request
from collections import Counter

import gradio as gr
import ollama
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# 1) Load the YOLO model ONCE at startup (loading is the slow part).
#    yolo11n = "nano" version: ~2.6M parameters, 5.4 MB file.
#    It was trained on the COCO dataset -> knows 80 everyday classes
#    (person, car, dog, bottle, laptop, ...). It cannot detect anything else.
# ---------------------------------------------------------------------------
yolo = YOLO("yolo11n.pt")   # downloaded automatically the first time

# Sample photo (public Ultralytics example). Downloaded if it's missing,
# so the repo doesn't need to contain any images.
SAMPLE = "test_bus.jpg"
if not os.path.exists(SAMPLE):
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", SAMPLE)

# Warm-up: the very first prediction is slow (~10 s, setting things up).
# Do it once at startup so the first click in the demo is fast.
yolo(SAMPLE, verbose=False)

GEMMA_MODEL = "gemma3:4b"


def detect_yolo(image_path, conf):
    """Run YOLO on one image. Returns (annotated image, summary text, table)."""
    if image_path is None:
        return None, "Please upload an image first.", []

    start = time.time()
    # conf = minimum confidence: boxes with lower score are thrown away.
    results = yolo(image_path, conf=conf, verbose=False)
    elapsed = time.time() - start

    r = results[0]  # one image in -> one result out

    # r.plot() draws boxes on the image. It returns BGR (OpenCV order),
    # Gradio expects RGB, so we reverse the last axis.
    annotated = r.plot()[..., ::-1]

    # Each box has: class id (cls), confidence (conf), coordinates (xyxy).
    rows = []
    for box in r.boxes:
        name = r.names[int(box.cls)]
        score = float(box.conf)
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
        rows.append([name, round(score, 2), f"({x1},{y1}) - ({x2},{y2})"])

    # Counting is done in CODE, not by a model -> always exact.
    counts = Counter(row[0] for row in rows)
    if counts:
        count_text = ", ".join(f"{n} x {name}" for name, n in counts.most_common())
    else:
        count_text = "nothing found (try a lower confidence)"

    summary = f"**YOLO** found: {count_text}\n\n⏱️ {elapsed:.2f} s"
    return annotated, summary, rows


def ask_gemma(image_path, question):
    """Send the image + question to Gemma 3 4B through Ollama."""
    if image_path is None:
        return "Please upload an image first."
    if not question.strip():
        question = "List the objects you see in this image and count them."

    start = time.time()
    response = ollama.chat(
        model=GEMMA_MODEL,
        messages=[{
            "role": "user",
            "content": question + "\nAnswer briefly.",
            "images": [image_path],   # Ollama accepts a file path
        }],
        options={"temperature": 0},   # same image -> same answer
    )
    elapsed = time.time() - start

    answer = response["message"]["content"]
    return f"**Gemma 3 4B** says:\n\n{answer}\n\n⏱️ {elapsed:.2f} s"


def run_both(image_path, conf, question):
    annotated, yolo_text, rows = detect_yolo(image_path, conf)
    gemma_text = ask_gemma(image_path, question)
    return annotated, yolo_text, rows, gemma_text


def run_pipeline(image_path, conf, question):
    annotated, yolo_text, rows = detect_yolo(image_path, conf)
    qwen_text = explain_with_qwen(rows, question)
    return annotated, yolo_text, rows, qwen_text




def detections_to_text(rows):
    if not rows:
         return "The detector found nothing."
    # The total is computed in CODE: the LLM said "5" when there were 6.
    st=f"The detector found {len(rows)} objects:"
    dic={}
    for i in range(len(rows)):
        name=rows[i][0]
        if name not in dic.keys():
            dic[name]=1
        else:
            dic[name]+=1

    parts = []
    for key,num in dic.items():
        parts.append(f"{num} {key}")      # e.g. "2 person"

    # ", ".join puts ", " BETWEEN items only -> no extra comma at the end
    return st + " " + ", ".join(parts) + "."


def explain_with_qwen(rows, question):
    facts = detections_to_text(rows)
    rules = ("You help a user understand what a camera detected. "
         "You only know the objects in the detector's list; never mention other objects. "
         "Answer the user's question in a few short lines, one line per object. "
         "Never calculate totals or do any math.")
    start = time.time()
    response = ollama.chat(model="qwen2.5:3b",
             messages=[{"role": "system", "content": rules}, 
                       {"role": "user", "content":  f"{facts}\nQuestion: {question}"}], options={"temperature": 0})   
    elapsed = time.time() - start
    answer = response["message"]["content"]
    answer = answer.replace("\n", "  \n")   # Markdown: two spaces before \n = new line
    # The numbers shown to the user come from code (facts), not from the LLM.
    return f"**Detector (code):** {facts}\n\n**Qwen 2.5 3B** says:\n\n{answer}\n\n⏱️ {elapsed:.2f} s"


# ---------------------------------------------------------------------------
# 2) The UI (gr.Blocks = we place components ourselves, like in notes.py)
# ---------------------------------------------------------------------------
with gr.Blocks(title="Vision Compare") as demo:
    gr.Markdown(
        "# 👁️ Vision Compare: YOLO vs Gemma 3 4B\n"
        "Same photo, two kinds of model. **YOLO** is a tiny specialist "
        "(fast, exact boxes, only 80 classes). **Gemma** is a generalist "
        "(understands anything, but slow and can make mistakes)."
    )

    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="filepath", label="Photo")
            conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05,
                             label="YOLO confidence threshold")
            question = gr.Textbox(
                label="Question",
                value="List the objects you see in this image and count them.",
            )
            with gr.Row():
                btn_yolo = gr.Button("Detect with YOLO")
                btn_gemma = gr.Button("Ask Gemma")
            btn_both = gr.Button("Run both", variant="primary")
            btn_pipe = gr.Button("YOLO + Qwen")

        with gr.Column():
            image_out = gr.Image(label="YOLO detections")
            yolo_text = gr.Markdown()
            table = gr.Dataframe(headers=["object", "confidence", "box (x1,y1)-(x2,y2)"],
                                 label="Detections")
            gemma_text = gr.Markdown()
            qwen_text = gr.Markdown()

    btn_yolo.click(detect_yolo, [image_in, conf], [image_out, yolo_text, table])
    btn_gemma.click(ask_gemma, [image_in, question], gemma_text)
    btn_both.click(run_both, [image_in, conf, question],
                   [image_out, yolo_text, table, gemma_text])
    btn_pipe.click(run_pipeline, [image_in, conf, question],
                   [image_out, yolo_text, table, qwen_text])

    gr.Examples([[SAMPLE]], inputs=image_in)


if __name__ == "__main__":
    demo.launch()
