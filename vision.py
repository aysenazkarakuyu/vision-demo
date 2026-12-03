r"""
Vision Compare: YOLO (small, fast detector) vs Gemma 3 4B (vision LLM).

Upload a photo, then:
  - "Detect and explain"  -> detector sees, code counts, small LLM explains
  - "Compare with Gemma"  -> detector vs Gemma 3 4B, with timings
  Detector = YOLO11n or Focoos fai-detr-m-coco (choose in the UI).

Run with (Focoos needs Python 3.12, so we use the .venv-focoos environment):
    .\run      (run.bat = .venv-focoos\Scripts\python.exe vision.py)
"""

import os

# Windows-on-ARM fix: our Python is x64 running under emulation, and the
# "polars" library (used inside Gradio tables) refuses to start because it
# doesn't recognise the emulated CPU. This skips that check.
# Must be set BEFORE gradio / polars are imported.
os.environ["POLARS_SKIP_CPU_CHECK"] = "1"

import re
import time
import urllib.request
from collections import Counter

import gradio as gr
import ollama
from ultralytics import YOLO
from focoos import MODELS_DIR, InferModel, ModelManager, RuntimeType
from openai import OpenAI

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

# ---------------------------------------------------------------------------
# 1b) Focoos (the hackathon sponsor's library).
#     fai-detr-m-coco = RT-DETR "medium", trained on the same COCO dataset
#     (same 80 classes as YOLO -> fair comparison). 62 MB, bigger than YOLO.
#     We run it as ONNX: the same model in a format that is ~8x faster on CPU.
#     Converting (export) takes ~60 s, so we do it once and reuse the file.
# ---------------------------------------------------------------------------
FOCOOS_NAME = "fai-detr-m-coco"
FOCOOS_ONNX = os.path.join(str(MODELS_DIR), FOCOOS_NAME, "model.onnx")
if not os.path.exists(FOCOOS_ONNX):
    # image_size=480 instead of 640: about 2x faster, same results in our test
    ModelManager.get(FOCOOS_NAME).export(runtime_type=RuntimeType.ONNX_CPU,
                                         image_size=480)
focoos_model = InferModel(FOCOOS_ONNX, runtime_type=RuntimeType.ONNX_CPU)

GEMMA_MODEL = "gemma3:4b"

# ---------------------------------------------------------------------------
# 1c) Two ways to run the small text LLM, both 100% local:
#     - Ollama    (what we used first)  -> qwen2.5:3b
#     - LM Studio (the team's choice)   -> Qwen3 4B
#     LM Studio's local server speaks the OpenAI API format, so we use the
#     openai library, but point it at OUR laptop (localhost), not the internet.
# ---------------------------------------------------------------------------
LLM_OLLAMA = "Ollama · qwen2.5:3b"
LLM_LMSTUDIO = "LM Studio · Qwen3 4B"
# LM Studio's default port is 1234, but on this laptop it started on 1235.
# Check the real port with:  lms server status   (and change it here)
LMSTUDIO_PORT = 1235
lmstudio = OpenAI(base_url=f"http://localhost:{LMSTUDIO_PORT}/v1", api_key="lm-studio")


def ask_llm(llm, rules, user_text):
    """Send the same system rules + user message to the chosen LLM."""
    if llm == LLM_LMSTUDIO:
        response = lmstudio.chat.completions.create(
            model="qwen/qwen3-4b",
            messages=[{"role": "system", "content": rules},
                      # "/no_think" turns off Qwen3's slow "thinking" step
                      {"role": "user", "content": user_text + " /no_think"}],
            temperature=0,
        )
        answer = response.choices[0].message.content
        # Qwen3 still writes an empty <think></think> block -> remove it
        return re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()

    response = ollama.chat(model="qwen2.5:3b",
                           messages=[{"role": "system", "content": rules},
                                     {"role": "user", "content": user_text}],
                           options={"temperature": 0})
    return response["message"]["content"]


def make_summary(detector_name, rows, elapsed):
    """Same summary text for every detector."""
    # Counting is done in CODE, not by a model -> always exact.
    counts = Counter(row[0] for row in rows)
    if counts:
        count_text = ", ".join(f"{n} x {name}" for name, n in counts.most_common())
    else:
        count_text = "nothing found (try a lower confidence)"
    return f"**{detector_name}** found: {count_text}\n\n⏱️ {elapsed:.2f} s"


def detect_focoos(image_path, conf):
    """Run Focoos on one image. Returns the same 3 things as detect_yolo."""
    if image_path is None:
        return None, "Please upload an image first.", []

    start = time.time()
    # threshold = same idea as YOLO's conf; annotate=True draws the boxes
    det = focoos_model(image_path, threshold=conf, annotate=True)
    elapsed = time.time() - start

    rows = []
    for d in det.detections:          # each d has: label, conf, bbox
        x1, y1, x2, y2 = [int(v) for v in d.bbox]
        rows.append([d.label, round(d.conf, 2), f"({x1},{y1}) - ({x2},{y2})"])

    # det.image is already RGB, no need to flip it like YOLO's
    return det.image, make_summary("Focoos", rows, elapsed), rows


def detect(image_path, conf, detector):
    """Pick the detector chosen in the UI. Both return the same format,
    so everything after this (table, Qwen) works with either one."""
    if detector == "Focoos":
        return detect_focoos(image_path, conf)
    return detect_yolo(image_path, conf)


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

    return annotated, make_summary("YOLO", rows, elapsed), rows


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


def explain_with_llm(rows, question, llm):
    facts = detections_to_text(rows)
    rules = ("You help a user understand what a camera detected. "
         "You only know the objects in the detector's list; never mention other objects. "
         "Answer the user's question in a few short lines, one line per object. "
         "Never calculate totals or do any math.")
    start = time.time()
    answer = ask_llm(llm, rules, f"{facts}\nQuestion: {question}")
    elapsed = time.time() - start
    answer = answer.replace("\n", "  \n")   # Markdown: two spaces before \n = new line
    # The numbers shown to the user come from code (facts), not from the LLM.
    return f"**Detector (code):** {facts}\n\n**{llm}** says:\n\n{answer}\n\n⏱️ {elapsed:.2f} s"


# ---------------------------------------------------------------------------
# 2) UI helpers: only presentation. They CALL the functions above
#    (detect, explain_with_llm, ask_gemma) and never change what they compute.
# ---------------------------------------------------------------------------
def summary_card(first, seconds):
    """Small HTML card: '<first> · X s total · 100% local'.
    The first part looks like the label tag a detector draws above a box."""
    return (f'<div class="vc-card"><span class="vc-tag">{first}</span>'
            f' · {seconds:.1f} s total · 100% local</div>')


def message_card(text):
    """Same card, used for empty/error/working states."""
    return f'<div class="vc-card vc-muted">{text}</div>'


ANSWER_EMPTY = "The explanation will appear here."


def plural(n):
    return f"{n} object" if n == 1 else f"{n} objects"


def ui_pipeline(image_path, conf, detector, llm, question):
    """Detector + LLM, in two visible steps (a generator: every `yield`
    updates the screen). Outputs: card, image, answer, summary, table."""
    if image_path is None:
        yield message_card("Upload a photo or pick the example on the left."), None, ANSWER_EMPTY, "", []
        return

    start = time.time()
    annotated, det_text, rows = detect(image_path, conf, detector)
    # Step 1 is done -> show boxes and counts right away, LLM still working.
    yield (summary_card(plural(len(rows)), time.time() - start), annotated,
           f"⏳ **{llm}** is writing the explanation on this laptop…",
           det_text, rows)

    try:
        answer = explain_with_llm(rows, question, llm)
    except Exception as e:  # LLM server not running, wrong port, ...
        answer = (f"**{llm} did not answer.** Start it and try again.  \n"
                  "LM Studio: `lms server start` then `lms load qwen/qwen3-4b`  \n"
                  "Ollama: open the Ollama app.  \n"
                  f"Details: `{e}`")
    # Step 2 done -> final card shows the TOTAL time (detector + LLM).
    yield (summary_card(plural(len(rows)), time.time() - start), annotated,
           answer, det_text, rows)


def ui_compare(image_path, conf, detector, question):
    """Detector and Gemma on the same photo, each with its own time."""
    if image_path is None:
        empty = message_card("Upload a photo or pick the example on the left.")
        yield empty, None, ANSWER_EMPTY, empty, ""
        return

    start = time.time()
    annotated, det_text, rows = detect(image_path, conf, detector)
    det_card = summary_card(f"{detector}: {plural(len(rows))}", time.time() - start)
    yield (det_card, annotated, det_text,
           message_card("⏳ Gemma 3 4B is looking at the photo… this takes a while."), "")

    start = time.time()
    try:
        gemma_answer = ask_gemma(image_path, question)
    except Exception as e:
        gemma_answer = f"**Gemma did not answer.** Is Ollama running?  \nDetails: `{e}`"
    yield (det_card, annotated, det_text,
           summary_card("Gemma 3 4B", time.time() - start), gemma_answer)


# ---------------------------------------------------------------------------
# 3) The demo UI. Theme = Gradio's own theme system; only a few lines of CSS
#    for the summary card.
# ---------------------------------------------------------------------------
theme = gr.themes.Soft(
    primary_hue="violet",
    neutral_hue="slate",
    radius_size="lg",
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "system-ui", "sans-serif"],
).set(
    # light and dark mode: Gradio follows the browser, so set both
    body_background_fill="#F6F4FB",
    body_background_fill_dark="#16131F",
    button_primary_background_fill="#7C3AED",
    button_primary_background_fill_dark="#7C3AED",
    button_primary_background_fill_hover="#6D28D9",
    button_primary_background_fill_hover_dark="#6D28D9",
    block_info_text_color="#4B5563",          # small grey hints: 4.5:1+ on white
)

# CSS variables (var(--...)) come from the theme -> readable in light AND dark.
CSS = """
.vc-header { max-width: 72ch; }
.vc-card { font-size: 1.05rem; padding: 6px 0; color: var(--body-text-color); }
.vc-tag { background: #7C3AED; color: #fff; font-weight: 700;
          padding: 4px 12px; border-radius: 6px; }
"""

DEFAULT_QUESTION = "List the objects you see in this image and count them."
EMPTY = "Pick a photo, then press Detect and explain."

with gr.Blocks(title="Vision Compare", theme=theme, css=CSS) as demo:
    gr.Markdown(
        "# Vision Compare\n"
        "A small detector finds the objects, code counts them, and a small LLM "
        "explains the result. Compare it with Gemma 3 4B, a vision LLM that is "
        "flexible but slow. Everything runs on this laptop.",
        elem_classes="vc-header",
    )

    # ----- Top: all the choices in one row
    with gr.Row():
        detector = gr.Radio(["YOLO", "Focoos"], value="YOLO", label="Detector",
                            info="YOLO11n: 5 MB, fastest · Focoos: 62 MB, more careful")
        llm = gr.Radio([LLM_OLLAMA, LLM_LMSTUDIO], value=LLM_OLLAMA,
                       label="LLM", info="Used by Detect and explain")
        question = gr.Textbox(label="Question", value=DEFAULT_QUESTION, scale=2,
                              info="Gemma gets the same question")

    # ----- Middle: original photo and detections side by side
    with gr.Row(equal_height=False):
        with gr.Column():
            image_in = gr.Image(type="filepath", label="Photo", height=320)
            with gr.Row():
                btn_pipe = gr.Button("Detect and explain", variant="primary", size="lg")
                btn_cmp = gr.Button("Compare with Gemma", variant="secondary", size="lg")
            gr.Examples([[SAMPLE]], inputs=image_in, label="Example photo")
            with gr.Accordion("Settings: confidence threshold", open=False):
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05,
                                 label="Confidence threshold",
                                 info="Lower = more boxes, but more mistakes")

        with gr.Column():
            image_out = gr.Image(label="Detections", interactive=False, height=320)
            card = gr.HTML(message_card(EMPTY))
            answer_md = gr.Markdown(ANSWER_EMPTY, container=True, padding=True)  # framed box: easy to spot
            card_gemma = gr.HTML()
            gemma_md = gr.Markdown(container=True, padding=True, visible=False)
            with gr.Accordion("Detection details", open=False):
                det_md = gr.Markdown()
                table = gr.Dataframe(
                    headers=["object", "confidence", "box (x1,y1)-(x2,y2)"],
                    label="Every box", interactive=False)

    # Each button first clears the other mode's answer, so nothing old stays on screen.
    btn_pipe.click(lambda: ("", gr.update(value="", visible=False)), None, [card_gemma, gemma_md])
    btn_pipe.click(ui_pipeline, [image_in, conf, detector, llm, question],
                   [card, image_out, answer_md, det_md, table])
    # Compare: the detector's counts go into the framed answer box (no empty box).
    btn_cmp.click(lambda: ("", [], gr.update(visible=True)), None, [det_md, table, gemma_md])
    btn_cmp.click(ui_compare, [image_in, conf, detector, question],
                  [card, image_out, answer_md, card_gemma, gemma_md])
    # Focoos scores lower than YOLO: 0.5 on Focoos ≈ 0.25 on YOLO (tested on our photos).
    detector.change(lambda d: 0.5 if d == "Focoos" else 0.25, detector, conf)


if __name__ == "__main__":
    demo.launch()
