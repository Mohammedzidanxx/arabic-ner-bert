# استخراج الكيانات المسماة من النص العربي — Arabic NER demo

A single-file Streamlit app that finds people, places, organisations and
miscellaneous named entities in Arabic text and highlights them in place.

Demo: type (or pick) an Arabic sentence, press **استخرج الكيانات**, and the
sentence comes back as one right-to-left paragraph with each entity in its own
colour: شخص (Person), مكان (Place), منظمة (Organisation), متنوع (Misc).

## Model

`CAMeL-Lab/bert-base-arabic-camelbert-mix-ner` from Hugging Face, **used as
published**. There is no fine-tuning, training or evaluation step in this
project: the pretrained model is loaded and run for inference only.

- 108M parameters, 433 MB in float32
- labels: `B-/I-` for `PERS`, `LOC`, `ORG`, `MISC`, plus `O`
- the model emits `PERS` (not `PER`), which is what the label map keys on

## Files

| file | what it is |
| --- | --- |
| `app.py` | the whole app: model loading, inference, RTL rendering, UI |
| `requirements.txt` | streamlit, transformers and the CPU build of torch |
| `README.md` | this file |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads about 200 MB of torch and 440 MB of model weights.

## Deploy on Streamlit Community Cloud

1. Push these three files to a GitHub repo, at the repo root.
2. Open <https://share.streamlit.io> and choose **Create app** →
   **Deploy a public app from GitHub**.
3. Fill in: **Repository** `your-username/your-repo`, **Branch** `main`,
   **Main file path** `app.py`.
4. Optionally set the app URL, then press **Deploy**.
5. The first build installs the requirements and downloads the model, so give
   it a few minutes. Later pushes to the repo redeploy automatically.

Python 3.11 or 3.12 is a good pick; torch and transformers both ship wheels for
those versions.

## Memory

The free tier gives each app about 1 GB of RAM. Measured peak resident memory
with the model loaded and a prediction done: **about 890 MB** (torch 2.14 CPU,
transformers 5.20, streamlit 1.65). That fits, but there is not much headroom.

What keeps it there:

- one copy of the model, cached with `@st.cache_resource`, so it is not
  reloaded on every interaction;
- float32 on CPU, no half precision and no second copy of the weights;
- a CPU-only torch wheel. The default PyPI wheel bundles CUDA and the NVIDIA
  libraries, which is several GB and would not fit, so `requirements.txt`
  points at `download.pytorch.org/whl/cpu`.

If the app is killed for running out of memory, the options are more memory on
a paid tier or a smaller checkpoint.

## Rendering note

The result is one `<div dir="rtl" lang="ar">` paragraph with `direction:rtl`,
`unicode-bidi:plaintext` and `text-align:right`, and one `<span>` per entity
inside it. That matters: if every token is its own box (as Gradio's
`HighlightedText` does), the browser lays the boxes out in logical order and an
Arabic sentence comes out reversed.

`predict()` also rebuilds words before rendering. WordPiece splits a word into
`##` continuations and the component would glue them together, so the pieces
are joined back into whole words first; neighbouring words with the same label
are then merged into one highlighted span. All text from the user is
HTML-escaped before it goes into the page.
