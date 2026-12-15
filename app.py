"""Arabic Named Entity Recognition demo using CAMeLBERT.

Model: CAMeL-Lab/bert-base-arabic-camelbert-mix-ner, used as published.
There is no fine-tuning, training or evaluation step in this project: the
pretrained model is loaded and run for inference only.
"""

import html

import streamlit as st
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

MODEL_NAME = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"
MAX_LENGTH = 256

# The model's labels are B-/I- for PERS, LOC, ORG and MISC, plus O.
ARABIC_LABELS = {
    "PERS": "شخص",
    "LOC": "مكان",
    "ORG": "منظمة",
    "MISC": "متنوع",
}
LABEL_EN = {
    "شخص": "Person",
    "مكان": "Place",
    "منظمة": "Organisation",
    "متنوع": "Misc",
}
COLOR_MAP = {
    "شخص": "#ffd6a5",
    "مكان": "#caffbf",
    "منظمة": "#9bf6ff",
    "متنوع": "#ffc6ff",
}

EXAMPLES = [
    "سافر محمد إلى القاهرة يوم الأحد واجتمع مع شركة جوجل.",
    "أعلنت وزارة الصحة في مصر عن حملة جديدة بالتعاون مع منظمة الصحة العالمية.",
    "التقى أحمد في مطار دبي مع ممثل شركة مايكروسوفت.",
]

# The result is one RTL paragraph. direction/unicode-bidi are set on the
# container so the browser lays the sentence out right-to-left as a whole,
# instead of treating every highlighted token as its own bidi island.
PARAGRAPH = (
    '<div id="ner-out" dir="rtl" lang="ar" style="direction:rtl;unicode-bidi:plaintext;'
    'text-align:right;font-size:1.15rem;line-height:2.2;padding:4px 2px 2px;">'
    "{}</div>"
)
ENTITY = (
    '<span style="background:{bg};color:#1a1a1a;border-radius:6px;'
    'padding:1px 6px;white-space:nowrap;">{word}</span>'
)
LEGEND = (
    '<div id="ner-legend" dir="rtl" lang="ar" style="direction:rtl;text-align:right;'
    'font-size:.85rem;opacity:.85;margin-top:10px;">'
    + "".join(
        f'<span style="background:{bg};color:#1a1a1a;border-radius:6px;'
        f'padding:1px 8px;margin-inline-start:8px;">{name} · {LABEL_EN[name]}</span>'
        for name, bg in COLOR_MAP.items()
    )
    + "</div>"
)
EMPTY = (
    '<div id="ner-out" dir="rtl" lang="ar" style="direction:rtl;text-align:right;'
    'opacity:.6;padding:4px 2px;">اكتب جملة عربية لعرض الكيانات.</div>' + LEGEND
)


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the tokenizer and model once per running app, not per request.

    float32 on CPU and a single cached copy: the free tier has about 1 GB of
    RAM, so there is no room for a second set of weights or a half-precision
    duplicate.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
    # float32 is the checkpoint's own precision; nothing is downcast here.
    model.eval()
    return tokenizer, model


def _tagged_tokens(text, tokenizer, model):
    """Run the model and return [(token, label)] with special tokens dropped."""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    predicted_ids = torch.argmax(logits, dim=-1)[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    tagged = []
    for token, pred_id in zip(tokens, predicted_ids):
        if token in tokenizer.all_special_tokens:
            continue
        tagged.append((token, model.config.id2label[pred_id]))
    return tagged


def _words(tagged):
    """Rebuild whole words: a subword continuation joins the word before it.

    WordPiece marks continuations with "##" and SentencePiece with a leading
    "_" (shown as the U+2581 character), so both are handled. A word takes the
    entity label of any of its pieces, otherwise O.
    """
    words = []
    for token, label in tagged:
        continuation = token.startswith("##") or token.startswith("\u2581")
        piece = token[2:] if token.startswith("##") else token.lstrip("\u2581")
        if not piece:
            continue
        if continuation and words:
            words[-1][0] += piece
            if words[-1][1] == "O" and label != "O":
                words[-1][1] = label
        else:
            words.append([piece, label])
    return words


def _runs(words):
    """Group neighbouring words with the same label, keeping the glue between them.

    Arabic punctuation must not be pushed away from the word it follows, so a
    space is only added where the neighbouring characters call for one.
    """
    no_space_before = set(".,!?،؛:٪%…)]}»\"'")
    no_space_after = set("([{«\"'")

    runs = []
    previous = ""
    for word, label in words:
        glue = ""
        if previous and word[0] not in no_space_before and previous[-1] not in no_space_after:
            glue = " "
        if runs and runs[-1][0] == label:
            runs[-1][1].append((glue, word))
        else:
            runs.append([label, [(glue, word)]])
        previous = word
    return runs


def render(text, tokenizer, model):
    """Return the sentence as one RTL paragraph with entities highlighted."""
    if not text or not text.strip():
        return EMPTY

    words = _words(_tagged_tokens(text, tokenizer, model))
    if not words:
        return EMPTY

    # One highlighted span per entity, with the whole sentence inside a single
    # right-to-left paragraph: the browser then orders the Arabic words as one
    # text run instead of treating each highlighted token as its own island.
    parts = []
    for label, items in _runs(words):
        lead = items[0][0]
        phrase = html.escape(items[0][1]) + "".join(
            glue + html.escape(word) for glue, word in items[1:]
        )
        if label == "O":
            parts.append(lead + phrase)
        else:
            name = ARABIC_LABELS.get(label.split("-")[-1], label)
            parts.append(lead + ENTITY.format(bg=COLOR_MAP.get(name, "#e5e7eb"), word=phrase))

    return PARAGRAPH.format("".join(parts)) + LEGEND


CSS = """
<style>
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input,
.stTextArea textarea,
.stTextInput input {
    direction: rtl;
    text-align: right;
    font-size: 1.05rem;
    line-height: 1.9;
}
[data-testid="stTextArea"] label p,
[data-testid="stWidgetLabel"] p {
    direction: rtl;
    text-align: right;
}
</style>
"""


def _load_example(sentence):
    st.session_state.text = sentence


st.set_page_config(
    page_title="Arabic NER — CAMeLBERT",
    page_icon="🔤",
    layout="centered",
)
st.markdown(CSS, unsafe_allow_html=True)

st.title("استخراج الكيانات المسماة من النص العربي")
st.caption(
    "Arabic Named Entity Recognition · CAMeLBERT (CAMeL-Lab) · "
    "الموديل مستخدم كما هو من غير أي تدريب إضافي"
)

if "text" not in st.session_state:
    st.session_state.text = ""

st.text_area(
    "النص العربي (Arabic text)",
    key="text",
    height=120,
    placeholder="اكتب جملة فيها أسماء أشخاص أو أماكن أو شركات",
)

submitted = st.button("استخرج الكيانات (Extract entities)", type="primary", use_container_width=True)

st.caption("أمثلة (Examples)")
for example in EXAMPLES:
    st.button(example, on_click=_load_example, args=(example,), use_container_width=True)

st.markdown("**الكيانات المستخرجة (Extracted entities)**")

if submitted:
    tokenizer, model = load_model()
    with st.spinner("جاري التحليل… (analysing)"):
        result = render(st.session_state.text, tokenizer, model)
    st.html(result)
else:
    st.html(EMPTY)
