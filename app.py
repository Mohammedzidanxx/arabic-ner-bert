"""Arabic Named Entity Recognition demo using CAMeLBERT.

Model: CAMeL-Lab/bert-base-arabic-camelbert-mix-ner, used as published.
There is no fine-tuning, training or evaluation step in this project: the
pretrained model is loaded and run for inference only.
"""

import gradio as gr
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

MODEL_NAME = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"
MAX_LENGTH = 256

# Loaded once at import time so the Space caches the weights between requests.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
model.eval()

# The model's labels are B-/I- for PERS, LOC, ORG and MISC, plus O.
ARABIC_LABELS = {
    "PERS": "شخص",
    "LOC": "مكان",
    "ORG": "منظمة",
    "MISC": "متنوع",
}

COLOR_MAP = {
    "شخص": "#ffd6a5",
    "مكان": "#caffbf",
    "منظمة": "#9bf6ff",
    "متنوع": "#ffc6ff",
}


def predict(text):
    if not text or not text.strip():
        return []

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

    result = []
    for token, pred_id in zip(tokens, predicted_ids):
        if token in tokenizer.all_special_tokens:
            continue

        label = model.config.id2label[pred_id]
        word = token.replace("##", "")

        if label == "O":
            result.append((word, None))
        else:
            kind = label.split("-")[-1]
            result.append((word, ARABIC_LABELS.get(kind, kind)))

    return result


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        label="النص العربي",
        lines=3,
        placeholder="اكتب جملة فيها أسماء أشخاص أو أماكن أو شركات",
    ),
    outputs=gr.HighlightedText(
        label="الكيانات المستخرجة",
        color_map=COLOR_MAP,
    ),
    title="استخراج الكيانات المسماة من النص العربي",
    description="Named Entity Recognition باستخدام CAMeLBERT من Hugging Face",
    examples=[
        ["سافر محمد إلى القاهرة يوم الأحد واجتمع مع شركة جوجل."],
        ["أعلنت وزارة الصحة في مصر عن حملة جديدة بالتعاون مع منظمة الصحة العالمية."],
        ["التقى أحمد في مطار دبي مع ممثل شركة مايكروسوفت."],
    ],
)

if __name__ == "__main__":
    demo.launch()
