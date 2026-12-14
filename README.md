# Arabic NER with CAMeLBERT

Named entity recognition for Arabic text, built on the pre-trained
[`CAMeL-Lab/bert-base-arabic-camelbert-mix-ner`](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-mix-ner)
model from Hugging Face, with a small Gradio interface for typing a sentence
and seeing the extracted entities highlighted.

## What it does

The notebook loads the CAMeLBERT token-classification model and runs inference
on a single Arabic sentence. For every token it takes the highest-scoring
label, maps the label to its entity type, and returns the token together with
its type. Tokens that are not entities come back with no type.

Entity types the model predicts:

| Tag | Meaning | Arabic label |
| --- | --- | --- |
| PERS | Person | شخص |
| LOC | Location | مكان |
| ORG | Organisation | منظمة |
| MISC | Miscellaneous | متنوع |

The model outputs the standard BIO scheme, so each type appears as `B-` (start
of an entity) or `I-` (inside an entity), plus `O` for tokens outside any
entity: `B-LOC`, `B-MISC`, `B-ORG`, `B-PERS`, `I-LOC`, `I-MISC`, `I-ORG`,
`I-PERS`, `O`.

The text is tokenised with truncation to 256 tokens, and no fine-tuning or
training step is performed in the notebook: it uses the model as published.

## Demo

The last cell starts a Gradio app with a text box for the Arabic input and a
highlighted-text output, where each entity type gets its own colour. It ships
with three example sentences and calls `demo.launch(share=True)`, which prints
a temporary public URL.

Example input:

```
سافر محمد إلى القاهرة يوم الأحد واجتمع مع شركة جوجل.
```

## Run it

On Google Colab: open the notebook and run the cells top to bottom. The first
cell installs Gradio.

Locally:

```bash
pip install -r requirements.txt
jupyter notebook Arabic_NER-66831bdc-e4d390f8.ipynb
```

The first run downloads roughly 440 MB of model weights from the Hugging Face
Hub, so it needs an internet connection.

To use the model directly:

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch

model_name = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name)
model.eval()
```

## Files

- `Arabic_NER-66831bdc-e4d390f8.ipynb` - the notebook: model loading, the
  `predict` function, and the Gradio demo.
- `requirements.txt` - Python dependencies.
- `.gitignore` - ignores notebooks checkpoints, virtual environments and
  caches.
