from pathlib import Path
import re

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ROOT = Path(__file__).resolve().parents[1] / "models"
ASPECT_PATH = MODEL_ROOT / "aspect_model"
SENTIMENT_PATH = MODEL_ROOT / "sentiment_model"

aspect_tokenizer = AutoTokenizer.from_pretrained(ASPECT_PATH)
aspect_model = AutoModelForTokenClassification.from_pretrained(ASPECT_PATH).to(DEVICE)
sentiment_tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_PATH)
sentiment_model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_PATH).to(DEVICE)
aspect_model.eval()
sentiment_model.eval()

ASPECT_LABELS = ["O", "B-ASP", "I-ASP"]
SENTIMENT_LABELS = ["negative", "neutral", "positive"]


def extract_aspects(text: str) -> list[str]:
    encoded = aspect_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        return_special_tokens_mask=True,
    )
    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)

    with torch.inference_mode():
        logits = aspect_model(input_ids=input_ids, attention_mask=attention_mask).logits

    token_ids = input_ids[0].cpu().tolist()
    special_mask = encoded["special_tokens_mask"][0].tolist()
    predictions = logits.argmax(dim=2)[0].cpu().tolist()
    tokens = aspect_tokenizer.convert_ids_to_tokens(token_ids)

    spans: list[list[str]] = []
    current: list[str] = []

    def finish_span() -> None:
        if current:
            aspect = aspect_tokenizer.convert_tokens_to_string(current).strip()
            if len(aspect) > 1:
                spans.append(aspect)
            current.clear()

    for token, label_id, is_special in zip(tokens, predictions, special_mask):
        if is_special:
            continue
        label = ASPECT_LABELS[label_id]
        if label == "B-ASP":
            finish_span()
            current.append(token)
        elif label == "I-ASP":
            current.append(token)
        else:
            finish_span()
    finish_span()

    # Keep first-mention order while dropping duplicate predictions.
    return list(dict.fromkeys(spans))


def build_focused_context(text: str, aspect: str) -> str:
    chunks = re.split(
        r"(?<=[.!?;])\\s+|\\b(?:but|however|although|while|whereas)\\b",
        text,
        flags=re.IGNORECASE,
    )
    aspect_pattern = re.compile(rf"(?<!\\w){re.escape(aspect)}(?!\\w)", re.IGNORECASE)
    selected = [chunk.strip() for chunk in chunks if aspect_pattern.search(chunk)]
    return " ".join(selected) if selected else text


def predict_sentiment(text: str, aspect: str) -> str:
    focused_context = build_focused_context(text, aspect)

    # Match the single-text format used by code/model_sentiment.py during training.
    model_input = f"{focused_context} [SEP] aspect: {aspect}"
    encoded = sentiment_tokenizer(
        model_input,
        return_tensors="pt",
        truncation=True,
    )
    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)

    with torch.inference_mode():
        logits = sentiment_model(input_ids=input_ids, attention_mask=attention_mask).logits

    prediction = logits.argmax(dim=1).item()
    return SENTIMENT_LABELS[prediction]


def analyze(text: str) -> dict:
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    aspects = extract_aspects(text)
    return {
        "text": text,
        "results": [
            {"aspect": aspect, "sentiment": predict_sentiment(text, aspect)}
            for aspect in aspects
        ],
    }


if __name__ == "__main__":
    examples = [
        "The food is amazing and the waiter is bad.",
        "The pizza was delicious but the drinks were terrible.",
    ]
    for example in examples:
        print(analyze(example))
