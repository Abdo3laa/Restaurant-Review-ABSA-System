# Restaurant Review Aspect-Based Sentiment Analysis

An end-to-end NLP project that extracts aspects mentioned in restaurant reviews and predicts sentiment for each aspect. The system combines two fine-tuned DistilBERT models with a Flask web application for single-review and batch analysis.

## What it does

1. **Aspect extraction:** a token-classification model predicts BIO tags (B-ASP, I-ASP, O) over review text.
2. **Aspect-aware sentiment:** a sequence-classification model predicts negative, neutral, or positive sentiment for each extracted aspect.
3. **Inference and reporting:** the Flask application accepts text or CSV/TXT uploads, returns structured results, and provides visual summaries and CSV export.

Example output:

    {
      "text": "The pizza was delicious but the service was slow.",
      "results": [
        {"aspect": "pizza", "sentiment": "positive"},
        {"aspect": "service", "sentiment": "negative"}
      ]
    }

## Repository layout

    app/
      app.py                 Flask routes and batch-processing interface
      absa.py                Model loading and inference used by the app
      templates/index.html   Web interface and Plotly charts
    code/
      model_aspect.py        BIO token-classification training
      model_sentiment.py     Aspect-aware sentiment training
      inference.py           Inference implementation and examples
      data_prep.ipynb        Dataset preparation and exploration
    data/
      raw/                   Source restaurant-review XML
      processed/             Train and test CSV files
    requirements.txt

Model checkpoints are generated under models/ during training and are intentionally excluded from Git. The trained model files are required to run inference.

## Setup

Use Python 3.10 or newer in a virtual environment.

    python -m venv .venv
    # Windows:
    .venv\Scripts\activate
    # macOS/Linux:
    source .venv/bin/activate
    python -m pip install -r requirements.txt

The processed training files are expected at:

- data/processed/train_sentiment.csv
- data/processed/test_sentiment.csv

Each file should include sentence, aspect, and sentiment; the aspect-training data also requires character-offset columns from and to.

## Train the models

Run the training scripts from the repository root. They use repository-relative data and checkpoint paths.

    python code/model_aspect.py
    python code/model_sentiment.py

The scripts save checkpoints to models/aspect_model/ and models/sentiment_model/. Training downloads the distilbert-base-uncased checkpoint and evaluation dependencies on first use.

## Run the application

After both checkpoints have been created:

    python app/app.py

Open http://127.0.0.1:5000. Flask debug mode is off by default; set FLASK_DEBUG=1 only for local development.

### Application endpoints

- GET / - web interface
- POST /analyze/text - JSON body such as {"text": "The food was excellent."}
- POST /analyze/file - multipart CSV or TXT upload; CSV options include header handling and review-text column selection
- POST /download/csv - JSON records from an analysis response

## Reported evaluation

The project evaluation recorded:

| Task | Metric | Reported result |
| --- | --- | ---: |
| Aspect extraction | Recall | 0.8121 |
| Aspect extraction | F1 | 0.4803 |
| Sentiment classification | Accuracy | 0.7980 |
| Sentiment classification | Macro F1 | 0.7267 |

These are project-reported values. For a reproducible comparison, record the dataset version, split strategy, random seed, package versions, and model checkpoint alongside the evaluation output. Review-level or restaurant-level splitting is preferable to avoid overlap between closely related examples.

## Current limitations

- Aspect sentiment depends on the quality of the extracted aspect and the training data.
- The context-selection heuristic is rule-based; implicit sentiment, sarcasm, and complex sentence structure can reduce accuracy.
- Checkpoints are not committed, so users need to train the models locally before starting the app.
- The repository's evaluation results should be accompanied by the exact data split and training environment when reused or compared.

## Main technologies

Python, PyTorch, Hugging Face Transformers, DistilBERT, Datasets, Evaluate, seqeval, pandas, Flask, and Plotly.
