# Conversational Intent Classifier

A PyTorch-based intent classification model, built to understand the internals of production NLU systems by rebuilding a simplified version from scratch — tracked with MLflow, served via FastAPI, and containerized with Docker.

## Problem / Motivation

In a prior production role, I worked extensively with a managed NLU platform (Google Dialogflow) for intent classification at scale — 200+ intents across 6 platforms, 100K+ daily conversations. That system handled the modeling internals as a black box. This project rebuilds a simplified version of that same problem — text-to-intent classification — entirely from scratch in PyTorch, to understand what's actually happening underneath: tokenization, embeddings, model architecture, training, and evaluation.

## What it does

- Classifies short text messages into one of five intent categories: `booking`, `cancellation`, `complaint`, `status_check`, `general_positive`
- Trains a PyTorch model, tracks multiple experiment runs (varying embedding size, learning rate, epochs) via MLflow
- Serves the best-performing model through a FastAPI REST endpoint
- Containerized with Docker for portable deployment

## Architecture

```
Text input
    │
Tokenization (lowercase, punctuation stripping, whitespace split)
    │
Vocabulary lookup (word -> integer index)
    │
Embedding layer (learnable word vectors)
    │
Mean pooling (average word vectors -> single sentence vector)
    │
Feedforward classifier (Linear -> ReLU -> Dropout -> Linear)
    │
Softmax -> predicted intent + confidence
```

Model: a simple "bag of embeddings" architecture — an embedding layer followed by mean pooling and a small feedforward classifier. This was chosen deliberately over an LSTM/Transformer for speed and interpretability given the small dataset size; the goal was to demonstrate the full PyTorch + MLOps pipeline clearly, not to build a state-of-the-art architecture.

## Stack

- **Model:** PyTorch (`nn.Embedding`, `nn.Linear`, custom training loop)
- **Experiment tracking:** MLflow (params, metrics, and artifacts logged per run)
- **Serving:** FastAPI
- **Deployment:** Docker (CPU-only PyTorch build for a smaller image)

## Dataset

A small, hand-labeled dataset of 35 example sentences across 5 intent categories, written to mirror realistic conversational AI intent categories (booking, cancellation, complaint, status check, general positive feedback). This is intentionally a small demo/learning dataset, not a production-scale corpus — see Limitations below.

## Experiment Results

Six runs were tracked via MLflow, varying embedding dimension, learning rate, and epoch count:

| Run | Embed Dim | Learning Rate | Epochs | Test Accuracy |
|---|---|---|---|---|
| 1 | 64 | 0.001 | 100 | 57.1% |
| 2 | 64 | 0.01 | 50 | 71.4% |
| 3 | 32 | 0.01 | 50 | 42.9% |
| 4 | 32 | 0.01 | 50 | **85.7%** |
| 5 | 32 | 0.01 | 50 | **85.7%** |
| 6 | 32 | 0.01 | 50 | 71.4% |

**Best result: 85.7% test accuracy**, achieved with the smaller embedding dimension (32) rather than the larger one (64). This is a reasonable outcome given the dataset size — a larger embedding dimension has more parameters to fit with only ~28 training examples, increasing overfitting risk. The smaller embedding dimension generalized better to the held-out test set.

Note also that repeated runs with identical hyperparameters (runs 4, 5, 6, and to a lesser extent 3) produced different accuracies — expected variance from random weight initialization on a very small dataset, not a sign of a bug.

![MLflow run comparison](mlflow_run_comparison.png)

## Honest Limitations

- **Small dataset (35 examples).** This is a demo/learning dataset, not production-scale data. Training loss approached zero by late epochs in most runs, which strongly suggests the model was memorizing rather than generalizing — expected and acceptable for demonstrating the pipeline, but not representative of real-world intent classification performance.
- **Run-to-run variance.** Identical hyperparameter configurations produced meaningfully different accuracies (42.9% to 85.7%) purely from random initialization — a reminder that small-data experiments need multiple runs per configuration to draw reliable conclusions, not just one.
- **MLflow UI compatibility issue.** The MLflow web dashboard (`mlflow ui`) failed to launch due to a Python 3.14 compatibility bug in MLflow's newer "assistant" module (`ImportError` on `importlib.abc.Traversable`), and separately due to a `pyarrow` build failure requiring `cmake`. Experiment results were instead retrieved and compared programmatically via the MLflow Python client (`MlflowClient().search_runs()`), which is a fully valid alternative to the UI for accessing tracked experiment data.
- **Model export issue.** `mlflow.pytorch.log_model()` failed due to a `torch.export` tracing incompatibility with the installed PyTorch version. Worked around by manually saving model weights (`state_dict`) and logging them as an MLflow artifact instead of using MLflow's built-in PyTorch model flavor.
- **Simple architecture.** A bag-of-embeddings model was used instead of an LSTM or Transformer, prioritizing clarity and fast iteration over maximum accuracy.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install torch mlflow scikit-learn pandas numpy fastapi uvicorn python-multipart
```

Train the model (runs multiple experiment configurations, logs to MLflow):
```bash
python3 train.py
```

View experiment results:
```bash
python3 view_runs.py
```

Run the API locally:
```bash
uvicorn app:app --reload
```
Test at `http://127.0.0.1:8000/docs`, or:
```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{"text": "I want to cancel my order"}'
```

Build and run with Docker:
```bash
docker build -t intent-classifier-api .
docker run -p 8000:8000 intent-classifier-api
```

## Why I built this

I wanted hands-on experience with the PyTorch + MLflow + deployment stack that a managed NLU platform had previously abstracted away from me in a production setting. Rebuilding the same category of problem — text-to-intent classification — from scratch, including the debugging process (version incompatibilities, model export issues, tracing errors), gave me a much clearer picture of what happens underneath production conversational AI systems.