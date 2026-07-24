from fastapi import FastAPI
from pydantic import BaseModel
import torch
import json
from model import IntentClassifier
from preprocess import encode_sentence

app = FastAPI(title="Intent Classifier API")

# --- Load model and mappings once at startup ---
with open("vocab.json") as f:
    vocab = json.load(f)
with open("labels.json") as f:
    idx_to_label = json.load(f)
    idx_to_label = {int(k): v for k, v in idx_to_label.items()}

model = IntentClassifier(vocab_size=len(vocab), embed_dim=64, num_classes=len(idx_to_label))
model.load_state_dict(torch.load("best_model.pt"))
model.eval()

# --- Request/response schemas ---
class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    intent: str
    confidence: float
    all_probabilities: dict

# --- Endpoint ---
@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    encoded = encode_sentence(request.text, vocab)
    input_tensor = torch.tensor([encoded], dtype=torch.long)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_idx].item()

    all_probs = {idx_to_label[i]: round(p, 4) for i, p in enumerate(probs[0].tolist())}

    return PredictResponse(
        intent=idx_to_label[pred_idx],
        confidence=round(confidence, 4),
        all_probabilities=all_probs
    )

@app.get("/")
def root():
    return {"message": "Intent Classifier API is running. POST to /predict with {'text': 'your sentence'}"}