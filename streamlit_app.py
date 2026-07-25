import streamlit as st
import torch
import json
from model import IntentClassifier
from preprocess import encode_sentence

st.set_page_config(page_title="Intent Classifier", layout="centered")

# --- Load model and mappings once, cached across reruns ---
@st.cache_resource
def load_model():
    with open("vocab.json") as f:
        vocab = json.load(f)
    with open("labels.json") as f:
        idx_to_label = json.load(f)
        idx_to_label = {int(k): v for k, v in idx_to_label.items()}

    model = IntentClassifier(vocab_size=len(vocab), embed_dim=64, num_classes=len(idx_to_label))
    model.load_state_dict(torch.load("best_model.pt"))
    model.eval()
    return model, vocab, idx_to_label

model, vocab, idx_to_label = load_model()

def predict(text):
    encoded = encode_sentence(text, vocab)
    input_tensor = torch.tensor([encoded], dtype=torch.long)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
    return idx_to_label[pred_idx], probs[0].tolist()

# --- UI ---
st.title("Conversational Intent Classifier")
st.write("A PyTorch model trained to classify short messages into intent categories.")

text_input = st.text_input("Enter a message:", placeholder="e.g., I want to cancel my order")

if st.button("Classify Intent"):
    if not text_input.strip():
        st.warning("Please enter a message first.")
    else:
        label, all_probs = predict(text_input)
        st.success(f"**Predicted Intent:** {label}")

        st.write("**Confidence by intent:**")
        for i, p in enumerate(all_probs):
            intent_name = idx_to_label[i]
            st.progress(p, text=f"{intent_name}: {p:.1%}")

st.divider()
st.caption("Model: PyTorch embedding + feedforward classifier | Tracked via MLflow | Trained on 5 intent categories")