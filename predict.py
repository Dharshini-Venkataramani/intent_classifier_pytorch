import torch
import json
from model import IntentClassifier
from preprocess import encode_sentence

# Load vocab and label mappings saved during training
with open("vocab.json") as f:
    vocab = json.load(f)
with open("labels.json") as f:
    idx_to_label = json.load(f)
    idx_to_label = {int(k): v for k, v in idx_to_label.items()}  # JSON keys load as strings

# Rebuild the model architecture (must match what was trained)
# Use embed_dim=32 since that config gave your best accuracy (85.7%)
model = IntentClassifier(vocab_size=len(vocab), embed_dim=64, num_classes=len(idx_to_label))
model.load_state_dict(torch.load("best_model.pt"))
model.eval()

def predict(text):
    encoded = encode_sentence(text, vocab)
    input_tensor = torch.tensor([encoded], dtype=torch.long)  # batch of 1

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_idx].item()

    predicted_label = idx_to_label[pred_idx]
    return predicted_label, confidence, probs[0].tolist()

if __name__ == "__main__":
    print("Intent Classifier — type a sentence (or 'quit' to exit)\n")
    while True:
        text = input("You: ")
        if text.lower() == "quit":
            break
        label, confidence, all_probs = predict(text)
        print(f"Predicted intent: {label}  (confidence: {confidence:.2%})")

        # Show all class probabilities for transparency
        for i, p in enumerate(all_probs):
            print(f"   {idx_to_label[i]}: {p:.2%}")
        print()