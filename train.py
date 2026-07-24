import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.pytorch

from data import data
from preprocess import build_vocab, encode_sentence
from model import IntentClassifier

# --- Prepare data ---
sentences = [d[0] for d in data]
labels = [d[1] for d in data]

label_list = sorted(set(labels))
label_to_idx = {l: i for i, l in enumerate(label_list)}
idx_to_label = {i: l for l, i in label_to_idx.items()}

vocab = build_vocab(sentences)
X = [encode_sentence(s, vocab) for s in sentences]
y = [label_to_idx[l] for l in labels]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

X_train_t = torch.tensor(X_train, dtype=torch.long)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.long)
y_test_t = torch.tensor(y_test, dtype=torch.long)

def train_one_run(embed_dim, lr, epochs):
    model = IntentClassifier(vocab_size=len(vocab), embed_dim=embed_dim, num_classes=len(label_list))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    with mlflow.start_run():
        # Log hyperparameters
        mlflow.log_param("embed_dim", embed_dim)
        mlflow.log_param("learning_rate", lr)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("vocab_size", len(vocab))

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_train_t)
            loss = criterion(outputs, y_train_t)
            loss.backward()
            optimizer.step()

            # Log training loss per epoch
            mlflow.log_metric("train_loss", loss.item(), step=epoch)
            print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.4f}")

        # Evaluate on test set
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_t)
            test_preds = torch.argmax(test_outputs, dim=1)
            accuracy = (test_preds == y_test_t).float().mean().item()

        mlflow.log_metric("test_accuracy", accuracy)
        print(f"Test Accuracy: {accuracy:.4f}")

        # Save model weights manually and log as an MLflow artifact
        # (avoids torch.export tracing issues with newer MLflow/PyTorch versions)
        torch.save(model.state_dict(), "temp_model.pt")
        mlflow.log_artifact("temp_model.pt")

        return model, accuracy, vocab, label_to_idx, idx_to_label

if __name__ == "__main__":
    mlflow.set_experiment("intent-classifier")

    # Run multiple experiments with different hyperparameters
    configs = [
        {"embed_dim": 32, "lr": 0.01, "epochs": 50},
        {"embed_dim": 64, "lr": 0.01, "epochs": 50},
        {"embed_dim": 64, "lr": 0.001, "epochs": 100},
    ]

    best_acc = 0
    best_model = None
    for cfg in configs:
        print(f"\n=== Running config: {cfg} ===")
        model, acc, vocab, label_to_idx, idx_to_label = train_one_run(**cfg)
        if acc > best_acc:
            best_acc = acc
            best_model = model

    print(f"\nBest test accuracy across runs: {best_acc:.4f}")

    # Save best model + vocab for serving later
    torch.save(best_model.state_dict(), "best_model.pt")
    import json
    with open("vocab.json", "w") as f:
        json.dump(vocab, f)
    with open("labels.json", "w") as f:
        json.dump(idx_to_label, f)