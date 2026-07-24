import torch
import torch.nn as nn

class IntentClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        # Embedding layer: maps word index -> learnable vector
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # Simple feedforward classifier on top of averaged embeddings
        self.fc1 = nn.Linear(embed_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)              # (batch_size, seq_len, embed_dim)
        pooled = embedded.mean(dim=1)              # average across the sentence -> (batch_size, embed_dim)
        hidden = self.relu(self.fc1(pooled))
        hidden = self.dropout(hidden)
        logits = self.fc2(hidden)                  # (batch_size, num_classes)
        return logits