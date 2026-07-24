import re
from collections import Counter

def tokenize(text):
    # Lowercase, strip punctuation, split into words
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()

def build_vocab(sentences, min_freq=1):
    counter = Counter()
    for s in sentences:
        counter.update(tokenize(s))
    # Reserve index 0 for padding/unknown words
    vocab = {"<UNK>": 0}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab

def encode_sentence(sentence, vocab, max_len=15):
    tokens = tokenize(sentence)
    ids = [vocab.get(t, vocab["<UNK>"]) for t in tokens]
    # Pad or truncate to fixed length
    if len(ids) < max_len:
        ids = ids + [0] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    return ids