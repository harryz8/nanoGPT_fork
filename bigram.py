import torch.nn as nn
import torch

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size) # tensor of shape [vocab_size, vocab_size]
    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx) # (Batch, Time, Channels)
        # ^ i.e. it gets the probabilities for each next token for that each token, i.e. gets the embedding table row for each token
        if targets == None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C) # flattens first 2 dimentions        
            targets = targets.view(B*T)
            loss = nn.functional.cross_entropy(logits, targets)
        return logits, loss
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            probs = nn.functional.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx