# code adapted from that by Andrej Karpathy

import torch.nn as nn
import torch

class BigramPositionalLanguageModel(nn.Module):
    def __init__(self, vocab_size, size_embedding_dimention, size_context_window):
        super().__init__()
        self.size_context_window = size_context_window
        self.token_embedding_table = nn.Embedding(vocab_size, size_embedding_dimention)
        self.position_embedding_table = nn.Embedding(size_context_window, size_embedding_dimention) # also parameters also referred to as (block_size, n_emb)
        self.self_attention_heads = MultiHeadAttention(4, size_embedding_dimention//4, size_embedding_dimention, size_context_window) # 4 heads of 8-dimentional self-attention
        self.feedforward = FeedForward(size_embedding_dimention)
        self.language_model_head = nn.Linear(size_embedding_dimention, vocab_size) # converts embedding dimention back up to vocab size
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        token_embedding = self.token_embedding_table(idx) # (Batch, Time, Channels_embedding)
        # Channel = what the model currently knows about that token
        # think of channels as features, although that is not strictly true, they are more like coordinate dimentions
        position_embedding = self.position_embedding_table(torch.arange(T)) # (Time, Channels) # set device here
        x = token_embedding + position_embedding # (B, T, C) <- torch expands out position_embedding to have a dimention B to match token_embedding
        x = self.self_attention_heads(x) # apply multiheaded self attention. (B, T, C)
        x = self.feedforward(x) # (B, T, C) - allows info from each head to mix together per token
        logits = self.language_model_head(x) # (Batch, Time, Channels_vocab) 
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
            # crop idx to the last size_context_window tokens
            idx_cond = idx[:, -self.size_context_window:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            probs = nn.functional.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
    
class Head(nn.Module):
    def __init__(self, head_size, size_embedding_dimention, size_context_window):
        super().__init__()
        self.key = nn.Linear(size_embedding_dimention, head_size, bias=False)
        self.query = nn.Linear(size_embedding_dimention, head_size, bias=False)
        self.value = nn.Linear(size_embedding_dimention, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(size_context_window, size_context_window)))
        # gets a triangular pattern of size (block_size, block_size)
        # block_size = time_size
        """
        1, 0, 0, 0, ..., 0
        1, 1, 0, 0, ..., 0
        1, 1, 1, 0, ..., 0
        1, 1, 1, 1, ..., 0
        ¦  ¦  ¦  ¦       ¦
        1, 1, 1, 1, ..., 1
        """

    def forward(self, x):
        batch_size, time, channels = x.shape
        #find key for batch x
        k = self.key(x) # (batch_size, time, head_size)
        #find query for batch x
        q = self.query(x) # (batch_size, time, head_size)
        attention_grid = q @ k.transpose(-2, -1) # (batch_size, time, head_size) @ (batch_size, head_size, time) -> (batch_size, time, time)
        # this is what we want because essentially for each word in the batch we have a grid of all previous words on both axes, one via key transform and the other via query transform
        # scale attention
        attention_grid = attention_grid * (channels**-0.5)
        # we do this to keep the distribution flattened so that we still get a diverse selection of context rather than just one word providing almost all of the context
        # mask future tokens:
        attention_grid = attention_grid.masked_fill(self.tril[:time, :time] == 0, float('-inf'))
        # now we normalise
        attention_grid = torch.nn.functional.softmax(attention_grid, dim=-1) # we now essentially have weights
        #find vector "out" that updates the original word embedding
        v = self.value(x) # "What information should each token in x send to other tokens?"
        out = attention_grid @ v # combine infos from v based on weights from attention_grid
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parrallel """

    def __init__(self, num_heads, head_size, size_embedding_dimention, size_context_window):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size, size_embedding_dimention, size_context_window) for _ in range(num_heads)])

    def forward(self, x):
        return torch.cat([h(x) for h in self.heads], dim=-1) # we concatenate the lists over their channel dimention

class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, size_embedding_dimention):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(size_embedding_dimention, size_embedding_dimention),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)