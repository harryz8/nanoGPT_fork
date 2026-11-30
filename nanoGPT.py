# code adapted from that by Andrej Karpathy

import torch.nn as nn
import torch

class BigramPositionalLanguageModel(nn.Module):
    def __init__(self, vocab_size, size_embedding_dimention, size_context_window, number_of_heads, number_of_layers, dropout, device, input_h=None):
        super().__init__()
        self.size_context_window = size_context_window
        self.size_embedding_dimention = size_embedding_dimention
        self.input = input_h
        self.token_embedding_table = nn.Embedding(vocab_size, size_embedding_dimention)
        self.position_embedding_table = nn.Embedding(size_context_window, size_embedding_dimention) # also parameters also referred to as (block_size, n_emb)
        self.blocks = nn.Sequential(*[Block(size_embedding_dimention, number_of_heads, size_context_window, dropout) for _ in range(number_of_layers)])
        self.final_layer_norm = nn.LayerNorm(size_embedding_dimention)
        self.language_model_head = nn.Linear(size_embedding_dimention, vocab_size) # converts embedding dimention back up to vocab size
        # language model head converts the features of each token back into kind of "probabilities" of all potential next tokens (characters in this case) in the vocab
        self.device = device
    
    def forward(self, idx, targets=None, index=0):
        B, T = idx.shape
        token_embedding = self.token_embedding_table(idx) # (Batch, Time, Channels_embedding)
        # Channel = what the model currently knows about that token
        # think of channels as features, although that is not strictly true, they are more like coordinate dimentions
        position_embedding = self.position_embedding_table(torch.arange(T, device = self.device)) # (Time, Channels) # set device here
        x = token_embedding + position_embedding # (B, T, C) <- torch expands out position_embedding to have a dimention B to match token_embedding
        x = self.blocks(x)
        x = self.final_layer_norm(x)
        #-----------------------------------------
        steering_vec = torch.zeros(size=x.shape, device = self.device)
        if self.input != None and index != 0:
            steering_vec = self.input[index] - self.input[index-1]
        x = x + steering_vec
        #-----------------------------------------
        logits = self.language_model_head(x) # (Batch, Time, Channels_vocab) 
        # ^ i.e. it gets the probabilities for each next token for that each token, i.e. gets the embedding table row for each token
        if targets == None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C) # flattens first 2 dimentions        
            targets = targets.view(B*T)
            loss = nn.functional.cross_entropy(logits, targets)
        return logits, loss, x
    
    def generate(self, idx, max_new_tokens):
        hidden_layers = []
        for i in range(max_new_tokens):
            # crop idx to the last size_context_window tokens
            idx_cond = idx[:, -self.size_context_window:]
            # get the predictions
            logits, loss, hidden_layer = self(idx_cond, index=i)
            hidden_layers.append(hidden_layer.detach().cpu())
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            probs = nn.functional.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return (idx, hidden_layers)

class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, size_embedding_dimention, number_of_heads, size_context_window, dropout):
        super().__init__()
        head_size = size_embedding_dimention // number_of_heads
        self.self_attention_heads = MultiHeadAttention(4, head_size, size_embedding_dimention, size_context_window, dropout) # 4 heads of 8-dimentional self-attention <- for communication
        self.feedforward = FeedForward(size_embedding_dimention, dropout)  # (B, T, C) - allows info from each head to mix together per token <- for computation
        self.layer_norm_1 = nn.LayerNorm(size_embedding_dimention)
        self.layer_norm_2 = nn.LayerNorm(size_embedding_dimention)

    def forward(self, x):
        x = x + self.self_attention_heads(self.layer_norm_1(x)) # `x +` is the skip connection
        x = x + self.feedforward(self.layer_norm_2(x))
        return x

class Head(nn.Module):
    def __init__(self, head_size, size_embedding_dimention, size_context_window, dropout):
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
        self.dropout = nn.Dropout(dropout)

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
        attention_grid = self.dropout(attention_grid)
        #find vector "out" that updates the original word embedding
        v = self.value(x) # "What information should each token in x send to other tokens?"
        out = attention_grid @ v # combine infos from v based on weights from attention_grid
        return out


class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parrallel """

    def __init__(self, num_heads, head_size, size_embedding_dimention, size_context_window, dropout):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size, size_embedding_dimention, size_context_window, dropout) for _ in range(num_heads)])
        self.projection_layer = nn.Linear(num_heads * head_size, size_embedding_dimention) # this I think is our second half of the value for self-attention, e.g. its W_o for us to essentially do W_v@W_o
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        output_self_attention = torch.cat([h(x) for h in self.heads], dim=-1) # we concatenate the lists over their channel dimention
        out = self.dropout(self.projection_layer(output_self_attention))
        return out

    
class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, size_embedding_dimention, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(size_embedding_dimention, 4*size_embedding_dimention),
            nn.ReLU(),
            nn.Linear(4*size_embedding_dimention, size_embedding_dimention), # another projection layer, it allows the features found by relu to recombine
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)