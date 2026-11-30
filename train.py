#Code from https://www.youtube.com/watch?v=kCc8FmEb1nY

import torch
from nanoGPT import BigramPositionalLanguageModel

def get_batch(data, context_window_size, batch_size, device):
    # torch.manual_seed()
    random_offsets = torch.randint(len(data) - context_window_size, (batch_size, )) # gets batch_size random numbers between 0 and len(data)-context_window_size
    inputs = torch.stack([data[i:i+context_window_size] for i in random_offsets])
    labels = torch.stack([data[i+1:i+context_window_size+1] for i in random_offsets])
    inputs = inputs.to(device)
    labels = labels.to(device)
    return inputs, labels

@torch.no_grad()
def estimate_loss(model, train_data, val_data, eval_iters, context_window_size, batch_size, device):
    out = {}
    model.eval()
    for split in [["train", train_data], ["validate", val_data]]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split[1], context_window_size, batch_size, device)
            logits, loss, _ = model(X, Y)
            losses[k] = loss.item()
        out[split[0]] = losses.mean()
    model.train()
    return out

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)

    # hyperparameters
    context_window_size = 256 # block_size
    batch_size = 64
    max_iters = 5000
    learning_rate = 3e-4
    eval_iters = 200
    eval_interval = 500
    size_embedding_dimention = 384
    number_of_heads = 6
    number_of_layers = 6
    dropout = 0.2

    # torch.manual_seed(1337)
    torch.manual_seed(1258)


    text = ""
    with open("input.txt", "r") as file:
        text = file.read()
    #usually byte pair encoding goes here
    chars = sorted(set(text))
    vocab_size = len(chars)
    charToIndex = {ch:i for i,ch in enumerate(chars)}
    indexToChar = {i:ch for i,ch in enumerate(chars)}
    def encode(string):
        output = []
        for char in string:
            output.append(charToIndex[char])
        return output
    def decode(index_arr):
        string = ""
        for index in index_arr:
            string += indexToChar[index]
        return string

    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9*len(data))
    train_data = data[:n]
    val_data = data[n:]

    # Think of it like this:
    # inputs = train_data[:context_window_size]
    # labels = train_data[1:context_window_size+1]

    # inputs, labels = get_batch(train_data, context_window_size, batch_size)

    model = BigramPositionalLanguageModel(vocab_size, size_embedding_dimention, context_window_size, number_of_heads, number_of_layers, dropout, device)
    model = model.to(device)

    # out, loss = model(inputs, labels)
    # idx = torch.zeros((1, 1), dtype=torch.long)
    # print(decode(model.generate(idx, max_new_tokens=100)[0].tolist()))

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # training
    batch_size = 32
    for steps in range(max_iters):
        if steps % eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, eval_iters, context_window_size, batch_size, device)
            print(f"Step: {steps}, train loss: {losses['train']:.4f}, val loss: {losses['validate']:.4f}")
        inputs, labels = get_batch(train_data, context_window_size, batch_size, device)
        logits, loss, _ = model(inputs, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), 'nanoGPT2.pth')

    # context = torch.zeros((1, 1), dtype=torch.long, device=device)
    # print(decode(model.generate(context, max_new_tokens=1000)[0].tolist()))


if __name__ == "__main__":
    main()