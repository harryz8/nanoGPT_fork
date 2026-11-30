#Code from https://www.youtube.com/watch?v=kCc8FmEb1nY

import torch
from nanoGPT import BigramPositionalLanguageModel

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # hyperparameters
    context_window_size = 256 # block_size
    size_embedding_dimention = 384
    number_of_heads = 6
    number_of_layers = 6
    dropout = 0.2

    # torch.manual_seed(1337)

    text = ""
    with open("input.txt", "r") as file:
        text = file.read()
    #usually byte pair encoding goes here
    chars = sorted(set(text))
    vocab_size = len(chars)
    indexToChar = {i:ch for i,ch in enumerate(chars)}
    def decode(index_arr):
        string = ""
        for index in index_arr:
            string += indexToChar[index]
        return string

    # Think of it like this:
    # inputs = train_data[:context_window_size]
    # labels = train_data[1:context_window_size+1]

    model = BigramPositionalLanguageModel(vocab_size, size_embedding_dimention, context_window_size, number_of_heads, number_of_layers, dropout, device)
    model = model.to(device)
    model.load_state_dict(torch.load('nanoGPT.pth'))

    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    outp = model.generate(context, max_new_tokens=1000)
    # print(decode(outp[0][0].tolist()))
    # print(outp[1])

    model2 = BigramPositionalLanguageModel(vocab_size, size_embedding_dimention, context_window_size, number_of_heads, number_of_layers, dropout, device, input_h=outp[1])
    model2 = model.to(device)
    model2.load_state_dict(torch.load('nanoGPT2.pth'))

    opt2 = model2.generate(context, max_new_tokens=1000)
    print(decode(opt2[0][0].tolist()))


if __name__ == "__main__":
    main()