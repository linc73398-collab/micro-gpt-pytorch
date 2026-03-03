import torch
text = "hello GPT, let's build a brain from scratch"
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"non-repeating character: {''.join(chars)}")
print(f"vocab_size: {vocab_size}")

stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

print(f"test encode: {encode('hello')}")
print(f"test decode: {decode(encode('hello'))}")

data = torch.tensor(encode(text), dtype = torch.long)

print(f"tensor's shape: {data.shape}")
print(f"first 10 char tensor:\n{data[:10]}")

