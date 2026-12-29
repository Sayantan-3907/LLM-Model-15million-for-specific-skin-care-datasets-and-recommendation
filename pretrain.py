
import time
import torch
from tokenizers import Tokenizer
from model import DermaGPT

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

batch_size = 16
block_size = 256
max_steps = 2000
eval_interval = 200
lr = 3e-4

tokenizer = Tokenizer.from_file("tokenizer.json")
with open("data/corpus.txt", "r", encoding="utf-8") as f:
    text = f.read()

ids = tokenizer.encode(text).ids
data = torch.tensor(ids, dtype=torch.long)
print(f"Total tokens in corpus: {len(data):,}")

split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]

def get_batch(split_name):
    src = train_data if split_name == "train" else val_data
    ix = torch.randint(len(src) - block_size - 1, (batch_size,))
    x = torch.stack([src[i : i + block_size] for i in ix]).to(device)
    y = torch.stack([src[i + 1 : i + block_size + 1] for i in ix]).to(device)
    return x, y

model = DermaGPT(vocab_size=tokenizer.get_vocab_size(), max_len=block_size).to(device)
param_count = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {param_count:,} | Device: {device}")

optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

start = time.time()
for step in range(1, max_steps + 1):
    model.train()
    xb, yb = get_batch("train")

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        _, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % eval_interval == 0 or step == 1:
        model.eval()
        with torch.no_grad():
            vx, vy = get_batch("val")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                _, vloss = model(vx, vy)
        elapsed = time.time() - start
        print(f"Step {step:4d}/{max_steps} | Train Loss: {loss.item():.4f} | Val Loss: {vloss.item():.4f} | Time: {elapsed:.1f}s")

torch.save(model.state_dict(), "derma_pretrained.pt")
print("Saved checkpoint to derma_pretrained.pt")
