import time
import json
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import DermaGPT

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

block_size = 256
batch_size = 16
epochs = 8
lr = 1e-4

tokenizer = Tokenizer.from_file("tokenizer.json")
pad_id = tokenizer.token_to_id("<|pad|>")
eos_id = tokenizer.token_to_id("<|eos|>")
user_tok = "<|user|>"
asst_tok = "<|assistant|>"

examples = []
with open("data/instruct.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        prompt_text = f"{user_tok} {row['prompt']} {asst_tok} "
        resp_text = f"{row['response']} <|eos|>"

        prompt_ids = tokenizer.encode(prompt_text).ids
        resp_ids = tokenizer.encode(resp_text).ids

        ids = (prompt_ids + resp_ids)[:block_size]
        # Ignore prompt tokens in loss calculation (-100)
        labels = ([-100] * len(prompt_ids) + resp_ids)[:block_size]

        pad_len = block_size - len(ids)
        if pad_len > 0:
            ids = ids + [pad_id] * pad_len
            labels = labels + [-100] * pad_len

        examples.append((ids, labels))

print(f"Loaded {len(examples)} instruction examples")

model = DermaGPT(vocab_size=tokenizer.get_vocab_size(), max_len=block_size).to(device)
model.load_state_dict(torch.load("derma_pretrained.pt", map_location=device))
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

start = time.time()
for epoch in range(1, epochs + 1):
    model.train()
    perm = torch.randperm(len(examples))
    total_loss = 0.0
    steps = 0

    for i in range(0, len(examples), batch_size):
        batch_idx = perm[i : i + batch_size]
        if len(batch_idx) < 2:
            continue

        x = torch.tensor([examples[j][0][:-1] for j in batch_idx], dtype=torch.long, device=device)
        y = torch.tensor([examples[j][1][1:] for j in batch_idx], dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        steps += 1

    print(f"Epoch {epoch}/{epochs} | Avg Loss: {total_loss / max(steps, 1):.4f} | Time: {time.time() - start:.1f}s")

torch.save(model.state_dict(), "derma_chat.pt")
print("Saved fine-tuned model to derma_chat.pt")