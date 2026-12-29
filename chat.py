import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import DermaGPT

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = Tokenizer.from_file("tokenizer.json")
eos_id = tokenizer.token_to_id("<|eos|>")

model = DermaGPT(vocab_size=tokenizer.get_vocab_size(), max_len=256).to(device)
model.load_state_dict(torch.load("derma_chat.pt", map_location=device))
model.eval()

def generate(user_msg, max_new_tokens=120, temperature=0.4, top_k=20):
    prompt = f"<|user|> {user_msg} <|assistant|> "
    ids = tokenizer.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -256:]
        with torch.no_grad():
            logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("Inf")
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        if next_id.item() == eos_id:
            break
        idx = torch.cat((idx, next_id), dim=1)

    return tokenizer.decode(idx[0].tolist()[len(ids):]).strip()

while True:
    prompt = input("\nYou (or 'quit'): ")
    if prompt.lower() == "quit":
        break
    print("\nDermaGPT:", generate(prompt))