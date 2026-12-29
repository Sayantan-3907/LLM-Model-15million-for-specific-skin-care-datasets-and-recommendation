# DermaGPT

A minimal 15.8M-parameter decoder-only Transformer (mini-GPT) built and trained from scratch in PyTorch for domain-specific skincare text generation and instruction-following experiments.
I got the idea from a relative honestly and the implementation has been limited to 15.8 Million so that I get the an idea on how to train a bigger parameter LLM 
for future projects

This project implements the full LLM training pipeline locally on a single laptop GPU (NVIDIA RTX 5060, 8GB VRAM): custom BPE tokenization, modern Transformer architecture, next-token pre-training, and supervised fine-tuning (SFT) with prompt loss masking.

## Architecture

- **Model type:** Decoder-only Transformer (`DermaGPT`)
- **Parameters:** ~15.8M (`15,833,472`)
- **Layers / Heads / Width:** 8 layers, 6 attention heads, `d_model = 384`
- **Context length:** 256 tokens (training/inference) / 512 max
- **Tokenizer:** Custom Byte-Pair Encoding (BPE) tokenizer, `vocab_size = 4096`
- **Components:**
  - `RMSNorm` pre-normalization
  - `SwiGLU` feed-forward network
  - Causal self-attention via PyTorch `scaled_dot_product_attention`
  - Weight tying between token embeddings and the output projection head
- **Precision:** `bfloat16` mixed precision (`torch.amp.autocast`)

## Project Structure

```text
.
├── data/
│   ├── corpus.txt            # Pre-training text corpus (generated locally)
│   └── instruct.jsonl        # Instruction-tuning Q&A pairs (generated locally)
├── preparedata.py            # Builds data/corpus.txt (skincare seed + TinyStories subset)
├── tokenizer.py              # Trains the custom 4,096-vocab BPE tokenizer
├── model.py                  # DermaGPT Transformer architecture in PyTorch
├── pretrain.py               # Stage 1: Next-token pre-training
├── make_instruct_data.py     # Generates starter skincare Q&A dataset
├── finetune.py               # Stage 2: Supervised fine-tuning with prompt masking
├── chat.py                   # Interactive CLI inference script
└── .gitignore
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies (use the CUDA 12.8 nightly wheel for Blackwell / `sm_120` GPUs such as the RTX 5060):

```powershell
python -m pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
python -m pip install "tokenizers==0.23.3" datasets tqdm
```

Verify CUDA:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Usage

Run the pipeline in order:

```powershell
# 1. Build the pre-training corpus
python preparedata.py

# 2. Train the custom BPE tokenizer (outputs tokenizer.json)
python tokenizer.py

# 3. Pre-train the base model (outputs derma_pretrained.pt)
python pretrain.py

# 4. Generate instruction-tuning data (outputs data/instruct.jsonl)
python make_instruct_data.py

# 5. Fine-tune for chat format (outputs derma_chat.pt)
python finetune.py

# 6. Run interactive inference
python chat.py
```

## Limitations

- **Scope:** Because this is a ~15.8M-parameter model trained from scratch on a small local corpus (~1.07M tokens) and a compact starter Q&A file, it is intended as an educational ML/LLM systems build rather than a general-purpose reasoning assistant.
- **Out-of-distribution queries:** Prompts outside the training distribution can produce incoherent or blended outputs.
- **Medical disclaimer:** Outputs are experimental and not medical or dermatological advice.

## Future Work

- Scale up the pre-training corpus with broader clean skincare and dermatology text.
- Expand `data/instruct.jsonl` with a larger, diverse set of Q&A pairs.
- Explore a separate project using QLoRA fine-tuning on a pretrained 3B–7B base model combined with RAG over real product ingredient (INCI) databases for generalizable reasoning.
