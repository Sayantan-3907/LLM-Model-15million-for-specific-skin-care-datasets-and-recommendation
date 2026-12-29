from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

def train_tokenizer(corpus_path="data/corpus.txt", vocab_size=4096):
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"]
    )
    tokenizer.train([corpus_path], trainer)
    tokenizer.save("tokenizer.json")
    print("Tokenizer saved with vocab size:", tokenizer.get_vocab_size())

if __name__ == "__main__":
    train_tokenizer()