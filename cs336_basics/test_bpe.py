from .bpe import train_bpe
from pathlib import Path

corpus_path = (
    Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "corpus.en"
)

with open(corpus_path, "rb") as f:
    train_bpe(f, ["<|endoftext|>"])
