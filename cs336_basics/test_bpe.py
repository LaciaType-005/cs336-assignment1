from .bpe import train_bpe, subword_node
from pathlib import Path
import heapq

corpus_path = (
    Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "corpus.en"
)

# with open(corpus_path, "rb") as f:
#    train_bpe(f, ["<|endoftext|>"])

nodeA = subword_node(bytes("a", "utf-8"), bytes("B", "utf-8"), 10)
nodeB = subword_node(bytes("c", "utf-8"), bytes("B", "utf-8"), 5)

heap = [nodeA, nodeB]
heapq.heapify(heap)

node = heapq.heappop(heap)
print(node.counts)
