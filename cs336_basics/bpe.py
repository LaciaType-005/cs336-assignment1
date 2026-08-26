import regex as re
from itertools import islice
from typing import BinaryIO
from collections import defaultdict

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def process_batch(lines_batch):
    for line in lines_batch:
        ...


def train_bpe(
    file: BinaryIO,
    special_tokens: list[str],
    **kwargs,
):

    # batch_size=10000
    # while True:
    #     batch=list(islice(file,batch_size))
    #     if not batch:
    #         break
    #     process_batch(batch)
    content = file.read()
    text = content.decode("utf-8")
    pattern = "|".join(re.escape(tok) for tok in special_tokens)
    text_list = re.split(pattern, text)
    words_counts = defaultdict(int)
    for te in text_list:
        te = re.findall(PAT, te)
        for word in te:
            word: bytes = word.encode("utf-8")
            words_counts[word] += 1

    print(f"different words nums: {len(words_counts)}")
