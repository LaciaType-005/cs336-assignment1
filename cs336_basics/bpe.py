import regex as re
from itertools import islice
from typing import BinaryIO
from collections import defaultdict
from collections.abc import Iterable, Iterator
import heapq

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def process_batch(lines_batch):
    for line in lines_batch:
        ...


class subword_node:
    def __init__(self, pairA: bytes, pairB: bytes, counts: int):
        self.pair = (pairA, pairB)
        self.counts = counts

    @classmethod
    def pair_instance(cls, pair: tuple[bytes, bytes], counts: int):
        return cls(pair[0], pair[1], counts)

    def __lt__(self, other):
        if self.counts != other.counts:
            return self.counts > other.counts
        elif self.pair[0] != other.pair[0]:
            return self.pair[0] > other.pair[0]
        else:
            return self.pair[1] > other.pair[1]


class subword_ListNode:
    def __init__(self, subword: bytes, next: int, prev: int):
        self.next = next
        self.prev = prev
        self.subword = subword

    @classmethod
    def default_instance(cls):
        return cls(bytes(), -1, -1)


class BPE:
    def __init__(
        self,
        vocab_size: int,
        wordcounts: defaultdict[bytes, int],
        special_tokens: list[str],
    ):
        self.vocab_size = vocab_size
        self.subword_dict = {}
        self.pair2index = defaultdict(set)
        self.pairCounts = defaultdict(int)
        self.wordcounts = wordcounts
        self.merges = []
        self.vocab = {}
        for index, token in enumerate(special_tokens):
            self.vocab[index] = token.encode("utf-8")
        for index, token in enumerate([bytes([x]) for x in range(256)]):
            self.vocab[index + len(special_tokens)] = token
        for word, count in self.wordcounts.items():
            self.subword_dict[word] = [
                subword_ListNode.default_instance() for _ in range(len(word))
            ]
            for i in range(len(word)):
                self.subword_dict[word][i].subword = word[i : i + 1]
                if i == len(word) - 1:
                    self.subword_dict[word][i].next = -1
                else:
                    self.subword_dict[word][i].next = i + 1
                    self.subword_dict[word][i + 1].prev = i
                if i != 0:
                    self.pairCounts[(word[i - 1 : i], word[i : i + 1])] += count
                    self.pair2index[(word[i - 1 : i], word[i : i + 1])].add(
                        (word, i - 1)
                    )
        heap_items = [
            subword_node(key[0], key[1], counts)
            for key, counts in self.pairCounts.items()
        ]
        heapq.heapify(heap_items)
        self.heap = heap_items

    def train(self):
        while len(self.vocab) < self.vocab_size:
            if not self.merge():
                return

    def merge(self):
        try:
            while self.heap[0].counts != self.pairCounts[self.heap[0].pair]:
                heapq.heappop(self.heap)
        except IndexError:
            return False
        merged_node = heapq.heappop(self.heap)
        merged_pair = merged_node.pair
        self.merges.append(merged_pair)

        self.vocab[len(self.vocab)] = merged_pair[0] + merged_pair[1]
        # sort the pair_set to keep the order of merging
        pair_set = self.pair2index[merged_pair]
        pair_pos = sorted(pair_set, key=lambda x: (x[0], x[1]))
        pair_ind: tuple[bytes, int]
        for pair_ind in pair_pos:
            # assume the local subword is X A B Y, where (A, B) is the pair to be merged
            word = pair_ind[0]
            index = pair_ind[1]
            subword_list: list[subword_ListNode] = self.subword_dict[word]
            left_subword_node: subword_ListNode = subword_list[index]
            # this pair overlaps with the previous one
            if left_subword_node.next == -1:
                continue
            right_subword_node: subword_ListNode = subword_list[left_subword_node.next]
            new_subword = left_subword_node.subword + right_subword_node.subword

            # if X exists
            if left_subword_node.prev != -1:
                prev_subword = subword_list[left_subword_node.prev].subword
                prev_pair = (prev_subword, left_subword_node.subword)
                self.pairCounts[prev_pair] -= self.wordcounts[word]
                heapq.heappush(
                    self.heap, subword_node(*prev_pair, self.pairCounts[prev_pair])
                )
                # remove (X, A) in the pair2index
                self.pair2index[prev_pair].remove((word, left_subword_node.prev))
                # insert (X, AB)
                new_left_pair = (prev_subword, new_subword)
                self.pairCounts[new_left_pair] += self.wordcounts[word]
                self.pair2index[new_left_pair].add((word, left_subword_node.prev))
                heapq.heappush(
                    self.heap,
                    subword_node(*new_left_pair, self.pairCounts[new_left_pair]),
                )
            # if Y exists
            if right_subword_node.next != -1:
                next_subword_node = subword_list[right_subword_node.next]
                next_subword = next_subword_node.subword
                next_pair = (right_subword_node.subword, next_subword)
                self.pairCounts[next_pair] -= self.wordcounts[word]
                heapq.heappush(
                    self.heap, subword_node(*next_pair, self.pairCounts[next_pair])
                )
                # remove (B, Y) in the pair2index
                self.pair2index[next_pair].remove((word, left_subword_node.next))
                # insert (AB, Y)
                new_right_pair = (new_subword, next_subword)
                self.pairCounts[new_right_pair] += self.wordcounts[word]
                self.pair2index[new_right_pair].add((word, index))
                heapq.heappush(
                    self.heap,
                    subword_node(*new_right_pair, self.pairCounts[new_right_pair]),
                )
                left_subword_node.next = right_subword_node.next
                next_subword_node.prev = index
                # remove the right node form the linked list
                # right_subword_node.prev = -1
                right_subword_node.next = -1
            else:
                left_subword_node.next = -1
            left_subword_node.subword = new_subword

        # remove (A, B)
        self.pairCounts[merged_pair] = 0
        del self.pair2index[merged_pair]
        return True


def pre_tokenize(text: str, special_tokens):
    if not special_tokens:
        return [text]
    special_tokens.sort(key=len, reverse=True)
    pattern = "(" + "|".join(re.escape(tok) for tok in special_tokens) + ")"
    return re.split(pattern, text)


def train_bpe(
    file: BinaryIO,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
):

    content = file.read()
    text = content.decode("utf-8")
    text_list = pre_tokenize(text, special_tokens)
    words_counts = defaultdict(int)
    for te in text_list:
        if te in special_tokens:
            continue
        te = re.findall(PAT, te)
        for word in te:
            word: bytes = word.encode("utf-8")
            words_counts[word] += 1

    bpe = BPE(vocab_size, words_counts, special_tokens)
    bpe.train()
    return bpe.vocab, bpe.merges


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        if special_tokens is not None:
            self.special_tokens = special_tokens
        else:
            self.special_tokens = []
        self.mergesdict = {}
        for ind, merge in enumerate(merges):
            self.mergesdict[merge] = ind
        self.bytes_to_int = {}
        for id, word in self.vocab.items():
            self.bytes_to_int[word] = id

    def encode(self, text: str):
        text_list = pre_tokenize(text, self.special_tokens)
        words_counts = defaultdict(int)
        words_dict = defaultdict(list)
        result = []
        for i in range(len(text_list)):
            if text_list[i] in self.special_tokens:
                continue
            text_list[i] = re.findall(PAT, text_list[i])
            for word in text_list[i]:
                word: bytes = word.encode("utf-8")
                words_counts[word] += 1

        for word, count in words_counts.items():
            subword_list = []
            for i in range(len(word)):
                subword_list.append(word[i : i + 1])
            priority = len(self.merges)
            index = -1
            while True:
                for i in range(len(subword_list) - 1):
                    pair = (subword_list[i], subword_list[i + 1])
                    if pair in self.mergesdict:
                        if priority > self.mergesdict[pair]:
                            priority = self.mergesdict[pair]
                            index = i
                if index == -1:
                    break
                subword_list[index : index + 2] = [
                    subword_list[index] + subword_list[index + 1]
                ]
                priority = len(self.merges)
                index = -1
            for subword in subword_list:
                words_dict[word].append(self.bytes_to_int[subword])

        for fragment in text_list:
            if fragment in self.special_tokens:
                result += [self.bytes_to_int[fragment.encode("utf-8")]]
                continue
            for word in fragment:
                result += [*words_dict[word.encode("utf-8")]]
        return result

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for it in iterable:
            yield from self.encode(it)

    def decode(self, ids: list[int]):
        result = bytes()
        for id in ids:
            result += self.vocab[id]
        return result.decode("utf-8", errors="replace")
