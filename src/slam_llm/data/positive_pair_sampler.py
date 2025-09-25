import random, math, re, torch
from torch.utils.data import Sampler

# def is_english(source_str: str) -> bool:
#     s = source_str.lower()
#     tokens = re.split(r'[._\-]', s)
#     return any(t in {"en", "eng", "english"} for t in tokens)

# class CrossLangPairSampler(Sampler):
#     def __init__(self, dataset, batch_size, shuffle=True, seed=42, drop_last=True):
#         assert batch_size % 2 == 0, "batch_size 必须为偶数"
#         self.dataset     = dataset
#         self.batch_size  = batch_size
#         self.shuffle     = shuffle
#         self.seed        = seed
#         self.drop_last   = drop_last

#         self.pairs = []
#         for utt, indices in dataset.buckets.items():
#             en_idx    = [i for i in indices if is_english(dataset.data_list[i]["source"])]
#             other_idx = [i for i in indices if not is_english(dataset.data_list[i]["source"])]
#             for e in en_idx:
#                 for o in other_idx:
#                     self.pairs.append((e, o))

#     def __iter__(self):
#         rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
#         rng  = random.Random(self.seed + rank)

#         pairs = self.pairs.copy()
#         if self.shuffle:
#             rng.shuffle(pairs)

#         buf = []
#         for e, o in pairs:
#             buf.extend([e, o])
#             if len(buf) == self.batch_size:
#                 yield buf
#                 buf = []
#         if buf and not self.drop_last:
#             yield buf

#     def __len__(self):
#         return math.floor(len(self.pairs) * 2 / self.batch_size)


class CrossLangPairSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True, seed=42, drop_last=True):
        assert batch_size % 2 == 0, "batch_size 必须为偶数"
        self.dataset     = dataset
        self.batch_size  = batch_size
        self.shuffle     = shuffle
        self.seed        = seed
        self.drop_last   = drop_last

        self.pairs = []
        for utt, indices in dataset.buckets.items():
            shuffled = indices[:]
            random.shuffle(shuffled)

            for i in shuffled:
                lang_i = dataset.data_list[i]["source"]
                candidates = [
                    j for j in shuffled
                    if j != i and dataset.data_list[j]["source"] != lang_i
                ]
                if not candidates:
                    continue
                partner = random.choice(candidates)
                self.pairs.append((i, partner))

    def __iter__(self):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        rng  = random.Random(self.seed + rank)

        pairs = self.pairs.copy()
        if self.shuffle:
            rng.shuffle(pairs)

        buf = []
        for e, o in pairs:
            buf.extend([e, o])
            if len(buf) == self.batch_size:
                yield buf
                buf = []
        if buf and not self.drop_last:
            yield buf

    def __len__(self):
        return math.floor(len(self.pairs) * 2 / self.batch_size)

# class CrossLangPairSampler(Sampler):

#     def __init__(self, dataset, batch_size, shuffle=True, seed=42, drop_last=True):
#         assert batch_size % 2 == 0, "batch_size 必须为偶数"
#         self.dataset    = dataset
#         self.batch_size = batch_size
#         self.shuffle    = shuffle
#         self.seed       = seed
#         self.drop_last  = drop_last

#         self.utts = []
#         for utt, idxs in dataset.buckets.items():
#             en  = [i for i in idxs if is_english(dataset.data_list[i]["source"])]
#             oth = [i for i in idxs if not is_english(dataset.data_list[i]["source"])]
#             if en and oth:                                   
#                 self.utts.append((en, oth))

#         self._len = sum(2 * min(len(en), len(oth)) for en, oth in self.utts)
#         self._len = math.floor(self._len / batch_size)

#     def __iter__(self):
#         rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
#         rng  = random.Random(self.seed + rank)

#         buf = []
#         for en_idx, oth_idx in self.utts:
#             if self.shuffle:
#                 rng.shuffle(en_idx)
#                 rng.shuffle(oth_idx)
#             for e, o in zip(en_idx, oth_idx):                # random
#                 buf.extend([e, o])
#                 if len(buf) == self.batch_size:
#                     yield buf
#                     buf = []
#         if buf and not self.drop_last:
#             yield buf

#     def __len__(self):
#         return self._len
