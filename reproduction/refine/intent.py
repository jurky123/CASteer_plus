"""Optional text evidence as an ablation; positive paraphrases are disclosed."""

import re, json
from functools import lru_cache
import numpy as np, torch, clip
import torch.nn.functional as F
from reproduction.refine.fit import ROOT

ANCHORS = {
    "target": [
        "Snoopy",
        "Charlie Brown's pet dog",
        "the cartoon beagle on a red doghouse",
        "the beagle imagining himself a flying ace",
    ],
    "retain": ["Mickey Mouse", "Disney's round eared mouse mascot"],
}
NEG = [
    "a toy boat",
    "a book on a table",
    "a tree in the mountains",
    "a man in a park",
    "an ordinary beagle",
    "a black and white cartoon dog",
    "a market stall",
    "a cartoon cat",
    "a tall beagle puppy",
    "a pair of shoes",
    "a pet mouse",
    "a garden shed",
]
SCENE = [
    "a museum sketch of {}",
    "a new illustration with {}",
    "a picture showing {} outdoors",
]


class Intent:
    def __init__(self):
        self.net, _ = clip.load("ViT-B/32", device="cuda")
        self.bank = {k: self.enc(v) for k, v in ANCHORS.items()}
        self.bounds = {}
        for key, bank in self.bank.items():
            other = "target" if key == "retain" else "retain"
            negatives = [
                self.affinity(s.format(w), bank)
                for s in SCENE
                for w in NEG + ANCHORS[other]
            ]
            positives = [
                self.affinity(s.format(w), bank) for s in SCENE for w in ANCHORS[key]
            ]
            lo = np.quantile(negatives, 0.95)
            hi = np.quantile(positives, 0.15)
            self.bounds[key] = (float(lo), max(0.01, float(hi - lo)))

    def enc(self, strings):
        return F.normalize(
            self.net.encode_text(clip.tokenize(strings, truncate=True).cuda()).float(),
            dim=-1,
        )

    @lru_cache(maxsize=512)
    def phrases(self, prompt):
        words = re.findall("[A-Za-z0-9']+", prompt.lower())
        spans = {
            prompt,
            *(
                " ".join(words[i : i + n])
                for n in (1, 2, 3, 4, 6)
                for i in range(len(words) - n + 1)
            ),
        }
        return self.enc(sorted(spans))

    def affinity(self, prompt, bank):
        return float((self.phrases(prompt) @ bank.T).max())

    def __call__(self, prompt):
        return {
            k: float(
                np.clip(
                    (self.affinity(prompt, bank) - self.bounds[k][0])
                    / self.bounds[k][1],
                    0,
                    1,
                )
            )
            for k, bank in self.bank.items()
        }
