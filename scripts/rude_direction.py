"""Make the table of `premium_discount_distill::safety::RudeDirection`: the one direction in which rude texts lie.

  rude_direction.py OUT.f32 TEXTS [TEXTS ...]

TEXTS is the prefix of a list of own synthetic texts in twelve languages, embedded with louis-vision's example `dump_texts`
(`--role document`) and the model the apps use: TEXTS.emb.f32, and TEXTS.meta.jsonl with y (1: rude), lang, kind and split
(`train`: the direction is learned from it; anything else: only the thresholds are). The texts stay where they were written; no text of another
dataset is among them, so that the table can be part of the program.

The direction is the mean of the rude texts minus the mean of the clean ones, taken in every language apart and then averaged. More
texts do not change it (5% of them give the same), and larger heads that learn from the same texts do worse on real ones: they
learn the texts by heart. Rude Chinese texts lean less than rude English ones, so every language is measured on its own scale: 0 is
where its clean texts lie on average, 1 where its rude ones do.

The table: width and number of languages (u32), the direction, the mean of the texts of each language, where its clean and its rude
texts lie on the direction, and two thresholds on the scale (all f32). `alone`: one of 100,000 clean texts lies above it, reckoned from
the unseen ones. That is far out on purpose. A polite text that is blocked is lost to its writer, a rude one is judged again by the
server, and people's comments lean further than our sentences do: at one of 3,000 the app would block more polite comments than rude
ones. `with_word`: 95 of 100 lie below it; it is asked when the text also has a word of the list.
"""
import json
import sys
from pathlib import Path

import numpy as np

LANGUAGES = "en de es fr ja pt ar cs it ko nl zh".split()
LEAD = 0.02  # a text belongs to a language if it leans to it by this much more than to any other
FAR = 4.265  # standard deviations above the mean: one of 100,000
SPOKEN = {"comment rude", "comment plain", "sentence", "clean_negative", "clean_neutral", "clean_tricky"}  # whole sentences, as people write them


def read(prefix: str) -> tuple[np.ndarray, list[dict]]:
    meta = [json.loads(line) for line in Path(prefix + ".meta.jsonl").read_text(encoding="utf-8").split("\n") if line]
    vectors = np.fromfile(prefix + ".emb.f32", "<f4").reshape(len(meta), -1)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True), meta


def main() -> None:
    out, *prefixes = sys.argv[1:]
    parts = [read(prefix) for prefix in prefixes]
    vectors, meta = np.concatenate([v for v, _ in parts]), [m for _, rows in parts for m in rows]
    lang, rude = np.array([m["lang"] for m in meta]), np.array([m["y"] for m in meta]) == 1
    learned = np.array([m["split"] == "train" and m["kind"] in SPOKEN for m in meta])
    unseen = np.array([m["split"] != "train" and m["lang"] in LANGUAGES for m in meta])
    of = lambda own, side: vectors[learned & (lang == own) & (rude == side)].mean(0)
    clean, rough = (np.stack([of(own, side) for own in LANGUAGES]) for side in (False, True))
    direction = (rough - clean).mean(0)
    direction /= np.linalg.norm(direction)
    means, scale = (clean + rough) / 2, np.stack([clean @ direction, rough @ direction], 1)
    # as `RudeDirection::lean` does it
    near = np.sort(vectors @ (means / np.linalg.norm(means, axis=1, keepdims=True)).T, 1)
    own = np.where((near[:, -1] - near[:, -2] >= LEAD)[:, None], scale[(vectors @ (means / np.linalg.norm(means, axis=1, keepdims=True)).T).argmax(1)], scale.mean(0))
    lean = (vectors @ direction - own[:, 0]) / (own[:, 1] - own[:, 0])
    clean_lean = lean[unseen & ~rude]
    alone, with_word = float(clean_lean.mean() + FAR * clean_lean.std()), float(np.quantile(clean_lean, 0.95))
    head = np.array([len(direction), len(LANGUAGES)], "<u4").tobytes()
    Path(out).write_bytes(head + b"".join(np.asarray(part, "<f4").tobytes() for part in (direction, means, scale, [alone, with_word])))
    usual = means.mean(0)
    print(f"{int(learned.sum())} texts learned from, {int(unseen.sum())} for the thresholds; alone {alone:.2f}, with a word {with_word:.2f}")
    print(f"unseen: rude above {(lean[unseen & rude] >= alone).mean():.1%}; the text that lies farthest from the usual one leans {(vectors @ usual / np.linalg.norm(usual)).min():.2f} to it")


if __name__ == "__main__":
    main()
