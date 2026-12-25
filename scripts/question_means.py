"""Make the table of `premium_discount_sds::language`: the mean vectors of questions in twelve languages.

  question_means.py texts DRAFTS_DIR WORK_DIR      write questions.jsonl and texts.jsonl, the lists to embed
  question_means.py table WORK_DIR OUT.f32         read questions.emb.f32 and texts.emb.f32, write the table

DRAFTS_DIR holds one JSON file per language: {subject: {"short": ..., "question": ..., "text": ...}}, own synthetic texts.
Embed the two lists with louis-vision's example `dump_texts` (`--role query` and `--role document`, `--sentence-only`) and the model
the apps use. Test texts must not be among them. The table: width and number of languages (u32), the mean of the questions
of each language (f32), then how near questions and texts of a language lie on average, and all of them together (f32).
"""
import json
import sys
from pathlib import Path

LANGUAGES = "en de es fr ja pt ar cs it ko nl zh".split()


def texts(drafts: Path, work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    said = {lang: json.loads((drafts / f"{lang}.json").read_text(encoding="utf-8")) for lang in LANGUAGES}
    subjects = sorted(set.intersection(*(set(own) for own in said.values())))  # every language speaks about the same things
    questions = [(lang, said[lang][subject][kind]) for lang in LANGUAGES for subject in subjects for kind in ("short", "question")]
    answers = [(lang, said[lang][subject]["text"]) for lang in LANGUAGES for subject in subjects]
    for name, rows in (("questions", questions), ("texts", answers)):
        (work / f"{name}.jsonl").write_text("".join(json.dumps(text, ensure_ascii=False) + "\n" for _, text in rows), encoding="utf-8")
        (work / f"{name}.lang.json").write_text(json.dumps([lang for lang, _ in rows]), encoding="utf-8")
    print(f"{len(subjects)} subjects, {len(questions)} questions, {len(answers)} texts")


def table(work: Path, out: Path) -> None:
    import numpy as np

    def means(name: str) -> "np.ndarray":
        lang = np.array(json.loads((work / f"{name}.lang.json").read_text(encoding="utf-8")))
        vectors = np.fromfile(work / f"{name}.emb.f32", np.float32).reshape(len(lang), -1)
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.stack([vectors[lang == own].mean(0) for own in LANGUAGES])

    questions, answers = means("questions"), means("texts")
    levels = [*(questions * answers).sum(1), questions.mean(0) @ answers.mean(0)]
    out.write_bytes(np.array([questions.shape[1], len(LANGUAGES)], "<u4").tobytes() + questions.astype("<f4").tobytes() + np.array(levels, "<f4").tobytes())
    print(f"{out}: {out.stat().st_size} bytes, levels {np.round(levels, 3).tolist()}")


if __name__ == "__main__":
    what, *paths = sys.argv[1:]
    {"texts": texts, "table": table}[what](*map(Path, paths))
