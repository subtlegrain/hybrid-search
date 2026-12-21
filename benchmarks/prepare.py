"""Download the documents and turn them into vectors. Run once: about 20 minutes on an M1."""

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import httpx
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DATA = Path(__file__).parent.parent / "data"
SOURCE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
SETS = {
    "fiqa": "17918ed23cd04fb15047f73e6c3bd9d9",
    "trec-covid": "ce62140cb23feb9becf6270d0d1fe6d1",
}
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # fixed, so results can be repeated


class Embedder:
    def __init__(self) -> None:
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(MODEL, revision=REVISION).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> np.ndarray:
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)
        words = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        # One vector for the text: the average of its word vectors, leaving out the padding.
        mean = (words * mask).sum(1) / mask.sum(1).clamp(min=1)
        return torch.nn.functional.normalize(mean, dim=1).cpu().numpy().astype(np.float32)


def download(name: str) -> None:
    if (DATA / name / "corpus.jsonl").exists():
        return
    DATA.mkdir(exist_ok=True)
    archive = DATA / f"{name}.zip"
    with httpx.stream("GET", f"{SOURCE}/{name}.zip", timeout=60) as r, archive.open("wb") as f:
        r.raise_for_status()
        for chunk in r.iter_bytes():
            f.write(chunk)
    if hashlib.md5(archive.read_bytes()).hexdigest() != SETS[name]:
        raise SystemExit(f"{archive} is damaged; delete it and try again")
    with zipfile.ZipFile(archive) as z:
        z.extractall(DATA)
    archive.unlink()


def read(name: str, file: str) -> tuple[list[str], list[str]]:
    ids, texts = [], []
    with (DATA / name / f"{file}.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            ids.append(row["_id"])
            texts.append(f"{row.get('title', '')} {row['text']}".strip())
    return ids, texts


def embed(name: str, file: str, embedder: Embedder) -> None:
    target = DATA / name / f"{file}.npy"
    if target.exists():
        return
    _, texts = read(name, file)
    # Texts of similar length go together, so little time is spent on padding.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), 384), dtype=np.float32)
    start, size = time.time(), 64
    for i in range(0, len(order), size):
        rows = order[i : i + size]
        out[rows] = embedder([texts[r] for r in rows])
        if i % (size * 200) == 0:
            passed = time.time() - start
            print(f"{name} {file}: {i:,} of {len(texts):,}, {passed:.0f} s", flush=True)
    np.save(target, out)
    print(f"{name} {file}: done in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    embedder = Embedder()
    for name in sys.argv[1:] or SETS:
        download(name)
        embed(name, "queries", embedder)
        embed(name, "corpus", embedder)
