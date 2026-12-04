import argparse
import json
import re
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from rapidfuzz.distance import Levenshtein
from transformers import GenerationConfig, pipeline

BASE_MODEL = "openai/whisper-large-v3"
MODEL_NAME_ASR = "language-and-voice-lab/whisper-large-icelandic-62640-steps-967h"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_asr_pipeline():
    asr_pipe = pipeline(
        "automatic-speech-recognition",
        model=MODEL_NAME_ASR,
        device="cuda" if DEVICE == "cuda" else -1,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    )
    base_gen_config = GenerationConfig.from_pretrained(BASE_MODEL)
    asr_pipe.model.generation_config.alignment_heads = base_gen_config.alignment_heads
    return asr_pipe


def transcribe(asr_pipe, audio_array, sampling_rate=16000):
    generate_kwargs = {"language": "is", "task": "transcribe", "no_repeat_ngram_size": 3}
    result = asr_pipe(
        {"array": audio_array, "sampling_rate": sampling_rate},
        chunk_length_s=30,
        stride_length_s=5,
        return_timestamps="word",
        generate_kwargs=generate_kwargs,
    )
    return result["text"]


def norm(text) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).lower()).split())


def summarize(records: list[dict]) -> None:
    df = pd.DataFrame(records)
    print(f"\n{'system':<12} {'n':>5} {'exact':>7} {'contains':>9} {'WER':>7} {'CER':>7} {'empty':>6}")
    for system, g in df.groupby("system", sort=False):
        refs, hyps = [norm(r) for r in g.ref], [norm(h) for h in g.hyp]
        wer = sum(Levenshtein.distance(r.split(), h.split()) for r, h in zip(refs, hyps)) / sum(len(r.split()) for r in refs)
        cer = sum(Levenshtein.distance(r, h) for r, h in zip(refs, hyps)) / sum(len(r) for r in refs)
        exact = np.mean([r == h for r, h in zip(refs, hyps)])
        contains = np.mean([f" {r} " in f" {h} " for r, h in zip(refs, hyps)])
        empty = sum(h == "" for h in hyps)
        print(f"{system:<12} {len(g):>5} {exact:>7.3f} {contains:>9.3f} {wer:>7.3f} {cer:>7.3f} {empty:>6}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transcribe a manifest of WAVs with the Icelandic Whisper ASR")
    parser.add_argument("--manifest", default="outputs/asr_eval/manifest.csv")
    parser.add_argument("--out", default=None, help="Results jsonl (default: next to the manifest)")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype=str)
    out = Path(args.out or Path(args.manifest).parent / "results.jsonl")
    records = [json.loads(l) for l in open(out, encoding="utf-8")] if out.exists() else []
    done = {(r["system"], r["video"]) for r in records}
    todo = manifest[[(s, v) not in done for s, v in zip(manifest.system, manifest.video)]]
    print(f"{len(done)} already transcribed, {len(todo)} to do")

    if len(todo):
        asr_pipe = build_asr_pipeline()
        with open(out, "a", encoding="utf-8") as f:
            for k, row in enumerate(todo.itertuples(index=False), 1):
                audio, _ = librosa.load(row.path, sr=16000)
                rec = {"system": row.system, "video": row.video, "gloss": row.gloss,
                       "audio_word": row.audio_word, "ref": row.ref, "hyp": transcribe(asr_pipe, audio)}
                records.append(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if k % 100 == 0:
                    print(f"{k}/{len(todo)}")

    summarize(records)