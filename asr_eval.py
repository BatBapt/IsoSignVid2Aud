import json
import re
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from rapidfuzz.distance import Levenshtein
from transformers import GenerationConfig, pipeline

from models.transformer.model import SpectrogramGenerator
from utils.common import create_path
from utils.config import load_config
from utils.model import load_model_weights

BASE_MODEL = "openai/whisper-large-v3"
ASR_MODEL = "language-and-voice-lab/whisper-large-icelandic-62640-steps-967h"
SR = 24000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_asr():
    asr = pipeline(
        "automatic-speech-recognition",
        model=ASR_MODEL,
        device="cuda" if DEVICE == "cuda" else -1,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    )
    asr.model.generation_config.alignment_heads = GenerationConfig.from_pretrained(BASE_MODEL).alignment_heads
    return asr


def transcribe(asr, audio16: np.ndarray) -> str:
    result = asr(
        {"array": audio16, "sampling_rate": 16000},
        chunk_length_s=30,
        stride_length_s=5,
        return_timestamps="word",
        generate_kwargs={"language": "is", "task": "transcribe", "no_repeat_ngram_size": 3},
    )
    return result["text"]


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).lower()).split())


def to16k(y: np.ndarray, sr: int) -> np.ndarray:
    if y.ndim > 1:
        y = y.mean(axis=1)
    return librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)


def spec_to_audio(spec: np.ndarray, complex_target: bool) -> np.ndarray:
    if complex_target:
        return librosa.istft(spec[0] + 1j * spec[1])
    return librosa.griffinlim(np.expm1(np.clip(spec[0], 0, None)), n_iter=64)


def summarize(records: list[dict]) -> None:
    df = pd.DataFrame(records)
    print(f"\n{'system':<12} {'n':>5} {'exact':>7} {'WER':>7} {'CER':>7} {'empty':>6}")
    for system, g in df.groupby("system", sort=False):
        refs, hyps = [norm(r) for r in g.ref], [norm(h) for h in g.hyp]
        wer = sum(Levenshtein.distance(r.split(), h.split()) for r, h in zip(refs, hyps)) / sum(len(r.split()) for r in refs)
        cer = sum(Levenshtein.distance(r, h) for r, h in zip(refs, hyps)) / sum(len(r) for r in refs)
        exact = np.mean([r == h for r, h in zip(refs, hyps)])
        empty = sum(h == "" for h in hyps)
        print(f"{system:<12} {len(g):>5} {exact:>7.3f} {wer:>7.3f} {cer:>7.3f} {empty:>6}")


if __name__ == "__main__":
    config = load_config(
        "ASR evaluation of IsoSignVid2Aud audio on the test clips",
        weights={"type": str, "default": "models/transformer/checkpoints/checkpoint_final.pt"},
        complex_target={"type": int, "default": 1, "help": "1 = paper's real/imag target"},
        pred_csv={"type": str, "default": None, "help": "Classifier predictions (Video file, Pred) for the lookup control"},
        tts_dir={"type": str, "default": None},
        out_dir={"type": str, "default": "outputs/asr_eval"},
        limit={"type": int, "default": 0},
    )
    cplx = bool(config.complex_target)
    out_dir = create_path(config.out_dir)
    tts_dir = Path(config.tts_dir or Path(config.data.processed.specs).parent / "tts_wav")

    feats = pd.read_csv(config.data.processed.vid_features.test, dtype={"Gloss": str})
    if config.limit > 0:
        feats = feats.head(config.limit)
    raw = pd.read_csv(config.data.raw.csvs.test, dtype={"Gloss": str, "Text": str})
    text = dict(zip(raw.Gloss, raw.Text))
    preds = None
    if config.pred_csv:
        p = pd.read_csv(config.pred_csv, dtype={"Pred": str})
        preds = dict(zip(p["Video file"], p.Pred))

    model = SpectrogramGenerator(spec_len=config.generator.max_length, mag_only=not cplx).to(DEVICE)
    load_model_weights(model, config.weights, DEVICE)
    model.eval()
    X = torch.tensor(feats[[c for c in feats.columns if c.startswith("feature_")]].values, dtype=torch.float32)
    with torch.no_grad():
        P = torch.cat([model(X[i:i + 64].to(DEVICE)).cpu() for i in range(0, len(X), 64)]).numpy()

    systems = ["generator", "tts_target"] + (["lookup"] if preds else [])
    res_path = out_dir / "results.jsonl"
    records = [json.loads(l) for l in open(res_path, encoding="utf-8")] if res_path.exists() else []
    done = {(r["system"], r["video"]) for r in records}
    print(f"{len(done)} transcriptions already done; systems: {systems}")

    asr = build_asr()
    with open(res_path, "a", encoding="utf-8") as f:
        for i, (video, gloss) in enumerate(zip(feats["Video file"], feats.Gloss)):
            for system in systems:
                if (system, video) in done:
                    continue
                if system == "generator":
                    audio = to16k(spec_to_audio(P[i], cplx), SR)
                    word = gloss
                else:
                    word = gloss if system == "tts_target" else preds[video]
                    audio = to16k(*sf.read(tts_dir / f"{word.replace('/', '_')}.wav"))
                hyp = transcribe(asr, audio)
                rec = {"system": system, "video": video, "gloss": gloss, "audio_word": word,
                       "ref": text[gloss], "hyp": hyp}
                records.append(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(feats)} clips")

    summarize(records)