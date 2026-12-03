import io
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from gtts import gTTS

from utils.common import create_path, get_logger
from utils.config import load_config

logger = get_logger("logs/spectrogram_generation.log")
SR = 24000


def tts_wav(text: str, wav_path: Path, retries: int = 5) -> np.ndarray:
    if wav_path.exists():
        y, _ = sf.read(wav_path)
        return y
    for k in range(retries):
        try:
            buf = io.BytesIO()
            gTTS(text=text, lang="is").write_to_fp(buf)
            buf.seek(0)
            y, sr = sf.read(buf)
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            sf.write(wav_path, y, SR)
            time.sleep(1)
            return y
        except Exception as e:
            logger.warning(f"{text}: attempt {k + 1} failed ({e})")
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"TTS failed for {text}")


def to_spec(y: np.ndarray, max_length: int) -> tuple[np.ndarray, int]:
    D = librosa.stft(y)
    n = D.shape[1]
    if n < max_length:
        D = np.pad(D, ((0, 0), (0, max_length - n)))
    else:
        D = D[:, :max_length]
    return np.stack([D.real, D.imag]).astype(np.float32), n


if __name__ == "__main__":
    config = load_config(
        "Generate Icelandic TTS spectrograms for glosses",
        wav_dir={"type": str, "default": None, "help": "Folder for TTS wav files"},
        limit={"type": int, "default": 0, "help": "Only process the first N words (test)"},
    )

    df = pd.read_csv(config.data.raw.csvs.train, dtype={"Gloss": str, "Text": str})
    words = df.drop_duplicates("Gloss")[["Gloss", "Text"]].sort_values("Gloss")
    if config.limit > 0:
        words = words.head(config.limit)

    specs_path = create_path(config.data.processed.specs)
    wav_dir = create_path(config.wav_dir or specs_path.parent / "tts_wav")
    max_length = config.generator.max_length

    glosses, specs, n_frames = [], [], []
    for gloss, text in zip(words.Gloss, words.Text):
        y = tts_wav(text, wav_dir / f"{gloss.replace('/', '_')}.wav")
        spec, n = to_spec(y, max_length)
        glosses.append(gloss)
        specs.append(spec)
        n_frames.append(n)
        logger.info(f"{gloss} -> '{text}': {len(y) / SR:.2f} s, {n} frames")

    n_frames = np.array(n_frames)
    np.savez(specs_path, glosses=np.array(glosses), specs=np.stack(specs), n_frames=n_frames)

    logger.info(f"Saved {len(glosses)} spectrograms {np.stack(specs).shape} to {specs_path}")
    logger.info(f"STFT frames: median {np.median(n_frames):.0f}, p90 {np.percentile(n_frames, 90):.0f}, max {n_frames.max()}")
    logger.info(f"Truncated at {max_length} frames: {(n_frames > max_length).sum()}/{len(n_frames)}")