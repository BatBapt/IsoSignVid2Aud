from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from models.transformer.model import SpectrogramGenerator
from utils.common import create_path
from utils.config import load_config
from utils.model import load_model_weights

SR = 24000


def spec_to_audio(spec: np.ndarray, complex_target: bool) -> np.ndarray:
    if complex_target:
        return librosa.istft(spec[0] + 1j * spec[1])
    return librosa.griffinlim(np.expm1(np.clip(spec[0], 0, None)), n_iter=64)


if __name__ == "__main__":
    config = load_config(
        "Generate IsoSignVid2Aud audio and an ASR manifest for the test clips",
        weights={"type": str, "default": "models/transformer/checkpoints/checkpoint_final.pt"},
        complex_target={"type": int, "default": 1, "help": "1 = paper's real/imag target"},
        pred_csv={"type": str, "default": None, "help": "Classifier predictions (Video file, Pred) for the lookup control"},
        tts_dir={"type": str, "default": None},
        out_dir={"type": str, "default": "outputs/asr_eval"},
        limit={"type": int, "default": 0},
    )
    cplx = bool(config.complex_target)
    out_dir = create_path(config.out_dir)
    gen_dir = create_path(out_dir / "audio_generator")
    tts_dir = Path(config.tts_dir or Path(config.data.processed.specs).parent / "tts_wav").resolve()

    feats = pd.read_csv(config.data.processed.vid_features.test, dtype={"Gloss": str})
    if config.limit > 0:
        feats = feats.head(config.limit)
    raw = pd.read_csv(config.data.raw.csvs.test, dtype={"Gloss": str, "Text": str})
    text = dict(zip(raw.Gloss, raw.Text))
    preds = None
    if config.pred_csv:
        p = pd.read_csv(config.pred_csv, dtype={"Pred": str})
        preds = dict(zip(p["Video file"], p.Pred))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpectrogramGenerator(spec_len=config.generator.max_length, mag_only=not cplx).to(device)
    load_model_weights(model, config.weights, device)
    model.eval()
    X = torch.tensor(feats[[c for c in feats.columns if c.startswith("feature_")]].values, dtype=torch.float32)
    with torch.no_grad():
        P = torch.cat([model(X[i:i + 64].to(device)).cpu() for i in range(0, len(X), 64)]).numpy()

    tts = lambda w: str(tts_dir / f"{w.replace('/', '_')}.wav")
    rows = []
    for i, (video, gloss) in enumerate(zip(feats["Video file"], feats.Gloss)):
        path = (gen_dir / f"{Path(video).stem}.wav").resolve()
        sf.write(path, spec_to_audio(P[i], cplx), SR)
        rows.append({"system": "generator", "video": video, "gloss": gloss, "audio_word": gloss, "path": str(path)})
        rows.append({"system": "tts_target", "video": video, "gloss": gloss, "audio_word": gloss, "path": tts(gloss)})
        if preds:
            rows.append({"system": "lookup", "video": video, "gloss": gloss, "audio_word": preds[video], "path": tts(preds[video])})

    manifest = pd.DataFrame(rows)
    manifest["ref"] = manifest.gloss.map(text)
    missing = [p for p in manifest.path if not Path(p).exists()]
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    print(f"{len(feats)} generator WAVs in {gen_dir}")
    print(f"manifest: {len(manifest)} rows, systems {manifest.system.unique().tolist()}, missing audio files: {len(missing)}")
    print(f"written to {out_dir / 'manifest.csv'}")