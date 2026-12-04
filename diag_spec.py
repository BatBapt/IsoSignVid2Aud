import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

from models.transformer.model import SpectrogramGenerator
from models.transformer.train import complex_loss, log_mag_loss
from utils.common import create_path
from utils.config import load_config
from utils.model import load_model_weights

SR = 24000


def batched_loss(loss_fn, targets, preds, bs=64):
    losses = [loss_fn(targets[i:i + bs], preds[i:i + bs]).item()
              for i in range(0, len(targets), bs)]
    return float(np.mean(losses))


def log_mag(x: torch.Tensor) -> torch.Tensor:
    return torch.log1p(torch.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2))[:, None]


def to_audio(spec: np.ndarray, complex_target: bool) -> np.ndarray:
    if complex_target:
        return librosa.istft(spec[0] + 1j * spec[1])
    mag = np.expm1(np.clip(spec[0], 0, None))
    return librosa.griffinlim(mag, n_iter=64)


if __name__ == "__main__":
    config = load_config(
        "Diagnose the spectrogram generator",
        weights={"type": str, "default": "models/transformer/checkpoints/checkpoint_best.pt"},
        out_dir={"type": str, "default": "outputs/diag_spec"},
        n_audio={"type": int, "default": 5},
        complex_target={"type": int, "default": 0, "help": "1 = paper's real/imag target"},
    )
    cplx = bool(config.complex_target)
    loss_fn = complex_loss if cplx else log_mag_loss
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = create_path(config.out_dir)

    d = np.load(config.data.processed.specs)
    glosses = [str(g) for g in d["glosses"]]
    lib_c = torch.tensor(d["specs"], dtype=torch.float32)
    lib_lm = log_mag(lib_c)
    lib = lib_c if cplx else lib_lm
    g2i = {g: i for i, g in enumerate(glosses)}
    lib_n = F.normalize(lib_lm.flatten(1), dim=1).to(device)
    mean_spec = lib.mean(0, keepdim=True)
    off_lib = ~torch.eye(len(lib_n), dtype=torch.bool, device=device)
    print(f"target: {'complex (real/imag)' if cplx else 'log-magnitude'}")
    print(f"mean cosine between the {len(glosses)} targets: {(lib_n @ lib_n.T)[off_lib].mean():.3f}")

    model = SpectrogramGenerator(spec_len=config.generator.max_length, mag_only=not cplx).to(device)
    load_model_weights(model, config.weights, device)
    model.eval()

    for split in ["train", "val", "test"]:
        df = pd.read_csv(getattr(config.data.processed.vid_features, split), dtype={"Gloss": str})
        cols = [c for c in df.columns if c.startswith("feature_")]
        X = torch.tensor(df[cols].values, dtype=torch.float32)
        y = torch.tensor([g2i[g] for g in df.Gloss])
        T = lib[y]

        with torch.no_grad():
            P = torch.cat([model(X[i:i + 64].to(device)).cpu() for i in range(0, len(X), 64)])

        print(f"\n== {split} ({len(X)} clips)")
        print(f"loss model: {batched_loss(loss_fn, T, P):.4f} "
              f"| zeros: {batched_loss(loss_fn, T, torch.zeros_like(T)):.4f} "
              f"| mean spectrogram: {batched_loss(loss_fn, T, mean_spec.expand_as(T)):.4f}")

        pn = F.normalize((log_mag(P) if cplx else P).flatten(1), dim=1).to(device)
        sim = pn @ lib_n.T
        true = sim[torch.arange(len(y)), y.to(device)]
        rank = (sim > true[:, None]).sum(1) + 1
        print(f"retrieval vs {len(glosses)} targets: top1 {(rank == 1).float().mean():.3f}, "
              f"MRR {(1 / rank.float()).mean():.3f}, median rank {rank.median().item()} "
              f"(chance top1 {1 / len(glosses):.4f})")

        if len(pn) <= 2000:
            off = ~torch.eye(len(pn), dtype=torch.bool, device=device)
            print(f"mean cosine between predictions: {(pn @ pn.T)[off].mean():.3f}")

        if split == "test":
            for i in range(min(config.n_audio, len(X))):
                g = df.Gloss[i].replace("/", "_")
                for name, s in [("pred", P[i]), ("target", T[i])]:
                    sf.write(out_dir / f"{i}_{g}_{name}.wav", to_audio(s.numpy(), cplx), SR)
            print(f"wrote {config.n_audio} pred/target pairs to {out_dir}")