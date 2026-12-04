import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

from models.transformer.model import SpectrogramGenerator
from models.transformer.train import complex_loss
from utils.common import create_path
from utils.config import load_config
from utils.model import load_model_weights

SR = 24000


def batched_loss(targets, preds, bs=64):
    losses = [complex_loss(targets[i:i + bs], preds[i:i + bs]).item()
              for i in range(0, len(targets), bs)]
    return float(np.mean(losses))


def log_mag(x):
    return torch.log1p(torch.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2)).flatten(1)


if __name__ == "__main__":
    config = load_config(
        "Diagnose the spectrogram generator",
        weights={"type": str, "default": "models/transformer/checkpoints/checkpoint_best.pt"},
        out_dir={"type": str, "default": "outputs/diag_spec"},
        n_audio={"type": int, "default": 5},
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = create_path(config.out_dir)

    d = np.load(config.data.processed.specs)
    glosses = [str(g) for g in d["glosses"]]
    lib = torch.tensor(d["specs"])
    g2i = {g: i for i, g in enumerate(glosses)}
    lib_mag = F.normalize(log_mag(lib), dim=1).to(device)
    mean_spec = lib.mean(0, keepdim=True)

    model = SpectrogramGenerator(spec_len=config.generator.max_length).to(device)
    load_model_weights(model, config.weights, device)
    model.eval()

    for split in ["val", "test"]:
        df = pd.read_csv(getattr(config.data.processed.vid_features, split), dtype={"Gloss": str})
        cols = [c for c in df.columns if c.startswith("feature_")]
        X = torch.tensor(df[cols].values, dtype=torch.float32)
        y = torch.tensor([g2i[g] for g in df.Gloss])
        T = lib[y]

        with torch.no_grad():
            P = torch.cat([model(X[i:i + 64].to(device)).cpu() for i in range(0, len(X), 64)])

        print(f"\n== {split} ({len(X)} clips)")
        print(f"loss model: {batched_loss(T, P):.4f}")
        print(f"loss zeros: {batched_loss(T, torch.zeros_like(T)):.4f}")
        print(f"loss mean spectrogram: {batched_loss(T, mean_spec.expand_as(T)):.4f}")

        pm = F.normalize(log_mag(P), dim=1).to(device)
        sim = pm @ lib_mag.T
        true = sim[torch.arange(len(y)), y.to(device)]
        rank = (sim > true[:, None]).sum(1) + 1
        print(f"retrieval vs {len(glosses)} targets: top1 {(rank == 1).float().mean():.3f}, "
              f"MRR {(1 / rank.float()).mean():.3f}, median rank {rank.median().item()} "
              f"(chance top1 {1 / len(glosses):.4f})")

        off = ~torch.eye(len(pm), dtype=torch.bool, device=device)
        print(f"mean cosine between predictions: {(pm @ pm.T)[off].mean():.3f} | "
              f"between targets: {(lib_mag @ lib_mag.T)[~torch.eye(len(lib_mag), dtype=torch.bool, device=device)].mean():.3f}")

        if split == "test":
            for i in range(min(config.n_audio, len(X))):
                g = df.Gloss[i].replace("/", "_")
                for name, s in [("pred", P[i]), ("target", T[i])]:
                    wav = librosa.istft(s[0].numpy() + 1j * s[1].numpy())
                    sf.write(out_dir / f"{i}_{g}_{name}.wav", wav, SR)
            print(f"wrote {config.n_audio} pred/target pairs to {out_dir}")