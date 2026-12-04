import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SpectrogramDataset(Dataset):
    def __init__(
        self, features_csv: str, spectrograms_path: str, spec_len: int = 80, log_mag: bool = True
    ) -> None:
        self.features_df = pd.read_csv(features_csv, dtype={"Gloss": str})
        feature_cols = [col for col in self.features_df.columns if "feature_" in col]

        d = np.load(spectrograms_path)
        assert d["specs"].shape[-1] == spec_len, (
            f"specs have {d['specs'].shape[-1]} frames, config says {spec_len}"
        )
        self.spectrograms = {
            str(g): s for g, s in zip(d["glosses"], d["specs"]) if not np.allclose(s, 0)
        }
        if log_mag:
            self.spectrograms = {
                g: np.log1p(np.sqrt(s[0] ** 2 + s[1] ** 2))[None].astype(np.float32)
                for g, s in self.spectrograms.items()
            }

        self.features_df = self.features_df[
            self.features_df.Gloss.isin(self.spectrograms.keys())
        ].reset_index(drop=True)
        self.features = self.features_df[feature_cols].values
        self.words = self.features_df["Gloss"]

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        feature = torch.Tensor(self.features[idx])
        word = self.words[idx]
        spectrogram = torch.Tensor(self.spectrograms[word])
        return feature, spectrogram
