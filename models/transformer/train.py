from dataclasses import asdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.transformer.dataset import SpectrogramDataset
from models.transformer.model import SpectrogramGenerator
from utils.common import create_path, get_logger
from utils.config import TransformerTraining as TrainConfig
from utils.config import load_config
from utils.model import EarlyStopping, load_model_weights, save_model

logger = get_logger("logs/transformer_training.log")


def spectral_convergence_loss(mel_true, mel_pred):
    return torch.norm(mel_true - mel_pred, p="fro") / torch.norm(mel_true, p="fro")


def complex_loss(
    true_complex, pred_complex, lambda_sc=0.5, lambda_mse=0.0, lambda_l1=2.0
):
    # Extract real and imaginary parts
    true_real, true_imag = true_complex[:, 0:1], true_complex[:, 1:2]
    pred_real, pred_imag = pred_complex[:, 0:1], pred_complex[:, 1:2]

    # L1 loss for both components
    l1_real = nn.functional.l1_loss(pred_real, true_real)
    l1_imag = nn.functional.l1_loss(pred_imag, true_imag)

    # MSE loss for both components
    mse_real = nn.functional.mse_loss(true_real, pred_real)
    mse_imag = nn.functional.mse_loss(true_imag, pred_imag)

    # Spectral convergence for both components
    sc_real = spectral_convergence_loss(true_real, pred_real)
    sc_imag = spectral_convergence_loss(true_imag, pred_imag)

    # Reconstruction of magnitude
    """
    old version
    true_mag = torch.sqrt(true_real**2 + true_imag**2)
    pred_mag = torch.sqrt(pred_real**2 + pred_imag**2)
    """
    true_mag = torch.sqrt(true_real**2 + true_imag**2 + 1e-8)
    pred_mag = torch.sqrt(pred_real**2 + pred_imag**2 + 1e-8)
    mag_loss = nn.functional.l1_loss(pred_mag, true_mag)

    # Combined loss
    return (
        lambda_l1 * (l1_real + l1_imag + mag_loss)
        + lambda_mse * (mse_real + mse_imag)
        + lambda_sc * (sc_real + sc_imag)
    )
    
def log_mag_loss(true_mag, pred_mag, lambda_sc=0.5, lambda_l1=2.0):
    l1 = nn.functional.l1_loss(pred_mag, true_mag)
    sc = spectral_convergence_loss(true_mag, pred_mag)
    return lambda_l1 * l1 + lambda_sc * sc


class Trainer:
    def __init__(
        self,
        train_data_path: str,
        val_data_path: str,
        specs_csv: str,
        model: SpectrogramGenerator,
        train_config: TrainConfig,
        spec_len: int,
        checkpoint_path: str,
        device: torch.device,
        log_mag: bool = True,
    ) -> None:
        self.device = device
        self.log_mag = log_mag
        self.model = model
        self.train_config = train_config
        self.checkpoint_path = create_path(checkpoint_path)

        self.train_loader = self.get_dataloader(train_data_path, specs_csv, spec_len)
        self.val_loader = self.get_dataloader(val_data_path, specs_csv, spec_len)

    def get_dataloader(
        self, features_csv: str, spec_csv: str, spec_len: int
    ) -> DataLoader:
        dataset = SpectrogramDataset(features_csv, spec_csv, spec_len, log_mag=self.log_mag)
        dataloader = DataLoader(
            dataset,
            batch_size=self.train_config.batch_size,
            shuffle=True,
            num_workers=self.train_config.num_workers,
        )
        return dataloader

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0

        for features, spectrograms in tqdm(
            self.train_loader, f"Epoch {epoch}/{self.train_config.epochs}"
        ):
            features = features.to(self.device)
            spectrograms = spectrograms.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(features)
            loss = self.criterion(spectrograms, outputs)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    def validate(self) -> float:
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for features, spectrograms in tqdm(self.val_loader, "Validation"):
                features = features.to(self.device)
                spectrograms = spectrograms.to(self.device)

                outputs = self.model(features)
                loss = self.criterion(spectrograms, outputs)
                total_loss += loss.item()

        return total_loss / len(self.val_loader)

    def train(self, use_cosine: bool = False) -> None:
        self.criterion = log_mag_loss if self.log_mag else complex_loss
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.train_config.lr,
            weight_decay=self.train_config.weight_decay,
        )

        if use_cosine:
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, self.train_config.scheduler_max_T
            )
        else:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                patience=self.train_config.scheduler_patience,
                factor=self.train_config.scheduler_factor,
            )
        early_stopping = EarlyStopping(
            patience=self.train_config.patience, verbose=True
        )

        logger.info("Started transformer training with complex spectrograms.")
        for epoch in range(self.train_config.epochs):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            if use_cosine:
                self.scheduler.step()
            else:
                self.scheduler.step(val_loss)
            logger.info(
                f"Epoch: {epoch + 1} Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}"
            )

            early_stopping(val_loss)
            if early_stopping.best_loss == val_loss:
                logger.info("Best Model. Saving ...")
                save_model(
                    self.model,
                    asdict(self.train_config),
                    val_loss,
                    self.checkpoint_path / "checkpoint_best.pt",
                )

            if early_stopping.early_stop and self.train_config.enable_earlystop:
                logger.warning("Early stopping triggered.")
                break

        logger.warning(
            f"Stopped training with best_loss: {early_stopping.best_loss:.4f}."
        )
        save_model(
            self.model,
            asdict(self.train_config),
            val_loss,
            self.checkpoint_path / "checkpoint_final.pt",
        )


if __name__ == "__main__":
    config = load_config(
        "Transforming video features into spectrogram features",
        use_cosine={
            "type": bool,
            "default": False,
            "help": "Use cosine annealing scheduler instead of ReduceLROnPlateau",
        },
        weights_path={
            "type": str,
            "default": None,
            "help": "Path to the model weights to load for fine-tuning",
        },
        complex_target={
            "type": int, 
            "default": 0, 
            "help": "1 = paper's real/imag target"
        },
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.debug(f"Using Device: {device}")

    model = SpectrogramGenerator(
        spec_len=config.generator.max_length, mag_only=not config.complex_target
    ).to(device)

    if config.weights_path:
        load_model_weights(model, config.weights_path, device)

    trainer = Trainer(
        config.data.processed.vid_features.train,
        config.data.processed.vid_features.val,
        config.data.processed.specs,
        model,
        config.transformer.training,
        config.generator.max_length,
        config.transformer.checkpoints,
        device,
        log_mag=not config.complex_target,
    )

    trainer.train(use_cosine=config.use_cosine)
