from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.extractor.dataset import WLASLDataset
from models.extractor.model import Extractor
from utils.common import create_path, create_subset, get_logger
from utils.config import load_config
from utils.model import load_model_weights

logger = get_logger("logs/extractor_testing.log")


class Tester:
    def __init__(
        self,
        model: Extractor,
        test_data_path: str | Path,
        video_root: str | Path,
        device: torch.device,
        batch_size: int = 16,
        num_workers: int = 4,
        classlist=None,
    ) -> None:
        self.device = device
        logger.debug(f"Using Device: {self.device}")

        self.model = model
        self.video_root = video_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.classlist = classlist

        self.test_loader = self.get_dataloader(test_data_path, video_root)

    def get_dataloader(self, data_path, video_root) -> DataLoader:
        dataset = WLASLDataset(data_path, video_root, classlist=self.classlist)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=self.num_workers,
        )
        return dataloader

    def evaluate(self) -> dict:
        self.model.eval()

        all_labels = []
        all_outputs = []
        all_predictions = []
        all_top5_predictions = []

        with torch.no_grad():
            for inputs, labels in tqdm(self.test_loader, desc="Testing"):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                _, outputs = self.model(inputs)

                _, top1_preds = torch.max(outputs, 1)
                _, top5_preds = torch.topk(outputs, 5, dim=1)

                all_labels.extend(labels.cpu().numpy())
                all_outputs.append(outputs.cpu())
                all_predictions.extend(top1_preds.cpu().numpy())
                all_top5_predictions.extend(top5_preds.cpu().numpy())

        # Convert to numpy arrays
        all_labels = np.array(all_labels)
        all_predictions = np.array(all_predictions)
        all_top5_predictions = np.array(all_top5_predictions)
        class_names = sorted(self.test_loader.dataset.classes)

        # Calculate metrics
        results = {}
        logits = torch.cat(all_outputs)
        lab = torch.tensor(all_labels)
        true = logits[torch.arange(len(lab)), lab]
        rank = (logits > true[:, None]).sum(1) + ((logits == true[:, None]).sum(1) - 1) / 2 + 1
        results["mrr"] = (1 / rank.float()).mean().item()
        results["median_rank"] = rank.median().item()

        # Top-1 accuracy
        top1_acc = (all_predictions == all_labels).mean() * 100
        results["top1_accuracy"] = top1_acc

        # Top-5 accuracy
        top5_correct = 0
        for i, label in enumerate(all_labels):
            if label in all_top5_predictions[i]:
                top5_correct += 1
        top5_acc = (top5_correct / len(all_labels)) * 100
        results["top5_accuracy"] = top5_acc

        # F1 scores
        f1_per_class = f1_score(all_labels, all_predictions, average=None)
        f1_weighted = f1_score(all_labels, all_predictions, average="weighted")

        results["f1_weighted"] = f1_weighted
        results["f1_per_class"] = f1_per_class

        # Detailed classification report
        class_report = classification_report(
            all_labels, all_predictions, output_dict=True, target_names=class_names
        )
        results["classification_report"] = class_report

        # Confusion Matrix
        cm = confusion_matrix(all_labels, all_predictions)

        row_sums = cm.sum(axis=1)
        normalized_cm = np.zeros_like(cm, dtype=float)

        for i in range(len(row_sums)):
            if row_sums[i] > 0:
                normalized_cm[i] = cm[i] / row_sums[i] * 100

        results["confusion_matrix"] = normalized_cm

        return results

    def print_results(self, results: dict, output_path: Path) -> None:
        logger.info("Test Results:")
        logger.info(f"Top-1 Accuracy: {results['top1_accuracy']:.2f}%")
        logger.info(f"Top-5 Accuracy: {results['top5_accuracy']:.2f}%")
        logger.info(f"Weighted F1-Score: {results['f1_weighted']:.4f}")
        logger.info(f"MRR: {results['mrr']:.4f}, median rank: {results['median_rank']:.0f}")

        logger.info("Per-class metrics available in results['classification_report']")

        # Save results to CSV
        results_df = pd.DataFrame(
            {
                "Class": list(results["classification_report"].keys())[:-3],
                "Precision": [
                    results["classification_report"][c]["precision"]
                    for c in list(results["classification_report"].keys())[:-3]
                ],
                "Recall": [
                    results["classification_report"][c]["recall"]
                    for c in list(results["classification_report"].keys())[:-3]
                ],
                "F1-Score": [
                    results["classification_report"][c]["f1-score"]
                    for c in list(results["classification_report"].keys())[:-3]
                ],
                "Support": [
                    results["classification_report"][c]["support"]
                    for c in list(results["classification_report"].keys())[:-3]
                ],
            }
        )

        results_df.to_csv(output_path / "test_results_per_class.csv", index=False)
        logger.info("Per-class results saved to 'test_results_per_class.csv'")

        # Save summary metrics
        summary_df = pd.DataFrame(
            {
                "Metric": ["Top-1 Accuracy", "Top-5 Accuracy", "Weighted F1-Score"],
                "Value": [
                    results["top1_accuracy"],
                    results["top5_accuracy"],
                    results["f1_weighted"],
                ],
            }
        )

        summary_df.to_csv(output_path / "test_results_summary.csv", index=False)

        np.save(output_path / "cnf.npy", results["confusion_matrix"])
        logger.info("Summary results saved to 'test_results_summary.csv'")


if __name__ == "__main__":
    config = load_config(
        "Test video classification model",
        output_path={
            "type": str,
            "default": "models/extractor/test_results",
            "help": "Path to save test results",
        },
        model_weights={
            "type": str,
            "default": "models/checkpoints/extractor_best.pt",
            "help": "Path to the model weights for testing",
        },
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    output_path = create_path(config.output_path)

    test_data = create_subset(config.data.processed.csvs.test, config.n_words)

    model = Extractor(
        num_classes=config.n_words,
        base_model=config.extractor.model,
        n_freeze=config.extractor.training.freeze,
    ).to(device)

    load_model_weights(model, config.model_weights, device)

    tester = Tester(
        model=model,
        test_data_path=test_data,
        video_root=config.data.processed.videos,
        batch_size=config.extractor.training.batch_size * 2,
        num_workers=6, # config.extractor.training.num_workers,
        device=device,
        classlist=config.data.processed.classlist
    )

    results = tester.evaluate()
    tester.print_results(results, output_path)
