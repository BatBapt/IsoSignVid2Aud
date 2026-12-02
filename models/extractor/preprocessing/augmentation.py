import random
from pathlib import Path

import cv2
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from pytorchvideo.data.encoded_video import EncodedVideo
from pytorchvideo.transforms import Permute, ShortSideScale
from torchvision.transforms import ColorJitter, Compose, Lambda
from torchvision.transforms._transforms_video import (
    CenterCropVideo,
)
from tqdm import tqdm

from utils.common import create_path, get_logger
from utils.config import Splits, load_config

logger = get_logger("logs/video_augmentation.log")


def apply_augmentation(frames: torch.Tensor) -> torch.Tensor:
    side_size = 256
    crop_size = 256
    transform = Compose(
        [
            ShortSideScale(size=side_size),
            CenterCropVideo(crop_size=(crop_size, crop_size)),
            Permute((1, 0, 2, 3)),
            Lambda(lambda x: (x / 255.0)),
            ColorJitter(brightness=0.6, contrast=0.6, hue=0.2, saturation=0.6),
            Lambda(lambda x: (x * 255.0)),
        ]
    )
    rotation_angle = random.uniform(-15, 15)
    tot_frames = int(frames.shape[1])
    temporal_mask = torch.ones(tot_frames, dtype=torch.bool)
    num_frames_to_drop = random.randint(0, tot_frames // 8)
    drop_indices = random.sample(range(tot_frames), num_frames_to_drop)
    temporal_mask[drop_indices] = False

    frames_aug = transform(frames)
    frames_aug = frames_aug[temporal_mask, :, :, :]
    frames_aug = TF.rotate(frames_aug, rotation_angle)
    return frames_aug


"""
old version
def save_video(frames: torch.Tensor, output_path: str | Path, fps: int = 25) -> None:
    height, width = frames.shape[2], frames.shape[3]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame_tensor in frames:
        frame_np = (frame_tensor).permute(1, 2, 0).cpu().numpy().astype("uint8")
        frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)

    out.release()
"""
def save_video(frames: torch.Tensor, output_path: str | Path, fps: int = 30) -> None:
    height, width = frames.shape[2], frames.shape[3]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    for frame_tensor in frames:
        frame_np = (frame_tensor).permute(1, 2, 0).cpu().numpy().astype("uint8")
        frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)

    out.release()


def augment_dataset(
    data: pd.DataFrame,
    video_root: Path,
    output_dir: Path,
    num_augmentations: int,
    device: torch.device,
) -> pd.DataFrame:
    augmented_data = []

    for row in tqdm(range(len(data)), desc="Augmenting videos"):
        item = data.iloc[row]
        video_path = video_root / item["Video file"]

        # Load original video
        video = EncodedVideo.from_path(video_path)
        video_data = video.get_clip(start_sec=0, end_sec=video.duration)
        video_frames = video_data["video"]

        if "bbox" in item.index and pd.notna(item["bbox"]):
            x1, y1, x2, y2 = map(int, item["bbox"].strip("[]").split(","))
            # video_frames = video_frames[:, :, x1:x2, y1:y2]

        if (
            "frame_start" in item.index
            and pd.notna(item["frame_start"])
            and "frame_end" in item.index
            and pd.notna(item["frame_end"])
        ):
            frame_start = int(item["frame_start"])
            frame_end = int(item["frame_end"])
            # video_frames = video_frames[:, frame_start:frame_end, :, :]

        try:
            for i in range(num_augmentations):
                augmented_frames = apply_augmentation(video_frames.to(device))
                video_file = item["Video file"]
                new_video_path = output_dir / f"{i}_{video_file}"
                save_video(augmented_frames, new_video_path)
                new_item = item.copy()
                new_item["Video file"] = f"{i}_{video_file}"
                augmented_data.append(new_item)

        except Exception as e:
            logger.error(f"Failed to augment video {video_path}: {str(e)}")
            continue

    return pd.concat(augmented_data, axis=1).T


"""
old version
def main(
    csvs_path: Splits,
    video_root: str,
    output_video_dir: Path,
    num_augmentations: int,
    device: torch.device,
) -> None:
    for split in ["train", "test", "val"]:
        csv_path = getattr(csvs_path, split)
        data = pd.read_csv(csv_path)
        augmented_data = augment_dataset(
            data, Path(video_root), output_video_dir, num_augmentations, device
        )
        augmented_data.to_csv(csv_path, index=False)

        logger.info(f"Created {len(augmented_data)} augmented videos for {csv_path}")
"""

def main(
    csvs_path: Splits,
    video_root: str,
    output_video_dir: Path,
    num_augmentations: int,
    device: torch.device,
) -> None:
    for split in ["train", "val", "test"]:
        csv_path = getattr(csvs_path, split)
        data = pd.read_csv(csv_path, dtype={"Gloss": str})

        for f in data["Video file"]:
            link = output_video_dir / f
            if not link.exists():
                link.symlink_to((Path(video_root) / f).resolve())

        if split == "train":
            augmented = augment_dataset(
                data, Path(video_root), output_video_dir, num_augmentations, device
            )
            data = pd.concat([data, augmented], ignore_index=True)

        data.to_csv(csv_path, index=False)
        logger.info(f"{split}: {len(data)} videos written to {csv_path}")


if __name__ == "__main__":
    config = load_config("Video Data Augmentation for Sign Language Dataset")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_video_dir = create_path(config.data.processed.videos)

    main(
        config.data.processed.csvs,
        config.data.raw.videos,
        output_video_dir,
        config.extractor.num_augmentations,
        device,
    )
