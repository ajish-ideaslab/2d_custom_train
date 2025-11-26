#!/usr/bin/env python3

import logging
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import yaml
from tqdm.auto import tqdm
from ultralytics import YOLO
from ideaslab.tool.specs.core.graph.pose import IL_POSE_2  # type: ignore[import]
from ideaslab.tool.specs.core.graph.golf import GOLFCLUB_FULL_2  # type: ignore[import]
import ideaslab.tool.painter as painter  # type: ignore[import]

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

ROOT = Path(__file__).resolve().parent
DATA_CONFIG = ROOT / "data" / "dataset.yaml"
INPUT_SOURCE = Path("/home/pradeep/nas/AI_Team/Shared/Test_Video")
OUTPUT_DIR = ROOT / "output_videos"
WEIGHTS_PATH = ROOT / "runs" / "pose" / "yolov11x_pose29_custom_1125" / "weights" / "best.pt"
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")


def resolve_device() -> str:
    if torch.cuda.is_available():
        logging.info("Using CUDA device: %s", torch.cuda.get_device_name(0))
        return "cuda:0"
    logging.warning("CUDA not available, falling back to CPU")
    return "cpu"


def collect_videos(source: Path) -> list[Path]:
    if source.is_file():
        if source.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported video type: {source}")
        return [source]
    if source.is_dir():
        return sorted(
            path
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        )
    raise FileNotFoundError(f"Input path not found: {source}")


def relative_output_name(video_path: Path, root: Path) -> str:
    relative = video_path.relative_to(root)
    parents = [part for part in relative.parts[:-1] if part not in (".", "")]
    prefix = "__".join(parents)
    stem = video_path.stem
    return f"{prefix}__{stem}.mp4" if prefix else f"{stem}.mp4"


def load_dataset_spec(cfg_path: Path) -> list[str]:
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing dataset config: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    kpt_shape = cfg.get("kpt_shape")
    if not kpt_shape or len(kpt_shape) != 2:
        raise ValueError("dataset.yaml must define kpt_shape as [count, dims]")
    target_len = kpt_shape[0]

    raw_names = cfg.get("kpt_names", [])
    if isinstance(raw_names, dict):
        names = [raw_names.get(i, f"kp_{i}") for i in range(target_len)]
    elif isinstance(raw_names, list | tuple):
        names = []
        for entry in raw_names:
            if isinstance(entry, dict):
                value = next(iter(entry.values()))
                names.append(value)
            else:
                names.append(str(entry))
        names = names[:target_len]
    elif isinstance(raw_names, Iterable):
        names = [str(item) for item in raw_names][:target_len]
    else:
        names = [f"kp_{i}" for i in range(target_len)]
    if len(names) < target_len:
        names.extend(f"kp_{i}" for i in range(len(names), target_len))

    return names


def probe_video(path: Path) -> tuple[int, int, float, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    return width, height, fps, frame_count


def extract_primary_keypoints(result) -> np.ndarray | None:
    if result.keypoints is None or result.keypoints.xy is None:
        return None
    xy = result.keypoints.xy
    if len(xy) == 0:
        return None
    if result.boxes is not None and result.boxes.conf is not None and len(result.boxes.conf) == len(xy):
        index = int(torch.argmax(result.boxes.conf).item())
    else:
        index = 0
    xy_np = xy[index].detach().cpu().numpy()
    conf_tensor = getattr(result.keypoints, "conf", None)
    if conf_tensor is not None and len(conf_tensor) > 0:
        conf_np = conf_tensor[index].detach().cpu().numpy()
        conf_np = np.reshape(conf_np, (conf_np.shape[0], -1))
        conf_col = conf_np[:, :1]
    else:
        conf_col = np.ones((xy_np.shape[0], 1), dtype=xy_np.dtype)
    return np.concatenate([xy_np, conf_col], axis=1)


def split_keypoints(keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = keypoints.shape[0]
    if total < 29:
        pad = np.full((29 - total, keypoints.shape[1]), np.nan, dtype=keypoints.dtype)
        keypoints = np.vstack([keypoints, pad])
    human = keypoints[:24]
    club = keypoints[24:29]
    return human, club


def draw_keypoints_with_painter(
    image: np.ndarray,
    human_kps: np.ndarray,
    club_kps: np.ndarray,
    human_spec,
    club_spec,
) -> np.ndarray:
    fig = painter.image2D.ImageDrawer(image)
    if human_spec is not None and hasattr(human_spec, "groups"):
        fig.add_skeleton(human_kps, spec=human_spec)
    if club_spec is not None and hasattr(club_spec, "groups"):
        fig.add_skeleton(club_kps, spec=club_spec)
    return fig.submit()


def run_video_inference(
    model: YOLO,
    video_path: Path,
    output_path: Path,
    device: str,
    human_spec,
    club_spec,
) -> None:
    width, height, fps, total_frames = probe_video(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    frame_bar = tqdm(
        desc=video_path.name,
        unit="frame",
        leave=False,
        total=total_frames if total_frames > 0 else None,
    )
    use_half = device.startswith("cuda")

    stream = model.predict(
        source=str(video_path),
        device=device,
        stream=True,
        imgsz=640,
        vid_stride=1,
        conf=0.25,
        half=use_half,
        verbose=False,
    )
    try:
        for result in stream:
            frame = result.orig_img.copy()
            keypoints = extract_primary_keypoints(result)
            if keypoints is not None:
                human_kps, club_kps = split_keypoints(keypoints)
                frame = draw_keypoints_with_painter(frame, human_kps, club_kps, human_spec, club_spec)
            writer.write(frame)
            frame_bar.update(1)
    finally:
        writer.release()
        frame_bar.close()


def infer_all() -> None:
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Missing weights: {WEIGHTS_PATH}")

    videos_root = INPUT_SOURCE if INPUT_SOURCE.is_dir() else INPUT_SOURCE.parent
    videos = collect_videos(INPUT_SOURCE)
    if not videos:
        logging.warning("No videos found under %s", INPUT_SOURCE)
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    keypoint_names = load_dataset_spec(DATA_CONFIG)
    logging.info("Loaded %d keypoints from dataset spec", len(keypoint_names))

    device = resolve_device()
    model = YOLO(str(WEIGHTS_PATH))
    human_spec = IL_POSE_2
    club_spec = GOLFCLUB_FULL_2

    with tqdm(total=len(videos), desc="Pose inference", unit="video") as progress:
        for video_path in videos:
            output_name = relative_output_name(video_path, videos_root)
            output_path = OUTPUT_DIR / output_name
            logging.info("Processing %s -> %s", video_path, output_path)
            try:
                run_video_inference(model, video_path, output_path, device, human_spec, club_spec)
                logging.info("Finished %s", output_path)
            except torch.cuda.OutOfMemoryError:
                logging.warning("CUDA OOM on %s; retrying on CPU", video_path)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                run_video_inference(model, video_path, output_path, "cpu", human_spec, club_spec)
            except Exception:
                logging.exception("Failed to process %s", video_path)
            progress.update(1)


if __name__ == "__main__":
    infer_all()