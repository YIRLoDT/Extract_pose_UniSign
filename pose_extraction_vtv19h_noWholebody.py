import argparse
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ort.preload_dlls(directory="")

from rtmlib import RTMPose, Wholebody
from tqdm import tqdm


def process_frame(frame, pose_model):
    """Extract pose from a full-frame person crop and normalize keypoints."""
    frame = np.uint8(frame)
    height, width, _ = frame.shape

    # The videos have already been cropped to one person, so bypass the
    # detector and treat the complete frame as that person's bounding box.
    full_frame_bbox = [[0, 0, width, height]]
    keypoints, scores = pose_model(frame, bboxes=full_frame_bbox)

    # RTMPose returns keypoints in pixel coordinates with shape
    # (1, number_of_keypoints, 2).
    keypoints = keypoints / np.array([width, height])[None, None]
    return keypoints, scores


def process_video(
    video_path,
    src_dir,
    tgt_dir,
    pose_model,
    max_workers=16,
    overwrite=False,
):
    """Extract pose from a video and preserve its path relative to src_dir."""
    relative_path = video_path.relative_to(src_dir).with_suffix(".pkl")
    output_path = tgt_dir / relative_path

    if output_path.exists() and not overwrite:
        return "skipped"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"\nFailed to open video: {video_path}")
        return "failed"

    frames = []
    while True:
        success, frame = cap.read()
        if not success:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        print(f"\nNo frame found in video: {video_path}")
        return "failed"

    data = {"keypoints": [], "scores": []}

    # executor.map preserves the input frame order in its returned results.
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(
            lambda frame: process_frame(frame, pose_model),
            frames,
        )
        for keypoints, scores in tqdm(
            results,
            total=len(frames),
            desc=video_path.name,
            leave=False,
        ):
            data["keypoints"].append(keypoints)
            data["scores"].append(scores)

    # Write to a temporary file first so an interrupted run does not leave a
    # corrupted .pkl that would be skipped on the next run.
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with temporary_path.open("wb") as file:
            pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return "processed"


def find_videos(src_dir, extensions):
    """Recursively find videos below a VTV19H batch directory."""
    normalized_extensions = {
        f".{extension.lower().lstrip('.')}" for extension in extensions
    }
    return sorted(
        path
        for path in src_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in normalized_extensions
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Recursively extract whole-body poses from a VTV19H batch."
    )
    parser.add_argument(
        "--src_dir",
        type=Path,
        required=True,
        help="VTV19H batch directory, for example data/vtv19h/batch_02",
    )
    parser.add_argument(
        "--tgt_dir",
        type=Path,
        required=True,
        help="Output pose directory; the input subdirectory structure is preserved",
    )
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda", "mps"])
    parser.add_argument(
        "--backend",
        default="onnxruntime",
        choices=["opencv", "onnxruntime", "openvino"],
    )
    parser.add_argument(
        "--openpose_skeleton",
        action="store_true",
        help="Use OpenPose keypoint format (do not enable for Uni-Sign)",
    )
    parser.add_argument(
        "--mode",
        default="lightweight",
        choices=["performance", "lightweight", "balanced"],
    )
    parser.add_argument("--video_extensions", nargs="+", default=["mp4"])
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    src_dir = args.src_dir.expanduser().resolve()
    tgt_dir = args.tgt_dir.expanduser().resolve()

    if not src_dir.is_dir():
        raise NotADirectoryError(f"Source directory does not exist: {src_dir}")
    if args.max_workers < 1:
        raise ValueError("--max_workers must be at least 1")

    tgt_dir.mkdir(parents=True, exist_ok=True)
    video_files = find_videos(src_dir, args.video_extensions)

    print(f"Source: {src_dir}")
    print(f"Target: {tgt_dir}")
    print(f"Found {len(video_files)} videos")

    if not video_files:
        return

    # Reuse RTMLib's mode definitions to select the same RTMW pose model as
    # Wholebody, but do not instantiate Wholebody/YOLOX.
    pose_config = Wholebody.MODE[args.mode]
    pose_model = RTMPose(
        onnx_model=pose_config["pose"],
        model_input_size=pose_config["pose_input_size"],
        to_openpose=args.openpose_skeleton,
        backend=args.backend,
        device=args.device,
    )

    counts = {"processed": 0, "skipped": 0, "failed": 0}
    for video_path in tqdm(video_files, desc="Processing videos"):
        status = process_video(
            video_path=video_path,
            src_dir=src_dir,
            tgt_dir=tgt_dir,
            pose_model=pose_model,
            max_workers=args.max_workers,
            overwrite=args.overwrite,
        )
        counts[status] += 1

    print(
        "Finished: "
        f"{counts['processed']} processed, "
        f"{counts['skipped']} skipped, "
        f"{counts['failed']} failed"
    )


if __name__ == "__main__":
    main()
