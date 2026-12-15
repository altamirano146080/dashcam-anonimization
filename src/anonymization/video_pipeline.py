"""Run end-to-end detection + anonymization on video files and measure FPS/latency."""

import argparse
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional
import cv2
from ultralytics import YOLO

from src.anonymization.anonymizer import anonymize_frame
from src.anonymization.face_whitelist import FaceWhitelist


def _reencode_h264(video_path: str) -> None:
    """Re-encode an OpenCV MP4 to H.264 if ffmpeg is available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            ffmpeg_bin = None

    if ffmpeg_bin:
        h264_tmp = str(Path(video_path).with_suffix(".h264.mp4"))
        res = subprocess.run(
            [ffmpeg_bin, "-y", "-i", video_path, "-vcodec", "libx264", "-pix_fmt", "yuv420p", h264_tmp],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and Path(h264_tmp).exists():
            Path(h264_tmp).replace(video_path)


def process_video(
    weights: str,
    input_video: str,
    output_video: str,
    method: str = "gaussian",
    conf: float = 0.25,
    imgsz: int = 1280,
    whitelist_image: Optional[str] = None,
    debug_output_video: Optional[str] = None,
) -> str:
    """Process a video stream frame-by-frame and report latency and FPS."""
    model = YOLO(weights)
    whitelist = FaceWhitelist(whitelist_image) if whitelist_image else None
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_video}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = Path(output_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path = Path(debug_output) if debug_output else out_path.with_name(f"{out_path.stem}_boxes{out_path.suffix}")
    debug_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
    )
    debug_writer = cv2.VideoWriter(
        str(debug_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
    )
    debug_writer = None
    if debug_output_video:
        Path(debug_output_video).parent.mkdir(parents=True, exist_ok=True)
        debug_writer = cv2.VideoWriter(
            debug_output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
        )

    frame_times = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.perf_counter()
        results = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)
        boxes = []
        debug_frame = frame.copy() if debug_writer is not None else None
        for b in results[0].boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            cls_id = int(b.cls[0].item())
            score = float(b.conf[0].item())
            if whitelist is not None and cls_id == 0:
                crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if whitelist.is_whitelisted(crop):
                    continue
            boxes.append((x1, y1, x2, y2))
            if debug_frame is not None:
                color = (0, 255, 0) if cls_id == 0 else (0, 165, 255)
                label = f"{'face' if cls_id == 0 else 'plate'} {score:.2f}"
                cv2.rectangle(debug_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    debug_frame, label, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
                )
        anon = anonymize_frame(frame, boxes, method=method)
        frame_times.append(time.perf_counter() - t0)
        writer.write(anon)
        if debug_writer is not None and debug_frame is not None:
            debug_writer.write(debug_frame)

    cap.release()
    writer.release()
    if debug_writer is not None:
        debug_writer.release()

    _reencode_h264(output_video)
    if debug_output_video:
        _reencode_h264(debug_output_video)

    if frame_times:
        avg_ms = (sum(frame_times) / len(frame_times)) * 1000.0
        stats = f"Processed {len(frame_times)} frames | {avg_ms:.2f} ms/frame | {1000.0 / avg_ms:.1f} FPS"
        print(stats)
        return stats
    return "No frames processed."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Anonymize a video and benchmark speed.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", default="gaussian")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--debug-output", default=None)
    args = parser.parse_args()
    process_video(
        args.weights,
        args.input,
        args.output,
        args.method,
        args.conf,
        args.imgsz,
        debug_output_video=args.debug_output,
    )

