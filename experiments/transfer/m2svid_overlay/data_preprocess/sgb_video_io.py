"""Video encoding shared by StereoGenBench training and evaluation preparation."""
import os
from pathlib import Path

import av
import numpy as np


def mp4_ok(path: Path) -> bool:
    """Check that a completed container has a video stream."""
    try:
        with av.open(str(path)) as container:
            return bool(container.streams.video)
    except (OSError, av.error.FFmpegError):
        return False


def write_mp4(frames: np.ndarray, path: Path, fps: int, is_mask: bool = False) -> None:
    """Atomically encode uint8 RGB (T,H,W,3) or mask (T,H,W) frames."""
    if is_mask and frames.ndim == 3:
        frames = np.repeat(frames[..., None], 3, axis=3)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f'Expected uint8 (T,H,W,3), got {frames.shape} {frames.dtype}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.tmp{os.getpid()}')
    try:
        with av.open(str(temporary), mode='w', format='mp4') as container:
            stream = container.add_stream('libx264', rate=fps)
            stream.width, stream.height = frames.shape[2], frames.shape[1]
            stream.pix_fmt = 'yuv420p'
            stream.options = {'crf': '0' if is_mask else '12'}
            for frame in frames:
                video_frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format='rgb24')
                for packet in stream.encode(video_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
