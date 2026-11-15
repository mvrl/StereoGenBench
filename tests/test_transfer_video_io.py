"""Exercise the actual temporary-file encoding path without model checkpoints."""
import importlib.util
from pathlib import Path

import av
import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'experiments/transfer/m2svid_overlay/data_preprocess/sgb_video_io.py'
SPEC = importlib.util.spec_from_file_location('sgb_video_io', SOURCE)
video_io = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(video_io)


@pytest.mark.parametrize('is_mask', [False, True])
def test_encode_roundtrip_and_atomic_replace(tmp_path, is_mask):
    shape = (4, 32, 48) if is_mask else (4, 32, 48, 3)
    frames = np.zeros(shape, dtype=np.uint8)
    frames[:, :, 24:] = 255
    path = tmp_path / 'clip.mp4'
    path.write_bytes(b'incomplete previous output')
    assert not video_io.mp4_ok(path)
    video_io.write_mp4(frames, path, fps=5, is_mask=is_mask)
    assert video_io.mp4_ok(path)
    with av.open(str(path)) as container:
        decoded = [frame.to_ndarray(format='rgb24') for frame in container.decode(video=0)]
    assert np.stack(decoded).shape == (4, 32, 48, 3)
    assert decoded[0][:, :20].mean() < 5
    assert decoded[0][:, 28:].mean() > 250
    assert not list(tmp_path.glob('*.tmp*'))


def test_invalid_input_keeps_existing_output(tmp_path):
    path = tmp_path / 'clip.mp4'
    path.write_bytes(b'original')
    with pytest.raises(ValueError, match='uint8'):
        video_io.write_mp4(np.zeros((2, 32, 48, 3)), path, fps=5)
    assert path.read_bytes() == b'original'
