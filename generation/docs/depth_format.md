# Metric-depth format and frame alignment

Each released camera has an RGB video named `cam_XX_rgb.mp4` and a metric-depth
video named `cam_XX_depth.mkv`. The depth container is lossless FFV1 with
`gray16le` frames. Its uint16 samples are logarithmic codes, not a linear
metres-per-unit representation.

For a stored code `q`:

- `q = 0` is invalid and decodes to `NaN`;
- `q > 0` decodes as
  `depth_m = 0.1 * 50000 ** ((q - 1) / 65534)`;
- `q = 1` is `0.1 m` and is marked by
  `floor_or_lower_clipped_mask`;
- `q = 65535` is `5000 m` and is marked by
  `ceiling_or_upper_clipped_mask`.

The valid depth interval is therefore `[0.1, 5000]` metres. During generation,
finite non-negative source depths outside this interval were clipped before
quantization. Non-finite and negative source values were encoded as zero.
Both boundary codes are ambiguous after encoding: `q = 1` can represent an
exact `0.1 m` source value or lower clipping, and `q = 65535` can represent an
exact `5000 m` source value or upper clipping. The masks report the stored
boundary codes; neither mask proves that clipping occurred.

The encoded quantity is `FinalImageZDepth.R`, i.e. camera-forward
optical-axis depth (View-Z). In Unreal Engine 5.5's
`MovieRenderQueue_WorldDepth` material, R is `SceneDepth`, G is
`R / -dot(CameraDirectionVector, CameraVectorWS)` (camera-center ray range),
and B is absolute world-position Z. Raw-EXR regeneration therefore requires
OpenEXR 3.x and explicitly selects the named R component. Generic cv2/imageio
arrays are rejected because they do not retain enough channel-name provenance
to prove that they represent `FinalImageZDepth.R`.

## Python loader

From the repository root:

```bash
python -m pip install -r requirements-io.txt
python -m examples.load_scene /path/to/scene_000000 --camera 0 --frame 20
```

The equivalent library call is:

```python
from stereogenbench_io import SceneReader

reader = SceneReader("/path/to/scene_000000")
sample = reader.load_frame(camera_index=0, frame_index=20)

rgb_uint8 = sample.rgb
depth_m = sample.depth.meters
valid = sample.depth.valid_mask
lower_boundary = sample.depth.floor_or_lower_clipped_mask
upper_boundary = sample.depth.ceiling_or_upper_clipped_mask
pose = sample.pose
```

For depth-only work, pass `include_rgb=False`.

## Alignment rule

RGB, depth, and `trajectory.json` are aligned by frame index:

1. select a trajectory record by its integer `frame` field;
2. take that record's ordinal in the `frames` list;
3. decode the RGB and depth frames at the same zero-based ordinal.

Do not align RGB and depth using presentation timestamps or advertised
container frame rates. Some released depth containers advertise `30 fps` while
the RGB containers advertise `15 fps`; both contain the same 81 indexed scene
frames. `SceneReader` intentionally ignores timestamps.

## NPZ-to-FFV1 round-trip tool

The exact public conversion path is included in
`tools/depth_npz_ffv1_roundtrip.py`. Source NPZ files produced by the Unreal
pipeline store depth in centimetres, so their release conversion uses
`--meters-per-unit 0.01`:

```bash
python tools/depth_npz_ffv1_roundtrip.py source_depth.npz \
  --meters-per-unit 0.01 \
  --output-mkv compressed_depth.mkv \
  --report compressed_depth_report.json
```

The tool reopens the MKV, verifies the FFV1 uint16 frames against the expected
quantized codes, checks the decoded frame count, and records quantization-error
statistics for source values inside the representable interval.
