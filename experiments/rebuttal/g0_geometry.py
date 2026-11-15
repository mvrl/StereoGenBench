"""Strict G0 left-to-right geometry helpers.

The released benchmark uses positive, source-view disparity in source-pixel
units:

    x_target = x_source - disparity_px

Depth-invalid pixels are represented by disparity zero and must not be treated
as identity correspondences.  These helpers are intentionally kept outside
the third-party repositories so the benchmark policy is explicit, hashable,
and does not modify the checked-out method sources.
"""

from __future__ import annotations

import numpy as np


GEOMETRY_SCHEMA_VERSION = "stereogenbench-g0-geometry-v1"
LEFT_TO_RIGHT_EQUATION = "x_target = x_source - disparity_px"


def _validate_numpy_inputs(
    image: np.ndarray, disparity_px: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    image_array = np.asarray(image)
    disparity = np.asarray(disparity_px, dtype=np.float64)
    if image_array.ndim != 3:
        raise ValueError(f"image must be HxWxC, got {image_array.shape}")
    if disparity.shape != image_array.shape[:2]:
        raise ValueError(
            "disparity shape must equal image HxW, got "
            f"{disparity.shape} versus {image_array.shape[:2]}"
        )
    if not np.all(np.isfinite(disparity)):
        raise ValueError("disparity must be finite")
    if np.any(disparity < 0):
        raise ValueError("disparity must be non-negative")
    return image_array, disparity


def _strict_non_occlusion_mask(
    shifted_x: np.ndarray, valid_source: np.ndarray
) -> np.ndarray:
    """Preserve ZeroStereo's collision rule while excluding invalid sources."""

    height, width = shifted_x.shape
    mask_up = valid_source.copy()
    mask_down = valid_source.copy()
    shifted_up = np.ceil(shifted_x)
    shifted_down = np.floor(shifted_x)

    for column in range(width - 2):
        active = valid_source[:, column]
        if not np.any(active):
            mask_up[:, column] = False
            mask_down[:, column] = False
            continue
        location = shifted_x[:, column : column + 1]
        location_up = np.ceil(location)
        location_down = np.floor(location)
        future_valid = valid_source[:, column + 2 :]

        no_down_collision = (
            (
                (shifted_down[:, column + 2 :] != location_down)
                & (shifted_up[:, column + 2 :] != location_down)
            )
            | ~future_valid
        ).all(axis=-1)
        no_up_collision = (
            (
                (shifted_down[:, column + 2 :] != location_up)
                & (shifted_up[:, column + 2 :] != location_up)
            )
            | ~future_valid
        ).all(axis=-1)
        mask_down[:, column] &= no_down_collision
        mask_up[:, column] &= no_up_collision

    return mask_up | mask_down


def strict_zerostereo_warp_image(
    image: np.ndarray, disparity_px: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-warp a left image without letting invalid depth become identity.

    This follows ZeroStereo's two-plane fractional splat and collision order,
    but fixes the source implementation's invalid-coordinate clipping bug.
    Disparity zero is the only benchmark invalid sentinel.
    """

    image_array, disparity = _validate_numpy_inputs(image, disparity_px)
    height, width, _ = image_array.shape
    source_x, _ = np.meshgrid(np.arange(width), np.arange(height))
    shifted_x = source_x - disparity
    valid_source = (
        (disparity > 0)
        & (shifted_x >= 0)
        & (shifted_x <= width - 1)
    )
    mask_nocc = _strict_non_occlusion_mask(shifted_x, valid_source)

    unset_weight = 10000.0
    weights = np.full((2, height, width), unset_weight, dtype=np.float64)
    warped_planes = np.zeros(
        (2, height, width, image_array.shape[2]), dtype=image_array.dtype
    )
    rows = np.arange(height)

    for column in range(width - 1, -1, -1):
        source_is_valid = mask_nocc[:, column]
        if not np.any(source_is_valid):
            continue
        location = shifted_x[:, column]
        location_up = np.clip(np.ceil(location).astype(np.int64), 0, width - 1)
        location_down = np.clip(np.floor(location).astype(np.int64), 0, width - 1)
        weight_up = location_up - location
        weight_down = 1.0 - weight_up

        update_up = source_is_valid.copy()
        update_up[source_is_valid] &= (
            weights[0, rows[source_is_valid], location_up[source_is_valid]]
            > weight_up[source_is_valid]
        )
        weights[0, rows[update_up], location_up[update_up]] = weight_up[update_up]
        warped_planes[0, rows[update_up], location_up[update_up]] = image_array[
            rows[update_up], column
        ]

        update_down = source_is_valid.copy()
        update_down[source_is_valid] &= (
            weights[1, rows[source_is_valid], location_down[source_is_valid]]
            > weight_down[source_is_valid]
        )
        weights[1, rows[update_down], location_down[update_down]] = weight_down[
            update_down
        ]
        warped_planes[1, rows[update_down], location_down[update_down]] = image_array[
            rows[update_down], column
        ]

    mask_inpaint = np.all(weights == unset_weight, axis=0)
    normalized = weights / (weights.sum(axis=0, keepdims=True) + 1e-7)
    normalized = normalized[..., None]
    warped = (
        warped_planes[0].astype(np.float64) * normalized[1]
        + warped_planes[1].astype(np.float64) * normalized[0]
    )
    warped[mask_inpaint] = 0
    return warped.astype(image_array.dtype, copy=False), mask_nocc, mask_inpaint


def strict_genstereo_convert_left_to_right_torch(
    left_embed,
    disparity,
    left_image,
    random_ratio=None,
):
    """GenStereo-compatible forward warp with disparity-zero invalid handling."""

    if random_ratio is not None:
        raise ValueError("random_ratio is forbidden by the frozen G0 contract")

    import torch

    if left_embed.ndim != 3 or left_image.ndim != 3:
        raise ValueError("left_embed and left_image must be CxHxW tensors")
    if disparity.ndim != 3 or disparity.shape[0] != 1:
        raise ValueError("disparity must be a 1xHxW tensor")
    height, width = left_embed.shape[-2:]
    if left_image.shape[-2:] != (height, width):
        raise ValueError("left image and embedding shapes differ")
    if disparity.shape[-2:] != (height, width):
        raise ValueError("disparity and embedding shapes differ")
    if not bool(torch.isfinite(disparity).all()):
        raise ValueError("disparity must be finite")
    if bool((disparity < 0).any()):
        raise ValueError("disparity must be non-negative")

    right_embed = torch.zeros_like(left_embed)
    converted_right_image = -torch.ones_like(left_image)
    invalid_target = torch.ones(
        (height, width), dtype=torch.uint8, device=left_embed.device
    )
    disparity_rounded = torch.round(disparity).squeeze(0).long()
    disparity_valid = disparity.squeeze(0) > 0
    rows = torch.arange(height, device=left_embed.device)

    for source_x in range(width):
        target_x = source_x - disparity_rounded[:, source_x]
        valid_rows = (
            disparity_valid[:, source_x]
            & (target_x >= 0)
            & (target_x < width)
        )
        valid_target_x = target_x[valid_rows]
        valid_y = rows[valid_rows]
        right_embed[:, valid_y, valid_target_x] = left_embed[
            :, valid_y, source_x
        ]
        converted_right_image[:, valid_y, valid_target_x] = left_image[
            :, valid_y, source_x
        ]
        invalid_target[valid_y, valid_target_x] = 0

    return right_embed, invalid_target, converted_right_image, disparity
