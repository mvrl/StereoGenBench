"""Trusted spawn point definitions for AssetsvilleTown."""

from typing import Tuple


Coordinate3D = Tuple[float, float, float]


ASSETSVILLE_EXISTING_TRUSTED_SPAWN_LOCATIONS_CM: Tuple[Coordinate3D, ...] = (
    (-123.93465, 1439.3735, 0.000006),
    (2214.836853, 3280.922108, 0.000004),
    (2494.088613, 6683.499862, -0.000003),
    (4371.064146, 2578.844997, 1.000003),
    (12857.892753, 2378.096728, 3.502268),
)


# These coordinates were transcribed from the user-provided screenshot in XYZ
# order and should be kept in that priority order for first-run scheduling.
ASSETSVILLE_USER_PRIORITY_TRUSTED_SPAWN_LOCATIONS_CM: Tuple[Coordinate3D, ...] = (
    (19054.85, -1468.6, -0.00002),
    (9298.0, -2952.5, -0.00013),
    (7473.48, -2967.3, -0.00024),
    (5929.52, -1931.5, -0.00005),
    (3320.866, 79.909, -0.00006),
    (-935.92, 389.045, -0.00007),
    (-660.26, -2383.4, -0.00008),
    (-2389.2, 1542.53, 100.9999),
    (-12594.0, -3044.0, 0.00001),
    (-13896.0, 2112.5, 0.0),
    (-6484.6, 2013.68, 0.0),
    (-3986.93, 456.57, 0.0),
)


ASSETSVILLE_ALL_TRUSTED_SPAWN_LOCATIONS_CM: Tuple[Coordinate3D, ...] = (
    *ASSETSVILLE_EXISTING_TRUSTED_SPAWN_LOCATIONS_CM,
    *ASSETSVILLE_USER_PRIORITY_TRUSTED_SPAWN_LOCATIONS_CM,
)
