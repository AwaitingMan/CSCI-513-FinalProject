"""Ground imagery: real LINZ post-disaster aerial photo tiles (CC BY 4.0) cut or mosaicked to a map size.

Tile used by default: data/linz/BJ39_1000_3512.tiff, LINZ "Hawke's Bay Cyclone Gabrielle 0.1m Aerial Photos
(2023)", 4800 x 7200 px RGBA, 0.1 m/px, EPSG:2193 (NZTM2000), top-left corner E 1929280, N 5633520 (read from the
GeoTIFF tags). Attribution required in the report: "Contains LINZ data, CC BY 4.0".

World frame (swarm/interfaces.py): ENU metres, origin at the map's south-west corner. Ortho pixel (col, row) of
world (x, y): col = x / gsd, row = (height_m - y) / gsd.

Map sizes (docs/PLAN.md section 2): small = part of one tile (240 x 360 m window), medium = one tile (480 x 720 m),
large = 2 x 2 tiles (960 x 1440 m). Only one tile is on disk, so `large` uses a MIRRORED mosaic of that tile
(placeholder, recorded in meta.json) unless four tiles are passed in.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_TILE = REPO / "data" / "linz" / "BJ39_1000_3512.tiff"
# large map default: real 2x2 mosaic NW, NE, SW, SE. Adjacency verified from GeoTIFF tiepoints (NZTM2000):
# 3512 (1929280, 5633520), 3513 +480 m east, 3612 +720 m south, 3613 both. Same LINZ collection, CC BY 4.0.
LARGE_TILES = [REPO / "data" / "linz" / f"BJ39_1000_{t}.tiff" for t in ("3512", "3513", "3612", "3613")]
TILE_GSD_M = 0.1
TILE_PX = (4800, 7200)                       # (width, height) of one LINZ tile

# small: window of the default tile, chosen by eye on the overview: buildings, road, silt-covered farmland.
SMALL_WINDOW_PX = (1200, 2400, 3600, 6000)   # (col0, row0, col1, row1) in tile pixels
MAP_EXTENT_M = {"small": (240.0, 360.0), "medium": (480.0, 720.0), "large": (960.0, 1440.0)}

# Sun direction of the photo, ESTIMATED BY EYE from tree and building shadows in tile BJ39_1000_3512 (shadows fall
# west and slightly south, about one crown width long). Pasted objects get shadows in the same direction so they do
# not contradict the photo. Uncertain: roughly +-15 deg azimuth, +-10 deg elevation.
SUN_AZIMUTH_RAD = 0.14            # direction TO the sun, from East, counter-clockwise (about 8 deg north of east)
SUN_ELEVATION_RAD = 0.785         # about 45 deg


def map_extent(size: str) -> tuple[float, float]:
    """(width_m, height_m) of a map size, without loading any imagery."""
    return MAP_EXTENT_M[size]


@dataclass
class GroundImage:
    bgr: np.ndarray                  # (H, W, 3) uint8, C-contiguous, BGR for OpenCV
    gsd_m: float
    width_m: float
    height_m: float
    source: dict = field(default_factory=dict)

    @property
    def ortho_from_world(self) -> np.ndarray:
        g = self.gsd_m
        return np.array([[1.0 / g, 0.0, 0.0], [0.0, -1.0 / g, self.height_m / g], [0.0, 0.0, 1.0]])


def _read_tile(path: Path) -> np.ndarray:
    import tifffile
    a = tifffile.imread(str(path), key=0)
    if a.shape[:2] != (TILE_PX[1], TILE_PX[0]):
        raise ValueError(f"{path}: expected a {TILE_PX[0]}x{TILE_PX[1]} LINZ tile, got {a.shape}")
    return np.ascontiguousarray(a[..., 2::-1])       # RGBA -> BGR


def _tile_geo(path: Path) -> dict:
    import tifffile
    with tifffile.TiffFile(str(path)) as tf:
        tags = tf.pages[0].tags
        scale = tags.get("ModelPixelScaleTag")
        tie = tags.get("ModelTiepointTag")
        return {"pixel_scale": list(scale.value) if scale else None, "tiepoint": list(tie.value) if tie else None}


_CACHE: dict = {}


def load_ground(size: str, tiles: list[str] | None = None) -> GroundImage:
    """Load (and cache per process) the ground photo for a map size."""
    if not tiles and size == "large" and all(p.exists() for p in LARGE_TILES):
        tiles = [str(p) for p in LARGE_TILES]
    tiles = [str(t) for t in (tiles or [os.environ.get("SWARM_SIM_TILE", str(DEFAULT_TILE))])]
    key = (size, tuple(tiles))
    if key in _CACHE:
        return _CACHE[key]
    paths = [Path(t) for t in tiles]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"LINZ tile not found: {p}")
    src = {"license": "CC BY 4.0 (LINZ)", "attribution": "Contains LINZ data, CC BY 4.0",
           "collection": "hawkes-bay-cyclone-gabrielle_2023_0.1m", "tiles": tiles,
           "tile_geo": _tile_geo(paths[0]), "gsd_m": TILE_GSD_M}
    if size == "small":
        t = _read_tile(paths[0])
        c0, r0, c1, r1 = SMALL_WINDOW_PX
        img = np.ascontiguousarray(t[r0:r1, c0:c1])
        src["window_px"] = list(SMALL_WINDOW_PX)
        src["mosaic"] = "window of one tile"
    elif size == "medium":
        img = _read_tile(paths[0])
        src["mosaic"] = "one full tile"
    elif size == "large":
        if len(paths) >= 4:
            nw, ne, sw, se = (_read_tile(p) for p in paths[:4])
            src["mosaic"] = "2x2 tiles in order NW, NE, SW, SE as given"
        else:
            nw = _read_tile(paths[0])
            ne, sw, se = nw[:, ::-1], nw[::-1, :], nw[::-1, ::-1]
            src["mosaic"] = ("PLACEHOLDER: 2x2 MIRRORED copies of one tile (NE flipped left-right, SW flipped "
                             "up-down, SE both); replace with 4 adjacent LINZ tiles")
        img = np.ascontiguousarray(np.vstack([np.hstack([nw, ne]), np.hstack([sw, se])]))
    else:
        raise ValueError(f"unknown map size {size!r}")
    w_m, h_m = map_extent(size)
    assert abs(img.shape[1] * TILE_GSD_M - w_m) < 1e-6 and abs(img.shape[0] * TILE_GSD_M - h_m) < 1e-6
    g = GroundImage(bgr=img, gsd_m=TILE_GSD_M, width_m=w_m, height_m=h_m, source=src)
    _CACHE[key] = g
    return g
