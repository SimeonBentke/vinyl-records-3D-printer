"""Step 3: turns an STL into the STL of the part that the resin printer would really produce.

For every layer the printer lights up a grid of pixels. Edge pixels are grey if anti-aliasing is on.
Light and resin blur the picture a little, and the resin hardens wherever the dose passes one half.
That moves edges by fractions of a pixel, rounds corners and swallows details finer than the blur.
"""

from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter

from record_common import Printer, StlWriter, align, cut, load_stl

SAMPLES = 5                  # test points per pixel and direction for grey edges
FINE = 1                     # grid points per pixel and direction for the printed outline
TILE = 64                    # size of merged flat areas in grid cells


def simulate_print(stl_path, out_path, printer=None, seed=0):
    """Writes the printed version of any flat part with its details on top. Returns the path."""
    printer = printer or Printer()
    d = align(load_stl(stl_path))
    bottom = d[..., 2].min()
    half = int(np.ceil(np.abs(d[..., :2]).max() / printer.pixel)) + 4     # pixels from the axis to the border
    samples = SAMPLES if printer.antialiasing else 1
    layers = sample_layers(d[..., :2] / printer.pixel + half, (d[..., 2] - bottom) / printer.layer, 2 * half, samples)
    if not layers.any():
        raise ValueError("The layers are thicker than the part.")

    # Neighbouring layers with the same outline are handled as one block. A level is the top of such a block:
    # exactly the layer counts that occur somewhere in the part.
    levels = [int(n) for n in np.flatnonzero(np.bincount(layers.ravel())) if n > 0]
    step = printer.pixel / FINE
    origin = -half * printer.pixel + step / 2
    noise = dose_noise(2 * half * FINE, printer, seed)
    dose = expose(layers, levels[0], samples, printer, noise)
    nothing = np.zeros_like(dose)
    wall_base = np.zeros((len(dose) - 1, len(dose) - 1), np.float32)      # where the next wall of a cell starts
    with StlWriter(out_path) as out:
        out.add(flat_faces(dose, nothing, origin, step, 0.0)[:, ::-1])    # underside
        out.add(edge_faces(dose, nothing, origin, step, 0.0, wall_base)[:, ::-1])
        for i, level in enumerate(levels):
            z = level * printer.layer
            above = nothing
            if i + 1 < len(levels):
                above = np.minimum(expose(layers, levels[i + 1], samples, printer, noise), dose)
            out.add(flat_faces(dose, above, origin, step, z))
            out.add(edge_faces(dose, above, origin, step, z, wall_base))
            dose = above
    return Path(out_path)


@njit(cache=True, parallel=True)
def sample_layers(xy, z, pixels, samples):
    """Number of hardened layers at every test point. xy is in pixels, z in layers above the bottom."""
    size = pixels * samples
    grid = np.zeros((size, size), np.uint16)
    bands = 32                                            # groups of rows that are filled in parallel
    height = size // bands + 1
    for band in prange(bands):
        first, last = band * height, min((band + 1) * height, size) - 1
        for k in range(len(xy)):
            # Test points lie at whole numbers
            y0, y1, y2 = (xy[k, 0, 1] * samples - 0.5, xy[k, 1, 1] * samples - 0.5, xy[k, 2, 1] * samples - 0.5)
            low, high = max(int(np.ceil(min(y0, y1, y2))), first), min(int(np.floor(max(y0, y1, y2))), last)
            if low > high:
                continue
            x0, x1, x2 = (xy[k, 0, 0] * samples - 0.5, xy[k, 1, 0] * samples - 0.5, xy[k, 2, 0] * samples - 0.5)
            for row in range(low, high + 1):
                hit, a, b, za, zb = cut(y0 - row, y1 - row, y2 - row, x0, x1, x2, z[k, 0], z[k, 1], z[k, 2])
                if not hit:
                    continue
                for col in range(max(int(np.ceil(a - 1e-6)), 0), min(int(np.floor(b + 1e-6)), size - 1) + 1):
                    # A layer exists if its middle lies inside the part
                    n = int(za + (col - a) / (b - a) * (zb - za) + 0.5 + 1e-6)
                    if n > grid[row, col]:
                        grid[row, col] = n
    return grid


@njit(cache=True, parallel=True)
def coverage(layers, level, samples):
    """Share of each pixel (0 to 1) that is solid in the given layer."""
    size = len(layers) // samples
    grey = np.empty((size, size), np.float32)
    for i in prange(size):
        for j in range(size):
            n = 0
            for a in range(samples):
                for b in range(samples):
                    n += layers[i * samples + a, j * samples + b] >= level
            grey[i, j] = n / samples**2
    return grey


def dose_noise(size, printer, seed):
    """Random dose error of every grid point, strong enough to shift a straight edge by edge_noise."""
    if not printer.edge_noise:
        return None
    noise = gaussian_filter(np.random.default_rng(seed).standard_normal((size, size), np.float32), 1.0)
    edge_width = np.sqrt(2 * np.pi * (printer.blur**2 + printer.pixel**2 / 12))
    noise *= np.float32(printer.edge_noise / edge_width / noise.std())
    noise[[0, -1]] = noise[:, [0, -1]] = 0
    return noise


def expose(layers, level, samples, printer, noise):
    """Light dose on the fine grid. 0.5 is the border between liquid and solid."""
    dose = np.repeat(np.repeat(coverage(layers, level, samples), FINE, 0), FINE, 1)
    if printer.blur:
        dose = gaussian_filter(dose, printer.blur / printer.pixel * FINE, truncate=3)
    return dose if noise is None else dose + noise


def _corners(mask):
    """Number of set corners of every grid cell."""
    m = mask.astype(np.uint8)
    return m[:-1, :-1] + m[1:, :-1] + m[:-1, 1:] + m[1:, 1:]


def flat_faces(dose, above, origin, step, z):
    """Horizontal faces of all cells that are completely solid in this layer and empty in the next one."""
    flat = (_corners(dose >= 0.5) == 4) & (_corners(above >= 0.5) == 0)
    return _merge(flat, TILE) * np.array([step, step, 1]) + np.array([origin, origin, z])


@njit(cache=True)
def _merge(flat, tile):
    """Two triangles for every block that is flat as a whole, otherwise for every run of cells in a row."""
    n, out = 0, np.empty((0, 3, 3))
    rows, cols = flat.shape
    for write in (False, True):                          # first count, then fill
        if write:
            out = np.empty((2 * n, 3, 3))
        n = 0
        for top in range(0, rows, tile):
            for left in range(0, cols, tile):
                bottom, right = min(top + tile, rows), min(left + tile, cols)
                block = flat[top:bottom, left:right]
                filled = block.sum()
                if filled == 0:
                    continue
                height = bottom - top if filled == block.size else 1
                for i in range(top, bottom, height):
                    j = left
                    while j < right:
                        if not flat[i, j]:
                            j += 1
                            continue
                        start = j
                        while j < right and flat[i, j]:
                            j += 1
                        if write:
                            for k, (x, y) in enumerate(((start, i), (j, i), (j, i + height),
                                                        (start, i), (j, i + height), (start, i + height))):
                                out[2 * n + k // 3, k % 3, 0] = x
                                out[2 * n + k // 3, k % 3, 1] = y
                                out[2 * n + k // 3, k % 3, 2] = 0.0
                        n += 1
    return out


def edge_faces(dose, above, origin, step, z, wall_base):
    """Faces of all cells crossed by an outline: horizontal pieces at height z and the walls below them."""
    solid, covered = _corners(dose >= 0.5), _corners(above >= 0.5)
    same = _corners(dose == above) == 4                  # next layer has the same outline: one taller wall later
    cells = np.argwhere((solid > 0) & (covered < 4) & ~((solid == 4) & (covered == 0)) & ~same)
    faces = _clip_cells(cells, dose - np.float32(0.5), above - np.float32(0.5), wall_base, z)
    wall_base[cells[:, 0], cells[:, 1]] = z
    return faces * np.array([step, step, 1]) + np.array([origin, origin, 0])


@njit(cache=True)
def _clip(poly, n, value, keep_positive):
    """Cuts a convex polygon where the linear function value (third and fourth column) changes sign."""
    out = np.empty((8, 4))
    m = 0
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        p_in, q_in = (p[value] >= 0) == keep_positive, (q[value] >= 0) == keep_positive
        if p_in:
            out[m] = p
            m += 1
        if p_in != q_in:
            t = p[value] / (p[value] - q[value])
            out[m] = p + t * (q - p)
            out[m, value] = 0.0
            m += 1
    return out, m


@njit(cache=True)
def _clip_cells(cells, dose, above, wall_base, z_high):
    out = np.empty((len(cells) * 10, 3, 3), np.float32)
    n = 0
    poly = np.empty((3, 4))
    for c in range(len(cells)):
        i, j = cells[c]
        z_low = wall_base[i, j]
        for half in range(2):
            corners = ((i, j), (i, j + 1), (i + 1, j + 1)) if half == 0 else ((i, j), (i + 1, j + 1), (i + 1, j))
            inside = 0
            for k in range(3):
                a, b = corners[k]
                poly[k, 0], poly[k, 1], poly[k, 2], poly[k, 3] = b, a, dose[a, b], above[a, b]
                inside += dose[a, b] >= 0
            if inside == 0:
                continue
            part, m = _clip(poly, 3, 2, True)
            if inside < 3 and z_high > z_low:             # wall along the outline
                for k in range(m):
                    p, q = part[k], part[(k + 1) % m]
                    # the new edge runs between the two points that were created by the cut
                    if p[2] == 0.0 and q[2] == 0.0 and (p[0] != q[0] or p[1] != q[1]):
                        out[n, 0] = np.array([p[0], p[1], z_low])
                        out[n, 1] = np.array([q[0], q[1], z_low])
                        out[n, 2] = np.array([q[0], q[1], z_high])
                        out[n + 1, 0] = np.array([p[0], p[1], z_low])
                        out[n + 1, 1] = np.array([q[0], q[1], z_high])
                        out[n + 1, 2] = np.array([p[0], p[1], z_high])
                        n += 2
                        break
            part, m = _clip(part, m, 3, False)
            for k in range(1, m - 1):
                for v, w in enumerate((0, k, k + 1)):
                    out[n, v] = np.array([part[w, 0], part[w, 1], z_high])
                n += 1
    return out[:n].copy()
