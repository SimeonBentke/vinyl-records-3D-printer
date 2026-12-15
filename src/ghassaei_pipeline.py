"""Runs a record made with ghassaei_record.py through the print simulation and the record player.

These grooves have sloped walls in every layer, so the printed STL gets many times larger than those of the other
pipeline. Therefore it is printed and read in pieces here. The calculation is the same as in print_sim.py and
stl_to_wav.py.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from ghassaei_record import OriginalRecord, _Sketch, prepare_audio, text_to_stl, wav_to_text
from print_sim import SAMPLES, dose_noise, edge_faces, expose, flat_faces, sample_layers
from record_common import (STL_TYPE, Player, Printer, StlWriter, align, filter_spectrum, load_mono, load_stl,
                           riaa_playback, save_wav)
from stl_to_wav import COLUMN, MAP_ANGLES, RATE, Playback, follow_groove, height_map, move_needle, unroll
from wav_optimize import compare

PIECE = 3_000_000            # triangles that are read at once
SILENCE = 2.0                # seconds that she adds at the end
TILE = 512                   # pixels, size of the squares that are printed one after another

RIM = 0.15                   # inches from the edge to the first groove, as in the original
INNERMOST = 30.0             # mm, same limit as in the other pipeline


def her_record(diameter=299.72, rpm=33.3, amplitude=0.384, depth=0.48):
    """Translates the settings of record_pipeline.ipynb (mm) into the variables of her sketch.

    depth is the depth of the silent groove, as in the other pipeline. Her own variable counts from the surface
    to the top of the loudest wave instead. The default values are exactly hers.
    """
    if not amplitude < depth:
        raise ValueError(f"The groove must be deeper than its amplitude, so use more than {amplitude:g} mm.")
    values = OriginalRecord()
    step = values.microns_per_layer / 1000
    if depth + amplitude >= values.record_height * 25.4:
        raise ValueError(f"The groove would be up to {depth + amplitude:g} mm deep, but her record is only "
                         f"{values.record_height * 25.4:g} mm thick.")
    inches = round(diameter / 25.4, 6)
    return OriginalRecord(diameter=inches, outer_rad=inches / 2 - RIM, rpm=rpm,
                          amplitude=round(amplitude / step, 6), depth=round((depth - amplitude) / step, 6))


def max_seconds(record):
    """Longest audio that fits. The last two turns are her end of the record."""
    sketch = _Sketch(record)                              # measured over one turn, because her numbers are rounded
    incr = (sketch.groove_width + 2 * sketch.slope) / sketch.theta_iter
    radii = np.subtract.accumulate(np.r_[sketch.outer_rad, np.full(len(sketch.theta), incr)], dtype=np.float32)
    pitch = float(radii[0] - radii[-1]) * 25.4
    return max((record.outer_rad * 25.4 - INNERMOST) / pitch - 2, 0) * 60 / record.rpm - SILENCE


@dataclass
class Result:
    prepared_wav: Path
    text: Path
    record_stl: Path
    printed_stl: Path            # None if it was not kept
    detail_stl: Path             # small piece of the printed record
    clipped: float
    printed_size: int            # bytes
    perfect: Playback            # the STL itself on the player
    played: Playback             # the printed record on the player
    speed: float                 # 1.001 = plays 0.1 % too fast


def run_original(wav, folder, record, printer, player, amplify_db=3.0, keep_print=False):
    """All steps of the original method, then print and player."""
    if record.diameter * 25.4 > printer.max_diameter + 1e-3:
        raise ValueError(f"A {record.diameter * 25.4:g} mm record does not fit the printer "
                         f"(at most {printer.max_diameter:g} mm).")
    if load_seconds(wav) > max_seconds(record):
        raise ValueError(f"{load_seconds(wav):.0f} s of audio do not fit. This record holds "
                         f"{max(max_seconds(record), 0):.0f} s.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    prepared, clipped = prepare_audio(wav, folder / "1_prepared.wav", amplify_db, SILENCE)
    text = wav_to_text(prepared, folder / "1_prepared.txt")
    stl = text_to_stl(text, folder / "2_record.stl", record)
    print(f"Record ready: {stl.stat().st_size / 1e6:.0f} MB")
    perfect = play(stl, folder / "2_record_played.wav", player)
    with tempfile.TemporaryDirectory() as temp:                # outside the project, the file can have many GB
        target = folder / "3_printed.stl" if keep_print else Path(temp) / "3_printed.stl"
        print_in_tiles(stl, target, printer)
        size = target.stat().st_size
        print(f"Print simulated: {size / 1e9:.1f} GB")
        detail = cut_out(target, folder / "3_printed_detail.stl", perfect.path_radius[len(perfect.path_radius) // 2])
        played = play(target, folder / "4_played.wav", player)
    return Result(prepared, text, stl, target if keep_print else None, detail, clipped, size, perfect, played,
                  speed_error(record, player))


def load_seconds(wav):
    x, rate = load_mono(wav)
    return len(x) / rate


def speed_error(record, player):
    """The sketch counts with 33.3 instead of 33 1/3 turns per minute and rounds the number of steps per turn."""
    steps = len(_Sketch(record).theta)
    return steps * record.rate_divisor / record.sampling_rate * player.rpm / 60


def right_speed(result, playback):
    """Sound at the original speed. Only needed to compare it with the original, the ear does not notice."""
    x = playback.mono
    return np.interp(np.arange(int(len(x) * result.speed)) / result.speed, np.arange(len(x)), x)


def score(wav, result, playback):
    return compare(wav, right_speed(result, playback), playback.rate)


# ---------------------------------------------------------------- printer for very large files

def print_in_tiles(stl_path, out_path, printer, seed=0):
    """Same as simulate_print, but one square of the record after another. That needs far less memory."""
    d = align(load_stl(stl_path))
    xy = d[..., :2] / printer.pixel
    z = (d[..., 2] - d[..., 2].min()) / printer.layer
    del d
    half = int(np.ceil(np.abs(xy).max())) + 4
    xy += half
    low, high = xy.min(1), xy.max(1)
    samples = SAMPLES if printer.antialiasing else 1
    noise = dose_noise(2 * half, printer, seed)
    if noise is None:
        noise = np.zeros((2 * half, 2 * half), np.float32)
    origin = (0.5 - half) * printer.pixel
    margin = int(np.ceil(3 * printer.blur / printer.pixel)) + 1          # neighbours whose light reaches the tile
    with StlWriter(out_path) as out:
        for top in range(0, 2 * half - 1, TILE):
            for left in range(0, 2 * half - 1, TILE):
                start = np.array([left, top]) - margin                   # x, y
                size = TILE + 1 + 2 * margin
                near = ((high > start) & (low < start + size)).all(1)
                if not near.any():
                    continue
                layers = sample_layers(xy[near] - start, z[near], size, samples)
                inner = slice(margin, margin + TILE + 1)
                grain = noise[top:top + TILE + 1, left:left + TILE + 1]
                _print_tile(out, layers, samples, printer, inner, grain,
                            lambda faces: faces + np.array([left * printer.pixel, top * printer.pixel, 0]), origin)
    return Path(out_path)


def _print_tile(out, layers, samples, printer, inner, grain, shift, origin):
    levels = [int(n) for n in np.flatnonzero(np.bincount(layers.ravel())) if n > 0]
    if not levels:
        return
    rows, cols = grain.shape

    def light(level):
        return (expose(layers, level, samples, printer, None)[inner, inner][:rows, :cols] + grain).astype(np.float32)
    step = printer.pixel
    dose = light(levels[0])
    nothing = np.zeros_like(dose)
    wall_base = np.zeros((rows - 1, cols - 1), np.float32)
    out.add(shift(flat_faces(dose, nothing, origin, step, 0.0))[:, ::-1])
    out.add(shift(edge_faces(dose, nothing, origin, step, 0.0, wall_base))[:, ::-1])
    for i, level in enumerate(levels):
        above = np.minimum(light(levels[i + 1]), dose) if i + 1 < len(levels) else nothing
        out.add(shift(flat_faces(dose, above, origin, step, level * printer.layer)))
        out.add(shift(edge_faces(dose, above, origin, step, level * printer.layer, wall_base)))
        dose = above


# ---------------------------------------------------------------- player for very large files

def _pieces(path):
    """Corners of the triangles, piece by piece."""
    count = (Path(path).stat().st_size - 84) // STL_TYPE.itemsize
    with open(path, "rb") as f:
        f.seek(84)
        for start in range(0, count, PIECE):
            yield np.fromfile(f, STL_TYPE, count=min(PIECE, count - start))["v"]


def play(stl_path, wav_path, player=None, rate=44100):
    """Same as stl_to_wav for an up and down groove, for files of any size that lie flat with the grooves up."""
    player = player or Player(rpm=100 / 3)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for v in _pieces(stl_path):
        low, high = np.minimum(low, v.min((0, 1))), np.maximum(high, v.max((0, 1)))
    origin = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2]])

    def flat_pieces():                                    # upright walls and the underside never touch the needle
        for v in _pieces(stl_path):
            xy = v[..., :2].astype(float)
            a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
            keep = (np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-12) & (v[..., 2].max(1) > low[2])
            if keep.any():
                yield v[keep].astype(float) - origin

    columns = int(np.hypot(*(high - low)[:2] / 2) / 0.01) + 10
    surface = np.full((MAP_ANGLES, columns), -np.inf, np.float32)
    for d in flat_pieces():
        part = height_map(d)[:, :columns]
        np.maximum(surface[:, :part.shape[1]], part, out=surface[:, :part.shape[1]])
    surface = surface[:, : np.flatnonzero(np.isfinite(surface).any(0))[-1] + 1]
    angle, radius = follow_groove(surface)

    steps = int(round(RATE * 60 / player.rpm))
    margin = int(0.05 * RATE)
    first = int(np.ceil(angle[0] / (2 * np.pi) * steps)) + margin
    index = np.arange(first, int(angle[-1] / (2 * np.pi) * steps) - margin)
    track = np.interp(index * 2 * np.pi / steps, angle, radius)
    pitch = np.median(radius[:-MAP_ANGLES] - radius[MAP_ANGLES:])
    half = int(round((player.shank_radius + max(0.5 * pitch, 0.2)) / COLUMN))
    ground = None
    for d in flat_pieces():
        part = unroll(d, track, first, steps, half)
        ground = part if ground is None else _join(ground, part)

    needle, speed, contact = move_needle(
        ground, track * 2 * np.pi / steps, 1 / RATE, player.tip_radius, np.radians(player.cone_angle_deg / 2),
        player.shank_radius, player.tip_mass_mg * 1e-6, player.tonearm_mass_g * 1e-3, 1e3 / player.compliance_um_per_mn,
        player.tip_damping, player.tonearm_damping, player.needle_weight_g * 9.81e-3)
    channels = np.stack([speed[:, 0] + speed[:, 1], speed[:, 0] - speed[:, 1]], 1) / np.sqrt(2)
    fade = np.clip(np.minimum(np.arange(len(channels)), np.arange(len(channels))[::-1]) / margin - 0.5, 0, 1)
    channels = channels * fade[:, None]
    if player.preamp:
        channels = np.stack([filter_spectrum(c, RATE, riaa_playback) for c in channels.T], 1)
    stereo = signal.resample_poly(channels, rate, RATE, axis=0)
    mono = stereo @ [0.5, -0.5]
    wav_path = Path(wav_path)
    save_wav(wav_path, stereo, rate, 0.9)
    save_wav(wav_path.with_stem(wav_path.stem + "_mono"), mono, rate, 0.9)
    return Playback(wav_path, stereo, mono, rate, contact, needle, angle, radius, surface)


def _join(a, b):
    """Combines two strips: the higher surface counts, equally high cells are merged."""
    (top, left, right), (top_b, left_b, right_b) = a, b
    with np.errstate(invalid="ignore"):
        higher = top_b > top + 1e-5
        same = ~higher & (top_b > top - 1e-5)
    left[same], right[same] = np.minimum(left[same], left_b[same]), np.maximum(right[same], right_b[same])
    for mine, other in ((top, top_b), (left, left_b), (right, right_b)):
        mine[higher] = other[higher]
    return top, left, right


# ---------------------------------------------------------------- display

def cut_out(stl_path, out_path, radius, size=4.0):
    """Saves a square piece of the printed record around the given radius, small enough for the 3D view."""
    with StlWriter(out_path) as out:
        for v in _pieces(stl_path):                       # the simulated print has its axis at the origin
            x, y = v[..., 0], v[..., 1]
            keep = (np.abs(x - radius) < size / 2).any(1) & (np.abs(y) < size / 2).any(1)
            keep &= v[..., 2].max(1) > 0                  # without the underside
            if keep.any():
                out.add(v[keep])
    return Path(out_path)


def show_grooves(result, degrees=4, turns=3):
    """Height of the same spot before and after the print, and a cut across the grooves."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
    middle = result.played.path_radius[len(result.played.path_radius) // 2]
    pitch = np.median(result.played.path_radius[:-MAP_ANGLES] - result.played.path_radius[MAP_ANGLES:])
    low, high = (int((middle + side * turns * pitch / 2) * 100) for side in (-1, 1))
    deepest = 1000 * min(p.surface[: degrees * 4, low:high].min() for p in (result.perfect, result.played))
    for a, playback, title in zip(axes, (result.perfect, result.played), ("Original STL", "Simulated print")):
        part = playback.surface[: degrees * 4, low:high] * 1000
        picture = a.imshow(part.T, aspect="auto", origin="lower", extent=(0, degrees, low / 100, high / 100),
                           vmin=deepest, vmax=0, cmap="viridis")
        a.set(title=title, xlabel="angle (degrees)", ylabel="radius (mm)")
        axes[2].plot(np.arange(low, high) / 100, part[0], label=title)
    fig.colorbar(picture, ax=axes[:2], label="height (µm)")
    axes[2].set(title="Cut across the grooves", xlabel="radius (mm)", ylabel="height (µm)")
    axes[2].legend()
    plt.show()
