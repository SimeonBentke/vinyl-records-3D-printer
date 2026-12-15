"""Step 1: adapts a WAV so that it sounds as close to the original as possible after printing and playing.

The adapted WAV is the movement of the needle, not normal sound: it has weak highs and strong lows, because
the cartridge and the preamp of the player do the opposite. Full scale equals Record.amplitude.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from record_common import Player, Record, filter_spectrum, load_mono, riaa_playback, save_wav

RATE = 44100


@dataclass
class Optimizer:
    low_cut: float = 90.0        # Hz, lower tones need a lot of swing and are hardly heard
    high_cut: float = 3000.0     # Hz, finer details do not survive the print
    loudness: float = 5.0        # above 1 the quiet parts get louder and the peaks are held back more
    split: float = 600.0         # Hz, border between the two ranges that are limited separately
    max_slope: float = 1.2       # steepest direction of the groove, sideways per forwards
    min_bend: float = 0.04       # smallest radius of a bend in mm
    max_boost_db: float = 12.0   # limit of the correction
    correction_step: float = 0.5 # share of the measured error that each round corrects


def optimize_wav(wav_path, out_path, record=None, player=None, options=None, correction=None):
    """Writes the adapted WAV. correction is the result of measure_correction() or None."""
    record, player, options = record or Record(), player or Player(), options or Optimizer()
    x, _ = load_mono(wav_path, RATE)
    record.check(len(x) / RATE)

    def response(f):
        f = np.maximum(f, 1.0)
        band = 1 / np.sqrt((1 + (options.low_cut / f) ** 8) * (1 + (f / options.high_cut) ** 12))
        # The cartridge measures speed, so movement is the integral of the sound; the preamp is undone as well
        undo = 1 / (2j * np.pi * f * (riaa_playback(f) if player.preamp else 1))
        boost = 1.0 if correction is None else np.interp(f, *correction)
        return band * undo * boost

    move = filter_spectrum(x - x.mean(), RATE, response)
    move = limit_movement(move, record, options)
    return save_wav(out_path, move / record.amplitude, RATE)


def limit_movement(move, record, options):
    """Scales the movement to mm and turns down the moments that the needle or the printer cannot follow.

    Low and high tones are turned down separately, so that one sharp sound does not mute everything else.
    """
    speed = record.speed_at(np.arange(len(move)) / RATE)
    low = signal.sosfiltfilt(signal.butter(2, options.split, fs=RATE, output="sos"), move)
    parts = [low, move - low]
    loads = [_peaks(_load(p, speed, record, options), int(0.01 * RATE)) for p in parts]
    both = np.maximum(*loads)
    scale = options.loudness / max(np.percentile(both[both > 0.05 * both.max()], 90) if both.any() else 1, 1e-12)
    parts = [p * scale * _gain(load * scale) for p, load in zip(parts, loads)]
    move = sum(parts)
    move = move * _gain(_peaks(_load(move, speed, record, options), int(0.01 * RATE)))
    return np.clip(move, -record.amplitude, record.amplitude)


def _load(move, speed, record, options):
    """How hard the movement is to follow: 1 = exactly at the limit of swing, direction or bend."""
    velocity = np.gradient(move) * RATE
    load = np.maximum(np.abs(move) / record.amplitude, np.abs(velocity) / (speed * options.max_slope))
    if record.groove == "lateral":
        load = np.maximum(load, np.abs(np.gradient(velocity) * RATE) * options.min_bend / speed**2)
    return load


def _peaks(load, window):
    return -minimum_filter1d(-load, window)


def _gain(load):
    """Volume that keeps the load below 1. Looks ahead and changes smoothly, so that there are no clicks."""
    window = int(0.02 * RATE)
    return uniform_filter1d(minimum_filter1d(1 / np.maximum(load, 1), window), window)


# ---------------------------------------------------------------- comparison with the original

def align_to(reference, x, options):
    """Shifts x in time, sets its sign and volume so that it matches the reference as well as possible."""
    n = len(reference)
    a, b = _band(reference, options), _band(x, options)
    c = signal.correlate(b, a, mode="full", method="fft")
    shift = int(np.argmax(np.abs(c))) - (n - 1)

    def moved(y):
        return np.pad(y, (max(-shift, 0), n + max(shift, 0)))[max(shift, 0):][:n]
    b = moved(b)
    return moved(x) * (b @ a) / max(b @ b, 1e-12)


def _band(x, options):
    return signal.sosfiltfilt(signal.butter(4, [options.low_cut, options.high_cut], "band", fs=RATE, output="sos"), x)


def measure_correction(original_path, final, rate, options=None, previous=None):
    """Compares what came out of the player with the original and returns an improved frequency correction."""
    options = options or Optimizer()
    x, _ = load_mono(original_path, RATE)
    y = align_to(x, signal.resample_poly(final, RATE, rate), options)
    f, pxx = signal.welch(x, RATE, nperseg=4096)
    _, pyy = signal.welch(y, RATE, nperseg=4096)
    _, pxy = signal.csd(x, y, RATE, nperseg=4096)
    grid = np.geomspace(options.low_cut, options.high_cut, 24)
    chain, trust = np.empty(len(grid)), np.empty(len(grid))
    for i, g in enumerate(grid):                          # bands of about a third of an octave
        band = (f >= g / 1.15) & (f <= g * 1.15)
        cross = np.abs(pxy[band]).sum()
        chain[i] = cross / pxx[band].sum()                # strength of the original in the result, without noise
        trust[i] = np.abs(pxy[band].sum()) ** 2 / (pxx[band].sum() * pyy[band].sum())
    # Where only noise comes out, louder grooves would not help: leave those tones alone
    boost = np.median(chain) / np.maximum(chain, 1e-9)
    boost = boost ** (options.correction_step * np.clip(trust / 0.3, 0, 1))
    if previous is not None:
        boost = boost * np.interp(grid, *previous)
    limit = 10 ** (options.max_boost_db / 20)
    return grid, np.clip(boost / np.median(boost), 1 / limit, limit)


def compare(original_path, final, rate, options=None):
    """Scores from 0 (nothing in common) to 1 (identical).

    waveform: correlation of the samples within the printable band
    sound:    correlation of the loudness over time and pitch, closer to what the ear notices
    full_range: the same over everything from 50 Hz to 10 kHz
    """
    options = options or Optimizer()
    x, _ = load_mono(original_path, RATE)
    y = align_to(x, signal.resample_poly(final, RATE, rate), options)
    a, b = _band(x, options), _band(y, options)
    return dict(waveform=float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-20)),
                sound=_loudness_match(x, y, options.low_cut, options.high_cut),
                full_range=_loudness_match(x, y, 50, 10000))


def _loudness_match(x, y, low, high):
    edges = np.geomspace(low, high, 25)
    maps = []
    for s in (x, y):
        f, _, z = signal.stft(s, RATE, nperseg=2048)
        power = np.stack([(np.abs(z[(f >= a) & (f < b) | (np.abs(f - a) < 11)]) ** 2).sum(0)
                          for a, b in zip(edges, edges[1:])])
        level = 10 * np.log10(power + 1e-12)
        maps.append(np.maximum(level, level.max() - 45))  # quieter than this is inaudible next to the rest
    return float(np.corrcoef(maps[0].ravel(), maps[1].ravel())[0, 1])
