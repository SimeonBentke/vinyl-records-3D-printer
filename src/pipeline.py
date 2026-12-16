"""Runs the four steps one after another and improves the frequency correction in several rounds."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Audio, Markdown, display
from scipy import signal

from print_sim import simulate_print
from record_common import Player, Printer, Record, load_mono
from stl_to_wav import Playback, stl_to_wav
from wav_optimize import Optimizer, align_to, compare, measure_correction, optimize_wav
from wav_to_stl import wav_to_stl


def groove_shape(groove, shape="slot", wall_angle=70):
    """Cross-section of the groove as settings for Record.

    "slot": upright walls, the needle rides on the two upper edges.
    "V":    sloped walls that almost meet at the bottom. A wider bottom would let the needle slide from side to side.
    An up and down groove always has the same open V with a small floor, because the needle must reach the floor.
    """
    if groove == "vertical":
        return dict(slot_width=0.06, wall_angle_deg=45)
    if shape == "slot":
        return dict(slot_width=0.13, wall_angle_deg=90)
    if shape != "V":
        raise ValueError('SHAPE must be "slot" or "V".')
    if not 30 <= wall_angle <= 75:                         # steeper would get too narrow for the printer
        raise ValueError("WALL_ANGLE must be between 30 and 75 degrees.")
    return dict(slot_width=0.012, wall_angle_deg=wall_angle)


@dataclass
class Round:
    adapted_wav: Path
    record_stl: Path
    printed_stl: Path
    played: Playback
    score: dict
    correction: tuple            # frequencies and factors that this round used, None in the first round

    @property
    def total(self):
        return (self.score["waveform"] + self.score["sound"]) / 2


def run_chain(wav, folder, record, printer, player, options, rounds=3):
    """Runs all steps several times. Keeps the WAVs of every round and the two STLs of the best one.

    Returns all rounds and the best of them.
    """
    record.check(load_seconds(wav), printer)
    results, correction, best = [], None, None
    for number in range(1, rounds + 1):
        here = Path(folder) / f"round_{number}"
        adapted = optimize_wav(wav, here / "1_adapted.wav", record, player, options, correction)
        stl = wav_to_stl(adapted, here / "2_record.stl", record, printer)
        printed = simulate_print(stl, here / "3_printed.stl", printer)
        played = stl_to_wav(printed, here / "4_played.wav", player, record.groove)
        result = Round(adapted, stl, printed, played, compare(wav, played.mono, played.rate, options), correction)
        results.append(result)
        print(f"Round {number}: " + ", ".join(f"{k} {v:.2f}" for k, v in result.score.items()))
        worse = result if best and result.total <= best.total else best
        if worse:                                         # these files are large
            worse.record_stl.unlink()
            worse.printed_stl.unlink()
        if worse is not result:
            best = result
        correction = measure_correction(wav, played.mono, played.rate, options, correction)
    return results, best


def load_seconds(wav):
    x, rate = load_mono(wav)
    return len(x) / rate


# ---------------------------------------------------------------- display

def listen(title, sound, rate=None):
    """Audio player for a file or an array. Uses a small copy to keep the notebook small."""
    x, rate = load_mono(sound) if rate is None else (sound, rate)
    display(Markdown(f"**{title}**"), Audio(signal.resample_poly(x, 16000, rate, axis=0).T, rate=16000))


def show_sounds(sounds, high=6000):
    """Waveform and spectrogram of several sounds. sounds: {title: (samples, rate)}"""
    fig, axes = plt.subplots(len(sounds), 2, figsize=(14, 2.4 * len(sounds)), squeeze=False,
                             constrained_layout=True, width_ratios=(1, 1.3))
    for (a, b), (title, (x, rate)) in zip(axes, sounds.items()):
        x = x / max(np.abs(x).max(), 1e-12)
        a.plot(np.arange(len(x)) / rate, x, linewidth=0.3)
        a.set(title=title, ylabel="level", ylim=(-1, 1))
        f, t, z = signal.stft(x, rate, nperseg=2048)
        level = 20 * np.log10(np.abs(z[f <= high]) + 1e-9)
        b.pcolormesh(t, f[f <= high], level, vmin=level.max() - 60, vmax=level.max(), rasterized=True)
        b.set(title=title, ylabel="Hz")
    for a in axes[-1]:
        a.set_xlabel("seconds")
    plt.show()


def show_correction(rounds):
    """Frequency correction that each round used."""
    fig, a = plt.subplots(figsize=(8, 3), constrained_layout=True)
    for i, r in enumerate(rounds, 1):
        if r.correction is not None:
            a.semilogx(r.correction[0], 20 * np.log10(r.correction[1]), label=f"round {i}")
    a.axhline(0, color="gray", linewidth=0.5)
    a.set(title="Correction of the adapted WAV", xlabel="Hz", ylabel="dB")
    if a.lines[:-1]:
        a.legend()
    plt.show()


def show_surfaces(perfect, printed, degrees=4, turns=3):
    """Close-up of the same spot on the perfect and on the printed record."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharex=True, sharey=True, constrained_layout=True)
    middle = printed.path_radius[len(printed.path_radius) // 2]
    pitch = np.median(printed.path_radius[:-1440] - printed.path_radius[1440:])
    low, high = int((middle - turns * pitch / 2) / 0.01), int((middle + turns * pitch / 2) / 0.01)
    parts = [played.surface[: int(degrees * 4), low:high] * 1000 for played in (perfect, printed)]
    deepest = min(part[np.isfinite(part)].min() for part in parts)
    for a, part, title in zip(axes, parts, ("Perfect STL", "Simulated print")):
        picture = a.imshow(np.maximum(part, deepest).T, aspect="auto", origin="lower", vmin=deepest, vmax=0,
                           extent=(0, degrees, low * 0.01, high * 0.01), cmap="viridis")
        a.set(title=title, xlabel="angle (degrees)", ylabel="radius (mm)")
    fig.colorbar(picture, ax=axes, label="height (µm)")
    plt.show()


def matched(original_wav, played, options):
    """Original and played sound, shifted and scaled to match each other."""
    x, rate = load_mono(original_wav, 44100)
    return x, align_to(x, signal.resample_poly(played.mono, 44100, played.rate), options), rate
