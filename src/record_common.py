"""Shared basics: settings, STL files, audio files and mesh helpers. All lengths are in millimetres."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit
from scipy import signal
from scipy.io import wavfile

STL_TYPE = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("extra", "<u2")])


# ---------------------------------------------------------------- settings

@dataclass
class Printer:
    """Formlabs resin printer. The last two values are assumptions, nobody publishes them."""
    pixel: float = 0.05              # XY pixel size
    layer: float = 0.025             # layer height
    max_diameter: float = 125.0      # short side of the build area (Form 4: 200 x 125 mm)
    antialiasing: bool = True        # grey edge pixels, gives finer positions than one pixel
    blur: float = 0.03               # spread of light and cured resin (standard deviation)
    edge_noise: float = 0.002        # random error of printed edges (standard deviation)


@dataclass
class Player:
    """Medion MD 82821. Speed and needle weight come from its manual, the rest are typical values."""
    rpm: float = 45.0
    needle_weight_g: float = 3.0         # manual: 2.5 to 4 g
    tip_radius: float = 0.018
    cone_angle_deg: float = 55.0         # full opening angle of the needle
    shank_radius: float = 0.15           # the needle touches nothing further out than this
    tip_mass_mg: float = 0.5
    compliance_um_per_mn: float = 15.0   # softness of the needle suspension
    tonearm_mass_g: float = 15.0
    tip_damping: float = 0.04            # Ns/m, rubber of the needle suspension
    tonearm_damping: float = 0.2         # Ns/m
    preamp: bool = True                  # built-in phono preamp with RIAA curve


@dataclass
class Record:
    """Shape of the record and its groove."""
    diameter: float = 120.0
    rpm: float = 45.0
    thickness: float = 2.0
    hole: float = 7.3
    groove: str = "lateral"          # "lateral" (side to side) or "vertical" (up and down)
    amplitude: float = 0.12          # largest swing to each side (or up and down)
    slot_width: float = 0.13         # width of the groove floor
    depth: float = 0.175             # depth of the silent groove
    wall_angle_deg: float = 90.0     # 90 = upright walls, 45 = classic V shape
    land: float = 0.12               # solid material left between two loud grooves
    edge: float = 3.0                # blank rim outside the first groove
    min_radius: float = 30.0         # grooves never go further in than this
    lead_in_s: float = 1.5
    lead_out_s: float = 1.5

    def __post_init__(self):
        if self.groove not in ("lateral", "vertical"):
            raise ValueError('groove must be "lateral" or "vertical".')
        if self.groove == "vertical" and self.amplitude >= self.depth:
            raise ValueError(f"An up and down groove must be deeper than its amplitude, so use less than {self.depth:g} mm.")

    @property
    def wall_run(self):
        """Horizontal width of one wall per millimetre of depth."""
        return 1 / np.tan(np.radians(self.wall_angle_deg)) if self.wall_angle_deg < 90 else 0.0

    @property
    def pitch(self):
        """Distance from one turn to the next."""
        swing = self.amplitude * (2 if self.groove == "lateral" else 2 * self.wall_run)
        return self.slot_width + 2 * self.depth * self.wall_run + swing + self.land

    @property
    def start_radius(self):
        return self.diameter / 2 - self.edge - self.pitch / 2

    def turns(self, seconds):
        """Whole turns needed for the audio plus lead-in and lead-out."""
        return int(np.ceil((seconds + self.lead_in_s + self.lead_out_s) * self.rpm / 60))

    def radius_at(self, seconds):
        """Radius of the groove, seconds counted from the start of the audio."""
        return self.start_radius - self.pitch * (np.asarray(seconds) + self.lead_in_s) * self.rpm / 60

    def speed_at(self, seconds):
        """Speed of the groove under the needle in mm/s."""
        return self.radius_at(seconds) * 2 * np.pi * self.rpm / 60

    @property
    def max_seconds(self):
        turns = np.floor((self.start_radius - self.min_radius) / self.pitch)
        return turns * 60 / self.rpm - self.lead_in_s - self.lead_out_s

    def check(self, seconds, printer=None):
        if printer and self.diameter > printer.max_diameter:
            raise ValueError(f"A {self.diameter:g} mm record does not fit the printer "
                             f"(at most {printer.max_diameter:g} mm).")
        deepest = self.depth + (self.amplitude if self.groove == "vertical" else 0)
        if not 0 < self.depth or deepest >= self.thickness:
            raise ValueError(f"The groove would be up to {deepest:g} mm deep, it must stay between 0 and the "
                             f"thickness of the record ({self.thickness:g} mm).")
        if self.start_radius - self.turns(seconds) * self.pitch < self.min_radius:
            raise ValueError(f"{seconds:.0f} s of audio do not fit. This record holds {max(self.max_seconds, 0):.0f} s. "
                             "Use a larger diameter, a higher RPM or a smaller amplitude.")


# ---------------------------------------------------------------- files

def load_stl(path):
    """Reads a binary or ASCII STL. Returns triangles as an array (n, 3, 3)."""
    path = Path(path)
    with open(path, "rb") as f:
        f.seek(80)
        count = int.from_bytes(f.read(4), "little")
    if count and path.stat().st_size >= 84 + 50 * count:
        return np.fromfile(path, STL_TYPE, count=count, offset=84)["v"].astype(np.float64)
    points = [line.split()[1:4] for line in path.read_text(errors="ignore").splitlines()
              if line.strip().startswith("vertex")]
    if not points or len(points) % 3:
        raise ValueError(f"{path.name} is not a valid STL file.")
    return np.array(points, float).reshape(-1, 3, 3)


class StlWriter:
    """Writes a binary STL piece by piece, so that large meshes do not have to fit into memory."""

    def __init__(self, path):
        self.path, self.count = Path(path), 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "wb")
        self.file.write(bytes(84))
        return self

    def add(self, triangles):
        data = np.zeros(len(triangles), STL_TYPE)
        data["v"] = triangles
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        data["normal"] = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        data.tofile(self.file)
        self.count += len(triangles)

    def __exit__(self, *_):
        self.file.seek(80)
        self.file.write(self.count.to_bytes(4, "little"))
        self.file.close()


def load_wav(path, samplerate=None):
    """Reads a WAV as floating point. Returns samples (n,) or (n, channels) and the sample rate."""
    rate, x = wavfile.read(path)
    if x.dtype == np.uint8:
        x = (x.astype(float) - 128) / 128
    elif x.dtype.kind == "i":
        x = x / float(-np.iinfo(x.dtype).min)
    x = x.astype(float)
    if samplerate and samplerate != rate:
        x = signal.resample_poly(x, samplerate, rate, axis=0)
        rate = samplerate
    return x, rate


def load_mono(path, samplerate=None):
    x, rate = load_wav(path, samplerate)
    return (x.mean(1) if x.ndim == 2 else x), rate


def save_wav(path, x, rate, peak=None):
    """Saves 16 bit. With peak the loudest sample is scaled to that value."""
    if peak:
        x = x * peak / max(np.abs(x).max(), 1e-12)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, rate, np.round(np.clip(x, -1, 1) * 32767).astype(np.int16))
    return Path(path)


# ---------------------------------------------------------------- sound

def riaa_playback(f):
    """Response of a phono preamp at the frequencies f (Hz), 1 at 1 kHz."""
    def h(s):
        return (1 + s * 318e-6) / ((1 + s * 3180e-6) * (1 + s * 75e-6))
    return h(2j * np.pi * np.asarray(f)) / abs(h(2j * np.pi * 1000.0))


def filter_spectrum(x, rate, response):
    """Applies a frequency response given as a function of frequency."""
    n = len(x) + rate                                    # one second of room for the filter tail
    f = np.fft.rfftfreq(n, 1 / rate)
    return np.fft.irfft(np.fft.rfft(x, n) * response(f), n)[: len(x)]


# ---------------------------------------------------------------- mesh

def align(triangles):
    """Lays the record flat with the axis at the origin, grooves up, top surface at z = 0."""
    d = triangles
    size = np.ptp(d.reshape(-1, 3), axis=0)
    d = np.roll(d, 2 - int(np.argmin(size)), axis=2)
    p = d.reshape(-1, 3)
    d = d - (p.min(0) + p.max(0)) / 2
    z = d[..., 2]
    top = z.max()
    if np.sum((z > -top * 0.999) & (z < 0)) > np.sum((z < top * 0.999) & (z > 0)):
        d = d * [1, -1, -1]                              # grooves were at the bottom
    d[..., 2] -= top
    return d


@njit(cache=True, inline="always")
def cut(a0, a1, a2, b0, b1, b2, z0, z1, z2):
    """Cuts one triangle with the line a = 0, where a, b, z are the coordinates of its corners.

    Returns hit, both ends in b (sorted) and their heights. Upright walls do not count as a hit.
    """
    lo = hi = z_lo = z_hi = 0.0
    hits = 0
    for p, q, bp, bq, zp, zq in ((a0, a1, b0, b1, z0, z1), (a1, a2, b1, b2, z1, z2), (a2, a0, b2, b0, z2, z0)):
        if (p >= 0) != (q >= 0):
            t = p / (p - q)
            lo, z_lo, hi, z_hi = hi, z_hi, bp + t * (bq - bp), zp + t * (zq - zp)
            hits += 1
    if hits < 2 or abs(hi - lo) < 1e-9:
        return False, 0.0, 0.0, 0.0, 0.0
    if lo > hi:
        return True, hi, lo, z_hi, z_lo
    return True, lo, hi, z_lo, z_hi
