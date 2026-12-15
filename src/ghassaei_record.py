"""3D printed record exactly as in Amanda Ghassaei's "3D Printed Record" (2012).

Port of her programs to Python:
    https://www.instructables.com/3D-Printed-Record/
    https://github.com/amandaghassaei/3DPrintedRecord   (wavtotext.py and Processing3DPrintedRecord.pde)

The original is free software under the GNU General Public License, version 3 or later. So is this file.

Names, units (inches) and the order of all steps follow the original. It calculates with 32 bit numbers, and so
does this port: their rounding makes the grooves 2.7 % wider apart than the formula says. The only change is the
unit of the STL, millimetres instead of inches.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from record_common import StlWriter, load_wav, save_wav

F = np.float32
TWO_PI = F(6.2831855)
MM = F(25.4)


@dataclass
class OriginalRecord:
    """Values of the published sketch."""
    diameter: float = 11.8           # inches
    inner_hole: float = 0.286        # inches, diameter of the centre hole
    outer_rad: float = 5.75          # inches, radius of the first groove
    record_height: float = 0.06      # inches
    sampling_rate: float = 44100     # of the WAV
    rpm: float = 33.3
    rate_divisor: float = 4          # every 4th sample is used: 11 kHz
    amplitude: float = 24            # in steps of 16 microns
    bevel: float = 0.5               # width of a sloped wall compared to the amplitude
    groove_width: float = 2          # in pixels of 600 dpi
    depth: float = 6                 # in steps of 16 microns, top of the loudest wave below the surface
    dpi: float = 600
    microns_per_layer: float = 16


def prepare_audio(wav_path, out_path, amplify_db=0.0, silence_s=2.0):
    """What she does in Audacity: amplify (some clipping is fine) and add silence at the end.

    0 dB = the loudest sample just reaches the maximum. The file is 44.1 kHz, 16 bit, stereo, as her script expects.
    Returns the path and the share of clipped samples.
    """
    x, rate = load_wav(wav_path, 44100)
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    x = x / np.abs(x).max() * 10 ** (amplify_db / 20)
    clipped = float((np.abs(x) > 1).mean())
    x = np.pad(x, ((0, int(silence_s * rate)), (0, 0)))
    return save_wav(out_path, x, rate), clipped


def wav_to_text(wav_path, text_path):
    """wavtotext.py: writes the left channel as whole numbers separated by commas."""
    x, _ = load_wav(wav_path)
    left = np.round((x if x.ndim == 1 else x[:, 0]) * 32768).astype(int)
    Path(text_path).write_text(",".join(map(str, left.tolist())) + ",")
    return Path(text_path)


def text_to_stl(text_path, stl_path, record=None):
    """The Processing sketch: turns the numbers into a record."""
    data = np.array(Path(text_path).read_text().rstrip(",").split(","), F)
    # The comma at the end of the file becomes one more, empty value. The original can trip over it, here it is 0.
    return _Sketch(record or OriginalRecord()).run(np.append(data, F(0)), stl_path)


class _Sketch:
    def __init__(self, record):
        for name, value in vars(record).items():
            setattr(self, name, F(value))
        self.theta_iter = self.sampling_rate * F(60) / (self.rate_divisor * self.rpm)
        self.incr_num = TWO_PI / self.theta_iter
        # scaleVariables
        self.amplitude = self.amplitude * self.microns_per_layer / F(25400)
        self.depth = self.depth * self.microns_per_layer / F(25400)
        self.groove_width = self.groove_width / self.dpi
        self.middle = self.diameter / F(2)
        self.slope = self.amplitude * self.bevel
        # for (theta = 0; theta < TWO_PI; theta += incrNum)
        theta = np.add.accumulate(np.r_[F(0), np.full(int(self.theta_iter * 1.01), self.incr_num)], dtype=F)
        self.theta = theta[theta < TWO_PI]
        self.cos = np.cos(self.theta.astype(float)).astype(F)
        self.sin = np.sin(self.theta.astype(float)).astype(F)
        self.sample_num = 0

    def run(self, audio, stl_path):
        peak = np.abs(audio).max()
        if not peak:
            raise ValueError("The audio is silent.")
        self.audio = audio * (self.amplitude / peak)
        n, step = len(self.theta), int(self.rate_divisor)
        if len(audio) < 2 * step * n:
            raise ValueError("The audio is too short, it must fill at least two turns.")
        with StlWriter(stl_path) as self.out:
            self.draw_shape()
            self.draw_grooves()
        return Path(stl_path)

    # ------------------------------------------------ geometry helpers

    def ring(self, radius, z, k=slice(None)):
        """Points at the angles k. radius and z are numbers or one value per angle."""
        cos, sin = self.cos[k], self.sin[k]
        return np.stack([self.middle + radius * cos, self.middle + radius * sin, np.broadcast_to(F(z), cos.shape)], 1)

    def point(self, radius, z):
        """Point at the angle 0."""
        return np.array([[self.middle + radius, self.middle, z]], F)

    def strip(self, a, b):
        """quadStrip of the ModelBuilder library: connects two rows of points with triangles."""
        a, b = a * MM, b * MM
        triangles = np.empty((2 * (len(a) - 1), 3, 3), F)
        triangles[0::2] = np.stack([a[:-1], a[1:], b[:-1]], 1)
        triangles[1::2] = np.stack([b[:-1], a[1:], b[1:]], 1)
        self.out.add(triangles)

    # ------------------------------------------------ parts of the record

    def draw_shape(self):
        def closed(radius, z):
            points = self.ring(radius, z)
            return np.concatenate([points, points[:1]])
        top, bottom = self.record_height, F(0)
        edge, hole = self.diameter / F(2), self.inner_hole / F(2)
        self.hole_top = closed(hole, top)
        self.last_edge = closed(edge, top)
        self.strip(self.hole_top, closed(hole, bottom))
        self.strip(closed(hole, bottom), closed(edge, bottom))
        self.strip(closed(edge, bottom), self.last_edge)

    def heights(self, count):
        """Height of the groove floor for the next samples."""
        index = int(self.rate_divisor) * np.arange(self.sample_num, self.sample_num + count)
        self.sample_num += count
        sample = np.where(index < len(self.audio), self.audio[np.minimum(index, len(self.audio) - 1)], F(0))
        return self.zero + sample

    def draw_grooves(self):
        n, top = len(self.theta), self.record_height
        self.zero = top - self.depth - self.amplitude
        step = int(self.rate_divisor)
        radius = self.outer_rad
        incr = (self.groove_width + F(2) * self.bevel * self.amplitude) / self.theta_iter

        # beginStartCap
        z = self.zero + self.audio[0]
        cap = np.concatenate([self.point(radius + self.slope, top),
                              self.point(radius - self.groove_width - self.slope, top)])
        self.strip(cap, np.concatenate([self.point(radius, z), self.point(radius - self.groove_width, z)]))

        first = True
        while self.rate_divisor * self.sample_num < len(self.audio) - self.rate_divisor * self.theta_iter + 1:
            radii = np.subtract.accumulate(np.r_[radius, np.full(n, incr)], dtype=F)
            z, after = self.heights(n), radii[-1]
            z_after = self.zero + self.audio[step * self.sample_num]
            self.connect(radii[:-1], z, after, z_after, first)
            if first:                                     # finishStartCap
                self.strip(cap, np.concatenate([self.point(self.middle, top), self.point(after + self.slope, top)]))
            radius, first = after, False

        radius = self.draw_penultimate(radius, incr)
        # Locked groove: a circle without sound
        self.connect(np.full(n, radius), np.full(n, self.zero), radius, self.zero, False)
        self.strip(self.last_edge, self.hole_top)

    def connect(self, radii, z, after, z_after, first):
        """One turn of the groove: outer wall, floor and inner wall."""
        top, width = self.record_height, self.groove_width
        outer = np.concatenate([self.ring(radii, z), self.point(after, z_after)])
        inner = np.concatenate([self.ring(radii - width, z), self.point(after - width, z_after)])
        edge = np.concatenate([self.ring(radii - width - self.slope, top), self.point(after - width - self.slope, top)])
        if first:
            rim = np.concatenate([self.ring(radii + self.slope, top), edge[:1]])
            self.strip(self.last_edge, rim)
            self.last_edge = rim
        self.strip(self.last_edge, outer)
        self.strip(outer, inner)
        self.strip(inner, edge)
        self.last_edge = edge

    def draw_penultimate(self, radius, incr):
        """drawPenultGroove: the spiral runs into the locked groove, the ridge between them sinks until it is gone."""
        n, width = len(self.theta), self.groove_width
        change = TWO_PI * (F(0.5) * self.amplitude) / (self.amplitude + width)
        sink = TWO_PI * self.amplitude / (change * self.theta_iter)
        k = int(np.searchsorted(self.theta, change, side="right"))
        radii = np.subtract.accumulate(np.r_[radius, np.full(n, incr)], dtype=F)
        ridge_z = np.subtract.accumulate(np.r_[self.record_height, np.full(k - 1, sink)], dtype=F)
        z, at = self.heights(k), slice(k, k + 1)
        outer = np.concatenate([self.ring(radii[:k], z, slice(k)), self.ring(radii[at], self.zero, at)])
        inner = np.concatenate([self.ring(radii[:k] - width, z, slice(k)), self.ring(radii[at] - width, self.zero, at)])
        ridge = np.concatenate([self.ring(radii[:k] - width - self.slope, ridge_z, slice(k)),
                                self.ring(radii[at] - width - self.slope, self.zero, at)])
        self.strip(outer, inner)
        self.strip(inner, ridge)
        rest = self.ring(radii[k:n], self.zero, slice(k, n))
        self.strip(self.last_edge, np.concatenate([outer, rest]))
        self.last_edge = np.concatenate([ridge, rest])
        return radii[n]
