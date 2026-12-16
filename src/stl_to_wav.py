"""Step 4: plays the STL of a record on a simulated turntable and saves the sound as WAV.

The needle has its real shape and moves in two directions, side to side and up and down. The groove can
only push it. Needle weight and the springy suspension press it back, so it can also lift off. The stereo
cartridge measures the speed of the needle against the tonearm, the built-in preamp applies the RIAA curve.
Nothing is cleaned up, only the volume is adjusted.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit
from scipy import signal

from record_common import Player, align, cut, filter_spectrum, load_stl, riaa_playback, save_wav

RATE = 22050                 # steps of the simulation per second
COLUMN = 0.01                # width of the cells under the needle; edges inside a cell are kept exactly
MAP_ANGLES, MAP_STEP = 1440, 0.01        # resolution of the map used to find the groove


@dataclass
class Playback:
    """Everything that comes out of playing a record."""
    path: Path
    stereo: np.ndarray       # line out, (samples, 2)
    mono: np.ndarray         # both channels combined so that the groove movement adds up
    rate: int
    contact: float           # share of the time in which the needle touches the record
    needle: np.ndarray       # needle position in mm: sideways and height
    path_angle: np.ndarray   # groove as found on the record
    path_radius: np.ndarray
    surface: np.ndarray      # height map, angle by radius


def stl_to_wav(stl_path, wav_path, player=None, groove="lateral", rate=44100):
    """Plays the record and saves what comes out of the line output (16 bit, stereo).

    A second file ending in _mono contains both channels combined: left + right for a side to side groove,
    left - right for an up and down groove. That cancels the noise of the other direction.
    """
    player = player or Player()
    d = align(load_stl(stl_path))
    surface = height_map(d)
    angle, radius = follow_groove(surface)
    steps = int(round(RATE * 60 / player.rpm))            # simulation steps per turn
    # The needle is set down just after the start of the groove and lifted just before its end
    margin = int(0.05 * RATE)
    first = int(np.ceil(angle[0] / (2 * np.pi) * steps)) + margin
    index = np.arange(first, int(angle[-1] / (2 * np.pi) * steps) - margin)
    track = np.interp(index * 2 * np.pi / steps, angle, radius)
    # Far enough to both sides for the widest possible swing, which is half the distance between two turns
    pitch = np.median(radius[:-MAP_ANGLES] - radius[MAP_ANGLES:]) if len(radius) > MAP_ANGLES else 0.5
    half = int(round((player.shank_radius + max(0.5 * pitch, 0.2)) / COLUMN))
    ground = unroll(d, track, first, steps, half)
    del d

    spring = 1e3 / player.compliance_um_per_mn
    needle, speed, contact = move_needle(
        ground, track * 2 * np.pi / steps, 1 / RATE, player.tip_radius, np.radians(player.cone_angle_deg / 2),
        player.shank_radius, player.tip_mass_mg * 1e-6, player.tonearm_mass_g * 1e-3, spring,
        player.tip_damping, player.tonearm_damping, player.needle_weight_g * 9.81e-3)
    # A stereo cartridge has two pickups at 45 degrees: one hears side + up, the other side - up
    channels = np.stack([speed[:, 0] + speed[:, 1], speed[:, 0] - speed[:, 1]], 1) / np.sqrt(2)
    # volume up after setting the needle down, down before lifting it
    fade = np.clip(np.minimum(np.arange(len(channels)), np.arange(len(channels))[::-1]) / margin - 0.5, 0, 1)
    channels = channels * fade[:, None]
    if player.preamp:
        channels = np.stack([filter_spectrum(c, RATE, riaa_playback) for c in channels.T], 1)
    stereo = signal.resample_poly(channels, rate, RATE, axis=0)
    mono = stereo @ ([0.5, 0.5] if groove == "lateral" else [0.5, -0.5])

    wav_path = Path(wav_path)
    save_wav(wav_path, stereo, rate, 0.9)
    save_wav(wav_path.with_stem(wav_path.stem + "_mono"), mono, rate, 0.9)
    return Playback(wav_path, stereo, mono, rate, contact, needle, angle, radius, surface)


# ---------------------------------------------------------------- finding the groove

def height_map(d):
    """Height of the surface by angle (rows) and radius (columns)."""
    return _height_map(d, MAP_ANGLES, int(np.hypot(d[..., 0], d[..., 1]).max() / MAP_STEP) + 2, MAP_STEP)


@njit(cache=True)
def _angles(tri, steps):
    """Range of angle steps that a triangle touches."""
    a, b, c = np.arctan2(tri[0, 1], tri[0, 0]), np.arctan2(tri[1, 1], tri[1, 0]), np.arctan2(tri[2, 1], tri[2, 0])
    low, high = min(a, b, c), max(a, b, c)
    if high - low > np.pi:                                # crosses the line where angles jump from pi to -pi
        a, b, c = (a + 2 * np.pi if a < 0 else a), (b + 2 * np.pi if b < 0 else b), (c + 2 * np.pi if c < 0 else c)
        low, high = min(a, b, c), max(a, b, c)
    return int(np.ceil(low / (2 * np.pi) * steps - 1e-6)), int(np.floor(high / (2 * np.pi) * steps + 1e-6))


@njit(cache=True, inline="always")
def _cut_at_angle(tri, angle):
    """Cuts a triangle with the half plane at the given angle. Returns hit, radii and heights of both ends."""
    c, s = np.cos(angle), np.sin(angle)
    return cut(c * tri[0, 1] - s * tri[0, 0], c * tri[1, 1] - s * tri[1, 0], c * tri[2, 1] - s * tri[2, 0],
               c * tri[0, 0] + s * tri[0, 1], c * tri[1, 0] + s * tri[1, 1], c * tri[2, 0] + s * tri[2, 1],
               tri[0, 2], tri[1, 2], tri[2, 2])


@njit(cache=True)
def _height_map(d, angles, columns, step):
    out = np.full((angles, columns), -np.inf, np.float32)
    for k in range(len(d)):
        start, stop = _angles(d[k], angles)
        for i in range(start, stop + 1):
            hit, r0, r1, z0, z1 = _cut_at_angle(d[k], i * 2 * np.pi / angles)
            if hit and r0 > 0:
                _draw(out[i % angles], r0 / step, r1 / step, z0, z1)
    return out


@njit(cache=True)
def _draw(row, x0, x1, z0, z1):
    for j in range(max(int(np.ceil(x0 - 1e-6)), 0), min(int(np.floor(x1 + 1e-6)), len(row) - 1) + 1):
        z = z0 + min(max((j - x0) / (x1 - x0), 0.0), 1.0) * (z1 - z0)
        if z > row[j]:
            row[j] = z


def follow_groove(surface):
    """Follows the spiral from the outside in. Returns angle (counting on over all turns) and radius."""
    n, dr = len(surface), MAP_STEP
    depth = np.where(np.isfinite(surface), -surface, 0.0)
    rim = np.flatnonzero(np.isfinite(surface).any(0))[-1]
    depth[:, rim - int(1 / dr):] = 0                     # the last millimetre is the rim, not a groove
    limit = 0.05 * depth.max()
    if depth.max() < 0.01:
        raise ValueError("No groove found, the surface is flat.")
    # The outer edge moves inwards by one groove distance per turn and jumps back out where the groove starts
    deep = depth > limit
    edge = np.where(deep.any(1), deep.shape[1] - 1 - np.argmax(deep[:, ::-1], 1), 0) * dr
    jump = signal.medfilt(np.roll(edge, -5) - np.roll(edge, 5), 5)
    near = np.arange(int(np.argmax(jump)) - 8, int(np.argmax(jump)) + 9) % n
    start = int(near[np.argmax((edge - np.roll(edge, 1))[near])])
    edge = np.roll(edge, -start)
    pitch = -float(np.polyfit(np.arange(n) / n, edge, 1)[0])
    if pitch < 3 * dr:
        raise ValueError("No spiral groove found.")

    def floor(i, low, high):
        columns = np.arange(max(int(low / dr), 0), min(int(high / dr) + 1, depth.shape[1]))
        z = depth[(start + i) % n, columns]
        return columns[z > 0.7 * z.max()].mean() * dr if len(z) and z.max() > limit else np.nan

    first = np.nanmedian([floor(i, edge[10] - 0.9 * pitch, edge[10]) for i in range(10, 40)])
    radius, missing = [first], 0
    while len(radius) < 2000 * n:
        guess = radius[-1] - pitch / n
        found = floor(len(radius), guess - 0.45 * pitch, guess + 0.45 * pitch)
        if np.isfinite(found):
            guess += 0.05 * (found - guess)
            missing = 0
        else:
            missing += 1
        radius.append(guess)
        if guess < pitch or missing > n // 20:            # past the end of the groove
            break
        if len(radius) > n and radius[-n] - radius[-1] < 0.3 * pitch:
            break                                         # closed groove at the end
    radius = np.array(radius)
    if len(radius) > n and radius[-n] - radius[-1] < 0.3 * pitch:
        radius = radius[: int(np.argmax(radius <= np.median(radius[-n // 4:]) + 0.3 * pitch)) + 1]
    else:
        radius = radius[: max(len(radius) - missing, 2)]
    return (start + np.arange(len(radius))) * 2 * np.pi / n, radius


def unroll(d, track, first, steps, half):
    """Surface along the groove as a long strip: one row per simulation step, the groove in the middle.

    Every cell keeps its highest level and from where to where this level reaches inside the cell.
    """
    r = np.hypot(d[..., 0], d[..., 1])
    near = (r.max(1) > track.min() - half * COLUMN) & (r.min(1) < track.max() + half * COLUMN)
    return _unroll(d[near], track, first, steps, half, COLUMN)


@njit(cache=True)
def _unroll(d, track, first, steps, half, column):
    shape = (len(track), 2 * half + 1)
    top = np.full(shape, -np.inf, np.float32)
    left, right = np.zeros(shape, np.int8), np.zeros(shape, np.int8)      # -127 to 127 = edges of the cell
    for k in range(len(d)):
        start, stop = _angles(d[k], steps)
        for i in range(start, stop + 1):
            hit, r0, r1, z0, z1 = _cut_at_angle(d[k], i * 2 * np.pi / steps)
            if not hit or r0 <= 0:
                continue
            for row in range((i - first) % steps, len(track), steps):
                x0, x1 = (r0 - track[row]) / column + half, (r1 - track[row]) / column + half
                for j in range(max(int(np.floor(x0 + 0.5)), 0), min(int(np.floor(x1 + 0.5)), 2 * half) + 1):
                    a, b = max(x0, j - 0.5), min(x1, j + 0.5)
                    za, zb = z0 + (a - x0) / (x1 - x0) * (z1 - z0), z0 + (b - x0) / (x1 - x0) * (z1 - z0)
                    z = max(za, zb)
                    if abs(za - zb) > 1e-5:               # sloped: only the highest point counts
                        a = b = a if za > zb else b
                    lo, hi = int(round((a - j) * 254)), int(round((b - j) * 254))
                    if z > top[row, j] + 1e-5:
                        top[row, j], left[row, j], right[row, j] = z, lo, hi
                    elif z > top[row, j] - 1e-5:
                        left[row, j], right[row, j] = min(left[row, j], lo), max(right[row, j], hi)
    return top, left, right


# ---------------------------------------------------------------- needle

@njit(cache=True)
def _rest_height(ground, left, right, top, row, u, along, tip, half_angle, shank):
    """Lowest height of the tip at sideways position u (mm), and how that height changes with u."""
    middle = ground.shape[1] // 2
    reach = int(shank / along)
    low = max(int(np.floor((u - shank) / COLUMN)) + middle, 0)
    high = min(int(np.ceil((u + shank) / COLUMN)) + middle, ground.shape[1] - 1)
    knee = tip * np.cos(half_angle)                       # the round tip turns into a cone here
    knee_height = tip - tip * np.sin(half_angle)
    steep = 1 / np.tan(half_angle)
    best, slope = -1e9, 0.0
    for step in range(2 * reach + 1):                     # rows in the order 0, 1, -1, 2, -2, ...
        i = row + ((step + 1) // 2 if step % 2 else -(step // 2))
        s = abs(i - row) * along
        if s > knee and top - knee_height - (s - knee) * steep <= best:
            break                                         # from here on the needle is too high to touch
        if i < 0 or i >= len(ground):
            continue
        for j in range(low, high + 1):
            z = ground[i, j]
            if z <= best:
                continue                                  # the needle shape can only lower this further
            # The point of this cell that is closest to the needle axis
            x = j - middle - u / COLUMN
            du = min(max(0.0, x + left[i, j] / 254), x + right[i, j] / 254) * COLUMN
            r = np.sqrt(s * s + du * du)
            if r > shank:
                continue
            if r <= knee:
                shape = tip - np.sqrt(tip * tip - r * r)
                rise = r / (tip - shape)
            else:
                shape, rise = knee_height + (r - knee) * steep, steep
            if z - shape > best:
                best = z - shape
                slope = rise * du / r if r > 0 else 0.0
    return best, slope


@njit(cache=True)
def move_needle(strip, along, dt, tip, half_angle, shank, m, M, k, c, c_arm, weight):
    """Moves needle and tonearm as two masses joined by a damped spring, in both directions.

    Positions are in mm, forces in N, masses in kg. Returns the needle position, its speed relative to
    the cartridge (mm/s) and the share of steps with contact.
    """
    ground, left, right = strip
    n, top = len(ground), ground.max()
    needle, speed = np.empty((n, 2)), np.empty((n, 2))
    height, _ = _rest_height(ground, left, right, top, 0, 0.0, along[0], tip, half_angle, shank)
    p = np.array([0.0, height])                           # needle: sideways, up
    v = np.zeros(2)
    P = np.array([0.0, height - 1e3 * weight / k])        # tonearm, spring loaded by the needle weight
    V = np.zeros(2)
    limit = ground.shape[1] // 2 * COLUMN - shank
    touching = 0
    for i in range(n):
        old = p.copy()
        for a in range(2):
            v[a] = (v[a] + dt / m * (c * V[a] - k * (p[a] - P[a]))) / (1 + dt * c / m)
            p[a] += v[a] * dt
        p[0] = min(max(p[0], -limit), limit)
        hit = False
        for _ in range(12):                               # push the needle out of the material
            height, slope = _rest_height(ground, left, right, top, i, p[0], along[i], tip, half_angle, shank)
            inside = height - p[1]
            if inside <= 1e-6:
                break
            hit = True
            push = inside / (1 + slope * slope)
            p[0] = min(max(p[0] - slope * push, -limit), limit)
            p[1] += push
        touching += hit
        for a in range(2):
            v[a] = (p[a] - old[a]) / dt
            force = k * (p[a] - P[a]) + c * (v[a] - V[a]) - c_arm * V[a] - (1e3 * weight if a == 1 else 0.0)
            V[a] += dt / M * force
            P[a] += V[a] * dt
            needle[i, a], speed[i, a] = p[a], v[a] - V[a]
    return needle, speed, touching / n
