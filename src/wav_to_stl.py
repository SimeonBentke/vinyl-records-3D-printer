"""Step 2: turns an adapted WAV (from wav_optimize.py) into the STL of a record.

The WAV is taken literally as the movement of the needle: full scale equals Record.amplitude.
"""

import numpy as np

from record_common import Printer, Record, StlWriter, load_mono

STEP = 0.035                 # distance between two points along the outermost groove
FADE_MM = 3.0                # the groove starts and ends with a ramp of this length


def wav_to_stl(wav_path, stl_path, record=None, printer=None):
    """Writes the record as a closed mesh and returns the path."""
    record, printer = record or Record(), printer or Printer()
    audio, rate = load_mono(wav_path)
    seconds = len(audio) / rate
    record.check(seconds, printer)

    n = int(round(2 * np.pi * record.start_radius / STEP))    # points per turn
    turns = record.turns(seconds)
    j = np.arange(turns * n + 1)
    t = j / n * 60 / record.rpm - record.lead_in_s
    move = np.interp(t, np.arange(len(audio)) / rate, audio, left=0, right=0) * record.amplitude
    profile = groove_profile(record, record.radius_at(t), move, n)
    with StlWriter(stl_path) as out:
        for part in record_mesh(record, profile, n):
            out.add(part)
    return out.path


def groove_profile(record, center, move, n):
    """Cross-section at every point: radii (outer top, outer floor, inner floor, inner top) and floor height."""
    depth = np.full(len(center), record.depth)
    if record.groove == "lateral":
        center = center + move
    else:
        depth = depth - move                              # positive samples lift the needle
    ramp = FADE_MM / (center[0] * 2 * np.pi / n)
    i = np.arange(len(center))
    depth = depth * np.clip(np.minimum(i, i[::-1]) / ramp, 0, 1)
    # Where the groove runs diagonally it must be cut wider, so that its true width stays constant
    slope = np.gradient(center) / (center * 2 * np.pi / n)
    stretch = np.sqrt(1 + slope**2)
    floor = record.slot_width / 2 * stretch
    top = floor + depth * record.wall_run * stretch
    return np.stack([center + top, center + floor, center - floor, center - top], 1), -depth


def record_mesh(record, profile, n):
    """Yields the triangles of the whole record: grooves, flat areas, rim, hole and bottom."""
    radii, floor = profile
    count = len(radii)                                    # whole turns plus the closing point
    angle = np.arange(n + 1) % n * 2 * np.pi / n
    ring = np.stack([np.cos(angle), np.sin(angle)], 1)
    rim, hole, bottom = record.diameter / 2, record.hole / 2, -record.thickness

    def points(index, radius, z):
        xy = ring[index % n] * np.reshape(radius, (-1, 1))
        return np.column_stack([xy, np.broadcast_to(z, len(xy))])

    def strip(outer, inner):
        """Surface between two lines of points; outer is further from the axis, seen from above."""
        a, b, c, d = outer[:-1], outer[1:], inner[1:], inner[:-1]
        return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])

    i = np.arange(count)
    z = np.stack([np.zeros(count), floor, floor, np.zeros(count)], 1)
    lines = [points(i, radii[:, k], z[:, k]) for k in range(4)]
    for k in range(3):
        yield strip(lines[k], lines[k + 1])               # wall, floor, wall
    yield strip(lines[3][: count - n], lines[0][n:])      # flat land between neighbouring turns

    turn = np.arange(n + 1)
    rim_top, hole_top = points(turn, rim, 0.0), points(turn, hole, 0.0)
    rim_low, hole_low = points(turn, rim, bottom), points(turn, hole, bottom)
    # Outside the first turn and inside the last one. Next to the start and the end of the groove the
    # triangles fan out, so that they share every point of the neighbouring cross-section.
    yield strip(rim_top[:-1], lines[0][:n])
    apex = lines[0][n - 1]
    edge = [rim_top[n - 1], rim_top[n]] + [lines[k][0] for k in range(4)] + [lines[0][n]]
    yield np.array([[apex, p, q] for p, q in zip(edge, edge[1:])])
    last = count - 1 - n
    yield strip(lines[3][last + 1:], hole_top[1:])
    apex = lines[3][last + 1]
    edge = [hole_top[1], hole_top[0]] + [lines[k][-1] for k in (3, 2, 1, 0)] + [lines[3][last]]
    yield np.array([[apex, p, q] for p, q in zip(edge, edge[1:])])
    yield strip(rim_low, rim_top)
    yield strip(hole_top, hole_low)
    yield strip(hole_low, rim_low)
