"""Interactive 3D view of an STL with unlimited zoom, for the notebook or as a page for the browser.

The whole mesh is packed into the view at full resolution, nothing is simplified.
"""

import base64
import gzip
import uuid
from pathlib import Path

import numpy as np
from IPython.display import HTML

from record_common import load_stl

UNIT = 1e-5                  # positions are stored as whole multiples of this (mm), finer than any printer


def show_3d(stl_path, page_path=None, height=600):
    """Returns the 3D view. With page_path it is also saved as a web page that opens in any browser."""
    view = _view(load_stl(stl_path), Path(stl_path).name, height)
    if page_path:
        page = _view_page(view)
        Path(page_path).write_text(page, encoding="utf-8")
    return HTML(view)


def _pack(numbers):
    """Compresses whole numbers: differences, bytes sorted by significance, gzip."""
    steps = np.diff(numbers, axis=0, prepend=numbers[:1] * 0).astype("<i4")
    steps = (steps << 1) ^ (steps >> 31)                  # small numbers of both signs get small codes
    planes = steps.T.copy().view(np.uint8).reshape(-1, 4).T
    return base64.b64encode(gzip.compress(planes.tobytes(), 6)).decode()


def _view(triangles, name, height):
    # Every corner is stored once; the triangles refer to the corners by number
    corners = np.round(triangles.reshape(-1, 3) / UNIT).astype(np.int64)
    key = (corners[:, 0] + 2**31) * 2**32 + (corners[:, 1] + 2**31)
    key = key * 31 + corners[:, 2] * 1_000_003
    _, first, index = np.unique(key, return_index=True, return_inverse=True)
    order = np.argsort(first)                             # keep the order of the file, it compresses better
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    corners, faces = corners[first[order]], rank[index].reshape(-1, 3)
    values = {"ID": "v" + uuid.uuid4().hex, "NAME": name, "HEIGHT": str(height), "UNIT": repr(UNIT),
              "VERTICES": str(len(corners)), "FACES": str(len(faces)),
              "POINT_DATA": _pack(corners.astype(np.int32)), "FACE_DATA": _pack(faces.astype(np.int32))}
    text = TEMPLATE
    for k, v in values.items():
        text = text.replace(f"%{k}%", v)
    return text


def _view_page(view):
    return ('<!DOCTYPE html><html><head><meta charset="utf-8"><title>3D view</title>'
            "<style>body{margin:0}.view3d{height:100vh!important}</style></head><body>" + view + "</body></html>")


TEMPLATE = """
<div id="%ID%" class="view3d" style="position:relative;height:%HEIGHT%px;background:#15181d;overflow:hidden;
     font:13px sans-serif;color:#e8e8e8;user-select:none">
  <canvas style="width:100%;height:100%;display:block;cursor:grab;touch-action:none"></canvas>
  <div class="info" style="position:absolute;left:12px;top:10px;pointer-events:none;background:#15181dcc;
       padding:4px 8px;border-radius:4px">Loading %NAME% ...</div>
  <div style="position:absolute;right:12px;top:10px">
    <button data-view="all">Whole record</button> <button data-view="groove">Grooves</button>
    <button data-view="micro">One groove</button> <button data-view="top">From above</button></div>
  <div style="position:absolute;left:12px;bottom:12px;pointer-events:none;
       background:#15181dcc;padding:6px 8px;border-radius:4px">
    <div class="bar" style="border:2px solid #e8e8e8;border-top:0;height:6px"></div><span class="scale"></span></div>
</div>
<script>
(async () => {
  const root = document.getElementById("%ID%"), canvas = root.querySelector("canvas");
  const info = root.querySelector(".info"), bar = root.querySelector(".bar"), scale = root.querySelector(".scale");
  try {
    // ------------------------------------------------ unpack the mesh
    async function unpack(text, rows) {
      const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
      const b = new Uint8Array(await new Response(stream).arrayBuffer()), n = rows * 3, out = new Int32Array(n);
      for (let a = 0; a < 3; a++) {
        let sum = 0;
        for (let i = 0; i < rows; i++) {
          const k = a * rows + i, code = b[k] | b[n + k] << 8 | b[2 * n + k] << 16 | b[3 * n + k] << 24;
          sum += (code >>> 1) ^ -(code & 1);
          out[3 * i + a] = sum;
        }
      }
      return out;
    }
    const points = await unpack("%POINT_DATA%", %VERTICES%), faces = await unpack("%FACE_DATA%", %FACES%);
    const count = %FACES% * 3, unit = %UNIT%, low = [1e9, 1e9, 1e9], high = [-1e9, -1e9, -1e9];
    for (let i = 0; i < points.length; i++) {
      const a = i % 3, p = points[i] * unit;
      if (p < low[a]) low[a] = p;
      if (p > high[a]) high[a] = p;
    }
    const buffer = new ArrayBuffer(count * 16), xyz = new Float32Array(buffer), normal = new Int8Array(buffer);
    for (let f = 0; f < count; f += 3) {
      const p = [0, 1, 2].map(k => faces[f + k] * 3);
      const u = [0, 1, 2].map(a => points[p[1] + a] - points[p[0] + a]);
      const v = [0, 1, 2].map(a => points[p[2] + a] - points[p[0] + a]);
      const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      const length = Math.hypot(...n) || 1;
      for (let k = 0; k < 3; k++) for (let a = 0; a < 3; a++) {
        xyz[(f + k) * 4 + a] = points[p[k] + a] * unit;
        normal[(f + k) * 16 + 12 + a] = Math.round(n[a] / length * 127);
      }
    }

    // ------------------------------------------------ graphics
    const gl = canvas.getContext("webgl2", {antialias: true});
    if (!gl) throw new Error("This window has no WebGL 2. Open the saved page in a browser instead.");
    const program = gl.createProgram();
    const add = (type, source) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, "#version 300 es\\nprecision highp float;\\n" + source);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(program, s);
    };
    // Positions are taken relative to the point of interest first. That keeps them exact at any zoom.
    add(gl.VERTEX_SHADER, `layout(location=0) in vec3 p; layout(location=1) in vec3 n;
      uniform vec3 target; uniform mat3 turn; uniform vec4 lens; uniform float dist; out vec3 N; out vec3 Q; out float h;
      void main() { Q = p - target; vec3 q = turn * Q; q.z -= dist; N = n; h = p.z;
        gl_Position = vec4(q.x * lens.x, q.y * lens.y, q.z * lens.z + lens.w, -q.z); }`);
    add(gl.FRAGMENT_SHADER, `in vec3 N; in vec3 Q; in float h; uniform mat3 turn; uniform vec2 range; uniform bool picking;
      out vec4 color;
      void main() { if (picking) { color = vec4(Q, 1.0); return; } vec3 n = normalize(turn * N); float light = 0.35 + 0.65 * abs(dot(n, normalize(vec3(0.4, 0.5, 0.8))));
        float t = clamp((h - range.x) / (range.y - range.x), 0.0, 1.0);
        color = vec4(mix(vec3(0.10, 0.35, 0.75), vec3(0.95, 0.78, 0.45), t) * light, 1.0); }`);
    gl.linkProgram(program);
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, buffer, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.BYTE, true, 16, 12);
    gl.enable(gl.DEPTH_TEST);
    const place = name => gl.getUniformLocation(program, name), u = {};
    for (const name of ["target", "turn", "lens", "dist", "range", "picking"]) u[name] = place(name);

    // A picture of one pixel that stores positions instead of colours: finds the point under the mouse
    const spot = gl.createFramebuffer(), exact = gl.getExtension("EXT_color_buffer_float");
    gl.bindFramebuffer(gl.FRAMEBUFFER, spot);
    for (const [format, slot] of [[gl.RGBA32F, gl.COLOR_ATTACHMENT0], [gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT]]) {
      const part = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, part);
      gl.renderbufferStorage(gl.RENDERBUFFER, format, 1, 1);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, slot, gl.RENDERBUFFER, part);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // ------------------------------------------------ camera
    const top = high[2], size = Math.max(high[0] - low[0], high[1] - low[1]), FOCUS = 2.4;
    const middle = [0, 1].map(a => (low[a] + high[a]) / 2);
    let target, dist, yaw, pitch, waiting = false;
    const views = {
      all: () => { target = [...middle, top]; dist = size * 1.5; yaw = 0; pitch = 0.75; },
      top: () => { yaw = 0; pitch = 0; },
      groove: () => { target = [middle[0] + size * 0.44, middle[1], top]; dist = 6; yaw = 0.5; pitch = 0.8; },
      micro: () => { target = [middle[0] + size * 0.44, middle[1], top]; dist = 1.2; yaw = 0.3; pitch = 0.7; }};
    const matrix = () => {               // rows: right, up, towards the viewer
      const c = Math.cos(yaw), s = Math.sin(yaw), a = Math.cos(pitch), b = Math.sin(pitch);
      return [[c, s, 0], [-s * a, c * a, b], [s * b, -c * b, a]];
    };
    function draw() {
      waiting = false;
      const w = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
      const h = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h);
      gl.clearColor(0.08, 0.09, 0.11, 1);
      render(w, h, false);
      const mm = 2 * dist / FOCUS / canvas.clientHeight;   // millimetres per screen pixel
      const wish = mm * 120, ten = 10 ** Math.floor(Math.log10(wish));
      const nice = [5, 2, 1].find(k => k * ten <= wish) * ten;
      bar.style.width = nice / mm + "px";
      scale.textContent = nice >= 1 ? nice + " mm" : nice >= 1e-3 ? +(nice * 1e3).toPrecision(1) + " µm"
        : +(nice * 1e6).toPrecision(1) + " nm";
    }
    function render(w, h, picking) {
      const m = matrix(), near = dist * 0.02, far = dist * 4 + size * 2;
      gl.uniform1i(u.picking, picking);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform3fv(u.target, target);
      gl.uniformMatrix3fv(u.turn, true, m.flat());
      gl.uniform1f(u.dist, dist);
      gl.uniform4f(u.lens, FOCUS * h / w, FOCUS, -(far + near) / (far - near), -2 * far * near / (far - near));
      gl.uniform2f(u.range, Math.max(low[2], top - 0.2), top);
      gl.drawArrays(gl.TRIANGLES, 0, count);
    }
    const redraw = () => { if (!waiting) { waiting = true; requestAnimationFrame(draw); } };

    // Point on the record surface under the mouse
    function pick(e) {
      const r = canvas.getBoundingClientRect(), m = matrix();
      if (exact) {
        const k = canvas.width / r.width, found = new Float32Array(4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, spot);
        gl.viewport(-Math.floor((e.clientX - r.left) * k), -Math.floor((r.bottom - e.clientY) * k),
                    canvas.width, canvas.height);
        gl.clearColor(0, 0, 0, 0);
        render(canvas.width, canvas.height, true);
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, found);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        if (found[3] > 0.5) return target.map((t, a) => t + found[a]);
      }
      const x = (2 * (e.clientX - r.left) - r.width) / r.height / FOCUS;
      const y = (r.height - 2 * (e.clientY - r.top)) / r.height / FOCUS;
      const ray = [0, 1, 2].map(a => m[0][a] * x + m[1][a] * y - m[2][a]);
      const along = (top - target[2] - m[2][2] * dist) / ray[2];
      if (!(along > 0 && along < dist * 20)) return null;
      return [0, 1, 2].map(a => target[a] + m[2][a] * dist + ray[a] * along);
    }
    canvas.addEventListener("wheel", e => {
      e.preventDefault();
      const factor = Math.exp(Math.max(-100, Math.min(100, e.deltaY * (e.deltaMode ? 30 : 1))) * 0.003);
      const p = pick(e);                 // zoom towards the mouse
      if (p && dist * factor < size * 4) target = target.map((t, a) => p[a] + (t - p[a]) * factor);
      dist = Math.min(dist * factor, size * 4);
      redraw();
    }, {passive: false});
    let drag = null;
    canvas.addEventListener("pointerdown", e => {
      drag = {x: e.clientX, y: e.clientY, move: e.button !== 0 || e.shiftKey};
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", e => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX;
      drag.y = e.clientY;
      if (drag.move) {
        const m = matrix(), mm = 2 * dist / FOCUS / canvas.clientHeight;
        target = target.map((t, a) => t + (-m[0][a] * dx + m[1][a] * dy) * mm);
      } else {
        yaw -= dx * 0.006;
        pitch = Math.max(0, Math.min(Math.PI, pitch - dy * 0.006));
      }
      redraw();
    });
    for (const name of ["pointerup", "pointercancel"]) canvas.addEventListener(name, () => { drag = null; });
    canvas.addEventListener("contextmenu", e => e.preventDefault());
    for (const b of root.querySelectorAll("button"))
      b.onclick = () => { views[b.dataset.view](); redraw(); };
    new ResizeObserver(redraw).observe(canvas);
    views.all();
    redraw();
    info.innerHTML = "%NAME%, " + (%FACES%).toLocaleString("en") + " triangles<br>wheel: zoom to the mouse"
      + "<br>drag: turn<br>right mouse button or Shift + drag: move";
  } catch (error) {
    info.textContent = "3D view failed: " + error.message;
  }
})();
</script>
"""
