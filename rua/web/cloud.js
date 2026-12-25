/* 三维重建：贴着照片纹理的网格；没有网格时退回彩色点云。拖动旋转，右键或按住 Shift 拖动平移，滚轮缩放，双击对准。 */
class CloudView {
  constructor(canvas) {
    this.canvas = canvas;
    this.yaw = -1.9; this.tilt = 0.85; this.range = 12; this.center = [0, 0, 0.3]; this.count = this.faces = 0;
    const gl = this.gl = canvas.getContext("webgl2", {antialias: true});
    if (!gl) return;
    this.dots = this.program(`#version 300 es
      layout(location=0) in vec3 p; layout(location=1) in vec3 c; uniform mat4 m; uniform float s; out vec3 v;
      void main(){ gl_Position = m * vec4(p, 1.); gl_PointSize = clamp(s / gl_Position.w, 1.5, 9.); v = c; }`,
      `#version 300 es
      precision mediump float; in vec3 v; out vec4 o; void main(){ o = vec4(v, 1.); }`);
    // 每个四边形占纹理里 k×k 的一块，位置由顶点序号算出，不必另存坐标
    this.skin = this.program(`#version 300 es
      layout(location=0) in vec3 p; uniform mat4 m; uniform vec3 low, size; uniform ivec2 tile; flat out vec2 spot; out vec2 uv;
      void main(){ int q = gl_VertexID >> 2, c = gl_VertexID & 3;
        vec2 corner = vec2(c == 1 || c == 2 ? 1. : 0., c > 1 ? 1. : 0.);
        spot = vec2(q % tile.y, q / tile.y) * float(tile.x); uv = .5 + corner * float(tile.x - 1);
        gl_Position = m * vec4(low + p * size, 1.); }`,
      `#version 300 es
      precision highp float; precision highp int; uniform sampler2D photo; uniform float most; uniform vec2 sheet; uniform ivec2 tile; flat in vec2 spot; in vec2 uv; out vec4 o;
      void main(){                                                       // 远看用缩小的纹理，但不取到相邻的小块
        float l = clamp(log2(max(length(dFdx(uv)), length(dFdy(uv)))), 0., most), edge = .5 * exp2(ceil(l));
        o = vec4(textureLod(photo, (spot + clamp(uv, vec2(edge), vec2(float(tile.x) - edge))) / sheet, l).rgb, 1.); }`);
    this.points = gl.createVertexArray(); this.pointData = gl.createBuffer();
    this.mesh = gl.createVertexArray(); this.meshData = gl.createBuffer(); this.meshIndex = gl.createBuffer(); this.photo = gl.createTexture();
    let last = null;
    canvas.addEventListener("pointerdown", e => { last = [e.clientX, e.clientY, e.button === 2 || e.shiftKey]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", e => {
      if (!last) return;
      const dx = e.clientX - last[0], dy = e.clientY - last[1];
      if (last[2]) this.pan(dx, dy);
      else { this.yaw -= dx * .006; this.tilt = Math.max(-.3, Math.min(1.55, this.tilt + dy * .006)); }
      last[0] = e.clientX; last[1] = e.clientY; this.draw();
    });
    canvas.addEventListener("pointerup", () => { last = null; });
    canvas.addEventListener("contextmenu", e => e.preventDefault());
    canvas.addEventListener("dblclick", e => this.aim(e.offsetX, e.offsetY));
    canvas.addEventListener("wheel", e => { e.preventDefault(); this.zoom(Math.exp(e.deltaY * .001)); }, {passive: false});
  }
  program(...sources) {
    const gl = this.gl, program = gl.createProgram();
    sources.forEach((source, i) => {
      const shader = gl.createShader(i ? gl.FRAGMENT_SHADER : gl.VERTEX_SHADER);
      gl.shaderSource(shader, source); gl.compileShader(shader); gl.attachShader(program, shader);
    });
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    return program;
  }
  zoom(k) { this.range = Math.max(.6, Math.min(60, this.range * k)); this.draw(); }
  pan(dx, dy) {
    const k = this.range / this.canvas.clientHeight * 1.25, c = Math.cos(this.yaw), s = Math.sin(this.yaw), up = Math.sin(this.tilt);
    this.center[0] += (s * dx - c * up * dy) * k;
    this.center[1] += (-c * dx - s * up * dy) * k;
    this.center[2] += Math.cos(this.tilt) * dy * k;
  }
  /** 双击处最靠前的表面成为新的旋转中心，并靠近一些。 */
  aim(x, y) {
    if (!this.spots) return;
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight, m = this.matrix(w / h), {xyz, low, size} = this.spots;
    let best = null, near = Infinity;
    for (let i = 0; i < xyz.length; i += 16) {
      const p = [0, 1, 2].map(k => low[k] + xyz[i + k] / 65535 * size[k]);
      const [a, b, , d] = [0, 1, 2, 3].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
      if (d > 0 && d < near && Math.hypot((a / d + 1) * w / 2 - x, (1 - b / d) * h / 2 - y) < 6) { near = d; best = p; }
    }
    if (best) { this.center = best; this.range = Math.max(1.2, this.range * .55); this.draw(); }
  }
  frame() {
    const [x0, y0, x1, y1] = this.box || [-4, -4, 4, 4];
    this.center = [(x0 + x1) / 2, (y0 + y1) / 2, .3]; this.range = Math.max(4, Math.hypot(x1 - x0, y1 - y0) * 1.02);
    this.draw();
  }
  load(points) {
    if (!this.gl) return;
    const gl = this.gl, data = new Float32Array(points.length * 6);
    points.forEach((p, i) => data.set([p[0], p[1], p[2], p[3] / 255, p[4] / 255, p[5] / 255], i * 6));
    this.count = points.length;
    gl.bindVertexArray(this.points); gl.bindBuffer(gl.ARRAY_BUFFER, this.pointData); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    for (const i of [0, 1]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, i * 12); }
    if (points.length && !this.faces) {
      const range = k => { const v = points.map(p => p[k]).sort((a, b) => a - b); return [v[Math.floor(v.length * .02)], v[Math.floor(v.length * .98)]]; };
      const [x, y] = [range(0), range(1)];
      this.box = [x[0], y[0], x[1], y[1]];
    }
  }
  /** buffer 的格式见 fuse.py 的 export；photo 是解码好的纹理。传 null 清空。 */
  dress(buffer, photo) {
    this.faces = 0; this.spots = null;
    const gl = this.gl;
    if (!gl || !buffer) return;
    const head = new DataView(buffer);
    if (new TextDecoder().decode(new Uint8Array(buffer, 0, 4)) !== "RUA1") throw new Error("三维模型格式不对");
    const [n, faces, k, cols] = [4, 8, 12, 16].map(at => head.getUint32(at, true)), at = i => head.getFloat32(20 + i * 4, true);
    const low = [at(0), at(1), at(2)], size = [at(3), at(4), at(5)].map(v => v * 65535);
    const flat = new Uint16Array(n * 3), step = new Uint16Array(buffer.slice(44, 44 + n * 6)), links = new Int32Array(buffer.slice(44 + n * 6));
    for (let axis = 0; axis < 3; axis++) for (let i = 0, v = 0; i < n; i++) flat[i * 3 + axis] = v = (v + step[axis * n + i]) & 65535;
    const xyz = new Uint16Array(faces * 16);                             // 每个角四个数，凑齐四字节对齐
    for (let c = 0; c < 4; c++) for (let q = 0, v = 0; q < faces; q++) {
      v += links[c * faces + q];
      const to = (q * 4 + c) * 4; xyz[to] = flat[v * 3]; xyz[to + 1] = flat[v * 3 + 1]; xyz[to + 2] = flat[v * 3 + 2];
    }
    const index = new Uint32Array(faces * 6);
    for (let q = 0; q < faces; q++) index.set([q * 4, q * 4 + 1, q * 4 + 2, q * 4, q * 4 + 2, q * 4 + 3], q * 6);
    gl.bindVertexArray(this.mesh);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshData); gl.bufferData(gl.ARRAY_BUFFER, xyz, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, true, 8, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshIndex); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW);
    gl.bindTexture(gl.TEXTURE_2D, this.photo);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, photo);
    const most = [0, 0, 1, 0, 2, 0][k] || 0;                             // 小块边长是 2 的幂时才能整齐地缩小
    gl.generateMipmap(gl.TEXTURE_2D);
    for (const [name, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR], [gl.TEXTURE_MAX_LEVEL, most], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                                 [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, name, value);
    this.spots = {xyz, low, size}; this.look = {k, cols, most, sheet: [photo.width, photo.height]};
    this.box = [low[0], low[1], low[0] + size[0], low[1] + size[1]];
    this.faces = faces;
  }
  matrix(aspect) {
    const [cx, cy, cz] = this.center, r = this.range;
    const ct = Math.cos(this.tilt), st = Math.sin(this.tilt);
    const eye = [cx + r * ct * Math.cos(this.yaw), cy + r * ct * Math.sin(this.yaw), cz + r * st];
    const f = [cx - eye[0], cy - eye[1], cz - eye[2]].map(v => v / r);
    const n = Math.hypot(f[0], f[1]), s = [f[1] / n, -f[0] / n, 0];
    const u = [s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]];
    const dot = v => -(v[0] * eye[0] + v[1] * eye[1] + v[2] * eye[2]);
    const near = Math.max(.02, r * .02), far = r * 8 + 20, g = 1.6;
    const row = [[...s, dot(s)].map(v => v * g / aspect), [...u, dot(u)].map(v => v * g),
      [...f, dot(f)].map((v, i) => v * (far + near) / (far - near) - (i === 3 ? 2 * far * near / (far - near) : 0)), [...f, dot(f)]];
    return new Float32Array([0, 1, 2, 3].flatMap(c => row.map(r => r[c])));
  }
  /** 地图坐标 → 画布上的像素；在镜头后面时返回 null。 */
  project([x, y, z]) {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight, m = this.matrix(w / h);
    const [a, b, , d] = [0, 1, 2, 3].map(i => m[i] * x + m[4 + i] * y + m[8 + i] * z + m[12 + i]);
    return d > 0 ? [(a / d + 1) * w / 2, (1 - b / d) * h / 2] : null;
  }
  draw() {
    const gl = this.gl, k = devicePixelRatio || 1, w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!gl || !w) return;
    const W = Math.round(w * k), H = Math.round(h * k);
    if (this.canvas.width !== W) this.canvas.width = W;
    if (this.canvas.height !== H) this.canvas.height = H;
    gl.viewport(0, 0, W, H); gl.clearColor(.039, .043, .051, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
    const m = this.matrix(w / h), at = (program, name) => gl.getUniformLocation(program, name);
    if (this.faces) {
      const p = this.skin, {low, size} = this.spots, {k: tile, cols, most, sheet} = this.look;
      gl.useProgram(p); gl.enable(gl.CULL_FACE);                         // 背面不画，从屋外能直接看进屋里
      gl.uniformMatrix4fv(at(p, "m"), false, m); gl.uniform3fv(at(p, "low"), low); gl.uniform3fv(at(p, "size"), size);
      gl.uniform2i(at(p, "tile"), tile, cols); gl.uniform2fv(at(p, "sheet"), sheet); gl.uniform1f(at(p, "most"), most);
      gl.bindTexture(gl.TEXTURE_2D, this.photo); gl.bindVertexArray(this.mesh);
      gl.drawElements(gl.TRIANGLES, this.faces * 6, gl.UNSIGNED_INT, 0); gl.disable(gl.CULL_FACE);
    }
    if (this.count) {
      gl.useProgram(this.dots); gl.uniformMatrix4fv(at(this.dots, "m"), false, m); gl.uniform1f(at(this.dots, "s"), 22 * k);
      gl.bindVertexArray(this.points); gl.drawArrays(gl.POINTS, 0, this.count);
    }
    this.onview?.();
  }
}
