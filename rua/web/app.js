const $ = id => document.getElementById(id);
const TOKEN = document.querySelector("meta[name=rua-token]").content;
const make = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
};
const meters = v => v < 10 ? v.toFixed(1) : Math.round(v);
let state = null, last = 0, source = null, mode = "map", picked = null;

async function post(path, body = {}) {
  const reply = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json", "X-RUA": TOKEN},
                                   body: JSON.stringify(body)});
  if (reply.status === 403) throw new Error("控制台服务已重启，请刷新页面");
  const value = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(value.error || "请求失败（" + reply.status + "）");
  return value;
}
const act = (path, body) => post(path, body).catch(error => line("error", error.message));

/* 对话与执行记录 ------------------------------------------------------- */

const log = $("log"), tools = new Map();

// 只有人往上翻时才不再跟随。连续追加内容也会触发 scroll，不能据此判断人在翻看
let pinned = true, seenTop = 0;
log.addEventListener("scroll", () => {
  const low = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
  if (low || log.scrollTop < seenTop - 2) pinned = low;
  seenTop = log.scrollTop;
  $("latest").hidden = pinned;
});
function newest() { if (pinned) log.scrollTop = log.scrollHeight; }
new ResizeObserver(newest).observe(log);
$("latest").onclick = () => { pinned = true; newest(); };

function add(node) {
  $("intro").hidden = true;
  if (!log.contains(node)) log.append(node);
  newest();
  return node;
}
const line = (cls, text) => add(make("li", cls, text));

const TITLES = {get_state: "查看状态", look: "拍照", start_scan: "开始建图", mark_place: "标记地点", walk: "短距离移动",
  finish_scan: "保存地图并定位", locate: "重新定位", reconstruct: "三维重建并识别物体", find_object: "查找物体", view_map: "看地图",
  go_to: "前往", confirm_standing: "确认站稳", gesture: "做动作", stop: "停止",
  set_light: "机头灯", set_avoidance: "原厂避障", robot_status: "查看设备状态",
  plan: "更新计划", name_room: "命名房间", explore: "自主探索", finish_task: "核对任务结果"};
function titleOf(event) {
  const args = event.args || {};
  if (event.name === "go_to") return args.purpose === "view" ? "远处拍照核对" : "导航到目标";
  if (event.name === "explore") return args.room ? "探索 " + args.room : "探索周围环境";
  return (TITLES[event.name] || event.title || event.name || "执行中") + (args.query ? "：" + args.query : args.place ? "：" + args.place : "");
}
function toolRow(event) {
  let row = tools.get(event.call);
  if (!row) {
    row = {node: make("li", "tool run"), head: make("div"), text: make("p"), bar: make("progress"), shots: make("div", "shots")};
    row.title = make("b", "", titleOf(event));
    row.time = make("time");
    row.head.append(row.title, row.time);
    row.bar.max = 1; row.bar.hidden = true;
    row.seen = make("ol", "seen");
    row.node.append(row.head, row.text, row.bar, row.seen, row.shots);
    tools.set(event.call, row);
  }
  return row;
}

function picture(id, alt) {
  const img = make("img");
  img.src = "/api/image/" + id + ".jpg"; img.alt = alt; img.loading = "lazy"; img.tabIndex = 0;
  img.onclick = () => enlarge(img.src);
  img.onkeydown = k => { if (k.key === "Enter") enlarge(img.src); };
  return img;
}
/** 执行途中大模型自己看到的画面和当时的判断，记在这一步下面。 */
function noticed(event, cls, label, text) {
  const row = toolRow(event), item = make("li", cls), words = make("p");
  words.append(make("b", "", label), text);
  item.append(picture(event.image, label), words);
  row.seen.append(item);
  row.seen.scrollTop = row.seen.scrollHeight;
  add(row.node);
}

const spell = s => s < 60 ? Math.round(s) + " 秒" : Math.floor(s / 60) + " 分 " + Math.round(s % 60) + " 秒";
let task = null;                          // 正在执行的这句话：它在对话里的位置和开始时刻

/** 任务结束后把中间步骤收成一行，留下问题、结论、报错和最后核对的照片。步骤少就不收。 */
function fold(end) {
  const {node, at} = task || {};
  task = null;
  if (!node) return;
  const after = [];
  for (let n = node.nextSibling; n; n = n.nextSibling) after.push(n);
  const calls = after.filter(n => n.classList.contains("tool"));
  if (calls.length < 3) return;
  const last = calls.at(-1), failed = calls.filter(n => n.classList.contains("fail")).length;
  const box = make("li", "steps"), details = make("details"), list = make("ol");
  details.append(make("summary", "", `过程 ${calls.length} 步${failed ? `，其中 ${failed} 步没成功` : ""}，用时 ${spell(end - at)}`), list);
  box.append(details);
  node.after(box);
  list.append(...after.slice(0, after.indexOf(last) + 1).filter(n => !n.classList.contains("error")));
  const shots = last.querySelector(".shots");
  if (shots?.children.length) { const proof = make("li", "proof"); proof.append(shots); log.append(proof); }
  newest();
}

const handlers = {
  draft(e) {
    if (!task) return;
    if (task.draft == null) task.draft = line("note", "");
    task.draft.textContent += e.text;
  },
  draft_end() { if (task?.draft) { task.draft.remove(); task.draft = null; } },
  user(e) { task = {at: e.t, node: line("user", e.text)}; clock(); },
  cleared() {
    log.replaceChildren(); tools.clear(); task = null; pinned = true;
    $("intro").hidden = false; $("latest").hidden = true;
    showCard(null);
  },
  say: e => line("say", e.text),
  note(e) { touring(false); line("note", e.text); },
  error(e) { touring(false); line("error", e.text); },
  tool_start: e => add(toolRow(e).node),
  tool_progress(e) {
    const row = toolRow(e);
    row.text.textContent = e.text || "";
    row.bar.hidden = e.ratio == null;
    if (e.ratio != null) row.bar.value = e.ratio;
    add(row.node);
  },
  tool_end(e) {
    const row = toolRow(e);
    row.node.className = "tool " + (e.ok ? "ok" : "fail");
    row.text.textContent = e.summary || "";
    row.time.textContent = e.ms >= 1000 ? (e.ms / 1000).toFixed(1) + " 秒" : "";
    row.bar.hidden = true;
    row.shots.append(...(e.images || []).map(id => picture(id, "这一步拍到的画面")));
    add(row.node);
  },
  glance: e => noticed(e, e.stop ? "halt" : "", e.stop ? "叫停" : "途中看到", e.text),
  review: e => noticed(e, "", e.enough ? "看地图：视角够了" : `看地图：还要去 ${e.spots.length} 处补拍`, e.text),
  approval: e => showApproval(e),
  approval_done: () => showApproval(null),
  state: e => apply(e.state),
  done(e) { fold(e.t); clock(); },
};

let saying = 0;
function toast(text, bad, wait = 5000) {
  $("toast").textContent = text; $("toast").className = bad ? "bad" : ""; $("toast").hidden = false;
  clearTimeout(saying); saying = setTimeout(() => { $("toast").hidden = true; }, wait);
}
function clock() {
  $("talk-title").textContent = !state?.agent.busy ? "对话"
    : task ? "正在执行 " + spell(Math.max(0, Date.now() / 1000 - task.at)) : "正在执行";
}
setInterval(clock, 1000);

function enlarge(src) {
  const box = make("dialog"), img = make("img");
  img.src = src; img.alt = "放大的画面"; box.append(img); document.body.append(box);
  box.onclick = () => box.close(); box.onclose = () => box.remove(); box.showModal();
}

function listen() {
  source = new EventSource("/api/events?since=" + last);
  source.onmessage = message => {
    const event = JSON.parse(message.data);
    if (event.seq != null) { if (event.seq <= last) return; last = event.seq; }
    (handlers[event.type] || (() => {}))(event);
  };
  source.onerror = () => {
    source.close();
    status("控制台服务没有响应，正在重连", "bad");
    setTimeout(listen, 1500);
  };
  source.onopen = refresh;
}

async function refresh() {
  try { apply(await (await fetch("/api/state")).json()); } catch { /* 由 onerror 重连 */ }
}

/* 确认 ----------------------------------------------------------------- */

let approval = null, expires = 0;

function showApproval(next) {
  if (next && approval && next.id === approval.id) return;
  approval = next;
  $("approval").hidden = !next;
  if (next) {
    $("approval-title").textContent = next.title;
    $("approval-detail").textContent = next.detail || "";
    $("approval-task").checked = false;
    expires = Date.now() + (next.expires_in || 0) * 1000;
    $("approve").disabled = $("refuse").disabled = false;
    setMode("map");
  }
  draw();
}
function answer(ok) {
  if (!approval) return;
  $("approve").disabled = $("refuse").disabled = true;
  act("/api/approve", {id: approval.id, ok, scope: $("approval-task").checked ? "task" : "once"});
}
$("approve").onclick = () => answer(true);
$("refuse").onclick = () => answer(false);
setInterval(() => {
  if (approval) $("approval-left").textContent = Math.max(0, Math.round((expires - Date.now()) / 1000)) + " 秒后按拒绝处理";
}, 500);

/* 状态 ----------------------------------------------------------------- */

function status(text, cls) { $("status").textContent = text; $("status").className = cls; }

function apply(next) {
  if (!next) return;
  const before = state;
  if (before?.session && next.session !== before.session) {
    // 服务重新开始时令牌和事件序号都会变。重新取页面，不能向新场景重放旧命令。
    source?.close();
    location.reload();
    return;
  }
  state = next;
  const {robot, agent, scan, scene} = next;
  $("tab-cloud").hidden = !next.reconstruction_enabled && !scene?.recon;
  if ($("tab-cloud").hidden && mode === "cloud") setMode("map");
  if (!before && next.layout_ui?.guide.length) {
    world.reset(next.layout_ui.overview);
    $("guide").replaceChildren(...next.layout_ui.guide
      .map(text => make("li", "", text)));
  } else if (!before && !next.autonomous) {
    $("guide").replaceChildren(...["开始建图后，带它走一遍。", "走完后让它保存地图。", "告诉它要去的物体或地点。"]
      .map(text => make("li", "", text)));
  }
  const plan = next.plan;
  $("plan").hidden = !plan || !agent.busy;
  if (plan && JSON.stringify(plan) !== JSON.stringify(before?.plan)) {
    $("plan-title").textContent = `任务计划 · ${plan.done} / ${plan.steps.length}`;
    $("steps").replaceChildren(...plan.steps.map((step, i) =>
      make("li", i < plan.done ? "complete" : i === plan.done ? "current" : "", step)));
    $("steps").querySelector(".current")?.scrollIntoView({block: "nearest"});
  }
  $("name").textContent = robot.name || "Go2";
  $("sim").hidden = false;                                         // 真狗和仿真共用一个网址，要一眼分得清
  $("sim").textContent = !next.sim ? "真狗" : next.layout_ui?.label || "模拟";
  const locked = robot.online && !robot.motion_enabled && robot.motion_reason;
  status((robot.online ? robot.state_text : "未连接") + (locked ? " · " + locked : ""), !robot.online || robot.state === "fault" || robot.state === "stop-unconfirmed" ? "bad"
    : robot.state === "navigating" ? "moving" : "on");
  const cell = (id, text, warn) => { $(id).textContent = text; $(id).className = warn ? "warn" : ""; };
  cell("battery", robot.battery == null ? "–" : Math.round(robot.battery) + "%", robot.battery != null && robot.battery < 20);
  cell("located", robot.located ? "已定位" : scan ? "建图中" : "未定位", !robot.located && !scan);
  cell("lock", robot.motion_enabled ? "已解锁" : "锁定", !robot.motion_enabled);
  cell("posture", {standing:"站立", sitting:"坐着", lying:"趴着"}[robot.posture] || "未知");
  cell("light", robot.light == null ? "未知" : robot.light ? robot.light + " 级" : "关");
  cell("avoid", robot.avoid == null ? "未知" : robot.avoid ? "开" : "关", robot.avoid === false);
  const toggle = (id, label) => { $(id).dataset.command = label; $(id).textContent = label; };
  toggle("light-button", robot.light ? "关灯" : "开灯");
  toggle("avoid-button", robot.avoid ? "关闭避障" : "打开避障");
  for (const button of $("device-actions").children)
    button.disabled = !robot.online || (button.id !== "light-button" && (agent.busy || !!scan));
  $("control").parentNode.hidden = robot.control === "mine";      // 只有经 App 网关时操控权才会在别人手里
  cell("control", {taken: "其他人", free: "空闲"}[robot.control] || "–", robot.control === "taken");
  const alerts = [robot.error, agent.error].filter(Boolean);
  $("alert").hidden = !alerts.length;
  $("alert").textContent = alerts.join("\n");
  $("model").textContent = agent.model ? "模型 " + agent.model : "";
  $("send").disabled = !agent.ready;
  $("send").textContent = "发送";
  $("text").placeholder = agent.busy ? (state.sim && state.goal ? "可改去明确地点、调灯或说停" : "可调灯或说停") : "告诉它要做什么";
  clock();
  $("card-go").disabled = agent.busy || !agent.ready;
  $("scan").hidden = !scan;
  if (!scan && tour) touring(false);
  if (scan) {
    $("scan-text").textContent = `${scan.frames} 张关键帧 · ${meters(scan.distance)} m · ${Math.round(scan.elapsed)} 秒`;
    $("walk").hidden = !next.sim || agent.busy || !!next.layout_ui?.guide.length;
  }
  showApproval(next.approval);
  hints();
  if (scene?.map && !scan && (before?.scan || before?.scene?.id !== scene.id || before?.scene?.map !== scene.map)) loadFloor();
  if (!scene && before && before.scene) { floor = bounds = null; cloudKey = ""; cloud.dress(null); cloud.load([]); cloud.draw(); }
  if (mode === "cloud") { loadCloud(); cloud.onview(); }
  if (scan && !(before && before.scan)) { floor = null; bounds = null; live = null; }
  if (next.sim && !world.asked) world.find(next.view_port);
  caption(); draw();
}

const RETURN = "把狗放回起点并定位";
function hints() {
  const list = [], free = state.robot.motion_enabled;            // 锁着的时候不推荐要走动的话
  let urgent = 0;                         // 前几条不做，别的就做不了
  if (!state.agent.busy && state.agent.ready && !state.scan) {
    if (!state.scene) list.push(state.layout_ui?.guide[0] ||
      (state.autonomous && free ? "自己探索一下周围" : "开始建图，我带你走一遍"));
    else {
      const rooms = state.scene.rooms || [];
      const unexplored = rooms.find(r => !r.explored && r.name);
      if (!state.robot.located) list.push(state.sim ? RETURN : "在上次停下的位置重新定位");
      if (state.reconstruction_enabled && state.scene.waiting) list.push("重建新采集的画面");
      urgent = list.length;
      if (unexplored && free) list.push(`去看看 ${unexplored.name} 房间里有什么`);
      const all = state.scene.objects;
      const single = all.filter(o => o.certain && all.filter(p => p.label === o.label).length === 1);
      const first = all.find(o => o.label.includes("电脑") && rooms.some(r => r.id === o.room && r.name === (state.layout_ui?.preferred || "A"))) ||
                    single.find(o => o.label.includes("电脑")) || single[0] || all[0];
      if (first && free) list.push(nearby(first));
      list.push("这里有哪些东西？");
    }
    list.push("你现在能看到什么？");
  } else if (state.scan && !state.agent.busy && !tour) list.push(state.reconstruction_enabled ? "走完了，保存并重建" : "走完了，保存地图");
  const key = list.join("|");
  if ($("hints").dataset.key === key) return;
  $("hints").dataset.key = key;
  $("hints").replaceChildren(...list.map((text, i) => {
    const button = make("button", i < urgent ? "primary" : "", text);
    button.type = "button"; button.onclick = () => text === RETURN ? reset("home") : send(text);
    return button;
  }));
}

function caption() {
  const scene = state && state.scene;
  $("pending-filter").hidden = mode !== "map" || !scene?.pending?.length || !!state?.scan;
  $("pending-total").textContent = scene?.pending?.length || "";
  let text = "";
  if (scene && !state.scan) {
    text = `${scene.label} · 标出 ${scene.objects.length} 处物体`;
    if (scene.rooms?.length) text += ` · 已探索 ${scene.rooms.filter(r => r.explored).length}/${scene.rooms.length} 个区域`;
    const r = scene.recon;
    if (r && mode === "cloud") text += "\n" + (r.method === "vggt" ? "VGGT 重建" : "雷达投影，未使用 VGGT")
      + (r.mesh ? ` · ${r.photos} 张照片融合` : ` · 本次 ${r.frames} 帧`)
      + (r.residual_m != null ? ` · 与雷达相差 ${(r.residual_m * 1000).toFixed(0)} mm` : "")
      + (r.slam_frames ? `\n其中 ${r.slam_frames} 张没能精确对齐` : "")
      + (r.mesh && r.wide < 640 ? "\n这次没能用原图精修，细节会粗一些" : "");
    if (mode === "cloud" && loading) text += "\n正在加载三维模型…";
  }
  if (mode === "world") text = "仿真里的真实情况，智能体看不到这个视角";
  $("caption").textContent = text;
  $("caption").className = mode === "world" ? "on-picture" : "";
  const nothing = mode === "world" ? false : mode === "map" ? !(scene || (state && state.scan)) : !(scene && scene.recon);
  $("empty").hidden = !nothing;
  $("empty").textContent = mode === "map" ? "建图时，这里会显示雷达点云和行走轨迹。" : "完成重建后，这里会显示贴着照片的三维模型。";
}

/* 平面图 --------------------------------------------------------------- */

const map = $("map"), pen = map.getContext("2d");
let labels = [], named = [], hover = null;
let floor = null, live = null, bounds = null, view = {x: 0, y: 0, k: 40}, hits = [];

async function loadFloor() {
  const reply = await fetch("/api/floorplan");
  if (!reply.ok) return;
  const plan = await reply.json();
  const packed = Uint8Array.from(atob(plan.cells), c => c.charCodeAt(0));
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  const cells = new Uint8Array(await new Response(stream).arrayBuffer());
  const image = new ImageData(plan.width, plan.height);
  const palette = [[0, 0, 0, 0], [40, 46, 53, 255], [128, 136, 145, 255], [236, 238, 240, 255]];
  for (let row = 0; row < plan.height; row++) for (let col = 0; col < plan.width; col++)
    image.data.set(palette[cells[row * plan.width + col]] || palette[0], ((plan.height - 1 - row) * plan.width + col) * 4);
  const canvas = document.createElement("canvas");
  canvas.width = plan.width; canvas.height = plan.height;
  canvas.getContext("2d").putImageData(image, 0, 0);
  const w = plan.width * plan.resolution, h = plan.height * plan.resolution;
  floor = {canvas, x: plan.origin[0], y: plan.origin[1], w, h};
  bounds = [floor.x, floor.y, floor.x + w, floor.y + h];
  fit();
}

function fit() {
  if (!bounds) return;
  // 上方让出标题，下方让出相机小窗
  const top = 104, bottom = $("camera").offsetHeight + 40;
  const w = map.clientWidth - 48, h = map.clientHeight - top - bottom, [x0, y0, x1, y1] = bounds;
  view.k = Math.max(8, Math.min(w / (x1 - x0 + .4), h / (y1 - y0 + .4), 160));
  view.x = (x0 + x1) / 2; view.y = (y0 + y1) / 2 + (top - bottom) / 2 / view.k;
  draw();
}
const at = (x, y) => [map.clientWidth / 2 + (x - view.x) * view.k, map.clientHeight / 2 - (y - view.y) * view.k];

function draw() {
  if (!state || mode !== "map") return;
  const w = map.clientWidth, h = map.clientHeight, k = devicePixelRatio || 1;
  if (map.width !== Math.round(w * k)) map.width = Math.round(w * k);
  if (map.height !== Math.round(h * k)) map.height = Math.round(h * k);
  pen.setTransform(k, 0, 0, k, 0, 0);
  pen.clearRect(0, 0, w, h);
  pen.strokeStyle = "rgba(255,255,255,.05)"; pen.lineWidth = 1; pen.beginPath();
  for (let x = Math.floor(view.x - w / 2 / view.k); x < view.x + w / 2 / view.k; x++) { const [a] = at(x, 0); pen.moveTo(a, 0); pen.lineTo(a, h); }
  for (let y = Math.floor(view.y - h / 2 / view.k); y < view.y + h / 2 / view.k; y++) { const [, b] = at(0, y); pen.moveTo(0, b); pen.lineTo(w, b); }
  pen.stroke();
  if (floor && !state.scan) {
    const [x, y] = at(floor.x, floor.y + floor.h);
    pen.imageSmoothingEnabled = false;
    pen.drawImage(floor.canvas, x, y, floor.w * view.k, floor.h * view.k);
  }
  if (state.scan && live) {
    pen.fillStyle = "rgba(200,206,212,.55)";
    for (const [x, y] of live.points) { const [a, b] = at(x, y); pen.fillRect(a, b, 2, 2); }
    stroke(live.trail, "#c8f03c", []);
  }
  hits = []; labels = []; named = [];
  const scene = state.scan ? null : state.scene;
  const plan = approval && approval.path ? approval : state.goal;
  if (plan && plan.path) {
    stroke(plan.path, "#c8f03c", approval ? [7, 6] : []);
    const [x, y] = at(...plan.target);
    pen.strokeStyle = "#c8f03c"; pen.lineWidth = 2; pen.beginPath(); pen.arc(x, y, 9, 0, 7); pen.stroke();
  }
  if (scene) {
    for (const d of scene.doors || []) {
      const dx = Math.sin(d.yaw)*d.width/2, dy = Math.cos(d.yaw)*d.width/2;
      stroke([[d.x-dx,d.y+dy],[d.x+dx,d.y-dy]], "#e0ac5c", [3,3]);
    }
    for (const r of scene.rooms || []) mark(r, "#65dfc7", roomName(r) + (r.explored ? "" : r.partial ? " · 只看了一部分" : " · 未探索"), r.explored, "room");
    const shown = $("show-pending").checked ? scene.objects.concat(scene.pending || []) : scene.objects;
    for (const item of [...shown, ...scene.places]) { const [x, y] = at(item.x, item.y); labels.push([x - 8, y - 8, x + 8, y + 8]); }
    for (const p of scene.places) mark(p, "#a2a8af", p.name, true, "place");
    for (const o of [...shown].sort((a, b) => Number(!!a.pending)-Number(!!b.pending) || b.views - a.views))
      mark(o, o.pending ? "#daa556" : "#62b6ff", o.label + (o.pending ? " · 待核实" : ""), !o.pending, "object");
  }
  const pose = state.robot.pose;
  if (pose && (scene || state.scan)) {
    const [x, y] = at(pose[0], pose[1]);
    pen.save(); pen.translate(x, y); pen.rotate(-pose[2]);
    pen.fillStyle = "#c8f03c"; pen.strokeStyle = "#0a0b0d"; pen.lineWidth = 2;
    pen.beginPath(); pen.moveTo(14, 0); pen.lineTo(-9, 9); pen.lineTo(-5, 0); pen.lineTo(-9, -9); pen.closePath(); pen.fill(); pen.stroke();
    pen.restore();
  }
  const over = hover && hits.find(h => h.kind + h.item.id === hover);
  if (over) {
    pen.strokeStyle = "#f3f4f5"; pen.lineWidth = 2; pen.beginPath(); pen.arc(over.x, over.y, 10, 0, 7); pen.stroke();
    tag(over.text, over.x - pen.measureText(over.text).width / 2, over.y - 17, "#f3f4f5", "#0a0b0d");
  }
}
function tag(text, x, y, back, ink) {
  const w = pen.measureText(text).width;
  pen.fillStyle = back; pen.beginPath(); pen.roundRect(x - 5, y - 13, w + 10, 18, 5); pen.fill();
  pen.fillStyle = ink; pen.fillText(text, x, y);
}
function stroke(points, color, dash) {
  if (!points || points.length < 2) return;
  pen.strokeStyle = color; pen.lineWidth = 2.5; pen.setLineDash(dash); pen.beginPath();
  points.forEach((p, i) => pen[i ? "lineTo" : "moveTo"](...at(p[0], p[1])));
  pen.stroke(); pen.setLineDash([]);
}
function mark(item, color, text, solid, kind) {
  const [x, y] = at(item.x, item.y);
  pen.fillStyle = pen.strokeStyle = color; pen.lineWidth = 2;
  pen.beginPath(); pen.arc(x, y, kind === "place" ? 4 : 6, 0, 7);
  if (solid) pen.fill(); else pen.stroke();
  hits.push({x, y, item, kind, text});
  pen.font = "12px -apple-system,PingFang SC,sans-serif"; pen.textAlign = "left";
  // 没确认的、旁边已经写过同一个名字的，只留圆点，指上去再显示。放大到看得开时都写
  if (kind === "object" && view.k < 130) {
    if (!solid || named.some(([name, a, b]) => name === text && Math.hypot(a - item.x, b - item.y) < 1.2)) return;
    named.push([text, item.x, item.y]);
  }
  // 依次试下、上、右、左，避开其他标记和文字；都放不下就只留圆点，点开可看
  const w = pen.measureText(text).width;
  for (const [a, b] of [[x - w / 2, y + 24], [x - w / 2, y - 15], [x + 16, y + 4], [x - w - 16, y + 4]]) {
    const box = [a - 5, b - 13, a + w + 5, b + 5];
    if (labels.some(o => o[0] < box[2] && o[2] > box[0] && o[1] < box[3] && o[3] > box[1])) continue;
    labels.push(box);
    tag(text, a, b, "rgba(10,11,13,.82)", "#f3f4f5");
    break;
  }
}

let drag = null;
map.addEventListener("pointerdown", e => { drag = {x: e.clientX, y: e.clientY, moved: 0}; map.setPointerCapture(e.pointerId); });
const nearest = e => {
  const box = map.getBoundingClientRect(), far = h => Math.hypot(h.x - e.clientX + box.left, h.y - e.clientY + box.top);
  return hits.filter(h => far(h) < 20).sort((a, b) => far(a) - far(b))[0];
};
function point(hit) {
  const next = hit ? hit.kind + hit.item.id : null;
  if (next === hover) return;
  hover = next; map.style.cursor = hit ? "pointer" : ""; draw();
}
map.addEventListener("pointerleave", () => point(null));
map.addEventListener("pointermove", e => {
  if (!drag) return point(nearest(e));
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.moved += Math.abs(dx) + Math.abs(dy);
  view.x -= dx / view.k; view.y += dy / view.k;
  drag.x = e.clientX; drag.y = e.clientY; draw();
});
map.addEventListener("pointerup", e => {
  const click = drag && drag.moved < 5; drag = null;
  if (click) showCard(nearest(e));
});
map.addEventListener("wheel", e => { e.preventDefault(); zoom(Math.exp(-e.deltaY * .001)); }, {passive: false});
function zoom(factor) {
  if (mode === "cloud") return cloud.zoom(1 / factor);
  if (mode === "world") return world.zoom(1 / factor);
  view.k = Math.max(4, Math.min(400, view.k * factor)); draw();
}
$("zoom-in").onclick = () => zoom(1.3);
$("zoom-out").onclick = () => zoom(1 / 1.3);
$("fit").onclick = () => mode === "map" ? fit() : mode === "world" ? world.reset() : cloud.frame();

function roomName(room) { return room.name || room.id; }
function nearby(item) {
  const room = state.scene.rooms?.find(r => r.id === item.room)?.name || "";
  const same = state.scene.objects.filter(o => o.label === item.label && o.room === item.room);
  const where = room && (/^\w/.test(room) ? " " : "") + room + (/[房室厅廊间]$/.test(room) ? "的" : " 房间的");
  return `帮我到${where}${item.label}${same.length > 1 ? "（" + item.id + "）" : ""}旁边`;
}
function showCard(hit) {
  picked = hit || null;
  $("card").hidden = !hit;
  if (!hit) return;
  const {item, kind} = hit, object = kind === "object";
  $("card-title").textContent = object ? item.label : roomName(item);
  $("card-go").textContent = "让它过去";
  picked = {...hit, scene: state.scene.id, map: state.scene.map, revision: state.scene.revision};
  $("card-text").textContent = kind === "room" ? `${item.area} m² · ${item.explored ? "已探索" : item.partial ? "只看了一部分" : "尚未探索"}`
    : `位置 ${item.x.toFixed(2)}, ${item.y.toFixed(2)} m`
    + (object ? `，离地 ${item.height_m.toFixed(2)} m\n${item.certain ? `在 ${item.views} 张画面里看到` : "位置还不确定，去之前会先核对"}` : "");
  const evidence = object && item.image;
  if (object && item.pending && item.reason) $("card-text").textContent += "\n待核实 · " + item.reason;
  $("card-evidence").hidden = !evidence;
  if (evidence) {
    $("card-image").src = "/api/image/" + item.image + ".jpg";
    $("card-image").alt = item.label + "的依据照片";
    const [x0, y0, x1, y1] = item.box || [0, 0, 0, 0];
    Object.assign($("card-box").style, {left: x0 * 100 + "%", top: y0 * 100 + "%", width: (x1 - x0) * 100 + "%", height: (y1 - y0) * 100 + "%"});
  }
}
$("card-close").onclick = () => showCard(null);
$("show-pending").onchange = () => { showCard(null); draw(); };
$("card-go").onclick = () => {
  const p = picked; showCard(null);
  if (!p) return;
  if ($("send").disabled) return toast("当前忙或尚未就绪，请稍后再试");
  act("/api/navigate", {id: p.item.id, kind: p.kind, scene: p.scene, map: p.map, revision: p.revision});
};

/* MuJoCo 仿真的旁观视角，由仿真进程自己的端口提供；轻量模拟没有它，就不显示这个标签 ---- */

const world = {
  url: `http://${location.hostname}:18871/view.jpg`, asked: false, busy: false, az: 150, el: -24, d: 3.2,
  find(port) {
    if (port) this.url = `http://${location.hostname}:${port}/view.jpg`;
    this.asked = true;
    const probe = new Image();
    probe.onload = () => { $("tab-world").hidden = false; };
    probe.src = this.url + "?d=3";
  },
  next() {
    if (mode !== "world" || this.busy) return;
    this.busy = true;
    $("world").src = `${this.url}?az=${this.az.toFixed(1)}&el=${this.el.toFixed(1)}&d=${this.d.toFixed(2)}&overview=${this.overview ? 1 : 0}&t=${Date.now()}`;
  },
  loaded(wait) { this.busy = false; setTimeout(() => this.next(), wait); },
  zoom(factor) { this.d = Math.max(.8, Math.min(20, this.d * factor)); },
  reset(overview = this.overview) {
    this.overview = overview;
    Object.assign(this, overview ? {az: 90, el: -89, d: state?.layout_ui?.distance || 10.6} : {az: 150, el: -24, d: 3.2});
    $("world").classList.toggle("overview", !!overview);
    $("perspective").textContent = overview ? "跟随 Go2" : "俯瞰全屋";
  },
};
$("perspective").onclick = () => world.reset(!world.overview);
$("world").onload = () => world.loaded(40);
$("world").onerror = () => world.loaded(1000);
let orbit = null;
$("world").addEventListener("pointerdown", e => { orbit = [e.clientX, e.clientY]; $("world").setPointerCapture(e.pointerId); });
$("world").addEventListener("pointermove", e => {
  if (!orbit) return;
  world.az -= (e.clientX - orbit[0]) * .3;
  world.el = Math.max(-89, Math.min(-3, world.el - (e.clientY - orbit[1]) * .3));
  orbit = [e.clientX, e.clientY];
});
$("world").addEventListener("pointerup", () => { orbit = null; });
$("world").addEventListener("wheel", e => { e.preventDefault(); world.zoom(Math.exp(e.deltaY * .001)); }, {passive: false});

/* 三维 ----------------------------------------------------------------- */

const cloud = new CloudView($("cloud"));
let cloudKey = "", loading = false;

async function loadCloud() {
  const scene = state && state.scene;
  const key = scene && scene.recon ? scene.id + (scene.generation || scene.recon.frames) : "";
  if (!key || key === cloudKey) return;
  const first = !cloudKey.startsWith(scene.id);
  cloudKey = key; loading = true; caption();
  try {
    const get = async path => { const reply = await fetch(path + "?" + encodeURIComponent(key)); if (!reply.ok) throw new Error(); return reply; };
    const info = await (await get("/api/cloud")).json();
    const [mesh, photo] = info.mesh ? await Promise.all([get("/api/mesh.bin").then(r => r.arrayBuffer()),
      get("/api/mesh.webp").then(r => r.blob()).then(b => createImageBitmap(b, {colorSpaceConversion: "none"}))]) : [];
    if (key !== cloudKey) return;
    cloud.dress(mesh, photo); cloud.load(info.points); photo?.close();
    if (first) cloud.frame(); else cloud.draw();
  } catch { if (key === cloudKey) cloudKey = ""; }                       // 下次状态更新时再试
  finally { if (key === cloudKey || !cloudKey) loading = false; caption(); }
}
/* 三维里的标签：狗和物体，跟着视角走。挤在一起时先写看得最清楚的，其余只留小圆点，不挡重建 */
cloud.onview = () => {
  const scene = state && state.scene, pose = state && state.robot.pose;
  const z = scene && scene.objects.length ? Math.min(0, ...scene.objects.map(o => o.z)) : 0;
  const list = mode !== "cloud" || !scene || !scene.recon ? [] : [
    ...(state.robot.located && pose ? [["dog", "Go2", [pose[0], pose[1], z]]] : []),
    ...[...scene.objects].sort((a, b) => b.certain - a.certain || b.views - a.views).map(o => ["object", o.label, [o.x, o.y, o.z]])];
  const box = $("tags"), taken = [];
  while (box.children.length > list.length) box.lastChild.remove();
  list.forEach(([cls, text, point], i) => {
    const node = box.children[i] || box.appendChild(make("span")), spot = cloud.project(point);
    const wide = 26 + [...text].reduce((w, c) => w + (c > "\u2e80" ? 12 : 7), 0);
    const [x, y] = spot || [0, 0], full = spot && !taken.some(([a, b, w]) => a < x + wide && x < a + w && Math.abs(b - y) < 20);
    if (full) taken.push([x, y, wide]);
    node.className = cls + (full ? "" : " bare"); node.textContent = full ? text : ""; node.hidden = !spot;
    if (spot) node.style.transform = `translate(${spot[0]}px, ${spot[1]}px)`;
  });
};
function setMode(next) {
  mode = next;
  $("perspective").hidden = next !== "world";
  $("map").hidden = next !== "map"; $("cloud").hidden = next !== "cloud"; $("world").hidden = next !== "world";
  for (const name of ["map", "cloud", "world"]) $("tab-" + name).setAttribute("aria-selected", next === name);
  if (next === "world") { showCard(null); world.next(); }
  if (next === "cloud") { showCard(null); loadCloud(); cloud.draw(); } else { cloud.onview(); draw(); }
  caption();
}
$("tab-map").onclick = () => setMode("map");
$("tab-cloud").onclick = () => setMode("cloud");
$("tab-world").onclick = () => setMode("world");
new ResizeObserver(() => { draw(); if (mode === "cloud") cloud.draw(); }).observe(map.parentNode);

/* 相机与采集画面 -------------------------------------------------------- */

async function watch() {
  try {
    const reply = await fetch("/api/camera.jpg", {cache: "no-store"});
    if (!reply.ok) throw new Error();
    const old = $("view").src;
    $("view").src = URL.createObjectURL(await reply.blob());
    if (old.startsWith("blob:")) URL.revokeObjectURL(old);
    $("view").hidden = false; $("view-note").textContent = "头部相机";
  } catch {
    $("view").hidden = true; $("view-note").textContent = "没有新画面";
  }
  setTimeout(watch, document.hidden ? 2000 : 250);
}
async function follow() {
  if (state && state.scan) try {
    const reply = await fetch("/api/live");
    if (reply.ok) {
      live = await reply.json();
      if (live.points.length > 50) {
        const xs = live.points.map(p => p[0]).sort((a, b) => a - b), ys = live.points.map(p => p[1]).sort((a, b) => a - b);
        const cut = v => [v[Math.floor(v.length * .01)], v[Math.floor(v.length * .99)]];
        const [x0, x1] = cut(xs), [y0, y1] = cut(ys), first = !bounds;
        const grown = first || x0 < bounds[0] - .5 || y0 < bounds[1] - .5 || x1 > bounds[2] + .5 || y1 > bounds[3] + .5;
        if (grown) { bounds = [x0, y0, x1, y1]; if (!drag) fit(); }
      }
      draw();
    }
  } catch { /* 下一轮再试 */ }
  setTimeout(follow, 700);
}

/* 输入 ----------------------------------------------------------------- */

$("device-actions").onclick = e => {
  const text = e.target.dataset.command;
  if (text && !e.target.disabled) act("/api/message", {text});
};
function send(text) {
  text = text.trim();
  if (!text) return;
  if ($("send").disabled) return toast(state?.agent.busy ? "还在执行上一句。要打断请按停止" : "大模型还没就绪，暂时不能发");
  $("text").value = ""; grow();
  act("/api/message", {text});
}
function grow() { $("text").style.height = "auto"; $("text").style.height = $("text").scrollHeight + 2 + "px"; }
$("form").onsubmit = e => { e.preventDefault(); send($("text").value); };
$("text").oninput = grow;
$("text").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send($("text").value); }
};
const stop = () => act("/api/stop");
$("stop").onclick = stop;
let tour = false;
function touring(on) {
  tour = on;
  $("walk").disabled = on; $("walk").textContent = on ? "正在带路" : "模拟带狗走一圈";
  if (state) hints();
}
$("walk").onclick = () => { touring(true); post("/api/sim/walk").catch(error => handlers.error({text: error.message})); };

/* 重新开始 -------------------------------------------------------------- */

const sheet = $("reset");
const busy = () => state?.agent.busy && (toast("狗正在执行任务，先按停止，停稳后再重新开始"), true);

async function reset(what, id) {
  if (busy()) return;
  sheet.close(); showCard(null);
  if (what !== "chat") toast("正在重新开始…", false, 40000);
  try { toast((await post("/api/reset", id ? {what, id} : {what})).text); }
  catch (error) { toast(error.message, true, 9000); }
}
function choice(title, text, verb, go, main) {
  const item = make("li"), button = make("button", main ? "primary" : "", verb);
  button.onclick = go;
  item.append(make("b", "", title), make("p", "", text), button);
  return item;
}
async function choose() {
  if (busy()) return;
  const {sim, scene, scan} = state || {}, spot = state?.layout_ui?.spot || "起点";
  const list = [choice(sim ? "从空地图开始" : "换场地，从空地图开始",
    (sim ? `狗回到${spot}，对话清空。` : "狗不会动，对话清空。") + (scan ? "正在采集、还没保存的地图会丢掉。" : scene ? "现在的地图会收起来，之后能在下面找回。" : ""),
    "重新开始", () => reset("all"), true)];
  if (sim && scene) list.push(choice("只把狗放回起点", `狗回到${spot}并定位好，对话清空，地图和重建都保留。适合反复试导航。`, "放回起点", () => reset("home")));
  $("reset-list").replaceChildren(...list);
  $("shelf").replaceChildren(); $("shelf-title").hidden = true;
  sheet.showModal();
  try {
    const shelf = await (await fetch("/api/scenes")).json();
    $("shelf-title").hidden = !shelf.length;
    $("shelf").replaceChildren(...shelf.map(s => {
      const [, month, day, hour, minute] = s.id.match(/^\d{4}(\d\d)(\d\d)-(\d\d)(\d\d)/) || [];
      return choice(month ? `${+month}月${+day}日 ${hour}:${minute}` : s.label,
        [s.rooms.length ? s.rooms.join("、") + " 房间" : s.label, `${s.objects} 处物体`, `${s.photos} 张照片`].join(" · "), "换回这张", () => reset("scene", s.id));
    }));
  } catch { toast("没能读取以前的地图", true); }
}
$("restart").onclick = choose;
$("new-chat").onclick = () => reset("chat");
$("reset-close").onclick = () => sheet.close();
sheet.onclick = e => { if (e.target === sheet) sheet.close(); };

addEventListener("keydown", e => { if (e.key === "Escape" && !document.querySelector("dialog[open]")) stop(); });

listen(); watch(); follow();
