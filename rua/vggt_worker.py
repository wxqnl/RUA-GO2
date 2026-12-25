"""在独立 Python 环境内执行 VGGT，再把全部照片融合成一个表面。只读取本地权重，不联网。"""
import fcntl
import json
import os
import resource
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def weights(model):
    from huggingface_hub import try_to_load_from_cache

    if Path(model).is_file():
        return model
    for name in ("model.safetensors", "model.pt", "pytorch_model.bin"):
        path = try_to_load_from_cache(model, name)
        if isinstance(path, str) and Path(path).is_file():
            return path
    raise FileNotFoundError("本机未缓存完整的 VGGT 权重")


def queue_up(say):
    """仿真台和真机台可能同时要重建，一张显卡放不下两份，排队一个一个来。进程一退出锁就放开。"""
    lock = open(Path(tempfile.gettempdir()) / ("rua-vggt-%d.lock" % os.getuid()), "w")
    deadline = time.monotonic() + 1800.
    try:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return lock
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("等待同机重建超时")
                say("显卡正在给另一个控制台做重建，排队等它做完", .06, wait=True)
                time.sleep(2)
    except BaseException:
        lock.close()
        raise


def wait_for_memory(cuda, say):
    """外部模型不拿 RUA 的文件锁。显存连分层推理都放不下时先排队，不消耗重试次数。"""
    deadline = time.monotonic() + 1800.
    while True:
        free, total = cuda.mem_get_info()
        if free >= min(2 * 1024**3, total * .8):
            return
        # 父进程负责总超时和取消。直接调用 run 的离线工具也不能无限等待。
        if time.monotonic() >= deadline:
            raise TimeoutError("等待显存超时")
        say("其他程序正在用显卡，剩余 %.1f GB，等待释放显存" % (free / 1024**3), .06, wait=True)
        time.sleep(2)


def load_model(path, device):
    import torch
    from vggt.models.vggt import VGGT

    with open(path, "rb") as f:
        archive = f.read(2) == b"PK"
    if archive:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    else:
        from safetensors.torch import load_file
        state = load_file(path)
    state = {k: v for k, v in state.items() if not k.startswith(("point_head.", "track_head.", "camera_head."))}
    net = VGGT(enable_camera=False, enable_point=False, enable_track=False)
    net.load_state_dict(state, strict=True, assign=True)
    net.eval()
    if device == "cuda" and torch.cuda.mem_get_info()[0] < 5 * 1024**3:
        # 两个仿真台和 vLLM 共用显卡时，连整份 FP32 权重也可能放不下。
        # 顺序执行的 Transformer 层按需上卡，保留联合视野、分辨率和原精度。
        return stream_blocks(net, device)
    return net.to(device)


def stream_blocks(net, device):
    import torch

    class Streamed(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            # 不注册为子模块，否则 net.to 仍会一次搬走全部 CPU 权重。
            object.__setattr__(self, "host", layer)

        def forward(self, *args, **kwargs):
            layer = self.host
            params = {k: p.to(device) for k, p in layer.named_parameters()}
            buffers = {k: b.to(device) for k, b in layer.named_buffers()}
            return torch.func.functional_call(layer, (params, buffers), args, kwargs)

    a = net.aggregator
    for layers in (a.patch_embed.blocks, a.frame_blocks, a.global_blocks):
        for i, block in enumerate(layers):
            layers[i] = Streamed(block)
    return net.eval().to(device)


def infer(request, device, say):
    """逐组推理，把每张照片的原始深度存进缓存。深度只取决于照片，位姿变了也不用重算。"""
    import numpy as np
    import torch
    from PIL import Image

    net = load_model(weights(request["model"]), device)
    groups = np.split(np.arange(len(request["todo"])), request["cuts"])
    with torch.inference_mode():
        for i, group in enumerate(groups):
            say("VGGT 正在推算深度 %d / %d" % (group[-1] + 1, len(request["todo"])), .08 + .3 * i / len(groups))
            frames = []
            for j in group:
                with Image.open(request["todo"][j]["file"]) as image:
                    w, h = 518, max(14, 14 * round(37 * image.height / image.width))
                    frames.append(np.asarray(image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)))
            block = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).to(device, dtype=torch.float32).div_(255)
            # 注意力仍然联合看整组。深度头只用四层特征，不要让其余层占着显存等整组高清解码。
            tokens, start = net.aggregator(block[None])
            used = {layer: tokens[layer] for layer in net.depth_head.intermediate_layer_idx}
            del tokens
            d, c = net.depth_head(used, images=block[None], patch_start_idx=start, frames_chunk_size=1)
            depth, confidence = d[0, :, :, :, 0].cpu().numpy(), c[0].cpu().numpy()
            del d, c, used, block
            if device == "cuda":
                torch.cuda.empty_cache()
            if device == "mps":
                torch.mps.empty_cache()
            for j, d, c in zip(group, depth, confidence):
                if not np.isfinite(d).all() or not (d > 1e-5).any():
                    raise ValueError("VGGT 返回了无效数据")
                file = Path(request["todo"][j]["raw"])
                # 被终止时由父进程连同本次请求目录一起清理，缓存中永远只有写完整的深度。
                part = Path(request["given"]).parent / file.with_suffix(".part").name
                with open(part, "wb") as f:
                    np.savez_compressed(f, depth=d.astype(np.float32), sure=c >= np.quantile(c, .02))
                part.replace(file)


def run(request):
    start = time.monotonic()
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [request["source"], str(Path(here).parent)] + [p for p in sys.path if p != here]
    import torch

    device = request["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device not in ("mps", "cuda", "cpu"):
        raise ValueError("计算设备无效")
    samples, done = [], threading.Event()

    def monitor():
        while not done.wait(.15):
            samples.append(torch.mps.driver_allocated_memory())

    def say(text, ratio, **more):
        print(json.dumps(dict(more, text=text, ratio=ratio)), flush=True)
    with queue_up(say):
        try:
            if device == "cuda":
                wait_for_memory(torch.cuda, say)
            if device == "mps":
                threading.Thread(target=monitor, daemon=True).start()
            return reconstruct(request, device, say, samples, start)
        finally:
            done.set()


def reconstruct(request, device, say, samples, start):
    import numpy as np
    import torch

    if request["todo"]:
        infer(request, device, say)
        if device == "cuda":
            torch.cuda.empty_cache()
    inferred = time.monotonic()
    from rua import fuse

    raw, sure = [], []
    for file in request["raws"]:
        with np.load(file) as data:
            raw.append(data["depth"])
            sure.append(data["sure"])
    with np.load(request["given"]) as given:
        given = dict(given)
    extra = [given.get("extra%d" % i) for i in range(len(raw))]
    measured, report = None, dict(rgbd_pairs=0, rgbd_frames=0)
    if any(request.get("rgbd", [])):
        from rua import rgbd
        color = request.get("d435_color")
        say("用 D435i 出厂外参对齐彩色与深度" if color else "配准 D435i 和机头画面", .38)
        h, w = raw[0].shape
        W, H = request["size"]
        target = given["K"] * [[W / w], [H / h], [1]]
        cache = Path(request["raws"][0]).parent / "rgbd-extrinsic.json"
        measured, report = rgbd.collect(request["rgbd"], request["files"], target, (h, w), (W, H), cache, color)
        say("D435i 配准通过 %d / %d 张" % (report["rgbd_frames"], report["rgbd_pairs"]), .39)
    depth, poses, stats = fuse.build(request["files"], np.stack(raw), np.stack(sure), given["poses"], given["K"], request["size"],
                                     given["lidar"], extra, request["floor_z"], request["out"], device, say, measured=measured)
    stats.update(report)
    if stats["rgbd_used"]:
        stats["scale_from"] = "lidar+rgbd"
    for name, d, pose in zip(request["names"], depth, poses):
        with open(Path(request["out"]) / name, "wb") as f:
            np.savez_compressed(f, depth=d.astype(np.float32), K=given["K"], pose=pose, source="vggt")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    gpu = torch.cuda.max_memory_allocated() if device == "cuda" else max(samples, default=0)
    return dict(stats, device=device, infer_s=round(inferred - start, 2), worker_s=round(time.monotonic() - start, 2),
                rss_mib=round(rss / 2**20), gpu_mib=round(gpu / 2**20))


if __name__ == "__main__":
    print(json.dumps(run(json.load(sys.stdin))))
