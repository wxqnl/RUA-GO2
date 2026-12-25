"""狗上 App 网关的客户端：固定证书的 TLS 长连接，一条控制通道、一条数据通道。

协议与 iPhone App 相同，所以 RUA 受同一套约束：操控权租约、运动锁、摇杆看门狗都在狗端。
网络读写跑在一个后台事件循环里，对外是普通的阻塞调用。
"""
import asyncio
import base64
import contextlib
import hashlib
import itertools
import json
import ssl
import threading
import time

LIMIT = 24 * 1024 * 1024


class LinkError(RuntimeError):
    """连接、权限或狗端拒绝。消息可以直接给人看。"""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def now_ms():
    return time.monotonic() * 1000.0


def fingerprint(pin):
    raw = base64.urlsafe_b64decode(pin + "=" * (-len(pin) % 4))
    return "-".join(raw[i:i + 2].hex().upper() for i in range(0, 8, 2))


async def open_pinned(host, port, pin):
    """证书是狗自己签的，所以不走 CA 校验，改为核对证书指纹。pin 为空表示首次连接。"""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=context, limit=LIMIT), 8)
    except (OSError, asyncio.TimeoutError) as error:
        raise LinkError("连不上 %s:%s（%s）" % (host, port, error or "超时")) from error
    der = writer.get_extra_info("ssl_object").getpeercert(binary_form=True)
    actual = base64.urlsafe_b64encode(hashlib.sha256(der).digest()).decode().rstrip("=")
    if pin and actual != pin:
        writer.close()
        raise LinkError("狗的证书指纹变了（%s），已拒绝连接。确认重装过网关后请重新登录" % fingerprint(actual))
    return reader, writer, actual


async def handshake(reader, writer, hello):
    writer.write(json.dumps({"v": 1, "t": now_ms(), **hello}).encode() + b"\n")
    await writer.drain()
    raw = await asyncio.wait_for(reader.readline(), 15)
    if not raw:
        raise LinkError("网关关闭了连接")
    reply = json.loads(raw)
    if reply.get("op") != "welcome":
        raise LinkError(reply.get("error") or "网关拒绝登录", 401 if reply.get("reauth") else None)
    return reply


def probe_pin(host, port):
    async def run():
        _, writer, actual = await open_pinned(host, port, "")
        writer.close()
        with contextlib.suppress(OSError, asyncio.TimeoutError):
            await asyncio.wait_for(writer.wait_closed(), 1)
        return actual
    return asyncio.run(run())


def login(host, port, password, device_name="RUA 智能体", user="operator", pin=""):
    """用密码换取设备令牌。密码只在这一次握手里使用，不保存。"""
    async def run():
        reader, writer, actual = await open_pinned(host, port, pin)
        try:
            welcome = await handshake(reader, writer, {
                "op": "login", "user": user, "password": password,
                "device_name": device_name, "channel": "control"})
        finally:
            writer.close()
            with contextlib.suppress(OSError, asyncio.TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), 1)
        return {"host": host, "port": port, "pin": actual, "token": welcome["token"],
                "name": welcome["robot"].get("name", "Go2")}
    return asyncio.run(run())


class Link:
    def __init__(self, robot, fps=6):
        self.robot = robot
        self.fps = fps
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name="rua-link")
        self.ids = itertools.count(1)
        self.writers = {}
        self.waiting = {}
        self.welcome = {}
        self.error = None
        self.closed = False
        self.up = {"control": threading.Event(), "media": threading.Event()}
        self.latest = None                 # (收到时刻, 画面包)
        self.listeners = []
        self.lease_lock = threading.RLock()
        self.lease_depth = 0
        self.lease_lost = None
        self.drive_lease = None
        self.disconnects = 0

    # 连接 ---------------------------------------------------------------

    def start(self, timeout=12):
        if not self.robot["pin"]:
            raise LinkError("请先核对网关指纹并登录")
        self.thread.start()
        for channel in ("control", "media"):
            asyncio.run_coroutine_threadsafe(self.serve(channel), self.loop)
        deadline = time.monotonic() + timeout
        for event in self.up.values():
            if not event.wait(max(0.1, deadline - time.monotonic())):
                error = self.error
                self.close()
                raise error or LinkError("连接狗上网关超时")
        return self

    def close(self):
        self.closed = True
        async def finish():
            writers = list(self.writers.values())
            for writer in writers:
                writer.close()
            for task in asyncio.all_tasks():
                if task is not asyncio.current_task():
                    task.cancel()
            await asyncio.gather(*(t for t in asyncio.all_tasks() if t is not asyncio.current_task()),
                                 return_exceptions=True)
            for writer in writers:
                with contextlib.suppress(OSError, asyncio.TimeoutError):
                    await asyncio.wait_for(writer.wait_closed(), .5)
        if self.thread.is_alive():
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(finish(), self.loop).result(2)
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(2)
        if not self.thread.is_alive():
            self.loop.close()

    @property
    def online(self):
        return all(event.is_set() for event in self.up.values())

    async def serve(self, channel):
        delay = 0.5
        while not self.closed:
            watch = writer = None
            try:
                reader, writer, _ = await open_pinned(self.robot["host"], self.robot["port"], self.robot["pin"])
                self.welcome[channel] = await handshake(reader, writer, {
                    "op": "hello", "token": self.robot["token"], "channel": channel})
                self.writers[channel] = writer
                self.error = None
                self.up[channel].set()
                delay = 0.5
                if channel == "media":
                    watch = asyncio.ensure_future(self.watch_camera())
                while True:
                    raw = await reader.readline()
                    if not raw:
                        break
                    self.receive(channel, json.loads(raw))
            except LinkError as error:
                self.error = error
            except (OSError, ValueError, asyncio.TimeoutError, asyncio.IncompleteReadError) as error:
                self.error = LinkError("与狗的连接中断：%s" % (error or type(error).__name__))
            finally:
                if watch:
                    watch.cancel()
                self.up[channel].clear()
                self.writers.pop(channel, None)
                if channel == "control":
                    self.disconnects += 1
                    self.lease_lost = "控制通道中断"
                else:
                    self.latest = None
                if writer:
                    writer.close()
                for ident, (owner, future) in list(self.waiting.items()):
                    if owner == channel and not future.done():
                        future.set_exception(LinkError("与狗的连接中断，指令结果未知"))
            await asyncio.sleep(delay)
            delay = min(5.0, delay * 2)

    def receive(self, channel, message):
        op = message.get("op")
        if op == "probe":
            self.writers[channel].write(json.dumps({"op": "probe", "s": message["s"]}).encode() + b"\n")
        elif op == "frame":
            value = message.get("value") or {}
            if (value.get("camera") or {}).get("jpeg"):
                packet = {"at": time.monotonic() - float(value["camera"].get("age") or 0), **value}
                self.latest = packet
                for listener in list(self.listeners):
                    listener(packet)
        elif "id" in message:
            _, future = self.waiting.get(message["id"], (None, None))
            if future and not future.done():
                if message.get("ok"):
                    future.set_result(message.get("value"))
                else:
                    future.set_exception(LinkError(message.get("error") or "请求失败", message.get("status")))

    async def watch_camera(self):
        while True:
            with contextlib.suppress(LinkError, asyncio.TimeoutError):
                await self.request("media", "watch", "camera", {"fps": self.fps}, 4)
            await asyncio.sleep(5)

    async def request(self, channel, op, path, body, timeout):
        writer = self.writers.get(channel)
        if writer is None:
            raise self.error or LinkError("还没连上狗")
        ident = next(self.ids)
        future = self.loop.create_future()
        self.waiting[ident] = (channel, future)
        message = {"id": ident, "op": op, "path": path, "t": now_ms()}
        if body is not None:
            message["body"] = body
        try:
            writer.write(json.dumps(message, ensure_ascii=False, allow_nan=False).encode() + b"\n")
            await writer.drain()
            return await asyncio.wait_for(future, timeout)
        except asyncio.TimeoutError as error:
            raise LinkError("狗没有在 %.0f 秒内答复 %s" % (timeout, path)) from error
        except OSError as error:
            raise LinkError("与狗的连接中断，指令结果未知") from error
        finally:
            self.waiting.pop(ident, None)

    def submit(self, channel, op, path, body=None, timeout=15):
        return asyncio.run_coroutine_threadsafe(self.request(channel, op, path, body, timeout), self.loop)

    def get(self, path, timeout=15):
        return self.submit("control", "get", path, None, timeout).result(timeout + 2)

    def media(self, path, timeout=45):
        return self.submit("media", "get", path, None, timeout).result(timeout + 2)

    def post(self, path, body=None, timeout=130):
        return self.submit("control", "post", path, body or {}, timeout).result(timeout + 2)

    # 操控权 -------------------------------------------------------------

    @contextlib.contextmanager
    def control(self):
        """取得操控权并保持心跳；最外层退出时释放，手机随时可以接手。"""
        with self.lease_lock:
            if self.lease_depth == 0:
                state = self.post("claim", timeout=8)
                if state.get("control") != "mine":
                    raise LinkError("没有拿到操控权")
                self.lease_lost = None
                self.beating = threading.Event()
                threading.Thread(target=self.heartbeat, args=(self.beating,), daemon=True).start()
            self.lease_depth += 1
            try:
                yield self
            finally:
                self.lease_depth -= 1
                if self.lease_depth == 0:
                    self.beating.set()
                    with contextlib.suppress(LinkError, TimeoutError):
                        self.post("release", timeout=8)

    def heartbeat(self, done):
        while not done.wait(1.5):
            try:
                self.post("heartbeat", timeout=4)
            except (LinkError, TimeoutError) as error:
                if done.is_set():
                    return
                self.lease_lost = str(error) or "心跳超时"
                return

    def stop_drive(self):
        lease = self.drive_lease
        if lease:
            self.drive_lease = None
            self.post("drive-stop", {"lease": lease}, timeout=4)

    def drive(self, step, gear=0, hz=15, timeout=30):
        """按 step() 给出的摇杆量连续驱动，返回 None 时停。

        狗端看门狗在 0.4 秒没有新指令时自行停下；这里额外在拒绝或持续延迟时主动停。
        """
        lease = self.post("drive-arm", timeout=8)["lease"]
        self.drive_lease = lease
        pending, seq, late = [], 0, 0
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                axes = step()
                if axes is None:
                    return
                if self.drive_lease != lease:
                    raise LinkError("摇杆已停止")
                if self.lease_lost:
                    raise LinkError("操控权已被收回：" + self.lease_lost)
                seq += 1
                body = {"lease": lease, "seq": seq, "axes": [int(v) for v in axes]}
                if gear:
                    body["gear"] = gear
                pending.append(self.submit("control", "post", "drive-pulse", body, 2))
                time.sleep(1 / hz)
                for future in [f for f in pending if f.done()]:
                    pending.remove(future)
                    try:
                        future.result()
                        late = 0
                    except LinkError as error:
                        late += 1
                        if error.status != 408 or late > 5:
                            raise
                if len(pending) > 10:
                    raise LinkError("网络延迟过高，已停止")
            raise LinkError("移动超时，已停止")
        finally:
            self.stop_drive()
