import asyncio
import json
import logging


class DdsError(RuntimeError):
    pass


class Bridge:
    def __init__(self, executable, interface, on_event, motion_enabled=False):
        self.executable = executable
        self.interface = interface
        self.motion_enabled = motion_enabled is True
        self.on_event = on_event
        self.process = None
        self.reader = None
        self.ready = asyncio.Event()
        self.lost = asyncio.Event()
        self.pending = {}
        self.request_id = 0

    async def start(self):
        self.process = await asyncio.create_subprocess_exec(
            self.executable, self.interface, *(["--allow-motion"] if self.motion_enabled else []),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=256*1024,
        )
        self.reader = asyncio.create_task(self.read())
        await asyncio.wait_for(self.ready.wait(), 10)
        if self.lost.is_set():
            raise DdsError("DDS bridge exited during startup")

    async def read(self):
        try:
            async for line in self.process.stdout:
                try:
                    item = json.loads(line)
                except (ValueError, UnicodeError):
                    logging.debug("DDS bridge output: %r", line[:300])
                    continue
                if not isinstance(item, dict):
                    continue
                if "id" in item:
                    future = self.pending.get(item["id"])
                    if future is not None and not future.done():
                        future.set_result(item)
                elif item.get("event") == "ready":
                    self.ready.set()
                else:
                    self.on_event(item)
        finally:
            self.lost.set()
            self.ready.set()
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(DdsError("DDS bridge disconnected"))

    async def call(self, api, data=None):
        if self.lost.is_set() or self.process is None:
            raise DdsError("DDS bridge is unavailable")
        self.request_id += 1
        key = self.request_id
        future = asyncio.get_running_loop().create_future()
        self.pending[key] = future
        request = {"id": key, "api": api, "data": {} if data is None else data}
        try:
            self.process.stdin.write(json.dumps(request, allow_nan=False).encode() + b"\n")
            await self.process.stdin.drain()
            reply = await asyncio.wait_for(future, 26 if api == 1802 else 8)
        except (asyncio.TimeoutError, OSError) as error:
            raise DdsError("SLAM API {} timed out or disconnected".format(api)) from error
        finally:
            self.pending.pop(key, None)
        result = reply.get("response")
        if (reply.get("status") != 0 or not isinstance(result, dict)
                or result.get("succeed") is not True or result.get("errorCode") != 0):
            raise DdsError("SLAM API {} rejected the request: {}".format(api, reply))
        return result.get("data")

    async def close(self):
        if self.process is None:
            return
        if self.process.returncode is None:
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), 3)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
        if self.reader:
            await self.reader
