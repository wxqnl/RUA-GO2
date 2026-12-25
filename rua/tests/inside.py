"""把驱动和模拟狗放在测试自己的进程里，好直接摆弄模拟狗。"""
import json
import queue
import tempfile
import time
from pathlib import Path

from rua.config import Config
from rua.native import NativeRobot
from rua.native.driver import Driver
from rua.native.fake import FakeDog


class Pipe:
    def __init__(self):
        self.lines, self.over = queue.Queue(), False
        self.stdin = self

    def write(self, data):
        self.lines.put(data)

    def flush(self):
        pass

    def close(self):
        self.over = True
        self.lines.put(None)

    kill = close

    def poll(self):
        return 0 if self.over else None

    def wait(self, timeout=None):
        return 0


class Inside(NativeRobot):
    def __init__(self, home=None, speed=.4, dog=None):
        config = Config(Path(home or tempfile.mkdtemp(prefix="rua-test-")))
        config["robot"].update(motion=True, speed=speed)
        super().__init__(config, fake=True)
        self.dog = dog or FakeDog()
        self.dog.maps = str(config.home / "dock-maps")

    def session(self):
        class Stream:
            def write(_, data):
                self.heard = time.monotonic()
                self.receive(json.loads(data))

            def flush(_):
                pass
        self.process = Pipe()
        self.driver = Driver(self.dog, Stream(), True, self.settings["speed"], "/nonexistent")
        self.driver.run(iter(self.process.lines.get, None))
