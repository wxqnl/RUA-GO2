"""驱动这一侧连 MuJoCo 狗：完全沿用真狗的 Dog 类和 DDS 接口，只多了“模拟的人带狗走”和“把狗搬回起点”。"""
import json
import os
import threading
import time
import uuid

from rua.native.driver import Dog, Refused

from .vendor import ASK, LOOPBACK, TOLD


class WorldDog(Dog):
    name, fake = "Go2 MuJoCo 仿真", True

    def __init__(self, interface):
        if interface not in LOOPBACK:
            raise Refused("MuJoCo 仿真只能用回环网卡")
        super().__init__(interface)
        self.maps = os.environ.get("GO2_RUA_SIM_MAPS") or os.path.expanduser("~/go2-rua-sim-maps")

    def start(self, driver):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
        self.told, self.answers = threading.Condition(), {}

        def heard(message):
            answer = json.loads(message.data)
            with self.told:
                self.answers[answer["key"]] = answer
                self.told.notify_all()
        self.ask = ChannelPublisher(ASK, String_)
        self.ask.Init()
        self.reader = self.subscriber(TOLD, String_)
        self.reader.Init(heard, 5)
        super().start(driver)

    def modules(self, launch):
        return []

    def tour(self, driver):
        self.play("tour", driver, 300.)
        return {}

    def home(self, driver):
        return self.play("home", driver, 12.)

    def play(self, what, driver, seconds):
        from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
        driver.halt.clear()
        key = what + " " + uuid.uuid4().hex
        deadline = time.monotonic() + seconds
        self.ask.Write(String_(key))
        with self.told:
            while key not in self.answers and time.monotonic() < deadline:
                if driver.halt.is_set() or driver.closed.is_set():
                    self.ask.Write(String_("stop"))
                    raise Refused("带路已停止" if what == "tour" else "操作已停止")
                self.told.wait(.2)
            answer = self.answers.pop(key, None)
        if answer is None:
            raise Refused("仿真没有回应，请重启仿真")
        if answer["error"]:
            raise Refused(answer["error"])
        return answer["data"]
