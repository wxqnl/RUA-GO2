"""给 test_native_dds.py 用的原厂服务替身：轻量模拟狗 + 真实 DDS。python -m rua.tests.vendor lo0"""
import sys

from rua.native.fake import FakeDog
from rua.world.vendor import Vendor

if __name__ == "__main__":
    vendor = Vendor(FakeDog(), sys.argv[1]).serve()
    print("ready", file=sys.stderr, flush=True)
    for line in sys.stdin:                              # tour 走一遍，输入结束就退出
        if line.strip() == "tour":
            vendor.dog.tour(vendor)
            print("toured", file=sys.stderr, flush=True)
