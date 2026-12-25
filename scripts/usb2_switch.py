"""在狗上运行：关掉深度相机那个口的 USB 3 信号，让相机退回 USB 2，不再干扰 2.4G Wi-Fi。

    python3 usb2_switch.py off      关 USB 3（相机走 USB 2）
    python3 usb2_switch.py on       恢复 USB 3
    python3 usb2_switch.py status   只看

重启狗后自动恢复成 USB 3。只动相机所在的口，Wi-Fi 网卡在另一个口。
需要对 USB 3 根集线器有写权限（见 99-go2-camera-usb2.rules）。
"""
import ctypes
import fcntl
import glob
import os
import sys
import time

CONTROL = 0xC0185500                                   # USBDEVFS_CONTROL，64 位
SET_FEATURE, PORT, LINK_STATE = 3, 0x23, 5
DISABLED, RX_DETECT = 4, 5                             # USB 3 端口链路状态
ROOT = "/sys/bus/usb/devices/"
KEEP = "/tmp/go2-camera-port"                          # 相机退到 USB 2 后就看不出原来是哪个口，记下来；重启即清


class Transfer(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint8), ("request", ctypes.c_uint8), ("value", ctypes.c_uint16),
                ("index", ctypes.c_uint16), ("length", ctypes.c_uint16), ("timeout", ctypes.c_uint32),
                ("data", ctypes.c_void_p)]


def read(path):
    with open(path) as f:
        return f.read().strip()


def camera():
    """返回 (设备名, 速率)。没有相机返回 (None, 0)。"""
    for d in glob.glob(ROOT + "*-*"):
        try:
            if read(d + "/idVendor") == "8086" and read(d + "/product").upper().find("REALSENSE") >= 0:
                return os.path.basename(d), int(read(d + "/speed"))
        except OSError:
            pass
    return None, 0


def link(bus, port, state):
    node = "/dev/bus/usb/%03d/%03d" % (bus, int(read(ROOT + "usb%d/devnum" % bus)))
    if read(ROOT + "usb%d/idProduct" % bus) != "0003":
        sys.exit("%s 不是 USB 3 根集线器，不动" % node)
    fd = os.open(node, os.O_RDWR)
    try:
        fcntl.ioctl(fd, CONTROL, Transfer(PORT, SET_FEATURE, LINK_STATE, state << 8 | port, 0, 2000, None))
    finally:
        os.close(fd)


def restart():
    """相机只在上电或重启时选 USB 2 还是 USB 3，所以改完信号要让它重启一次。只重启相机。"""
    import pyrealsense2 as rs
    for d in rs.context().query_devices():
        if d.get_info(rs.camera_info.name).split()[-1].upper() in ("D435", "D435I"):
            d.hardware_reset()
            return


def wait(ok, seconds):
    """相机重启后会连上、断开、再连上，所以要连续 3 秒都对才算。"""
    end, since = time.time() + seconds, None
    while time.time() < end:
        since = (since or time.time()) if ok(camera()[1]) else None
        if since and time.time() - since > 3:
            return True
        time.sleep(.2)
    return False


def main(what):
    name, speed = camera()
    if what == "off":
        if name and speed <= 480:
            print("相机已经是 USB 2")
            return 0
        if not name:
            sys.exit("没找到深度相机")
        if name.count(".") or name.count("-") != 1:
            sys.exit("相机接在集线器后面（%s），不动" % name)
        bus, port = map(int, name.split("-"))
        with open(KEEP, "w") as f:
            f.write("%d %d" % (bus, port))
        restart()                                      # 命令送到后马上关信号，相机醒来时就只看得到 USB 2
        link(bus, port, DISABLED)
        if not wait(lambda s: 0 < s <= 480, 20):
            link(bus, port, RX_DETECT)
            back = wait(lambda s: s > 480, 12)
            sys.exit("相机没有退到 USB 2，" + ("已恢复 USB 3" if back else "也没恢复，需要重启狗"))
    elif what == "on":
        if name and speed > 480:
            print("相机已经是 USB 3")
            return 0
        if not os.path.exists(KEEP):
            sys.exit("没有记录是哪个口，重启狗就会恢复")
        link(*map(int, read(KEEP).split()), RX_DETECT)
        time.sleep(1)
        if camera()[1] <= 480:
            restart()
        if not wait(lambda s: s > 480, 20):
            sys.exit("没有恢复成 USB 3，重启狗就会恢复")
    name, speed = camera()
    print("没找到深度相机" if not name else "相机在 %s，%d Mbps，USB %d" % (name, speed, 3 if speed > 480 else 2))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("on", "off", "status"):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
