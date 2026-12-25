"""只允许本机应用访问模拟网关。"""
import asyncio
import sys
from pathlib import Path

from rua.config import ROOT

sys.path.insert(0, str(ROOT / "onboard"))
from app_gateway import Gateway, load_config


async def serve(home):
    await Gateway(home, load_config(home)).serve("127.0.0.1")


if __name__ == "__main__":
    asyncio.run(serve(Path(sys.argv[1])))
