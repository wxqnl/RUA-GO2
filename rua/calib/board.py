"""标定板。两张 A4 横版，图案编号不同，同一画面里也能分清。

python3 -m rua.calib.board 输出.pdf    重新生成打印文件
"""
import sys

import numpy as np

COLS, ROWS = 7, 5
SQUARE, MARKER = .036, .028                 # 米。打印后实际边长不同时，标定命令里另给
MARGIN = .015                               # 图案下沿到纸边
PER = COLS * ROWS // 2                      # 每张板用掉的编号数
A4 = .297, .210


def board(number, square=SQUARE):
    """number：1 或 2。角点坐标以图案左上角为原点，x 向右、y 向下，米。"""
    import cv2
    ids = np.arange(PER) + PER * (number - 1)
    return cv2.aruco.CharucoBoard((COLS, ROWS), square, square * MARKER / SQUARE,
                                  cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), ids)


def detector(number, square=SQUARE):
    import cv2
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.adaptiveThreshWinSizeMax = 53
    return cv2.aruco.CharucoDetector(board(number, square), cv2.aruco.CharucoParameters(), params)


def pages(font):
    from PIL import Image, ImageDraw, ImageFont
    mm = 24                                 # 每毫米 24 点，方格和码的边长都是整数点，没有取整误差
    size = round(A4[0] * 1000) * mm, round(A4[1] * 1000) * mm
    for number in (1, 2):
        w, h = round(COLS * SQUARE * 1000) * mm, round(ROWS * SQUARE * 1000) * mm
        page = Image.new("L", size, 255)
        left, top = (size[0] - w) // 2, size[1] - h - round(MARGIN * 1000) * mm
        page.paste(Image.fromarray(board(number).generateImage((w, h), marginSize=0)), (left, top))
        draw, text = ImageDraw.Draw(page), ImageFont.truetype(font, 4 * mm)
        draw.text((left, 5 * mm), "%d 号板　打印时选「实际大小 / 100%%」，不要「适合页面」　方格边长应为 %d mm，请用尺子量 5 格 = %d mm"
                  % (number, SQUARE * 1000, SQUARE * 5000), 0, font=text)
        yield page.convert("1", dither=Image.Dither.NONE)


def main():
    out = sys.argv[1]
    font = sys.argv[2] if len(sys.argv) > 2 else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    first, *rest = pages(font)
    first.save(out, save_all=True, append_images=rest, resolution=24 * 25.4)


if __name__ == "__main__":
    main()
