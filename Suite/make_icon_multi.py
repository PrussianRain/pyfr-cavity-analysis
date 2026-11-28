# -*- coding: utf-8 -*-
"""Build a multi-size ICO with simplified 16/24/32 px glyphs."""
import io
import math
import os

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.join(HERE, "PyFRSuite_icon_preview.png")


def gradient(size, top=(10, 24, 44), bottom=(13, 62, 82)):
    im = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(im)
    for y in range(size):
        t = y / max(1, size - 1)
        c = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
        d.line([(0, y), (size, y)], fill=c)
    return im


def rounded(im, r):
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).rounded_rectangle(
        [0, 0, im.size[0] - 1, im.size[1] - 1], radius=r, fill=255)
    im.putalpha(m)
    return im


def simple(size):
    """Small-size glyph: cavity U + shear line + one acoustic arc."""
    s = size * 8
    im = gradient(s).convert("RGBA")
    im = rounded(im, int(s * 0.20))
    d = ImageDraw.Draw(im)
    lw = max(2, int(s * 0.075))
    # shear layer
    pts = []
    for k in range(65):
        x = s * (0.20 + 0.60 * k / 64)
        y = s * 0.48 + s * 0.025 * math.sin(2 * math.pi * 2.2 * k / 64)
        pts.append((x, y))
    d.line(pts, fill=(90, 210, 255, 255), width=lw, joint="curve")
    # cavity U (open top)
    x0, x1 = s * 0.22, s * 0.78
    y0, y1 = s * 0.50, s * 0.86
    d.line([(x0, y0), (x0, y1), (x1, y1), (x1, y0)],
           fill=(220, 247, 255, 255), width=lw, joint="curve")
    # acoustic arc
    r = s * 0.20
    cx, cy = s * 0.78, s * 0.48
    d.arc([cx - r, cy - r, cx + r, cy + r], -78, 6,
          fill=(255, 159, 67, 255), width=max(2, int(s * 0.055)))
    d.ellipse([cx - lw, cy - lw, cx + lw, cy + lw],
              fill=(255, 159, 67, 255))
    return im.resize((size, size), Image.LANCZOS)


def save_ico(path, frames):
    """frames: list of (size, PIL image) containing PNG-compatible frames."""
    frames = sorted(frames, key=lambda x: x[0])
    pngs = []
    for size, im in frames:
        b = io.BytesIO()
        im.save(b, format="PNG")
        pngs.append((size, b.getvalue()))
    n = len(pngs)
    header = bytearray()
    header += (0).to_bytes(2, "little")   # reserved
    header += (1).to_bytes(2, "little")   # type icon
    header += n.to_bytes(2, "little")
    entries = bytearray()
    offset = 6 + 16 * n
    for size, data in pngs:
        w = 0 if size >= 256 else size
        h = 0 if size >= 256 else size
        entries += bytes([w, h, 0, 0])
        entries += (1).to_bytes(2, "little")
        entries += (32).to_bytes(2, "little")
        entries += len(data).to_bytes(4, "little")
        entries += offset.to_bytes(4, "little")
        offset += len(data)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(entries)
        for _, data in pngs:
            fh.write(data)


def main():
    full = Image.open(FULL).convert("RGBA")
    frames = []
    for s in (16, 24, 32):
        frames.append((s, simple(s)))
    for s in (48, 64, 128, 256):
        frames.append((s, full.resize((s, s), Image.LANCZOS)))
    save_ico(os.path.join(HERE, "PyFRSuite.ico"), frames)

    # preview: small glyphs on light/dark strips
    sheet = Image.new("RGB", (760, 300), (242, 242, 242))
    x = 16
    for s in (16, 24, 32, 48, 64, 128):
        im = dict(frames)[s]
        sheet.paste(im, (x, 30))
        ImageDraw.Draw(sheet).text((x, 180), "%d px" % s, fill=(20, 20, 20))
        x += s + 24
    sheet.save(os.path.join(HERE, "PyFRSuite_icon_sizes.png"))
    print("saved PyFRSuite.ico / PyFRSuite_icon_sizes.png")


if __name__ == "__main__":
    main()
