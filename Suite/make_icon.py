# -*- coding: utf-8 -*-
"""Generate PyFRSuite icon: deep cavity + shear layer + acoustic radiation."""
import math
import os

from PIL import Image, ImageDraw, ImageFilter

S = 1024
HERE = os.path.dirname(os.path.abspath(__file__))


def rounded_mask(size, radius):
    m = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(m)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    return m


def gradient(size, top, bottom):
    im = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(im)
    for y in range(size):
        t = y / (size - 1)
        c = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
        d.line([(0, y), (size, y)], fill=c)
    return im


img = gradient(S, (10, 24, 44), (13, 62, 82)).convert("RGBA")
mask = rounded_mask(S, 210)
img.putalpha(mask)

d = ImageDraw.Draw(img, "RGBA")

# subtle flow lines in the channel
for y, a in ((330, 70), (380, 55), (430, 40)):
    d.line([(95, y), (760, y)], fill=(120, 220, 255, a), width=10)
    d.polygon([(760, y - 22), (810, y), (760, y + 22)],
              fill=(120, 220, 255, a + 20))

# cavity body
cav = [250, 515, 774, 845]
d.rounded_rectangle(cav, radius=36, fill=(4, 12, 22, 245),
                    outline=(210, 245, 255, 235), width=16)

# cavity mouth opening (erase top edge between lips)
d.rectangle([286, 498, 738, 532], fill=(4, 12, 22, 255))

# shear layer: growing sine wave from upstream lip to downstream edge
pts = []
for k in range(241):
    x = 270 + (748 - 270) * k / 240
    amp = 8 + 30 * (k / 240)
    y = 515 + amp * math.sin(2 * math.pi * 2.6 * k / 240)
    pts.append((x, y))
d.line(pts, fill=(90, 210, 255, 255), width=18, joint="curve")

# vortex spirals near downstream edge
for cx, cy, r in ((640, 520, 42), (700, 535, 30), (748, 515, 20)):
    d.arc([cx - r, cy - r, cx + r, cy + r], 20, 320,
          fill=(170, 240, 255, 240), width=9)
    d.arc([cx - r * .55, cy - r * .55, cx + r * .55, cy + r * .55],
          120, 430, fill=(170, 240, 255, 220), width=7)

# acoustic radiation from downstream edge
for r, a in ((105, 245), (170, 210), (235, 175), (300, 140)):
    d.arc([774 - r, 515 - r, 774 + r, 515 + r], -78, 8,
          fill=(255, 159, 67, a), width=15)

# quarter-wave hint inside cavity
d.line([(512, 590), (512, 805)], fill=(90, 210, 255, 70), width=8)
for yy in (610, 670, 730, 790):
    d.ellipse([512 - 9, yy - 9, 512 + 9, yy + 9],
              fill=(90, 210, 255, 120))

# small edge source
d.ellipse([774 - 18, 515 - 18, 774 + 18, 515 + 18],
          fill=(255, 159, 67, 255))

# soft glow
glow = img.filter(ImageFilter.GaussianBlur(18))
img = Image.blend(img, glow, 0.18)
img.putalpha(mask)

img.save(os.path.join(HERE, "PyFRSuite_icon_preview.png"))
sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
         (128, 128), (256, 256)]
img.resize((256, 256), Image.LANCZOS).save(
    os.path.join(HERE, "PyFRSuite.ico"), format="ICO", sizes=sizes)
print("saved", os.path.join(HERE, "PyFRSuite.ico"))
