"""Render a GO2 echo_map snapshot as a JPG. Keep navigation cells unmodified."""
import argparse
from datetime import datetime, timezone, timedelta
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = "#132e42"
TEXT = "#415b70"
GREEN = "#00ae4e"
GOLD = "#ee901d"
BLUE = "#1456de"
MIST = "#d4e0e8"
EDGE = "#a6bbc8"


@lru_cache(None)
def font(size, bold=False):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype("NotoSansCJK-"+weight+".ttc", size, index=2)


def oriented(a, g, other, meta):
    """Turn by whole quadrants only, keeping every measured cell intact."""
    angle = meta["pose"][2]-meta["origin_yaw"]
    k = round(1-angle/(math.pi/2)) % 4
    dx, dy = np.subtract(meta["pose"][:2], meta["origin"][:2])/meta["resolution"]
    c, s = math.cos(meta["origin_yaw"]), math.sin(meta["origin_yaw"])
    cx, cy = c*dx+s*dy, a.shape[0]-(-s*dx+c*dy)
    rows, cols = a.shape
    for _ in range(k):
        cx, cy = cy, cols-cx
        rows, cols = cols, rows
    layers = tuple(np.rot90(grid[::-1], k) for grid in (a, g, other))
    return layers, cx, cy, angle+k*math.pi/2


def render(source, dest, scale=1.):
    with np.load(source) as raw:
        m = json.loads(str(raw["meta"]))
        layers, cx, cy, theta = oriented(raw["data"], raw["self_hits"], raw["uncertain"], m)
    a, green, uncertain = layers
    res = m["resolution"]
    width = 2240
    ph = min(1250, round(2110*a.shape[0]/a.shape[1]))
    factor = min(2110/a.shape[1], ph/a.shape[0])
    pw = round(factor*a.shape[1])
    h = 160+ph+1050
    page = Image.new("RGB", (round(width*scale), round(h*scale)), "white")
    d = ImageDraw.Draw(page, "RGBA")

    def p(v):
        return round(v*scale)

    def text(x, y, s, size=32, color=INK, bold=False, anchor="lm"):
        d.text((p(x), p(y)), s, font=font(p(size), bold), fill=color, anchor=anchor)

    def line(x, y, ex, ey, color=EDGE, thick=2):
        d.line((p(x), p(y), p(ex), p(ey)), color, max(1, p(thick)))

    def box(x, y, w, hh, fill, border=None):
        d.rectangle((p(x), p(y), p(x+w)-1, p(y+hh)-1), fill=fill, outline=border, width=max(1, p(2)))

    def arrow(x, y, length, angle):
        def polygon(r):
            return [(p(x+r*(sn*math.sin(angle)+cs*math.cos(angle))),
                     p(y+r*(sn*math.cos(angle)-cs*math.sin(angle))))
                    for sn, cs in ((0, 1.13), (.70, -.80), (0, -.5), (-.70, -.80))]
        d.polygon(polygon(length+6), fill="white")
        d.polygon(polygon(length), fill=BLUE)

    def panel(x, y, zoom, col, row, nc, nr, detail=False):
        ww, hh = nc*zoom, nr*zoom
        ox, oy = x+(cx-col)*zoom, y+(cy-row)*zoom
        box(x, y, ww, hh, MIST)
        # Vector rectangles for same-state runs avoid interpolation between cells.
        for j in range(max(0, row), min(a.shape[0], row+nr)):
            u, v = max(0, col), min(a.shape[1], col+nc)
            values = a[j, u:v]
            if not len(values):
                continue
            yy = y+(j-row)*zoom
            edges = np.r_[0, np.flatnonzero(np.diff(values))+1, len(values)]
            for i, end in zip(edges, edges[1:]):
                if values[i] >= 0:
                    box(x+(u+i-col)*zoom, yy, (end-i)*zoom, zoom, INK if values[i] >= 65 else "white")
        step = zoom*(.25 if detail else 1.)/res
        for i in range(math.ceil(ww/step)+1):
            xx = x+(ox-x)%step+i*step
            if xx < x+ww:
                line(xx, y, xx, y+hh, (23, 66, 91, 34), 1.6)
        for i in range(math.ceil(hh/step)+1):
            yy = y+(oy-y)%step+i*step
            if yy < y+hh:
                line(x, yy, x+ww, yy, (23, 66, 91, 34), 1.6)
        if detail:
            rr = zoom*.5/res
            bounds = (p(ox-rr), p(oy-rr), p(ox+rr), p(oy+rr))
            for deg in range(0, 360, 6):
                d.arc(bounds, deg, deg+3.5, fill="#8398a6", width=max(1, p(3)))
        for j, i in zip(*np.where((green>0) | (uncertain>0))):
            if not (col <= i < col+nc and row <= j < row+nr):
                continue
            xx, yy = x+(i-col)*zoom, y+(j-row)*zoom
            if green[j, i]:
                pad = 1 if detail else 0
                box(xx+pad, yy+pad, zoom-2*pad, zoom-2*pad, GREEN)
            if uncertain[j, i] and (detail or not green[j, i]):
                rr = .21*zoom if green[j, i] else .30*zoom
                mx, my = xx+zoom/2, yy+zoom/2
                d.ellipse((p(mx-rr), p(my-rr), p(mx+rr), p(my+rr)), fill=GOLD,
                          outline="white" if detail else None, width=max(1, p(2)))
            if a[j, i] >= 65:
                box(xx, yy, zoom, zoom, None, INK)
        box(x, y, ww, hh, None, EDGE)
        arrow(ox, oy, 38 if detail else min(14, 1.2*zoom), theta)

    text(65, 71, "GO2", 59, "#00666c", True)
    line(216, 42, 216, 108)
    text(253, 68, "当前区域回波分布", 54, INK, True)
    t = datetime.fromtimestamp(m["stamp"], timezone(timedelta(hours=8)))
    text(725, 78, t.strftime("%Y-%m-%d   %H:%M:%S")+"   北京时间", 28, TEXT)
    for x, label, num in [(1360, "已观测面积", f"{m['known']*res**2:.2f} m²"),
                          (1680, "栅格边长", f"{res*100:g} cm"), (1950, "配对点云", f"{m['pairs']} 帧")]:
        text(x, 43, label, 26, TEXT)
        text(x, 99, num, 41, INK, True)
    panel((width-pw)/2, 160, factor, 0, 0, a.shape[1], a.shape[0])
    ly = 160+ph+60
    for x, color, label in [(65, INK, "环境占据"), (320, "white", "空闲"), (514, MIST, "未观测"),
                            (740, GREEN, "自身回波"), (993, GOLD, "近场待定"), (1250, BLUE, "GO2 朝向")]:
        if color == BLUE:
            arrow(x+14, ly, 19, math.pi/2)
        elif color == GOLD:
            d.ellipse((p(x), p(ly-14), p(x+28), p(ly+14)), fill=GOLD)
        else:
            box(x, ly-15, 32, 32, color, EDGE if color == "white" else None)
        text(x+50, ly-2, label, 32, INK, True)
    length = 2*factor/res
    sx = 2175-length
    text(sx-38, ly-2, "全图网格 1 米", 28, TEXT, anchor="rm")
    box(sx, ly+5, length, 12, "white", INK)
    box(sx, ly+5, length/2, 12, INK)
    text(sx, ly-23, "0", 24)
    text(2175, ly-23, "2 m", 24, anchor="rm")
    line(65, ly+62, 2175, ly+62, "#c2d3dc")
    dy = ly+117
    text(65, dy, "近场放大图", 40, INK, True)
    text(346, dy+3, "虚线圆半径 0.5 米     /     网格 0.25 米", 28, TEXT)
    nc, nr = round(1.8/res), round(1.2/res)
    panel(65, dy+62, 1152/nc, round(cx-nc/2), round(cy-nr/2), nc, nr, True)
    x = 1310
    text(x, dy, "自身回波与导航地图", 40, INK, True)
    for xx, label, number, color in [(x, "自身回波覆盖", m["self_cells"], "#00763d"),
                                     (x+437, "与导航障碍重叠", m["occupied_overlap"], INK)]:
        text(xx, dy+126, label, 32, TEXT)
        text(xx, dy+229, f"{number} 格", 74, color, True)
    line(x, dy+329, 2175, dy+329, "#c2d3dc")
    total = int(green.sum())
    for j, (label, desc, color) in enumerate([
        (f"自身回波  ·  {total:,} 点", "原始点云中与机身、腿部或已标定附件轮廓吻合的点。", "#00763d"),
        (f"近场待定  ·  {int(uncertain.sum()):,} 点", "半米内未匹配机身轮廓的点，来源尚未确认。", "#a35400"),
        ("环境占据", "深色格来自导航地图。绿色和橙色仅用于回波对照。", INK)]):
        y = dy+405+j*155
        text(x, y, label, 35, color, True)
        text(x, y+60, desc, 30, TEXT)
    page.save(dest, "JPEG", quality=97, subsampling=0, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="渲染带自身回波标识的 GO2 地图 JPG")
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.snapshot, args.output)
