"""Adapted from mikiway902/Turbinis-Curs, General Calc/modules/kompas/blades.py (7b8d48e)."""
import math
import numpy as np
TITLES = ("Корневое сечение", "Среднее сечение", "Периферийное сечение")
INDICES = ("вт", "ср", "п")
CENTERS = (172.0, 427.0, 682.0)
KEYS = ("root", "middle", "tip")

def mm(x, n=2):
    return f"{x:.{n}f}".rstrip("0").rstrip(".").replace(".", ",")
def unit(v):
    return v / np.linalg.norm(v)

def assign(obj, **attrs):
    for name, value in attrs.items():
        getattr(obj, "Set" + name)(float(value) if isinstance(value, np.floating) else value)
    return obj


def commit(obj):
    if not obj.Update():
        raise ValueError(f"КОМПАС не построил {type(obj).__name__}")
    return obj


def rich(sdk, line, main, sub="", end="", size=5.0, italic=True):
    if isinstance(line, sdk.IText):
        line = line.GetTextLine(0) if line.GetCount() else line.Add()
    line.SetStr(main)

    def style(item, h):
        assign(sdk.ITextFont(item), FontName="GOST Type AU", Height=h, Italic=italic, WidthFactor=1.0)

    style(line.GetTextItem(0), size)
    if sub:
        for kind, txt in ((4, ""), (5, sub), (6, end)):
            item = line.Add()
            item.SetItemType(kind)
            if kind == 4:
                item.SetSizeFactor(2)
            item.SetStr(txt)
            style(item, size if kind == 6 else size * 2 / 3)
    # Без концевого элемента КОМПАС заменяет стиль последней строки стилем документа.
    line.Add().SetStr("")


def vec(deg):
    a = math.radians(deg)
    return np.array([math.cos(a), math.sin(a)])


def normalized_knots(curve):
    knots = np.array(curve.knots)
    return (knots - knots[0]) / (knots[-1] - knots[0])


class SheetView:
    """Все отступы заданы в миллиметрах на бумаге. API принимает координаты вида."""

    def __init__(self, sdk, doc, scale, name):
        self.sdk = sdk
        v = doc.GetViewsAndLayersManager().GetViews().Add(self.sdk.constants.vt_Normal)
        commit(assign(v, X=0.0, Y=0.0, Scale=scale, Name=name))
        v.SetCurrent(True)
        self.v = v
        self.g = self.sdk.IDrawingContainer(v)
        self.sy = self.sdk.ISymbols2DContainer(v)
        self.scale = scale

    def coords(self, obj, **points):
        for suffix, p in points.items():
            x, y = np.asarray(p) / self.scale
            getattr(obj, "SetX" + suffix)(float(x))
            getattr(obj, "SetY" + suffix)(float(y))
        return obj

    def line(self, a, b, style=2):
        obj = self.g.GetLineSegments().Add()
        assign(obj, Style=style)
        commit(self.coords(obj, **{"1": a, "2": b}))

    def text(self, p, main, sub="", end="", size=5.0, italic=True):
        obj = self.g.GetDrawingTexts().Add()
        self.coords(obj, **{"": p})
        obj.SetAllocation(1)
        rich(self.sdk, self.sdk.IText(obj), main, sub, end, size, italic)
        commit(obj)

    def circle(self, p, r):
        obj = self.coords(self.g.GetCircles().Add(), c=p)
        commit(assign(obj, Radius=r / self.scale, Style=2))

    def arc(self, p, r, start, end):
        obj = self.coords(self.g.GetArcs().Add(), c=p)
        commit(assign(obj, Radius=r / self.scale, Angle1=start, Angle2=end, Direction=False, Style=2))

    def spline(self, xy, src):
        obj = self.g.GetNurbses().Add()
        knots = normalized_knots(src)
        weights = list(src.weights) or [1.0] * len(xy)
        # В КОМПАС задаётся порядок, в DXF хранится степень сплайна.
        if not obj.SetNurbsParams(
            (xy / self.scale).ravel().tolist(), weights, knots.tolist(), src.dxf.degree + 1, False
        ):
            raise ValueError("Не удалось передать сплайн в КОМПАС")
        obj.SetStyle(3 if src.dxf.layer == "CAMBER" else 1)
        commit(obj)

    def poly(self, xy, style):
        obj = self.g.GetPolyLines2D().Add()
        obj.SetPoints((xy / self.scale).ravel().tolist())
        obj.SetStyle(style)
        commit(obj)

    def label(self, obj, main, sub):
        fmt = self.sdk.IDimensionText(obj)
        assign(fmt, Style=3, Accuracy=2, AutoNominalValue=True, DeviationOn=False, ToleranceOn=False)
        if main:
            l = fmt.GetPrefix()
            l.SetStr(main + "$s;" + sub + "$=")
        return self.sdk.IDimensionParams(obj)

    def dim(self, a, b, p, mode, main, sub):
        obj = self.sy.GetLineDimensions().Add()
        self.coords(obj, **{"1": a, "2": b, "3": p})
        obj.SetOrientation(mode)
        params = self.label(obj, main, sub)
        assign(params, TextType=0, ArrowType1=2, ArrowType2=2, ArrowPos=2, TextPos=0)
        commit(obj)

    def angle(self, o, start, end, r, shelf, side, main, sub, remote=True):
        o = np.array(o, dtype=float)
        obj = self.sy.GetAngleDimensions().Add(self.sdk.constants.ksDrADimension)
        self.coords(
            obj,
            c=o,
            **{"1": o + 0.001 * vec(start), "2": o + 0.001 * vec(end), "3": o + r * vec((start + end) / 2)},
        )
        obj.SetDimensionType(
            self.sdk.constants.ksADMaxAngle if end - start > 90.00001 else self.sdk.constants.ksADMinAngle
        )
        params = self.label(obj, main, sub)
        assign(
            params,
            RemoteLine1=remote,
            RemoteLine2=remote,
            ArrowType1=2,
            ArrowType2=2,
            ArrowPos=2,
            TextType=2,
            TextBase=0,
            ShelfDirection=side,
        )
        self.coords(obj, **{"3": o + r * vec((start + end) / 2)})
        assign(obj, ShelfX=shelf[0] / self.scale, ShelfY=shelf[1] / self.scale)
        commit(obj)

    def diameter(self, p, r, angle, side, length):
        obj = self.sy.GetDiametralDimensions().Add()
        self.coords(obj, c=p)
        assign(obj, Radius=r / self.scale, Angle=angle, DimensionType=False)
        params = self.label(obj, "", "")
        self.sdk.IDimensionText(obj).SetSign(1)
        assign(
            params,
            TextType=2,
            TextBase=1,
            ShelfDirection=side,
            ShelfAngle=angle,
            ShelfLength=length,
            RemoteLine1=False,
            RemoteLine2=False,
            ArrowPos=2,
            ArrowType1=2,
            ArrowType2=2,
        )
        commit(obj)

    def leader(self, p, tip, side, main="", sub="", end=""):
        obj = self.sy.GetLeaders().Add(self.sdk.constants.ksDrLeader)
        obj.SetArrowType(2)
        br = self.sdk.IBranchs(obj)
        assign(br, X0=p[0] / self.scale, Y0=p[1] / self.scale)
        br.AddBranchByPoint(-1, float(tip[0] / self.scale), float(tip[1] / self.scale))
        l = self.sdk.ILeader(obj)
        l.SetShelfDirection(side)
        if main:
            rich(self.sdk, l.GetTextOnShelf(), main, sub, end)
        commit(obj)

def draw_vectors(b, source):
    b.text((425, 165), "Треугольники скоростей   (4 м/с в 1 мм)", size=7.0, italic=False)
    for col, key in enumerate(KEYS):
        o = np.array([CENTERS[col] + 20, 139.0])
        b.text(o + [0, 10], ("Втулочное сечение", *TITLES[1:])[col], italic=False)
        b.line(o - [64, 0], o + [41, 0])
        suffix = INDICES[col]
        for station, k in (("inlet", 1), ("outlet", 2)):
            C, W = (o + b.scale * source.velocity[key, station, name] for name in ("C", "W"))
            for x, y, sym in ((o, C, "C"), (o, W, "W"), (W, C, "u")):
                b.line(x, y)
                b.leader(y - 4 * unit(y - x), y, 0)
                val = mm(np.linalg.norm(y - x) / b.scale, 1)
                if sym == "C" and k == 1:
                    shelf = o + [-98, -18]
                    side = -1
                    f = 0.84
                elif sym == "W" and k == 2:
                    shelf = o + [60, -16]
                    side = 1
                    f = 0.68
                else:
                    dx = {
                        "u1": -91,
                        "W1": (-30, -16, -5.5)[col],
                        "C2": (-1.5, -9.013, -1.5)[col],
                        "u2": 54,
                    }[sym + str(k)]
                    shelf = np.array([o[0] + dx, 74.0])
                    side = 1 if dx > 0 or sym == "C" else -1
                    f = {"C": 0.74, "W": 0.72, "u": 0.5}[sym]
                b.leader(shelf, x + (y - x) * f, side, sym, str(k), "=" + val + " м/с")
            alpha, beta = [math.degrees(math.atan2(o[1] - p[1], abs(p[0] - o[0]))) for p in (C, W)]
            if k == 1:
                b.angle(o, 180, 180 + alpha, 58, o + [-65, -3], -1, "α", "1." + suffix, False)
                b.angle(
                    o,
                    180,
                    180 + beta,
                    25,
                    o + [(-39, -30, -24)[col], (-36, -34, -32)[col]],
                    -1,
                    "β",
                    "1." + suffix,
                    False,
                )
            else:
                b.angle(o, -alpha, 0, 17, o + [9, -37], 1, "α", "2." + suffix, False)
                b.angle(o, -beta, 0, 36, o + [49, -3], 1, "β", "2." + suffix, False)


def near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-7, equal_nan=False)


def check_dims(sdk, collection, expected, symbols=""):
    if collection.GetCount() != len(expected):
        raise ValueError("Изменилось количество размеров на листе")
    if symbols:
        get_item = collection.GetAngleDimension
    elif isinstance(collection, sdk.ILineDimensions):
        get_item = collection.GetLineDimension
    else:
        get_item = collection.GetDiametralDimension
    for i, value in enumerate(expected):
        text = sdk.IDimensionText(get_item(i))
        if not text.IsAutoNominalValue():
            raise ValueError("Размер без автоматического значения")
        if symbols and not text.GetPrefix().GetStr().startswith(symbols[i] + "$"):
            raise ValueError("Допустимы только углы α, β и γ")
        # Точность подписи угла на чертеже 0,01°. CSV вершин и углов округляются отдельно.
        np.testing.assert_allclose(
            text.GetNominalValue(), value, rtol=0.0, atol=0.005 if symbols else 1.0e-7, equal_nan=False
        )

