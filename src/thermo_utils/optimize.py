"""Find the input value in a range that maximizes or minimizes one output."""

import math
from contextlib import contextmanager

from thermo_utils import sweep
from thermo_utils.calcs import Sweep, _number
from thermo_utils.units import _UNKILO, display, from_si, num, set_prefix

GRID = 11
SENSES = {"max": "Maximum", "min": "Minimum"}


def find(kwargs):
    """Name of the input given as a range or list."""
    names = sweep.find(kwargs)
    if not names:
        raise ValueError("--max/--min need a range a:b in one input (e.g. P2=1:20MPa)")
    if len(names) > 1:
        raise ValueError("--max/--min search one input; give a range or list in only one")
    return names[0]


@contextmanager
def _fine():
    """More decimals during the search, so rounding makes no plateaus."""
    old = display.min_decimals
    display.min_decimals = 8
    try:
        yield
    finally:
        display.min_decimals = old
        set_prefix(None)


class Search:
    def __init__(self, calc, kwargs, name, compute):
        self.calc, self.kwargs, self.name, self.compute = calc, kwargs, name, compute
        self.sw: Sweep = kwargs[name]
        self.key = name.rstrip("_")
        self.lo, self.hi = min(self.sw.values), max(self.sw.values)
        self.cache = {}

    def flat(self, x):
        if x not in self.cache:
            set_prefix(None)
            try:
                self.cache[x] = sweep.flatten(self.compute(self.calc, {**self.kwargs, self.name: x}))
            except Exception as exc:
                self.cache[x] = exc
        return self.cache[x]

    def value(self, x, key):
        flat = self.flat(x)
        if isinstance(flat, Exception) or key not in flat:
            return None
        return _float(flat[key])

    def grid(self):
        with _fine():
            return [(x, self.flat(x)) for x in _linspace(self.lo, self.hi, GRID)]

    def outputs(self):
        """Numeric results that change across the range (for the menu)."""
        pts = [(x, f) for x, f in self.grid() if not isinstance(f, Exception)]
        ok = [f for _, f in pts]
        if not ok:
            raise ValueError(f"Every point failed. {self._errors()[0]}")
        keys = [k for k in dict.fromkeys(k for f in ok for k in f) if self._candidate(ok, k)]
        vary = [k for k in keys if len({_float(f[k]) for f in ok if k in f}) > 1 and not self._copies_x(pts, k)]
        return vary or keys

    def _copies_x(self, pts, k):
        try:
            return all(f[k][1] == self.sw.unit and math.isclose(float(f[k][0]), float(self._x_text(x)), rel_tol=1e-6)
                       for x, f in pts if k in f)
        except ValueError:
            return False

    def _candidate(self, ok, k):
        cells = [f[k] for f in ok if k in f]
        return k != self.key and not any(c[2] for c in cells) and all(_float(c) is not None for c in cells)

    def _errors(self):
        return [f"{self.key} = {self._x_text(x)}: {f}" for x, f in self.cache.items() if isinstance(f, Exception)]

    def match(self, text):
        ok = [f for _, f in self.grid() if not isinstance(f, Exception)]
        if not ok:
            raise ValueError(f"Every point failed. {self._errors()[0]}")
        names = [k for k in dict.fromkeys(k for f in ok for k in f) if self._candidate(ok, k)]
        want = sweep.normalize(text)
        hits = [n for n in names if sweep.normalize(n) == want] or \
               [n for n in names if sweep.normalize(n).startswith(want)]
        if not hits:
            raise ValueError(f"'{text}' is not a numeric output. Options: {', '.join(names)}")
        return hits[0]

    def run(self, target, sense):
        key = target if target in self.outputs() else self.match(target)
        sign = 1 if sense == "min" else -1
        with _fine():
            pts = [(x, self.value(x, key)) for x, _ in self.grid()]
            good = [(x, y) for x, y in pts if y is not None]
            if not good:
                raise ValueError(f"{key} could not be computed in this range")
            i = min(range(len(pts)), key=lambda j: math.inf if pts[j][1] is None else sign * pts[j][1])
            best = pts[i]
            worst = max(sign * y for _, y in good) + (self.hi - self.lo or 1)
            a, b = pts[max(i - 1, 0)][0], pts[min(i + 1, len(pts) - 1)][0]
            x = _refine(lambda t: _or(self.value(t, key), sign, worst), a, b, (self.hi - self.lo) * 1e-5)
            y = self.value(x, key)
            if y is not None and sign * y < sign * best[1]:
                best = (x, y)
            curve = sorted((t, _float(f[key])) for t, f in self.cache.items()
                           if not isinstance(f, Exception) and key in f)
        set_prefix(None)
        res = self.compute(self.calc, {**self.kwargs, self.name: best[0]})
        flat = sweep.flatten(res)
        text, unit, _ = flat.get(key, (num(best[1]), "", False))
        x_text = f"{self._x_text(best[0])} {self.sw.unit}".rstrip()
        res.summary = f"{SENSES[sense]} {key} = {text} {unit}".rstrip() + f" at {self.key} = {x_text}"
        if max(y for _, y in good) == min(y for _, y in good):
            res.notes.append(f"{key} does not change with {self.key} in this range.")
        elif min(best[0] - self.lo, self.hi - best[0]) <= (self.hi - self.lo) * 1e-4:
            res.notes.append(f"The {SENSES[sense].lower()} is at the edge of the range; widen it to check.")
        failed = sum(isinstance(f, Exception) for _, f in self.grid())
        if failed:
            res.notes.append(f"{failed} of {GRID} search points failed (e.g. {self._errors()[0]}).")
        res.plot_name = f"{self.calc.id}_{sense}_{self.key}"
        res.plot = lambda: _figure(self, curve, best, key, unit, sense, res.title)
        return res

    def _x_text(self, x):
        try:
            if self.sw.kind:
                return f"{from_si(x, self.sw.unit, self.sw.kind):.6g}"
            return f"{x / _number('1' + self.sw.unit):.6g}"
        except (ValueError, ZeroDivisionError):
            return f"{x:.6g}"


def _float(cell):
    text, unit, _ = cell
    try:
        return float(text) * (1000 if unit in _UNKILO else 1)
    except ValueError:
        return None


def _or(y, sign, worst):
    return worst if y is None else sign * y


def _linspace(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def _refine(f, a, b, tol):
    from scipy.optimize import minimize_scalar
    if b <= a:
        return a
    return minimize_scalar(f, bounds=(a, b), method="bounded", options={"xatol": tol}).x


def _figure(search, curve, best, key, unit, sense, title):
    import matplotlib.pyplot as plt
    xs = [search._x_text(x) for x, _ in curve]
    ys = [y for _, y in curve]
    scale = 1000 if unit in _UNKILO else 1
    fig, ax = plt.subplots()
    ax.plot([float(x) for x in xs], [y / scale for y in ys], marker="o", markersize=3, label=key)
    ax.plot([float(search._x_text(best[0]))], [best[1] / scale], marker="*", markersize=14, linestyle="none",
            label=f"{SENSES[sense].lower()}")
    x_unit = search.sw.unit
    ax.set_xlabel(f"{search.key} ({x_unit})" if x_unit else search.key)
    ax.set_ylabel(f"{key} ({unit})" if unit else key)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig
