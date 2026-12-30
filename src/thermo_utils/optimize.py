"""Find the input value in a range that maximizes or minimizes one output."""

import math
import re
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

from thermo_utils import cycles, sweep
from thermo_utils.calcs import CYCLES, NUMBER, QUANTITY, Sweep, _number
from thermo_utils.units import (
    _NUMBER, _UNKILO, DEFAULT_INPUT_UNITS, TYPED, display, from_si, num, parse_quantity, set_prefix, to_si,
)

GRID = 11
FINE_GRID = 17
SENSES = {"max": "Maximum", "min": "Minimum"}


# Limits: key=l=value or key<=value (at most), key=g=value or key>=value (at least)

_KEY, _OP = r"[^=<>≤≥\s,;]+", r"=[lg]=|<=|>=|≤|≥"
LIMIT = re.compile(rf"\s*({_KEY})\s*({_OP})\s*([^=<>≤≥]+?)\s*", re.IGNORECASE)
_NEXT_LIMIT = re.compile(rf"[\s,;]+(?={_KEY}\s*(?:{_OP}))", re.IGNORECASE)
_OPS = {"=l=": "l", "<=": "l", "≤": "l", "=g=": "g", ">=": "g", "≥": "g"}
SIGNS = {"l": "≤", "g": "≥"}
ACTIVE_TOL = 1e-5
SLACK = 1e-7
ALIASES = {"device": {"t2": "t(actual", "p2": "p(actual"}, "saturation": {"t": "tsat", "p": "psat"}}


@dataclass
class Limit:
    key: str
    op: str
    text: str
    kind: str | None = None
    value: float | None = None
    field: str | None = None

    def __str__(self):
        return f"{self.key} {SIGNS[self.op]} {self.text}"


def parse_limit(calc, item):
    """'x6=g=0.88' or 'x6>=0.88' -> Limit; None when the item is not a limit."""
    m = LIMIT.fullmatch(item)
    if not m:
        return None
    lim = Limit(m.group(1), _OPS[m.group(2).lower()], m.group(3))
    f = next((f for f in calc.fields if f.name.rstrip("_").lower() == lim.key.lower()), None)
    if not _NUMBER.match(lim.text.replace(",", ".")):
        raise _invalid(item, f"'{lim.text}' is not a number")
    if f and f.type in (QUANTITY, NUMBER):
        lim.key, lim.field, lim.kind = f.name.rstrip("_"), f.name, f.qkind
        try:
            lim.value = parse_quantity(lim.text, f.qkind) if f.type == QUANTITY else _number(lim.text)
        except ValueError as exc:
            raise _invalid(item, exc if f.type == QUANTITY else f"'{lim.text}' is not a number") from None
        unit = _NUMBER.match(lim.text.replace(",", ".")).group(2) if f.type == QUANTITY else ""
        if unit:
            display.adopt(f.qkind, unit, name=f.name)
    return lim


def _invalid(item, why):
    return ValueError(f"{item.strip()} is not a valid limit: {why}")


def check_limit(calc, item):
    """Explain 'x4=g=' or 'x4=e=0.88'; text inputs such as reactions may have two equal signs."""
    f = next((f for f in calc.fields if f.name.rstrip("_").lower() == item.split("=")[0].strip().lower()), None)
    if f and f.type not in (QUANTITY, NUMBER):
        return
    if m := re.fullmatch(rf"\s*{_KEY}\s*({_OP})\s*", item, re.IGNORECASE):
        raise _invalid(item, f"the number after {m.group(1)} is missing")
    raise _invalid(item, "use =g= (at least) or =l= (at most), e.g. x4=g=0.88")


def split_limits(text):
    """'x4>=0.88, T2=l=120C' -> one text per limit."""
    items = [t.strip(" ,;") for t in _NEXT_LIMIT.split(text) if t.strip(" ,;")]
    for item in items:
        if not LIMIT.fullmatch(item):
            raise _invalid(item, "use key>=number or key<=number (e.g. x4>=0.88, T2<=120C)")
    return items


def _same_scale(lim, text, unit):
    """(result, limit) in the same unit, for outputs that are not inputs."""
    value = float(text)
    if lim.kind:
        return to_si(value, unit, lim.kind), lim.value
    if lim.value is not None:
        return (value / 100 if unit == "%" else value), lim.value
    m = _NUMBER.match(lim.text.replace(",", "."))
    if not m:
        raise ValueError(f"{lim.key}: could not read '{lim.text}'")
    typed = m.group(2)
    if unit == "%":
        return value / 100, _number(lim.text)
    if typed == "%":
        return value, _number(lim.text)
    kinds = [k for k in DEFAULT_INPUT_UNITS if unit and _reads(unit, k)]
    if not typed:
        if kinds:
            raise ValueError(f"{lim.key}: give the limit with a unit (e.g. {lim.key}={lim.op}={lim.text}{unit})")
        return value, float(m.group(1))
    for k in kinds:
        if _reads(typed, k):
            return to_si(value, unit, k), to_si(float(m.group(1)), typed, k)
    raise ValueError(f"{lim.key}: the unit '{typed}' does not match the result, in {unit or 'no unit'}")


def _reads(unit, kind):
    try:
        to_si(1.0, unit, kind)
        return True
    except (ValueError, KeyError):
        return False


def labels_of(calc, kwargs, key):
    """Names shown for a cycle result key: 'mep' -> 'Mean effective pressure MEP'."""
    model = cycles.STEPS.get(kwargs.get("kind")) if calc.id == "step" else cycles.MODELS.get(calc.id)
    return {n for v in (model.outputs if model else ()) if sweep.normalize(v.key) == sweep.normalize(key)
            for n in (v.label, sweep.short(v.label))}


def names_like(calc, kwargs, text, names):
    """Results called like the text: same name first, then the ones starting with it."""
    labels = labels_of(calc, kwargs, text)
    want = sweep.normalize(text)
    want = ALIASES.get(calc.id, {}).get(want, want)
    if kwargs.get("kind") == "valve":
        want = want.replace("(actual", "(outlet")
    return [n for n in names if sweep.normalize(n) == want] or \
           [n for n in names if n in labels] or \
           [n for n in names if _plain(n) == _plain(want)] or \
           [n for n in names if sweep.normalize(n).startswith(want)]


def limit_excess(calc, kwargs, data, flat, lim):
    """How far a result is past the limit, relative; negative inside, None if unknown."""
    if lim.field and isinstance(data.get(lim.key), (int, float)):
        value, bound = data[lim.key], lim.value
    elif lim.field and isinstance(kwargs.get(lim.field), (int, float)):
        value, bound = kwargs[lim.field], lim.value
    else:
        hits = names_like(calc, kwargs, lim.key, flat)
        if len(hits) > 1:
            raise ValueError(f"'{lim.key}' fits more than one result: {', '.join(hits)}")
        if not hits or _float(flat[hits[0]]) is None:
            return None
        value, bound = _same_scale(lim, *flat[hits[0]][:2])
    if not math.isfinite(value):
        return None
    return (value - bound if lim.op == "l" else bound - value) / (abs(bound) or 1.0)


def check_power(calc, data):
    if calc.group == CYCLES and "eta_carnot" in data and min(data["w_net"], data["q_in"]) <= 0:
        raise ValueError("the cycle gives no net work")


# Range of the search

AUTO = {"rankine-reheat": ("P4", "P1", "P3"), "rankine-regen": ("P2", "P1", "P5"),
        "brayton": ("rp", 1.01, 200.0), "brayton-regen": ("rp", 1.01, 200.0)}


class NoSearch(ValueError):
    """No input is open to a search."""


def prepare(calc, kwargs, limits, compute, marked=None):
    """Search over the input marked with x, the range given, the limits of one input or the natural range."""
    names = sweep.find(kwargs)
    if marked:
        if names:
            raise ValueError(f"{marked.rstrip('_')}=x is the input to search; give one value in {names[0].rstrip('_')}")
        return _prepare_marked(calc, kwargs, limits, compute, marked)
    if len(names) > 1:
        raise ValueError("--max/--min search one input; give a range or list in only one")
    if names:
        return Search(calc, kwargs, names[0], compute, limits)
    auto = _auto(calc, kwargs, compute)
    if auto:
        name, lo, hi = auto
        return Search(calc, {**kwargs, name: _range(calc, name, lo, hi)}, name, compute, limits, auto=True)
    both = [n for n in dict.fromkeys(lim.field for lim in limits if lim.field)
            if _open(calc, kwargs, n) and {lim.op for lim in limits if lim.field == n} == {"l", "g"}]
    if len(both) == 1:
        name = both[0]
        lo = max(lim.value for lim in limits if lim.field == name and lim.op == "g")
        hi = min(lim.value for lim in limits if lim.field == name and lim.op == "l")
        if lo >= hi:
            raise ValueError(f"{name.rstrip('_')}: the lower limit must be below the upper limit")
        return Search(calc, {**kwargs, name: _range(calc, name, lo, hi)}, name, compute, limits)
    if both:
        raise ValueError(f"{', '.join(n.rstrip('_') for n in both)} have two limits each; "
                         "write the one to search as a range a:b")
    raise NoSearch("--max/--min need one input to search: a range (P3=1:15MPa) or both limits "
                     "(P3=g=1MPa P3=l=15MPa)")


def _open(calc, kwargs, name):
    """An input left out that the other values do not fix."""
    if kwargs.get(name) is not None:
        return False
    if calc.id not in cycles.MODELS or missing_data(calc, kwargs):
        return True
    return any(v.key == name and v.default is not cycles.REQUIRED for v in cycles.MODELS[calc.id].primaries)


def _prepare_marked(calc, kwargs, limits, compute, name):
    """Range of the x input: its limits, or the natural range where one is missing."""
    key = name.rstrip("_")
    if missing := missing_data(calc, {**kwargs, name: 1.0}):
        raise ValueError(missing[1])
    lows = [lim.value for lim in limits if lim.field == name and lim.op == "g"]
    highs = [lim.value for lim in limits if lim.field == name and lim.op == "l"]
    natural = None if lows and highs else natural_range(calc, kwargs, name, compute)
    if not natural and not (lows and highs):
        raise ValueError(f"{key}=x needs both limits, or it can go to values that make no physical sense: "
                         f"add {key}=g=value (at least) and {key}=l=value (at most)")
    lo, hi = max(lows) if lows else natural[0], min(highs) if highs else natural[1]
    if lo >= hi:
        raise ValueError(f"{key}: the lower limit must be below the upper limit")
    return Search(calc, {**kwargs, name: _range(calc, name, lo, hi)}, name, compute, limits,
                  auto=not lows and not highs)


def missing_data(calc, kwargs):
    """(inputs that could be given, message) when the values do not fix the cycle, or None."""
    if calc.id not in cycles.MODELS:
        return None
    given = {k: v for k, v in kwargs.items() if v is not None and k not in ("sub", "k", "cp")}
    n = cycles.values_missing(cycles.MODELS[calc.id], given)
    if n < 1:
        return None
    opens = search_over(calc, given)[:n]
    return opens, f"Not enough data: {n} more value{'s are' if n > 1 else ' is'} needed" + \
        (f" (e.g. {', '.join(opens)})." if opens else ".")


# Inputs that can be searched in each cycle, with the inputs that fix the same thing
_GAS = {"T1": "T1", "P1": "P1 P4", "r": "r T2 P2", "T3": "T3 P3"}
SEARCH_OVER = {
    "otto": _GAS,
    "diesel": {**_GAS, "r": "r T2 P2 P3", "T3": "T3 rc"},
    "brayton": {"rp": "rp P2 T2", "T1": "T1", "T3": "T3"},
    "brayton-regen": {"rp": "rp P2 T2", "T1": "T1", "T4": "T4"},
    "rankine": {"P3": "P3", "P1": "P1 T1", "T3": "T3 x3"},
    "rankine-reheat": {"P4": "P4", "P3": "P3", "P1": "P1 T1", "T3": "T3 x3", "T5": "T5"},
    "rankine-regen": {"P2": "P2", "P5": "P5", "P1": "P1 T1", "T5": "T5 x5"},
    "refrigeration": {"T_evap": "T_evap P1", "T_cond": "T_cond P2"},
}


def search_over(calc, given):
    """Inputs still open to a search."""
    return [k for k, same in SEARCH_OVER.get(calc.id, {}).items() if not set(same.split()) & set(given)]


def cycle_outputs(calc, given):
    """Results of a cycle that can be the target, before it is solved."""
    rates = cycles._RATES if not {"mdot", "Vd", "m"} & set(given) else set()
    return [sweep.short(v.label) for v in cycles.MODELS[calc.id].outputs
            if v.key not in given and v.key not in rates and not v.key.endswith("s") and "carnot" not in v.key.lower()]


def natural_range(calc, kwargs, name, compute):
    """Physical range of an input as (lo, hi) in SI, or None."""
    auto = _auto(calc, kwargs, compute)
    return auto[1:] if auto and auto[0] == name else None


def _range(calc, name, lo, hi):
    kind = next(f.qkind for f in calc.fields if f.name == name)
    return Sweep([lo, hi], [], (TYPED.get(name) or display.unit_for(kind)) if kind else "", kind, True)


def _auto(calc, kwargs, compute):
    if calc.group != CYCLES or calc.id not in AUTO:
        return None
    name, lo, hi = AUTO[calc.id]
    given = {k: v for k, v in kwargs.items() if v is not None and k not in ("sub", "k", "cp")}
    if name in given or cycles.values_missing(cycles.MODELS[calc.id], given) != 1:
        return None
    if isinstance(lo, str):
        ends = [kwargs.get(lo), kwargs.get(hi)]
        if None in ends:
            ends = _probe(calc, kwargs, name, lo, hi, compute)
        if not ends or ends[0] >= ends[1]:
            return None
        lo, hi = ends[0] * 1.001, ends[1] * 0.999
    return name, lo, hi


def _probe(calc, kwargs, name, lo, hi, compute):
    """End pressures of the cycle when they come from other data (e.g. T1)."""
    for x in _grid(1e3, 5e7, 12, True):
        try:
            data = compute(calc, {**kwargs, name: x}).data
            return data[lo], data[hi]
        except Exception:
            continue
    return None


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
    def __init__(self, calc, kwargs, name, compute, limits=(), auto=False):
        self.calc, self.kwargs, self.name, self.compute = calc, kwargs, name, compute
        self.limits, self.auto = list(limits), auto
        self.sw: Sweep = kwargs[name]
        self.key = name.rstrip("_")
        self.lo, self.hi = min(self.sw.values), max(self.sw.values)
        for lim in self.limits:
            if lim.field == name:
                self.lo, self.hi = (self.lo, min(self.hi, lim.value)) if lim.op == "l" else \
                                   (max(self.lo, lim.value), self.hi)
        if self.lo > self.hi:
            raise ValueError(f"{self.key}: the limits leave no value to search")
        self.n = FINE_GRID if auto or self.limits else GRID
        self.cache, self.data, self.solved = {}, {}, {}

    def flat(self, x):
        if x not in self.cache:
            set_prefix(None)
            try:
                with nullcontext() if self.solved is None else cycles.searching(self.solved):
                    res = self.compute(self.calc, {**self.kwargs, self.name: x})
                check_power(self.calc, res.data)
                self.data[x] = res.data
                self.cache[x] = sweep.flatten(res)
            except Exception as exc:
                self.cache[x] = exc
        return self.cache[x]

    def value(self, x, key):
        flat = self.flat(x)
        if isinstance(flat, Exception):
            return None
        if key == self.key:
            return x
        return _float(flat[key]) if key in flat else None

    def grid(self):
        with _fine():
            return [(x, self.flat(x)) for x in _grid(self.lo, self.hi, self.n, self.auto)]

    # Limits

    def excess(self, x, lim):
        """How far x is past the limit, relative; negative inside, None if unknown."""
        flat = self.flat(x)
        if isinstance(flat, Exception):
            return None
        data = {**self.data[x], self.key: x} if lim.field == self.name else self.data[x]
        return limit_excess(self.calc, self.kwargs, data, flat, lim)

    def worst(self, x):
        """Largest excess over all limits; inf when it cannot be computed."""
        over = [self.excess(x, lim) for lim in self.limits]
        if isinstance(self.flat(x), Exception) or None in over:
            return math.inf
        return max(over, default=-1.0)

    def allowed(self, x):
        return self.worst(x) <= SLACK

    def _check_limits(self, pts):
        """Stop at names or units that never match a result."""
        ok = [x for x, f in pts if not isinstance(f, Exception)]
        for lim in self.limits:
            if ok and all(self.excess(x, lim) is None for x in ok):
                raise ValueError(f"'{lim.key}' is not a numeric result here. "
                                 f"Options: {', '.join(k for k in self.cache[ok[0]] if self._numeric(k, ok))}")

    def _numeric(self, k, ok):
        return any(k in self.cache[x] and _float(self.cache[x][k]) is not None for x in ok)

    def _boundary(self, inside, outside):
        """Last allowed point between an allowed and a refused one."""
        if math.isfinite(self.worst(outside)) and self.worst(inside) < 0:
            from scipy.optimize import brentq
            x = brentq(lambda t: min(self.worst(t), 1e6), inside, outside, xtol=1e-10 * abs(inside or 1), rtol=1e-10)
            if self.allowed(x):
                return x
        for _ in range(50):
            if abs(outside - inside) <= 1e-9 * abs(inside or 1):
                break
            mid = (inside + outside) / 2
            inside, outside = (mid, outside) if self.allowed(mid) else (inside, mid)
        return inside

    def _seed(self, xs):
        """An allowed point between grid points, when no grid point is allowed."""
        i = min(range(len(xs)), key=lambda j: self.worst(xs[j]))
        if math.isinf(self.worst(xs[i])):
            return None
        a, b = xs[max(i - 1, 0)], xs[min(i + 1, len(xs) - 1)]
        x = _refine(lambda t: min(self.worst(t), 1e6), a, b, (b - a) * 1e-6)
        if self.allowed(x):
            return x
        x = min((x, xs[i]), key=self.worst)
        over = max(self.limits, key=lambda lim: self.excess(x, lim))
        raise ValueError(f"No {self.key} from {self._x_text(self.lo)} to {self._x_text(self.hi)} {self.sw.unit}".rstrip()
                         + f" meets the limits. The closest, {self.key} = {self._x_text(x)} {self.sw.unit}".rstrip()
                         + f", breaks {over}.")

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
        hits = names_like(self.calc, self.kwargs, text, names)
        if not hits:
            raise ValueError(f"'{text}' is not a numeric output. Options: {', '.join(names)}")
        return hits[0]

    def run(self, target, sense):
        outputs = self.outputs()
        own = target == self.key or target not in outputs and sweep.normalize(target) == sweep.normalize(self.key)
        if own and not self.limits:
            raise ValueError(f"{self.key} is the input being searched; add a limit on a result (e.g. T2=l=400K)")
        key = self.key if own else target if target in outputs else self.match(target)
        sign = 1 if sense == "min" else -1
        with _fine():
            self._check_limits(self.grid())
            best = self._best(key, sign)
            active = [lim for lim in self.limits if abs(self.excess(best[0], lim)) <= ACTIVE_TOL]
            self.target, self.best, self.active, self.own = key, best, active, own
            self.curve = curve = sorted((t, self.value(t, key), self.allowed(t)) for t in self.data if self.value(t, key) is not None)
        set_prefix(None)
        try:
            res = self.compute(self.calc, {**self.kwargs, self.name: best[0]})
        except ValueError:
            if not self.solved:
                raise
            res = None
        if self.solved and not (res and _same(self.data[best[0]], res.data)):
            self.cache, self.data, self.solved = {}, {}, None
            return self.run(target, sense)
        flat = sweep.flatten(res)
        text, unit, _ = flat.get(key, (num(best[1]), "", False))
        x_text = f"{self._x_text(best[0])} {self.sw.unit}".rstrip()
        res.summary = f"{SENSES[sense]} {key} = {x_text}" if own else \
            f"{SENSES[sense]} {key} = {text} {unit}".rstrip() + f" at {self.key} = {x_text}"
        if active:
            res.summary += f", limited by {' and '.join(map(str, active))}"
        self.notes = self._notes(best, [y for _, y, ok in curve if ok], active, key, sense)
        res.notes += self.notes
        res.plot_name = f"{self.calc.id}_{sense}_{self.key}"
        if not own:
            res.plot = lambda: _figure(self, curve, best, key, unit, sense, res.title)
        return res

    def _best(self, key, sign):
        xs = [x for x, _ in self.grid()]
        good = [x for x in xs if self.allowed(x) and self.value(x, key) is not None]
        if not good:
            seed = self._seed(xs) if self.limits else None
            if seed is None or self.value(seed, key) is None:
                raise ValueError(f"{key} could not be computed in this range")
            good, xs = [seed], sorted(xs + [seed])
        score = lambda t: sign * self.value(t, key)
        x = min(good, key=score)
        top = max(map(score, good)) + (abs(score(x)) or 1)
        i = xs.index(x)
        a, b = xs[max(i - 1, 0)], xs[min(i + 1, len(xs) - 1)]
        if self.limits:
            a, b = (e if self.allowed(e) else self._boundary(x, e) for e in (a, b))
        inner = x if key == self.key else _refine(lambda t: score(t) if self.allowed(t) and self.value(t, key) is not None else top,
                        a, b, (b - a) * 1e-5)
        tries = [x] + [t for t in (a, b, inner) if self.allowed(t) and self.value(t, key) is not None]
        x = min(tries, key=score)
        return x, self.value(x, key)

    def _notes(self, best, ys, active, key, sense):
        x, notes = best[0], []
        if self.auto:
            notes.append(f"{self.key} was searched from {self._x_text(self.lo)} to {self._x_text(self.hi)} "
                         f"{self.sw.unit}".rstrip() + ".")
        if max(ys) == min(ys):
            notes.append(f"{key} does not change with {self.key} in this range.")
        elif not active and min(x - self.lo, self.hi - x) <= (self.hi - self.lo) * 1e-4:
            notes.append(f"The {SENSES[sense].lower()} is at the edge of the range"
                         + ("." if self.auto else "; widen it to check."))
        work = [d["w_net"] for d in self.data.values() if self.calc.group == CYCLES and "eta_carnot" in d]
        if work and self.data[x]["w_net"] < 0.5 * max(work):
            share = 100 * self.data[x]["w_net"] / max(work)
            notes.append(f"The net work here is only {share:.0f} % of the largest in this range; "
                         "a limit on it (w_net=g=...) may give a more useful design.")
        failed = sum(isinstance(f, Exception) for _, f in self.grid())
        if failed and not self.auto:
            notes.append(f"{failed} of {self.n} search points failed (e.g. {self._errors()[0]}).")
        return notes

    def _x_text(self, x):
        try:
            if self.sw.kind:
                return f"{from_si(x, self.sw.unit, self.sw.kind):.6g}"
            return f"{x / _number('1' + self.sw.unit):.6g}"
        except (ValueError, ZeroDivisionError):
            return f"{x:.6g}"


def _same(a, b):
    """The search and the full solution agree."""
    return all(math.isclose(v, b[k], rel_tol=1e-4, abs_tol=1e-4) for k, v in a.items()
               if isinstance(v, float) and isinstance(b.get(k), float) and not math.isnan(v) and not math.isnan(b[k]))


def _plain(name):
    return re.sub(r"[()_]", "", sweep.normalize(name))


def _float(cell):
    text, unit, _ = cell
    try:
        return float(text) * (1000 if unit in _UNKILO else 1)
    except ValueError:
        return None


def _grid(a, b, n, log=False):
    if log:
        return [a] + [a * (b / a) ** (i / (n - 1)) for i in range(1, n - 1)] + [b]
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def _refine(f, a, b, tol):
    from scipy.optimize import minimize_scalar
    if b <= a:
        return a
    return minimize_scalar(f, bounds=(a, b), method="bounded", options={"xatol": tol}).x


def _figure(search, curve, best, key, unit, sense, title):
    import matplotlib.pyplot as plt
    xs = [float(search._x_text(x)) for x, _, _ in curve]
    ys = [y for _, y, _ in curve]
    outside = [not ok for _, _, ok in curve]
    scale = 1000 if unit in _UNKILO else 1
    fig, ax = plt.subplots()
    ax.plot(xs, [y / scale for y in ys], marker="o", markersize=3, label=key)
    if any(outside):
        ax.plot([x for x, o in zip(xs, outside) if o], [y / scale for y, o in zip(ys, outside) if o], marker="x",
                linestyle="none", color="gray", label="outside the limits")
    ax.plot([float(search._x_text(best[0]))], [best[1] / scale], marker="o", markersize=9, linestyle="none", zorder=5,
            label=f"{SENSES[sense].lower()}")
    x_unit = search.sw.unit
    ax.set_xlabel(f"{search.key} ({x_unit})" if x_unit else search.key)
    ax.set_ylabel(f"{key} ({unit})" if unit else key)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig
