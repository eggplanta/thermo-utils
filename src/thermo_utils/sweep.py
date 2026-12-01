"""Run one calculation over a list of values of one input."""

import math
import re

from thermo_utils.calcs import Sweep
from thermo_utils.plots import _expand, _split
from thermo_utils.result import Result
from thermo_utils.units import set_prefix, to_si

MISSING = "—"
_GREEK = {"η": "eta", "ε": "eps", "φ": "phi", "γ": "gamma", "ω": "omega", "Δ": "d", "ξ": "xi"}
_PREFERRED_Y = ("eta", "cop")
_AT = re.compile(r" at ([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?) ?([^\s,)]+)")


def find(kwargs):
    names = [k for k, v in kwargs.items() if isinstance(v, Sweep)]
    if len(names) > 1:
        raise ValueError(f"Sweep one input at a time (got {', '.join(n.rstrip('_') for n in names)})")
    return names[0] if names else None


def run(calc, kwargs, name, compute):
    sw, key = kwargs[name], name.rstrip("_")
    if sw.search:
        raise ValueError(f"{key}: a:b is a search range; add --max <output> or --min <output>")
    points, errors, results = [], [], []
    for value, text in zip(sw.values, sw.labels):
        set_prefix(None)
        try:
            results.append(compute(calc, {**kwargs, name: value}))
            points.append(_relabel(flatten(results[-1]), value, sw.kind, key))
        except Exception as exc:
            points.append(None)
            errors.append(f"{key} = {text} {sw.unit}".rstrip() + f": {exc}")
    set_prefix(None)
    ok = [p for p in points if p is not None]
    if not ok:
        raise ValueError(f"Every point failed. {errors[0]}")
    const, vary = _split_keys(points, ok, key)
    vary = [k for k in vary if not _copies_x(points, sw, k)]
    res = Result(f"{calc.title} — sweep of {key}", sections_first=True, plot_name=f"{calc.id}_sweep_{key}",
                 model=results[0].model, equations=results[0].equations)
    rows = res.section("Constant")
    for k in const:
        text, unit, given = ok[0][k]
        rows.append((k, f"{text} {unit}".strip(), given))
    headers = [f"{key}\n{sw.unit}" if sw.unit else key]
    headers += [f"{k}\n{_unit(ok, k)}" if _unit(ok, k) else k for k in vary]
    table = []
    for text, p in zip(sw.labels, points):
        cells = [(text, True)]
        cells += [(p[k][0], p[k][2]) if p and k in p else (MISSING, False) for k in vary]
        table.append(cells)
    res.tables.append(("Sweep", headers, table))
    res.plot_y = [k for k in vary if any(_is_number(p[k][0]) for p in ok if k in p)]
    res.y = default_y(res.plot_y)
    if res.plot_y:
        res.plot = lambda: figure(res)
    res.notes = list(dict.fromkeys(n for r in results for n in r.notes)) + [f"Failed: {e}" for e in errors]
    if not vary:
        res.notes.append(f"No result changes with {key} in this range.")
    return res


def _relabel(flat, value, kind, key):
    """'ΔG° at 500 K' becomes 'ΔG° at T' when 500 K is the swept value."""
    if kind is None:
        return flat
    out = {}
    for k, v in flat.items():
        m = _AT.search(k)
        if m:
            try:
                if math.isclose(to_si(float(m.group(1)), m.group(2), kind), value, rel_tol=1e-6):
                    k = k[:m.start()] + f" at {key}" + k[m.end():]
            except ValueError:
                pass
        out.setdefault(k, v)
    return out


def _copies_x(points, sw, k):
    """Same values and unit as the swept column."""
    cells = [(p[k], x) for p, x in zip(points, sw.labels) if p and k in p]
    if len(cells) < sum(p is not None for p in points):
        return False
    try:
        return all(u == sw.unit and math.isclose(float(v), float(x), rel_tol=1e-9, abs_tol=1e-12)
                   for (v, u, _), x in cells)
    except ValueError:
        return False


def _split_keys(points, ok, key):
    keys = list(dict.fromkeys(k for p in ok for k in p))
    const, vary = [], []
    for k in keys:
        if k == key:
            continue
        seen = [p.get(k) if p else None for p in points]
        values = [v for v, p in zip(seen, points) if p is not None]
        same = all(v is not None and v[:2] == values[0][:2] for v in values)
        (const if same else vary).append(k)
    return const, vary


def _unit(ok, k):
    return next((p[k][1] for p in ok if k in p), "")


# Flatten a result

def flatten(res):
    """{quantity: (value, unit, given)}"""
    out = {}

    def put(key, value, heading=""):
        if key in out and heading:
            key = f"{key} ({heading})"
        out.setdefault(key, value)

    if res.pair:
        for state, rows in (("1", res.pair[0]), ("2", res.pair[2])):
            for label, text, *given in rows:
                for q, v, u in _rows(label, text):
                    put(f"{q} ({state})", (v, u, bool(given and given[0])))
    for heading, headers, rows in res.tables:
        for cells in rows:
            item = cells[0][0].strip()
            for (text, given), head in zip(cells[1:], headers[1:]):
                q, _, unit = head.partition("\n")
                if not q.strip():
                    continue
                if unit.startswith("("):
                    unit = ""
                value, u = _split(text)
                put(_item_key(q.strip(), item), (value, unit or u, bool(given)), heading)
    rows = [(heading, q, (v, u, bool(given and given[0])))
            for heading, section in res.sections for label, text, *given in section
            for q, v, u in _rows(label, text)]
    names = {}
    for _, q, _ in rows:
        names.setdefault(short(q), set()).add(q)
    for heading, q, value in rows:
        s = short(q)
        put(s if len(names[s]) == 1 and s not in out else q, value, heading)
    return out


def _rows(label, text):
    for q, v, u in _expand(label, text):
        yield from _parts(q, v, u) if "," in u else [(q, v, u)]


def _parts(label, v, u):
    """'ΔT1, ΔT2 (ends)' = '12 K, 16 K' -> two rows; other composites stay whole."""
    text = f"{v} {u}"
    names, _, tail = label.partition(" (")
    names, values = names.split(", "), [_split(t) for t in text.split(", ")]
    if len(names) == len(values) and all(_is_number(x) for x, _ in values):
        suffix = f" ({tail}" if tail else ""
        return [(n + suffix, x, y) for n, (x, y) in zip(names, values)]
    return [(label, text, "")]


def _item_key(q, item):
    if item.isalnum() and len(item) <= 3:
        return f"{q}{item}"
    first = item.split()[0] if item else ""
    return f"{q} {first}" if "→" in first else f"{q} ({item})"


_NOT_BEFORE = {"in", "of", "at", "for", "to", "ln", "log", "exp"}


def short(label):
    """'Net work w_net' -> 'w_net'; other labels stay."""
    words = label.split()
    if len(words) < 2 or any(c in label for c in "=()") or " at " in label:
        return label
    if words[-2].lower() in _NOT_BEFORE or not _is_symbol(words[-1]):
        return label
    return words[-1]


def _is_symbol(word):
    return "_" in word or len(word) == 1 or not word.isascii()


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


# Plot

def normalize(name):
    name = name.lower()
    for g, latin in _GREEK.items():
        name = name.replace(g.lower(), latin)
    return name.replace(" ", "")


def default_y(names):
    for exact in (True, False):
        for want in _PREFERRED_Y:
            for n in names:
                if normalize(n) == want or not exact and normalize(n).startswith(want):
                    return n
    return names[0] if names else None


def match_y(res, text):
    want = normalize(text)
    hits = [n for n in res.plot_y if normalize(n) == want] or [n for n in res.plot_y if normalize(n).startswith(want)]
    if not hits:
        raise ValueError(f"--y '{text}' is not a swept output. Options: {', '.join(res.plot_y)}")
    return hits[0]


def figure(res):
    import matplotlib.pyplot as plt
    _, headers, rows = res.tables[0]
    j = next(i for i, h in enumerate(headers) if h.partition("\n")[0] == res.y)
    xs, ys = [], []
    for cells in rows:
        if _is_number(cells[0][0]) and _is_number(cells[j][0]):
            xs.append(float(cells[0][0]))
            ys.append(float(cells[j][0]))
    fig, ax = plt.subplots()
    ax.plot(xs, ys, marker="o", label=res.y)
    ax.set_xlabel(_axis(headers[0]))
    ax.set_ylabel(_axis(headers[j]))
    ax.set_title(res.title)
    fig.tight_layout()
    return fig


def _axis(header):
    q, _, unit = header.partition("\n")
    return f"{q} ({unit})" if unit else q
