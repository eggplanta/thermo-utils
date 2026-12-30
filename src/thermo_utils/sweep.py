"""Run one calculation over the values of one or two inputs."""

import math
import re

from thermo_utils.calcs import Sweep
from thermo_utils.plots import _expand, _split
from thermo_utils.result import Result
from thermo_utils.units import apply_prefix, choose_prefix, set_prefix, to_si

MISSING = "—"
MAX_2D = 20
_GREEK = {"η": "eta", "ε": "eps", "φ": "phi", "γ": "gamma", "ω": "omega", "Δ": "d", "ξ": "xi", "σ": "sigma"}
_PREFERRED_Y = ("eta", "cop")
_AT = re.compile(r" at ([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?) ?([^\s,)]+)")


# Main results shown in the terminal
_POWER = ("eta", "w_net", "q_in", "q_out", "bwr", "mep")
MAIN = {
    "refrigeration": ("COP", "P1", "P2", "T2", "w_c", "q_L", "q_vol", "Q̇_L", "Ẇ"),
    "rankine": (*_POWER, "P1", "P3", "T3", "x4"),
    "rankine-reheat": (*_POWER, "P1", "P3", "P4", "x6"),
    "rankine-regen": (*_POWER, "P1", "P2", "P5", "y", "x7"),
    "otto": (*_POWER, "r", "T2", "P3", "T4"),
    "diesel": (*_POWER, "r", "rc", "T2", "P3", "T4"),
    "brayton": (*_POWER, "rp", "T2", "T4"),
    "brayton-regen": (*_POWER, "rp", "T2", "T5"),
    "device": ("T1", "P1", "P2", "Phase 2", "T2", "T2s", "V2", "Ws", "W", "W per kg", "ΔT", "ΔS", "Power"),
    "heat-exchanger": ("Th1", "Th2", "Tc1", "Tc2", "Q̇", "ε", "NTU", "LMTD", "ΔTmin", "ṁh", "ṁc", "UA", "U", "A", "Ṡgen"),
    "state": ("T", "P", "Phase", "V", "Z", "H", "S", "Cp", "Cv", "φ", "Density"),
    "pvt": ("T", "P", "Phase", "V", "Z", "Molar mass", "Density"),
    "delta": ("T1", "P1", "Phase 1", "T2", "P2", "Phase 2", "V1", "V2", "ΔH", "ΔS", "ΔU", "ΔG"),
    "saturation": ("Tsat", "Psat", "ΔHvap", "ΔSvap", "V liq", "V vap"),
}


def main(calc, names):
    """Main results among the names, in display order; all of them when the calculation has no list."""
    if calc.id not in MAIN:
        return list(names)
    return [k for want in MAIN[calc.id] for k in names if normalize(k) == normalize(want)]


def extra(calc, point, names):
    """Results left out of the terminal: not given and not a main one."""
    keep = main(calc, names)
    return [k for k in names if k not in keep and not point[k][2]]


def find(kwargs):
    names = [k for k, v in kwargs.items() if isinstance(v, Sweep)]
    if len(names) > 2:
        raise ValueError(f"Sweep at most two inputs at a time (got {', '.join(n.rstrip('_') for n in names)})")
    return names


def run(calc, kwargs, names, compute):
    if len(names) == 2:
        return _run2(calc, kwargs, names, compute)
    name = names[0]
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
    const, vary = _split_keys(points, ok, [key])
    vary = [k for k in vary if not _copies_x(points, sw.labels, sw.unit, k)]
    vary = list(dict.fromkeys(main(calc, vary) + vary))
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
    elif main(calc, vary):
        res.hidden = extra(calc, ok[0], [k for k in const + vary if k in ok[0]])
        res.y = default_y([k for k in main(calc, vary) if k in res.plot_y] or res.plot_y)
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


def _run2(calc, kwargs, names, compute):
    sws, keys = [kwargs[n] for n in names], [n.rstrip("_") for n in names]
    for sw, key in zip(sws, keys):
        if sw.search:
            raise ValueError(f"{key}: a:b is a search range; to sweep two inputs use start:step:stop or lists")
        if len(sw.values) > MAX_2D:
            raise ValueError(f"{key}: {len(sw.values)} points; with two swept inputs the limit is {MAX_2D} each")
    return grid(calc, sws, keys,
                lambda i, j: compute(calc, {**kwargs, names[0]: sws[0].values[i], names[1]: sws[1].values[j]}),
                f"{calc.title} — sweep of {keys[0]} and {keys[1]}", f"{calc.id}_sweep_{keys[0]}_{keys[1]}")


def grid(calc, sws, keys, point, title, plot_name):
    """Results over two inputs; point(i, j) runs one pair."""
    (s1, s2), (k1, k2) = sws, keys
    points, errors, results, xs1, xs2 = [], [], [], [], []
    for i, (v1, t1) in enumerate(zip(s1.values, s1.labels)):
        for j, (v2, t2) in enumerate(zip(s2.values, s2.labels)):
            set_prefix(None)
            xs1.append(t1)
            xs2.append(t2)
            try:
                results.append(point(i, j))
                flat = _relabel(flatten(results[-1]), v1, s1.kind, k1)
                points.append(_relabel(flat, v2, s2.kind, k2))
            except Exception as exc:
                points.append(None)
                errors.append(f"{k1} = {t1} {s1.unit}".rstrip() + f", {k2} = {t2} {s2.unit}".rstrip() + f": {exc}")
    set_prefix(None)
    ok = [p for p in points if p is not None]
    if not ok:
        raise ValueError(f"Every point failed. {errors[0]}")
    const, vary = _split_keys(points, ok, keys)
    vary = [k for k in vary if not _copies_x(points, xs1, s1.unit, k) and not _copies_x(points, xs2, s2.unit, k)]
    res = Result(title, sections_first=True, plot_name=plot_name, model=results[0].model,
                 equations=results[0].equations)
    rows = res.section("Constant")
    for k in const:
        text, unit, given = ok[0][k]
        rows.append((k, f"{text} {unit}".strip(), given))
    res.data["grid"] = {"keys": keys, "units": (s1.unit, s2.unit), "labels": (s1.labels, s2.labels),
                        "points": points, "ok": ok}
    res.data["prefix_texts"] = [f"{v} {u}" for p in ok for v, u, _ in p.values()]
    heads = [_csv_head(k1, s1.unit), _csv_head(k2, s2.unit)] + [_csv_head(k, _unit(ok, k)) for k in vary]
    res.export = (heads, [[a, b] + [p[k][0] if p and k in p else "" for k in vary]
                          for a, b, p in zip(xs1, xs2, points)])
    res.plot_y = [k for k in vary if any(_is_number(p[k][0]) for p in ok if k in p)]
    if res.plot_y:
        set_y(res, default_y(res.plot_y))
        res.plot = lambda: figure(res)
    res.notes = list(dict.fromkeys(n for r in results for n in r.notes)) + [f"Failed: {e}" for e in errors]
    if not vary:
        res.notes.append(f"No result changes with {k1} and {k2} in these ranges.")
    return res


def set_y(res, y):
    """Pick the output; with two swept inputs, rebuild its table."""
    res.y = y
    g = res.data.get("grid")
    if not g:
        return
    (k1, k2), (u1, u2), (l1, l2) = g["keys"], g["units"], g["labels"]
    unit = _unit(g["ok"], y)
    lead = f"{k1} \\ {k2}" + (f"\n{u1 or '–'} \\ {u2 or '–'}" if u1 or u2 else "")
    headers = [lead] + [f"{t}\n{unit}" if unit else t for t in l2]
    table, n = [], len(l2)
    for i, t1 in enumerate(l1):
        cells = [(t1, True)]
        for p in g["points"][i * n:(i + 1) * n]:
            cells.append((p[y][0], p[y][2]) if p and y in p else (MISSING, False))
        table.append(cells)
    res.tables = [(y, headers, table)]


def _csv_head(q, unit):
    return f"{q} ({unit})" if unit else q


def _copies_x(points, labels, unit, k):
    """Same values and unit as a swept column."""
    cells = [(p[k], x) for p, x in zip(points, labels) if p and k in p]
    if len(cells) < sum(p is not None for p in points):
        return False
    try:
        return all(u == unit and math.isclose(float(v), float(x), rel_tol=1e-9, abs_tol=1e-12)
                   for (v, u, _), x in cells)
    except ValueError:
        return False


def _split_keys(points, ok, swept):
    keys = list(dict.fromkeys(k for p in ok for k in p))
    const, vary = [], []
    for k in keys:
        if k in swept:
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
        state = next((n for start, n in STATES.items() if heading.startswith(start)), None)
        if state and (key == "Phase" or len(key) == 1):
            key = _state_name(key, state)
        elif key in out and heading:
            key = f"{key} ({heading})"
        out.setdefault(key, value)

    if res.pair:
        for state, rows in (("1", res.pair[0]), ("2", res.pair[2])):
            for label, text, *given in rows:
                for q, v, u in _rows(label, text):
                    put(_state_name(q, state), (v, u, bool(given and given[0])))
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


def _state_name(q, state):
    return f"Phase {state}" if q == "Phase" else f"{q}{state}"


def _item_key(q, item):
    if item in STREAMS:
        return _state_name(q, STREAMS[item])
    if item.isalnum() and len(item) <= 3:
        return f"{q}{item}"
    first = item.split()[0] if item else ""
    return f"{q} {first}" if "→" in first else f"{q} ({item})"


_NOT_BEFORE = {"in", "of", "at", "for", "to", "ln", "log", "exp"}


# Short names of states and labels

STATES = {"Inlet": "1", "Isentropic outlet": "2s", "Actual outlet": "2", "Outlet": "2"}
STREAMS = {"Hot in": "h1", "Hot out": "h2", "Cold in": "c1", "Cold out": "c2"}
SYMBOLS = {
    # Cycles
    "COP (refrigerator) = q_L/w_c": "COP", "COP (heat pump) = q_H/w_c": "COP_hp",
    "Carnot COP (T_evap, T_cond)": "COP_Carnot", "Compression work w_c (1→2)": "w_c",
    "Mean effective pressure MEP": "MEP", "Back work ratio": "bwr", "Net work per cycle": "W_cycle",
    "Evaporator temperature (saturation)": "T_evap", "Condenser temperature (saturation)": "T_cond",
    "Compressor isentropic efficiency": "η_c", "Turbine isentropic efficiency": "η_t",
    "Pump isentropic efficiency": "η_p", "Compression isentropic efficiency": "η_c",
    "Expansion isentropic efficiency": "η_e", "Engine speed (rpm)": "rpm", "Mass of gas per cycle": "m",
    "Entropy change s2 − s1": "Δs", "Superheat at the compressor inlet ΔT_sh (K)": "ΔT_sh (K)",
    "Subcooling at the condenser outlet ΔT_sc (K)": "ΔT_sc (K)",
    # Devices and heat exchanger
    "Isentropic work Ws": "Ws", "ΔS (entropy generated)": "ΔS", "Power ṅ·W": "Power",
    "ΔT1 (ends)": "ΔT1", "ΔT2 (ends)": "ΔT2", "Minimum ΔT (pinch)": "ΔTmin", "UA = Q̇/LMTD": "UA",
    "Q̇max = Cmin(Th1 − Tc1)": "Q̇max", "NTU = UA/Cmin": "NTU", "Cr = Cmin/Cmax": "Cr",
    # Properties
    "H residual (H_R)": "H_R", "S residual (S_R)": "S_R", "G residual (G_R)": "G_R",
    "-H_R(state 1)": "-H_R1", "+H_R(state 2)": "+H_R2", "-S_R(state 1)": "-S_R1", "+S_R(state 2)": "+S_R2",
    "ΔH ideal gas": "ΔH_ig", "ΔS ideal gas": "ΔS_ig",
    "V liquid": "V liq", "V vapor": "V vap", "Z liquid": "Z liq", "Z vapor": "Z vap",
    "ΔH vaporization": "ΔHvap", "ΔS vaporization": "ΔSvap", "Psat (correlation)": "Psat corr.",
    "ΔHvap (correlation)": "ΔHvap corr.", "V liquid (correlation)": "V liq corr.",
    # Heat, surface and solutions
    "Q = ΔH = ∫Cp dT": "Q", "ΔS = ∫Cp/T dT (constant P)": "ΔS", "Mean Cp for H  <Cp>H": "<Cp>H",
    "Mean Cp for S  <Cp>S": "<Cp>S", "ΔHvap at Tb (databank)": "ΔHvap at Tb", "ΔH fusion at Tm": "ΔHfus",
    "ΔH° combustion (water vapor)": "ΔH°c", "Adiabatic flame temperature": "T_ad", "Inlet temperature": "T_in",
    "Macleod-Sugden (parachor)": "Macleod-Sugden", "Solvent molar volume": "V solvent",
    "Dilute approximation Π ≈ x RT/V": "Π dilute",
}
_PATTERNS = [(re.compile(p), r) for p, r in (
    (r"([Tx]\d+s) \(isentropic\)", r"\1"), (r"Carnot efficiency \(.+\)", "η_Carnot"),
    (r"ΔHvap at .+ \(best available\)", "ΔHvap"), (r"ΔHvap at .+, (Riedel|Watson)", r"ΔHvap \1"),
    (r"Products: (\S+)", r"\1"), (r"[A-Z][a-z]+ (?:[a-z]+ )*(\S{1,2}) = .+", r"\1"),
)]


def short(label):
    """'Net work w_net' -> 'w_net'; other labels stay."""
    if label in SYMBOLS:
        return SYMBOLS[label]
    for pattern, name in _PATTERNS:
        if m := pattern.fullmatch(label):
            return m.expand(name)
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
    hits = [n for n in res.plot_y if normalize(n) == want] or \
        [n for n in res.plot_y if normalize(n).startswith(want)] or \
        [n for n in res.plot_y if normalize(n).replace("\u0307", "") == want]
    if not hits:
        raise ValueError(f"--y '{text}' is not a swept output. Options: {', '.join(res.plot_y)}")
    return hits[0]


def figure(res):
    import matplotlib.pyplot as plt
    if res.data.get("grid"):
        return _figure_curves(res) if res.data["grid"].get("curves") else _figure2(res)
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


def common_prefix(texts):
    """Numbers and unit of 'value unit' texts, all with the same energy prefix."""
    kilo = choose_prefix(texts)
    if kilo is not None:
        texts = [apply_prefix(t, kilo) for t in texts]
    return [t.partition(" ")[0] for t in texts], next((t.partition(" ")[2] for t in texts if t), "")


def _values(res):
    texts, unit = common_prefix([f"{p[res.y][0]} {p[res.y][1]}".strip() if p and res.y in p else ""
                                 for p in res.data["grid"]["points"]])
    return [float(t) if _is_number(t) else math.nan for t in texts], unit


def _figure_curves(res):
    """One curve of y per fluid over the swept input."""
    import matplotlib.pyplot as plt
    g = res.data["grid"]
    (k1, _), (u1, _), (xs, fluids) = g["keys"], g["units"], g["labels"]
    ys, unit = _values(res)
    fig, ax = plt.subplots()
    for j, name in enumerate(fluids):
        ax.plot([float(x) for x in xs], ys[j::len(fluids)], marker="o", markersize=4, label=name)
    ax.set_xlabel(_axis(f"{k1}\n{u1}"))
    ax.set_ylabel(_axis(f"{res.y}\n{unit}"))
    ax.set_title(f"{res.title.partition(' — ')[0]} — {res.y} by fluid")
    ax.legend()
    fig.tight_layout()
    return fig


def _figure2(res):
    """Filled contour of y over the two swept inputs."""
    import matplotlib.pyplot as plt
    import numpy as np
    g = res.data["grid"]
    (k1, k2), (u1, u2), (l1, l2) = g["keys"], g["units"], g["labels"]
    zs, unit = _values(res)
    x1, x2 = np.array(l1, dtype=float), np.array(l2, dtype=float)
    X, Y = np.meshgrid(x1, x2, indexing="ij")
    Z = np.ma.masked_invalid(np.array(zs).reshape(len(x1), len(x2)))
    fig, ax = plt.subplots()
    cs = ax.contourf(X, Y, Z, levels=14, cmap="viridis")
    ax.plot(X.ravel(), Y.ravel(), ls="none", marker="o", ms=3, color="white", mec="k", mew=0.4, alpha=0.8)
    xl, yl, zl = _axis(f"{k1}\n{u1}"), _axis(f"{k2}\n{u2}"), _axis(f"{res.y}\n{unit}")
    fig.colorbar(cs, ax=ax).set_label(zl)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title(res.title)
    fig.tight_layout()
    fig.data_rows = [[xl, yl, zl]] + [[a, b, "" if np.isnan(z) else f"{z:.8g}"]
                                      for (a, b), z in zip(((a, b) for a in l1 for b in l2), zs)]
    return fig
