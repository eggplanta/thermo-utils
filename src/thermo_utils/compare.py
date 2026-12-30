"""Compare fluids in one calculation: a ranked table, or one curve per fluid over a swept input."""

from dataclasses import dataclass

from thermo_utils import optimize, substances, sweep, units
from thermo_utils.calcs import CYCLES, SUBSTANCE, Sweep, parse_value
from thermo_utils.plots import ACCENT, DIM
from thermo_utils.result import Result
from thermo_utils.units import set_molar_mass, set_prefix

MAX_FLUIDS = 8
MAX_POINTS = 200
SKIP = ("info",)

# Columns of the terminal table; the CSV has every result
_POWER = ("eta", "w_net", "q_in", "q_out", "bwr", "mep")
COLUMNS = {
    "refrigeration": ("COP", "P1", "P2", "T2", "w_c", "q_L", "q_vol", "Qdot_L", "Wdot"),
    "rankine": (*_POWER, "P1", "P3", "T3", "x4"),
    "rankine-reheat": (*_POWER, "P1", "P3", "P4", "x6"),
    "rankine-regen": (*_POWER, "P1", "P2", "P5", "y", "x7"),
    "otto": (*_POWER, "r", "T2", "P3", "T4"),
    "diesel": (*_POWER, "r", "rc", "T2", "P3", "T4"),
    "brayton": (*_POWER, "rp", "T2", "T4"),
    "brayton-regen": (*_POWER, "rp", "T2", "T5"),
}


@dataclass
class Fluid:
    label: str
    kwargs: dict
    limits: list
    molar_mass: float | None


# Reading the list

def _found(text):
    if text.isdigit():
        return False
    try:
        substances.get(text)
        return True
    except ValueError:
        return False
    finally:
        substances.NOTICES.pop(text, None)


def split_fluids(text):
    """'R134a,R290' or 'R134a;R290' -> (names, unknown); a comma inside a name ('1,2-dichloroethane') is kept."""
    if ";" in text:
        parts = [t.strip() for t in text.split(";") if t.strip()]
        return [t for t in parts if _found(t)], [t for t in parts if not _found(t)]
    parts = [t.strip() for t in text.split(",") if t.strip()]
    names, unknown, start = [], [], 0
    while start < len(parts):
        for end in range(start + 1, len(parts) + 1):
            name = ",".join(parts[start:end])
            if _found(name):
                names.append(name)
                start = end
                break
        else:
            if _found(text):
                return [text], []
            unknown.append(parts[start])
            start += 1
    return names, unknown


def names_in(calc, text):
    """(fluids, unknown) typed in one input, checked."""
    names, unknown = split_fluids(text)
    if unknown and not names:
        raise ValueError(f"Not found in the database: {', '.join(unknown)}. Try the English name or the CAS number.")
    if len(names) > 1 and calc.id in SKIP:
        raise ValueError(f"{calc.id} takes one substance at a time")
    if len({n.lower() for n in names}) < len(names):
        raise ValueError("The same fluid appears twice in the list")
    if len(names) > MAX_FLUIDS:
        raise ValueError(f"{len(names)} fluids; the limit is {MAX_FLUIDS}")
    return names, unknown


def find(calc, texts):
    """(field name, fluids) of the input with a list of fluids, or None, and a warning per unknown fluid.

    A list left with one fluid becomes a single fluid in texts."""
    lists, warnings = {}, []
    for f in calc.fields:
        if f.type == SUBSTANCE and any(c in texts[f.name] for c in ",;"):
            names, unknown = names_in(calc, texts[f.name])
            warnings += [f'Fluid "{n}" was not found in the database and was ignored.' for n in unknown]
            if len(names) > 1:
                lists[f.name] = names
            else:
                texts[f.name] = "".join(names)
    if len(lists) > 1:
        raise ValueError(f"Compare fluids in one input at a time (got {', '.join(lists)})")
    return next(iter(lists.items()), None), warnings


def prepare(calc, texts, name, names, limits, marked=None):
    """Inputs of each fluid, read again because units per kg depend on it."""
    fluids = []
    for label in names:
        kwargs = {f.name: None if f.name == marked else parse_value(f, label if f.name == name else texts[f.name])
                  for f in calc.fields}
        fluids.append(Fluid(label, kwargs, [optimize.parse_limit(calc, x) for x in limits], units._MOLAR_MASS[0]))
    return fluids


# Running

def run(calc, fluids, compute, target=None, sense=None, marked=None):
    if sense and (found := _search(calc, fluids, compute, target, sense, marked)):
        return _table(calc, fluids, *found, target, sense)
    swept = sweep.find(fluids[0].kwargs)
    if swept and fluids[0].limits:
        raise ValueError("limits need --max <output> or --min <output>")
    if len(swept) > 1:
        raise ValueError("With a list of fluids, sweep only one input")
    _check_data(calc, fluids[0], sense)

    def one(fluid, **changes):
        set_prefix(None)
        set_molar_mass(fluid.molar_mass)
        return compute(calc, {**fluid.kwargs, **changes})

    if swept:
        return _curves(calc, fluids, swept[0], one)
    results, errors = {}, {}
    for f in fluids:
        try:
            res = one(f)
            if sense:
                optimize.check_power(calc, res.data)
            results[f.label] = res
        except Exception as exc:
            errors[f.label] = str(exc)
    return _table(calc, fluids, results, errors, {}, target, sense)


def _search(calc, fluids, compute, target, sense, marked):
    """(results, errors, searches) with each fluid at its own optimum; None when all inputs are fixed."""
    results, errors, searches, fixed = {}, {}, {}, 0
    for f in fluids:
        set_prefix(None)
        set_molar_mass(f.molar_mass)
        try:
            search = optimize.prepare(calc, f.kwargs, f.limits, compute, marked)
            results[f.label] = search.run(target, sense)
            searches[f.label] = search
        except Exception as exc:
            fixed += isinstance(exc, optimize.NoSearch)
            errors[f.label] = str(exc)
    return None if fixed == len(fluids) else (results, errors, searches)


def _check_data(calc, fluid, sense):
    """Say which value is missing, or how to search it."""
    missing = optimize.missing_data(calc, fluid.kwargs)
    if not missing:
        return
    opens, text = missing
    if sense and len(opens) == 1:
        text += (f" To find the best {opens[0]} of each fluid, use {opens[0]}=x with both limits "
                 f"({opens[0]}=g=value {opens[0]}=l=value).")
    raise ValueError(text)


def _curves(calc, fluids, name, one):
    sw, key = fluids[0].kwargs[name], name.rstrip("_")
    if sw.search:
        raise ValueError(f"{key}: a:b is a search range; add --max <output> or --min <output>, or use start:step:stop")
    if len(sw.values) * len(fluids) > MAX_POINTS:
        raise ValueError(f"{len(sw.values)} values × {len(fluids)} fluids; the limit is {MAX_POINTS} points in total")
    labels = [f.label for f in fluids]
    res = sweep.grid(calc, (sw, Sweep(fluids, labels)), (key, "fluid"),
                     lambda i, j: one(fluids[j], **{name: fluids[j].kwargs[name].values[i]}),
                     f"{calc.title} — sweep of {key} by fluid", f"{calc.id}_fluids_{key}")
    res.data["grid"]["curves"] = True
    _tidy(res, fluids)
    return res


def _tidy(res, fluids):
    """Drop the zero q and w of each process and join notes that differ only in the fluid."""
    res.sections = [(h, [r for r in rows if "→" not in r[0]]) for h, rows in res.sections]
    names = {v.name for f in fluids for v in f.kwargs.values() if hasattr(v, "coolprop")}
    groups = {}
    for note in res.notes:
        name = next((n for n in names if note.startswith(f"{n} from its ")), None)
        rest = note[len(name):] if name else note
        groups.setdefault(rest, []).append(name)
    res.notes = [", ".join(ns) + rest.replace(" from its ", " from their ", 1) if len(ns) > 1 and ns[0]
                 else (ns[0] or "") + rest for rest, ns in groups.items()]


def _table(calc, fluids, results, errors, searches, target, sense):
    """One row per fluid; with searches, each one at its own optimum."""
    flats, breaks = {n: sweep.flatten(r) for n, r in results.items()}, {}
    set_prefix(None)
    if not flats:
        label, error = next(iter(errors.items()))
        if len(set(errors.values())) == 1:
            raise ValueError(error)
        raise ValueError(f"Every fluid failed. {label}: {error}")
    for f in fluids:
        if f.label in flats:
            breaks[f.label] = [] if searches else _broken(calc, f, results[f.label].data, flats[f.label])
    best = next(iter(searches.values()), None)
    if best:
        _put_optimum(flats, searches, best.key)

    ok = list(flats.values())
    const, vary = sweep._split_keys(ok, ok, []) if len(ok) > 1 else ([], list(ok[0]))
    same = not vary
    if same:
        const, vary = [k for k in const if ok[0][k][2]], [k for k in const if not ok[0][k][2]]
    numeric = [k for k in vary if any(sweep._is_number(p[k][0]) for p in ok if k in p)]
    key = best.target if best else _pick(calc, fluids[0], target, numeric) if target else None
    if best:
        lead = list(dict.fromkeys((key, best.key)))
        const = [k for k in const if k not in lead]
        vary = lead + [k for k in vary if k not in lead]
    order = list(flats)
    if key:
        sign = -1 if sense == "max" else 1
        value = {n: optimize._float(p[key]) if key in p else None for n, p in flats.items()}
        order.sort(key=lambda n: (bool(breaks[n]), value[n] is None, sign * (value[n] or 0)))

    first = results[order[0]]
    res = Result(f"{calc.title} — comparison of fluids", sections_first=True, plot_name=f"{calc.id}_fluids",
                 model=first.model, equations=first.equations)
    rows = res.section("Constant")
    for k in const:
        text, unit, given = ok[0][k]
        rows.append((k, f"{text} {unit}".strip(), given))
    shown = _columns(calc, fluids[0], key, vary)
    if best:
        shown = lead + [k for k in shown if k not in lead]
    limited = bool(fluids[0].limits)
    last = {n: ", ".join(map(str, searches[n].active if best else breaks[n])) for n in flats}
    head = "Limited by" if best else "Limit broken"
    headers = ["Fluid"] + [f"{k}\n{sweep._unit(ok, k)}" if sweep._unit(ok, k) else k for k in shown]
    table = []
    for n in order + list(errors):
        p = flats.get(n, {})
        cells = [(n, True)] + [(p[k][0], p[k][2]) if k in p else (sweep.MISSING, False) for k in shown]
        if limited:
            cells.append((last.get(n) or ("ok" if n in flats and not best else sweep.MISSING), False))
        table.append(cells)
    res.tables.append(("Fluids", headers + ([head] if limited else []), table))

    heads = ["fluid"] + [sweep._csv_head(k, sweep._unit(ok, k)) for k in vary]
    res.export = (heads + ([head.lower()] if limited else []),
                  [[n] + [flats[n][k][0] if k in flats[n] else "" for k in vary]
                   + ([last[n]] if limited else []) for n in order])
    if key:
        _rank_notes(res, order, flats, breaks, value, key, sense, sign)
    if best and not best.own:
        x, unit, _ = flats[order[0]][best.key]
        res.summary += f", at {best.key} = {x} {unit}".rstrip()
    own = {n: s.notes for n, s in searches.items()}
    res.notes += list(dict.fromkeys(t for n, r in results.items() for t in r.notes if t not in own.get(n, ())))
    _tidy(res, fluids)
    for note in dict.fromkeys(t for ts in own.values() for t in ts):
        res.notes.append(f"{', '.join(n for n, ts in own.items() if note in ts)}: {note}")
    if same:
        res.notes.append("These fluids give the same results here.")
    res.notes += [f"Failed: {n}: {e}" for n, e in errors.items()]
    res.plot_y = numeric
    if numeric:
        res.y = key or sweep.default_y([k for k in shown if k in numeric] or numeric)
        res.plot = lambda: _bars(res, order, flats, breaks)
    if best and not best.own:
        res.y = key
        res.plot_name = f"{calc.id}_fluids_{sense}_{best.key}"
        res.plot = lambda: _optima(res, [(n, searches[n]) for n in order], flats[order[0]][key][1])
    return res


def _put_optimum(flats, searches, key):
    """Add the searched input to the results, once."""
    names, unit = list(flats), next(iter(searches.values())).sw.unit
    texts = [searches[n]._x_text(searches[n].best[0]) for n in names]
    copies = [k for k in flats[names[0]] if sweep._copies_x(list(flats.values()), texts, unit, k)]
    for n, text in zip(names, texts):
        flats[n] = {key: (text, unit, False)} | {k: c for k, c in flats[n].items() if k != key and k not in copies}


def _rank_notes(res, order, flats, breaks, value, key, sense, sign):
    best, word = order[0], optimize.SENSES[sense]
    if value[best] is None:
        raise ValueError(f"{key} could not be computed for these fluids")
    if breaks[best]:
        res.notes.append("No fluid meets the limits.")
        return
    text, unit, _ = flats[best][key]
    res.summary = f"{word} {key} = {text} {unit}".rstrip() + f" with {best}"
    for n in order[1:]:
        if breaks[n] and value[n] is not None and sign * value[n] < sign * value[best]:
            text, unit, _ = flats[n][key]
            res.notes.append(f"{n} gives {key} = {text} {unit}".rstrip()
                             + f", but breaks {' and '.join(map(str, breaks[n]))}.")


def _broken(calc, fluid, data, flat):
    out = []
    for lim in fluid.limits:
        over = optimize.limit_excess(calc, fluid.kwargs, data, flat, lim)
        if over is None:
            numeric = [k for k, c in flat.items() if optimize._float(c) is not None]
            raise ValueError(f"'{lim.key}' is not a numeric result of {fluid.label}. Options: {', '.join(numeric)}")
        if over > optimize.SLACK:
            out.append(lim)
    return out


def _pick(calc, fluid, text, names):
    hits = optimize.names_like(calc, fluid.kwargs, text, names)
    if not hits:
        raise ValueError(f"'{text}' is not a result that changes with the fluid. Options: {', '.join(names)}")
    return hits[0]


def _columns(calc, fluid, key, vary):
    if calc.group != CYCLES or calc.id not in COLUMNS:
        return ([key] if key else []) + [k for k in vary if k != key]
    want = [key] if key else []
    for text in (*COLUMNS[calc.id], *(lim.key for lim in fluid.limits)):
        labels = optimize.labels_of(calc, fluid.kwargs, text)
        want += [k for k in vary if sweep.normalize(k) == sweep.normalize(text) or k in labels]
    return list(dict.fromkeys(want))


# Plot

def _optima(res, searches, unit):
    """One curve per fluid with a dot at its optimum."""
    import matplotlib.pyplot as plt
    scale = 1000 if unit in units._UNKILO else 1
    fig, ax = plt.subplots()
    outside, shown = [], []
    for name, s in searches:
        points = [(float(s._x_text(x)), y / scale, ok) for x, y, ok in s.curve]
        line, = ax.plot([p[0] for p in points], [p[1] for p in points], label=name)
        ax.plot([float(s._x_text(s.best[0]))], [s.best[1] / scale], marker="o", markersize=9, linestyle="none",
                color=line.get_color(), zorder=5, label=f"{name}, optimum")
        shown.append(line)
        outside += [p[:2] for p in points if not p[2]]
    if outside:
        shown += ax.plot(*zip(*outside), marker="x", linestyle="none", color="gray", label="outside the limits")
    s = searches[0][1]
    ax.set_xlabel(f"{s.key} ({s.sw.unit})" if s.sw.unit else s.key)
    ax.set_ylabel(f"{res.y} ({unit})" if unit else res.y)
    ax.set_title(res.title)
    ax.legend(handles=shown)
    fig.tight_layout()
    return fig


def _bars(res, order, flats, breaks):
    """One bar per fluid; the ones that break a limit in gray."""
    import matplotlib.pyplot as plt
    cells = [(n, *flats[n][res.y][:2]) for n in order if res.y in flats[n] and sweep._is_number(flats[n][res.y][0])]
    names, texts, unit = [c[0] for c in cells], *sweep.common_prefix([f"{t} {u}".strip() for _, t, u in cells])
    values = [float(t) for t in texts]
    fig, ax = plt.subplots()
    bars = ax.barh(names, values, height=0.6, color=[DIM if breaks[n] else ACCENT for n in names])
    ax.bar_label(bars, padding=4, labels=[
        f"{v:.4g}" + (f"  (breaks {', '.join(map(str, breaks[n]))})" if breaks[n] else "")
        for n, v in zip(names, values)])
    ax.margins(x=0.35 if any(breaks[n] for n in names) else 0.12)
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    axis = sweep._axis(f"{res.y}\n{unit}")
    ax.set_xlabel(axis)
    ax.set_title(res.title)
    fig.tight_layout()
    fig.data_rows = [["fluid", axis, "limit broken"]] + [[n, t, "; ".join(map(str, breaks[n]))]
                                                       for n, t in zip(names, texts)]
    return fig
