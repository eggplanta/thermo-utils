import math
import re
from dataclasses import dataclass

R = 8.314462618

TEMPERATURE = "temperature"
PRESSURE = "pressure"
MOLAR_VOLUME = "molar_volume"
MOLAR_ENERGY = "molar_energy"
MOLAR_ENTROPY = "molar_entropy"
MASS_FLOW = "mass_flow"
VOLUME_FLOW = "volume_flow"
MOLAR_FLOW = "molar_flow"
POWER = "power"
DIMENSIONLESS = "dimensionless"
LENGTH = "length"
SURFACE_TENSION = "surface_tension"
CONCENTRATION = "concentration"
SPECIFIC_ENERGY = "specific_energy"
SPECIFIC_ENTROPY = "specific_entropy"
SPECIFIC_VOLUME = "specific_volume"
VOLUME = "volume"
MASS = "mass"
ENERGY = "energy"
VOLUMETRIC_ENERGY = "volumetric_energy"

BTU = 1055.05585262
LB = 0.45359237
LBMOL = 453.59237
FT3 = 0.028316846592

_FACTORS = {
    PRESSURE: {
        "pa": 1.0, "kpa": 1e3, "mpa": 1e6, "bar": 1e5, "mbar": 100.0,
        "atm": 101325.0, "psi": 6894.757293168, "psia": 6894.757293168,
        "mmhg": 133.322387415, "torr": 133.322368421, "kgf/cm2": 98066.5,
    },
    MOLAR_VOLUME: {
        "m3/mol": 1.0, "cm3/mol": 1e-6, "l/mol": 1e-3, "dm3/mol": 1e-3,
        "m3/kmol": 1e-3, "ml/mol": 1e-6, "ft3/lbmol": FT3 / LBMOL,
    },
    MOLAR_ENERGY: {
        "j/mol": 1.0, "kj/mol": 1e3, "j/kmol": 1e-3, "kj/kmol": 1.0,
        "cal/mol": 4.184, "kcal/mol": 4184.0, "btu/lbmol": BTU / LBMOL,
    },
    MOLAR_ENTROPY: {
        "j/(mol·k)": 1.0, "kj/(mol·k)": 1e3, "cal/(mol·k)": 4.184, "kcal/(mol·k)": 4184.0, "kj/(kmol·k)": 1.0,
        "btu/(lbmol·r)": BTU / LBMOL * 1.8,
    },
    MASS_FLOW: {
        "kg/s": 1.0, "kg/h": 1 / 3600, "kg/min": 1 / 60, "t/h": 1000 / 3600,
        "g/s": 1e-3, "lb/h": 0.45359237 / 3600,
    },
    VOLUME_FLOW: {
        "m3/s": 1.0, "m3/min": 1 / 60, "m3/h": 1 / 3600, "l/s": 1e-3, "l/min": 1e-3 / 60,
        "cfm": FT3 / 60,
    },
    MOLAR_FLOW: {
        "mol/s": 1.0, "kmol/s": 1e3, "kmol/h": 1000 / 3600, "mol/h": 1 / 3600,
        "mol/min": 1 / 60, "kmol/min": 1000 / 60,
    },
    POWER: {"w": 1.0, "kw": 1e3, "mw": 1e6, "hp": 745.699872, "cv": 735.49875, "btu/h": BTU / 3600,
            "kj/h": 1e3 / 3600, "tr": 12000 * BTU / 3600},
    LENGTH: {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "µm": 1e-6, "nm": 1e-9, "in": 0.0254},
    SURFACE_TENSION: {"n/m": 1.0, "mn/m": 1e-3, "dyn/cm": 1e-3, "j/m2": 1.0, "mj/m2": 1e-3},
    CONCENTRATION: {"mol/l": 1e3, "mmol/l": 1.0, "mol/m3": 1.0, "m": 1e3, "mm": 1.0, "mol/dm3": 1e3},
    DIMENSIONLESS: {"": 1.0},
}

# Mass-based units: SI per kg, converted with the molar mass of the substance
_MASS_FACTORS = {
    MOLAR_VOLUME: {"m3/kg": 1.0, "l/kg": 1e-3, "cm3/g": 1e-3, "ft3/lb": FT3 / LB},
    MOLAR_ENERGY: {"j/kg": 1.0, "kj/kg": 1e3, "kcal/kg": 4184.0, "j/g": 1e3, "cal/g": 4184.0, "btu/lb": BTU / LB},
    MOLAR_ENTROPY: {
        "j/(kg·k)": 1.0, "kj/(kg·k)": 1e3, "kcal/(kg·k)": 4184.0, "j/(g·k)": 1e3, "cal/(g·k)": 4184.0,
        "btu/(lb·r)": BTU / LB * 1.8,
    },
}
_MOLAR_MASS = [None]

_SPECIFIC = {SPECIFIC_ENERGY: MOLAR_ENERGY, SPECIFIC_ENTROPY: MOLAR_ENTROPY, SPECIFIC_VOLUME: MOLAR_VOLUME}
for _kind, _molar in _SPECIFIC.items():
    _FACTORS[_kind] = _MASS_FACTORS[_molar]
_FACTORS[VOLUME] = {"m3": 1.0, "l": 1e-3, "dm3": 1e-3, "cm3": 1e-6, "ml": 1e-6, "ft3": FT3, "in3": 1.6387064e-5}
_FACTORS[MASS] = {"kg": 1.0, "g": 1e-3, "lb": LB}
_FACTORS[ENERGY] = {"j": 1.0, "kj": 1e3, "mj": 1e6, "btu": BTU, "kcal": 4184.0, "cal": 4.184}
_FACTORS[VOLUMETRIC_ENERGY] = {"j/m3": 1.0, "kj/m3": 1e3, "mj/m3": 1e6, "btu/ft3": BTU / FT3}


def set_molar_mass(mw):
    """Molar mass in g/mol used by mass-based units (None for mixtures)."""
    _MOLAR_MASS[0] = mw


def _per_kg_to_molar(kind, u):
    mw = _MOLAR_MASS[0]
    if mw is None:
        raise ValueError(f"'{label(u)}' is per mass: it needs one substance to convert with the molar mass.")
    return _MASS_FACTORS[kind][u] * mw / 1000


def _molar_to_per_kg(kind, u):
    mw = _MOLAR_MASS[0]
    if mw is None:
        raise ValueError(f"'{label(u)}' is per mole: it needs one substance to convert with the molar mass.")
    return _FACTORS[_SPECIFIC[kind]][u] * 1000 / mw


def _is_molar(kind, u):
    return kind in _SPECIFIC and u in _FACTORS[_SPECIFIC[kind]]


_ALIASES = {
    "°c": "c", "ºc": "c", "degc": "c", "celsius": "c",
    "°f": "f", "ºf": "f", "degf": "f",
    "°r": "r", "ºr": "r", "kelvin": "k",
    "m³/mol": "m3/mol", "cm³/mol": "cm3/mol", "dm³/mol": "dm3/mol", "m³/kmol": "m3/kmol",
    "kgf/cm²": "kgf/cm2", "j/m²": "j/m2", "j/m³": "j/m3", "kj/m³": "kj/m3", "mj/m³": "mj/m3", "btu/ft³": "btu/ft3", "mj/m²": "mj/m2", "mol/m³": "mol/m3", "mol/dm³": "mol/dm3",
}
_ALIASES.update({"m³/kg": "m3/kg", "cm³/g": "cm3/g", "ft³/lb": "ft3/lb", "ft³/lbmol": "ft3/lbmol",
                 "m³": "m3", "dm³": "dm3", "cm³": "cm3", "ft³": "ft3", "in³": "in3", "cc": "cm3",
                 "ton": "tr", "tons": "tr", "m³/s": "m3/s", "m³/min": "m3/min", "m³/h": "m3/h"})
for _key in [k for t in (_FACTORS[MOLAR_ENTROPY], _MASS_FACTORS[MOLAR_ENTROPY]) for k in t]:
    _e, _n, _t = re.match(r"(.+)/\((.+)·(.)\)", _key).groups()
    for _form in ("{e}/{n}/{t}", "{e}/{n}{t}", "{e}/({n}{t})", "{e}/({n}.{t})", "{e}/{n}.{t}", "{e}/{n}·{t}",
                  "{e}/({n}*{t})", "{e}/({n}-{t})", "{e}/{n}-{t}"):
        _ALIASES[_form.format(e=_e, n=_n, t=_t)] = _key

DEFAULT_INPUT_UNITS = {
    TEMPERATURE: "K", PRESSURE: "bar", MOLAR_VOLUME: "cm3/mol",
    MOLAR_ENERGY: "J/mol", MOLAR_ENTROPY: "J/(mol·K)", MASS_FLOW: "kg/s", VOLUME_FLOW: "m3/s",
    MOLAR_FLOW: "mol/s", POWER: "kW", DIMENSIONLESS: "",
    LENGTH: "m", SURFACE_TENSION: "mN/m", CONCENTRATION: "mol/L",
    SPECIFIC_ENERGY: "kJ/kg", SPECIFIC_ENTROPY: "kJ/(kg·K)", SPECIFIC_VOLUME: "m3/kg",
    VOLUME: "L", MASS: "kg", ENERGY: "kJ", VOLUMETRIC_ENERGY: "kJ/m3",
}


@dataclass
class DisplayUnits:
    temperature: str = "K"
    pressure: str = "bar"
    molar_volume: str = "cm3/mol"
    molar_energy: str = "J/mol"
    molar_entropy: str = "J/(mol·K)"
    mass_flow: str = "kg/s"
    volume_flow: str = "m³/s"
    molar_flow: str = "mol/s"
    power: str = "kW"
    length: str = "m"
    surface_tension: str = "mN/m"
    concentration: str = "mol/L"
    specific_energy: str = "kJ/kg"
    specific_entropy: str = "kJ/(kg·K)"
    specific_volume: str = "m³/kg"
    volume: str = "L"
    mass: str = "kg"
    energy: str = "kJ"
    volumetric_energy: str = "kJ/m³"
    min_decimals: int = 4
    follow_typed: bool = True
    hide_logo: bool = False
    hide_equations: bool = False

    def unit_for(self, kind):
        return getattr(self, kind, "")

    def adopt(self, kind, unit, force=False, name=None):
        """Show results in the unit the user typed (first one per kind)."""
        if not (force or self.follow_typed):
            return
        if name:
            TYPED[name] = MARKED.get(name) or label(unit)
        if not force and _norm(unit) in _INPUT_ONLY:
            return
        if hasattr(self, kind) and (force or kind not in _ADOPTED):
            setattr(self, kind, label(unit))
            _ADOPTED.add(kind)
            basis = _MASS_BASIS.get(_norm(unit))
            if kind in _SPECIFIC and basis:
                basis = {k: basis[m] for k, m in _SPECIFIC.items() if m in basis}
            for other, u in (basis or {}).items():
                if other != kind and other not in _ADOPTED:
                    setattr(self, other, label(u))

    def save(self):
        """Store current units as the base restored by reset()."""
        _BASE.update({k: getattr(self, k) for k in self.__dataclass_fields__})

    def saved(self, key):
        """Unit set in the units menu, ignoring units typed in the last calculation."""
        return _BASE.get(key, getattr(self, key))

    def reset(self):
        """Back to base units before a new calculation."""
        for k, v in _BASE.items():
            setattr(self, k, v)
        _ADOPTED.clear()
        TYPED.clear()
        MARKED.clear()
        _GIVEN.clear()
        _EXACT.clear()
        _PREFIX[0] = None


_INPUT_ONLY = {"tr"}


_BASES = [
    {MOLAR_VOLUME: "m3/kg", MOLAR_ENERGY: "kj/kg", MOLAR_ENTROPY: "kj/(kg·k)"},
    {MOLAR_VOLUME: "cm3/g", MOLAR_ENERGY: "j/g", MOLAR_ENTROPY: "j/(g·k)"},
    {MOLAR_VOLUME: "cm3/g", MOLAR_ENERGY: "cal/g", MOLAR_ENTROPY: "cal/(g·k)"},
    {MOLAR_VOLUME: "ft3/lb", MOLAR_ENERGY: "btu/lb", MOLAR_ENTROPY: "btu/(lb·r)"},
    {MOLAR_VOLUME: "ft3/lbmol", MOLAR_ENERGY: "btu/lbmol", MOLAR_ENTROPY: "btu/(lbmol·r)"},
]
_MASS_BASIS = {u: b for table in _MASS_FACTORS.values() for u in table for b in _BASES[:4] if u in b.values()}
_MASS_BASIS.update({u: _BASES[0] for table in _MASS_FACTORS.values() for u in table if u not in _MASS_BASIS})
_MASS_BASIS.update({u: _BASES[4] for u in _BASES[4].values()})
for _e, _s in (("j", "j/(mol·k)"), ("cal", "cal/(mol·k)")):
    for _u in (f"{_e}/mol", f"k{_e}/mol", _s, "k" + _s):
        _MASS_BASIS[_u] = {MOLAR_ENERGY: f"{_e}/mol", MOLAR_ENTROPY: _s}


_ADOPTED = set()
TYPED = {}
MARKED = {}
_GIVEN = set()
_EXACT = {}
_BASE = {}
display = DisplayUnits()
display.save()


_LABELS = {
    "k": "K", "c": "°C", "f": "°F", "r": "R",
    "pa": "Pa", "kpa": "kPa", "mpa": "MPa", "bar": "bar", "mbar": "mbar", "atm": "atm", "psi": "psi",
    "psia": "psia", "mmhg": "mmHg", "torr": "torr", "kgf/cm2": "kgf/cm²",
    "m3/mol": "m³/mol", "cm3/mol": "cm³/mol", "l/mol": "L/mol", "dm3/mol": "dm³/mol", "m3/kmol": "m³/kmol",
    "ml/mol": "mL/mol",
    "j/mol": "J/mol", "kj/mol": "kJ/mol", "j/kmol": "J/kmol", "kj/kmol": "kJ/kmol", "cal/mol": "cal/mol",
    "kcal/mol": "kcal/mol",
    "j/(mol·k)": "J/(mol·K)", "kj/(mol·k)": "kJ/(mol·K)", "cal/(mol·k)": "cal/(mol·K)", "kcal/(mol·k)": "kcal/(mol·K)", "kj/(kmol·k)": "kJ/(kmol·K)",
    "m3/kg": "m³/kg", "cm3/g": "cm³/g", "l/kg": "L/kg", "ft3/lb": "ft³/lb",
    "j/kg": "J/kg", "kj/kg": "kJ/kg", "kcal/kg": "kcal/kg", "btu/lb": "Btu/lb",
    "j/(kg·k)": "J/(kg·K)", "kj/(kg·k)": "kJ/(kg·K)", "kcal/(kg·k)": "kcal/(kg·K)", "btu/(lb·r)": "Btu/(lb·R)",
    "j/g": "J/g", "cal/g": "cal/g", "j/(g·k)": "J/(g·K)", "cal/(g·k)": "cal/(g·K)",
    "btu/lbmol": "Btu/lbmol", "btu/(lbmol·r)": "Btu/(lbmol·R)", "ft3/lbmol": "ft³/lbmol", "btu/h": "Btu/h",
    "m3/s": "m³/s", "m3/min": "m³/min", "m3/h": "m³/h", "l/s": "L/s", "l/min": "L/min", "cfm": "cfm",
    "kg/s": "kg/s", "kg/h": "kg/h", "kg/min": "kg/min", "t/h": "t/h", "g/s": "g/s", "lb/h": "lb/h",
    "mol/s": "mol/s", "kmol/s": "kmol/s", "kmol/h": "kmol/h", "mol/h": "mol/h", "mol/min": "mol/min",
    "kmol/min": "kmol/min",
    "w": "W", "kw": "kW", "mw": "MW", "hp": "hp", "cv": "cv", "kj/h": "kJ/h", "tr": "TR",
    "m": "m", "cm": "cm", "mm": "mm", "um": "µm", "µm": "µm", "nm": "nm", "in": "in",
    "n/m": "N/m", "mn/m": "mN/m", "dyn/cm": "dyn/cm", "j/m2": "J/m²", "j/m3": "J/m³", "kj/m3": "kJ/m³", "mj/m3": "MJ/m³", "btu/ft3": "Btu/ft³", "mj/m2": "mJ/m²",
    "mol/l": "mol/L", "mmol/l": "mmol/L", "mol/m3": "mol/m³", "mol/dm3": "mol/dm³",
    "m3": "m³", "l": "L", "dm3": "dm³", "cm3": "cm³", "ml": "mL", "ft3": "ft³", "in3": "in³",
    "kg": "kg", "g": "g", "lb": "lb", "j": "J", "kj": "kJ", "mj": "MJ", "btu": "Btu", "kcal": "kcal", "cal": "cal",
}


def label(unit):
    return _LABELS.get(_norm(unit), unit)


def _norm(unit):
    u = re.sub(r"lbm(?!ol)", "lb", unit.strip().lower().replace(" ", ""))
    return _ALIASES.get(u, u)


def units_of(kind):
    if kind == TEMPERATURE:
        return ["K", "C", "F", "R"]
    molar = list(_FACTORS[_SPECIFIC[kind]]) if kind in _SPECIFIC else []
    return list(_FACTORS[kind]) + list(_MASS_FACTORS.get(kind, {})) + molar


def to_si(value, unit, kind):
    u = _norm(unit)
    if kind == TEMPERATURE:
        if u in ("k", ""):
            return value
        if u == "c":
            return value + 273.15
        if u == "f":
            return (value - 32) * 5 / 9 + 273.15
        if u == "r":
            return value * 5 / 9
        raise ValueError(f"Unknown temperature unit '{unit}'")
    table = _FACTORS[kind]
    if u in _MASS_FACTORS.get(kind, {}):
        return value * _per_kg_to_molar(kind, u)
    if _is_molar(kind, u):
        return value * _molar_to_per_kg(kind, u)
    if u not in table:
        raise ValueError(f"Unknown unit '{unit}'. Options: {', '.join(label(o) for o in units_of(kind))}")
    return value * table[u]


def from_si(value, unit, kind):
    u = _norm(unit)
    if kind == TEMPERATURE:
        if u in ("k", ""):
            return value
        if u == "c":
            return value - 273.15
        if u == "f":
            return (value - 273.15) * 9 / 5 + 32
        if u == "r":
            return value * 9 / 5
        raise ValueError(f"Unknown temperature unit '{unit}'")
    if u in _MASS_FACTORS.get(kind, {}):
        return value / _per_kg_to_molar(kind, u)
    if _is_molar(kind, u):
        return value / _molar_to_per_kg(kind, u)
    return value / _FACTORS[kind][u]


_NUMBER = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*?)\s*$")


def parse_quantity(text, kind, default_unit=None):
    """Parse '25 C', '10atm' or '300' into an SI value."""
    match = _NUMBER.match(text.replace(",", "."))
    if not match:
        raise ValueError(f"Could not read a number from '{text}'")
    value = float(match.group(1))
    unit = match.group(2) or default_unit or DEFAULT_INPUT_UNITS[kind]
    return to_si(value, unit, kind)


_SNAP = {TEMPERATURE, PRESSURE, MOLAR_VOLUME, MOLAR_ENERGY, MOLAR_ENTROPY, SPECIFIC_ENERGY,
         SPECIFIC_ENTROPY, SPECIFIC_VOLUME, POWER, ENERGY}


# Minimum decimal places on top of 6 significant figures

_MAX_SIG = 10
_PLAIN = re.compile(r"-?\d+(\.\d+)?")


def mark_given(value):
    """Typed inputs keep the form the user typed."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        _GIVEN.add(float(value))


def _is_given(value):
    return any(math.isclose(value, g, rel_tol=1e-7, abs_tol=0.0) for g in _GIVEN)


def num(value, digits=6, si=None):
    text = f"{value:.{digits}g}"
    if digits != 6 or not _PLAIN.fullmatch(text) or _is_given(value if si is None else si):
        return text
    places = min(display.min_decimals, _MAX_SIG - len(f"{abs(value):.0f}"))
    if len(text.partition(".")[2]) < places:
        text = f"{value:.{places}f}"
    if _EXACT.setdefault(text, value) != value:
        _EXACT[text] = None
    return text


def fmt(value, kind=DIMENSIONLESS, unit=None, digits=6):
    if value is None:
        return "-"
    if kind == DIMENSIONLESS:
        return num(value, digits)
    unit = unit or display.unit_for(kind)
    try:
        shown = from_si(value, unit, kind)
    except ValueError:
        unit = DEFAULT_INPUT_UNITS[kind] if kind != MOLAR_ENERGY else "kJ/mol"
        shown = from_si(value, unit, kind)
    if kind in _SNAP and abs(shown) < 1e-9:
        shown = 0.0
    label = _LABELS.get(_norm(unit), unit)
    text = f"{num(shown, digits, value)} {label}"
    return text if _PREFIX[0] is None else apply_prefix(text, _PREFIX[0])


# Same energy prefix (J or kJ, cal or kcal) for a whole result

_KILO = {"J/mol": "kJ/mol", "J/(mol·K)": "kJ/(mol·K)", "cal/mol": "kcal/mol", "cal/(mol·K)": "kcal/(mol·K)",
         "J/kg": "kJ/kg", "J/(kg·K)": "kJ/(kg·K)", "J": "kJ", "cal": "kcal"}
_UNKILO = {v: k for k, v in _KILO.items()}
ENERGY_UNITS = {*_KILO, *_UNKILO}
_ENERGY_RE = re.compile(
    r"(?<![\w.])([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?) ("
    + "|".join(re.escape(u) for u in sorted([*_KILO, *_UNKILO], key=len, reverse=True))
    + r")(?![\w/(·²³])")
_PREFIX = [None]


def choose_prefix(texts):
    """True (kJ) when most energy values are 1000 or more in J."""
    big = small = 0
    for text in texts:
        for num, unit in _ENERGY_RE.findall(text):
            if abs(float(num)) * (1000 if unit in _UNKILO else 1) >= 1000:
                big += 1
            else:
                small += 1
    return None if big + small == 0 else big > small


def apply_prefix(text, kilo):
    def sub(m):
        value, unit = _EXACT.get(m.group(1)) or float(m.group(1)), m.group(2)
        if kilo and unit in _KILO:
            return f"{num(value / 1000)} {_KILO[unit]}"
        if not kilo and unit in _UNKILO:
            return f"{num(value * 1000)} {_UNKILO[unit]}"
        return m.group(0)
    return _ENERGY_RE.sub(sub, text)


def set_prefix(kilo):
    _PREFIX[0] = kilo
