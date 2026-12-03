"""Pinned historical model plus explicit, unfrozen development variants."""
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

LEGACY_PATH = Path(__file__).resolve().parents[2] / "_archive/python_versions/noocracy_regime_model_python55.py"
LEGACY_HASH = "a548d03bb75214bf00f3f0f7af006b17017ddd83837896c90cf83a83d0443f0b"
LEGACY = "LEGACY-55/1"
CANDIDATE = "CANONICAL-CANDIDATE/0.1.0"
RISK = "C_INCREASING"
RESOURCE = "LEGACY_CLIPPED"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one match for {old!r}")
    return source.replace(old, new)


def load(version, risk=RISK, resource=RESOURCE):
    content = LEGACY_PATH.read_bytes()
    if sha256(content).hexdigest() != LEGACY_HASH:
        raise RuntimeError("Unexpected LEGACY-55 source hash")
    if version not in (LEGACY, CANDIDATE):
        raise ValueError(f"Unknown model version {version}")
    if risk not in (RISK, "C_DECREASING") or resource not in (RESOURCE, "FINITE_NET_PH"):
        raise ValueError("Unknown risk or resource option")
    if version == LEGACY and (risk, resource) != (RISK, RESOURCE):
        raise ValueError("LEGACY-55 equations cannot be changed")
    source = content.decode("utf-8")
    if risk == "C_DECREASING":
        source = replace_once(source, "0.2 * s.C / (s.C + 0.35) # dim correction",
                              "0.2 * 0.35 / (s.C + 0.35) # development risk option")
    if resource == "FINITE_NET_PH":
        source = replace_once(
            source, "        Enet = Eg * (1.0 - 1.0 / eta)",
            "        Eg_requested = Eg\n"
            "        Eg = min(Eg_requested, s.R / (p.dt * p.kR * (1.0 - 1.0 / eta)))\n"
            "        Enet = min(Eg * (1.0 - 1.0 / eta), s.R / (p.dt * p.kR))")
        source = replace_once(source, "        Efert = p.ro_fert * Eag",
                              "        Pext = min(Pext, s.Ph / p.dt)\n        Efert = p.ro_fert * Eag")
    equation_hash = sha256(source.encode("utf-8")).hexdigest()
    name = f"_mr05_engine_{equation_hash}"
    if name not in sys.modules:
        module = ModuleType(name)
        module.__file__ = str(LEGACY_PATH)
        sys.modules[name] = module
        try:
            exec(compile(source, module.__file__, "exec"), module.__dict__)
        except Exception:
            del sys.modules[name]
            raise
        module.pd = None
    return sys.modules[name], equation_hash
