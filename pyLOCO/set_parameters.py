import numpy as np
from collections import defaultdict
from typing import Optional, Sequence, Tuple, Any, Dict
from .config import _cfg_get  # your helper


# ---------- helpers ----------


def _is_array_like(x) -> bool:
    return isinstance(x, (list, tuple, np.ndarray))

def _commonname_index_map(ring) -> Dict[str, list]:
    """Map CommonName -> list of element indices in the ring."""
    m: Dict[str, list] = defaultdict(list)
    for i, el in enumerate(ring):
        name = getattr(el, "CommonName", None)
        if name is not None:
            m[name].append(i)
    return m

def _set_attr_value(elem: Any, attr_name: str, value: float, index: Optional[int]):
    """
    Set scalar attribute directly; for array-like attributes, write into the provided index.
    """
    try:
        cur = getattr(elem, attr_name)
    except AttributeError as e:
        fam = getattr(elem, "FamName", getattr(elem, "CommonName", "?"))
        raise AttributeError(f"Element {fam} has no attribute '{attr_name}'") from e

    if _is_array_like(cur):
        if index is None:
            raise ValueError(
                f"Attribute '{attr_name}' is array-like; provide an index in config "
                f"(e.g. quads_attr='PolynomB', quads_attr_index=1 or 'PolynomB[1]')."
            )
        arr = np.array(cur, copy=True)
        if not (0 <= index < arr.size):
            raise IndexError(f"{attr_name}[{index}] out of bounds for size {arr.size}")
        arr[index] = float(value)
        setattr(elem, attr_name, arr)
    else:
        setattr(elem, attr_name, float(value))


# ---------- attribute-based corrections ----------
def set_correction(
    ring,
    r: Sequence[float],
    elem_ind: Sequence,
    *,
    individuals: bool = True,
    block: str = "quads",
    config: Optional[object] = None
):
    """
    Apply corrections into the attribute defined in config for the given block
    ('quads' or 'skew_quads').

    Current behavior:
      - individuals=True:
          change exactly the supplied lattice element.
      - individuals=False:
          change exactly the explicitly supplied family members.

    CommonName expansion is disabled.
    """

    attr_name, idx = _resolve_attr_for_block(block, config)

    # ------------------------------------------------------------
    # Normalize inputs
    # ------------------------------------------------------------
    if np.isscalar(elem_ind):
        elem_ind = [int(elem_ind)]
    else:
        elem_ind = list(elem_ind)

    r = np.asarray(r, dtype=float).ravel()

    # ============================================================
    # INDIVIDUAL PARAMETERS
    # ============================================================
    if individuals:
        if len(r) != len(elem_ind):
            raise ValueError(
                f"len(r)={len(r)} != len(elem_ind)={len(elem_ind)} "
                "for individuals=True"
            )
        for val, i0 in zip(r, elem_ind):
            # One fit parameter changes exactly one selected lattice element.
            _set_attr_value(ring[int(i0)], attr_name, val, idx)

    # ============================================================
    # FAMILY PARAMETERS
    # ============================================================

    else:
        if len(r) != len(elem_ind):
            raise ValueError(
                f"len(r)={len(r)} != n_families={len(elem_ind)} "
                "for individuals=False"
            )
        for fam_val, fam in zip(r, elem_ind):
            # Family membership is explicit; do not expand by CommonName.
            for lattice_ordinal in fam:
                _set_attr_value(
                    ring[int(lattice_ordinal)], attr_name, fam_val, idx
                )

    return ring


# ---------- tilt corrections via R1/R2 ----------
def _make_R_mats(psi: float) -> Tuple[np.ndarray, np.ndarray]:
    """Build entrance/exit 6x6 rotation matrices (R1, R2) for a quadrupole tilt Ïˆ (radians)."""
    c, s = np.cos(psi), np.sin(psi)
    R1 = np.diag([c, c, c, c, 1.0, 1.0])
    R1[0, 2] = s;  R1[1, 3] = s
    R1[2, 0] = -s; R1[3, 1] = -s

    c2, s2 = np.cos(-psi), np.sin(-psi)
    R2 = np.diag([c2, c2, c2, c2, 1.0, 1.0])
    R2[0, 2] = s2;  R2[1, 3] = s2
    R2[2, 0] = -s2; R2[3, 1] = -s2
    return R1, R2

def _extract_psi_from_R1(R1: Optional[np.ndarray]) -> float:
    if not isinstance(R1, np.ndarray) or R1.shape != (6, 6):
        return 0.0
    return float(np.arctan2(R1[0, 2], R1[0, 0]))

def _set_R_mats(elem: Any, R1_attr: str, R2_attr: str, psi: float):
    R1, R2 = _make_R_mats(psi)
    setattr(elem, R1_attr, R1)
    setattr(elem, R2_attr, R2)

def _tilt_settings(config):
    entrance = _cfg_get(config, "quads_tilt_attr_R1", "R1")
    exit = _cfg_get(config, "quads_tilt_attr_R2", "R2")
    method = _cfg_get(config, "quads_tilt_method", "set").lower()
    if method not in ("set", "add"):
        raise ValueError("quads_tilt_method must be 'set' or 'add'")
    if not all(isinstance(attr, str) and attr for attr in (entrance, exit)) or entrance == exit:
        raise ValueError("Tilt entrance and exit attributes must be distinct names.")
    return entrance, exit, method


def _tilt_groups(ordinals, individuals):
    if np.isscalar(ordinals):
        ordinals = [ordinals]
    if individuals:
        groups = [[i] for selection in ordinals for i in _family_members(selection)]
    else:
        groups = [_family_members(selection) for selection in ordinals]
    indices = [i for group in groups for i in group]
    if any(not group for group in groups) or len(set(indices)) != len(indices):
        raise ValueError("Tilt selection contains an empty or overlapping group.")
    return groups


def _read_tilt(element, entrance, exit):
    """Read an unambiguous pure transverse roll, without touching translations."""
    identity = np.eye(6)
    r1 = np.asarray(getattr(element, entrance, identity))
    r2 = np.asarray(getattr(element, exit, identity))
    if r1.shape == r2.shape == (6, 6) and np.isfinite(r1).all() and np.isfinite(r2).all():
        angle = _extract_psi_from_R1(r1)
        expected = _make_R_mats(angle)
        if all(np.allclose(actual, nominal, rtol=0, atol=1e-12)
               for actual, nominal in zip((r1, r2), expected)):
            return angle
    raise ValueError(
        f"{element.FamName}: {entrance}/{exit} must be a consistent pair of pure transverse "
        "roll matrices. Composite or inconsistent transformations are unsupported."
    )


def _tilt_reference(ring, groups, config):
    entrance, exit, _ = _tilt_settings(config)
    return {i: _read_tilt(ring[i], entrance, exit) for group in groups for i in group}


def _apply_tilts(ring, values, groups, config, reference=None):
    """Apply absolute or relative tilts. A supplied reference is fixed by the fit."""
    entrance, exit, method = _tilt_settings(config)
    values = np.asarray(values, dtype=float).ravel()
    if len(values) != len(groups) or not np.isfinite(values).all():
        raise ValueError("Provide one finite tilt value per selected parameter.")
    if reference is None:
        reference = _tilt_reference(ring, groups, config)
    for value, group in zip(values, groups):
        for i in group:
            angle = value if method == "set" else reference[i] + value
            _set_R_mats(ring[i], entrance, exit, angle)


def set_correction_tilt(
    ring,
    psi_values: Sequence[float],
    elem_ind: Sequence,
    *,
    individuals: bool = True,
    config: Optional[object] = None,
):
    """Set absolute rolls or add radians to the current rolls of selected elements.

    The standalone add operation remains incremental. Fits use a separate fixed
    reference for their cumulative relative parameters.
    """
    _apply_tilts(ring, psi_values, _tilt_groups(elem_ind, individuals), config)
    return ring


def _parse_attr_and_index(
    spec: Optional[str],
    default_name: str,
    default_idx: Optional[int],
) -> tuple[str, Optional[int]]:
    """
    Accepts: None, 'K', 'PolynomB', 'PolynomB[1]', 'KickAngle[0]', ...
    Returns: (attr_name, index_or_None)
    """
    if not spec:
        return default_name, default_idx
    s = str(spec)
    if "[" in s and s.endswith("]"):
        name, idx_s = s[:-1].split("[", 1)
        return name, int(idx_s)
    return s, default_idx


def _get_attr_scalar(
    el,
    attr_name: str,
    idx: Optional[int]
) -> float:
    try:
        val = getattr(el, attr_name)
    except AttributeError as e:
        fam = getattr(el, "FamName", getattr(el, "CommonName", "?"))
        raise AttributeError(f"Element '{fam}' has no attribute '{attr_name}'") from e

    if np.isscalar(val):
        return float(val)

    arr = np.asarray(val, dtype=float)
    if idx is None:
        raise ValueError(
            f"Attribute '{attr_name}' is array-like; provide an index "
            f"(e.g. 'PolynomB[1]' or quads_attr_index=1)."
        )
    if not (0 <= idx < arr.size):
        raise IndexError(f"Index {idx} out of range for '{attr_name}' (size {arr.size}).")
    return float(arr[idx])

def _resolve_attr_for_block(block: str, config) -> Tuple[str, Optional[int]]:
    """Resolve the same field for initialization, differentiation and updates."""
    prefix, default = ("skew", "PolynomA") if block == "skew_quads" else ("quads", "PolynomB")
    return _parse_attr_and_index(
        _cfg_get(config, f"{prefix}_attr", default), default,
        _cfg_get(config, f"{prefix}_attr_index", 1),
    )


# Retain the reader name used by the numerical and analytical Jacobians.
_resolve_attr_for_block_read = _resolve_attr_for_block


def _family_members(group):
    """Treat a scalar family entry as a one-element family."""
    return [int(group)] if np.ndim(group) == 0 else [int(i) for i in group]


def _initial_values_for_block(ring, ords, *, block: str, individuals: bool, config=None, field=None):
    """Read each individual element or the representative of each explicit family."""
    attr, index = _resolve_attr_for_block(block, config) if field is None else field
    groups = ([int(i)] for i in ords) if individuals else map(_family_members, ords)
    values = []
    for group in groups:
        if not group:
            raise ValueError(f"Empty magnetic parameter group in {block}.")
        values.append(_get_attr_scalar(ring[group[0]], attr, index))
    return np.asarray(values, dtype=float)
