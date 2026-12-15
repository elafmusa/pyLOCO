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

def set_correction_tilt(
    ring,
    psi_values: Sequence[float],   # radians
    elem_ind: Sequence,
    *,
    individuals: bool = True,
    config: Optional[object] = None,
):
    """
    Apply quadrupole tilts by writing R1/R2 computed from Ïˆ (radians).
    Config keys:
      - quads_tilt_attr_R1: 'R1' (default)
      - quads_tilt_attr_R2: 'R2' (default)
      - quads_tilt_method:  'set' or 'add' (default 'set')
    """
    R1_attr = _cfg_get(config, "quads_tilt_attr_R1", "R1")
    R2_attr = _cfg_get(config, "quads_tilt_attr_R2", "R2")
    method  = _cfg_get(config, "quads_tilt_method", "set").lower()
    if method not in ("set", "add"):
        raise ValueError("quads_tilt_method must be 'set' or 'add'")

    # normalize inputs
    psi_values = np.asarray(psi_values, dtype=float).ravel()
    if np.isscalar(elem_ind):
        elem_ind = [int(elem_ind)]
    else:
        elem_ind = list(elem_ind)

    #cn_map = _commonname_index_map(ring)

    def _apply(el, psi):
        if method == "add":
            psi0 = _extract_psi_from_R1(getattr(el, R1_attr, None))
            _set_R_mats(el, R1_attr, R2_attr, psi0 + float(psi))
        else:
            _set_R_mats(el, R1_attr, R2_attr, float(psi))

    #if individuals:
    #    if len(psi_values) != len(elem_ind):
    #        raise ValueError(f"len(psi_values)={len(psi_values)} != len(elem_ind)={len(elem_ind)} (individuals=True)")
    #    for psi, i0 in zip(psi_values, elem_ind):
    #        cname = getattr(ring[i0], "CommonName", None)
    #        targets = cn_map.get(cname, [i0]) if cname is not None else [i0]
    #        for ti in targets:
    #            _apply(ring[ti], psi)

    if individuals:
        if len(psi_values) != len(elem_ind):
            raise ValueError(
                f"len(psi_values)={len(psi_values)} != "
                f"len(elem_ind)={len(elem_ind)} (individuals=True)"
            )

        for psi, i0 in zip(psi_values, elem_ind):
            _apply(ring[int(i0)], psi)
    #else:
    #    if len(psi_values) != len(elem_ind):
    #        raise ValueError(f"len(psi_values)={len(psi_values)} != n_families={len(elem_ind)} (individuals=False)")
    #    for psi, fam in zip(psi_values, elem_ind):
    #        fam = list(fam)
    #        if not fam:
    #            continue
    #        cname = getattr(ring[fam[0]], "CommonName", None)
    #        targets = set(fam)
    #        if cname is not None:
    #            targets.update(cn_map.get(cname, []))
    #        for ti in sorted(targets):
    #            _apply(ring[ti], psi)

    else:

        if len(psi_values) != len(elem_ind):
            raise ValueError(
                f"len(psi_values)={len(psi_values)} != "
                f"n_families={len(elem_ind)} "
                f"(individuals=False)"
            )

        for psi, fam in zip(
            psi_values,
            elem_ind,
        ):

            # The supplied indices explicitly define the family.
            if np.isscalar(fam):
                fam = [int(fam)]
            else:
                fam = [int(i) for i in fam]

            if not fam:
                continue

            # Apply the same family parameter to exactly
            # the supplied family members.
            #
            # IMPORTANT:
            # No CommonName lookup or expansion.
            for i0 in fam:

                _apply(
                    ring[i0],
                    psi,
                )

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
