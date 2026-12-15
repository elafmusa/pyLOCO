from collections import OrderedDict

import numpy as np

from .config import BLOCK_ORDER, DEFAULT_INIT_POLICY, _cfg_get
from .set_parameters import (
    _family_members, _initial_values_for_block, _parse_attr_and_index,
    _tilt_groups, _tilt_reference, _tilt_settings,
)


def _normalize_cmstep(CMstep, nHorCOR, nVerCOR):
    if np.isscalar(CMstep):
        return (np.full(nHorCOR, float(CMstep)),
                np.full(nVerCOR, float(CMstep)))
    if isinstance(CMstep, (list, tuple)) and len(CMstep) == 2:
        h = np.atleast_1d(CMstep[0]).astype(float).ravel()
        v = np.atleast_1d(CMstep[1]).astype(float).ravel()
        if h.size != nHorCOR or v.size != nVerCOR:
            raise ValueError(f"CMstep[0]/[1] must be lengths ({nHorCOR},{nVerCOR}), got ({h.size},{v.size})")
        return h, v
    CMstep = np.atleast_1d(np.asarray(CMstep, dtype=float)).ravel()
    if CMstep.size == nHorCOR + nVerCOR:
        return CMstep[:nHorCOR], CMstep[nHorCOR:]
    raise ValueError("Unsupported CMstep format for _normalize_cmstep.")


def build_initial_fit_parameters(
    ring, fit_list, nHBPM, nVBPM, nHorCOR, nVerCOR,
    quads_ords, CMstep, quad_individuals=False,
    skew_individuals=True,
    tilt_individuals=True, skew_ords=None, rfStep=None, quads_tilt=None,
    config=None, *, _initial_vector=None, _resume_values=None,
):
    """Resolve the native parameter layout and initial values."""
    order = tuple(_cfg_get(config, "block_order", None) or BLOCK_ORDER)
    selected = tuple(order if fit_list is None else fit_list)
    overrides = _cfg_get(config, "init", None) or {}
    configured_policies = _cfg_get(config, "init_policy", None) or {}
    policies = DEFAULT_INIT_POLICY | configured_policies
    unknown = (set(selected) | overrides.keys() | policies.keys()) - set(BLOCK_ORDER)
    if unknown:
        raise ValueError(f"Unknown fit parameter blocks: {sorted(unknown)}")
    if len(set(selected)) != len(selected) or len(set(order)) != len(order) or set(selected) - set(order):
        raise ValueError("Fit parameter block layout must contain each selected block exactly once.")

    tilt_groups = (
        _tilt_groups(quads_tilt, tilt_individuals)
        if "quads_tilt" in selected and quads_tilt is not None else []
    )
    magnetic = {
        "quads": (quads_ords, quad_individuals),
        "skew_quads": (skew_ords, skew_individuals),

    }
    sizes = dict.fromkeys(("hbpm_gain", "hbpm_coupling"), nHBPM)
    sizes.update(dict.fromkeys(("vbpm_gain", "vbpm_coupling"), nVBPM))
    sizes.update(dict.fromkeys(("hcor_cal", "hcor_coupling", "HCMEnergyShift"), nHorCOR))
    sizes.update(dict.fromkeys(("vcor_cal", "vcor_coupling", "VCMEnergyShift"), nVerCOR))
    sizes["delta_rf"] = 1
    sizes["quads_tilt"] = len(tilt_groups)
    for name, (ords, individual) in magnetic.items():
        if ords is None or not len(ords):
            sizes[name] = 0
            continue
        if individual and np.ndim(ords[0]) != 0:
            ords = np.concatenate(ords)
            magnetic[name] = (ords, individual)
        sizes[name] = len(ords)

    blocks = OrderedDict()
    cursor = 0
    for name in order:
        if name in selected and sizes[name]:
            blocks[name] = slice(cursor, cursor + sizes[name])
            cursor += sizes[name]

    resumed = _resume_values(blocks) if _resume_values is not None else {}
    if _initial_vector is not None:
        conflicts = [
            name for name in blocks
            if name in resumed or name in overrides or policies[name] != DEFAULT_INIT_POLICY[name]
        ]
        if conflicts:
            raise ValueError(
                "inetial_fit_parameters conflicts with block initialization for " + ", ".join(conflicts)
            )
        vector = np.array(_initial_vector, dtype=float, copy=True).ravel()
        if vector.size != cursor:
            raise ValueError(f"Initial fit vector has {vector.size} values; expected {cursor}.")
    else:
        def resolve(name, length):
            if name in resumed:
                if name in overrides or policies[name] != DEFAULT_INIT_POLICY[name]:
                    raise ValueError(f"Saved parameter block {name!r} conflicts with explicit initialization.")
                return resumed[name]
            if name in overrides:
                value = overrides[name]
                if callable(value):
                    value = value(
                        length=length, ring=ring, quads_ords=quads_ords, skew_ords=skew_ords,
                        CMstep=CMstep, rfStep=rfStep, individuals=tilt_individuals if name == "quads_tilt" else magnetic.get(name, (None, False))[1],
                    )
            else:
                policy = policies[name]
                if policy == "ones":
                    value = 1.0
                elif policy in ("zeros", "tilts:zeros"):
                    value = 0.0
                elif policy == "tilts:attr" and name == "quads_tilt":
                    if _tilt_settings(config)[2] == "add":
                        value = 0.0
                    else:
                        reference = _tilt_reference(ring, tilt_groups, config)
                        value = []
                        for group in tilt_groups:
                            angle = reference[group[0]]
                            if any(abs(reference[i] - angle) > 1e-12 for i in group):
                                raise ValueError(
                                    "Grouped absolute tilt has unequal initial rotations. "
                                    "Supply an explicit common initial tilt."
                                )
                            value.append(angle)
                elif policy in ("cmstep:h", "cmstep:v"):
                    value = _normalize_cmstep(CMstep, nHorCOR, nVerCOR)[policy == "cmstep:v"]
                elif policy == "rfstep" and length == 1:
                    value = rfStep
                elif isinstance(policy, str) and policy.startswith("quads:") and name in ("quads", "skew_quads"):
                    attr = policy.split(":", 1)[1]
                    field = None if attr == "attr" else _parse_attr_and_index(attr, attr, None)
                    ords, individuals = magnetic[name]
                    value = _initial_values_for_block(
                        ring, ords, block=name, individuals=individuals, config=config, field=field,
                    )
                    if not individuals:
                        for group, nominal in zip(ords, value):
                            values = _initial_values_for_block(
                                ring, _family_members(group), block=name, individuals=True, config=config, field=field,
                            )
                            if not np.allclose(values, nominal, rtol=1e-10, atol=1e-14):
                                raise ValueError(f"Family {group} contains different nominal strengths: {values}")
                else:
                    raise ValueError(f"Unknown init policy {policy!r} for block {name!r}.")

            array = np.asarray(value, dtype=float).ravel()
            if array.size == 1:
                return np.full(length, array[0])
            if array.size != length:
                raise ValueError(f"Initial block {name!r} has {array.size} values; expected {length}.")
            return array

        vector = np.empty(cursor)
        for name, span in blocks.items():
            vector[span] = resolve(name, span.stop - span.start)
    if not np.isfinite(vector).all():
        bad = [name for name, span in blocks.items() if not np.isfinite(vector[span]).all()]
        raise ValueError(f"Initial fit parameters must be finite: {', '.join(bad)}.")
    return vector, blocks
