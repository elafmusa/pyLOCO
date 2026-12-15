import copy
import pickle

import at
import numpy as np
import pytest

from pyLOCO.config import FitInitConfig
from pyLOCO.initial_fit import build_initial_fit_parameters
from pyLOCO.pyloco import pyloco

from test_longitudinal_fit import case, direct


def test_native_builder_uses_selected_fields_and_policy_precedence():
    ring = [
        at.Quadrupole("normal", 0.4, 1.2),
        at.Quadrupole("skew", 0.3, -0.07),
        at.Quadrupole("skew2", 0.3, -0.07),
    ]
    ring[0].PolynomA[0] = 0.02
    options = dict(
        ring=ring, fit_list=["quads", "skew_quads", "hbpm_gain", "hcor_cal"],
        nHBPM=2, nVBPM=2, nHorCOR=2, nVerCOR=1,
        quads_ords=[0], skew_ords=[[1, 2]], CMstep=([1e-5, -2e-5], [3e-5]),
        quad_individuals=True, skew_individuals=False,
    )
    cfg = FitInitConfig(
        quads_attr="PolynomA", quads_attr_index=0, skew_attr="PolynomB[1]",
        init_policy={"hbpm_gain": "invalid-but-overridden"},
        init={"hbpm_gain": lambda length, **_: np.linspace(1.1, 1.2, length)},
    )
    vector, blocks = build_initial_fit_parameters(**options, config=cfg)
    assert list(blocks) == ["hbpm_gain", "hcor_cal", "quads", "skew_quads"]
    np.testing.assert_array_equal(vector, [1.1, 1.2, 1e-5, -2e-5, 0.02, -0.07])
    assert cfg.init_policy == {"hbpm_gain": "invalid-but-overridden"}


@pytest.mark.parametrize("algorithm", ["gn", "lm"])
@pytest.mark.parametrize("legacy", [False, True])
def test_first_fit_model_uses_resolved_normal_coefficient(case, algorithm, legacy, tmp_path):
    ring, index, options = case
    start = ring[index].K + 0.012
    target = copy.deepcopy(ring)
    target[index].K = start + 0.0007
    measured = direct(target, options, False)
    initial_ring = copy.deepcopy(target)
    initial_ring[index].K = start
    nominal_model = direct(initial_ring, options, False)
    inactive_skew = ring[index].PolynomA[1]
    caller_snapshot = pickle.dumps(ring)
    rf_snapshot = (options["Frequency"], options["HarmNumber"], ring[options["CAVords"][0]].Frequency)
    measured_snapshot = measured.copy()
    steps_snapshot = copy.deepcopy(options["CMstep"])
    state = {}
    jacobian = []
    init = {"inetial_fit_parameters": [start]} if legacy else {"fit_cfg": FitInitConfig(init={"quads": lambda **_: start})}
    result = pyloco(ring, **(options | init | {
        "algorithm": algorithm, "nIter": 1, "orm_terms": "full", "fixedpathlength": False,
        "orm_measured": measured, "output_dir": tmp_path, "initial_state_callback": state.update,
        "jacobian_callback": lambda jac, **_: jacobian.append(jac.copy()),
    }))
    np.testing.assert_array_equal(state["fit_parameters"], [start])
    assert state["ring"][index].K == start
    np.testing.assert_allclose(state["orm_model"], nominal_model, atol=1e-11, rtol=0)
    plus, minus = copy.deepcopy(initial_ring), copy.deepcopy(initial_ring)
    plus[index].K += 1e-5
    minus[index].K -= 1e-5
    expected = ((direct(plus, options, False) - direct(minus, options, False)) / 2e-5).ravel(order="F")
    np.testing.assert_allclose(jacobian[0][:, 0], expected, atol=1e-8, rtol=2e-5)
    assert abs(result[0][0][0] - target[index].K) < 2e-6
    assert np.linalg.norm(result[3] - measured) < np.linalg.norm(nominal_model - measured) / 100
    assert result[2][index].PolynomA[1] == inactive_skew
    if algorithm == "lm":
        assert pickle.dumps(ring) == caller_snapshot
    else:
        assert result[2] is ring and ring[index].K == result[0][0][0]
    assert rf_snapshot == (options["Frequency"], options["HarmNumber"], ring[options["CAVords"][0]].Frequency)
    np.testing.assert_array_equal(measured, measured_snapshot)
    for actual, expected_steps in zip(options["CMstep"], steps_snapshot):
        np.testing.assert_array_equal(actual, expected_steps)


@pytest.mark.parametrize(("vector", "cfg", "message"), [
    ([1.0, 2.0], None, "expected 1"),
    ([np.nan], None, "must be finite"),
    ([1.0], FitInitConfig(init={"quads": 2.0}), "conflicts"),
    ([1.0], FitInitConfig(init_policy={"quads": "zeros"}), "conflicts"),
])
def test_legacy_vector_validation(case, vector, cfg, message):
    ring, _, options = case
    with pytest.raises(ValueError, match=message):
        pyloco(ring, **(options | {
            "inetial_fit_parameters": vector, "fit_cfg": cfg,
            "orm_measured": direct(ring, options, False),
        }))


def _first_fit(ring, options, measured, **kwargs):
    initial = {}
    derivatives = []
    result = pyloco(ring, **(options | dict(
        orm_measured=measured, nIter=1, algorithm="gn", orm_terms="full",
        initial_state_callback=initial.update,
        jacobian_callback=lambda jac, **_: derivatives.append(jac.copy()),
    ) | kwargs))
    return initial, derivatives[0], result


@pytest.mark.parametrize(("block", "attr", "initial"), [
    ("quads", "PolynomB", 0.9), ("skew_quads", "PolynomA", 0.005),
])
def test_inactive_magnetic_configuration_is_ignored(case, block, attr, initial):
    ring, q, options = case
    inactive = "skew" if block == "quads" else "quads"
    config = FitInitConfig(**{f"{inactive}_attr": "missing", f"{inactive}_attr_index": 100},
                           init={block: initial})
    target = ring.deepcopy()
    getattr(target[q], attr)[1] = initial
    state, _, _ = _first_fit(
        ring, options, direct(target, options, False), fit_cfg=config, fit_list=[block],
        quads_ords=[q if block == "quads" else len(ring) + 10],
        skew_ords=[q if block == "skew_quads" else len(ring) + 10],
    )
    assert getattr(state["ring"][q], attr)[1] == initial
    other = "PolynomA" if attr == "PolynomB" else "PolynomB"
    assert getattr(state["ring"][q], other)[1] == getattr(target[q], other)[1]


@pytest.mark.parametrize(("start", "override", "rotated"), [
    (0., None, False), (.012, None, False), (-.012, None, False),
    (.012, 0., False), (0., -.012, False), (.07, .09, True),
])
def test_skew_first_model_and_jacobian(case, start, override, rotated):
    ring, q, options = case
    attr = "PolynomB" if rotated else "PolynomA"
    if rotated:
        at.set_tilt(ring, np.pi / 4, refpts=[q])
    getattr(ring[q], attr)[1] = start
    fit_value = start if override is None else override
    ref = ring.deepcopy()
    getattr(ref[q], attr)[1] = fit_value
    measured = direct(ref, options, False)
    cfg = FitInitConfig(skew_attr=attr, init=None if override is None else {"skew_quads": override})
    state, jac, fit = _first_fit(
        ring, options, measured, fit_list=["skew_quads"], skew_ords=[q], fit_cfg=cfg,
    )
    assert state["fit_parameters"][0] == getattr(state["ring"][q], attr)[1] == fit_value
    np.testing.assert_allclose(state["orm_model"] - measured, 0, atol=1e-10)
    step = 1e-5
    plus, minus = ref.deepcopy(), ref.deepcopy()
    getattr(plus[q], attr)[1] += step
    getattr(minus[q], attr)[1] -= step
    expected = ((direct(plus, options, False)-direct(minus, options, False))/(2*step)).ravel(order="F")
    np.testing.assert_allclose(jac[:, 0], expected, atol=1e-8, rtol=2e-5)
    assert abs(fit[0][0][0] - fit_value) < 1e-6


@pytest.mark.parametrize(("normal_attr", "skew_attr", "same_element", "accepted"), [
    ("PolynomB", "PolynomA", True, True),
    ("PolynomB", "PolynomB", False, True),
    ("PolynomB", "PolynomB", True, False),
    ("K", "PolynomB", True, False),
    ("PolynomA", "Ks", True, False),
])
def test_duplicate_magnetic_fields(case, normal_attr, skew_attr, same_element, accepted):
    ring, q, options = case
    second = next(i for i in at.get_refpts(ring, at.Quadrupole) if i != q)
    if skew_attr == "Ks":
        # AT distributions can expose Ks only on selected element classes.
        ring[q].Ks = ring[q].PolynomA[1]
    config = FitInitConfig(quads_attr=normal_attr, skew_attr=skew_attr)
    kwargs = dict(fit_list=["quads","skew_quads"], skew_ords=[q if same_element else second], fit_cfg=config)
    measured = direct(ring, options, False)
    if not accepted:
        with pytest.raises(ValueError, match="overlapping magnetic parameter"):
            _first_fit(ring, options, measured, **kwargs)
    else:
        state, _, _ = _first_fit(ring, options, measured, **kwargs)
        assert tuple(state["blocks"]) == ("quads", "skew_quads")


@pytest.mark.parametrize("block", ["quads", "skew_quads"])
@pytest.mark.parametrize("mode", ["equal", "unequal", "explicit", "flat", "overlap"])
def test_family_initialization(case, block, mode, capsys):
    ring, q, options = case
    other = next(i for i in at.get_refpts(ring, at.Quadrupole) if i != q)
    attr = "PolynomB" if block == "quads" else "PolynomA"
    values = getattr(ring[q], attr)
    getattr(ring[other], attr)[1] = values[1] + (0.01 if mode in ("unequal", "explicit") else 0)
    family = [[q, other], [other]] if mode == "overlap" else ([[q, other]] if mode != "flat" else [q, other])
    reference = ring.deepcopy()
    config = FitInitConfig()
    if mode == "explicit":
        shared = values[1] + 0.005
        getattr(reference[q], attr)[1] = getattr(reference[other], attr)[1] = shared
        config = FitInitConfig(init={block: shared})
    kwargs = {"fit_list": [block], "fit_cfg": config}
    if block == "quads":
        kwargs.update(quads_ords=family, quad_individuals=False)
    else:
        kwargs.update(skew_ords=family, skew_individuals=False)
    measured = direct(reference, options, False)
    if mode in ("unequal", "overlap"):
        match = "different nominal strengths" if mode == "unequal" else "overlapping magnetic parameter"
        with pytest.raises(ValueError, match=match):
            _first_fit(ring, options, measured, **kwargs)
    else:
        state, _, _ = _first_fit(ring, options, measured, **kwargs)
        assert len(state["fit_parameters"]) == (2 if mode == "flat" else 1)
        if mode == "explicit":
            assert f"({block}): 1 changed fitting parameters; 2 affected lattice elements" in capsys.readouterr().out


@pytest.mark.parametrize(("block", "config", "rotate", "match"), [
    ("quads", FitInitConfig(quads_attr="PolynomA"), False, "requires PolynomB"),
    ("quads", FitInitConfig(quads_attr_index=2), False, "requires PolynomB"),
    ("skew_quads", FitInitConfig(skew_attr="PolynomB"), False, "requires PolynomA"),
    ("skew_quads", FitInitConfig(skew_attr_index=2), False, "requires PolynomA"),
    ("skew_quads", FitInitConfig(), True, "does not support rotated"),
])
def test_unsupported_analytical_magnetic_field(case, block, config, rotate, match):
    ring, q, options = case
    if rotate:
        at.set_tilt(ring, 0.02, refpts=[q])
    kwargs = {"quad_jacobian_calculator" if block == "quads" else "skew_jacobian_calculator": "Analytical"}
    with pytest.raises(ValueError, match=match):
        _first_fit(ring, options, direct(ring, options, False), fit_list=[block], skew_ords=[q], fit_cfg=config, **kwargs)


@pytest.mark.parametrize(("blocks", "values"), [
    (("hbpm_gain", "vbpm_gain"), (1.08, .93)),
    (("hbpm_coupling", "vbpm_coupling"), (.035, -.025)),
    (("hcor_cal", "vcor_cal"), ([1.2e-5, -2.2e-5], [-3.3e-5, 4.4e-5])),
    (("hcor_coupling", "vcor_coupling"), (.04, -.03)),
    (("HCMEnergyShift", "VCMEnergyShift"), (2e-5, -3e-5)),
    (("delta_rf",), (-2200.,)),
])
def test_nondefault_instrument_first_model_and_derivatives(case, blocks, values, capsys):
    ring, _, options = case
    nb, nh, nv = (options[key] for key in ("nHBPM", "nHorCOR", "nVerCOR"))
    count = nb if "bpm" in blocks[0] else nh
    sizes = [1] if blocks == ("delta_rf",) else [count, nb if "bpm" in blocks[0] else nv]
    vector = {key: np.broadcast_to(value, size).astype(float) for key, value, size in zip(blocks, values, sizes)}
    rf = blocks == ("delta_rf",)
    energy = blocks[0] == "HCMEnergyShift"
    bpm = options["used_bpms_ords"]
    nominal_step = -2000.
    measured_steps = (np.array([1., -2.]) * 1e-5, np.array([-3., 4.]) * 1e-5)
    freq = options["Frequency"]

    def rf_column(step):
        dct = -299792458 * options["HarmNumber"] * step/(2*freq**2)
        diff = at.find_sync_orbit(ring, dct, refpts=bpm)[1] - at.find_sync_orbit(ring, -dct, refpts=bpm)[1]
        return diff[:, [0,2]].ravel(order="F")

    rf_measured = rf_column(nominal_step)
    dispersion = -at.get_mcf(ring) * freq / nominal_step * rf_measured

    def independently_model(p):
        h = p.get("hcor_cal", measured_steps[0])
        v = p.get("vcor_cal", measured_steps[1])
        columns = []
        for plane, steps in enumerate((h, v)):
            mixing = p.get(("hcor_coupling", "vcor_coupling")[plane], np.zeros(len(steps)))
            for ordinal, kick, mix in zip(options["used_cor_ords"][plane], steps, mixing):
                trial = ring.deepcopy()
                swing = kick * np.array([1, mix] if plane == 0 else [mix, 1]) / 2
                trial[ordinal].KickAngle += swing
                plus = at.find_orbit4(trial, 0.0, refpts=bpm)[1]
                trial[ordinal].KickAngle -= 2*swing
                minus = at.find_orbit4(trial, 0.0, refpts=bpm)[1]
                columns.append((plus-minus)[:,[0,2]].ravel(order="F"))
        if rf:
            columns.append(rf_column(p["delta_rf"][0]))
        model = np.column_stack(columns)
        calibration = np.block([
            [np.diag(p.get("hbpm_gain", np.ones(nb))), np.diag(p.get("hbpm_coupling", np.zeros(nb)))],
            [np.diag(p.get("vbpm_coupling", np.zeros(nb))), np.diag(p.get("vbpm_gain", np.ones(nb)))],
        ])
        model = calibration @ model
        if energy:
            model += np.outer(dispersion, np.r_[p["HCMEnergyShift"], p["VCMEnergyShift"]])
        return model

    expected = independently_model(vector)
    kwargs = dict(CMstep=measured_steps, rfStep=nominal_step, measured_rf_step=nominal_step)
    if rf or energy:
        observed = expected[:, -1] if rf else rf_measured
        kwargs.update(includeDispersion=rf, measured_eta_x=observed[:nb], measured_eta_y=observed[nb:])
    state, jac, _ = _first_fit(
        ring, options, expected[:,:nh+nv], fit_list=blocks, fit_cfg=FitInitConfig(init=dict(zip(blocks, values))), **kwargs,
    )
    np.testing.assert_array_equal(state["fit_parameters"], np.concatenate(list(vector.values())))
    np.testing.assert_allclose(state["orm_model"]-expected, 0, atol=1e-10)
    expected_columns = []
    for key in state["blocks"]:
        for i in range(len(vector[key])):
            step = 1.0 if rf else 1e-7 if energy or "cal" in key else 1e-5
            plus, minus = copy.deepcopy(vector), copy.deepcopy(vector)
            plus[key][i] += step
            minus[key][i] -= step
            expected_columns.append(((independently_model(plus)-independently_model(minus))/(2*step)).ravel(order="F"))
    np.testing.assert_allclose(jac, np.column_stack(expected_columns), atol=1e-7, rtol=3e-5)
    message = capsys.readouterr().out
    assert "[pyLOCO] Initial model preparation:" in message
    assert "before calculating the first model ORM, residual and Jacobian" in message
    assert "The measured ORM and measurement excitation steps remain unchanged." in message
    for block, count in zip(blocks, sizes):
        assert f"({block}): {count} changed fitting parameters" in message
