"""Numerical continuation comparisons using independent PyAT closed orbits."""

import json
import pickle

import at
import numpy as np
import pytest

import pyLOCO.pyloco as core
from pyLOCO.config import FitInitConfig
from pyLOCO.continuation import save_continuation_lattice
from pyLOCO.gui.backend import _load_resume_mapping
from pyLOCO.measured_machine.workflow import load_resume_state
from test_tilt_initialization import case, direct, physical_angle, put_tilt


def run(ring, measured, options, **kwargs):
    initial, iterations, jacobian = [], [], []

    def store(state):
        iterations.append(state | {"ring": state["ring"].deepcopy()})

    result = core.pyloco(ring, orm_measured=measured, **(options | dict(
        orm_terms="full", nIter=1, initial_state_callback=initial.append,
        iteration_metrics_callback=store,
        jacobian_callback=lambda jac, **_: jacobian.append(jac.copy()),
    ) | kwargs))
    return initial[0], iterations, jacobian, result


def compare_split(original, measured, options, algorithm, settings, record_property):
    iterations = 3 if algorithm == "lm" else 2
    _, history, jacs, full = run(original.deepcopy(), measured, options,
                                algorithm=algorithm, nIter=iterations, **settings)
    _, _, _, partial = run(original.deepcopy(), measured, options, algorithm=algorithm, **settings)
    start, _, resumed_jacs, resumed = run(
        original.deepcopy(), measured, options, algorithm=algorithm, nIter=iterations-1,
        continue_from_previous=True,
        previous_fit_results=partial[0], previous_fit_dict=partial[1],
        previous_ring=partial[2], **settings,
    )
    np.testing.assert_array_equal(start["fit_parameters"], full[0][0])
    np.testing.assert_allclose(start["orm_model"], history[0]["orm_model"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(resumed_jacs[0], jacs[1], rtol=2e-8, atol=1e-11)
    np.testing.assert_allclose(resumed[0][-1], full[0][-1], rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(resumed[3], full[3], rtol=0, atol=1e-14)
    record_property("comparison", json.dumps({
        "initial_vector_max_difference": float(np.max(np.abs(start["fit_parameters"]-full[0][0]))),
        "first_orm_difference_m": float(np.linalg.norm(start["orm_model"]-history[0]["orm_model"])),
        "initial_residual_m": float(np.linalg.norm(start["orm_model"]-measured)),
        "first_jacobian_relative_difference": float(np.linalg.norm(resumed_jacs[0]-jacs[1])/np.linalg.norm(jacs[1])),
        "final_vector_max_difference": float(np.max(np.abs(resumed[0][-1]-full[0][-1]))),
        "final_orm_difference_m": float(np.linalg.norm(resumed[3]-full[3])),
        "final_residual_m": float(np.linalg.norm(resumed[3]-measured)),
    }))
    return start, resumed


@pytest.mark.parametrize("algorithm,block", [("gn", "quads"), ("lm", "skew_quads")])
def test_split_magnetic_fit(case, algorithm, block, record_property):
    ring, q, options = case
    target = ring.deepcopy()
    settings = dict(fit_list=[block], quads_ords=[], skew_ords=[])
    if block == "quads":
        target[q].K += 0.015
        settings.update(quads_ords=[q], quad_individuals=True)
    else:
        target[q].PolynomA[1] += 0.01
        settings.update(skew_ords=[q])
    start, resumed = compare_split(ring, direct(target, options, False), options,
                                    algorithm, settings, record_property)
    np.testing.assert_allclose(start["orm_model"], direct(start["ring"], options, False), rtol=0, atol=1e-14)
    field = "PolynomB" if block == "quads" else "PolynomA"
    assert getattr(resumed[2][q], field)[1] == pytest.approx(getattr(target[q], field)[1], abs=1e-6)


@pytest.mark.parametrize(("algorithm", "method", "grouped"), [
    ("gn", "set", False), ("lm", "set", True), ("gn", "add", True), ("lm", "add", False),
])
def test_split_tilt_fit(case, algorithm, method, grouped, record_property):
    ring, q, options = case
    ordinals = [int(i) for i in at.get_refpts(ring, at.Quadrupole) if ring[i].K == ring[q].K][:3]
    originals = np.array([200., -100., 40.]) * 1e-6
    if grouped and method == "set":
        originals[:] = 200e-6
    for i, angle in zip(ordinals, originals):
        put_tilt(ring, i, angle)
    errors = np.array([100., 100., 100.] if grouped else [100., -200., 350.]) * 1e-6
    target = ring.deepcopy()
    for i, error in zip(ordinals, errors):
        put_tilt(target, i, physical_angle(target[i]) + error)
        target[i].K += 0.005
    settings = dict(
        fit_list=["quads", "quads_tilt"], quads_ords=[ordinals], quad_individuals=False,
        quads_tilt_ind=[ordinals] if grouped else ordinals, tilt_individuals=not grouped,
        fit_cfg=FitInitConfig(quads_tilt_method=method),
    )
    start, resumed = compare_split(ring, direct(target, options, False), options,
                                    algorithm, settings, record_property)
    np.testing.assert_allclose(start["orm_model"], direct(start["ring"], options, False), atol=1e-14, rtol=0)
    np.testing.assert_allclose([physical_angle(resumed[2][i]) for i in ordinals], originals+errors, atol=2e-8, rtol=0)
    np.testing.assert_allclose([resumed[2][i].K for i in ordinals], target[q].K, atol=1e-7, rtol=0)


@pytest.mark.parametrize("source", ["vector", "dictionary"])
def test_resume_parameters_only_sync_instrument_and_strength(case, source, record_property):
    ring, q, options = case
    target = ring.deepcopy()
    target[q].K += 0.012
    gains = np.linspace(.92, 1.08, options["nHBPM"])
    other_gains = np.ones(options["nVBPM"])
    kicks = [options["CMstep"][0]*[.95, 1.05], options["CMstep"][1]]
    state = dict(hbpm_gain=gains, vbpm_gain=other_gains, hcor_cal=kicks[0],
                 vcor_cal=kicks[1], quads=[target[q].K])
    measured = np.r_[gains, other_gains][:, None] * direct(target, options | {"CMstep": kicks}, False)
    active = list(state)
    kwargs = (dict(previous_fit_dict={0: state}) if source == "dictionary"
              else dict(previous_fit_results=[np.concatenate(list(state.values()))]))
    if source == "vector":
        context = pytest.warns(UserWarning, match="no saved block layout")
    else:
        context = pytest.warns(UserWarning, match="no saved device identities")
    with context:
        first, _, jac, _ = run(ring, measured, options, continue_from_previous=True,
                               algorithm="lm", fit_list=active, **kwargs)
    assert first["ring"][q].K == target[q].K
    np.testing.assert_allclose(first["orm_model"], measured, atol=1e-14, rtol=0)
    h = 1e-5
    plus, minus = target.deepcopy(), target.deepcopy()
    plus[q].K += h
    minus[q].K -= h
    derivative = ((np.r_[gains, other_gains][:, None] * (
        direct(plus, options | {"CMstep": kicks}, False) -
        direct(minus, options | {"CMstep": kicks}, False))) / (2*h)).ravel(order="F")
    column = jac[0][:, first["blocks"]["quads"].start]
    relative = np.linalg.norm(column-derivative)/np.linalg.norm(derivative)
    assert relative < 5e-4
    record_property("comparison", json.dumps({"initial_residual_m": float(np.linalg.norm(first["orm_model"]-measured)),
                                               "first_jacobian_relative_error": float(relative)}))


@pytest.mark.parametrize("method", ["set", "add"])
def test_native_mat_loaders_restore_fitted_rotation(case, method, tmp_path, record_property):
    ring, q, options = case
    put_tilt(ring, q, 200e-6)
    ring[q].T1 = np.array([3e-6, 0, -2e-6, 0, 0, 0])
    ring[q].T2 = -ring[q].T1
    target = ring.deepcopy()
    put_tilt(target, q, 300e-6)
    target[q].T1, target[q].T2 = ring[q].T1.copy(), ring[q].T2.copy()
    measured = direct(target, options, False)
    settings = dict(fit_list=["quads_tilt"], quads_tilt_ind=[q], fit_cfg=FitInitConfig(quads_tilt_method=method))
    _, _, _, fitted = run(ring.deepcopy(), measured, options, algorithm="lm", **settings)
    directory = tmp_path / "results"
    directory.mkdir()
    (directory / "fit_dict.pkl").write_bytes(pickle.dumps(fitted[1]))
    np.save(directory / "fit_results.npy", np.asarray(fitted[0], dtype=object))
    save_continuation_lattice(fitted[2], directory / "ring_pyloco.mat", metadata=True)
    config = dict(directory=tmp_path, enabled=True, fit_results_file="fit_results.npy")
    for saved in (_load_resume_mapping(config, lambda _: None), load_resume_state(config, tmp_path)):
        loaded = saved["ring"]
        for field in ("T1", "T2", "PolynomA", "PolynomB", "R1", "R2"):
            np.testing.assert_allclose(getattr(loaded[q], field), getattr(fitted[2][q], field), atol=1e-16, rtol=0)
        first, _, _, resumed = run(ring.deepcopy(), measured, options, algorithm="lm",
            continue_from_previous=True, previous_ring=loaded, previous_fit_results=saved["fit_results"],
            previous_fit_dict=saved["fit_dict"], **settings)
        np.testing.assert_allclose(first["orm_model"], fitted[3], atol=1e-14, rtol=0)
        assert physical_angle(resumed[2][q]) == pytest.approx(300e-6, abs=1e-8)
    record_property("comparison", json.dumps({"saved_roll_rad": physical_angle(fitted[2][q]),
                                              "reloaded_roll_rad": physical_angle(loaded[q]),
                                              "resumed_roll_rad": physical_angle(resumed[2][q])}))


def test_changed_fit_blocks_keep_physics_and_initialize_new_block(case):
    ring, q, options = case
    target = ring.deepcopy()
    target[q].K += .02
    _, _, _, partial = run(ring.deepcopy(), direct(target, options, False), options, algorithm="lm")
    changed = partial[2].deepcopy()
    put_tilt(changed, q, 50e-6)
    first, _, _, result = run(ring.deepcopy(), direct(changed, options, False), options, algorithm="lm",
        continue_from_previous=True, previous_fit_dict=partial[1], previous_fit_results=partial[0],
        previous_ring=partial[2], fit_list=["quads_tilt"], quads_ords=[], quads_tilt_ind=[q],
        fit_cfg=FitInitConfig(init={"quads_tilt": 50e-6}))
    np.testing.assert_allclose(first["fit_parameters"], [50e-6])
    assert first["ring"][q].K == partial[2][q].K
    np.testing.assert_allclose(first["orm_model"], direct(changed, options, False), atol=1e-14, rtol=0)
    assert result[1][0]["quads"][0] == partial[2][q].K


def test_reject_inconsistent_continuation_inputs(case):
    ring, q, options = case
    q2 = int(at.get_refpts(ring, at.Quadrupole)[1])
    target = ring.deepcopy()
    target[q].K += 0.02
    measured = direct(target, options, False)
    _, _, _, partial = run(ring.deepcopy(), measured, options,
                            quads_ords=[q, q2], quad_individuals=True, algorithm="lm")
    settings = dict(continue_from_previous=True, quads_ords=[q, q2], quad_individuals=True,
                    previous_fit_dict=partial[1], previous_ring=partial[2])
    with pytest.raises(ValueError, match="selection, ordering.*quads"):
        run(ring.deepcopy(), measured, options, **(settings | {"quads_ords": [q2, q]}))
    with pytest.raises(ValueError, match="vector and dictionary disagree"):
        run(ring.deepcopy(), measured, options, previous_fit_results=[partial[0][-1]+1], **settings)
    with pytest.raises(ValueError, match="fitted lattice disagrees"):
        run(ring.deepcopy(), measured, options, **(settings | {"previous_ring": ring.deepcopy()}))
    with pytest.raises(ValueError, match="finite values"):
        run(ring.deepcopy(), measured, options, previous_fit_results=[[np.nan, 0]], **settings)
    with pytest.raises(ValueError, match="conflicts with explicit initialization"):
        run(ring.deepcopy(), measured, options, fit_cfg=FitInitConfig(init={"quads": 0.}), **settings)



@pytest.mark.parametrize("method", ["set", "add"])
def test_resume_from_fitted_lattice_only(case, method):
    ring, q, options = case
    put_tilt(ring, q, 200e-6)
    fitted, target = ring.deepcopy(), ring.deepcopy()
    put_tilt(fitted, q, 250e-6)
    put_tilt(target, q, 300e-6)
    first, _, _, result = run(ring, direct(target, options, False), options,
        algorithm="gn", continue_from_previous=True, previous_ring=fitted,
        fit_list=["quads_tilt"], quads_tilt_ind=[q], fit_cfg=FitInitConfig(quads_tilt_method=method))
    assert first["fit_parameters"][0] == pytest.approx((250 if method == "set" else 50)*1e-6)
    assert physical_angle(result[2][q]) == pytest.approx(300e-6, abs=1e-9)
    assert result[0][-1][0] == pytest.approx((300 if method == "set" else 100)*1e-6, abs=1e-9)


def test_new_bpm_gain_values_override_unused_saved_defaults(case):
    ring, q, options = case
    target = ring.deepcopy()
    target[q].K += 0.02
    _, _, _, partial = run(ring.deepcopy(), direct(target, options, False), options, algorithm="lm")
    gains = np.linspace(.92, 1.08, options["nHBPM"])
    measured = np.r_[gains, np.ones(options["nVBPM"])][:, None] * direct(partial[2], options, False)
    first, _, _, _ = run(ring.deepcopy(), measured, options, algorithm="lm",
        continue_from_previous=True, previous_fit_dict=partial[1], previous_fit_results=partial[0],
        previous_ring=partial[2], fit_list=["hbpm_gain", "vbpm_gain"], quads_ords=[],
        fit_cfg=FitInitConfig(init={"hbpm_gain": gains}))
    np.testing.assert_array_equal(first["fit_parameters"][:options["nHBPM"]], gains)
    np.testing.assert_allclose(first["orm_model"], measured, atol=1e-14, rtol=0)
