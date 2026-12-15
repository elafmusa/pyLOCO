"""Stage B physical roll and first-iteration references from direct PyAT."""

import pickle

import at
import numpy as np
import pytest

import pyLOCO.pyloco as core
from pyLOCO.config import FitInitConfig, RMConfig
from pyLOCO.response_matrix import response_matrix
from pyLOCO.set_parameters import set_correction_tilt

from test_longitudinal_fit import case, direct


def physical_angle(element, field="R1"):
    matrix = getattr(element, field, np.eye(6))
    return np.arctan2(matrix[0, 2], matrix[0, 0])


def put_tilt(ring, ordinal, angle):
    at.set_tilt(ring, angle, refpts=[ordinal])
    assert physical_angle(ring[ordinal]) == pytest.approx(angle, abs=1e-16)


def capture_fit(ring, options, measured, **kwargs):
    initial, iterations, jacobian = {}, [], []
    def record_iteration(state):
        iterations.append(state | {"ring": state["ring"].deepcopy()})

    result = core.pyloco(ring, **(options | dict(
        orm_measured=measured, fit_list=["quads_tilt"], quads_ords=[],
        orm_terms="full", initial_state_callback=initial.update,
        iteration_metrics_callback=record_iteration,
        jacobian_callback=lambda jac, **_: jacobian.append(jac.copy()),
    ) | kwargs))
    return initial, iterations, jacobian, result


@pytest.mark.parametrize("algorithm", ["gn", "lm"])
@pytest.mark.parametrize("method", ["set", "add"])
@pytest.mark.parametrize(("original", "target"), [(0, 200), (0, -200), (100, 300),
                                                  (100, 0), (-100, 200), (200, 200)])
def test_fit_tilt_physical_consistency(case, algorithm, method, original, target):
    ring, q, options = case
    if original:
        put_tilt(ring, q, original * 1e-6)
    ring[q].T1 = np.array([3e-6, 0, -2e-6, 0, 0, 0])
    ring[q].T2 = -ring[q].T1
    snapshot = pickle.dumps(ring)
    nominal = ring.deepcopy()
    desired = ring.deepcopy()
    put_tilt(desired, q, target * 1e-6)
    measured = direct(desired, options, False)
    first, iterations, jac, fit = capture_fit(
        ring, options, measured, quads_tilt_ind=[q], algorithm=algorithm, nIter=3,
        fit_cfg=FitInitConfig(quads_tilt_method=method),
    )
    expected_initial = original * 1e-6 if method == "set" else 0
    np.testing.assert_allclose(first["fit_parameters"], [expected_initial], atol=1e-16)
    assert physical_angle(first["ring"][q]) == pytest.approx(original * 1e-6, abs=1e-16)
    np.testing.assert_allclose(first["orm_model"], direct(nominal, options, False), atol=2e-11, rtol=0)
    plus, minus = nominal.deepcopy(), nominal.deepcopy()
    h = 1e-6
    put_tilt(plus, q, original * 1e-6 + h)
    put_tilt(minus, q, original * 1e-6 - h)
    reference = ((direct(plus, options, False) - direct(minus, options, False))/(2*h)).ravel(order="F")
    np.testing.assert_allclose(jac[0][:, 0], reference, atol=3e-9, rtol=3e-5)
    origin = original * 1e-6 if method == "add" else 0
    for step, vector in zip(iterations, fit[0]):
        assert physical_angle(step["ring"][q]) == pytest.approx(origin + vector[0], abs=1e-15)
    assert fit[1][2]["quads_tilt"][0] == fit[0][-1][0]
    assert physical_angle(fit[2][q]) == pytest.approx(target * 1e-6, abs=8e-8)
    np.testing.assert_allclose(fit[3], measured, atol=2e-10, rtol=0)
    np.testing.assert_array_equal(fit[2][q].T1, nominal[q].T1)
    np.testing.assert_array_equal(fit[2][q].T2, nominal[q].T2)
    assert fit[2][q].K == nominal[q].K
    if algorithm == "lm":
        assert pickle.dumps(ring) == snapshot
    else:
        assert fit[2] is ring


@pytest.mark.parametrize(("method", "initial", "expected"), [
    ("set", {"init_policy": {"quads_tilt": "tilts:zeros"}}, 0.),
    ("set", {"init": {"quads_tilt": -150e-6}, "init_policy": {"quads_tilt": "ones"}}, -150e-6),
    ("add", {"init": {"quads_tilt": lambda **_: 80e-6}}, 280e-6),
    ("add", {"init": {"quads_tilt": [-50e-6]}}, 150e-6),
    ("set", None, 100e-6),
])
def test_explicit_and_legacy_tilt_initialization(case, method, initial, expected):
    ring, q, options = case
    put_tilt(ring, q, 200e-6)
    expected_ring = ring.deepcopy()
    put_tilt(expected_ring, q, expected)
    kw = dict(fit_cfg=FitInitConfig(quads_tilt_method=method, **(initial or {})))
    if initial is None:
        kw["inetial_fit_parameters"] = [expected]
    first, _, _, _ = capture_fit(
        ring, options, direct(expected_ring, options, False), quads_tilt_ind=[q], nIter=1, **kw,
    )
    assert physical_angle(first["ring"][q]) == pytest.approx(expected, abs=1e-16)
    assert first["fit_parameters"][0] == pytest.approx(expected if method=="set" else expected-200e-6, abs=1e-16)


@pytest.mark.parametrize("method", ["set", "add"])
def test_grouped_tilt_independent_of_strength_groups(case, method):
    ring, q, options = case
    indices = [int(i) for i in at.get_refpts(ring, at.Quadrupole) if ring[i].K == ring[q].K][:3]
    assert len(indices) == 3
    target = ring.deepcopy()
    originals = np.array([60., -40., 25.]) * 1e-6
    offsets = np.array([100., -200., 350.]) * 1e-6
    initial_k = ring[q].K
    for i, orig, error in zip(indices, originals, offsets):
        put_tilt(ring, i, orig)
        put_tilt(target, i, orig + error)
        target[i].K = initial_k + 0.005
    first, _, jac, fit = capture_fit(
        ring, options, direct(target, options, False),
        fit_list=["quads","quads_tilt"], quads_ords=[indices], quad_individuals=False,
        quads_tilt_ind=indices, tilt_individuals=True, nIter=4, algorithm="gn",
        fit_cfg=FitInitConfig(quads_tilt_method=method),
    )
    assert np.linalg.matrix_rank(jac[0]) == 4
    np.testing.assert_allclose(first["fit_parameters"][0], initial_k)
    np.testing.assert_allclose(fit[0][-1],
        np.r_[initial_k + 0.005, offsets + (originals if method=="set" else 0)],
        atol=5e-8, rtol=0)
    for i, angle in zip(indices, originals + offsets):
        assert physical_angle(fit[2][i]) == pytest.approx(angle, abs=5e-8)


@pytest.mark.parametrize("method", ["set", "add"])
def test_grouped_tilt_with_different_reference_angles(case, method):
    ring,q,options=case
    second = int(at.get_refpts(ring, at.Quadrupole)[1])
    indices=[q,second]
    originals=np.array([100.,-60.])*1e-6
    for i, theta in zip(indices, originals):
        put_tilt(ring,i,theta)
    kwargs=dict(quads_tilt_ind=[indices], tilt_individuals=False, nIter=3)
    if method=="set":
        with pytest.raises(ValueError,match="unequal initial rotations"):
            capture_fit(ring,options,direct(ring,options,False),fit_cfg=FitInitConfig(),**kwargs)
    target=ring.deepcopy()
    angles=np.full(2,270e-6) if method=="set" else originals + 150e-6
    for i, theta in zip(indices,angles):
        put_tilt(target,i,theta)
    init={"quads_tilt":200e-6} if method=="set" else None
    _,_,_,fit=capture_fit(ring,options,direct(target,options,False),
                          fit_cfg=FitInitConfig(quads_tilt_method=method,init=init),**kwargs)
    np.testing.assert_allclose([physical_angle(fit[2][i]) for i in indices],angles,atol=5e-8,rtol=0)


@pytest.mark.parametrize("fail", [False, True])
def test_jacobian_worker_restores_exact_transform_presence(case, monkeypatch, fail):
    ring,q,options=case
    other = int(at.get_refpts(ring,at.Quadrupole)[1])
    put_tilt(ring,q,250e-6)
    for attr in ("R1","R2"):
        if hasattr(ring[other],attr):
            delattr(ring[other],attr)
    old=pickle.dumps(ring)
    opts=dict(bpm_ords=options["used_bpms_ords"],cm_ords=options["used_cor_ords"],dkick=options["CMstep"])
    baseline=response_matrix(ring,config=RMConfig(**opts))
    monkeypatch.setattr(core,"G_C",np.eye(baseline.shape[0]),raising=False)
    monkeypatch.setattr(core,"G_CMODEL",baseline,raising=False)
    def evaluate(model,*,config):
        assert physical_angle(model[q]) == pytest.approx(251e-6,abs=1e-16)
        assert physical_angle(model[other]) == pytest.approx(1e-6,abs=1e-16)
        if fail:
            raise RuntimeError("perturbed evaluation failed")
        return response_matrix(model,config=config)
    monkeypatch.setattr(core,"response_matrix",evaluate)
    def evaluate_derivative(method):
        return core.generating_quads_tilt_response_matrices(
            [q,other],ring,options["CMstep"],opts["bpm_ords"],opts["cm_ords"],
            1e-6,False,False,np.zeros(2),np.zeros(2),options["rfStep"],50e-6,
            FitInitConfig(quads_tilt_method=method),False,
        )[0]
    if fail:
        with pytest.raises(RuntimeError,match="perturbed evaluation failed"):
            evaluate_derivative("add")
    else:
        first=evaluate_derivative("set")
        np.testing.assert_array_equal(first,evaluate_derivative("add"))
        np.testing.assert_array_equal(first,evaluate_derivative("add"))
    assert pickle.dumps(ring)==old


@pytest.mark.parametrize("method", ["set", "add"])
@pytest.mark.parametrize("outcome", ["adaptive", "final_attempt", "failure"])
def test_adaptive_tilt_jacobian(case, monkeypatch, method, outcome):
    ring, q, options = case
    original = 250e-6
    put_tilt(ring, q, original)
    snapshot = pickle.dumps(ring)
    bpm = options["used_bpms_ords"]
    correctors = options["used_cor_ords"]
    kicks = options["CMstep"]
    baseline = response_matrix(ring, config=RMConfig(bpm_ords=bpm, cm_ords=correctors, dkick=kicks))
    monkeypatch.setattr(core, "G_C", np.eye(baseline.shape[0]), raising=False)
    monkeypatch.setattr(core, "G_CMODEL", baseline, raising=False)

    def direct_at_step(step):
        trial = ring.deepcopy()
        put_tilt(trial, q, original + step)
        return direct(trial, options, False)

    reference = direct(ring, options, False)
    probe_step = 1e-6
    probe_rms = np.sqrt(np.mean((direct_at_step(probe_step) - reference) ** 2))
    start_step = probe_step if outcome == "adaptive" else probe_step * (1e-6 / probe_rms) / 20
    steps = []
    set_matrices = core._set_R_mats

    def trace_perturbation(element, entrance, exit, angle):
        assert pickle.dumps(ring) == snapshot
        steps.append(angle - original)
        set_matrices(element, entrance, exit, angle)

    def evaluate(model, *, config):
        assert physical_angle(model[q]) == pytest.approx(original + steps[-1], abs=1e-16)
        # Alternate out-of-band RMS values to exercise the exact attempt limit.
        # The accepted evaluation on attempt 20 uses the real ORM calculator.
        attempt = len(steps)
        if outcome == "failure" or (outcome == "final_attempt" and attempt < 20):
            return baseline + (5e-8 if attempt % 2 else 2e-5)
        return response_matrix(model, config=config)

    monkeypatch.setattr(core, "_set_R_mats", trace_perturbation)
    monkeypatch.setattr(core, "response_matrix", evaluate)

    def evaluate_derivative():
        return core.generating_quads_tilt_response_matrices(
            q, ring, kicks, bpm, correctors, start_step, True, True,
            np.zeros(2), np.zeros(2), options["rfStep"],
            original if method == "set" else 50e-6,
            FitInitConfig(quads_tilt_method=method), False,
        )

    if outcome == "failure":
        with pytest.raises(RuntimeError, match="Tilt auto-delta failed to converge: .*attempts=20"):
            evaluate_derivative()
        assert len(steps) == 20
    else:
        derivative, selected, logs = evaluate_derivative()
        assert len(steps) == len(logs) + 1
        if outcome == "final_attempt":
            assert len(steps) == 20
        else:
            assert 1 < len(steps) < 20
        step = selected.item()
        assert step == pytest.approx(steps[-1], rel=1e-12)
        expected = (direct_at_step(step) - reference) / step
        np.testing.assert_allclose(derivative, expected, rtol=3e-5, atol=3e-9)
    assert pickle.dumps(ring) == snapshot


@pytest.mark.parametrize("inconsistent",[False,True])
def test_composite_or_inconsistent_transforms_fail_before_initial_write(case,inconsistent):
    ring,q,options=case
    put_tilt(ring,q,100e-6)
    if inconsistent:
        ring[q].R2=np.eye(6)
    else:
        matrix=ring[q].R1.copy()
        matrix[0,4]=0.004
        ring[q].R1=matrix
    before=pickle.dumps(ring)
    with pytest.raises(ValueError,match="Composite or inconsistent"):
        capture_fit(ring,options,np.zeros((2*options["nHBPM"],4)),quads_tilt_ind=[q],
                    fit_cfg=FitInitConfig(init={"quads_tilt":0.0}))
    assert pickle.dumps(ring)==before


def test_standalone_add_keeps_incremental_interface_and_custom_fields(case):
    ring,q,_=case
    put_tilt(ring,q,100e-6)
    ring[q].EntranceRoll=ring[q].R1.copy()
    ring[q].ExitRoll=ring[q].R2.copy()
    config=FitInitConfig(quads_tilt_method="add",quads_tilt_attr_R1="EntranceRoll",quads_tilt_attr_R2="ExitRoll")
    for _ in range(2):
        set_correction_tilt(ring,[30e-6],[q],config=config)
    assert physical_angle(ring[q],"EntranceRoll")==pytest.approx(160e-6)
    assert physical_angle(ring[q])==pytest.approx(100e-6)


def test_lm_rejected_tilt_trial_preserves_accepted_state(case,monkeypatch):
    ring,q,options=case
    put_tilt(ring,q,200e-6)
    target=ring.deepcopy()
    put_tilt(target,q,300e-6)
    before=pickle.dumps(ring)
    original=core.solve_step_lm
    def opposite(*args,**kwargs):
        update,damping,modes,singular=original(*args,**kwargs)
        return -update,damping,modes,singular
    monkeypatch.setattr(core,"solve_step_lm",opposite)
    _,iterations,_,fit=capture_fit(ring,options,direct(target,options,False),
        nIter=2,algorithm="lm",nLMIter=2,quads_tilt_ind=[q],
        fit_cfg=FitInitConfig(quads_tilt_method="add"))
    assert pickle.dumps(ring)==before
    for vector, iteration in zip(fit[0],iterations):
        np.testing.assert_array_equal(vector,[0.])
        assert physical_angle(iteration["ring"][q])==pytest.approx(200e-6)


def test_gui_round_trip_preserves_tilt_method_and_explicit_zero_policy(tmp_path):
    from pyLOCO.gui.models.project import LocoConfiguration

    cfg = LocoConfiguration.from_dict({"parameters": {
        "quads_tilt": True, "quads_tilt_method": "add", "init_policy": "{'quads_tilt':'tilts:zeros'}",
    }})
    path = cfg.save(tmp_path / "tilt.yaml")
    native = LocoConfiguration.load(path).to_backend_mapping()["FitInitConfig"]
    assert native["quads_tilt_method"] == "add"
    assert native["init_policy"] == {"quads_tilt": "tilts:zeros"}
