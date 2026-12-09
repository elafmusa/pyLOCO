import at
import numpy as np
import pytest
from scipy.constants import c

import pyLOCO.pyloco as core
from pyLOCO.config import fixed_parameters
from pyLOCO.response_matrix import response_matrix
from test_response_matrix_correctors import _fodo_ring_with_correctors


@pytest.fixture
def case(tmp_path, monkeypatch):
    ring = _fodo_ring_with_correctors()
    frequency = 90 * c / ring.get_s_pos(len(ring))[0]
    ring.append(at.RFCavity("RF", 0., 2e6, frequency, 90, ring.energy))
    ring.disable_6d()
    bpm = at.get_refpts(ring, "BPM*")[:8]
    h = at.get_refpts(ring, "HCOR*")[:2]
    v = at.get_refpts(ring, "VCOR*")[:2]
    q = int(at.get_refpts(ring, at.Quadrupole)[0])
    monkeypatch.setattr(fixed_parameters, "dk", 1e-4)
    return ring, q, dict(
        used_bpms_ords=bpm, used_cor_ords=(h,v), quads_ords=[q], skew_ords=[],
        CAVords=[len(ring)-1], nHBPM=len(bpm), nVBPM=len(bpm),
        nHorCOR=len(h), nVerCOR=len(v), CMstep=(np.full(len(h),1e-5),np.full(len(v),1e-5)),
        weights=np.full(2*len(bpm),1e-6), rfStep=100., Frequency=frequency, HarmNumber=90,
        auto_correct_delta=False, output_dir=tmp_path, nIter=2, fit_list=("quads",),
    )


def direct(ring, case, fixed_path):
    """Track independent kick states on the appropriate 4D or active-RF ring."""
    model = ring.enable_6d(at.RFCavity, copy=True) if fixed_path else ring
    columns = []
    for plane, indices in enumerate(case["used_cor_ords"]):
        for i, kick in zip(indices, case["CMstep"][plane]):
            states = []
            for sign in (+1,-1):
                trial = model.deepcopy()
                trial[i].KickAngle[plane] += sign*kick/2
                states.append(at.find_orbit(trial, refpts=case["used_bpms_ords"])[1][:,[0,2]].T.ravel())
            columns.append(states[0]-states[1])
    return np.column_stack(columns)


@pytest.mark.parametrize("algorithm,fixed_path,method", [
    ("lm",None,"Linear"), ("gn",False,"Linear"), ("lm",True,"Linear"),
    ("gn",True,"Linear"), ("lm",True,"Analytical"),
])
def test_longitudinal_conditions_at_each_stage(case, monkeypatch, algorithm, fixed_path, method):
    ring,q,params = case
    reference = ring.deepcopy()
    plus,minus=ring.deepcopy(),ring.deepcopy()
    plus[q].PolynomB[1]+=1e-4
    minus[q].PolynomB[1]-=1e-4
    expected=direct(ring,params,bool(fixed_path))
    target=direct(plus,params,bool(fixed_path))
    expected_j=(target-direct(minus,params,bool(fixed_path)))/2e-4
    configs,initial,jacobians,stages=[],[],[],[]

    def trace(model, *, config):
        configs.append((config.fixedpathlength, config.calculator))
        return response_matrix(model,config=config)

    monkeypatch.setattr(core,"response_matrix",trace)
    params.pop("rfStep")
    result=core.pyloco(
        ring, algorithm=algorithm, orm_measured=target, response_matrix_calculator=method,
        initial_model_orm_callback=initial.append, calculator_trace_callback=stages.append,
        jacobian_callback=lambda jac, **_:jacobians.append(jac.copy()), calculate_delta_chi2=True,
        **({} if fixed_path is None else {"fixedpathlength":fixed_path}), **params,
    )
    assert set(configs)=={(bool(fixed_path),method)}
    assert {"main_model_orm","final_model_orm"}.issubset({stage["stage"] for stage in stages})
    if algorithm == "lm":
        assert any(stage["stage"]=="trial_model_orm" for stage in stages)
    np.testing.assert_allclose(initial[0],expected,atol=2e-9)
    predicted=jacobians[0][:,0].reshape(target.shape,order="F")
    np.testing.assert_allclose(predicted,expected_j,rtol=4e-3,atol=3e-7)
    np.testing.assert_allclose(result[3],target,atol=2e-9)

    # Compare the real spawned derivative with the serial worker calculation.
    # Undo the parent's tracing wrapper before invoking the worker directly.
    monkeypatch.setattr(core,"response_matrix",response_matrix)
    nominal=response_matrix(
        reference, bpm_ords=params["used_bpms_ords"], cm_ords=params["used_cor_ords"],
        dkick=params["CMstep"], calculator=method, fixedpathlength=bool(fixed_path),
    )
    monkeypatch.setattr(core,"G_C",np.eye(nominal.shape[0]),raising=False)
    monkeypatch.setattr(core,"G_CMODEL",nominal,raising=False)
    serial,_,_=core.generating_quads_response_matrices(
        q,reference,params["CMstep"],params["used_cor_ords"],params["used_bpms_ords"],1e-4,
        True,np.zeros(2),np.zeros(2),100.,False,"quads",core.FitInitConfig(),False,
        orm_calculator=method,fixedpathlength=bool(fixed_path),
    )
    np.testing.assert_allclose(predicted,serial,rtol=1e-10,atol=1e-14)


def test_energy_shift_diagnostics_use_measured_rf_step(case, monkeypatch):
    ring,_,params=case
    opts=dict(bpm_ords=params["used_bpms_ords"],cm_ords=params["used_cor_ords"],
              dkick=params["CMstep"],Frequency=params["Frequency"],HarmNumber=params["HarmNumber"],
              fixedpathlength=False,includeDispersion=True,cav_ords=params["CAVords"])
    measured=response_matrix(ring,rfStep=80.,**opts)
    target=measured.copy()
    dispersion=-at.get_mcf(ring)*params["Frequency"]/80.*measured[:,-1]
    target[:,0]+=2e-5*dispersion
    target[:,1]-=1e-5*dispersion
    params.update(fit_list=("HCMEnergyShift","delta_rf"),nIter=3,svd_threshold=1e-12)
    nominal_chi=[]
    evaluate=core.compute_delta_chi2

    def collect(*args,**kwargs):
        delta, nominal=evaluate(*args,**kwargs)
        nominal_chi.append(nominal)
        return delta,nominal

    monkeypatch.setattr(core,"compute_delta_chi2",collect)
    result=core.pyloco(
        ring, orm_measured=target[:,:-1],includeDispersion=True,
        measured_eta_x=measured[:params["nHBPM"],-1],
        measured_eta_y=measured[params["nHBPM"]:,-1],
        measured_rf_step=80., calculate_delta_chi2=True, **params,
    )
    np.testing.assert_allclose(result[3],target,atol=3e-9)
    np.testing.assert_allclose(nominal_chi,result[5],atol=1e-15)
    np.testing.assert_allclose(core.get_fit_param_block(result[1],"HCMEnergyShift"),
                               [2e-5,-1e-5],atol=2e-9)
    assert core.get_fit_param_block(result[1],"delta_rf").item()==pytest.approx(80.,abs=.02)


@pytest.mark.parametrize("extra,match", [
    ({"response_matrix_calculator":"Tracking"}, "Tracking"),
    ({"quad_jacobian_calculator":"Analytical"}, "numerical quads"),
    ({"skew_jacobian_calculator":"Analytical","fit_list":("skew_quads",)}, "numerical skew_quads"),
    ({"fit_list":("HCMEnergyShift",)}, "corrector-energy shifts"),
])
def test_unsupported_fixed_path_fit_fails_early(case, extra, match):
    ring,_,params=case
    with pytest.raises(ValueError,match=match):
        core.pyloco(ring,fixedpathlength=True,**(params|extra))


def test_native_6d_full_response_and_fit_rejected(case):
    ring,_,params=case
    active=ring.enable_6d(at.RFCavity,copy=True)
    with pytest.raises(ValueError,match="native 6D"):
        response_matrix(active, calculator="Tracking")
    with pytest.raises(ValueError,match="native 6D"):
        core.pyloco(active,**params)
    with pytest.raises(ValueError,match="Tracking"):
        response_matrix(ring, calculator="Tracking", fixedpathlength=True)
