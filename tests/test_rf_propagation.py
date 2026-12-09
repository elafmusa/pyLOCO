from dataclasses import replace

import at
import numpy as np
import pytest
from scipy.constants import c

import pyLOCO.pyloco as core
from pyLOCO.config import FitInitConfig, RMConfig, fixed_parameters
from pyLOCO.response_matrix import response_matrix
from test_response_matrix_correctors import _fodo_ring_with_correctors


@pytest.fixture
def machine():
    ring = _fodo_ring_with_correctors()
    ring.append(at.RFCavity("RFC", 0, 3e6, 351e6, 400, 1e9))
    ring.disable_6d()
    bpm = np.asarray(at.get_refpts(ring, at.Monitor), dtype=int)[:4]
    hcor = np.asarray(at.get_refpts(ring, "HCOR*"), dtype=int)[:2]
    vcor = np.asarray(at.get_refpts(ring, "VCOR*"), dtype=int)[:2]
    quad = int(np.flatnonzero(at.get_bool_index(ring, at.Quadrupole))[0])
    return ring, quad, RMConfig(
        bpm_ords=bpm, cm_ords=(hcor, vcor), cav_ords=[len(ring)-1],
        dkick=(np.full(2, 1e-5), np.full(2, 1e-5)), rfStep=100.,
        includeDispersion=True, fixedpathlength=False,
    )


@pytest.mark.parametrize("harmonic,frequency,explicit", [
    (3840, 499664399.4230182, False), (400, 351e6, False), (612, 500e6, True),
])
@pytest.mark.parametrize("block", ["quads", "skew_quads", "quads_tilt"])
def test_spawn_matches_serial_rf_jacobian(machine, tmp_path, monkeypatch,
                                         harmonic, frequency, explicit, block):
    ring, quad, cfg = machine
    cfg.Frequency, cfg.HarmNumber = frequency, harmonic
    if not explicit:
        monkeypatch.setattr(fixed_parameters, "Frequency", frequency)
        monkeypatch.setattr(fixed_parameters, "HarmNumber", harmonic)
    rf = dict(Frequency=frequency, HarmNumber=harmonic)
    options = rf if explicit else {}
    model = response_matrix(ring, config=cfg)
    calibration = np.eye(model.shape[0])
    monkeypatch.setattr(core, "G_C", calibration, raising=False)
    monkeypatch.setattr(core, "G_CMODEL", model, raising=False)
    init = FitInitConfig()
    zeros = np.zeros(2)
    args = (ring, model, cfg.dkick, cfg.cm_ords, cfg.bpm_ords, [quad], 1e-4,
            calibration, True, zeros, zeros, cfg.rfStep)
    if block == "quads_tilt":
        serial, _, _ = core.generating_quads_tilt_response_matrices(
            quad, ring.deepcopy(), cfg.dkick, cfg.bpm_ords, cfg.cm_ords, 1e-4,
            True, False, zeros, zeros, cfg.rfStep, 0., init, True,
            CAVords=cfg.cav_ords, **rf,
        )
        jac, _ = core.calculate_quads_tilt_jacobian(
            *args, auto_correct_delta=False, processes=1, includeDispersion=True,
            quads_tilt_fit=[0.], fit_cfg=init, output_dir=tmp_path,
            CAVords=cfg.cav_ords, **options,
        )
    else:
        serial, _, _ = core.generating_quads_response_matrices(
            quad, ring.deepcopy(), cfg.dkick, cfg.cm_ords, cfg.bpm_ords, 1e-4,
            True, zeros, zeros, cfg.rfStep, False, block, init, True,
            CAVords=cfg.cav_ords, **rf,
        )
        jac, _ = core.calculate_quads_jacobian(
            *args, block, CAVords=cfg.cav_ords, auto_correct_delta=False,
            processes=1, includeDispersion=True, fit_cfg=init,
            output_dir=tmp_path, **options,
        )
        if block == "quads":
            # Independent RF reference: perturb K directly and solve the two
            # synchronous orbits with the requested RF-derived path offset.
            half_offset = -c * harmonic * cfg.rfStep / (2 * frequency**2)
            responses = []
            for dk in (1e-4, -1e-4):
                perturbed = ring.deepcopy()
                perturbed[quad].PolynomB[1] += dk
                up = at.find_sync_orbit(perturbed, half_offset, refpts=cfg.bpm_ords)[1]
                down = at.find_sync_orbit(perturbed, -half_offset, refpts=cfg.bpm_ords)[1]
                responses.append((up - down)[:, [0, 2]].T.ravel())
            expected_rf = (responses[0] - responses[1]) / 2e-4
            assert np.linalg.norm(expected_rf) > 1e-10
            np.testing.assert_allclose(jac[0, :, -1], expected_rf, rtol=1e-8, atol=1e-12)
            # Exercise the full-ORM fallback as well as both RF-only transports.
            eta, _ = core.calculate_quads_dispersion_jacobian(
                *args, CAVords=cfg.cav_ords, auto_correct_delta=False,
                fit_cfg=init, use_mp=True, workers=1, **options,
            )
            np.testing.assert_allclose(eta[0], expected_rf, rtol=1e-8, atol=1e-12)
            for transport in ("per_task", "initializer"):
                eta, _ = core.calculate_quads_dispersion_jacobian(
                    *args, CAVords=cfg.cav_ords, auto_correct_delta=False,
                    fit_cfg=init, use_mp=True, workers=1, mp_worker_mode="rf_only",
                    worker_transport=transport, **options,
                )
                np.testing.assert_allclose(eta[0], serial[:, -1], rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(jac[0, :, :-1], serial[:, :-1], rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(jac[0, :, -1], serial[:, -1], rtol=1e-9, atol=1e-13)


@pytest.mark.parametrize("algorithm,harmonic,explicit,fit_rf_step", [
    ("lm", 400, True, False), ("gn", 612, True, False),
    ("lm", 612, False, False), ("gn", 400, False, False),
    ("lm", 400, True, True),
])
def test_fit_propagates_nominal_rf_to_every_model(machine, tmp_path, monkeypatch,
                                                  algorithm, harmonic, explicit, fit_rf_step):
    ring, quad, cfg = machine
    cfg.Frequency, cfg.HarmNumber = 351e6, harmonic
    if not explicit:
        monkeypatch.setattr(fixed_parameters, "Frequency", cfg.Frequency)
        monkeypatch.setattr(fixed_parameters, "HarmNumber", cfg.HarmNumber)
    truth = ring.deepcopy()
    truth[quad].PolynomB[1] += 1e-3
    target_step = 115. if fit_rf_step else cfg.rfStep
    target = response_matrix(truth, config=replace(cfg, rfStep=target_step))
    calls = []

    def trace(model, *, config):
        calls.append((config.Frequency, config.HarmNumber, config.rfStep))
        return response_matrix(model, config=config)

    monkeypatch.setattr(core, "response_matrix", trace)
    result = core.pyloco(
        ring, algorithm=algorithm, nIter=2, used_bpms_ords=cfg.bpm_ords,
        used_cor_ords=cfg.cm_ords, quads_ords=[quad], skew_ords=[],
        CAVords=cfg.cav_ords, nHBPM=4, nVBPM=4, nHorCOR=2, nVerCOR=2,
        orm_measured=target[:, :-1], measured_eta_x=target[:4, -1],
        measured_eta_y=target[4:, -1], weights=np.ones(8),
        includeDispersion=True, CMstep=cfg.dkick, rfStep=cfg.rfStep,
        fit_list=("delta_rf", "quads") if fit_rf_step else ("quads",),
        output_dir=tmp_path,
        auto_correct_delta=False, calculate_delta_chi2=True,
        **(dict(Frequency=cfg.Frequency, HarmNumber=harmonic) if explicit else {}),
    )
    assert len(calls) >= 5
    assert {(frequency, h) for frequency, h, _ in calls} == {(cfg.Frequency, harmonic)}
    assert calls[0][2] == cfg.rfStep
    if fit_rf_step:
        assert calls[-1][2] == pytest.approx(target_step, abs=0.1)
    else:
        assert {step for _, _, step in calls} == {cfg.rfStep}
    for columns in (slice(None, -1), slice(-1, None)):
        np.testing.assert_allclose(result[3][:, columns], target[:, columns], atol=2e-8)
