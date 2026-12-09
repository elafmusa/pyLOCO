"""Compare fixed-path ORM increments against independent RF-constrained orbits.

Only Linear is checked against the full coupled ORM. For Analytical, subtract
its fixed-momentum response first to isolate the shared longitudinal term.
Passing that comparison does not validate coupled transverse optics.
"""

import at
import numpy as np
import pytest
from scipy.constants import c

from pyLOCO.response_matrix import response_matrix
from test_response_matrix_correctors import _fodo_ring_with_correctors


CASES = [
    (False, False, False),
    (False, True, False),
    (True, False, False),
    (True, True, False),
    (False, True, True),
    (True, False, True),
    (True, True, True),
]


def benchmark(coupled, thick, cross_kicks):
    ring = _fodo_ring_with_correctors()
    bpms = np.flatnonzero(at.get_bool_index(ring, at.Monitor))
    h, v = [next(i for i, element in enumerate(ring)
                 if element.FamName == name) for name in ("HCOR_F", "VCOR_D")]
    if thick:
        ring[h] = at.Multipole("HC", 0.08, [0.0], [0.0])
        ring[v] = at.Multipole("VC", 0.12, [0.0], [0.0])
    if coupled:
        # A localized skew term mixes the planes and generates vertical dispersion.
        index = next(i for i, element in enumerate(ring) if element.FamName == "QD")
        ring[index] = ring[index].deepcopy()
        ring[index].PolynomA[1] = 0.12
    ring.append(at.RFCavity("RF", 0.0, 2e6, 90*c/ring.get_s_pos(len(ring))[0],
                            90, ring.energy))
    ring.disable_6d()
    rf_ring = ring.enable_6d(at.RFCavity, copy=True)
    assert rf_ring.is_6d and not ring.is_6d
    kick = 1e-5
    hc, vc = (0.25, -0.35) if cross_kicks else (0., 0.)

    def finite_difference(model, rf_constrained):
        result = []
        for index, vector in [(h, (1., hc)), (v, (vc, 1.))]:
            states = []
            for sign in (1, -1):
                trial = model.deepcopy()
                element = trial[index]
                dx, dy = np.asarray(vector) * sign * kick / 2
                if thick:
                    element.PolynomB[0] -= dx / element.Length
                    element.PolynomA[0] += dy / element.Length
                else:
                    element.KickAngle[:] += [dx, dy]
                find = at.find_orbit6 if rf_constrained else at.find_orbit4
                states.append(find(trial, refpts=bpms)[1][:, [0, 2]].T.ravel())
            result.append(states[0] - states[1])
        return np.column_stack(result)

    direct4 = finite_difference(ring, False)
    direct6 = finite_difference(rf_ring, True)
    results = {}
    for method in ("Linear", "Analytical"):
        if method == "Analytical" and cross_kicks:
            continue
        opts = dict(bpm_ords=bpms, cm_ords=([h], [v]),
                    dkick=(np.array([kick]), np.array([kick])),
                    HCMCoupling=[hc], VCMCoupling=[vc], calculator=method)
        m4 = response_matrix(ring, fixedpathlength=False, **opts)
        m6 = response_matrix(ring, fixedpathlength=True, **opts)
        results[method] = (m4, m6)
    return direct4, direct6, results


def block_rms(matrix):
    x, y = np.split(matrix, 2)
    blocks = np.stack((x[:, 0], x[:, 1], y[:, 0], y[:, 1]))
    return np.sqrt(np.mean(blocks**2, axis=1))


@pytest.mark.parametrize("coupled,thick,cross_kicks", CASES)
def test_fixed_path_length_against_rf_constrained_orbits(coupled, thick, cross_kicks):
    direct4, direct6, models = benchmark(coupled, thick, cross_kicks)
    expected = direct6 - direct4
    expected_blocks = block_rms(expected)
    # Ensure the coupled reference actually exercises every block. The pure
    # vertical column vanishes in the uncoupled case to first order in the kick.
    if coupled:
        assert np.all(expected_blocks > 1e-8)
    if not coupled and not cross_kicks:
        assert expected_blocks[1] < 1e-12

    for method, (model4, model6) in models.items():
        # Compare increments separately so the Analytical transverse
        # approximation cannot hide or amplify a longitudinal error.
        error = block_rms((model6 - model4) - expected)
        assert np.all(error < 1.5e-9), (method, error)
        if method == "Linear":
            np.testing.assert_allclose(model4, direct4, rtol=2e-8, atol=1e-12)
            assert np.all(block_rms(model6 - direct6) < 1.5e-9)
        if not coupled and not cross_kicks:
            np.testing.assert_allclose((model6 - model4)[:, 1], 0, atol=1e-13)


if __name__ == "__main__":
    for case in CASES:
        d4, d6, models = benchmark(*case)
        for name, (m4, m6) in models.items():
            print(case, name)
            for label, err in [("momentum", m4-d4), ("fixed path", m6-d6),
                               ("increment", (m6-m4)-(d6-d4))]:
                print(label, np.round(block_rms(err)*1e9, 6), "nm")
