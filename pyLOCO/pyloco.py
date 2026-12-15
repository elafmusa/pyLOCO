import numpy as np
from numpy.linalg import svd
import logging
import matplotlib.pyplot as plt
from pathlib import Path
LOGGER = logging.getLogger(__name__)
import time
import json
import copy
from .initial_fit import build_initial_fit_parameters
from .set_parameters import set_correction, set_correction_tilt, _get_attr_scalar, _initial_values_for_block, \
    _resolve_attr_for_block_read, _family_members
import os
import h5py
import multiprocessing as mp
from multiprocessing import shared_memory
from .config import BLOCK_ORDER, RMConfig, FitInitConfig, _cfg_get, get_mcf, fixed_parameters
from .parallel import available_worker_count
from .response_matrix import calculate_rf_response, response_matrix
import time
fit_cfg = FitInitConfig()
import warnings

from .analytic_orm_with_normal_quad_errors import analytic_orm_variation_with_normal_quadrupole
from .analytic_orm_with_skew_quad_errors import analytic_orm_variation_with_skew_quadrupole


warnings.filterwarnings("ignore", category=RuntimeWarning)


MAX_ADAPTIVE_STEP_ITERATIONS = 25


class _WorkflowProgressReporter:
    """Emit monotonic, bounded LOCO workflow checkpoints."""

    def __init__(self, callback, total_iterations):
        self.callback = callback
        self.total_iterations = max(0, int(total_iterations))
        self.last_fraction = 0.0

    def emit(self, phase, fraction, message, *, iteration=0, **details):
        if self.callback is None:
            return
        bounded = min(1.0, max(self.last_fraction, float(fraction)))
        self.last_fraction = bounded
        event = {
            "phase": str(phase),
            "iteration": int(iteration),
            "total_iterations": self.total_iterations,
            "workflow_fraction": bounded,
            "message": str(message),
        }
        event.update(details)
        self.callback(event)

    def iteration_fraction(self, iteration, phase_fraction):
        total = max(1, self.total_iterations)
        within = min(1.0, max(0.0, float(phase_fraction)))
        return 0.05 + 0.90 * (((int(iteration) - 1) + within) / total)


def _require_finite_evaluation(
        values, *, evaluation, calculator, iteration=None,
        block=None, group=None, step=None, raise_on_nonfinite=True):
    """Raise with actionable context when an ORM/Jacobian evaluation is invalid."""
    array = np.asarray(values)
    nonfinite_count = int(array.size - np.count_nonzero(np.isfinite(array)))
    if nonfinite_count == 0:
        return 0

    details = [
        f"evaluation={evaluation}",
        f"calculator={calculator}",
        f"iteration={iteration if iteration is not None else 'unknown'}",
        f"nonfinite_count={nonfinite_count}",
        f"shape={array.shape}",
    ]
    if block is not None:
        details.append(f"block={block}")
    if group is not None:
        details.append(f"group={list(group)}")
    if step is not None:
        details.append(f"step={float(step):.12e}")
    message = "Non-finite LOCO evaluation: " + ", ".join(details)
    print(
        "\n========== NON-FINITE LOCO EVALUATION ==========\n"
        f"{message}\n"
        "================================================\n",
        flush=True,
    )
    if raise_on_nonfinite:
        raise FloatingPointError(message)
    return nonfinite_count


def _raise_if_cancelled(cancel_callback):
    if cancel_callback is not None and cancel_callback():
        raise RuntimeError("LOCO run cancelled by the user.")


def _wait_for_pool_result(pending, pool, cancel_callback, stage):
    """Poll a multiprocessing result so GUI cancellation can terminate workers."""
    while True:
        try:
            return pending.get(timeout=0.1)
        except mp.TimeoutError:
            if cancel_callback is not None and cancel_callback():
                pool.terminate()
                raise RuntimeError(f"LOCO run cancelled during {stage}.")

#SAVE_JACOBIANS = False

# ============================================================================== #
#                                    ORMs                                        #
# ============================================================================== #


def weight_matrix(W, include_dispersion=False,
                  hor_dispersion_weight=1, ver_dispersion_weight=1,
                  nHBPM=None, nVBPM=None, nHorCOR=None, nVerCOR=None):
    """
    Constructs the full weight matrix including orbit and optional dispersion terms.
    Parameters
    ----------
    W : 1D array of BPM stds (nHBPM + nVBPM,)
    SC : SimulatedCommissioning object (not used here but kept for interface consistency)
    include_dispersion : bool, whether to include dispersion weights
    hor_dispersion_weight : float, horizontal dispersion weight
    ver_dispersion_weight : float, vertical dispersion weight
    nHBPM, nVBPM : int, number of horizontal and vertical BPMs
    nHorCOR, nVerCOR : int, number of horizontal and vertical correctors

    Returns
    -------
    W_matrix : 2D array of weights, shape = (nHBPM + nVBPM [+ dispersion], nHorCOR + nVerCOR [+ 1])
    """

    if nHBPM is None or nVBPM is None or nHorCOR is None or nVerCOR is None:
        raise ValueError("Must provide nHBPM, nVBPM, nHorCOR, and nVerCOR.")

    # Orbit weight matrix: repeat std vector across all correctors
    W_matrix = np.outer(W, np.ones(nHorCOR + nVerCOR))  # shape: (nBPMs, nCorrectors)
    W_matrix_chi = np.outer(W, np.ones(nHorCOR + nVerCOR))

    if include_dispersion == True:
        # Split orbit BPM stds into horizontal and vertical parts
        W_H = W[:nHBPM]
        W_V = W[nHBPM:]

        dispersion_std = np.concatenate([
            W_H / hor_dispersion_weight,
            W_V / ver_dispersion_weight
        ]).reshape(-1, 1)  # column vector (nHBPM + nVBPM, 1)

        W_matrix = np.hstack((W_matrix, dispersion_std))  # shape: (nBPMs, nCORs + 1)

        dispersion_std_chi = np.concatenate([
            W_H / 1,
            W_V / 1
        ]).reshape(-1, 1)  # column vector (nHBPM + nVBPM, 1)

        W_matrix_chi = np.hstack((W_matrix_chi, dispersion_std_chi))  # shape: (nBPMs, nCORs + 1)

    W_flat = W_matrix.reshape(-1, 1, order='F')
    W_flat_chi = W_matrix_chi.reshape(-1, 1, order='F')

    return W_flat, W_flat_chi


ORM_TERM_MODES = ("full", "diagonal", "off_diagonal")


def normalize_orm_terms(orm_terms=None, remove_coupling_=None):
    """Return the objective's canonical transverse ORM block selection.

    ``remove_coupling_`` is retained solely as a compatibility input for old
    projects and direct API callers: True meant diagonal-only, False meant the
    full ORM.  New callers should provide ``orm_terms`` explicitly.
    """
    if orm_terms in (None, ""):
        return "diagonal" if remove_coupling_ is not False else "full"
    aliases = {
        "all": "full", "full_orm": "full", "diagonal_only": "diagonal",
        "off-diagonal": "off_diagonal", "offdiagonal": "off_diagonal",
        "off_diagonal_only": "off_diagonal",
    }
    value = aliases.get(str(orm_terms).strip().lower(), str(orm_terms).strip().lower())
    if value not in ORM_TERM_MODES:
        raise ValueError(
            f"Unsupported ORM terms selection {orm_terms!r}; expected full, diagonal, or off_diagonal."
        )
    return value


def build_orm_term_indices(nHBPM, nVBPM, nHorCOR, nVerCOR,
                           include_dispersion, orm_terms="diagonal"):
    """Build canonical Fortran-flat indices for selected ORM blocks.

    RF-dispersion entries are always retained independently of the transverse
    ORM block choice.
    """
    mode = normalize_orm_terms(orm_terms)
    n_bpm = int(nHBPM) + int(nVBPM)
    n_cor = int(nHorCOR) + int(nVerCOR)
    mask = np.zeros((n_bpm, n_cor + int(bool(include_dispersion))), dtype=bool)
    if mode == "full":
        mask[:, :n_cor] = True
    elif mode == "diagonal":
        mask[:nHBPM, :nHorCOR] = True       # XX
        mask[nHBPM:, nHorCOR:n_cor] = True  # YY
    else:
        mask[:nHBPM, nHorCOR:n_cor] = True  # XY
        mask[nHBPM:, :nHorCOR] = True       # YX
    if include_dispersion:
        mask[:, -1] = True
    selected = np.flatnonzero(mask.reshape(-1, order="F"))
    return selected, selected.copy(), n_bpm


def select_orm_terms(orm1, orm2, W=None, Jacobian=None,
                     nHBPM=None, nVBPM=None, nHorCOR=None, nVerCOR=None,
                     include_dispersion=False, orm_terms="diagonal",
                     for_chi_squared=False):
    """Apply one objective ORM-block mask to data, weights and Jacobian."""
    if None in [nHBPM, nVBPM, nHorCOR, nVerCOR]:
        raise ValueError("Must provide all BPM and corrector counts.")
    _validate_loco_system_dimensions(
        orm1, orm2, W, Jacobian,
        nHBPM=nHBPM, nVBPM=nVBPM, nHorCOR=nHorCOR, nVerCOR=nVerCOR,
        include_dispersion=include_dispersion,
    )
    fit_indices, chi_indices, _ = build_orm_term_indices(
        nHBPM, nVBPM, nHorCOR, nVerCOR, include_dispersion, orm_terms
    )
    selected = chi_indices if for_chi_squared else fit_indices
    return (
        orm1[selected], orm2[selected],
        W[selected] if W is not None else None,
        Jacobian[selected, :] if Jacobian is not None else None,
        fit_indices, chi_indices,
    )


def remove_coupling(orm1, orm2, W=None, Jacobian=None,
                    nHBPM=None, nVBPM=None, nHorCOR=None, nVerCOR=None,
                    include_dispersion=False, for_chi_squared=False):
    """
    Remove coupling-related rows from ORMs, Jacobian, and weight matrix.

    Parameters
    ----------
    orm1, orm2 : np.ndarray
        Canonically flattened response arrays. Column-major ordering is all
        ORM columns first, followed by the RF-response column containing
        ``eta_x`` rows then ``eta_y`` rows.
    W : np.ndarray, shape (nBPM * nCOR [+disp], 1)
        Weight vector or matrix
    Jacobian : np.ndarray, shape (nBPM * nCOR [+disp], nParams)
        Full Jacobian matrix
    nHBPM, nVBPM, nHorCOR, nVerCOR : int
        Number of horizontal/vertical BPMs and correctors
    include_dispersion : bool
        Whether the final RF-response column is included. Both horizontal and
        vertical RF-response entries are retained by coupling removal.

    Returns
    -------
    orm1_filtered : np.ndarray
    orm2_filtered : np.ndarray
    W_filtered : np.ndarray or None
    Jacobian_filtered : np.ndarray or None
    iNoCoupling : np.ndarray of indices kept
    """
    if None in [nHBPM, nVBPM, nHorCOR, nVerCOR]:
        raise ValueError("Must provide all BPM and corrector counts.")

    return select_orm_terms(
        orm1, orm2, W, Jacobian, nHBPM, nVBPM, nHorCOR, nVerCOR,
        include_dispersion, "diagonal", for_chi_squared,
    )


def build_iNoCoupling(nHBPM, nVBPM, nHorCOR, nVerCOR, includeDispersion):
    return build_orm_term_indices(
        nHBPM, nVBPM, nHorCOR, nVerCOR, includeDispersion, "diagonal"
    )


def _canonicalize_measured_response(
        orm_measured, measured_eta_x, measured_eta_y, *,
        nHBPM, nVBPM, nHorCOR, nVerCOR, include_dispersion):
    """Return the canonical response matrix consumed by the LOCO core.

    Public callers may pass the pure ORM plus separate ``measured_eta_x/y``
    vectors (the preferred interface), while legacy callers that already
    appended the RF-response column remain supported.  Canonical matrix order
    is ORM columns first and ``[eta_x, eta_y]`` as the final column.
    """
    measured = np.asarray(orm_measured, dtype=float)
    n_bpm = int(nHBPM) + int(nVBPM)
    n_cor = int(nHorCOR) + int(nVerCOR)
    if measured.ndim != 2 or measured.shape[0] != n_bpm:
        raise ValueError(
            f"Measured response shape {measured.shape} is invalid; expected "
            f"{n_bpm} BPM rows (nHBPM={nHBPM}, nVBPM={nVBPM})."
        )
    expected_columns = n_cor + int(bool(include_dispersion))
    if not include_dispersion:
        if measured.shape[1] != n_cor:
            raise ValueError(
                f"Measured ORM shape {measured.shape} is invalid without "
                f"dispersion; expected ({n_bpm}, {n_cor})."
            )
        return measured

    eta_available = measured_eta_x is not None and measured_eta_y is not None
    eta = None
    if eta_available:
        eta_x = np.asarray(measured_eta_x, dtype=float).ravel()
        eta_y = np.asarray(measured_eta_y, dtype=float).ravel()
        if eta_x.size != nHBPM or eta_y.size != nVBPM:
            raise ValueError(
                "Dispersion vector dimensions are inconsistent with the BPM "
                f"ordering: eta_x={eta_x.size} (expected {nHBPM}), "
                f"eta_y={eta_y.size} (expected {nVBPM})."
            )
        eta = np.concatenate((eta_x, eta_y))

    if measured.shape[1] == n_cor:
        if eta is None:
            raise ValueError(
                "includeDispersion=True with a pure ORM requires separate "
                "measured_eta_x and measured_eta_y arrays."
            )
        return np.hstack((measured, eta[:, None]))
    if measured.shape[1] == expected_columns:
        if eta is not None and not np.allclose(
                measured[:, -1], eta, rtol=1e-12, atol=1e-15,
                equal_nan=True):
            raise ValueError(
                "The appended RF-response column disagrees with the supplied "
                "measured_eta_x/measured_eta_y arrays."
            )
        return measured
    raise ValueError(
        f"Measured response shape {measured.shape} is invalid with dispersion; "
        f"expected pure ORM ({n_bpm}, {n_cor}) plus separate eta arrays or "
        f"canonical response ({n_bpm}, {expected_columns})."
    )


def _validate_loco_system_dimensions(
        measured, model, weights, jacobian, *, nHBPM, nVBPM,
        nHorCOR, nVerCOR, include_dispersion):
    """Validate flattened residual/Jacobian invariants before any indexing."""
    expected = (int(nHBPM) + int(nVBPM)) * (
        int(nHorCOR) + int(nVerCOR) + int(bool(include_dispersion))
    )
    sizes = {
        "measured": np.asarray(measured).size,
        "model": np.asarray(model).size,
        "weights": None if weights is None else np.asarray(weights).size,
        "jacobian_rows": None if jacobian is None else np.asarray(jacobian).shape[0],
    }
    inconsistent = any(
        value is not None and value != expected for value in sizes.values()
    )
    if inconsistent:
        raise ValueError(
            "Inconsistent LOCO residual/Jacobian dimensions with dispersion: "
            f"measured={sizes['measured']}, model={sizes['model']}, "
            f"weights={sizes['weights']}, jacobian_rows={sizes['jacobian_rows']}, "
            f"expected={expected}, nHBPM={nHBPM}, nVBPM={nVBPM}, "
            f"nHCor={nHorCOR}, nVCor={nVerCOR}, "
            f"includeDispersion={bool(include_dispersion)}"
        )
    return expected


def select_equally_spaced_elements(total_elements, num_elements):
    step = len(total_elements) // (num_elements - 1)
    return total_elements[::step]


def remove_bad_bpms(data, bad_bpms, total_bpms, axis=0, input_type="positions"):
    """
    Remove bad BPMs from ORM or Jacobian.

    Parameters
    ----------
    data : np.ndarray
        2D ORM (axis=0) or Jacobian (axis=1).
    bad_bpms : array-like
        Bad BPMs given either as:
          - 'positions': BPM indices in BPM list (0-based, horizontal only)
          - 'indices': measurement indices in full ORM/Jacobian (both planes)
    total_bpms : int
        Number of BPMs in one plane.
    axis : int
        0 for ORM (rows), 1 for Jacobian (columns).
    input_type : str
        "positions" (default) → `bad_bpms` are BPM positions in BPM list
        "indices"   → `bad_bpms` are already measurement indices (e.g. 1605, 1659)

    Returns
    -------
    cleaned : np.ndarray
        Data array with bad BPM measurements removed.
    bad_rows : np.ndarray
        The row/column indices that were removed.
    """
    bad_bpms = np.array(bad_bpms, dtype=int)

    if input_type == "positions":

        bad_rows_h = bad_bpms
        bad_rows_v = bad_bpms + total_bpms
        bad_rows = np.concatenate([bad_rows_h, bad_rows_v])

    elif input_type == "indices":

        positions = np.unique(bad_bpms % total_bpms)
        bad_rows_h = positions
        bad_rows_v = positions + total_bpms
        bad_rows = np.concatenate([bad_rows_h, bad_rows_v])
    else:
        raise ValueError("input_type must be 'positions' or 'indices'")

    cleaned = np.delete(data, bad_rows, axis=axis)
    return cleaned, bad_rows


# ============================================================================== #
#                                    For chi Squared                                      #
# ============================================================================== #


def reduced_outliers_to_coupled(iOutliers_reduced, iNoCoupling, n_total):
    """
    Map outliers from reduced (no-coupling) space back to coupled space
    """
    tmp = np.zeros(n_total, dtype=bool)
    tmp[iNoCoupling[iOutliers_reduced]] = True
    return np.where(tmp)[0]


def split_orm_eta_outliers(iOutliers_coupled,
                           nHBPM, nVBPM, nHorCOR, nVerCOR,
                           includeDispersion):
    nORM = (nHBPM + nVBPM) * (nHorCOR + nVerCOR)

    if not includeDispersion:
        return iOutliers_coupled, np.array([], dtype=int)

    # Python 0-based: ORM part is [0 .. nORM-1]
    is_orm = iOutliers_coupled < nORM
    is_eta = iOutliers_coupled >= nORM

    orm_out = iOutliers_coupled[is_orm]
    eta_out = iOutliers_coupled[is_eta] - nORM  # eta-local indices

    return orm_out, eta_out


def rebuild_chi2_outliers(orm_outliers, eta_outliers,
                          nHBPM, nVBPM, nHorCOR, nVerCOR,
                          includeDispersion):
    nORM = (nHBPM + nVBPM) * (nHorCOR + nVerCOR)

    if not includeDispersion:
        return orm_outliers

    return np.concatenate([orm_outliers, eta_outliers + nORM])


def build_chi2_keep_mask(n_total, chi2_outliers):
    mask = np.ones(n_total, dtype=bool)
    mask[chi2_outliers] = False
    return mask


def compute_chi_squared_(
        Mmeas,
        Mmodel,
        Mstd,
        *,
        nHBPM, nVBPM, nHorCOR, nVerCOR,
        include_dispersion,
        remove_coupling_, iNoCoupling,
        iOutliers,
        n_fit_parameters
):
    """
    Faithful Python port of MATLAB lococalcchi2

    Parameters
    ----------
    Mmeas, Mmodel, Mstd : (N,1) arrays
        FULL coupled vectors (before remove_coupling)
    iOutliers : 1D int array
        Outlier indices in FULL coupled space (0-based)
    n_fit_parameters : ndarray
        Jacobian used for the fit (after remove_coupling & outliers)
    """

    Mmeas = Mmeas.copy()
    Mmodel = Mmodel.copy()
    Mstd = Mstd.copy()

    # Mark outliers as NaN (still COUPLED)
    if iOutliers is not None and len(iOutliers) > 0:
        Mmeas[iOutliers] = np.nan
        Mmodel[iOutliers] = np.nan
        Mstd[iOutliers] = np.nan

    # Remove coupling (MATLAB does this AFTER outliers)
    if remove_coupling_:
        # Mmeas, Mmodel, Mstd, _, _ = remove_coupling(
        #    Mmeas, Mmodel, Mstd, None,
        #    nHBPM, nVBPM, nHorCOR, nVerCOR,
        #    include_dispersion,
        #    for_chi_squared=True
        # )

        Mmeas = Mmeas[iNoCoupling]
        Mmodel = Mmodel[iNoCoupling]
        Mstd = Mstd[iNoCoupling]

    # ---- 4) Drop NaNs
    mask = ~np.isnan(Mmeas).ravel()
    Mmeas = Mmeas[mask]
    Mmodel = Mmodel[mask]
    Mstd = Mstd[mask]

    # ---- 5) Chi²
    residuals = (Mmeas - Mmodel) / Mstd
    chi2 = np.sum(residuals ** 2)

    # ---- 6) Degrees of freedom
    dof = len(Mstd) - n_fit_parameters.shape[1]
    if dof <= 0:
        raise ValueError(f"Invalid DOF: {dof}")
    return chi2 / dof


def _resolve_rf_parameters(frequency, harmonic_number):
    """Snapshot legacy RF settings in the caller before dispatching model work."""
    frequency = float(fixed_parameters.Frequency if frequency is None else frequency)
    harmonic = float(
        fixed_parameters.HarmNumber if harmonic_number is None else harmonic_number
    )
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Frequency must be finite and positive")
    if not harmonic.is_integer() or harmonic <= 0:
        raise ValueError("HarmNumber must be a positive integer")
    return frequency, int(harmonic)


def _apply_corrector_energy_shifts(orm, dispersion, h_shifts, v_shifts):
    """Add the fitted momentum offsets to the corrector columns in place."""
    if dispersion is not None:
        shifts = np.concatenate((h_shifts, v_shifts))
        orm[:, :shifts.size] += np.outer(dispersion, shifts)


def _validate_longitudinal_fit(ring, fixedpathlength, calculator, fit_list,
                               quad_jacobian_calculator, skew_jacobian_calculator):
    if getattr(ring, "is_6d", False):
        raise ValueError("Full native 6D ORM fitting is unsupported; supply an explicit 4D lattice.")
    if not fixedpathlength:
        return
    if calculator == "Numerical":
        raise ValueError("Tracking (Numerical) does not support fixedpathlength=True.")
    if {"HCMEnergyShift", "VCMEnergyShift"}.intersection(fit_list):
        raise ValueError("Fixed-path fitting cannot be combined with corrector-energy shifts.")
    for block, method in (("quads", quad_jacobian_calculator), ("skew_quads", skew_jacobian_calculator)):
        if block in fit_list and str(method).strip().lower() == "analytical":
            raise ValueError(f"Fixed-path fitting requires a numerical {block} Jacobian.")


def compute_delta_chi2(
    ring,
    p_final,
    p_initial,
    *,
    fit_list,
    nHBPM, nVBPM, nHorCOR, nVerCOR,
    quads_ords, quads_tilt_ind, skew_ords,
    quad_individuals,
    skew_individuals,
    tilt_individuals, fit_cfg,
    used_bpms_ords, used_cor_ords, CAVords,
    CMstep, rfStep,
    HCMCoupling, VCMCoupling,
    hbpm_gain, hbpm_coupling,
    vbpm_coupling, vbpm_gain,
    HCMEnergyShift, VCMEnergyShift,
    orm_measured, weights_flat_chi_,
    includeDispersion,
    iNoCoupling_chi, iOut_coupled,
    J_,
    response_matrix_calculator="Linear", Frequency=None, HarmNumber=None,
    fixedpathlength=False, energy_shift_dispersion=None, remove_coupling_=True,
):
    """
    MATLAB-equivalent Δχ² per fit parameter
    """

    n_params = len(p_final)
    delta_chi2 = np.zeros(n_params)

    # --- Nominal χ² ---
    cfg = RMConfig(
        dkick=CMstep,
        bpm_ords=used_bpms_ords,
        cm_ords=used_cor_ords,
        cav_ords=CAVords,
        HCMCoupling=HCMCoupling,
        VCMCoupling=VCMCoupling,
        rfStep=rfStep,
        includeDispersion=includeDispersion,
        calculator=response_matrix_calculator, Frequency=Frequency, HarmNumber=HarmNumber,
        fixedpathlength=fixedpathlength,
    )

    orm_model = response_matrix(ring, config=cfg)
    Cmat = _build_C_matrix(hbpm_gain, hbpm_coupling, vbpm_coupling, vbpm_gain)
    orm_model = Cmat @ orm_model
    _apply_corrector_energy_shifts(orm_model, energy_shift_dispersion, HCMEnergyShift, VCMEnergyShift)

    chi2_nominal = compute_chi_squared_(
        Mmeas=orm_measured.reshape(-1, 1, order="F"),
        Mmodel=orm_model.reshape(-1, 1, order="F"),
        Mstd=weights_flat_chi_,
        nHBPM=nHBPM, nVBPM=nVBPM,
        nHorCOR=nHorCOR, nVerCOR=nVerCOR,
        include_dispersion=includeDispersion,
        remove_coupling_=remove_coupling_,
        iNoCoupling=iNoCoupling_chi,
        iOutliers=iOut_coupled,
        n_fit_parameters=J_
    )

    # --- Loop over parameters ---
    for j in range(n_params):

        # Copy final parameters
        p_test = p_final.copy()

        # Reset ONE parameter to initial
        p_test[j] = p_initial[j]

        # Build temporary ring
        ring_tmp, cfg2, Cmat2, Hshift2, Vshift2, prop_dict = _prepare_ring_and_rmconfig(
            ring, p_test,
            fit_list=fit_list,
            nHBPM=nHBPM, nVBPM=nVBPM,
            nHorCOR=nHorCOR, nVerCOR=nVerCOR,
            quads_ords=quads_ords,
            quads_tilt_ind=quads_tilt_ind,
            skew_ords=skew_ords,
            quad_individuals=quad_individuals,
            skew_individuals=skew_individuals,
            tilt_individuals=tilt_individuals, 
            fit_cfg=fit_cfg,
            used_bpms_ords=used_bpms_ords,
            used_cor_ords=used_cor_ords,
            CAVords=CAVords,
            CMstep=CMstep,
            rfStep=rfStep,
            HCMCoupling=HCMCoupling,
            VCMCoupling=VCMCoupling,
            hbpm_gain=hbpm_gain,
            hbpm_coupling=hbpm_coupling,
            vbpm_coupling=vbpm_coupling,
            vbpm_gain=vbpm_gain,
            HCMEnergyShift=HCMEnergyShift,
            VCMEnergyShift=VCMEnergyShift,
            includeDispersion=includeDispersion,
            response_matrix_calculator=response_matrix_calculator, Frequency=Frequency, HarmNumber=HarmNumber,
            fixedpathlength=fixedpathlength,
        )

        # Compute ORM
        orm_test = response_matrix(ring_tmp, config=cfg2)
        orm_test = Cmat2 @ orm_test
        _apply_corrector_energy_shifts(orm_test, energy_shift_dispersion, Hshift2, Vshift2)

        # Compute χ²
        chi2_test = compute_chi_squared_(
            Mmeas=orm_measured.reshape(-1, 1, order="F"),
            Mmodel=orm_test.reshape(-1, 1, order="F"),
            Mstd=weights_flat_chi_,
            nHBPM=nHBPM, nVBPM=nVBPM,
            nHorCOR=nHorCOR, nVerCOR=nVerCOR,
            include_dispersion=includeDispersion,
            remove_coupling_=remove_coupling_,
            iNoCoupling=iNoCoupling_chi,
            iOutliers=iOut_coupled,
            n_fit_parameters=J_
        )

        delta_chi2[j] = chi2_test - chi2_nominal

        if j % 50 == 0:
            print(f"Δχ² progress: {j}/{n_params}")

    return delta_chi2, chi2_nominal

def compute_group_delta_chi2(delta_chi2, blocks):
    group_contributions = {}

    for name, sl in blocks.items():
        values = delta_chi2[sl]

        group_contributions[name] = {
            "sum": np.sum(values),
            "abs_sum": np.sum(np.abs(values)),
            "rms": np.sqrt(np.mean(values**2)),
            "max": np.max(np.abs(values)),
        }

    return group_contributions

# ============================================================================== #
#                           Compute Jacobians of fit parameters
# ============================================================================== #


def compute_jacobian(
    ring, C_model, dkick, dk, bpm_indexes, CMords, quads_ind,
    nHorCOR, nVerCOR, nHBPM, nVBPM, C, CAVords,
    skew_ind=None,
    includeDispersion=False,
    delta_coupling=1e-6,
    delta_skew_=1e-3,
    delta_q_tilt=1e-6,
    include_quads=True,
    include_skew=False,
    include_quads_tilt=False,
    include_bpm_gain=False,
    include_cor_kick=False,
    include_cor_coupling=False,
    include_bpm_coupling=False,
    quads_tilt_ind=None,
    include_delta_RF_frequency=False,
    include_HCMEnergyShift=False,
    include_VCMEnergyShift=False,
    rf_step=fixed_parameters.rfstep,
    quad_individuals=False,
    skew_individuals=True,
    tilt_individuals=True,
    auto_correct_delta=True,
    HCMCoupling=None,
    VCMCoupling=None,
    measured_eta_x=None,
    measured_eta_y=None,
    quads_tilt_fit=None,
    Frequency=None,
    fit_cfg=None,
    iteration=1,
    quad_jacobian_file=None,
    skew_jacobian_file=None,
    quads_tilt_jacobian_file=None,
    force_recompute=True,
    output_dir='output',
    save_jacobians=False,

    # NEW
    quad_jacobian_calculator="Numerical",
    skew_jacobian_calculator="Numerical",
    analytical_thick_quadrupole=True,
    analytical_thick_steerers=False,
    analytical_verbose=False,
    analytical_use_mp=False,
    analytical_formula_use_mp=None,
    analytical_formula_workers=None,
    analytical_dispersion_use_mp=None,
    analytical_dispersion_workers=None,
    analytical_implementation="vectorized",
    analytical_dispersion_calculator=None,
    analytical_dispersion_worker="legacy_full_orm",
    analytical_dispersion_difference="central",
    analytical_thick_skew=True,
    analytical_skew_thick_steerers=False,
    analytical_skew_verbose=False,
    analytical_skew_use_mp=False,
    skew_analytical_formula_use_mp=None,
    skew_analytical_formula_workers=None,
    skew_analytical_dispersion_use_mp=None,
    skew_analytical_dispersion_workers=None,
    skew_analytical_implementation="vectorized",
    skew_analytical_dispersion_calculator=None,
    skew_analytical_dispersion_worker="legacy_full_orm",
    skew_analytical_dispersion_difference="central",
    response_matrix_calculator="Linear",
    calculator_trace_callback=None,
    cancel_callback=None,
    analytical_progress_callback=None,
    analytical_timing_callback=None,
    skew_analytical_timing_callback=None, HarmNumber=None,
    fixedpathlength=False, energy_shift_dispersion=None,
):
    """
    Master function to compute full LOCO Jacobian including:
    - Quadrupole strengths
    - BPM gains/coupling
    - Corrector gains/coupling
    - etc.
    """
    Frequency, HarmNumber = _resolve_rf_parameters(Frequency, HarmNumber)

    from pathlib import Path
    output_dir = Path(output_dir)
    calculator_plan = _calculator_execution_plan(
        response_matrix_calculator, quad_jacobian_calculator
    )
    analytical_implementation = _normalize_analytical_implementation(
        analytical_implementation
    )
    skew_analytical_implementation = _normalize_skew_analytical_implementation(
        skew_analytical_implementation
    )
    response_matrix_calculator = calculator_plan["response_matrix_calculator"]
    analytical_dispersion_calculator = _normalize_analytical_dispersion_calculator(
        analytical_dispersion_calculator,
        fallback=response_matrix_calculator,
    )
    skew_analytical_dispersion_calculator = _normalize_analytical_dispersion_calculator(
        skew_analytical_dispersion_calculator, fallback=response_matrix_calculator
    )
    skew_analytical_dispersion_worker = _normalize_skew_dispersion_worker(
        skew_analytical_dispersion_worker
    )
    analytical_dispersion_worker = _normalize_skew_dispersion_worker(
        analytical_dispersion_worker
    )
    analytical_dispersion_difference = _normalize_dispersion_difference(
        analytical_dispersion_difference
    )
    skew_analytical_dispersion_difference = _normalize_dispersion_difference(
        skew_analytical_dispersion_difference
    )
    normal_formula_mp = analytical_use_mp if analytical_formula_use_mp is None else bool(analytical_formula_use_mp)
    normal_dispersion_mp = analytical_use_mp if analytical_dispersion_use_mp is None else bool(analytical_dispersion_use_mp)
    skew_formula_mp = analytical_skew_use_mp if skew_analytical_formula_use_mp is None else bool(skew_analytical_formula_use_mp)
    skew_dispersion_mp = analytical_skew_use_mp if skew_analytical_dispersion_use_mp is None else bool(skew_analytical_dispersion_use_mp)
    normal_dispersion_diagnostics = []
    skew_dispersion_diagnostics = []
    normal_timing_events = []
    skew_timing_events = []

    def emit_dispersion_diagnostics(storage, callback, event):
        storage.append(dict(event))
        if callback is not None:
            callback(event)

    def emit_timing(storage, callback, event):
        storage.append(dict(event))
        if callback is not None:
            callback(event)

    emit_normal_timing = lambda event: emit_timing(
        normal_timing_events, analytical_timing_callback, event
    )
    emit_skew_timing = lambda event: emit_timing(
        skew_timing_events, skew_analytical_timing_callback, event
    )

    def latest_timing(events, key, default=0):
        return next((event[key] for event in reversed(events) if key in event), default)

    nCOR = nHorCOR + nVerCOR
    C_inv = np.linalg.inv(C)

    if HCMCoupling is None:
        HCMCoupling = np.zeros(nHorCOR, dtype=float)
    else:
        HCMCoupling = np.asarray(HCMCoupling, dtype=float).reshape(-1)
        assert HCMCoupling.size == nHorCOR, "HCMCoupling must have length nHorCOR"

    if VCMCoupling is None:
        VCMCoupling = np.zeros(nVerCOR, dtype=float)
    else:
        VCMCoupling = np.asarray(VCMCoupling, dtype=float).reshape(-1)
        assert VCMCoupling.size == nVerCOR, "VCMCoupling must have length nVerCOR"

    # --- QUADS ---
    J_quad, delta = None, None

    if include_quads:
        method = str(quad_jacobian_calculator).strip().lower()
        quad_elapsed = None
        user_provided = quad_jacobian_file is not None

        quad_dir = output_dir / "jacobians" / "quads"

        # Only create an output directory when we actually intend
        # to save a newly calculated Jacobian.
        if save_jacobians and not user_provided:
            quad_dir.mkdir(parents=True, exist_ok=True)

        J_path = (
            Path(quad_jacobian_file)
            if user_provided
            else quad_dir / (
                f"J_quads_{quad_jacobian_calculator.lower()}_"
                f"iter{iteration}_"
                f"{len(quads_ind)}params_"
                f"{dkick[0][0]}urad_"
                f"{fixed_parameters.rfstep}Hz.h5"
            )
        )
  
        #J_path = quad_jacobian_file if user_provided else f"output/jacobians/quads/J_quads_iter{iteration}_{dkick[0][0]}urad_{fixed_parameters.rfstep}Hz.h5"

        # --- logic ---
        if J_path.exists() and not force_recompute and user_provided and iteration == 1:

            print(f"[Jacobian] Loading user-specified normal-quadrupole Jacobian from {J_path}")
            with h5py.File(J_path, "r") as f:
                J_quad = np.array(f["J_quads"])
                delta = None
        else:
            if J_path.exists() and force_recompute:
                print(f"[Jacobian] File exists, but recomputing as requested (force_recompute=True).")
            elif J_path.exists() and not user_provided:
                print(
                    f"[Jacobian] Ignoring existing auto file; computing new normal-quadrupole Jacobian (iteration {iteration}).")
            else:
                print(f"[Jacobian] Computing normal-quadrupole Jacobian (iteration {iteration})...")
            t = time.perf_counter()
            jacobian_reference_model = C_model
            orm_calculator_used = None

            # ============================================================
            # NUMERICAL NORMAL - QUADRUPOLE JACOBIAN
            # ============================================================

            if method == "numerical":

                _trace_calculator(
                    calculator_trace_callback,
                    "normal_quad_numerical_perturbation_orm",
                    response_matrix_calculator,
                )

                # Reuse the existing central finite-difference implementation
                # with the selected existing ORM implementation.
                orm_calculator = response_matrix_calculator
                # C_model is the main ORM already evaluated with that selected
                # calculator; use it as the finite-difference reference.
                jacobian_model = C_model
                jacobian_reference_model = jacobian_model
                orm_calculator_used = orm_calculator

                J_quad, delta = calculate_quads_jacobian(
                    ring,
                    jacobian_model,
                    dkick,
                    CMords,
                    bpm_indexes,
                    quads_ind,
                    dk,
                    C,
                    quad_individuals,
                    HCMCoupling,
                    VCMCoupling,
                    rf_step,
                    block="quads",
                    CAVords=CAVords,
                    auto_correct_delta=auto_correct_delta,
                    fit_cfg=fit_cfg,
                    includeDispersion=includeDispersion,
                    output_dir=output_dir,
                    log_filename="quad_jacobian_logs2.txt",
                    orm_calculator=orm_calculator,
                    Frequency=Frequency,
                    cancel_callback=cancel_callback,
                    iteration=iteration,
                    progress_callback=analytical_progress_callback, HarmNumber=HarmNumber,
                    fixedpathlength=fixedpathlength,
                )


            # ============================================================
            # ANALYTICAL NORMAL-QUADRUPOLE JACOBIAN
            # ============================================================

            elif method == "analytical":

                print(
                    "[Analytical Jacobian] implementation: "
                    f"{analytical_implementation}"
                )
                # The formula itself is analytical, but its hybrid dispersion
                # column uses the configured response-matrix calculator.
                # Preserve that backend in saved metadata for runtime audits.
                orm_calculator_used = response_matrix_calculator

                _trace_calculator(
                    calculator_trace_callback,
                    "normal_quad_analytical_derivative",
                    "Analytical",
                )

                # --------------------------------------------------------
                # The analytical formula currently calculates ONLY
                #
                #       d ORM / dK
                #
                # Therefore, when dispersion is included in C_model,
                # remove the last column before passing C_model to the
                # analytical function.
                # --------------------------------------------------------

                if includeDispersion:

                    expected_cols = nHorCOR + nVerCOR + 1

                    if C_model.shape[1] != expected_cols:
                        raise ValueError(
                            "includeDispersion=True, but C_model does not "
                            "have the expected dispersion column.\n"
                            f"C_model.shape = {C_model.shape}\n"
                            f"Expected columns = {expected_cols}"
                        )

                    C_model_orm = C_model[:, :-1]

                else:

                    C_model_orm = C_model


                # --------------------------------------------------------
                # 1. Analytical ORM derivative
                #
                # Shape:
                #
                #     (n_parameters,
                #      nHBPM+nVBPM,
                #      nHorCOR+nVerCOR)
                #
                # calculate_quads_jacobian_analytical() itself remains
                # completely unchanged.
                # --------------------------------------------------------

                J_quad, delta = calculate_quads_jacobian_analytical(
                    ring=ring,
                    C_model=C_model_orm,
                    dkick=dkick,
                    used_cor_ind=CMords,
                    bpm_indexes=bpm_indexes,
                    quads_ind=quads_ind,
                    C=C,

                    # IMPORTANT:
                    # analytical function receives ORM only
                    includeDispersion=False,

                    analytical_thick_quadrupole=analytical_thick_quadrupole,
                    analytical_thick_steerers=analytical_thick_steerers,
                    analytical_verbose=analytical_verbose,
                    analytical_use_mp=normal_formula_mp,
                    analytical_workers=analytical_formula_workers,
                    analytical_implementation=analytical_implementation,
                    cancel_callback=cancel_callback,
                    progress_callback=analytical_progress_callback,
                    timing_callback=emit_normal_timing,
                    reserve_dispersion_column=includeDispersion,
                )


                # --------------------------------------------------------
                # 2. Add numerical dispersion derivative, if requested
                # --------------------------------------------------------

                if includeDispersion:

                    dispersion_started = time.perf_counter()
                    _trace_calculator(
                        calculator_trace_callback,
                        "normal_quad_analytical_dispersion_derivative",
                        analytical_dispersion_calculator,
                    )
                    if analytical_dispersion_calculator == response_matrix_calculator:
                        dispersion_reference_model = C_model
                        dispersion_reference_seconds = 0.0
                        dispersion_reference_reused = True
                    else:
                        reference_started = time.perf_counter()
                        _trace_calculator(
                            calculator_trace_callback,
                            "normal_quad_analytical_dispersion_nominal_orm",
                            analytical_dispersion_calculator,
                        )
                        dispersion_reference_cfg = RMConfig(
                            dkick=dkick,
                            bpm_ords=bpm_indexes,
                            cm_ords=CMords,
                            cav_ords=CAVords,
                            HCMCoupling=HCMCoupling,
                            VCMCoupling=VCMCoupling,
                            includeDispersion=True,
                            rfStep=rf_step,
                            calculator=analytical_dispersion_calculator,
                            Frequency=Frequency, HarmNumber=HarmNumber, fixedpathlength=fixedpathlength,
                        )
                        dispersion_reference_model = C @ response_matrix(
                            ring, config=dispersion_reference_cfg
                        )
                        dispersion_reference_seconds = (
                            time.perf_counter() - reference_started
                        )
                        dispersion_reference_reused = False
                    J_eta, delta_eta = calculate_quads_dispersion_jacobian(
                        ring=ring,
                        C_model=dispersion_reference_model,
                        dkick=dkick,
                        used_cor_ind=CMords,
                        bpm_indexes=bpm_indexes,
                        quads_ind=quads_ind,
                        dk=dk,
                        C=C,
                        individuals=quad_individuals,
                        HCMCoupling=HCMCoupling,
                        VCMCoupling=VCMCoupling,
                        rf_step=rf_step,
                        CAVords=CAVords,
                        auto_correct_delta=auto_correct_delta,
                        fit_cfg=fit_cfg,
                        orm_calculator=analytical_dispersion_calculator,
                        cancel_callback=cancel_callback,
                        use_mp=normal_dispersion_mp,
                        workers=analytical_dispersion_workers,
                        progress_callback=analytical_progress_callback,
                        mp_worker_mode=analytical_dispersion_worker,
                        diagnostics_callback=lambda event: emit_dispersion_diagnostics(
                            normal_dispersion_diagnostics,
                            emit_normal_timing, event,
                        ),
                        difference=analytical_dispersion_difference, Frequency=Frequency, HarmNumber=HarmNumber,
                        fixedpathlength=fixedpathlength,
                    )
                    emit_normal_timing({
                            "dispersion_derivative_seconds": (
                                time.perf_counter() - dispersion_started
                            ),
                            "dispersion_output_bytes": int(J_eta.nbytes),
                            "dispersion_multiprocessing": bool(normal_dispersion_mp),
                            "analytical_dispersion_worker": analytical_dispersion_worker,
                            "analytical_dispersion_difference": analytical_dispersion_difference,
                            "analytical_dispersion_calculator": (
                                analytical_dispersion_calculator
                            ),
                            "dispersion_reference_seconds": (
                                dispersion_reference_seconds
                            ),
                            "dispersion_reference_reused": (
                                dispersion_reference_reused
                            ),
                            "dispersion_worker_count": (
                                available_worker_count(requested=analytical_dispersion_workers, task_count=len(quads_ind))
                                if normal_dispersion_mp else 1
                            ),
                    })


                    # ----------------------------------------------------
                    # Sanity checks before concatenation
                    # ----------------------------------------------------

                    if J_quad.ndim != 3:
                        raise ValueError(
                            "Analytical quadrupole Jacobian must be 3D; "
                            f"got shape {J_quad.shape}"
                        )

                    if J_eta.ndim != 2:
                        raise ValueError(
                            "Dispersion quadrupole Jacobian must be 2D; "
                            f"got shape {J_eta.shape}"
                        )

                    if J_quad.shape[0] != J_eta.shape[0]:
                        raise ValueError(
                            "Number of fitted quadrupole parameters differs "
                            "between ORM and dispersion Jacobians:\n"
                            f"J_quad.shape = {J_quad.shape}\n"
                            f"J_eta.shape  = {J_eta.shape}"
                        )

                    if J_quad.shape[1] != J_eta.shape[1]:
                        raise ValueError(
                            "Number of BPM rows differs between ORM and "
                            "dispersion Jacobians:\n"
                            f"J_quad.shape = {J_quad.shape}\n"
                            f"J_eta.shape  = {J_eta.shape}"
                        )


                    # ----------------------------------------------------
                    # Append dispersion as LAST response-matrix column
                    #
                    # Before:
                    #
                    #   J_quad:
                    #   (P, nBPM_total, nCOR_total)
                    #
                    # J_eta:
                    #   (P, nBPM_total)
                    #
                    # After:
                    #
                    #   (P, nBPM_total, nCOR_total + 1)
                    #
                    # exactly matching response_matrix(...,
                    # includeDispersion=True)
                    # ----------------------------------------------------

                    hybrid_assembly_started = time.perf_counter()
                    if J_quad.shape[2] == nHorCOR + nVerCOR + 1:
                        J_quad[:, :, -1] = J_eta
                    else:
                        J_quad = np.concatenate(
                            (J_quad, J_eta[:, :, np.newaxis]), axis=2
                        )
                    if analytical_timing_callback is not None:
                        analytical_timing_callback({
                            "hybrid_assembly_seconds": (
                                time.perf_counter() - hybrid_assembly_started
                            ),
                            "hybrid_output_bytes": int(J_quad.nbytes),
                        })


                    # ----------------------------------------------------
                    # The analytical ORM itself has no finite-difference
                    # delta.
                    #
                    # However, the hybrid analytical+dispersion Jacobian
                    # does use finite differences for dispersion.
                    #
                    # Return those steps so the caller can inspect them.
                    # ----------------------------------------------------

                    delta = delta_eta


                    # ----------------------------------------------------
                    # Final shape check
                    # ----------------------------------------------------

                    expected_shape = (
                        len(quads_ind),
                        nHBPM + nVBPM,
                        nHorCOR + nVerCOR + 1,
                    )

                    if J_quad.shape != expected_shape:
                        raise ValueError(
                            "Unexpected hybrid analytical quadrupole "
                            "Jacobian shape.\n"
                            f"Got      : {J_quad.shape}\n"
                            f"Expected : {expected_shape}"
                        )


                    print(
                        "[Analytical Jacobian] Added numerical "
                        "dispersion derivative"
                    )

                    print(
                        "[Analytical Jacobian] Final hybrid shape:",
                        J_quad.shape,
                    )


            # ============================================================
            # UNKNOWN CALCULATOR
            # ============================================================

            else:

                raise ValueError(
                    f"Unknown quad_jacobian_calculator="
                    f"{quad_jacobian_calculator!r}. "
                    "Choose 'Numerical' or 'Analytical'."
                )
            quad_elapsed = time.perf_counter() - t
            print(f"Normal quad Jacobian: {quad_elapsed:.1f} s")

        # Save each freshly computed, iteration-specific Jacobian. Never
        # overwrite a user-supplied file that was loaded for iteration 1.
        if save_jacobians and quad_elapsed is not None:
            save_started = time.perf_counter()
            with h5py.File(J_path, "w") as f:
                f.create_dataset("J_quads", data=J_quad)
                f.create_dataset("C_model", data=jacobian_reference_model)
                if isinstance(dkick, (list, tuple)):
                    f.create_dataset("correctors_kick_h", data=np.asarray(dkick[0]))
                    f.create_dataset("correctors_kick_v", data=np.asarray(dkick[1]))
                else:
                    f.create_dataset("correctors_dkick", data=np.asarray(dkick))
                f.attrs.update({
                "iteration": iteration,
                "jacobian_calculator": method,
                "orm_calculator": (
                    "Tracking" if str(orm_calculator_used).strip().lower() == "numerical"
                    else (orm_calculator_used or "Analytical derivative")
                ),
                "orm_calculator_backend": orm_calculator_used or "Analytical derivative",
                "nHBPM": nHBPM,
                "nVBPM": nVBPM,
                "nHorCOR": nHorCOR,
                "nVerCOR": nVerCOR,
                "includeDispersion": includeDispersion,
                "HCMCoupling": json.dumps(np.asarray(HCMCoupling).tolist()),
                "VCMCoupling": json.dumps(np.asarray(VCMCoupling).tolist()),
                "date": time.ctime(),
                "computation_seconds": quad_elapsed,

                # analytical Jacobian settings
                "analytical_thick_quadrupole": analytical_thick_quadrupole,
                "analytical_thick_steerers": analytical_thick_steerers,
                "analytical_verbose": analytical_verbose,
                "analytical_use_mp": analytical_use_mp,
                "analytical_formula_use_mp": normal_formula_mp,
                "analytical_formula_worker_count": (
                    available_worker_count(requested=analytical_formula_workers, task_count=len(quads_ind))
                    if normal_formula_mp else 1
                ),
                "analytical_dispersion_use_mp": normal_dispersion_mp,
                "analytical_dispersion_worker_count": (
                    available_worker_count(requested=analytical_dispersion_workers, task_count=len(quads_ind))
                    if normal_dispersion_mp else 1
                ),
                "analytical_dispersion_worker": analytical_dispersion_worker,
                "analytical_dispersion_difference": analytical_dispersion_difference,
                "analytical_formula_seconds": float(latest_timing(normal_timing_events, "derivative_seconds", 0.0)),
                "analytical_dispersion_seconds": float(latest_timing(normal_timing_events, "dispersion_derivative_seconds", 0.0)),
                "analytical_optics_seconds": float(latest_timing(normal_timing_events, "optics_preparation_seconds", 0.0)),
                "analytical_assembly_seconds": float(latest_timing(normal_timing_events, "assembly_and_calibration_seconds", 0.0)),
                "analytical_dispersion_reference_backend": analytical_dispersion_calculator,
                "analytical_dispersion_reference_seconds": float(latest_timing(normal_timing_events, "dispersion_reference_seconds", 0.0)),
                "analytical_dispersion_reference_reused": bool(latest_timing(normal_timing_events, "dispersion_reference_reused", False)),
                "analytical_result_bytes": int(J_quad.nbytes),
                "analytical_dispersion_worker_payload_bytes": int(latest_timing(normal_timing_events, "dispersion_worker_payload_bytes", 0)),
                "analytical_worker_count": (
                    available_worker_count(task_count=len(quads_ind))
                    if analytical_use_mp else 1
                ),
                "analytical_implementation": (
                    analytical_implementation if method == "analytical" else "not_applicable"
                ),
                "analytical_dispersion_calculator": (
                    analytical_dispersion_calculator
                    if method == "analytical" and includeDispersion
                    else "not_applicable"
                ),
            })
                if delta is not None:
                    f.create_dataset("finite_difference_steps", data=np.asarray(delta))
                normal_adaptive = next((
                    event.get("adaptive_step_evaluation_counts", [])
                    for event in reversed(normal_dispersion_diagnostics)
                    if "adaptive_step_evaluation_counts" in event
                ), [])
                f.attrs["adaptive_step_evaluation_counts"] = json.dumps(normal_adaptive)

            print(f"[Jacobian] Saved normal-quadrupole Jacobian to {J_path}")
            if method == "analytical":
                emit_normal_timing({
                    "hdf5_save_seconds": time.perf_counter() - save_started,
                    "hdf5_path": str(J_path),
                    "hdf5_bytes": int(J_path.stat().st_size),
                })

    # --- SKEW QUADS ---
    J_skew, delta_skew = None, None

    if include_skew:
        skew_elapsed = None
        user_provided = skew_jacobian_file is not None

        skew_dir = output_dir / "jacobians" / "skew"

        # Only create the output directory when a newly calculated
        # skew Jacobian will actually be saved.
        if save_jacobians and not user_provided:
            skew_dir.mkdir(parents=True, exist_ok=True)

        J_path_skew = (
            Path(skew_jacobian_file)
            if user_provided
            else skew_dir / (
                f"J_skew_{skew_jacobian_calculator.lower()}_"
                f"iter{iteration}_"
                f"{len(skew_ind)}params_"
                f"{dkick[0][0]}urad_"
                f"{fixed_parameters.rfstep}Hz.h5"
            )
        )


        # --- logic ---
        if J_path_skew.exists() and not force_recompute and user_provided and iteration == 1:
            print(f"[Jacobian] Loading user-specified skew-quadrupole Jacobian from {J_path_skew}")
            with h5py.File(J_path_skew, "r") as f:
                J_skew = np.array(f["J_skew"])
                delta_skew = None
        else:
            if J_path_skew.exists() and force_recompute:
                print(f"[Jacobian] File exists, but recomputing as requested (force_recompute=True).")
            elif J_path_skew.exists() and not user_provided:
                print(
                    f"[Jacobian] Ignoring existing auto file; computing new skew-quadrupole Jacobian (iteration {iteration}).")
            else:
                print(f"[Jacobian] Computing skew-quadrupole Jacobian (iteration {iteration})...")
            t = time.perf_counter()
            skew_method = str(skew_jacobian_calculator).strip().lower()
            if skew_method == "numerical":
                J_skew, delta_skew = calculate_quads_jacobian(
                    ring, C_model, dkick, CMords, bpm_indexes, skew_ind, delta_skew_, C,
                    skew_individuals, HCMCoupling, VCMCoupling, rf_step,
                    block="skew_quads", CAVords=CAVords,
                    auto_correct_delta=auto_correct_delta,
                    fit_cfg=fit_cfg, includeDispersion=includeDispersion, output_dir=output_dir,
                    log_filename="skew_jacobian_logs.txt",
                    orm_calculator=response_matrix_calculator,
                    Frequency=Frequency,
                    cancel_callback=cancel_callback,
                    iteration=iteration,
                    progress_callback=analytical_progress_callback, HarmNumber=HarmNumber,
                    fixedpathlength=fixedpathlength,
                )
            elif skew_method == "analytical":
                C_model_orm = C_model[:, :-1] if includeDispersion else C_model
                J_skew, delta_skew = calculate_skew_jacobian_analytical(
                    ring=ring,
                    C_model=C_model_orm,
                    dkick=dkick,
                    used_cor_ind=CMords,
                    bpm_indexes=bpm_indexes,
                    skew_ind=skew_ind,
                    C=C,
                    fit_cfg=fit_cfg,
                    analytical_thick_skew=analytical_thick_skew,
                    analytical_thick_steerers=analytical_skew_thick_steerers,
                    analytical_verbose=analytical_skew_verbose,
                    analytical_use_mp=skew_formula_mp,
                    analytical_workers=skew_analytical_formula_workers,
                    skew_analytical_implementation=skew_analytical_implementation,
                    cancel_callback=cancel_callback,
                    progress_callback=analytical_progress_callback,
                    timing_callback=emit_skew_timing,
                    reserve_dispersion_column=includeDispersion,
                )
                if includeDispersion:
                    dispersion_started = time.perf_counter()
                    _trace_calculator(
                        calculator_trace_callback,
                        "skew_analytical_dispersion_derivative",
                        skew_analytical_dispersion_calculator,
                    )
                    if skew_analytical_dispersion_calculator == response_matrix_calculator:
                        skew_dispersion_reference_model = C_model
                        skew_dispersion_reference_seconds = 0.0
                        skew_dispersion_reference_reused = True
                    else:
                        reference_started = time.perf_counter()
                        _trace_calculator(
                            calculator_trace_callback,
                            "skew_analytical_dispersion_nominal_orm",
                            skew_analytical_dispersion_calculator,
                        )
                        reference_cfg = RMConfig(
                            dkick=dkick, bpm_ords=bpm_indexes, cm_ords=CMords,
                            cav_ords=CAVords, HCMCoupling=HCMCoupling,
                            VCMCoupling=VCMCoupling, includeDispersion=True,
                            rfStep=rf_step,
                            calculator=skew_analytical_dispersion_calculator,
                            Frequency=Frequency, HarmNumber=HarmNumber, fixedpathlength=fixedpathlength,
                        )
                        skew_dispersion_reference_model = C @ response_matrix(
                            ring, config=reference_cfg
                        )
                        skew_dispersion_reference_seconds = time.perf_counter() - reference_started
                        skew_dispersion_reference_reused = False
                    # Reuse the same central-difference and automatic-step
                    # selection as the numerical skew Jacobian, but retain
                    # only the RF-response derivative that is needed here.
                    J_eta, delta_skew = calculate_quads_dispersion_jacobian(
                        ring=ring, C_model=skew_dispersion_reference_model, dkick=dkick,
                        used_cor_ind=CMords, bpm_indexes=bpm_indexes,
                        quads_ind=skew_ind, dk=delta_skew_, C=C,
                        individuals=skew_individuals,
                        HCMCoupling=HCMCoupling, VCMCoupling=VCMCoupling,
                        rf_step=rf_step, CAVords=CAVords,
                        auto_correct_delta=auto_correct_delta, fit_cfg=fit_cfg,
                        orm_calculator=skew_analytical_dispersion_calculator,
                        cancel_callback=cancel_callback,
                        use_mp=skew_dispersion_mp,
                        workers=skew_analytical_dispersion_workers,
                        progress_callback=analytical_progress_callback,
                        block="skew_quads",
                        mp_worker_mode=skew_analytical_dispersion_worker,
                        diagnostics_callback=lambda event: emit_dispersion_diagnostics(
                            skew_dispersion_diagnostics,
                            emit_skew_timing, event,
                        ),
                        difference=skew_analytical_dispersion_difference, Frequency=Frequency, HarmNumber=HarmNumber,
                        fixedpathlength=fixedpathlength,
                    )
                    dispersion_assembly_started = time.perf_counter()
                    if J_skew.shape[2] == nHorCOR + nVerCOR + 1:
                        J_skew[:, :, -1] = J_eta
                    else:
                        J_skew = np.concatenate(
                            (J_skew, J_eta[:, :, np.newaxis]), axis=2
                        )
                    emit_skew_timing({
                            "skew_analytical_implementation": skew_analytical_implementation,
                            "numerical_dispersion_seconds": time.perf_counter() - dispersion_started,
                            "dispersion_assembly_seconds": time.perf_counter() - dispersion_assembly_started,
                            "skew_analytical_dispersion_calculator": skew_analytical_dispersion_calculator,
                            "skew_analytical_dispersion_worker": skew_analytical_dispersion_worker,
                            "skew_analytical_dispersion_difference": skew_analytical_dispersion_difference,
                            "dispersion_reference_seconds": skew_dispersion_reference_seconds,
                            "dispersion_reference_reused": skew_dispersion_reference_reused,
                    })
                    del J_eta
                    print("[Analytical skew Jacobian] Added numerical dispersion derivative")
            else:
                raise ValueError(
                    f"Unknown skew_jacobian_calculator={skew_jacobian_calculator!r}. "
                    "Choose 'Numerical' or 'Analytical'."
                )
            skew_elapsed = time.perf_counter() - t
            print(f"Skew quad Jacobian: {skew_elapsed:.1f} s")

            if save_jacobians:
                skew_save_started = time.perf_counter()
                with h5py.File(J_path_skew, "w") as f:
                    f.create_dataset("J_skew", data=J_skew)
                    f.create_dataset("C_model", data=C_model)
                    if delta_skew is not None:
                        f.create_dataset(
                            "finite_difference_steps", data=np.asarray(delta_skew)
                        )

                    if isinstance(dkick, (list, tuple)):
                        f.create_dataset(
                            "correctors_kick_h",
                            data=np.asarray(dkick[0])
                        )
                        f.create_dataset(
                            "correctors_kick_v",
                            data=np.asarray(dkick[1])
                        )
                    else:
                        f.create_dataset(
                            "correctors_dkick",
                            data=np.asarray(dkick)
                        )

                    f.attrs["iteration"] = iteration
                    f.attrs["nHBPM"] = nHBPM
                    f.attrs["nVBPM"] = nVBPM
                    f.attrs["nHorCOR"] = nHorCOR
                    f.attrs["nVerCOR"] = nVerCOR
                    f.attrs["includeDispersion"] = includeDispersion
                    f.attrs["calculator"] = str(skew_jacobian_calculator)
                    f.attrs["analytical_thick_skew"] = analytical_thick_skew
                    f.attrs["analytical_thick_steerers"] = analytical_skew_thick_steerers
                    f.attrs["analytical_use_mp"] = analytical_skew_use_mp
                    f.attrs["skew_analytical_formula_use_mp"] = skew_formula_mp
                    f.attrs["skew_analytical_formula_worker_count"] = (
                        available_worker_count(requested=skew_analytical_formula_workers, task_count=len(skew_ind))
                        if skew_formula_mp else 1
                    )
                    f.attrs["skew_analytical_dispersion_use_mp"] = skew_dispersion_mp
                    f.attrs["skew_analytical_dispersion_worker_count"] = (
                        available_worker_count(requested=skew_analytical_dispersion_workers, task_count=len(skew_ind))
                        if skew_dispersion_mp else 1
                    )
                    f.attrs["skew_analytical_implementation"] = (
                        skew_analytical_implementation
                        if skew_method == "analytical" else "not_applicable"
                    )
                    f.attrs["skew_analytical_dispersion_calculator"] = (
                        skew_analytical_dispersion_calculator
                        if skew_method == "analytical" and includeDispersion else "not_applicable"
                    )
                    f.attrs["skew_analytical_dispersion_worker"] = (
                        skew_analytical_dispersion_worker
                        if skew_method == "analytical" and includeDispersion else "not_applicable"
                    )
                    f.attrs["skew_analytical_dispersion_difference"] = skew_analytical_dispersion_difference
                    f.attrs["skew_analytical_formula_seconds"] = float(latest_timing(skew_timing_events, "derivative_seconds", 0.0))
                    f.attrs["skew_analytical_dispersion_seconds"] = float(latest_timing(skew_timing_events, "numerical_dispersion_seconds", 0.0))
                    f.attrs["skew_analytical_optics_seconds"] = float(latest_timing(skew_timing_events, "optics_preparation_seconds", 0.0))
                    f.attrs["skew_analytical_assembly_seconds"] = float(latest_timing(skew_timing_events, "assembly_and_calibration_seconds", 0.0))
                    f.attrs["skew_analytical_dispersion_reference_backend"] = skew_analytical_dispersion_calculator
                    f.attrs["skew_analytical_dispersion_reference_seconds"] = float(latest_timing(skew_timing_events, "dispersion_reference_seconds", 0.0))
                    f.attrs["skew_analytical_dispersion_reference_reused"] = bool(latest_timing(skew_timing_events, "dispersion_reference_reused", False))
                    f.attrs["skew_analytical_result_bytes"] = int(J_skew.nbytes)
                    f.attrs["skew_analytical_dispersion_worker_payload_bytes"] = int(latest_timing(skew_timing_events, "dispersion_worker_payload_bytes", 0))
                    f.attrs["HCMCoupling"] = json.dumps(
                        np.asarray(HCMCoupling).tolist()
                    )
                    f.attrs["VCMCoupling"] = json.dumps(
                        np.asarray(VCMCoupling).tolist()
                    )
                    f.attrs["date"] = time.ctime()
                    f.attrs["computation_seconds"] = skew_elapsed
                    skew_adaptive = next((
                        event.get("adaptive_step_evaluation_counts", [])
                        for event in reversed(skew_dispersion_diagnostics)
                        if "adaptive_step_evaluation_counts" in event
                    ), [])
                    f.attrs["adaptive_step_evaluation_counts"] = json.dumps(skew_adaptive)
                if skew_method == "analytical":
                    emit_skew_timing({
                        "skew_analytical_implementation": skew_analytical_implementation,
                        "hdf5_save_seconds": time.perf_counter() - skew_save_started,
                        "hdf5_path": str(J_path_skew),
                        "hdf5_bytes": int(J_path_skew.stat().st_size),
                    })

                print(
                    f"[Jacobian] Saved skew-quadrupole Jacobian to {J_path_skew}"
                )

    # --- QUAD TILT ---
    J_quad_tilt, delta_quads_tilt = None, None

    if include_quads_tilt:
        user_provided = quads_tilt_jacobian_file is not None

        tilt_dir = output_dir / "jacobians" / "tilt"

        # Only create the directory when a newly calculated
        # tilt Jacobian will actually be saved.
        if save_jacobians and not user_provided:
            tilt_dir.mkdir(parents=True, exist_ok=True)

        J_path_tilt = (
            Path(quads_tilt_jacobian_file)
            if user_provided
            else tilt_dir / (
                f"J_tilt_iter{iteration}_"
                f"{dkick[0][0]}urad_"
                f"{fixed_parameters.rfstep}Hz.h5"
            )
        )

        # --- logic ---
        if J_path_tilt.exists() and not force_recompute and user_provided and iteration == 1:
            print(f"[Jacobian] Loading user-specified quadrupole-tilt Jacobian from {J_path_tilt}")
            with h5py.File(J_path_tilt, "r") as f:
                J_quad_tilt = np.array(f["J_quads_tilt"])
                delta_quads_tilt = None
        else:
            if J_path_tilt.exists() and force_recompute:
                print(f"[Jacobian] File exists, but recomputing as requested (force_recompute=True).")
            elif J_path_tilt.exists() and not user_provided:
                print(
                    f"[Jacobian] Ignoring existing auto file; computing new quadrupole-tilt Jacobian (iteration {iteration}).")
            else:
                print(f"[Jacobian] Computing quadrupole-tilt Jacobian (iteration {iteration})...")
            t = time.perf_counter()
            J_quad_tilt, delta_quads_tilt = calculate_quads_tilt_jacobian(
                ring, C_model, dkick, CMords, bpm_indexes, quads_tilt_ind, delta_q_tilt, C, tilt_individuals,
                HCMCoupling, VCMCoupling, rf_step, auto_correct_delta=auto_correct_delta,
                includeDispersion=includeDispersion, output_dir=output_dir,
                log_filename="tilt_quad_jacobian_logs.txt", quads_tilt_fit=quads_tilt_fit,
                fit_cfg=fit_cfg, cancel_callback=cancel_callback,
                Frequency=Frequency, HarmNumber=HarmNumber, CAVords=CAVords,
                fixedpathlength=fixedpathlength, orm_calculator=response_matrix_calculator,
            )
            print(f"Quad tilt Jacobian: {time.perf_counter()-t:.1f} s")

        # --- Save the computed Jacobian ---
        if save_jacobians:
            with h5py.File(J_path_tilt, "w") as f:
                f.create_dataset(
                    "J_quads_tilt",
                    data=J_quad_tilt
                )
                f.create_dataset(
                    "C_model",
                    data=C_model
                )

                if isinstance(dkick, (list, tuple)):
                    f.create_dataset(
                        "correctors_kick_h",
                        data=np.asarray(dkick[0])
                    )
                    f.create_dataset(
                        "correctors_kick_v",
                        data=np.asarray(dkick[1])
                    )
                else:
                    f.create_dataset(
                        "correctors_dkick",
                        data=np.asarray(dkick)
                    )

                f.attrs["iteration"] = iteration
                f.attrs["nHBPM"] = nHBPM
                f.attrs["nVBPM"] = nVBPM
                f.attrs["nHorCOR"] = nHorCOR
                f.attrs["nVerCOR"] = nVerCOR
                f.attrs["includeDispersion"] = includeDispersion
                f.attrs["HCMCoupling"] = json.dumps(
                    np.asarray(HCMCoupling).tolist()
                )
                f.attrs["VCMCoupling"] = json.dumps(
                    np.asarray(VCMCoupling).tolist()
                )
                f.attrs["date"] = time.ctime()

            print(
                f"[Jacobian] Saved quadrupole-tilt Jacobian to {J_path_tilt}"
            )

    J_bpm_gain = calculate_bpm_gain_jacobian(
        C_inv @ C_model, nHBPM, nVBPM, nHorCOR, nVerCOR, includeDispersion, include_bpm_coupling
    ) if include_bpm_gain == True else None

    if include_bpm_gain == False and include_bpm_coupling == True:
        J_bpm_gain = calculate_bpm_coupling_jacobian(
            C_inv @ C_model, nHBPM, nVBPM, includeDispersion
        )

    J_cor_gain = calculate_corrector_kick_jacobian(
        C_model, dkick, nHorCOR, nVerCOR, includeDispersion
    ) if include_cor_kick == True else None

    J_cor_coupling = calculate_corrector_coupling_jacobian(ring,
                                                           bpm_indexes,
                                                           CMords, C_model, dkick, nHBPM, nVBPM, nHorCOR, nVerCOR,
                                                           includeDispersion, C, HCMCoupling, VCMCoupling, rf_step,
                                                           delta_coupling, Frequency=Frequency,
                                                           HarmNumber=HarmNumber, CAVords=CAVords,
                                                           fixedpathlength=fixedpathlength, orm_calculator=response_matrix_calculator,
                                                           ) if include_cor_coupling == True else None

    J_delta_RF_frequency = calculate_delta_RF_frequency_jacobian(C_model, nHBPM, nVBPM, nHorCOR, nVerCOR, rf_step
                                                                 ) if include_delta_RF_frequency == True else None

    J_HCMEnergyShift = calculate_HCMEnergyShift_jacobian(ring, C_model, nHBPM, nVBPM, nHorCOR, nVerCOR, rf_step,
                                                         measured_eta_x, measured_eta_y, Frequency,
                                                         energy_shift_dispersion=energy_shift_dispersion
                                                         ) if include_HCMEnergyShift == True else None

    J_VCMEnergyShift = calculate_VCMEnergyShift_jacobian(ring, C_model, nHBPM, nVBPM, nHorCOR, nVerCOR, rf_step,
                                                         measured_eta_x, measured_eta_y, Frequency,
                                                         energy_shift_dispersion=energy_shift_dispersion
                                                         ) if include_VCMEnergyShift == True else None

    return full_jacobian_(J_quad=J_quad, J_quad_tilt=J_quad_tilt, J_skew=J_skew, J_bpm=J_bpm_gain, J_cor=J_cor_gain,
                          J_cor_coupling=J_cor_coupling, J_delta_RF_frequency=J_delta_RF_frequency,
                          J_HCMEnergyShift=J_HCMEnergyShift,
                          J_VCMEnergyShift=J_VCMEnergyShift), delta, delta_skew, delta_quads_tilt


def full_jacobian_(
        J_quad=None,
        J_quad_tilt=None,
        J_skew=None,
        J_bpm=None,
        J_cor=None,
        J_cor_coupling=None,
        J_delta_RF_frequency=None,
        J_HCMEnergyShift=None,
        J_VCMEnergyShift=None,
        *,
        order=None,  # e.g. ("J_bpm","J_cor","J_cor_coupling", ... )
        allow_2d=True,  # auto-upgrade 2D (R,C) -> (1,R,C)
        strict=True  # if True, raise when (R,C) mismatch
):
    """
    Vertically concatenate Jacobian components (param-first layout).
    Each component should be shaped (P, R, C). If allow_2d=True, a (R, C)
    will be upgraded to (1, R, C).

    Parameters
    ----------
    order : tuple/list of str, optional
        Names of components in the exact order to append. Valid names:
        "J_bpm","J_cor","J_cor_coupling","J_HCMEnergyShift","J_VCMEnergyShift",
        "J_delta_RF_frequency","J_quad","J_skew","J_quad_tilt".
        If None, a sensible default order is used.

    Returns
    -------
    ndarray
        Concatenated array with shape (P_total, R, C). If no components are
        provided, returns an empty (0,0,0) array.
    """

    # Map string keys to the passed arrays
    pool = {
        "J_bpm": J_bpm,
        "J_cor": J_cor,
        "J_cor_coupling": J_cor_coupling,
        "J_HCMEnergyShift": J_HCMEnergyShift,
        "J_VCMEnergyShift": J_VCMEnergyShift,
        "J_delta_RF_frequency": J_delta_RF_frequency,
        "J_quad": J_quad,
        "J_skew": J_skew,
        "J_quad_tilt": J_quad_tilt,
    }

    # Default order
    if order is None:
        order = (
            "J_bpm",
            "J_cor",
            "J_cor_coupling",
            "J_HCMEnergyShift",
            "J_VCMEnergyShift",
            "J_delta_RF_frequency",
            "J_quad",
            "J_skew",
            "J_quad_tilt",
        )

    mats = []
    for key in order:
        if key not in pool:
            raise KeyError(f"Unknown Jacobian key in order: '{key}'")
        arr = pool[key]
        if arr is None:
            continue

        arr = np.asarray(arr)
        if arr.ndim == 2 and allow_2d:
            arr = arr[None, ...]
        elif arr.ndim != 3:
            raise ValueError(f"{key} must be 2D or 3D, got shape {arr.shape}")

        mats.append((key, arr))

    if not mats:
        return np.empty((0, 0, 0), dtype=float)

    _, first = mats[0]
    _, R, C = first.shape
    for key, arr in mats[1:]:
        if arr.shape[1] != R or arr.shape[2] != C:
            msg = (f"Incompatible shapes: '{mats[0][0]}' has (R,C)=({R},{C}) "
                   f"but '{key}' has (R,C)=({arr.shape[1]},{arr.shape[2]})")
            if strict:
                raise ValueError(msg)
            else:
                raise ValueError(msg)

    # Concatenate along parameter axis (P)
    return np.concatenate([arr for _, arr in mats], axis=0)


def calculate_quads_jacobian(
        ring, C_model, dkick, used_cor_ind, bpm_indexes, quads_ind, dk, C,
        individuals, HCMCoupling, VCMCoupling, rf_step, block, CAVords=None,
        auto_correct_delta=True,
        fit_cfg=None, output_dir="output",
        log_filename="quad_jacobian_logs.txt", processes=None, includeDispersion=False,
        orm_calculator="Linear", Frequency=None, cancel_callback=None, iteration=None,
        progress_callback=None, HarmNumber=None, fixedpathlength=False,
):
    Frequency, HarmNumber = _resolve_rf_parameters(Frequency, HarmNumber)

    from pathlib import Path

    output_dir = Path(output_dir)
    # Shared matrices (read-only). Some sandboxed/macOS environments deny
    # POSIX shared-memory creation. In that case the spawn initializer receives
    # the exact same arrays by pickle; only transport changes, never numerics.
    shm_C = shm_Cm = None
    try:
        shm_C = shared_memory.SharedMemory(create=True, size=C.nbytes)
        C_sh = np.ndarray(C.shape, dtype=C.dtype, buffer=shm_C.buf)
        C_sh[:] = C
        shm_Cm = shared_memory.SharedMemory(create=True, size=C_model.nbytes)
        Cmodel_sh = np.ndarray(C_model.shape, dtype=C_model.dtype, buffer=shm_Cm.buf)
        Cmodel_sh[:] = C_model
        worker_initializer = _init_shared
        worker_initargs = (
            shm_C.name, C.shape, C.dtype.str,
            shm_Cm.name, C_model.shape, C_model.dtype.str,
        )
    except PermissionError:
        for shm in (shm_C, shm_Cm):
            if shm is not None:
                try:
                    shm.close(); shm.unlink()
                except Exception:
                    pass
        shm_C = shm_Cm = None
        worker_initializer = _init_direct
        worker_initargs = (np.asarray(C), np.asarray(C_model))
        print("[Numerical Jacobian] POSIX shared memory unavailable; using direct worker-array transport.")

    all_logs = []
    ctx = mp.get_context("spawn")

    try:
        quad_args = []
        fit_cfg_dict = fit_cfg.__dict__.copy()
        fit_cfg_dict.pop("init", None)  # Initializers have already run in the parent.
        for quad_index in quads_ind:
            quad_args.append((
                quad_index, ring, dkick, used_cor_ind, bpm_indexes, dk,
                individuals, HCMCoupling, VCMCoupling, rf_step,
                auto_correct_delta,
                block, fit_cfg_dict, includeDispersion, orm_calculator,
                CAVords, iteration, Frequency, HarmNumber, fixedpathlength,
            ))

        worker_count = available_worker_count(
            requested=processes,
            task_count=len(quad_args),
        )
        print(
            f"[Numerical Jacobian] background worker processes: {worker_count} "
            f"for {len(quad_args)} parameters"
        )
        # Always calculate numerical lattice perturbations outside the GUI
        # process, even when the desktop safety limit is one worker.  Running
        # the one-worker case directly in the QThread can monopolize Python's
        # GIL during AT calls and prevent Qt from painting or delivering the
        # progress signals.  Individual async jobs also provide a reliable
        # progress checkpoint after every fitted parameter.
        with ctx.Pool(
                processes=worker_count,
                initializer=worker_initializer,
                initargs=worker_initargs,
                maxtasksperchild=64,
        ) as pool:
            pending_jobs = [
                pool.apply_async(generating_quads_response_matrices, args=args)
                for args in quad_args
            ]
            results = []
            for position, pending in enumerate(pending_jobs, 1):
                results.append(_wait_for_pool_result(
                    pending, pool, cancel_callback,
                    "numerical quadrupole Jacobian calculation",
                ))
                if progress_callback is not None:
                    progress_callback(block, position, len(pending_jobs))

        if results:
            J_blocks, deltas, logs_lists = zip(*results)
            for _logs in logs_lists:
                if _logs:
                    all_logs.extend(_logs)
            J_blocks = [np.asarray(blk) for blk in J_blocks]
            J_quad = np.stack(J_blocks, axis=0)  # (P, rows, cols)
            _require_finite_evaluation(
                J_quad,
                evaluation="assembled_numerical_jacobian",
                calculator=orm_calculator,
                iteration=iteration,
                block=block,
            )
            delta_vec = np.concatenate([np.atleast_1d(d) for d in deltas])
        else:
            J_quad = np.empty((0, C.shape[0], C.shape[1]))
            delta_vec = np.empty((0,))

        if all_logs:
            try:
                log_dir = output_dir / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)

                log_path = log_dir / log_filename

                with open(log_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(all_logs) + "\n")

                print(f"[calculate_quads_jacobian] Logs saved to '{log_path.resolve()}'")

            except Exception as e:
                print(f"[calculate_quads_jacobian] Could not write logs: {e}")

        return J_quad, delta_vec

    finally:
        for shm in (shm_C, shm_Cm):
            if shm is None:
                continue
            try:
                shm.close(); shm.unlink()
            except Exception:
                pass

def calculate_quads_dispersion_jacobian(
    ring,
    C_model,
    dkick,
    used_cor_ind,
    bpm_indexes,
    quads_ind,
    dk,
    C,
    individuals,
    HCMCoupling,
    VCMCoupling,
    rf_step,
    CAVords=None,
    auto_correct_delta=True,
    fit_cfg=None,
    orm_calculator="Linear",
    cancel_callback=None,
    use_mp=False,
    workers=None,
    progress_callback=None,
    block="quads",
    mp_worker_mode="legacy_full_orm",
    difference="central",
    worker_transport="per_task",
    worker_chunksize=1,
    reuse_adaptive_plus_rf=False,
    report=True,
    diagnostics_callback=None, Frequency=None, HarmNumber=None, fixedpathlength=False,
):
    """
    Calculate only the dispersion-column derivative with respect
    to normal-quadrupole fit parameters.

    This function is intended to complement the analytical ORM
    quadrupole Jacobian:

        analytical:
            d(ORM) / dK

        this function:
            d(eta) / dK

    The final hybrid Jacobian is therefore

        J = [ d(ORM)/dK | d(eta)/dK ]

    Dispersion is obtained through the existing response_matrix()
    implementation with includeDispersion=True.

    The quadrupole derivative is evaluated with a CENTRAL finite
    difference:

        d(eta)/dK =
            [eta(K + dK) - eta(K - dK)] / (2*dK)

    For family fitting, all physical quadrupoles belonging to the
    family are changed simultaneously by the same dK.

    Parameters
    ----------
    ring
        AT lattice.

    C_model : ndarray
        Nominal full response matrix INCLUDING the dispersion
        column. Expected shape:

            (nBPM_total, nCOR_total + 1)

    dkick
        Corrector kick values used by response_matrix().

    used_cor_ind
        [horizontal_corrector_indices, vertical_corrector_indices]

    bpm_indexes
        BPM lattice indices.

    quads_ind
        Fitted quadrupole parameters.

        individuals=True:
            [q1, q2, q3, ...]

        individuals=False:
            [[QF family], [QD family], ...]

    dk
        Quadrupole finite-difference step. If None, the same
        automatic step-selection strategy used by the numerical
        quadrupole Jacobian is applied.

    C : ndarray
        BPM calibration/coupling matrix.

    individuals : bool
        True for individual quadrupoles, False for families.

    HCMCoupling, VCMCoupling
        Corrector coupling arrays.

    rf_step
        RF-frequency step used by the dispersion calculation.

    auto_correct_delta : bool
        Automatically adapt dK using the ORM change.

    fit_cfg
        FitInitConfig defining the quadrupole attribute.

    Returns
    -------
    J_eta : ndarray
        Shape:

            (n_parameters, nBPM_total)

        Each row contains d(eta)/dK for one quadrupole fit
        parameter.

    delta_vec : ndarray
        Final numerical dK used for each fit parameter.
    """

    Frequency, HarmNumber = _resolve_rf_parameters(Frequency, HarmNumber)

    mp_worker_mode = _normalize_skew_dispersion_worker(mp_worker_mode)
    difference = _normalize_dispersion_difference(difference)
    if difference == "forward" and use_mp and mp_worker_mode != "rf_only":
        raise ValueError("Forward analytical dispersion requires mp_worker_mode='rf_only'")
    if use_mp and mp_worker_mode == "rf_only":
        result = _calculate_dispersion_jacobian_rf_only_mp(
            ring=ring, C_model=C_model, dkick=dkick,
            used_cor_ind=used_cor_ind, bpm_indexes=bpm_indexes,
            quads_ind=quads_ind, dk=dk, C=C, individuals=individuals,
            HCMCoupling=HCMCoupling, VCMCoupling=VCMCoupling,
            rf_step=rf_step, CAVords=CAVords,
            auto_correct_delta=auto_correct_delta, fit_cfg=fit_cfg,
            orm_calculator=orm_calculator, cancel_callback=cancel_callback,
            block=block, workers=workers, difference=difference,
            worker_transport=worker_transport,
            worker_chunksize=worker_chunksize,
            reuse_adaptive_plus_rf=reuse_adaptive_plus_rf, Frequency=Frequency, HarmNumber=HarmNumber,
            fixedpathlength=fixedpathlength,
        )
        if diagnostics_callback is not None:
            worker_diagnostics = getattr(
                _calculate_dispersion_jacobian_rf_only_mp,
                "last_diagnostics", {},
            )
            diagnostics_callback({
                "dispersion_worker_type": "rf_only",
                "dispersion_worker_count": available_worker_count(requested=workers, task_count=len(quads_ind)),
                "dispersion_worker_payload_bytes": int(result[0].nbytes + result[1].nbytes),
                "selected_finite_difference_steps": result[1].tolist(),
                "adaptive_step_evaluation_counts": worker_diagnostics.get(
                    "adaptive_step_evaluation_counts", []
                ),
                "adaptive_step_selection_seconds": worker_diagnostics.get("adaptive_step_selection_seconds", []),
                "final_plus_rf_seconds": worker_diagnostics.get("final_plus_rf_seconds", []),
                "final_minus_rf_seconds": worker_diagnostics.get("final_minus_rf_seconds", []),
                "worker_task_seconds": worker_diagnostics.get("worker_task_seconds", []),
                "task_preparation_seconds": worker_diagnostics.get("task_preparation_seconds", 0.0),
                "worker_startup_submission_seconds": worker_diagnostics.get("worker_startup_submission_seconds", 0.0),
                "worker_wait_and_result_transfer_seconds": worker_diagnostics.get("worker_wait_and_result_transfer_seconds", 0.0),
                "parent_aggregation_seconds": worker_diagnostics.get("parent_aggregation_seconds", 0.0),
                "rf_only_mp_total_seconds": worker_diagnostics.get("rf_only_mp_total_seconds", 0.0),
                "dispersion_difference": difference,
                "dispersion_worker_transport": worker_transport,
                "dispersion_worker_chunksize": worker_diagnostics.get("worker_chunksize", worker_chunksize),
            })
        if progress_callback is not None:
            progress_callback("dispersion", len(quads_ind), len(quads_ind))
        return result

    if use_mp:
        full_jacobian, delta_vec = calculate_quads_jacobian(
            ring=ring, C_model=C_model, dkick=dkick,
            used_cor_ind=used_cor_ind, bpm_indexes=bpm_indexes,
            quads_ind=quads_ind, dk=dk, C=C, individuals=individuals,
            HCMCoupling=HCMCoupling, VCMCoupling=VCMCoupling,
            rf_step=rf_step, block=block, CAVords=CAVords,
            auto_correct_delta=auto_correct_delta, fit_cfg=fit_cfg,
            output_dir="output",
            log_filename="quad_dispersion_jacobian_logs.txt",
            includeDispersion=True, orm_calculator=orm_calculator,
            Frequency=Frequency,
            cancel_callback=cancel_callback, processes=workers, HarmNumber=HarmNumber,
            fixedpathlength=fixedpathlength,
        )
        if diagnostics_callback is not None:
            retained = full_jacobian[:, :, -1]
            diagnostics_callback({
                "dispersion_worker_type": "legacy_full_orm",
                "dispersion_worker_count": available_worker_count(requested=workers, task_count=len(quads_ind)),
                "dispersion_worker_payload_bytes": int(full_jacobian.nbytes + delta_vec.nbytes),
                "dispersion_retained_bytes": int(retained.nbytes + delta_vec.nbytes),
                "selected_finite_difference_steps": delta_vec.tolist(),
            })
        if progress_callback is not None:
            progress_callback("dispersion", len(quads_ind), len(quads_ind))
        return full_jacobian[:, :, -1], delta_vec

    # ============================================================
    # 0. Basic checks
    # ============================================================

    if fit_cfg is None:
        fit_cfg = FitInitConfig()

    bpm_indexes = np.asarray(
        bpm_indexes,
        dtype=int,
    )

    hcor = np.asarray(
        used_cor_ind[0],
        dtype=int,
    )

    vcor = np.asarray(
        used_cor_ind[1],
        dtype=int,
    )

    n_bpm_total = C.shape[0]

    n_cor_total = (
        len(hcor)
        +
        len(vcor)
    )

    expected_shape = (
        n_bpm_total,
        n_cor_total + 1,
    )

    if C_model.shape != expected_shape:
        raise ValueError(
            "calculate_quads_dispersion_jacobian expects "
            "C_model to contain the dispersion column.\n"
            f"Got C_model.shape = {C_model.shape}\n"
            f"Expected          = {expected_shape}"
        )

    # ============================================================
    # 1. Resolve quadrupole fitted attribute
    #
    # Same mechanism used by generating_quads_response_matrices()
    # ============================================================

    attr_name, attr_idx = _resolve_attr_for_block_read(block, fit_cfg)

    # ============================================================
    # 2. Response-matrix configuration
    #
    # IMPORTANT:
    # includeDispersion=True because we need the final column.
    # ============================================================

    cfg = RMConfig(
        dkick=dkick,
        bpm_ords=bpm_indexes,
        cm_ords=used_cor_ind,
        cav_ords=CAVords,
        HCMCoupling=HCMCoupling,
        VCMCoupling=VCMCoupling,
        includeDispersion=True,
        rfStep=rf_step,
        calculator=orm_calculator, Frequency=Frequency, HarmNumber=HarmNumber,
        fixedpathlength=fixedpathlength,
    )

    # ============================================================
    # 3. Storage
    # ============================================================

    J_eta = np.zeros(
        (
            len(quads_ind),
            n_bpm_total,
        ),
        dtype=float,
    )

    delta_used = []
    adaptive_attempt_counts = []
    adaptive_seconds = []
    plus_rf_seconds = []
    minus_rf_seconds = []
    worker_task_started = time.perf_counter()

    # Same step-selection targets as the existing numerical
    # quadrupole Jacobian.
    RMSGoal = 1e-6
    RMSTol = 10.0

    # ============================================================
    # 4. Loop over fitted quadrupole parameters
    # ============================================================

    for p, quad_parameter in enumerate(quads_ind):
        _raise_if_cancelled(cancel_callback)

        # --------------------------------------------------------
        # Build physical quadrupole group
        # --------------------------------------------------------

        group = (
            [int(quad_parameter)]
            if np.isscalar(quad_parameter)
            else [
                int(q)
                for q in quad_parameter
            ]
        )

        # --------------------------------------------------------
        # Nominal strengths of physical magnets
        # --------------------------------------------------------

        k0_each = np.asarray(
            [
                _get_attr_scalar(
                    ring[q],
                    attr_name,
                    attr_idx,
                )
                for q in group
            ],
            dtype=float,
        )

        # ========================================================
        # 5. Individual versus family parameter
        # ========================================================

        if individuals:

            # Normally group contains one physical quadrupole.
            correction_indices = group

            nominal_values = (
                k0_each.copy()
            )

            if dk is None:

                delta_local = (
                    1e-3
                    *
                    nominal_values
                )

                delta_local[
                    delta_local == 0.0
                ] = 1e-3

            else:

                dk_array = np.atleast_1d(
                    dk
                ).astype(float)

                # If dk was supplied as one scalar, use it.
                # If a vector was supplied, use parameter p.
                if dk_array.size == 1:

                    delta_local = np.full(
                        len(group),
                        float(dk_array[0]),
                        dtype=float,
                    )

                elif dk_array.size == len(quads_ind):

                    delta_local = np.full(
                        len(group),
                        float(dk_array[p]),
                        dtype=float,
                    )

                else:

                    raise ValueError(
                        "Unexpected dk shape for individual "
                        "dispersion Jacobian: "
                        f"{dk_array.shape}"
                    )

        else:

            # ----------------------------------------------------
            # FAMILY PARAMETER
            #
            # One fitted value changes all physical magnets in
            # the family simultaneously.
            # ----------------------------------------------------

            correction_indices = [
                group
            ]

            # Family fitting assumes one common nominal strength.
            if not np.allclose(
                k0_each,
                k0_each[0],
                rtol=1e-10,
                atol=1e-14,
            ):
                raise ValueError(
                    f"Family {group} contains different "
                    f"nominal strengths:\n{k0_each}"
                )

            nominal_values = np.asarray(
                [
                    k0_each[0]
                ],
                dtype=float,
            )

            if dk is None:

                delta_value = (
                    1e-3
                    *
                    nominal_values[0]
                )

                if delta_value == 0.0:
                    delta_value = 1e-3

            else:

                dk_array = np.atleast_1d(
                    dk
                ).astype(float)

                if dk_array.size == 1:

                    delta_value = float(
                        dk_array[0]
                    )

                elif dk_array.size == len(quads_ind):

                    delta_value = float(
                        dk_array[p]
                    )

                else:

                    raise ValueError(
                        "Unexpected dk shape for family "
                        "dispersion Jacobian: "
                        f"{dk_array.shape}"
                    )

            delta_local = np.asarray(
                [
                    delta_value
                ],
                dtype=float,
            )

        # ========================================================
        # Everything below temporarily modifies the lattice.
        #
        # Always restore it, even if something fails.
        # ========================================================

        try:

            # ====================================================
            # 6. Select dK
            #
            # Match the numerical quadrupole Jacobian:
            #
            # step selection is based ONLY on the ORM columns,
            # not on dispersion.
            # ====================================================

            adaptive_step_attempt = 0
            last_rms_delta = None
            adaptive_started = time.perf_counter()
            while True:
                adaptive_step_attempt += 1
                if adaptive_step_attempt > MAX_ADAPTIVE_STEP_ITERATIONS:
                    raise RuntimeError(
                        "Adaptive finite-difference step selection did not "
                        f"converge after {MAX_ADAPTIVE_STEP_ITERATIONS} iterations: "
                        f"calculator={orm_calculator}, block={block}, group={group}, "
                        f"step={float(delta_local[0]):.12e}, "
                        f"RMSDelta={last_rms_delta!r}, target_range="
                        f"[{RMSGoal / RMSTol:.12e}, "
                        f"{RMSGoal * RMSTol / 3.0:.12e}]"
                    )

                plus_test_values = (
                    nominal_values
                    +
                    delta_local
                )

                set_correction(
                    ring,
                    plus_test_values,
                    correction_indices,
                    individuals=individuals,
                    block=block,
                    config=fit_cfg,
                )

                C_plus_step_test = response_matrix(
                    ring,
                    config=cfg,
                )

                # Apply BPM calibration/coupling exactly as in the
                # numerical quadrupole Jacobian.
                C_plus_step_test = (
                    C
                    @
                    C_plus_step_test
                )

                # Restore immediately after test evaluation.
                set_correction(
                    ring,
                    nominal_values,
                    correction_indices,
                    individuals=individuals,
                    block=block,
                    config=fit_cfg,
                )

                # ------------------------------------------------
                # IMPORTANT:
                #
                # Exclude the final dispersion column from the
                # automatic dK selection.
                #
                # This reproduces the existing numerical worker.
                # ------------------------------------------------

                orm_difference = (
                    C_plus_step_test[:, :-1]
                    -
                    C_model[:, :-1]
                ).ravel(
                    order="F"
                )

                RMSDelta = float(
                    np.sqrt(
                        np.sum(
                            orm_difference**2
                        )
                        /
                        max(
                            1,
                            orm_difference.size,
                        )
                    )
                )
                last_rms_delta = RMSDelta

                if (
                    not np.isfinite(RMSDelta)
                    or
                    RMSDelta == 0.0
                ):
                    raise ValueError(
                        "Invalid RMS change while selecting dK "
                        f"for quadrupole group {group}: "
                        f"{RMSDelta}"
                    )

                # ------------------------------------------------
                # Fixed user-specified step
                # ------------------------------------------------

                if not auto_correct_delta:
                    break

                # ------------------------------------------------
                # dK too small
                # ------------------------------------------------

                if RMSDelta < RMSGoal / RMSTol:

                    delta_local *= (
                        RMSGoal
                        /
                        RMSDelta
                    )

                # ------------------------------------------------
                # dK too large
                # ------------------------------------------------

                elif (
                    RMSDelta
                    >
                    RMSGoal * RMSTol / 3.0
                ):

                    delta_local *= (
                        RMSGoal
                        /
                        RMSDelta
                    )

                # ------------------------------------------------
                # dK accepted
                # ------------------------------------------------

                else:
                    break
            adaptive_seconds.append(time.perf_counter() - adaptive_started)

            # ====================================================
            # 7. Final scalar finite-difference step
            # ====================================================

            step = float(
                delta_local[0]
            )

            if step == 0.0:
                raise ValueError(
                    f"Zero quadrupole step for group {group}"
                )

            # ====================================================
            # 8. Positive perturbation
            #
            # eta_plus = eta(K + dK)
            # ====================================================

            plus_values = (
                nominal_values
                +
                delta_local
            )

            set_correction(
                ring,
                plus_values,
                correction_indices,
                individuals=individuals,
                block=block,
                config=fit_cfg,
            )

            if reuse_adaptive_plus_rf:
                eta_plus = C_plus_step_test[:, -1].copy()
                plus_rf_seconds.append(0.0)
            else:
                plus_rf_started = time.perf_counter()
                eta_plus = C @ calculate_rf_response(
                    ring,
                    bpm_indexes,
                    CAVords,
                    rf_step,
                    calculator=orm_calculator,
                    bidirectional=cfg.bidirectional,
                    frequency=cfg.Frequency,
                    harm_number=cfg.HarmNumber,
                    rf_attr=cfg.RFAttr,
                )
                plus_rf_seconds.append(time.perf_counter() - plus_rf_started)

            # ====================================================
            # 9. Restore nominal before negative perturbation
            # ====================================================

            set_correction(
                ring,
                nominal_values,
                correction_indices,
                individuals=individuals,
                block=block,
                config=fit_cfg,
            )

            # ====================================================
            # 10. Negative perturbation
            #
            # eta_minus = eta(K - dK)
            # ====================================================

            if difference == "central":
                minus_values = nominal_values - delta_local
                set_correction(
                    ring, minus_values, correction_indices,
                    individuals=individuals, block=block, config=fit_cfg,
                )
                minus_rf_started = time.perf_counter()
                eta_minus = C @ calculate_rf_response(
                    ring, bpm_indexes, CAVords, rf_step,
                    calculator=orm_calculator,
                    bidirectional=cfg.bidirectional,
                    frequency=cfg.Frequency,
                    harm_number=cfg.HarmNumber,
                    rf_attr=cfg.RFAttr,
                )
                minus_rf_seconds.append(time.perf_counter() - minus_rf_started)
                numerator = eta_plus - eta_minus
                denominator = 2.0 * step
            else:
                minus_rf_seconds.append(0.0)
                numerator = eta_plus - C_model[:, -1]
                denominator = step

            # ====================================================
            # 11. CENTRAL FINITE DIFFERENCE
            #
            #        eta(K+dK) - eta(K-dK)
            # dη/dK = ----------------------
            #                 2 dK
            # ====================================================

            J_eta[p, :] = numerator / denominator

            delta_used.append(
                step
            )
            adaptive_attempt_counts.append(adaptive_step_attempt)
            if progress_callback is not None:
                stride = max(1, len(quads_ind) // 20)
                if (p + 1) % stride == 0 or p + 1 == len(quads_ind):
                    progress_callback("dispersion", p + 1, len(quads_ind))

        finally:

            # ====================================================
            # 12. Always restore nominal lattice
            # ====================================================

            set_correction(
                ring,
                nominal_values,
                correction_indices,
                individuals=individuals,
                block=block,
                config=fit_cfg,
            )

    # ============================================================
    # 13. Final checks
    # ============================================================

    delta_vec = np.asarray(
        delta_used,
        dtype=float,
    )
    if diagnostics_callback is not None:
        diagnostics_callback({
            "dispersion_worker_type": "serial_rf_only",
            "dispersion_worker_count": 1,
            "adaptive_step_evaluation_counts": adaptive_attempt_counts,
            "selected_finite_difference_steps": delta_vec.tolist(),
            "dispersion_worker_payload_bytes": int(J_eta.nbytes + delta_vec.nbytes),
            "adaptive_step_selection_seconds": adaptive_seconds,
            "final_plus_rf_seconds": plus_rf_seconds,
            "final_minus_rf_seconds": minus_rf_seconds,
            "worker_task_seconds": time.perf_counter() - worker_task_started,
            "dispersion_difference": difference,
            "reused_adaptive_plus_rf": bool(reuse_adaptive_plus_rf),
        })

    if report:
        print(
            "[Dispersion Jacobian] "
            f"{len(quads_ind)} parameters"
        )
        print("[Dispersion Jacobian] shape:", J_eta.shape)
        print("[Dispersion Jacobian] dK:", delta_vec)

    return (
        J_eta,
        delta_vec,
    )


def _dispersion_parameter_step(dk, parameter, parameter_count):
    if dk is None:
        return None
    values = np.atleast_1d(dk).astype(float)
    if values.size == 1:
        return float(values[0])
    if values.size == parameter_count:
        return float(values[parameter])
    raise ValueError(
        f"Unexpected dk shape for dispersion Jacobian: {values.shape}; "
        f"expected scalar or {parameter_count} values"
    )


def _dispersion_rf_only_worker(
        quad_parameter, parameter_step, ring, dkick, used_cor_ind,
        bpm_indexes, individuals, HCMCoupling, VCMCoupling, rf_step,
        CAVords, auto_correct_delta, fit_cfg, orm_calculator, block,
        difference="central", return_diagnostics=False,
        reuse_adaptive_plus_rf=False, Frequency=None, HarmNumber=None, fixedpathlength=False):
    diagnostics = []
    values, steps = calculate_quads_dispersion_jacobian(
        ring=ring, C_model=G_CMODEL, dkick=dkick,
        used_cor_ind=used_cor_ind, bpm_indexes=bpm_indexes,
        quads_ind=[quad_parameter], dk=parameter_step, C=G_C,
        individuals=individuals, HCMCoupling=HCMCoupling,
        VCMCoupling=VCMCoupling, rf_step=rf_step, CAVords=CAVords,
        auto_correct_delta=auto_correct_delta, fit_cfg=fit_cfg,
        orm_calculator=orm_calculator, use_mp=False, block=block,
        report=False, diagnostics_callback=diagnostics.append,
        difference=difference,
        reuse_adaptive_plus_rf=reuse_adaptive_plus_rf, Frequency=Frequency, HarmNumber=HarmNumber,
        fixedpathlength=fixedpathlength,
    )
    attempts = next((event.get("adaptive_step_evaluation_counts", [None])[0]
                     for event in diagnostics
                     if event.get("adaptive_step_evaluation_counts")), None)
    detail = next((event for event in reversed(diagnostics)
                   if "worker_task_seconds" in event), {})
    result = (values[0], float(steps[0]))
    return result + (detail,) if return_diagnostics else result


G_DISPERSION_WORKER_STATE = None


def _init_dispersion_worker_direct(C, C_model, state):
    global G_DISPERSION_WORKER_STATE
    _init_direct(C, C_model)
    G_DISPERSION_WORKER_STATE = state


def _init_dispersion_worker_shared(
        shm_name_C, shape_C, dtype_C, shm_name_Cm, shape_Cm, dtype_Cm,
        state):
    global G_DISPERSION_WORKER_STATE
    _init_shared(
        shm_name_C, shape_C, dtype_C,
        shm_name_Cm, shape_Cm, dtype_Cm,
    )
    G_DISPERSION_WORKER_STATE = state


def _dispersion_rf_only_stateful_worker(
        quad_parameter, parameter_step, difference, reuse_adaptive_plus_rf):
    state = G_DISPERSION_WORKER_STATE
    if state is None:
        raise RuntimeError("RF-only dispersion worker state was not initialized")
    return _dispersion_rf_only_worker(
        quad_parameter, parameter_step,
        state["ring"], state["dkick"], state["used_cor_ind"],
        state["bpm_indexes"], state["individuals"],
        state["HCMCoupling"], state["VCMCoupling"], state["rf_step"],
        state["CAVords"], state["auto_correct_delta"], state["fit_cfg"],
        state["orm_calculator"], state["block"], difference, True,
        reuse_adaptive_plus_rf, state["Frequency"], state["HarmNumber"],
        state["fixedpathlength"],
    )


def _calculate_dispersion_jacobian_rf_only_mp(
        *, ring, C_model, dkick, used_cor_ind, bpm_indexes, quads_ind,
        dk, C, individuals, HCMCoupling, VCMCoupling, rf_step, CAVords,
        auto_correct_delta, fit_cfg, orm_calculator, cancel_callback, block,
        workers=None, difference="central", worker_transport="per_task",
        worker_chunksize=1, reuse_adaptive_plus_rf=False, Frequency=None, HarmNumber=None,
        fixedpathlength=False):
    total_started = time.perf_counter()
    shm_C = shm_Cm = None
    try:
        try:
            shm_C = shared_memory.SharedMemory(create=True, size=C.nbytes)
            np.ndarray(C.shape, dtype=C.dtype, buffer=shm_C.buf)[:] = C
            shm_Cm = shared_memory.SharedMemory(create=True, size=C_model.nbytes)
            np.ndarray(C_model.shape, dtype=C_model.dtype, buffer=shm_Cm.buf)[:] = C_model
            initializer = _init_shared
            initargs = (
                shm_C.name, C.shape, C.dtype.str,
                shm_Cm.name, C_model.shape, C_model.dtype.str,
            )
        except PermissionError:
            for shm in (shm_C, shm_Cm):
                if shm is not None:
                    try:
                        shm.close(); shm.unlink()
                    except Exception:
                        pass
            shm_C = shm_Cm = None
            initializer = _init_direct
            initargs = (np.asarray(C), np.asarray(C_model))

        task_preparation_started = time.perf_counter()
        worker_transport = str(worker_transport).strip().lower()
        if worker_transport not in {"per_task", "initializer"}:
            raise ValueError("worker_transport must be 'per_task' or 'initializer'")
        worker_chunksize = int(worker_chunksize)
        if worker_chunksize < 1:
            raise ValueError("worker_chunksize must be positive")
        tasks = [(
            parameter,
            _dispersion_parameter_step(dk, position, len(quads_ind)),
            ring, dkick, used_cor_ind, bpm_indexes, individuals,
            HCMCoupling, VCMCoupling, rf_step, CAVords,
            auto_correct_delta, fit_cfg, orm_calculator, block, difference, True,
            reuse_adaptive_plus_rf, Frequency, HarmNumber, fixedpathlength,
        ) for position, parameter in enumerate(quads_ind)]
        worker_function = _dispersion_rf_only_worker
        if worker_transport == "initializer":
            state = {
                "ring": ring, "dkick": dkick,
                "used_cor_ind": used_cor_ind, "bpm_indexes": bpm_indexes,
                "individuals": individuals, "HCMCoupling": HCMCoupling,
                "VCMCoupling": VCMCoupling, "rf_step": rf_step,
                "CAVords": CAVords, "auto_correct_delta": auto_correct_delta,
                "fit_cfg": fit_cfg, "orm_calculator": orm_calculator,
                "block": block, "Frequency": Frequency, "HarmNumber": HarmNumber,
                "fixedpathlength": fixedpathlength,
            }
            if initializer is _init_shared:
                initializer = _init_dispersion_worker_shared
            else:
                initializer = _init_dispersion_worker_direct
            initargs = initargs + (state,)
            tasks = [(
                parameter,
                _dispersion_parameter_step(dk, position, len(quads_ind)),
                difference,
                reuse_adaptive_plus_rf,
            ) for position, parameter in enumerate(quads_ind)]
            worker_function = _dispersion_rf_only_stateful_worker
        task_preparation_seconds = time.perf_counter() - task_preparation_started
        worker_count = available_worker_count(
            requested=workers, task_count=len(tasks)
        )
        print(
            f"[Dispersion Jacobian RF-only] multiprocessing workers: "
            f"{worker_count} for {len(tasks)} parameters"
        )
        ctx = mp.get_context("spawn")
        startup_started = time.perf_counter()
        with ctx.Pool(
                processes=worker_count, initializer=initializer,
                initargs=initargs, maxtasksperchild=64) as pool:
            pending = pool.starmap_async(
                worker_function, tasks, chunksize=worker_chunksize
            )
            startup_submission_seconds = time.perf_counter() - startup_started
            wait_started = time.perf_counter()
            results = _wait_for_pool_result(
                pending, pool, cancel_callback,
                "RF-column-only dispersion Jacobian calculation",
            )
            wait_result_seconds = time.perf_counter() - wait_started
        if not results:
            return np.empty((0, C.shape[0])), np.empty((0,))
        columns, steps, details = zip(*results)
        aggregation_started = time.perf_counter()
        output = np.stack(columns, axis=0)
        _require_finite_evaluation(
            output, evaluation="assembled_rf_only_dispersion_jacobian",
            calculator=orm_calculator, block=block,
        )
        parent_aggregation_seconds = time.perf_counter() - aggregation_started
        _calculate_dispersion_jacobian_rf_only_mp.last_diagnostics = {
            "adaptive_step_evaluation_counts": [d.get("adaptive_step_evaluation_counts", [None])[0] for d in details],
            "adaptive_step_selection_seconds": [d.get("adaptive_step_selection_seconds", [0.0])[0] for d in details],
            "final_plus_rf_seconds": [d.get("final_plus_rf_seconds", [0.0])[0] for d in details],
            "final_minus_rf_seconds": [d.get("final_minus_rf_seconds", [0.0])[0] for d in details],
            "worker_task_seconds": [d.get("worker_task_seconds", 0.0) for d in details],
            "selected_finite_difference_steps": list(steps),
            "task_preparation_seconds": task_preparation_seconds,
            "worker_startup_submission_seconds": startup_submission_seconds,
            "worker_wait_and_result_transfer_seconds": wait_result_seconds,
            "parent_aggregation_seconds": parent_aggregation_seconds,
            "rf_only_mp_total_seconds": time.perf_counter() - total_started,
            "worker_transport": worker_transport,
            "worker_chunksize": worker_chunksize,
            "reused_adaptive_plus_rf": bool(reuse_adaptive_plus_rf),
        }
        return output, np.asarray(steps, dtype=float)
    finally:
        for shm in (shm_C, shm_Cm):
            if shm is not None:
                try:
                    shm.close(); shm.unlink()
                except Exception:
                    pass


def calculate_quads_jacobian_analytical(
    ring,
    C_model,
    dkick,
    used_cor_ind,
    bpm_indexes,
    quads_ind,
    C,
    includeDispersion=False,
    analytical_thick_quadrupole=True,
    analytical_thick_steerers=False,
    analytical_verbose=False,
    analytical_use_mp=False,
    analytical_workers=None,
    analytical_implementation="vectorized",
    cancel_callback=None,
    progress_callback=None,
    timing_callback=None,
    reserve_dispersion_column=False,
):
    """
    # Analytical ORM derivative formulas based on:
    #
    # A. Franchi and Z. Marti,
    # "Analytic formulas for the rapid evaluation of the orbit response
    # matrix and chromatic functions from lattice parameters in circular
    # accelerators", arXiv:1711.06589.
    #
    # Integrated into pyLOCO by Ahmed Eldeeb,
    # DESY Summer Student, August 2026.

    Analytical normal-quadrupole ORM Jacobian.

    The analytical formulas return derivatives with respect to
    integrated quadrupole strength KL.

    Output
    ------
    J_quad : ndarray
        Shape (n_parameters, n_bpm_total, n_orm_columns)

    delta : None
        No finite-difference step is required.
    """

    # ----------------------------------------------------------
    # Current limitation
    # ----------------------------------------------------------

    if includeDispersion:
        raise NotImplementedError(
            "Analytical normal-quadrupole Jacobian currently "
            "supports includeDispersion=False only. "
            "The derivative of the dispersion column with "
            "respect to KL has not yet been implemented."
        )

    bpm_indexes = np.asarray(bpm_indexes, dtype=int)

    hcor = np.asarray(used_cor_ind[0], dtype=int)
    vcor = np.asarray(used_cor_ind[1], dtype=int)

    nHBPM = len(bpm_indexes)
    nVBPM = len(bpm_indexes)

    nHorCOR = len(hcor)
    nVerCOR = len(vcor)

    n_rows = nHBPM + nVBPM
    n_cols = nHorCOR + nVerCOR

    # ----------------------------------------------------------
    # Check C_model
    # ----------------------------------------------------------

    if C_model.shape != (n_rows, n_cols):
        raise ValueError(
            "Unexpected C_model shape for analytical Jacobian: "
            f"{C_model.shape}; expected {(n_rows, n_cols)}."
        )

    # ----------------------------------------------------------
    # Corrector kicks
    # ----------------------------------------------------------

    kick_h = np.asarray(dkick[0], dtype=float).reshape(-1)
    kick_v = np.asarray(dkick[1], dtype=float).reshape(-1)

    if kick_h.size != nHorCOR:
        raise ValueError(
            f"Horizontal dkick length {kick_h.size} "
            f"!= number of H correctors {nHorCOR}"
        )

    if kick_v.size != nVerCOR:
        raise ValueError(
            f"Vertical dkick length {kick_v.size} "
            f"!= number of V correctors {nVerCOR}"
        )

    # ----------------------------------------------------------
    # Build fit parameter groups
    # ----------------------------------------------------------

    groups = []

    for q in quads_ind:

        if np.isscalar(q):
            groups.append([int(q)])

        else:
            groups.append([int(i) for i in q])

    # ----------------------------------------------------------
    # Collect all physical quadrupoles needed by analytical code
    # ----------------------------------------------------------

    physical_quads = sorted({
        q
        for group in groups
        for q in group
    })

    print(
        "[Analytical Jacobian] "
        f"{len(groups)} fit parameters, "
        f"{len(physical_quads)} physical quadrupoles"
    )

    optics_started = time.perf_counter()
    _, _, opt_all_location = ring.linopt6(range(len(ring)))
    optics_seconds = time.perf_counter() - optics_started

    # ----------------------------------------------------------
    # Analytical derivatives
    #
    # IMPORTANT:
    # H and V corrector lists may be different.
    # Therefore calculate them separately.
    # ----------------------------------------------------------

    horizontal_started = time.perf_counter()
    dMH, _ = analytic_orm_variation_with_normal_quadrupole(
        ring,
        ind_bpms=bpm_indexes,
        ind_cors=hcor,
        ind_quads=physical_quads,
        thick_quadrupole=analytical_thick_quadrupole,
        thick_steerers=analytical_thick_steerers,
        verbose=analytical_verbose,
        opt_all_location=opt_all_location,
        use_mp=analytical_use_mp,
        workers=analytical_workers,
        implementation=analytical_implementation,
        cancel_callback=cancel_callback,
        progress_callback=(
            (lambda done, total: progress_callback("skew horizontal", done, total))
            if progress_callback is not None else None
        ),
        timing_callback=(
            (lambda data: timing_callback({"plane": "horizontal", **data}))
            if timing_callback is not None else None
        ),
    )
    horizontal_seconds = time.perf_counter() - horizontal_started

    vertical_started = time.perf_counter()
    _, dMV = analytic_orm_variation_with_normal_quadrupole(
        ring,
        ind_bpms=bpm_indexes,
        ind_cors=vcor,
        ind_quads=physical_quads,
        thick_quadrupole=analytical_thick_quadrupole,
        thick_steerers=analytical_thick_steerers,
        verbose=analytical_verbose,
        opt_all_location=opt_all_location,
        use_mp=analytical_use_mp,
        workers=analytical_workers,
        implementation=analytical_implementation,
        cancel_callback=cancel_callback,
        progress_callback=(
            (lambda done, total: progress_callback("skew vertical", done, total))
            if progress_callback is not None else None
        ),
        timing_callback=(
            (lambda data: timing_callback({"plane": "vertical", **data}))
            if timing_callback is not None else None
        ),
    )
    vertical_seconds = time.perf_counter() - vertical_started

    # physical quad index -> analytical-array index
    q_to_pos = {
        q: i
        for i, q in enumerate(physical_quads)
    }

    # ----------------------------------------------------------
    # Allocate pyLOCO Jacobian
    # ----------------------------------------------------------

    assembly_started = time.perf_counter()
    J_quad = np.zeros(
        (
            len(groups),
            n_rows,
            n_cols + int(bool(reserve_dispersion_column)),
        ),
        dtype=float,
    )

    # ----------------------------------------------------------
    # Construct each fit-parameter derivative
    # ----------------------------------------------------------

    for p, group in enumerate(groups):

        # One family parameter changes all magnets in that family.
        #
        # Therefore:
        #
        # dR/dK_family =
        #     sum_m dR/dK_m
        #
        # The analytical formula is dR/d(KL), so conversion to
        # pyLOCO's fitted K parameter requires multiplication by L.
        #
        # dR/dK = L * dR/d(KL)

        for q in group:

            aq = q_to_pos[q]

            Lq = float(ring[q].Length)

            # --------------------------------------------------
            # XX block
            #
            # Sign follows the numerical-vs-analytical
            # validation already performed.
            # --------------------------------------------------

            J_quad[
                p,
                :nHBPM,
                :nHorCOR,
            ] += (
                -dMH[:, :, aq]
                * Lq
                * kick_h[np.newaxis, :]
            )

            # --------------------------------------------------
            # YY block
            # --------------------------------------------------

            J_quad[
                p,
                nHBPM:,
                nHorCOR:nHorCOR + nVerCOR,
            ] += (
                dMV[:, :, aq]
                * Lq
                * kick_v[np.newaxis, :]
            )

    # ----------------------------------------------------------
    # Apply BPM calibration/coupling matrix
    # ----------------------------------------------------------

    diagonal = np.diag(C)
    nonzero_rows, nonzero_cols = np.nonzero(C)
    if np.all(nonzero_rows == nonzero_cols):
        J_quad *= diagonal[np.newaxis, :, np.newaxis]
    else:
        for p in range(J_quad.shape[0]):
            J_quad[p] = C @ J_quad[p]
    assembly_seconds = time.perf_counter() - assembly_started

    print(
        "[Analytical Jacobian] shape:",
        J_quad.shape,
    )
    if analytical_verbose:
        print(f"[Analytical Jacobian] shared optics preparation: {optics_seconds:.3f} s")
    if timing_callback is not None:
        timing_callback({
            "analytical_implementation": analytical_implementation,
            "optics_preparation_seconds": optics_seconds,
            "horizontal_derivative_seconds": horizontal_seconds,
            "vertical_derivative_seconds": vertical_seconds,
            "derivative_seconds": horizontal_seconds + vertical_seconds,
            "assembly_and_calibration_seconds": assembly_seconds,
            "analytical_output_bytes": int(J_quad.nbytes),
            "multiprocessing": bool(analytical_use_mp),
            "formula_worker_count": (
                available_worker_count(requested=analytical_workers, task_count=len(physical_quads))
                if analytical_use_mp else 1
            ),
            "thick_quadrupole": bool(analytical_thick_quadrupole),
            "thick_steerers": bool(analytical_thick_steerers),
        })

    return J_quad, None


def calculate_skew_jacobian_analytical(
    ring,
    C_model,
    dkick,
    used_cor_ind,
    bpm_indexes,
    skew_ind,
    C,
    fit_cfg=None,
    analytical_thick_skew=True,
    analytical_thick_steerers=False,
    analytical_verbose=False,
    analytical_use_mp=False,
    analytical_workers=None,
    skew_analytical_implementation="vectorized",
    cancel_callback=None,
    progress_callback=None,
    timing_callback=None,
    reserve_dispersion_column=False,
):
    """Return the analytical skew ORM Jacobian in pyLOCO layout.

    ``analytic_orm_variation_with_skew_quadrupole`` differentiates with
    respect to integrated skew strength ``Ks*L``.  pyLOCO's skew fit parameter
    is the element coefficient ``PolynomA[1]`` (``Ks``), so each physical
    magnet contribution is multiplied by its length.  A family parameter is
    the simultaneous change of all its physical magnets and is consequently
    the sum of those converted contributions.

    The complete output layout is retained explicitly::

                         H correctors    V correctors
        horizontal BPM       XX              XY
        vertical BPM         YX              YY

    The first-order formula supplies XY and YX.  XX and YY remain allocated
    as zero blocks; applying the BPM calibration/coupling matrix may mix these
    physical blocks in the final calibrated response.
    """
    bpm_indexes = np.asarray(bpm_indexes, dtype=int)
    hcor = np.asarray(used_cor_ind[0], dtype=int)
    vcor = np.asarray(used_cor_ind[1], dtype=int)
    n_bpm = len(bpm_indexes)
    n_hcor = len(hcor)
    n_vcor = len(vcor)
    expected_shape = (2 * n_bpm, n_hcor + n_vcor)
    if C_model.shape != expected_shape:
        raise ValueError(
            f"Unexpected C_model shape for analytical skew Jacobian: "
            f"{C_model.shape}; expected {expected_shape}."
        )

    attr_name, attr_idx = _resolve_attr_for_block_read("skew_quads", fit_cfg)
    if attr_name != "PolynomA" or attr_idx != 1:
        raise ValueError(
            "Analytical skew Jacobian supports a fitted PolynomA[1] "
            f"coefficient; got {attr_name}[{attr_idx}]."
        )

    kick_h = np.asarray(dkick[0], dtype=float).reshape(-1)
    kick_v = np.asarray(dkick[1], dtype=float).reshape(-1)
    if kick_h.size != n_hcor or kick_v.size != n_vcor:
        raise ValueError("Corrector kick arrays do not match the selected correctors")

    groups = [
        [int(item)] if np.isscalar(item) else [int(q) for q in item]
        for item in skew_ind
    ]
    physical_skews = sorted({q for group in groups for q in group})
    skew_to_pos = {q: pos for pos, q in enumerate(physical_skews)}

    optics_started = time.perf_counter()
    _, _, opt_all_location = ring.linopt6(range(len(ring)))
    optics_seconds = time.perf_counter() - optics_started

    # The formula accepts a common corrector list.  Evaluate the horizontal
    # and vertical selections separately because pyLOCO permits them to differ.
    horizontal_started = time.perf_counter()
    d_yx, _ = analytic_orm_variation_with_skew_quadrupole(
        ring, ind_bpms=bpm_indexes, ind_cors=hcor,
        ind_skews=physical_skews, verbose=analytical_verbose,
        thick_skew=analytical_thick_skew,
        thick_steerer=analytical_thick_steerers,
        use_mp=analytical_use_mp,
        workers=analytical_workers,
        cancel_callback=cancel_callback,
        opt_all_location=opt_all_location,
        implementation=skew_analytical_implementation,
        progress_callback=(
            (lambda done, total: progress_callback("horizontal", done, total))
            if progress_callback is not None else None
        ),
        timing_callback=(
            (lambda data: timing_callback({"plane": "horizontal", **data}))
            if timing_callback is not None else None
        ),
    )
    horizontal_seconds = time.perf_counter() - horizontal_started
    vertical_started = time.perf_counter()
    _, d_xy = analytic_orm_variation_with_skew_quadrupole(
        ring, ind_bpms=bpm_indexes, ind_cors=vcor,
        ind_skews=physical_skews, verbose=analytical_verbose,
        thick_skew=analytical_thick_skew,
        thick_steerer=analytical_thick_steerers,
        use_mp=analytical_use_mp,
        workers=analytical_workers,
        cancel_callback=cancel_callback,
        opt_all_location=opt_all_location,
        implementation=skew_analytical_implementation,
        progress_callback=(
            (lambda done, total: progress_callback("vertical", done, total))
            if progress_callback is not None else None
        ),
        timing_callback=(
            (lambda data: timing_callback({"plane": "vertical", **data}))
            if timing_callback is not None else None
        ),
    )
    vertical_seconds = time.perf_counter() - vertical_started

    assembly_started = time.perf_counter()
    jacobian = np.zeros(
        (len(groups), expected_shape[0], expected_shape[1] + int(reserve_dispersion_column)),
        dtype=float,
    )
    for parameter, group in enumerate(groups):
        for skew in group:
            formula_index = skew_to_pos[skew]
            length = float(ring[skew].Length)
            # pyLOCO's horizontal-corrector response convention is opposite
            # to MH2V's convention; keep this adapter sign outside the
            # analytical skew-response equations.
            jacobian[parameter, n_bpm:, :n_hcor] += (
                -d_yx[:, :, formula_index] * length * kick_h[np.newaxis, :]
            )
            jacobian[parameter, :n_bpm, n_hcor:n_hcor + n_vcor] += (
                d_xy[:, :, formula_index] * length * kick_v[np.newaxis, :]
            )

    diagonal = np.diag(C)
    nonzero_rows, nonzero_cols = np.nonzero(C)
    if np.all(nonzero_rows == nonzero_cols):
        jacobian *= diagonal[np.newaxis, :, np.newaxis]
    else:
        for parameter in range(jacobian.shape[0]):
            jacobian[parameter] = C @ jacobian[parameter]
    assembly_seconds = time.perf_counter() - assembly_started

    print(
        "[Analytical skew Jacobian] "
        f"{len(groups)} fit parameters, {len(physical_skews)} physical magnets, "
        f"shape={jacobian.shape}"
    )
    if timing_callback is not None:
        timing_callback({
            "skew_analytical_implementation": skew_analytical_implementation,
            "optics_preparation_seconds": optics_seconds,
            "horizontal_derivative_seconds": horizontal_seconds,
            "vertical_derivative_seconds": vertical_seconds,
            "derivative_seconds": horizontal_seconds + vertical_seconds,
            "assembly_and_calibration_seconds": assembly_seconds,
            "analytical_output_bytes": int(jacobian.nbytes),
            "multiprocessing": bool(analytical_use_mp),
            "formula_worker_count": (
                available_worker_count(requested=analytical_workers, task_count=len(physical_skews))
                if analytical_use_mp else 1
            ),
            "thick_skew": bool(analytical_thick_skew),
            "thick_steerers": bool(analytical_thick_steerers),
        })
    return jacobian, None

# ---------- worker globals ----------
G_C = None
G_CMODEL = None
def calculate_quads_tilt_jacobian(
    ring,
    C_model,
    dkick,
    used_cor_ind,
    bpm_indexes,
    quads_ind,
    dk,
    C,
    individuals,
    HCMCoupling,
    VCMCoupling,
    rf_step,
    auto_correct_delta=True,
    processes=None,
    includeDispersion=False,
    output_dir="output",
    log_filename="quads_tilt_jacobian_logs.txt",
    quads_tilt_fit=None,
    fit_cfg=None,
    cancel_callback=None,
    *, Frequency=None, HarmNumber=None, CAVords=None, fixedpathlength=False, orm_calculator="Linear",
):

    Frequency, HarmNumber = _resolve_rf_parameters(Frequency, HarmNumber)

    from pathlib import Path

    output_dir = Path(output_dir)

    # ============================================================
    # Shared memory
    # ============================================================

    shm_C = shm_Cm = None
    try:
        shm_C = shared_memory.SharedMemory(create=True, size=C.nbytes)
        C_sh = np.ndarray(C.shape, dtype=C.dtype, buffer=shm_C.buf)
        C_sh[:] = C
        shm_Cm = shared_memory.SharedMemory(create=True, size=C_model.nbytes)
        Cmodel_sh = np.ndarray(C_model.shape, dtype=C_model.dtype, buffer=shm_Cm.buf)
        Cmodel_sh[:] = C_model
        worker_initializer = _init_shared
        worker_initargs = (
            shm_C.name, C.shape, C.dtype.str,
            shm_Cm.name, C_model.shape, C_model.dtype.str,
        )
    except PermissionError:
        for shm in (shm_C, shm_Cm):
            if shm is not None:
                try:
                    shm.close(); shm.unlink()
                except Exception:
                    pass
        shm_C = shm_Cm = None
        worker_initializer = _init_direct
        worker_initargs = (np.asarray(C), np.asarray(C_model))
        print("[Numerical tilt Jacobian] POSIX shared memory unavailable; using direct worker-array transport.")

    all_logs = []

    ctx = mp.get_context("spawn")

    try:

        # ========================================================
        # Sanity check
        # ========================================================

        assert len(quads_tilt_fit) == len(quads_ind), (
            f"Length mismatch: "
            f"{len(quads_tilt_fit)=} vs {len(quads_ind)=}"
        )

    

        # ========================================================
        # Prepare multiprocessing arguments
        # ========================================================

        quad_args = []

        fit_cfg_dict = fit_cfg.__dict__.copy()

        for i, quad_index in enumerate(quads_ind):

            tilt_fit_i = quads_tilt_fit[i]

            quad_args.append(
                (
                    quad_index,
                    ring,
                    dkick,
                    bpm_indexes,
                    used_cor_ind,
                    dk,
                    individuals,
                    auto_correct_delta,
                    HCMCoupling,
                    VCMCoupling,
                    rf_step,
                    tilt_fit_i,
                    fit_cfg_dict,
                    includeDispersion,
                    Frequency, HarmNumber, CAVords, fixedpathlength, orm_calculator,
                )
            )

        # ========================================================
        # Calculate tilt Jacobian
        # ========================================================

        with ctx.Pool(
            processes=processes,
            initializer=worker_initializer,
            initargs=worker_initargs,
            maxtasksperchild=64,
        ) as pool:

            pending = pool.starmap_async(
                generating_quads_tilt_response_matrices,
                quad_args,
                chunksize=1,
            )
            results = _wait_for_pool_result(
                pending, pool, cancel_callback, "quadrupole-tilt Jacobian calculation"
            )

        # ========================================================
        # Collect results
        # ========================================================

        if results:

            J_blocks, deltas, logs_lists = zip(*results)

            for _logs in logs_lists:
                if _logs:
                    all_logs.extend(_logs)

            J_blocks = [
                np.asarray(blk)
                for blk in J_blocks
            ]

            J_quad = np.stack(
                J_blocks,
                axis=0,
            )

            delta_vec = np.concatenate(
                [
                    np.atleast_1d(d)
                    for d in deltas
                ]
            )

        else:

            J_quad = np.empty(
                (
                    0,
                    C.shape[0],
                    C.shape[1],
                )
            )

            delta_vec = np.empty((0,))

        # ========================================================
        # Save logs
        # ========================================================

        if all_logs:

            try:

                output_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                log_dir = output_dir / "logs"

                log_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                log_path = (
                    log_dir / log_filename
                )

                with open(
                    log_path,
                    "w",
                    encoding="utf-8",
                ) as f:

                    f.write(
                        "\n".join(all_logs)
                        + "\n"
                    )

                print(
                    "[calculate_quads_tilt_jacobian] "
                    f"Logs saved to "
                    f"'{log_path.resolve()}'"
                )

            except Exception as e:

                print(
                    "[calculate_quads_tilt_jacobian] "
                    f"Could not write logs: {e}"
                )

        # ========================================================
        # Finished
        # ========================================================

        print(
            "[TILT JACOBIAN] completed successfully "
            f"for {len(quads_ind)} parameters.",
            flush=True,
        )

        return J_quad, delta_vec

    finally:

        # ========================================================
        # Clean shared memory
        # ========================================================

        for shm in (shm_C, shm_Cm):
            if shm is None:
                continue
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass

def _init_shared(shm_name_C, shape_C, dtype_C, shm_name_Cm, shape_Cm, dtype_Cm):
    global G_C, G_CMODEL, _shm_C, _shm_Cm
    _shm_C = shared_memory.SharedMemory(name=shm_name_C)
    _shm_Cm = shared_memory.SharedMemory(name=shm_name_Cm)
    G_C = np.ndarray(shape_C, dtype=np.dtype(dtype_C), buffer=_shm_C.buf)
    G_CMODEL = np.ndarray(shape_Cm, dtype=np.dtype(dtype_Cm), buffer=_shm_Cm.buf)


def _init_direct(C, C_model):
    """Initialize numerical-Jacobian workers without POSIX shared memory."""
    global G_C, G_CMODEL, _shm_C, _shm_Cm
    _shm_C = _shm_Cm = None
    G_C = np.asarray(C)
    G_CMODEL = np.asarray(C_model)

def generating_quads_response_matrices(
        quad_index, ring, dkick, cor_indexes, bpm_indexes,
        delta_init, individuals, HCMCoupling, VCMCoupling,
        rf_step, auto_correct_delta, block, fit_cfg,
        includeDispersion, orm_calculator="Linear", CAVords=None,
        iteration=None, Frequency=None, HarmNumber=None, fixedpathlength=False,
):
    """
    Generate the numerical quadrupole Jacobian for one fitted
    quadrupole parameter.

    The parameter may correspond to:

        individuals=True
            one physical quadrupole

        individuals=False
            one quadrupole family

    The finite-difference step can optionally be adjusted using
    the RMS ORM change.

    Once the step has been selected, the final Jacobian is
    evaluated using a CENTRAL finite difference:

        J = [C(K + dK) - C(K - dK)] / (2 dK)

    rather than the previous forward difference:

        J = [C(K + dK) - C(K)] / dK
    """

    logs = []

    # ============================================================
    # 1. Resolve fitted quadrupole attribute
    # ============================================================

    attr_name, attr_idx = _resolve_attr_for_block_read(
        block,
        fit_cfg,
    )

    # quad_index may be:
    #
    #   int
    #       individual quadrupole
    #
    #   list[int]
    #       quadrupole family
    #
    group = (
        [int(quad_index)]
        if np.isscalar(quad_index)
        else [int(q) for q in quad_index]
    )

    # ============================================================
    # 2. Read nominal quadrupole strengths
    # ============================================================

    k0_each = np.asarray(
        [
            _get_attr_scalar(
                ring[q],
                attr_name,
                attr_idx,
            )
            for q in group
        ],
        dtype=float,
    )

    # ============================================================
    # 3. Individual or family parameter
    # ============================================================

    if individuals:

        # --------------------------------------------------------
        # Individual parameter
        # --------------------------------------------------------

        correction_indices = group

        nominal_values = k0_each.copy()

        if delta_init is None:

            delta_local = (
                1e-3 * nominal_values
            )

            delta_local[
                delta_local == 0.0
            ] = 1e-3

        else:

            delta_local = np.atleast_1d(
                delta_init
            ).astype(float)[:len(group)]

    else:

        # --------------------------------------------------------
        # Family parameter
        # --------------------------------------------------------

        correction_indices = [
            group
        ]

        nominal_values = np.asarray(
            [k0_each[0]],
            dtype=float,
        )

        # Family fitting assumes that all magnets belonging
        # to the family have the same nominal strength.
        if not np.allclose(
            k0_each,
            k0_each[0],
            rtol=1e-10,
            atol=1e-14,
        ):
            raise ValueError(
                f"Family {group} contains different "
                f"nominal strengths: {k0_each}"
            )

        if delta_init is None:

            delta_value = (
                1e-3 * nominal_values[0]
            )

            if delta_value == 0.0:
                delta_value = 1e-3

        else:

            delta_value = float(
                np.atleast_1d(
                    delta_init
                ).ravel()[0]
            )

        delta_local = np.asarray(
            [delta_value],
            dtype=float,
        )

    # ============================================================
    # 4. Step-size selection settings
    # ============================================================

    RMSGoal = 1e-6
    RMSTol = 10.0

    # ============================================================
    # 5. Response-matrix configuration
    #
    # Create it once. The lattice itself is modified below.
    # ============================================================

    cfg = RMConfig(
        dkick=dkick,
        bpm_ords=bpm_indexes,
        cm_ords=cor_indexes,
        cav_ords=CAVords,
        HCMCoupling=HCMCoupling,
        VCMCoupling=VCMCoupling,
        includeDispersion=includeDispersion,
        rfStep=rf_step,
        calculator=orm_calculator,
        Frequency=Frequency, HarmNumber=HarmNumber, fixedpathlength=fixedpathlength,
    )

    # ============================================================
    # 6. Automatically choose a suitable finite-difference step
    #
    # We preserve the previous pyLOCO logic here.
    #
    # The +dK response is compared with the nominal response only
    # to determine whether dK is sufficiently large/small.
    #
    # This response is NOT used as the final Jacobian.
    # ============================================================

    adaptive_step_attempt = 0
    last_rms_delta = None
    while True:
        adaptive_step_attempt += 1
        if adaptive_step_attempt > MAX_ADAPTIVE_STEP_ITERATIONS:
            raise RuntimeError(
                "Adaptive finite-difference step selection did not "
                f"converge after {MAX_ADAPTIVE_STEP_ITERATIONS} iterations: "
                f"calculator={orm_calculator}, block={block}, group={group}, "
                f"step={float(delta_local[0]):.12e}, "
                f"RMSDelta={last_rms_delta!r}, target_range="
                f"[{RMSGoal / RMSTol:.12e}, "
                f"{RMSGoal * RMSTol / 3.0:.12e}]"
            )

        plus_values = (
            nominal_values
            +
            delta_local
        )

        # --------------------------------------------------------
        # Apply +dK
        # --------------------------------------------------------

        set_correction(
            ring,
            plus_values,
            correction_indices,
            individuals=individuals,
            block=block,
            config=fit_cfg,
        )

        # --------------------------------------------------------
        # Calculate ORM at K + dK
        # --------------------------------------------------------

        C_plus_step_test = response_matrix(
            ring,
            config=cfg,
        )

        C_plus_step_test = (
            G_C
            @
            C_plus_step_test
        )
        _require_finite_evaluation(
            C_plus_step_test,
            evaluation="finite_difference_step_selection_plus_orm",
            calculator=orm_calculator,
            iteration=iteration,
            block=block,
            group=group,
            step=float(delta_local[0]),
        )

        # --------------------------------------------------------
        # Difference from nominal ORM
        # --------------------------------------------------------

        if includeDispersion:

            difference = (
                C_plus_step_test[:, :-1]
                -
                G_CMODEL[:, :-1]
            ).ravel(
                order="F"
            )

        else:

            difference = (
                C_plus_step_test
                -
                G_CMODEL
            ).ravel(
                order="F"
            )

        RMSDelta = float(
            np.sqrt(
                np.sum(
                    difference**2
                )
                /
                max(
                    1,
                    difference.size,
                )
            )
        )
        last_rms_delta = RMSDelta

        if (
        not np.isfinite(RMSDelta)
        or
        RMSDelta == 0.0):

            print(
                "\n========== INVALID QUAD/SKEW RMS ==========\n"
                f"group          : {group}\n"
                f"block          : {block}\n"
                f"individuals    : {individuals}\n"
                f"attr_name      : {attr_name}\n"
                f"attr_idx       : {attr_idx}\n"
                f"nominal_values : {np.asarray(nominal_values).tolist()}\n"
                f"delta_local    : {np.asarray(delta_local).tolist()}\n"
                f"RMSDelta       : {RMSDelta!r}\n"
                f"diff size      : {difference.size}\n"
                f"diff finite    : {np.all(np.isfinite(difference))}\n"
                f"diff min       : {np.nanmin(difference):.12e}\n"
                f"diff max       : {np.nanmax(difference):.12e}\n"
                "============================================\n",
                flush=True,
            )

            # Restore nominal lattice before raising.
            set_correction(
                ring,
                nominal_values,
                correction_indices,
                individuals=individuals,
                block=block,
                config=fit_cfg,
            )

            raise ValueError(
                f"LOCO error: RMS difference invalid "
                f"for group {group}; "
                f"block={block}; "
                f"RMSDelta={RMSDelta!r}; "
                f"nominal={np.asarray(nominal_values).tolist()}; "
                f"delta={np.asarray(delta_local).tolist()}"
            )

        # --------------------------------------------------------
        # User requested fixed dK
        # --------------------------------------------------------

        if not auto_correct_delta:

            logs.append(
                f"Group {group}: fixed delta used; "
                f"RMS={1000 * RMSDelta:0.5g} mm"
            )

            break

        # --------------------------------------------------------
        # dK too small
        # --------------------------------------------------------

        if RMSDelta < RMSGoal / RMSTol:

            logs.append(
                f"Group {group}: delta too small; "
                f"RMS={1000 * RMSDelta:0.5g} mm"
            )

            # Restore nominal lattice
            set_correction(
                ring,
                nominal_values,
                correction_indices,
                individuals=individuals,
                block=block,
                config=fit_cfg,
            )

            delta_local *= (
                RMSGoal
                /
                RMSDelta
            )

        # --------------------------------------------------------
        # dK too large
        # --------------------------------------------------------

        elif RMSDelta > RMSGoal * RMSTol / 3.0:

            logs.append(
                f"Group {group}: delta too large; "
                f"RMS={1000 * RMSDelta:0.5g} mm"
            )

            # Restore nominal lattice
            set_correction(
                ring,
                nominal_values,
                correction_indices,
                individuals=individuals,
                block=block,
                config=fit_cfg,
            )

            delta_local *= (
                RMSGoal
                /
                RMSDelta
            )

        # --------------------------------------------------------
        # dK accepted
        # --------------------------------------------------------

        else:

            logs.append(
                f"Group {group}: delta OK; "
                f"RMS={1000 * RMSDelta:0.5g} mm"
            )

            break

    # ============================================================
    # 7. Restore nominal lattice before final derivative
    # ============================================================

    set_correction(
        ring,
        nominal_values,
        correction_indices,
        individuals=individuals,
        block=block,
        config=fit_cfg,
    )

    # ============================================================
    # 8. Check finite-difference step
    # ============================================================

    step = float(
        delta_local[0]
    )

    if step == 0.0:

        raise ValueError(
            f"Zero Jacobian step "
            f"for group {group}"
        )

    # ============================================================
    # 9. POSITIVE perturbation
    #
    #                 C_plus = C(K + dK)
    # ============================================================

    plus_values = (
        nominal_values
        +
        delta_local
    )

    set_correction(
        ring,
        plus_values,
        correction_indices,
        individuals=individuals,
        block=block,
        config=fit_cfg,
    )

    C_plus = response_matrix(
        ring,
        config=cfg,
    )

    C_plus = (
        G_C
        @
        C_plus
    )
    _require_finite_evaluation(
        C_plus,
        evaluation="central_difference_plus_orm",
        calculator=orm_calculator,
        iteration=iteration,
        block=block,
        group=group,
        step=step,
    )

    # ============================================================
    # 10. Restore nominal before negative perturbation
    # ============================================================

    set_correction(
        ring,
        nominal_values,
        correction_indices,
        individuals=individuals,
        block=block,
        config=fit_cfg,
    )

    # ============================================================
    # 11. NEGATIVE perturbation
    #
    #                 C_minus = C(K - dK)
    # ============================================================

    minus_values = (
        nominal_values
        -
        delta_local
    )

    set_correction(
        ring,
        minus_values,
        correction_indices,
        individuals=individuals,
        block=block,
        config=fit_cfg,
    )

    C_minus = response_matrix(
        ring,
        config=cfg,
    )

    C_minus = (
        G_C
        @
        C_minus
    )
    _require_finite_evaluation(
        C_minus,
        evaluation="central_difference_minus_orm",
        calculator=orm_calculator,
        iteration=iteration,
        block=block,
        group=group,
        step=-step,
    )

    # ============================================================
    # 12. Restore nominal lattice
    #
    # Very important: leave the worker lattice exactly as it
    # entered the derivative calculation.
    # ============================================================

    set_correction(
        ring,
        nominal_values,
        correction_indices,
        individuals=individuals,
        block=block,
        config=fit_cfg,
    )

    # ============================================================
    # 13. CENTRAL FINITE DIFFERENCE
    #
    #             C(K+dK) - C(K-dK)
    #     J = ---------------------------
    #                       2 dK
    # ============================================================

    J_block = (
        C_plus
        -
        C_minus
    ) / (
        2.0 * step
    )
    _require_finite_evaluation(
        J_block,
        evaluation="central_difference_jacobian_block",
        calculator=orm_calculator,
        iteration=iteration,
        block=block,
        group=group,
        step=step,
    )

    # ============================================================
    # 14. Log final step
    # ============================================================

    logs.append(
        f"Group {group}: central finite difference; "
        f"step={step:.12e}"
    )

    # ============================================================
    # 15. Return
    # ============================================================

    return (
        J_block,
        delta_local,
        logs,
    )
def generating_quads_tilt_response_matrices(
        quad_index,
        ring,
        dkick,
        bpm_indexes,
        cor_indexes,
        delta_init,
        individuals,
        auto_correct_delta,
        HCMCoupling,
        VCMCoupling,
        rf_step,
        quads_tilt_fit,
        fit_cfg,
        includeDispersion,
        Frequency=None, HarmNumber=None, CAVords=None, fixedpathlength=False, orm_calculator="Linear",
):
    logs = []

    # -------------------------------------------------------------
    # Build group
    # -------------------------------------------------------------
    group = (
        [int(quad_index)]
        if np.isscalar(quad_index)
        else [int(q) for q in quad_index]
    )

    # -------------------------------------------------------------
    # Individual vs family handling
    # -------------------------------------------------------------
    if individuals:

        correction_indices = group
        nominal_values = np.asarray(
            quads_tilt_fit,
            dtype=float,
        )

        if delta_init is None:
            delta_local = np.full(
                len(group),
                1e-6,
                dtype=float,
            )
        else:
            delta_local = np.atleast_1d(
                delta_init
            ).astype(float)[:len(group)]

    else:

        correction_indices = [group]

        nominal_values = np.asarray(
            [np.asarray(quads_tilt_fit).ravel()[0]],
            dtype=float,
        )

        if delta_init is None:
            delta_local = np.asarray(
                [1e-6],
                dtype=float,
            )
        else:
            delta_local = np.asarray(
                [
                    float(
                        np.atleast_1d(
                            delta_init
                        ).ravel()[0]
                    )
                ],
                dtype=float,
            )

    # -------------------------------------------------------------
    # Auto-step settings
    # -------------------------------------------------------------
    RMSGoal = 1e-6
    RMSTol = 10.0

    attempt = 0
    max_attempts = 20


   
    # -------------------------------------------------------------
    # Find suitable finite-difference step
    # -------------------------------------------------------------
    while True:

        attempt += 1

        # ---------------------------------------------------------
        # Apply positive tilt perturbation
        # ---------------------------------------------------------
        set_correction_tilt(
            ring,
            psi_values=nominal_values + delta_local,
            elem_ind=correction_indices,
            individuals=individuals,
            config=fit_cfg,
        )

        # ---------------------------------------------------------
        # Calculate perturbed response matrix
        # ---------------------------------------------------------
        cfg = RMConfig(
            dkick=dkick,
            bpm_ords=bpm_indexes,
            cm_ords=cor_indexes,
            HCMCoupling=HCMCoupling,
            VCMCoupling=VCMCoupling,
            includeDispersion=includeDispersion,
            rfStep=rf_step,
            Frequency=Frequency, HarmNumber=HarmNumber, cav_ords=CAVords,
            fixedpathlength=fixedpathlength, calculator=orm_calculator,
        )

        C_measured = response_matrix(
            ring,
            config=cfg,
        )

        C_measured = G_C @ C_measured

        # ---------------------------------------------------------
        # ORM difference used for automatic step selection
        # ---------------------------------------------------------
        if includeDispersion:

            diff = (
                C_measured[:, :-1]
                - G_CMODEL[:, :-1]
            ).ravel(order="F")

        else:

            diff = (
                C_measured
                - G_CMODEL
            ).ravel(order="F")

        RMSDelta = np.sqrt(
            np.mean(diff ** 2)
        )

        # ---------------------------------------------------------
        # Invalid numerical result
        # ---------------------------------------------------------
        if (
            not np.isfinite(RMSDelta)
            or RMSDelta == 0
        ):
            raise ValueError(
                f"Invalid RMS difference for tilt group {group}: "
                f"RMSDelta={RMSDelta}, "
                f"delta={delta_local.tolist()}, "
                f"attempt={attempt}"
            )

        
        # ---------------------------------------------------------
        # Safety against an infinite auto-step loop
        # ---------------------------------------------------------
        if attempt >= max_attempts:

            # Restore nominal tilt before failing
            set_correction_tilt(
                ring,
                psi_values=nominal_values,
                elem_ind=correction_indices,
                individuals=individuals,
                config=fit_cfg,
            )

            raise RuntimeError(
                "Tilt auto-delta failed to converge: "
                f"group={group}, "
                f"attempts={attempt}, "
                f"RMSDelta={RMSDelta:.6e}, "
                f"delta={delta_local.tolist()}"
            )

        # ---------------------------------------------------------
        # No automatic step correction requested
        # ---------------------------------------------------------
        if not auto_correct_delta:
            break

        # ---------------------------------------------------------
        # Step too small
        # ---------------------------------------------------------
        if RMSDelta < RMSGoal / RMSTol:

            logs.append(
                f"Group {group}: delta too small; "
                f"attempt={attempt}; "
                f"RMS={1000 * RMSDelta:.5g} mm; "
                f"delta={delta_local.tolist()}"
            )

            # Restore nominal lattice before changing step
            set_correction_tilt(
                ring,
                psi_values=nominal_values,
                elem_ind=correction_indices,
                individuals=individuals,
                config=fit_cfg,
            )

            delta_local *= (
                RMSGoal / RMSDelta
            )

        # ---------------------------------------------------------
        # Step too large
        # ---------------------------------------------------------
        elif RMSDelta > RMSGoal * RMSTol / 3:

            logs.append(
                f"Group {group}: delta too large; "
                f"attempt={attempt}; "
                f"RMS={1000 * RMSDelta:.5g} mm; "
                f"delta={delta_local.tolist()}"
            )

            # Restore nominal lattice before changing step
            set_correction_tilt(
                ring,
                psi_values=nominal_values,
                elem_ind=correction_indices,
                individuals=individuals,
                config=fit_cfg,
            )

            delta_local *= (
                RMSGoal / RMSDelta
            )

        # ---------------------------------------------------------
        # Step accepted
        # ---------------------------------------------------------
        else:

            logs.append(
                f"Group {group}: delta OK; "
                f"attempt={attempt}; "
                f"RMS={1000 * RMSDelta:.5g} mm; "
                f"delta={delta_local.tolist()}"
            )

            break

    # -------------------------------------------------------------
    # Restore nominal lattice
    # -------------------------------------------------------------
    set_correction_tilt(
        ring,
        psi_values=nominal_values,
        elem_ind=correction_indices,
        individuals=individuals,
        config=fit_cfg,
    )

    # -------------------------------------------------------------
    # Final finite-difference step
    # -------------------------------------------------------------
    step = delta_local.item()

    # -------------------------------------------------------------
    # Return Jacobian block
    # -------------------------------------------------------------
    return (
        (C_measured - G_CMODEL) / step,
        delta_local,
        logs,
    )


def calculate_bpm_gain_jacobian(C_model, nHBPM, nVBPM, nHorCOR, nVerCOR, includeDispersion, fit_bpms_coupling):
    nBPM, nCOR = C_model.shape

    if fit_bpms_coupling == True:
        J_bpm = np.zeros((2 * nBPM, nBPM, nCOR))
    else:
        J_bpm = np.zeros((nBPM, nBPM, nCOR))

    if fit_bpms_coupling == False:

        for i in range(nHBPM):
            J_bpm[i, i, :] = C_model[i, :]

        for i in range(nVBPM):
            idx = i + nHBPM
            J_bpm[idx, idx, :] = C_model[idx, :]

    if fit_bpms_coupling == True:

        for i in range(nHBPM):
            J_bpm[i, i, :] = C_model[i, :]

        # 1. XY Coupling : Horizontal BPMs coupling

        for i in range(nHBPM):
            idx = i + nVBPM
            J_bpm[i + nHBPM, i, :] = C_model[idx, :]

        # 2. YX Coupling : Vertical BPMs coupling

        for i in range(nVBPM):
            idx = i + nHBPM
            J_bpm[i + nHBPM + nVBPM, idx, :] = C_model[i, :]

        for i in range(nVBPM):
            idx = i + nHBPM
            J_bpm[i + nHBPM + nHBPM + nVBPM, idx, :] = C_model[idx, :]

    return J_bpm


def calculate_bpm_coupling_jacobian(
        C_model, nHBPM, nVBPM, includeDispersion
):
    nBPM, nCOR = C_model.shape
    J_bpm = np.zeros((nBPM, nBPM, nCOR))

    # 1. XY Coupling

    for i in range(nHBPM):
        idx = i + nVBPM
        J_bpm[i, i, :] = C_model[idx, :]  #####

    # 1. YX Coupling

    for i in range(nVBPM):
        idx = i + nHBPM
        J_bpm[idx, idx, :] = C_model[i, :]  ###

    return J_bpm


def calculate_corrector_kick_jacobian(C_model, cor_kicks, nHorCOR, nVerCOR, includeDispersion):
    nBPM, nCols = C_model.shape
    nCOR = nHorCOR + nVerCOR
    has_disp = nCols == nCOR + 1

    if has_disp:
        C_model_scaled = C_model[:, :nCOR]  # / cor_kicks[np.newaxis, :]
    else:
        C_model_scaled = C_model  # / cor_kicks[np.newaxis, :]

    J_cor = np.zeros((nCOR, nBPM, nCols))

    for i in range(nHorCOR):
        J_cor[i, :, i] = C_model_scaled[:, i] / cor_kicks[0][i]

    for i in range(nVerCOR):
        idx = i + nHorCOR
        J_cor[idx, :, idx] = C_model_scaled[:, idx] / cor_kicks[1][i]

    if includeDispersion == True and has_disp:
        for i in range(nCOR):
            J_cor[i, :, -1] = 0  # last column in each 2D matrix

    return J_cor


def calculate_corrector_coupling_jacobian(
        ring,
        bpm_ords,
        cm_ords,
        C_model,
        cor_kicks,
        nHBPM,
        nVBPM,
        nHorCOR,
        nVerCOR,
        includeDispersion, C, HCMCoupling, VCMCoupling, rf_step,
        delta_coupling=1e-6, *, Frequency=None, HarmNumber=None, CAVords=None,
        fixedpathlength=False, orm_calculator="Linear",
):
    nBPM_total = nHBPM + nVBPM
    nCOR_total = nHorCOR + nVerCOR
    nCols = C_model.shape[1]
    has_disp = nCols == nCOR_total + 1

    HCMCoupling = HCMCoupling + delta_coupling * np.ones(len(HCMCoupling))
    VCMCoupling = VCMCoupling + delta_coupling * np.ones(len(VCMCoupling))

    cfg = RMConfig(
        dkick=cor_kicks, bpm_ords=bpm_ords, cm_ords=cm_ords, cav_ords=CAVords,
        HCMCoupling=HCMCoupling, VCMCoupling=VCMCoupling,
        includeDispersion=includeDispersion, rfStep=rf_step,
        Frequency=Frequency, HarmNumber=HarmNumber,
        fixedpathlength=fixedpathlength, calculator=orm_calculator,
    )
    GR = response_matrix(ring, config=cfg)

    GR = C @ GR

    nParams_total = nHorCOR + nVerCOR
    J_cor = np.zeros((nParams_total, nBPM_total, nCols))

    for i in range(nHorCOR):
        dC = (GR[:, i] - C_model[:, i]) / delta_coupling
        J_cor[i, :, i] = dC

    for k in range(nVerCOR):
        j = nHorCOR + k
        p = nHorCOR + k
        dC = (GR[:, j] - C_model[:, j]) / delta_coupling
        J_cor[p, :, j] = dC

    if includeDispersion == True or has_disp:
        J_cor[:, :, -1] = 0.0

    return J_cor


def calculate_HCMEnergyShift_jacobian(ring, C_model, nHBPM, nVBPM, nHorCOR, nVerCOR, rf_step, measured_eta_x,
                                      measured_eta_y, Frequency, *, energy_shift_dispersion=None):
    nBPM_total = nHBPM + nVBPM
    nCOR_total = nHorCOR + nVerCOR
    nCols = C_model.shape[1]
    has_disp = nCols == nCOR_total + 1

    if has_disp:
        print("Error: Better to either include dispersion on ORM or fit the energy shift at correctors.")
        # return None

    nParams_total = nHorCOR
    if energy_shift_dispersion is None:
        factor = -get_mcf(ring) * Frequency / rf_step
        energy_shift_dispersion = factor * np.concatenate((measured_eta_x, measured_eta_y))
    J_HCMEnergyShift = np.zeros((nParams_total, nBPM_total, nCols))
    for i in range(nHorCOR):
        J_HCMEnergyShift[i, :, i] = energy_shift_dispersion

    return J_HCMEnergyShift


def calculate_VCMEnergyShift_jacobian(ring, C_model, nHBPM, nVBPM, nHorCOR, nVerCOR, rf_step, measured_eta_x,
                                      measured_eta_y, Frequency, *, energy_shift_dispersion=None):
    nBPM_total = nHBPM + nVBPM
    nCOR_total = nHorCOR + nVerCOR
    nCols = C_model.shape[1]
    has_disp = nCols == nCOR_total + 1

    if has_disp:
        print("Error: Better to either include dispersion on ORM or fit the energy shift at correctors.")
        # return None

    nParams_total = nVerCOR
    if energy_shift_dispersion is None:
        factor = -get_mcf(ring) * Frequency / rf_step
        energy_shift_dispersion = factor * np.concatenate((measured_eta_x, measured_eta_y))
    J_VCMEnergyShift = np.zeros((nParams_total, nBPM_total, nCols))
    for i in range(nVerCOR):
        J_VCMEnergyShift[i, :, i + nHorCOR] = energy_shift_dispersion

    return J_VCMEnergyShift


def calculate_delta_RF_frequency_jacobian(C_model, nHBPM, nVBPM, nHorCOR, nVerCOR, rf_step):
    """
    Calculate the Jacobian column corresponding to a delta RF frequency perturbation,
    assuming the last column of the ORM includes the effect of RF frequency variation.

    Parameters
    ----------
    C_model : ndarray
        Full ORM matrix including RF frequency sensitivity (last column).
    nHBPM, nVBPM : int
        Number of horizontal and vertical BPMs.
    nHorCOR, nVerCOR : int
        Number of horizontal and vertical correctors.
    rf_step : float
        RF frequency step used when computing the dispersion ORM.

    Returns
    -------
    J_delta_RF_frequency : ndarray
        Normalized Jacobian matrix for RF frequency parameter.
    """
    nBPM_total = nHBPM + nVBPM
    nCOR_total = nHorCOR + nVerCOR
    nCols = C_model.shape[1]
    has_disp = nCols == nCOR_total + 1

    if not has_disp:
        print("Error: Cannot fit delta RF frequency without including dispersion in the ORM.")
        return None

    J_delta_RF_frequency = np.zeros_like(C_model)
    J_delta_RF_frequency[:, -1] = C_model[:, -1] / rf_step

    # Apply normalization factor to increase fitting weight of RF frequency
    # normalization_factor = 1 / rf_step / 10
    # J_delta_RF_frequency = J_delta_RF_frequency / normalization_factor

    # print("The RF frequency parameter is normalized by 1 / rf_step / 10 to to get a better fit.")

    J_delta_RF_frequency = J_delta_RF_frequency[np.newaxis, :, :]  # convert it to 3 d

    return J_delta_RF_frequency


# ============================================================================== #
#                               NORMALIZATION OPTION
# ============================================================================== #


def normalize_jacobian_global(J_flat, model_orm_flat, weights_flat):
    """
    Normalize each column of J_flat by sqrt(sum(J[:,i]^2) / Mmodelsq)
    """

    Mmodelsq = np.sum((model_orm_flat / weights_flat) ** 2)
    norm_factors = np.sqrt(np.sum((J_flat / weights_flat) ** 2, axis=0) / Mmodelsq)
    J_normalized = J_flat / norm_factors[np.newaxis, :]
    return J_normalized, norm_factors.reshape(-1, 1)


def normalize_jacobian_componentwise(ring,
                                     J_flat, model_orm_flat, weights_flat,
                                     nHBPM, nVBPM, nHorCOR, nVerCOR, cor_kicks,
                                     fit_list, quads_ind, quads_tilt_ind, skew_ords, rf_step, Frequency=None
                                     ):
    Mmodelsq = np.sum((model_orm_flat / weights_flat) ** 2)

    norm_factors = np.ones(J_flat.shape[1])  # default = no normalization
    J_flat_normalized = np.zeros_like(J_flat)
    idx = 0

    if 'hbpm_gain' in fit_list or 'vbpm_gain' in fit_list:
        J_bpm_gain = J_flat[:, idx:idx + nHBPM + nVBPM]
        J_flat_normalized[:, idx:idx + nHBPM + nVBPM] = J_bpm_gain  # no normalization
        idx += nHBPM + nVBPM

    if 'hbpm_coupling' in fit_list or 'vbpm_coupling' in fit_list:
        J_bpm_coupling = J_flat[:, idx:idx + nHBPM + nVBPM]
        J_flat_normalized[:, idx:idx + nHBPM + nVBPM] = J_bpm_coupling  # no normalization
        idx += nHBPM + nVBPM

    if 'hcor_cal' in fit_list or 'vcor_cal' in fit_list:
        n = nHorCOR + nVerCOR
        J_cor_cal = J_flat[:, idx:idx + n]
        cor_kicks_ = np.concatenate((cor_kicks[0], cor_kicks[1]))
        norm = 1 / cor_kicks_
        J_flat_normalized[:, idx:idx + n] = J_cor_cal / norm
        norm_factors[idx:idx + n] = norm
        idx += n

    if 'hcor_coupling' in fit_list or 'vcor_coupling' in fit_list:
        n = nHorCOR + nVerCOR
        J_cor_coupling = J_flat[:, idx:idx + n]
        norm = np.sqrt(np.sum((J_cor_coupling) ** 2, axis=0) / Mmodelsq)
        J_flat_normalized[:, idx:idx + n] = J_cor_coupling / norm[np.newaxis, :]
        norm_factors[idx:idx + n] = norm
        idx += n

    if 'HCMEnergyShift' in fit_list:
        n = nHorCOR
        J_HCMEnergyShift = J_flat[:, idx:idx + n]
        alpha_mc = get_mcf(ring)
        Frequency = fixed_parameters.Frequency if Frequency is None else Frequency
        norm = abs(alpha_mc * Frequency / rf_step)
        J_flat_normalized[:, idx:idx + n] = J_HCMEnergyShift / norm
        norm_factors[idx:idx + n] = norm
        idx += n

    if 'VCMEnergyShift' in fit_list:
        n = nVerCOR
        J_VCMEnergyShift = J_flat[:, idx:idx + n]
        alpha_mc = get_mcf(ring)
        Frequency = fixed_parameters.Frequency if Frequency is None else Frequency
        norm = abs(alpha_mc * Frequency / rf_step)

        J_flat_normalized[:, idx:idx + n] = J_VCMEnergyShift / norm
        norm_factors[idx:idx + n] = norm
        idx += n

    if 'delta_rf' in fit_list:
        J_delta_rf = J_flat[:, idx:idx + 1]
        J_flat_normalized[:, idx:idx + 1] = J_delta_rf  # already normalized
        norm_factors[idx:idx + 1] = 1
        idx += 1

    if 'quads' in fit_list:
        n = len(quads_ind)
        J_quads = J_flat[:, idx:idx + n]
        norm = np.sqrt(np.sum((J_quads) ** 2, axis=0) / Mmodelsq)
        J_flat_normalized[:, idx:idx + n] = J_quads / norm[np.newaxis, :]
        norm_factors[idx:idx + n] = norm
        idx += n

    if 'skew_quads' in fit_list:
        n = len(skew_ords)
        J_quads = J_flat[:, idx:idx + n]
        norm = np.sqrt(np.sum((J_quads) ** 2, axis=0) / Mmodelsq)
        J_flat_normalized[:, idx:idx + n] = J_quads / norm[np.newaxis, :]
        norm_factors[idx:idx + n] = norm
        idx += n

    if 'quads_tilt' in fit_list:
        n = len(quads_tilt_ind)
        J_quads = J_flat[:, idx:idx + n]
        norm = np.sqrt(np.sum((J_quads) ** 2, axis=0) / Mmodelsq)
        J_flat_normalized[:, idx:idx + n] = J_quads / norm[np.newaxis, :]
        norm_factors[idx:idx + n] = norm
        idx += n

    return J_flat_normalized, norm_factors.reshape(-1, 1)


def remove_rf_normalization(fit_list, rf_step, fit_result, nHBPM, nVBPM, nHorCOR, nVerCOR, quads_ind, quads_tilt_ind,
                            skew_ords):
    norm_factors_rf = 1 / rf_step / 10
    nf = np.asarray(norm_factors_rf).ravel()
    fit_result_unnormalized = np.zeros_like(fit_result)
    idx = 0
    if 'hbpm_gain' in fit_list or 'vbpm_gain' in fit_list:
        J_bpm_gain = fit_result[idx:idx + nHBPM + nVBPM]
        fit_result_unnormalized[idx:idx + nHBPM + nVBPM] = J_bpm_gain  # no normalization
        idx += nHBPM + nVBPM

    if 'hbpm_coupling' in fit_list or 'vbpm_coupling' in fit_list:
        J_bpm_coupling = fit_result[idx:idx + nHBPM + nVBPM]
        fit_result_unnormalized[idx:idx + nHBPM + nVBPM] = J_bpm_coupling  # no normalization
        idx += nHBPM + nVBPM

    if 'hcor_cal' in fit_list or 'vcor_cal' in fit_list:
        n = nHorCOR + nVerCOR
        J_cor_cal = fit_result[idx:idx + n]
        fit_result_unnormalized[idx:idx + n] = J_cor_cal
        idx += n

    if 'hcor_coupling' in fit_list or 'vcor_coupling' in fit_list:
        n = nHorCOR + nVerCOR
        J_cor_coupling = fit_result[idx:idx + n]
        fit_result_unnormalized[idx:idx + n] = J_cor_coupling
        idx += n

    if 'HCMEnergyShift' in fit_list:
        n = nHorCOR
        J_HCMEnergyShift = fit_result[idx:idx + n]
        fit_result_unnormalized[idx:idx + n] = J_HCMEnergyShift
        idx += n

    if 'VCMEnergyShift' in fit_list:
        n = nVerCOR
        J_VCMEnergyShift = fit_result[idx:idx + n]
        fit_result_unnormalized[idx:idx + n] = J_VCMEnergyShift
        norm_factors[idx:idx + n] = norm
        idx += n

    if 'delta_rf' in fit_list:
        J_delta_rf = fit_result[idx:idx + 1]
        nf = 1 / rf_step / 10
        fit_result_unnormalized[idx:idx + 1] = J_delta_rf / nf  # already normalized
        idx += 1

    if 'quads' in fit_list:
        n = len(quads_ind)
        J_quads = fit_result[idx:idx + n]
        fit_result_unnormalized[idx:idx + n] = J_quads
        idx += n

    if 'skew_quads' in fit_list:
        n = len(skew_ords)
        J_quads = fit_result[idx:idx + n]
        fit_result_unnormalized[idx:idx + n] = J_quads
        idx += n

    if 'quads_tilt' in fit_list:
        n = len(quads_tilt_ind)
        J_quads = fit_result[idx:idx + n]
        fit_result_unnormalized[idx:idx + n] = J_quads
        idx += n

    return fit_result_unnormalized


def rf_normalization(ring,
                     J_flat, model_orm_flat, weights_flat,
                     nHBPM, nVBPM, nHorCOR, nVerCOR, cor_kicks,
                     fit_list, quads_ind, quads_tilt_ind, skew_ords, rf_step
                     ):
    norm_factors = np.ones(J_flat.shape[1])  # default = no normalization
    J_flat_normalized = np.zeros_like(J_flat)
    idx = 0

    if 'hbpm_gain' in fit_list or 'vbpm_gain' in fit_list:
        J_bpm_gain = J_flat[:, idx:idx + nHBPM + nVBPM]
        J_flat_normalized[:, idx:idx + nHBPM + nVBPM] = J_bpm_gain  # no normalization
        idx += nHBPM + nVBPM

    if 'hbpm_coupling' in fit_list or 'vbpm_coupling' in fit_list:
        J_bpm_coupling = J_flat[:, idx:idx + nHBPM + nVBPM]
        J_flat_normalized[:, idx:idx + nHBPM + nVBPM] = J_bpm_coupling  # no normalization
        idx += nHBPM + nVBPM

    if 'hcor_cal' in fit_list or 'vcor_cal' in fit_list:
        n = nHorCOR + nVerCOR
        J_cor_cal = J_flat[:, idx:idx + n]
        cor_kicks_ = np.concatenate((cor_kicks[0], cor_kicks[1]))
        J_flat_normalized[:, idx:idx + n] = J_cor_cal  # / norm
        idx += n

    if 'hcor_coupling' in fit_list or 'vcor_coupling' in fit_list:
        n = nHorCOR + nVerCOR
        J_cor_coupling = J_flat[:, idx:idx + n]
        J_flat_normalized[:, idx:idx + n] = J_cor_coupling  # / norm[np.newaxis, :]
        idx += n

    if 'HCMEnergyShift' in fit_list:
        n = nHorCOR
        J_HCMEnergyShift = J_flat[:, idx:idx + n]
        J_flat_normalized[:, idx:idx + n] = J_HCMEnergyShift  # / norm
        idx += n

    if 'VCMEnergyShift' in fit_list:
        n = nVerCOR
        J_VCMEnergyShift = J_flat[:, idx:idx + n]
        J_flat_normalized[:, idx:idx + n] = J_VCMEnergyShift  # / norm
        idx += n

    if 'delta_rf' in fit_list:
        J_delta_rf = J_flat[:, idx:idx + 1]

        # Apply normalization factor to increase fitting weight of RF frequency
        normalization_factor = 1 / rf_step / 10
        print("The RF frequency parameter is normalized by 1 / rf_step / 10 to to get a better fit.")

        J_flat_normalized[:, idx:idx + 1] = J_delta_rf / normalization_factor
        norm_factors[idx:idx + 1] = normalization_factor
        idx += 1

    if 'quads' in fit_list:
        n = len(quads_ind)
        J_quads = J_flat[:, idx:idx + n]
        J_flat_normalized[:, idx:idx + n] = J_quads  # / norm[np.newaxis, :]
        idx += n

    if 'skew_quads' in fit_list:
        n = len(skew_ords)
        J_quads = J_flat[:, idx:idx + n]
        J_flat_normalized[:, idx:idx + n] = J_quads  # / norm[np.newaxis, :]
        idx += n

    if 'quads_tilt' in fit_list:
        n = len(quads_tilt_ind)
        J_quads = J_flat[:, idx:idx + n]
        J_flat_normalized[:, idx:idx + n] = J_quads  # / norm[np.newaxis, :]
        idx += n

    return J_flat_normalized, norm_factors.reshape(-1, 1)




# ============================================================================== #
#                               Constrained Quads
# ============================================================================== #


def _as_1d_scale(scale, n):
    if scale is None:
        return np.ones(n)
    arr = np.asarray(scale).ravel()
    if arr.size != n:
        raise ValueError(f"scale has size {arr.size}, expected {n}")
    return arr

def build_quad_constraint_rows(
    n_params,
    quad_slice,
    *,
    quad_sigma,
    quad_weights=None,
    quad_mask=None,
):
    """
    Build G and yc for penalty rows:
        || G * z - 0 ||^2
    where z is the SOLVER variable.

    If your solver uses normalized variables z and later converts back via
        delta_p = z / param_scale
    then the penalty on physical delta_p requires:
        G(row, col_j) = (w_k / quad_sigma) / param_scale[j]
    """
    quad_cols = np.arange(quad_slice.start, quad_slice.stop)

    if quad_mask is not None:
        quad_mask = np.asarray(quad_mask, dtype=bool)
        if quad_mask.size != quad_cols.size:
            raise ValueError(
                f"quad_mask has size {quad_mask.size}, expected {quad_cols.size}"
            )
        quad_cols = quad_cols[quad_mask]

    n_constrained = len(quad_cols)
    if n_constrained == 0:
        return None, None

    if quad_weights is None:
        wk = np.ones(n_constrained)
    else:
        quad_weights = np.asarray(quad_weights).ravel()
        if quad_mask is not None:
            if quad_weights.size != (quad_slice.stop - quad_slice.start):
                raise ValueError(
                    "quad_weights must have length equal to len(quads_ords) "
                    "before masking"
                )
            wk = quad_weights[quad_mask]
        else:
            if quad_weights.size != n_constrained:
                raise ValueError(
                    f"quad_weights has size {quad_weights.size}, expected {n_constrained}"
                )
            wk = quad_weights

    quad_sigma = np.asarray(quad_sigma).ravel()

    # --- case 1: scalar sigma ---
    if quad_sigma.size == 1:
        if quad_sigma[0] <= 0:
            raise ValueError("quad_sigma must be > 0")
        sigma_vec = np.full(n_constrained, quad_sigma[0])

    # --- case 2: per-quad sigma ---
    else:
        if quad_sigma.size != (quad_slice.stop - quad_slice.start):
            raise ValueError(
                f"quad_sigma has size {quad_sigma.size}, expected {(quad_slice.stop - quad_slice.start)}"
            )

        if quad_mask is not None:
            sigma_vec = quad_sigma[quad_mask]
        else:
            sigma_vec = quad_sigma

        if np.any(sigma_vec <= 0):
            raise ValueError("All quad_sigma values must be > 0")

    # --- build constraint ---
    diag_vals = wk / sigma_vec

    G = np.zeros((n_constrained, n_params), dtype=float)
    G[np.arange(n_constrained), quad_cols] = diag_vals

    yc = np.zeros((n_constrained, 1), dtype=float)


    return G, yc


def build_constraint_rows(
    n_params,
    param_slice,
    *,
    sigma,
    weights=None,
    mask=None,
    param_scale=None,
):
    cols_all = np.arange(param_slice.start, param_slice.stop)

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)

        if mask.size != len(cols_all):
            raise ValueError(
                f"mask has size {mask.size}, expected {len(cols_all)}"
            )

        cols = cols_all[mask]
    else:
        cols = cols_all

    n = len(cols)

    if n == 0:
        return None, None

    # --------------------------------------------------
    # Weights
    # --------------------------------------------------
    if weights is None:
        wk = np.ones(n)
    else:
        weights = np.asarray(weights, dtype=float).ravel()

        if weights.size != len(cols_all):
            raise ValueError(
                f"weights has size {weights.size}, "
                f"expected {len(cols_all)}"
            )

        wk = weights[mask] if mask is not None else weights

    # --------------------------------------------------
    # Sigma in PHYSICAL parameter units
    # --------------------------------------------------
    sigma = np.asarray(sigma, dtype=float).ravel()

    if sigma.size == 1:
        sigma_vec = np.full(n, sigma[0])
    else:
        if sigma.size != len(cols_all):
            raise ValueError(
                f"sigma has size {sigma.size}, "
                f"expected {len(cols_all)}"
            )

        sigma_vec = sigma[mask] if mask is not None else sigma

    if np.any(sigma_vec <= 0):
        raise ValueError("All constraint sigma values must be > 0")

    # --------------------------------------------------
    # Solver -> physical scaling
    #
    # physical_delta = solver_delta / param_scale
    # --------------------------------------------------
    if param_scale is None:
        scale_vec = np.ones(n)
    else:
        param_scale = np.asarray(param_scale, dtype=float).ravel()

        if param_scale.size != n_params:
            raise ValueError(
                f"param_scale has size {param_scale.size}, "
                f"expected {n_params}"
            )

        scale_vec = param_scale[cols]

        if np.any(scale_vec == 0):
            raise ValueError("Constraint param_scale contains zero")

    # --------------------------------------------------
    # Constraint in SOLVER coordinates
    #
    # physical_delta = z / scale
    #
    # (w/sigma) * physical_delta
    # = w/(sigma*scale) * z
    # --------------------------------------------------
    diag_vals = wk / (sigma_vec * scale_vec)

    G = np.zeros((n, n_params), dtype=float)
    G[np.arange(n), cols] = diag_vals

    yc = np.zeros((n, 1), dtype=float)

    return G, yc

def augment_system_with_constraints(
    Jw,
    y,
    blocks,
    fit_list,
    *,
    constraint_cfg=None,
    param_scale=None,
):
    """
    Build constraint rows for the fitted parameter blocks.

    Supported constraints:
        - quads
        - skew_quads
        - hbpm_gain
        - vbpm_gain
        - hcor_cal
        - vcor_cal

    The BPM-gain and corrector-calibration constraints are only added
    when their corresponding weights in ConstraintConfig are not None.
    """

    # ------------------------------------------------------------
    # Constraints disabled
    # ------------------------------------------------------------
    if constraint_cfg is None or not constraint_cfg.enable:
        return Jw, y, None, None

    G_list = []
    yc_list = []

    # ============================================================
    # Normal quadrupoles
    # ============================================================
    if (
        "quads" in fit_list
        and "quads" in blocks
    ):
        Gq, yq = build_constraint_rows(
            n_params=Jw.shape[1],
            param_slice=blocks["quads"],
            sigma=constraint_cfg.quad_sigma,
            weights=constraint_cfg.quad_weights,
            mask=constraint_cfg.quad_mask,
            param_scale=param_scale,
        )

        if Gq is not None:
            G_list.append(Gq)
            yc_list.append(yq)

    # ============================================================
    # Skew quadrupoles
    # ============================================================
    if (
        "skew_quads" in fit_list
        and "skew_quads" in blocks
    ):
        Gs, ys = build_constraint_rows(
            n_params=Jw.shape[1],
            param_slice=blocks["skew_quads"],
            sigma=constraint_cfg.skew_sigma,
            weights=constraint_cfg.skew_weights,
            mask=constraint_cfg.skew_mask,
            param_scale=param_scale,
        )

        if Gs is not None:
            G_list.append(Gs)
            yc_list.append(ys)

    # ============================================================
    # Horizontal BPM gains
    # ============================================================
    if (
        "hbpm_gain" in fit_list
        and "hbpm_gain" in blocks
        and constraint_cfg.hbpm_gain_weights is not None
    ):
        Gh, yh = build_constraint_rows(
            n_params=Jw.shape[1],
            param_slice=blocks["hbpm_gain"],
            sigma=constraint_cfg.hbpm_gain_sigma,
            weights=constraint_cfg.hbpm_gain_weights,
            mask=constraint_cfg.hbpm_gain_mask,
            param_scale=param_scale,
        )

        if Gh is not None:
            G_list.append(Gh)
            yc_list.append(yh)

    # ============================================================
    # Vertical BPM gains
    # ============================================================
    if (
        "vbpm_gain" in fit_list
        and "vbpm_gain" in blocks
        and constraint_cfg.vbpm_gain_weights is not None
    ):
        Gv, yv = build_constraint_rows(
            n_params=Jw.shape[1],
            param_slice=blocks["vbpm_gain"],
            sigma=constraint_cfg.vbpm_gain_sigma,
            weights=constraint_cfg.vbpm_gain_weights,
            mask=constraint_cfg.vbpm_gain_mask,
            param_scale=param_scale,
        )

        if Gv is not None:
            G_list.append(Gv)
            yc_list.append(yv)

    # ============================================================
    # Horizontal corrector calibration
    # ============================================================
    if (
        "hcor_cal" in fit_list
        and "hcor_cal" in blocks
        and constraint_cfg.hcor_cal_weights is not None
    ):
        Ghc, yhc = build_constraint_rows(
            n_params=Jw.shape[1],
            param_slice=blocks["hcor_cal"],
            sigma=constraint_cfg.hcor_cal_sigma,
            weights=constraint_cfg.hcor_cal_weights,
            mask=constraint_cfg.hcor_cal_mask,
            param_scale=param_scale,
        )

        if Ghc is not None:
            G_list.append(Ghc)
            yc_list.append(yhc)

    # ============================================================
    # Vertical corrector calibration
    # ============================================================
    if (
        "vcor_cal" in fit_list
        and "vcor_cal" in blocks
        and constraint_cfg.vcor_cal_weights is not None
    ):
        Gvc, yvc = build_constraint_rows(
            n_params=Jw.shape[1],
            param_slice=blocks["vcor_cal"],
            sigma=constraint_cfg.vcor_cal_sigma,
            weights=constraint_cfg.vcor_cal_weights,
            mask=constraint_cfg.vcor_cal_mask,
            param_scale=param_scale,
        )

        if Gvc is not None:
            G_list.append(Gvc)
            yc_list.append(yvc)

    # ------------------------------------------------------------
    # No active constraints
    # ------------------------------------------------------------
    if not G_list:
        return Jw, y, None, None

    # ------------------------------------------------------------
    # Combine all constraint rows
    # ------------------------------------------------------------
    G = np.vstack(G_list)
    yc = np.vstack(yc_list)

    print(
        f"[Constraints] G={G.shape} | "
        f"active rows={G.shape[0]} | "
        f"solver parameters={G.shape[1]}"
    )


    return Jw, y, G, yc


def _preflight_constraint_configuration(
        n_params, blocks, fit_list, constraint_cfg):
    """Validate active constraint metadata before expensive calculations."""
    if constraint_cfg is None or not constraint_cfg.enable:
        return
    # Reuse the authoritative constraint builder with an empty data system.
    # This checks sigma/weight/mask dimensions and positivity without changing
    # the actual fit or duplicating its scientific rules.
    augment_system_with_constraints(
        np.zeros((0, n_params), dtype=float),
        np.zeros((0, 1), dtype=float),
        blocks,
        fit_list,
        constraint_cfg=constraint_cfg,
        param_scale=np.ones(n_params, dtype=float),
    )



# ============================================================================== #
#                               LOCO Minimization
# ============================================================================== #


def _build_C_matrix(hbpm_gain, hbpm_coupling, vbpm_coupling, vbpm_gain):
    C11 = np.diag(np.asarray(hbpm_gain).ravel())
    C12 = np.diag(np.asarray(hbpm_coupling).ravel())
    C21 = np.diag(np.asarray(vbpm_coupling).ravel())
    C22 = np.diag(np.asarray(vbpm_gain).ravel())
    return np.block([[C11, C12], [C21, C22]])


def _svd_select_indices(
        S,
        U,
        Vh,
        y,
        J_weighted,
        weights_flat,
        model_orm_flat,
        measured_orm_flat,
        method="threshold",
        svd_threshold=1e-7,
        cut_=None,
        interactive=False,
        show_plot=False,
        iteration_tag="",
        selection_callback=None,
):
    """Return indices Ivec of singular values to keep."""
    if method == "threshold":
        Ivec = np.where(S > svd_threshold * np.max(S))[0]
        print(
        f"[SVD] threshold={svd_threshold:.3e} | "
        f"kept={len(Ivec)}/{len(S)} | "
        f"cut={len(S)-len(Ivec)} | "
        f"smallest kept={S[Ivec[-1]]/S[0]:.3e}"
    )
    elif method == "user_input" and cut_ is not None:
        Ivec = np.arange(min(cut_, len(S)))
    elif method == "interactive" or interactive:
        if selection_callback is not None:
            selected = selection_callback(np.asarray(S).copy(), iteration_tag)
            if selected is None:
                raise RuntimeError("Interactive SVD selection was cancelled.")
            Ivec = np.asarray(selected)
            if Ivec.ndim != 1 or not np.issubdtype(Ivec.dtype, np.integer):
                raise ValueError("Interactive SVD selection must return integer indices.")
            Ivec = np.unique(Ivec.astype(int))
            if not len(Ivec):
                raise ValueError("Interactive SVD selection must keep at least one singular value.")
            if Ivec[0] < 0 or Ivec[-1] >= len(S):
                raise ValueError("Interactive SVD selection contains an out-of-range index.")
        else:
            # Preserve the established terminal workflow for non-GUI callers.
            sv_indices = np.arange(len(S))
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.semilogy(sv_indices, S, '.-')
            plt.xlabel("SV idx")
            plt.ylabel("SV")
            plt.subplot(1, 2, 2)
            plt.plot(sv_indices, S / np.max(S), '.-')
            plt.xlabel("SV idx")
            plt.ylabel("SV/max")
            plt.tight_layout()
            plt.show()
            time.sleep(0.5)
            user = input("Enter indices (e.g. 0:20 or 0,1,2): ")
            if ':' in user:
                a, b = user.split(':')
                Ivec = np.arange(int(a), int(b))
            else:
                Ivec = np.array([int(x.strip()) for x in user.split(',')])
            Ivec = Ivec[Ivec < len(S)]


    elif method == "rank":

        print("Performing rank-based singular value selection...")
        ChiSquareVector = np.full(len(S), np.nan)
        Ivec = None

        for i in reversed(range(1, len(S) + 1)):
            try:
                Amod = U[:, :i] @ np.diag(S[:i])
                b = np.linalg.lstsq(Amod, y, rcond=None)[0]
                b = Vh.T[:, :i] @ b

                Mfit = weights_flat * (J_weighted @ b)
                Mmodelnew = model_orm_flat + Mfit

                chi2 = np.sum(((measured_orm_flat - Mmodelnew) / weights_flat) ** 2) / len(weights_flat)
                ChiSquareVector[i - 1] = chi2

                np.linalg.inv(Amod.T @ Amod)

                Ivec = np.arange(i)
                print(f"Rank-based SVD selected rank is {i}")
                break

            except np.linalg.LinAlgError:
                continue

        if Ivec is None:
            raise RuntimeError("Rank-based selection failed: no stable solution found.")

    if show_plot:
        sv_indices = np.arange(len(S))
        unused = np.setdiff1d(sv_indices, Ivec)

        plt.figure(figsize=(10, 3))

        # used singular values
        plt.semilogy(Ivec, S[Ivec], 'o', color="green", label="Used", markersize=6)

        # cut singular values
        if len(unused):
            plt.semilogy(unused, S[unused], 'o', color="red", label="Cut", markersize=6)

        plt.title("SVD Spectrum", fontsize=12)
        plt.xlabel("Index")
        plt.ylabel("Singular Value")
        plt.legend(fontsize=10)
        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)
        plt.tight_layout()
        plt.show()

    return Ivec


def _prepare_ring_and_rmconfig(
        base_ring, fit_vec, *, fit_list, nHBPM, nVBPM, nHorCOR, nVerCOR,
        quads_ords, quads_tilt_ind, skew_ords, quad_individuals,
        skew_individuals, tilt_individuals, fit_cfg,
        used_bpms_ords, used_cor_ords, CAVords, CMstep, rfStep,
        HCMCoupling, VCMCoupling,
        hbpm_gain, hbpm_coupling, vbpm_coupling, vbpm_gain,
        HCMEnergyShift, VCMEnergyShift, includeDispersion,
        response_matrix_calculator="Linear", Frequency=None, HarmNumber=None, fixedpathlength=False,
):
    """
    Build a *temporary* ring with the trial fit applied, and an RMConfig
    """

    prop = _pack_fit_dict(
        fit_vec, fit_list, nHBPM, nVBPM, nHorCOR, nVerCOR,
        n_quads=len(quads_ords) if quads_ords is not None else 0,
        n_skew=len(skew_ords) if skew_ords is not None else 0,
        n_quads_tilt=len(quads_tilt_ind) if quads_tilt_ind is not None else 0
    )

    # Copy ring and apply trial lattice changes
    import copy
    ring_tmp = copy.deepcopy(base_ring)
    _apply_fit_to_ring(ring_tmp, prop, quads_ords, quads_tilt_ind, skew_ords, quad_individuals,
    skew_individuals,
    tilt_individuals, fit_cfg)

    dkick_H = np.asarray(prop.get('hcor_cal', CMstep[0]), dtype=float).ravel()
    dkick_V = np.asarray(prop.get('vcor_cal', CMstep[1]), dtype=float).ravel()
    dkick = [dkick_H, dkick_V]

    hbpm_gain = prop.get('hbpm_gain', hbpm_gain)
    vbpm_gain = prop.get('vbpm_gain', vbpm_gain)
    hbpm_coupling = prop.get('hbpm_coupling', hbpm_coupling)
    vbpm_coupling = prop.get('vbpm_coupling', vbpm_coupling)

    cfg = RMConfig(
        dkick=dkick,
        bpm_ords=used_bpms_ords,
        cm_ords=used_cor_ords,
        cav_ords=CAVords,
        HCMCoupling=prop.get('hcor_coupling', HCMCoupling),
        VCMCoupling=prop.get('vcor_coupling', VCMCoupling),
        rfStep=float(np.asarray(prop.get('delta_rf', rfStep)).ravel()[0]),
        includeDispersion=includeDispersion,
        calculator=response_matrix_calculator, Frequency=Frequency, HarmNumber=HarmNumber,
        fixedpathlength=fixedpathlength,
    )

    Cmat = _build_C_matrix(
        prop.get('hbpm_gain', hbpm_gain),
        prop.get('hbpm_coupling', hbpm_coupling),
        prop.get('vbpm_coupling', vbpm_coupling),
        prop.get('vbpm_gain', vbpm_gain),
    )

    Hshift = np.asarray(prop.get('HCMEnergyShift', HCMEnergyShift), dtype=float).ravel()
    Vshift = np.asarray(prop.get('VCMEnergyShift', VCMEnergyShift), dtype=float).ravel()

    return ring_tmp, cfg, Cmat, Hshift, Vshift, prop


def _pack_fit_dict(vec, fit_list, nHBPM, nVBPM, nHorCOR, nVerCOR, n_quads, n_skew, n_quads_tilt):
    d = {};
    i = 0
    if 'hbpm_gain' in fit_list: d['hbpm_gain'] = vec[i:i + nHBPM]; i += nHBPM
    if 'hbpm_coupling' in fit_list: d['hbpm_coupling'] = vec[i:i + nHBPM]; i += nHBPM
    if 'vbpm_coupling' in fit_list: d['vbpm_coupling'] = vec[i:i + nVBPM]; i += nVBPM
    if 'vbpm_gain' in fit_list: d['vbpm_gain'] = vec[i:i + nVBPM]; i += nVBPM
    if 'hcor_cal' in fit_list: d['hcor_cal'] = vec[i:i + nHorCOR]; i += nHorCOR
    if 'vcor_cal' in fit_list: d['vcor_cal'] = vec[i:i + nVerCOR]; i += nVerCOR
    if 'hcor_coupling' in fit_list: d['hcor_coupling'] = vec[i:i + nHorCOR]; i += nHorCOR
    if 'vcor_coupling' in fit_list: d['vcor_coupling'] = vec[i:i + nVerCOR]; i += nVerCOR
    if 'HCMEnergyShift' in fit_list: d['HCMEnergyShift'] = vec[i:i + nHorCOR]; i += nHorCOR
    if 'VCMEnergyShift' in fit_list: d['VCMEnergyShift'] = vec[i:i + nVerCOR]; i += nVerCOR
    if 'delta_rf' in fit_list: d['delta_rf'] = vec[i:i + 1];       i += 1
    if 'quads' in fit_list: d['quads'] = vec[i:i + n_quads]; i += n_quads
    if 'skew_quads' in fit_list: d['skew_quads'] = vec[i:i + n_skew];  i += n_skew
    if 'quads_tilt' in fit_list: d['quads_tilt'] = vec[i:i + n_quads_tilt]; i += n_quads_tilt
    return d


def build_full_fit_state(
        *,
        hbpm_gain, vbpm_gain,
        hbpm_coupling, vbpm_coupling,
        HCMCoupling, VCMCoupling,
        HCMEnergyShift, VCMEnergyShift,
        rfStep,
        quads, skew_quads, quads_tilt,
        CMstep
):
    """
    Cumulative LOCO fit state (all parameters, all stages)
    """
    return {
        "hbpm_gain": np.asarray(hbpm_gain).copy(),
        "vbpm_gain": np.asarray(vbpm_gain).copy(),
        "hbpm_coupling": np.asarray(hbpm_coupling).copy(),
        "vbpm_coupling": np.asarray(vbpm_coupling).copy(),
        "hcor_coupling": np.asarray(HCMCoupling).copy(),
        "vcor_coupling": np.asarray(VCMCoupling).copy(),
        "HCMEnergyShift": np.asarray(HCMEnergyShift).copy(),
        "VCMEnergyShift": np.asarray(VCMEnergyShift).copy(),
        "delta_rf": float(rfStep),
        "quads": np.asarray(quads).copy() if quads is not None else None,
        "skew_quads": np.asarray(skew_quads).copy() if skew_quads is not None else None,
        "quads_tilt": np.asarray(quads_tilt).copy() if quads_tilt is not None else None,
        "hcor_cal": np.asarray(CMstep[0]).copy(),
        "vcor_cal": np.asarray(CMstep[1]).copy(),
    }


def _apply_fit_to_ring(ring, fit_dict, quads_ords, quads_tilt_ind, skew_ords, quad_individuals,skew_individuals,tilt_individuals, fit_cfg):
    if 'quads' in fit_dict:
        set_correction(ring, np.asarray(fit_dict['quads']).ravel(),
                       quads_ords, individuals=quad_individuals, block='quads', config=fit_cfg)
    if 'skew_quads' in fit_dict:
        set_correction(ring, np.asarray(fit_dict['skew_quads']).ravel(),
                       skew_ords, individuals=skew_individuals, block='skew_quads', config=fit_cfg)
    if 'quads_tilt' in fit_dict:
        set_correction_tilt(ring, np.asarray(fit_dict['quads_tilt']).ravel(),
                            quads_tilt_ind, individuals=tilt_individuals, config=fit_cfg)


# ----------------------- SOLVERS -----------------------

def solve_step_gn(
        J_weighted, y,
        svd_method, svd_threshold, cut_, show_plot, tag,
        weights_flat, model_orm_flat, measured_orm_flat,
        svd_selection_callback=None,
):
    # Reduced SVD is correct here
    U, S, Vh = np.linalg.svd(J_weighted, full_matrices=False)

    Ivec = _svd_select_indices(
        S,
        U=U,
        Vh=Vh,
        y=y,
        J_weighted=J_weighted,
        weights_flat=weights_flat,
        model_orm_flat=model_orm_flat,
        measured_orm_flat=measured_orm_flat,
        method=svd_method,
        svd_threshold=svd_threshold,
        cut_=cut_,
        show_plot=show_plot,
        iteration_tag=tag,
        selection_callback=svd_selection_callback,
    )

    # GN solution
    b = U[:, Ivec].T @ y
    b = np.diag(1.0 / S[Ivec]) @ b
    fit_results = Vh.T[:, Ivec] @ b

    return fit_results.ravel(), Ivec, S

def solve_step_lm(
        J_weighted, y, weights_flat,
        model_orm_flat, measured_orm_flat,
        scaled=True, Starting_Lambda=1e-3,
        max_lm_lambda=15,
        svd_method='threshold',
        svd_threshold=1e-3,
        cut_=None, show_plot=False, tag="",
        constraint_cfg=None,
        blocks=None,
        fit_list=None,
        param_scale=None,
        svd_selection_callback=None,
):
    """
    Solve one Levenberg-Marquardt step.

    The unconstrained problem is

        min_delta ||J_weighted @ delta - y||^2

    and, when constraints are enabled,

        min_delta (
            ||J_weighted @ delta - y||^2
            + ||G @ delta - yc||^2
        )

    The corresponding normal equations are

        (J.T @ J + G.T @ G) delta
            = J.T @ y + G.T @ yc

    before LM damping is added.
    """

    _require_finite_evaluation(
        J_weighted,
        evaluation="lm_solver_weighted_jacobian",
        calculator="LM",
        iteration=tag or None,
    )
    _require_finite_evaluation(
        y,
        evaluation="lm_solver_residual",
        calculator="LM",
        iteration=tag or None,
    )

    # ============================================================
    # 1. Build constraints
    # ============================================================

    G = None
    yc = None

    if constraint_cfg is not None:
        _, _, G, yc = augment_system_with_constraints(
            J_weighted,
            y,
            blocks,
            fit_list,
            constraint_cfg=constraint_cfg,
            param_scale=param_scale,
        )

    # ============================================================
    # 2. Construct normal equations from measured data
    # ============================================================

    lam = Starting_Lambda

    C_data = J_weighted.T @ J_weighted
    ay = J_weighted.T @ y

    # Start with the data contribution
    C = C_data.copy()

    # ============================================================
    # 3. Add constraint contribution
    # ============================================================

    if G is not None:
        C_constraint = G.T @ G

        C += C_constraint
        ay += G.T @ yc
    else:
        C_constraint = None

    # ============================================================
    # 4. Add LM damping
    # ============================================================

    if scaled:
        C_lm = C + lam * np.diag(np.diag(C))
    else:
        C_lm = C + lam * np.eye(C.shape[0])

    # ============================================================
    # 5. SVD of LM system
    # ============================================================

    Uc, Sc, Vhc = np.linalg.svd(
        C_lm,
        full_matrices=False
    )

    Ivec = _svd_select_indices(
        Sc,
        U=Uc,
        Vh=Vhc,
        y=y,
        J_weighted=J_weighted,
        weights_flat=weights_flat,
        model_orm_flat=model_orm_flat,
        measured_orm_flat=measured_orm_flat,
        method=svd_method,
        svd_threshold=svd_threshold,
        cut_=cut_,
        show_plot=show_plot,
        iteration_tag=tag,
        selection_callback=svd_selection_callback,
    )

   
    # ============================================================
    # 6. Solve constrained LM system
    # ============================================================

    b = Uc[:, Ivec].T @ ay

    b = np.diag(
        1.0 / Sc[Ivec]
    ) @ b

    fit_results = Vhc.T[:, Ivec] @ b

    return fit_results.ravel(), lam, Ivec, Sc

# ----------------------- MASTER pyloco FUNCTION -----------------------

def pyloco(
        ring,
        *,
        algorithm="lm",  # "lm" or "gn"
        nIter=3,
        # indices & number of elements
        used_bpms_ords=None, used_cor_ords=None, quads_ords=None, skew_ords=None, CAVords=None,
        nHBPM=None, nVBPM=None, nHorCOR=None, nVerCOR=None, quads_tilt_ind=None, inetial_fit_parameters=None,
        # measurment data
        orm_measured=None, weights=None, includeDispersion=False,
        measured_eta_x=None, measured_eta_y=None,
        hor_dispersion_weight=1.0, ver_dispersion_weight=1.0,
        # Correctors kicks & RF steps
        # Nominal machine RF settings; rfStep is the excitation separation.
        CMstep=None, rfStep=None, Frequency=None, HarmNumber=None,
        # features
        fit_list=(), quad_individuals=True,
            skew_individuals=True,
            tilt_individuals=True, remove_coupling_=True, orm_terms=None,
        # outliers & normalization
        outlier_rejection=False, sigma_outlier=10,
        apply_normalization=False, normalization_mode='global',
        # SVD selection
        svd_selection_method='threshold', svd_threshold=1e-7, cut_=None,
        show_svd_plot=False,
        svd_selection_callback=None,
        constraint_cfg=None,
        # LM options
        nLMIter=10, Starting_Lambda=1e-3, max_lm_lambda=15, scaled=True,
        # more options
        plot_fit_parameters=False, auto_correct_delta=True,
        fixedpathlength=None, fixedmomentum=False, measured_rf_step=None,
        fit_cfg=None,
        # Jacopians files
        quad_jacobian_file=None,
        skew_jacobian_file=None,
        quads_tilt_jacobian_file=None,
        quad_jacobian_calculator="Numerical",
        skew_jacobian_calculator="Numerical",
        response_matrix_calculator="Linear",
        analytical_thick_quadrupole=True,
        analytical_thick_steerers=False,
        analytical_verbose=False,
        analytical_use_mp=False,
        analytical_formula_use_mp=None,
        analytical_formula_workers=None,
        analytical_dispersion_use_mp=None,
        analytical_dispersion_workers=None,
        analytical_implementation="vectorized",
        analytical_dispersion_calculator=None,
        analytical_dispersion_worker="legacy_full_orm",
        analytical_dispersion_difference="central",
        analytical_thick_skew=True,
        analytical_skew_thick_steerers=False,
        analytical_skew_verbose=False,
        analytical_skew_use_mp=False,
        skew_analytical_formula_use_mp=None,
        skew_analytical_formula_workers=None,
        skew_analytical_dispersion_use_mp=None,
        skew_analytical_dispersion_workers=None,
        skew_analytical_implementation="vectorized",
        skew_analytical_dispersion_calculator=None,
        skew_analytical_dispersion_worker="legacy_full_orm",
        skew_analytical_dispersion_difference="central",
        force_recompute=True,
        # Fit multi stage
        continue_from_previous=False,
        previous_fit_results=None,
        previous_fit_dict=None,
        previous_ring=None,
        calculate_delta_chi2=False,
        initial_model_orm_callback=None,
        initial_chi2_callback=None,
        initial_state_callback=None,
        iteration_metrics_callback=None,
        calculator_trace_callback=None,
        jacobian_callback=None,
        cancel_callback=None,
        progress_callback=None,
        analytical_timing_callback=None,
        skew_analytical_timing_callback=None,
        output_dir='output',
        save_jacobians=False,

):
    """Fit the lattice model to measured orbit and RF responses.

    The lattice is the only positional argument. The nominal machine RF
    settings are keyword-only: ``Frequency`` is in Hz and ``HarmNumber`` is a
    positive integer. An omitted or None value uses the corresponding
    ``fixed_parameters`` value at fit entry. Explicit values take precedence
    independently, and workers receive the same resolved settings as the fit.

    ``rfStep`` is the signed full RF excitation separation in Hz. Fitting or
    resuming ``delta_rf`` can change this separation while leaving the nominal
    machine settings unchanged. The optional measured_rf_step preserves the
    original measurement separation when the starting model uses another step.

    Omitted fixedpathlength retains the historical fixed-momentum baseline.
    Explicit True requires a 4D Linear or Analytical model with numerical
    lattice Jacobians and no fitted corrector-energy shifts. The legacy
    fixedmomentum keyword remains accepted; the fit list selects energy shifts.
    Recompute cached Jacobians generated with different longitudinal or RF
    settings, including caches from versions that omitted this flag.
    """
    Frequency, HarmNumber = _resolve_rf_parameters(Frequency, HarmNumber)

    fixedpathlength = bool(fixedpathlength)
    measured_rf_step = rfStep if measured_rf_step is None else measured_rf_step
    if rfStep is None and not includeDispersion and "delta_rf" not in fit_list:
        # Keep a numeric slot in the legacy cumulative fit result.
        rfStep = fixed_parameters.rfstep
    orm_terms = normalize_orm_terms(orm_terms, remove_coupling_)
    # Compatibility boolean remains available to the historical code paths;
    # every reduced objective now uses the explicit index mask below.
    filter_orm_terms = orm_terms != "full"
    analytical_implementation = _normalize_analytical_implementation(
        analytical_implementation
    )
    skew_analytical_implementation = _normalize_skew_analytical_implementation(
        skew_analytical_implementation
    )
    analytical_dispersion_calculator = _normalize_analytical_dispersion_calculator(
        analytical_dispersion_calculator,
        fallback=_calculator_execution_plan(
            response_matrix_calculator, quad_jacobian_calculator
        )["response_matrix_calculator"],
    )
    skew_analytical_dispersion_calculator = _normalize_analytical_dispersion_calculator(
        skew_analytical_dispersion_calculator,
        fallback=_calculator_execution_plan(
            response_matrix_calculator, quad_jacobian_calculator
        )["response_matrix_calculator"],
    )
    skew_analytical_dispersion_worker = _normalize_skew_dispersion_worker(
        skew_analytical_dispersion_worker
    )
    progress = _WorkflowProgressReporter(progress_callback, nIter)
    progress.emit(
        "initialization", 0.0, "Initializing LOCO fit and validating configuration."
    )

    calculator_plan = _calculator_execution_plan(
        response_matrix_calculator, quad_jacobian_calculator
    )
    response_matrix_calculator = calculator_plan["response_matrix_calculator"]
    _validate_longitudinal_fit(ring, fixedpathlength, response_matrix_calculator, fit_list,
                               quad_jacobian_calculator, skew_jacobian_calculator)
    if (
        str(response_matrix_calculator).strip().lower() == "analytical"
        and orm_terms != "diagonal"
    ):
        raise ValueError(
            "The Analytical response calculator is an uncoupled transverse "
            "model and supports only diagonal ORM terms (XX, YY). Select the "
            "Linear calculator for full or off-diagonal ORM fitting."
        )
    _trace_calculator(
        calculator_trace_callback, "calculator_configuration", calculator_plan
    )
    progress.emit(
        "model_preparation", 0.02,
        "Preparing model, fit parameters, and response-matrix configuration.",
    )
    _raise_if_cancelled(cancel_callback)

    if fit_cfg is None:
        fit_cfg = FitInitConfig(fit_list=fit_list, CMstep=CMstep, rfStep=rfStep,
                                individuals=quad_individuals)
    if tuple(_cfg_get(fit_cfg, "block_order", None) or BLOCK_ORDER) != BLOCK_ORDER:
        raise ValueError("pyloco requires the canonical FitInitConfig.block_order.")
    def magnetic_ordinals(name, ords, individuals, calculator):
        if ords is None or (not continue_from_previous and name not in fit_list):
            return []
        if name not in fit_list:
            return ords  # Preserve continuation's existing input handling.
        if individuals:
            ords = [i for selection in ords for i in _family_members(selection)]
        else:
            ords = [_family_members(group) for group in ords]
        if not continue_from_previous and str(calculator).strip().lower() == "analytical":
            attr, index = _resolve_attr_for_block_read(name, fit_cfg)
            allowed = (("PolynomB", 1), ("K", None), ("K", 1)) if name == "quads" else (("PolynomA", 1),)
            if (attr, index) not in allowed:
                expected = "PolynomB[1] or K" if name == "quads" else "PolynomA[1]"
                raise ValueError(f"Analytical {name} Jacobian requires {expected}; got {attr}[{index}].")
            if name == "skew_quads":
                indices = ords if individuals else [i for group in ords for i in group]
                for i in indices:
                    element = ring[i]
                    if any(not np.allclose(getattr(element, field, np.eye(6)), np.eye(6), rtol=0, atol=1e-14)
                           for field in ("R1", "R2")):
                        raise ValueError("Analytical skew Jacobian does not support rotated skew quadrupoles.")
        return ords

    quads_ords = magnetic_ordinals("quads", quads_ords, quad_individuals, quad_jacobian_calculator)
    skew_ords = magnetic_ordinals("skew_quads", skew_ords, skew_individuals, skew_jacobian_calculator)
    if CMstep is not None:
        CMstep = [np.asarray(step, dtype=float).copy() for step in CMstep]
    if continue_from_previous:
        if previous_ring is None and previous_fit_dict is None and previous_fit_results is None:
            raise ValueError(
                "continue_from_previous requires previous_ring, previous_fit_dict, "
                "or previous_fit_results"
            )
        # Activate the fitted lattice before constructing lattice-backed
        # initial parameters (quadrupoles, skews, and tilts).
        if previous_ring is not None:
            ring = previous_ring
        if isinstance(previous_fit_dict, np.ndarray) and previous_fit_dict.shape == ():
            previous_fit_dict = previous_fit_dict.item()


    hbpm_gain = np.ones(nHBPM)
    vbpm_gain = np.ones(nVBPM)
    hbpm_coupling = np.zeros(nHBPM)
    vbpm_coupling = np.zeros(nVBPM)
    HCMEnergyShift = np.zeros(nHorCOR)
    VCMEnergyShift = np.zeros(nVerCOR)
    HCMCoupling = np.zeros(nHorCOR)
    VCMCoupling = np.zeros(nVerCOR)

    deltaqt = np.zeros(len(quads_tilt_ind)) if ('quads_tilt' in fit_list) else None

    # The public production interface accepts the pure ORM and separate RF
    # response vectors.  Normalize that representation once, without asking
    # drivers to append the dispersion column themselves.
    orm_measured = _canonicalize_measured_response(
        orm_measured, measured_eta_x, measured_eta_y,
        nHBPM=nHBPM, nVBPM=nVBPM,
        nHorCOR=nHorCOR, nVerCOR=nVerCOR,
        include_dispersion=includeDispersion,
    )


    quads_fit = _initial_values_for_block(
        ring, quads_ords, block="quads", individuals=quad_individuals, config=fit_cfg,
    )
    skew_quads_fit = _initial_values_for_block(
        ring, skew_ords, block="skew_quads", individuals=skew_individuals, config=fit_cfg,
    )

    iOut_coupled_persistent = np.array([], dtype=int)
    iNoCoupling_chi_persistent = np.array([], dtype=int)
    chi2_history = []

    # --- Resume from previous fit if requested ---
    if continue_from_previous:
        print("[pyloco] Continuing from previous iteration set...")
        if previous_fit_results is not None:
            current_fit_parameters = np.asarray(previous_fit_results[-1]).copy()
        if previous_fit_dict is not None and len(previous_fit_dict) > 0:
            last_fit = last_by_sorted_key(previous_fit_dict)
            # Restore key parameters
            hbpm_gain = last_fit.get("hbpm_gain", hbpm_gain)
            vbpm_gain = last_fit.get("vbpm_gain", vbpm_gain)
            hbpm_coupling = last_fit.get("hbpm_coupling", hbpm_coupling)
            vbpm_coupling = last_fit.get("vbpm_coupling", vbpm_coupling)
            HCMCoupling = last_fit.get("hcor_coupling", HCMCoupling)
            VCMCoupling = last_fit.get("vcor_coupling", VCMCoupling)
            HCMEnergyShift = last_fit.get("HCMEnergyShift", HCMEnergyShift)
            VCMEnergyShift = last_fit.get("VCMEnergyShift", VCMEnergyShift)
            if "delta_rf" in last_fit:
                rfStep = float(np.asarray(last_fit["delta_rf"]).ravel()[0])
            if "quads_tilt" in last_fit:
                deltaqt = np.asarray(last_fit["quads_tilt"]).ravel()
            if 'hcor_cal' in last_fit:
                CMstep[0] = np.asarray(last_fit['hcor_cal']).ravel()
            if 'vcor_cal' in last_fit:
                CMstep[1] = np.asarray(last_fit['vcor_cal']).ravel()
            if 'quads' in last_fit:
                quads_fit = np.asarray(last_fit['quads']).ravel()
            if 'skew_quads' in last_fit:
                skew_quads_fit = np.asarray(last_fit['skew_quads']).ravel()
            if previous_ring is None:
                _apply_fit_to_ring(
                    ring, last_fit, quads_ords, quads_tilt_ind, skew_ords,
                    quad_individuals, skew_individuals, tilt_individuals, fit_cfg,
                )

    if continue_from_previous and previous_ring is not None:
        _validate_longitudinal_fit(ring, fixedpathlength, response_matrix_calculator, fit_list,
                                   quad_jacobian_calculator, skew_jacobian_calculator)
    energy_shift_dispersion = None
    if {"HCMEnergyShift", "VCMEnergyShift"}.intersection(fit_list):
        if measured_rf_step is None or not np.isfinite(measured_rf_step) or measured_rf_step == 0:
            raise ValueError("Corrector-energy shifts require a finite, nonzero measured RF step.")
        x = np.asarray(measured_eta_x, dtype=float)
        y = np.asarray(measured_eta_y, dtype=float)
        if x.shape != (nHBPM,) or y.shape != (nVBPM,) or not np.all(np.isfinite(np.r_[x, y])):
            raise ValueError("Corrector-energy shifts require finite measured RF vectors in BPM order.")
        # Freeze the measured dispersion conversion for the fit, independent of
        # model optics and any trial or resumed RF excitation separation.
        energy_shift_dispersion = -get_mcf(ring) * Frequency / measured_rf_step * np.r_[x, y]
        if "HCMEnergyShift" not in fit_list:
            HCMEnergyShift = np.zeros(nHorCOR)
        if "VCMEnergyShift" not in fit_list:
            VCMEnergyShift = np.zeros(nVerCOR)

    # Preserve dictionary-resume precedence. Resume reconciliation is separate
    # from the fresh-fit initialization and physical synchronization below.
    resume_dictionary = continue_from_previous and bool(previous_fit_dict)
    inetial_fit_parameters, blocks = build_initial_fit_parameters(
        ring=ring, fit_list=fit_list,
        nHBPM=nHBPM, nVBPM=nVBPM, nHorCOR=nHorCOR, nVerCOR=nVerCOR,
        quads_ords=quads_ords, skew_ords=skew_ords, quads_tilt=quads_tilt_ind,
        CMstep=CMstep, rfStep=rfStep, quad_individuals=quad_individuals,
        skew_individuals=skew_individuals, tilt_individuals=tilt_individuals,
        config=fit_cfg, _initial_vector=None if resume_dictionary else inetial_fit_parameters,
    )
    missing = set(fit_list) - blocks.keys()
    if missing:
        raise ValueError(f"No parameters available for selected blocks: {', '.join(sorted(missing))}.")
    if resume_dictionary:
        last_fit = last_by_sorted_key(previous_fit_dict)
        for key, sl in blocks.items():
            if key in last_fit:
                arr = np.asarray(last_fit[key], dtype=float).ravel()
                expected = sl.stop - sl.start
                if arr.size != expected or not np.isfinite(arr).all():
                    raise ValueError(f"Previous block {key!r} must contain {expected} finite values.")
                inetial_fit_parameters[sl] = arr

    if (continue_from_previous and previous_fit_results is not None
            and not previous_fit_dict and inetial_fit_parameters is not None):
        previous_vector = np.asarray(previous_fit_results[-1]).ravel()
        expected = np.asarray(inetial_fit_parameters).size
        if previous_vector.size != expected:
            raise ValueError(
                "The previous fit vector does not match the current fit list; "
                "provide previous_fit_dict to resume across different fit lists"
            )
        inetial_fit_parameters = previous_vector.copy()

    current_fit_parameters = inetial_fit_parameters.copy()

    if constraint_cfg is not None:
        _preflight_constraint_configuration(
            current_fit_parameters.size, blocks, fit_list, constraint_cfg
        )

    if not continue_from_previous:
        # Tilt still uses its existing initialization until its transform and
        # derivative semantics can be changed together.
        physical = build_full_fit_state(
            hbpm_gain=hbpm_gain, vbpm_gain=vbpm_gain,
            hbpm_coupling=hbpm_coupling, vbpm_coupling=vbpm_coupling,
            HCMCoupling=HCMCoupling, VCMCoupling=VCMCoupling,
            HCMEnergyShift=HCMEnergyShift, VCMEnergyShift=VCMEnergyShift,
            rfStep=np.nan if rfStep is None else rfStep, quads=quads_fit, skew_quads=skew_quads_fit,
            quads_tilt=deltaqt, CMstep=CMstep,
        )
        initial = {
            name: current_fit_parameters[span]
            for name, span in blocks.items() if name != "quads_tilt"
        }
        changed = {
            name: values for name, values in initial.items()
            if not np.array_equal(values, np.atleast_1d(physical[name]))
        }
        magnetic = {}
        magnetic_changes = {}
        fields = set()
        for name, ords, individuals in (
            ("quads", quads_ords, quad_individuals),
            ("skew_quads", skew_ords, skew_individuals),
        ):
            if name not in initial:
                continue
            attr, index = _resolve_attr_for_block_read(name, fit_cfg)
            field = {"K": ("PolynomB", 1), "Ks": ("PolynomA", 1)}.get(attr, (attr, index))
            groups = ([i] for i in ords) if individuals else ords
            for parameter, (group, value) in enumerate(zip(groups, initial[name])):
                members = [(int(i), *field) for i in group]
                if not members or len(set(members)) != len(members) or fields.intersection(members):
                    raise ValueError(f"Empty or overlapping magnetic parameter group in {name}: {members}.")
                fields.update(members)
                for i in group:
                    old = _get_attr_scalar(ring[int(i)], attr, index)
                    if old != value:
                        magnetic[name] = initial[name]
                        magnetic_changes.setdefault(name, []).append((parameter, i, field, old, value))
        changed.update(magnetic)
        if magnetic:
            # LM has always left the caller's lattice untouched. GN still
            # updates the supplied lattice in place, including its initial state.
            if algorithm.lower() == "lm":
                ring = copy.deepcopy(ring)
            _apply_fit_to_ring(
                ring, magnetic, quads_ords, quads_tilt_ind, skew_ords,
                quad_individuals, skew_individuals, tilt_individuals, fit_cfg,
            )

        quads_fit = initial.get("quads", quads_fit)
        skew_quads_fit = initial.get("skew_quads", skew_quads_fit)
        hbpm_gain = initial.get("hbpm_gain", hbpm_gain)
        vbpm_gain = initial.get("vbpm_gain", vbpm_gain)
        hbpm_coupling = initial.get("hbpm_coupling", hbpm_coupling)
        vbpm_coupling = initial.get("vbpm_coupling", vbpm_coupling)
        CMstep = [initial.get("hcor_cal", CMstep[0]), initial.get("vcor_cal", CMstep[1])]
        HCMCoupling = initial.get("hcor_coupling", HCMCoupling)
        VCMCoupling = initial.get("vcor_coupling", VCMCoupling)
        HCMEnergyShift = initial.get("HCMEnergyShift", HCMEnergyShift)
        VCMEnergyShift = initial.get("VCMEnergyShift", VCMEnergyShift)
        if "delta_rf" in initial:
            rfStep = float(initial["delta_rf"][0])
        if changed:
            labels = {
                "hbpm_gain": ("Horizontal BPM gains", "dimensionless"),
                "vbpm_gain": ("Vertical BPM gains", "dimensionless"),
                "hbpm_coupling": ("Horizontal BPM mixing", "dimensionless"),
                "vbpm_coupling": ("Vertical BPM mixing", "dimensionless"),
                "hcor_cal": ("Horizontal corrector calibration", "rad"),
                "vcor_cal": ("Vertical corrector calibration", "rad"),
                "hcor_coupling": ("Horizontal corrector mixing", "dimensionless"),
                "vcor_coupling": ("Vertical corrector mixing", "dimensionless"),
                "HCMEnergyShift": ("Horizontal corrector energy shifts", "relative momentum"),
                "VCMEnergyShift": ("Vertical corrector energy shifts", "relative momentum"),
                "delta_rf": ("Model RF excitation separation", "Hz"),
                "quads": ("Normal quadrupole strengths", None),
                "skew_quads": ("Skew quadrupole strengths", None),
            }
            lines = [
                "[pyLOCO] Initial model preparation:",
                "The specified initial fitting parameters differ from the current model values:",
            ]
            for name, values in changed.items():
                label, unit = labels[name]
                if name in magnetic_changes:
                    entries = magnetic_changes[name]
                    count = len({entry[0] for entry in entries})
                    suffix = f"; {len(entries)} affected lattice elements"
                    if LOGGER.isEnabledFor(logging.DEBUG):
                        for _, i, (attr, index), old, new in entries[:12]:
                            element = ring[i]
                            unit = (f"m^-{index + int(element.Length > 0)}"
                                    if attr in ("PolynomA", "PolynomB") else "native attribute units")
                            LOGGER.debug("Initial %s: %s (ordinal %s) %s[%s]: %s -> %s %s",
                                         name, element.FamName, i, attr, index, old, new, unit)
                else:
                    old = np.atleast_1d(physical[name])
                    indices = np.flatnonzero(old != values)
                    count, suffix = len(indices), ""
                    if LOGGER.isEnabledFor(logging.DEBUG):
                        if "bpm" in name:
                            ordinals = used_bpms_ords
                        elif name.startswith(("hcor", "HCM")):
                            ordinals = used_cor_ords[0]
                        elif name.startswith(("vcor", "VCM")):
                            ordinals = used_cor_ords[1]
                        else:
                            ordinals = None
                        for i in indices[:12]:
                            identity = (f"{ring[ordinals[i]].FamName} (ordinal {ordinals[i]})"
                                        if ordinals is not None else "RF excitation")
                            LOGGER.debug("Initial %s: %s: %s -> %s %s", name, identity, old[i], values[i], unit)
                lines.append(f"- {label} ({name}): {count} changed fitting parameters{suffix}")
            lines.extend((
                "The working model has been updated before calculating the first model ORM, residual and Jacobian.",
                "The measured ORM and measurement excitation steps remain unchanged.",
            ))
            message = "\n".join(lines)
            print(message)
            progress.emit("model_preparation", 0.02, message)

    p_initial = inetial_fit_parameters.copy()
    delta_chi2_history = []
    group_delta_history = []

    # histories
    fit_results_all = []
    fit_dict_all = {}

    # ------- Outer iterations -------
    iterations_started = time.perf_counter()
    for it in range(nIter):
        _raise_if_cancelled(cancel_callback)
        iteration = it + 1
        iteration_started = time.perf_counter()
        trial_orm_seconds = 0.0
        print(f"\n==== Iteration {it + 1}/{nIter} – {algorithm.upper()} ====")
        # --- 1) ORM model ---
        progress.emit(
            "model_calculation",
            progress.iteration_fraction(iteration, 0.0),
            f"Calculating {response_matrix_calculator} response matrix.",
            iteration=iteration,
        )
        cfg = RMConfig(dkick=CMstep, bpm_ords=used_bpms_ords, cm_ords=used_cor_ords,
                       cav_ords=CAVords,
                       HCMCoupling=HCMCoupling, VCMCoupling=VCMCoupling, rfStep=rfStep,
                       includeDispersion=includeDispersion,
                       calculator=response_matrix_calculator, Frequency=Frequency, HarmNumber=HarmNumber,
                       fixedpathlength=fixedpathlength)
        orm_started = time.perf_counter()
        _trace_calculator(calculator_trace_callback, "main_model_orm", cfg.calculator)
        orm_model = response_matrix(ring, config=cfg)
        _raise_if_cancelled(cancel_callback)
        model_orm_seconds = time.perf_counter() - orm_started

        Cmat = _build_C_matrix(hbpm_gain, hbpm_coupling, vbpm_coupling, vbpm_gain)
        orm_model = Cmat @ orm_model

        # --- 2) Jacobian ---
        include_quads = ('quads' in fit_list)
        include_skew = ('skew_quads' in fit_list)
        include_quads_tilt = ('quads_tilt' in fit_list)
        include_bpm_gain = ('hbpm_gain' in fit_list) or ('vbpm_gain' in fit_list)
        include_cor_kick = ('hcor_cal' in fit_list) or ('vcor_cal' in fit_list)
        include_cor_coupling = ('hcor_coupling' in fit_list) or ('vcor_coupling' in fit_list)
        include_bpm_coupling = ('hbpm_coupling' in fit_list) or ('vbpm_coupling' in fit_list)
        include_HCMEnergyShift = ('HCMEnergyShift' in fit_list)
        include_VCMEnergyShift = ('VCMEnergyShift' in fit_list)
        include_delta_RF = ('delta_rf' in fit_list)

        jacobian_parts = []
        if include_quads:
            normal_description = f"{str(quad_jacobian_calculator).lower()} quadrupole"
            if str(quad_jacobian_calculator).strip().lower() == "analytical":
                normal_description += f" ({analytical_implementation})"
            jacobian_parts.append(normal_description)
        if include_skew:
            skew_description = f"{str(skew_jacobian_calculator).lower()} skew-quadrupole"
            if str(skew_jacobian_calculator).strip().lower() == "analytical":
                skew_description += f" ({skew_analytical_implementation})"
            jacobian_parts.append(skew_description)
        jacobian_description = " and ".join(jacobian_parts) or "configured"
        progress.emit(
            "jacobian_calculation",
            progress.iteration_fraction(iteration, 0.15),
            f"Computing {jacobian_description} Jacobian.",
            iteration=iteration,
        )

        jacobian_started = time.perf_counter()

        def analytical_progress(plane, done, total):
            elapsed = time.perf_counter() - jacobian_started
            parameter_fraction = float(done) / max(1, int(total))
            progress.emit(
                "jacobian_calculation",
                progress.iteration_fraction(iteration, 0.15 + 0.55 * parameter_fraction),
                f"Jacobian ({plane}): {done} / {total} "
                f"parameters, elapsed {elapsed:.1f} s.",
                iteration=iteration,
                parameter_block=str(plane),
                parameters_done=int(done),
                parameters_total=int(total),
            )

        Jfull, dq, dskew, dtilt = compute_jacobian(
            ring, C_model=orm_model, dkick=CMstep,
            bpm_indexes=used_bpms_ords, CMords=used_cor_ords, quads_ind=quads_ords,
            nHorCOR=nHorCOR, nVerCOR=nVerCOR, nHBPM=nHBPM, nVBPM=nVBPM,
            C=Cmat, CAVords=CAVords,
            dk=fixed_parameters.dk,
            skew_ind=skew_ords, quads_tilt_ind=quads_tilt_ind,
            includeDispersion=includeDispersion,
            quad_individuals=quad_individuals,
            skew_individuals=skew_individuals,
            tilt_individuals=tilt_individuals,
            delta_skew_=fixed_parameters.delta_skew,
            delta_q_tilt=getattr(fixed_parameters, "delta_q_tilt", 1e-6),
            include_quads=include_quads,
            include_skew=include_skew,
            include_bpm_gain=include_bpm_gain,
            include_cor_kick=include_cor_kick,
            include_cor_coupling=include_cor_coupling,
            include_quads_tilt=include_quads_tilt,
            include_bpm_coupling=include_bpm_coupling,
            include_delta_RF_frequency=include_delta_RF,
            include_HCMEnergyShift=include_HCMEnergyShift,
            include_VCMEnergyShift=include_VCMEnergyShift,
            rf_step=rfStep,
            auto_correct_delta=auto_correct_delta,
            VCMCoupling=VCMCoupling, HCMCoupling=HCMCoupling,
            measured_eta_x=measured_eta_x, measured_eta_y=measured_eta_y,
            quads_tilt_fit=(deltaqt if deltaqt is not None else None),
            fit_cfg=fit_cfg,
            Frequency=Frequency,
            iteration=it + 1,
            quad_jacobian_file=quad_jacobian_file,
            skew_jacobian_file=skew_jacobian_file,
            quad_jacobian_calculator=quad_jacobian_calculator,
            skew_jacobian_calculator=skew_jacobian_calculator,
            analytical_thick_quadrupole=analytical_thick_quadrupole,
            analytical_thick_steerers=analytical_thick_steerers,
            analytical_verbose=analytical_verbose,
            analytical_use_mp=analytical_use_mp,
            analytical_formula_use_mp=analytical_formula_use_mp,
            analytical_formula_workers=analytical_formula_workers,
            analytical_dispersion_use_mp=analytical_dispersion_use_mp,
            analytical_dispersion_workers=analytical_dispersion_workers,
            analytical_implementation=analytical_implementation,
            analytical_dispersion_calculator=analytical_dispersion_calculator,
            analytical_dispersion_worker=analytical_dispersion_worker,
            analytical_dispersion_difference=analytical_dispersion_difference,
            analytical_thick_skew=analytical_thick_skew,
            analytical_skew_thick_steerers=analytical_skew_thick_steerers,
            analytical_skew_verbose=analytical_skew_verbose,
            analytical_skew_use_mp=analytical_skew_use_mp,
            skew_analytical_formula_use_mp=skew_analytical_formula_use_mp,
            skew_analytical_formula_workers=skew_analytical_formula_workers,
            skew_analytical_dispersion_use_mp=skew_analytical_dispersion_use_mp,
            skew_analytical_dispersion_workers=skew_analytical_dispersion_workers,
            skew_analytical_implementation=skew_analytical_implementation,
            skew_analytical_dispersion_calculator=skew_analytical_dispersion_calculator,
            skew_analytical_dispersion_worker=skew_analytical_dispersion_worker,
            skew_analytical_dispersion_difference=skew_analytical_dispersion_difference,
            response_matrix_calculator=response_matrix_calculator,
            calculator_trace_callback=calculator_trace_callback,
            cancel_callback=cancel_callback,
            analytical_progress_callback=analytical_progress,
            analytical_timing_callback=analytical_timing_callback,
            skew_analytical_timing_callback=skew_analytical_timing_callback,
            quads_tilt_jacobian_file=quads_tilt_jacobian_file,
            force_recompute=force_recompute,
            output_dir=output_dir,
            save_jacobians=save_jacobians, HarmNumber=HarmNumber,
            fixedpathlength=fixedpathlength, energy_shift_dispersion=energy_shift_dispersion,


        )
        _raise_if_cancelled(cancel_callback)
        jacobian_seconds = time.perf_counter() - jacobian_started


        _apply_corrector_energy_shifts(orm_model, energy_shift_dispersion, HCMEnergyShift, VCMEnergyShift)

        # --- 3) Flatten, weights, optional coupling removal/outliers ---
        weights_flat_, weights_flat_chi_ = weight_matrix(weights, includeDispersion,
                                                         hor_dispersion_weight, ver_dispersion_weight,
                                                         nHBPM, nVBPM, nHorCOR, nVerCOR)
        if it == 0 and initial_model_orm_callback is not None:
            initial_model_orm_callback(orm_model.copy())

        y_meas_ = orm_measured.reshape(-1, 1, order="F")
        y_model_ = orm_model.reshape(-1, 1, order="F")
        J_ = Jfull.transpose(1, 2, 0).reshape(-1, Jfull.shape[0], order="F")
        progress.emit(
            "solver_preparation",
            progress.iteration_fraction(iteration, 0.62),
            "Preparing weighted Jacobian, constraints, outliers, and SVD system.",
            iteration=iteration,
        )
        _validate_loco_system_dimensions(
            y_meas_, y_model_, weights_flat_, J_,
            nHBPM=nHBPM, nVBPM=nVBPM,
            nHorCOR=nHorCOR, nVerCOR=nVerCOR,
            include_dispersion=includeDispersion,
        )
        if jacobian_callback is not None:
            # The callback decides whether it needs to retain the full matrix.
            # Passing another unconditional copy here can add hundreds of MB
            # for full-machine fits while the solver already owns J_.
            jacobian_callback(J_, iteration=it + 1)



        iNoCoupling, iNoCoupling_chi, nBPM = build_orm_term_indices(
            nHBPM, nVBPM, nHorCOR, nVerCOR, includeDispersion, orm_terms
        )
        if filter_orm_terms:
            y_meas, y_model, weights_flat, J, iNoCoupling, iNoCoupling_chi = select_orm_terms(
                y_meas_, y_model_, weights_flat_, J_,
                nHBPM, nVBPM, nHorCOR, nVerCOR, includeDispersion, orm_terms
            )


        else:
            y_meas = y_meas_
            y_model = y_model_
            weights_flat = weights_flat_
            J = J_


        Jw = J / weights_flat
        y = (y_meas - y_model) / weights_flat


        # ------------------------------------------------------------
        # Consentrain
        # ------------------------------------------------------------

        #if constraint_cfg is not None:
        #    Jw, y = augment_system_with_constraints(
        #        Jw, y, blocks, fit_list,
        #        constraint_cfg=constraint_cfg,
        #    )

        # ------------------------------------------------------------
        # Apply outliers BEFORE computing chi2_before
        # ------------------------------------------------------------

        keep_mask_reduced = slice(None)
        iOut_coupled = np.array([], dtype=int)

        if outlier_rejection:
            r = (y_meas - y_model).ravel()

            # ----- First test -----
            m, s = np.mean(r), np.std(r, ddof=1)
            i1 = np.where(np.abs(r - m) > sigma_outlier * s)[0]
            j1 = np.where(np.abs(r - m) <= sigma_outlier * s)[0]

            # ----- Second test -----
            r2 = r[j1]
            m2, s2 = np.mean(r2), np.std(r2, ddof=1)
            i2 = np.where(np.abs(r2 - m2) > sigma_outlier * s2)[0]

            out_reduced = np.sort(np.concatenate([i1, j1[i2]]))

            if out_reduced.size == 0:
                print("   No outliers in the data set.")
            else:
                print(
                    f"   std(Model-Measurement) = {1000 * np.std(y_meas - y_model):.6f} mm "
                    "(with outliers)"
                )

                print(
                    f"   {out_reduced.size} outliers removed out of {r.size} points "
                    f"(> {sigma_outlier} sigma) "
                    f"({len(i1)} first test + {len(i2)} second test)."
                )

                # ----- Build keep mask -----
                keep = np.ones(r.size, dtype=bool)
                keep[out_reduced] = False

                # ----- Apply reduction -----
                y_meas = y_meas[keep]
                y_model = y_model[keep]
                weights_flat = weights_flat[keep, :]
                J = J[keep, :]
                # Map reduced outliers -> coupled indices for chi^2
                n_total = y_meas_.size  # full coupled length
                if filter_orm_terms:
                    iOut_coupled = reduced_outliers_to_coupled(out_reduced, iNoCoupling_chi, n_total)
                else:
                    iOut_coupled = out_reduced.copy()
                Jw = J / weights_flat
                y = (y_meas - y_model) / weights_flat





        if 'delta_rf' in fit_list:
            Jw, rf_norm_factors = rf_normalization(ring,
                                                   Jw, y_model, weights_flat,
                                                   nHBPM, nVBPM, nHorCOR, nVerCOR, CMstep,
                                                   fit_list, quads_ords, quads_tilt_ind, skew_ords, rfStep
                                                   )

        if apply_normalization == True:
            if normalization_mode == 'global':
                Jw, norm_factors = normalize_jacobian_global(Jw, y_model, weights_flat)
            else:
                Jw, norm_factors = normalize_jacobian_componentwise(
                    ring, Jw, y_model, weights_flat, nHBPM, nVBPM, nHorCOR, nVerCOR, CMstep,
                    fit_list, quads_ords, quads_tilt_ind, skew_ords,
                    measured_rf_step, Frequency=Frequency
                )
        else:
            norm_factors = None

        if it == 0:
            iOut_coupled_persistent = iOut_coupled.copy()
            iNoCoupling_chi_persistent = iNoCoupling_chi.copy()

        chi2_before = compute_chi_squared_(
            Mmeas=y_meas_,
            Mmodel=y_model_,
            Mstd=weights_flat_chi_,
            nHBPM=nHBPM, nVBPM=nVBPM, nHorCOR=nHorCOR, nVerCOR=nVerCOR,
            include_dispersion=includeDispersion,
            remove_coupling_=filter_orm_terms, iNoCoupling=iNoCoupling_chi_persistent,
            iOutliers=iOut_coupled_persistent,
            n_fit_parameters=J_
        )
        print(f"Initial Chi²: {chi2_before:.4e}")
        if it == 0 and initial_chi2_callback is not None:
            initial_chi2_callback(float(chi2_before))
        if it == 0 and initial_state_callback is not None:
            initial_state_callback({
                "iteration": 0,
                "chi2_before": float(chi2_before),
                "chi2_after": float(chi2_before),
                "fit_parameters": np.asarray(current_fit_parameters, dtype=float).copy(),
                "blocks": blocks,
                "ring": copy.deepcopy(ring),
                "orm_model": np.asarray(orm_model, dtype=float).copy(),
            })


        if it == 0 and save_jacobians:
            full_path = Path(output_dir) / "jacobians" / "full"
            full_path.mkdir(parents=True, exist_ok=True)

            np.save(full_path / "J_fit_filtered.npy", J)
            np.save(full_path / "Jw_solver.npy", Jw)
            np.save(full_path / "weights_fit.npy", weights_flat)
            np.save(full_path / "residual_weighted.npy", y)

            if norm_factors is not None:
                np.save(
                    full_path / "normalization_factors.npy",
                    np.asarray(norm_factors)
                )

            print("\n========== FULL SOLVER JACOBIAN ==========")
            print("Jfull 3D :", Jfull.shape)
            print("J raw    :", J_.shape)
            print("J fit    :", J.shape)
            print("Jw solver:", Jw.shape)
            print("==========================================\n")
            import json

            blocks_serializable = {
                name: {
                    "start": int(sl.start),
                    "stop": int(sl.stop),
                    "size": int(sl.stop - sl.start),
                }
                for name, sl in blocks.items()
            }

            with open(full_path / "parameter_blocks.json", "w") as f:
                json.dump(blocks_serializable, f, indent=2)

            print("\nParameter blocks:")
            for name, info in blocks_serializable.items():
                print(
                    f"{name:20s} "
                    f"{info['start']:4d}:{info['stop']:4d} "
                    f"({info['size']:4d})"
                )

        if algorithm.lower() == "lm":
            progress.emit(
                "lm_calculation",
                progress.iteration_fraction(iteration, 0.72),
                "Running Levenberg–Marquardt calculation and trial model evaluations.",
                iteration=iteration,
            )
            # LM inner loop with accept/reject and lambda updates
            LMlambda = Starting_Lambda
            chi2_0 = chi2_before
            accepted = False

            for j in range(nLMIter):
                _raise_if_cancelled(cancel_callback)


                fit_results, lam_used, Ivec, S = solve_step_lm(
                Jw, y, weights_flat, y_model, y_meas,
                scaled=scaled,
                Starting_Lambda=LMlambda,
                max_lm_lambda=max_lm_lambda,
                svd_method=svd_selection_method,
                svd_threshold=svd_threshold,
                cut_=cut_,
                show_plot=show_svd_plot,
                tag=f"LM it{it + 1}/in{j + 1}",
                constraint_cfg=constraint_cfg,
                blocks=blocks,
                fit_list=fit_list,
                param_scale=norm_factors,
                svd_selection_callback=svd_selection_callback,
            )
                if 'delta_rf' in fit_list:
                    # fit_results = remove_rf_normalization(fit_list, rfStep, fit_results, nHBPM, nVBPM, nHorCOR, nVerCOR, quads_ords, quads_tilt_ind, skew_ords)
                    nf = np.asarray(rf_norm_factors).ravel()
                    fit_results = fit_results / nf

                if norm_factors is not None:
                    nf = np.asarray(norm_factors).ravel()
                    fit_results = fit_results / nf

                old_fit_parameters = current_fit_parameters.copy()
                new_vec = old_fit_parameters + fit_results

                # Build temp ring + config (trial)

                ring_tmp, cfg2, Cmat2, Hshift2, Vshift2, prop_dict = _prepare_ring_and_rmconfig(
                    ring, new_vec,
                    fit_list=fit_list, nHBPM=nHBPM, nVBPM=nVBPM, nHorCOR=nHorCOR, nVerCOR=nVerCOR,
                    quads_ords=quads_ords, quads_tilt_ind=quads_tilt_ind, skew_ords=skew_ords,
                    quad_individuals=quad_individuals,
                    skew_individuals=skew_individuals,
                    tilt_individuals=tilt_individuals, fit_cfg=fit_cfg,
                    used_bpms_ords=used_bpms_ords, used_cor_ords=used_cor_ords,
                    CAVords=CAVords,
                    CMstep=CMstep, rfStep=rfStep,
                    HCMCoupling=HCMCoupling, VCMCoupling=VCMCoupling,
                    hbpm_gain=hbpm_gain, hbpm_coupling=hbpm_coupling,
                    vbpm_coupling=vbpm_coupling, vbpm_gain=vbpm_gain,
                    HCMEnergyShift=HCMEnergyShift, VCMEnergyShift=VCMEnergyShift, includeDispersion=includeDispersion,
                    response_matrix_calculator=response_matrix_calculator, Frequency=Frequency, HarmNumber=HarmNumber,
                    fixedpathlength=fixedpathlength,
                )

                # Trial ORM on the *temp* ring
                trial_orm_started = time.perf_counter()
                _trace_calculator(calculator_trace_callback, "trial_model_orm", cfg2.calculator)
                orm_trial = response_matrix(ring_tmp, config=cfg2)
                _raise_if_cancelled(cancel_callback)
                trial_orm_seconds += time.perf_counter() - trial_orm_started
                orm_trial = Cmat2 @ orm_trial

                nonfinite_trial_count = _require_finite_evaluation(
                    orm_trial,
                    evaluation=f"lm_trial_orm_inner_{j + 1}",
                    calculator=response_matrix_calculator,
                    iteration=iteration,
                    raise_on_nonfinite=False,
                )
                if nonfinite_trial_count:
                    print(
                        f"  LM inner {j + 1}: rejecting non-finite trial ORM "
                        f"({nonfinite_trial_count} invalid values), λ={LMlambda:g}"
                    )
                    LMlambda *= 10.0
                    if LMlambda > max_lm_lambda:
                        print("  λ exceeded maximum; stop inner loop.")
                        break
                    continue

                _apply_corrector_energy_shifts(orm_trial, energy_shift_dispersion, Hshift2, Vshift2)

                postprocessed_nonfinite_count = _require_finite_evaluation(
                    orm_trial,
                    evaluation=f"lm_trial_postprocessed_orm_inner_{j + 1}",
                    calculator=response_matrix_calculator,
                    iteration=iteration,
                    raise_on_nonfinite=False,
                )
                if postprocessed_nonfinite_count:
                    print(
                        f"  LM inner {j + 1}: rejecting non-finite postprocessed "
                        f"trial ORM ({postprocessed_nonfinite_count} invalid values), "
                        f"λ={LMlambda:g}"
                    )
                    LMlambda *= 10.0
                    if LMlambda > max_lm_lambda:
                        print("  λ exceeded maximum; stop inner loop.")
                        break
                    continue

                y_model_trial_ = orm_trial.reshape(-1, 1, order="F")

                if filter_orm_terms:
                    _, y_model_trial, _, _, _, _ = select_orm_terms(
                        orm_measured.reshape(-1, 1, order="F"), y_model_trial_, None, None, nHBPM, nVBPM, nHorCOR,
                        nVerCOR, includeDispersion, orm_terms
                    )

                # Flatten and compute trial chi² using the SAME keep_mask and weights

                chi2_new = compute_chi_squared_(
                    Mmeas=orm_measured.reshape(-1, 1, order="F"),
                    Mmodel=y_model_trial_,
                    Mstd=weights_flat_chi_,
                    nHBPM=nHBPM, nVBPM=nVBPM, nHorCOR=nHorCOR, nVerCOR=nVerCOR,
                    include_dispersion=includeDispersion,
                    remove_coupling_=filter_orm_terms, iNoCoupling=iNoCoupling_chi_persistent,
                    iOutliers=iOut_coupled_persistent,
                    n_fit_parameters=J_
                )

                print(f"  LM inner {j + 1}: chi² {chi2_new:.4e} (previous {chi2_0:.4e}), λ={LMlambda:g}")

                if chi2_new < chi2_0:
                    # ACCEPT: commit everything from trial to live state
                    chi2_0 = chi2_new
                    LMlambda = LMlambda / 10.0
                    accepted = True

                    # Commit live vectors from prop_dict (if present)
                    upd = prop_dict
                    hbpm_gain = upd.get('hbpm_gain', hbpm_gain)
                    vbpm_gain = upd.get('vbpm_gain', vbpm_gain)
                    hbpm_coupling = upd.get('hbpm_coupling', hbpm_coupling)
                    vbpm_coupling = upd.get('vbpm_coupling', vbpm_coupling)
                    HCMCoupling = upd.get('hcor_coupling', HCMCoupling)
                    VCMCoupling = upd.get('vcor_coupling', VCMCoupling)
                    HCMEnergyShift = upd.get('HCMEnergyShift', HCMEnergyShift)
                    VCMEnergyShift = upd.get('VCMEnergyShift', VCMEnergyShift)
                    if 'delta_rf' in upd:
                        rfStep = float(np.asarray(upd['delta_rf']).ravel()[0])

                    if 'quads_tilt' in fit_list and ('quads_tilt' in upd):
                        deltaqt = np.asarray(upd['quads_tilt']).ravel()

                    # Commit CMstep base vectors if you track calibrated steps permanently:
                    # (optional; you can also keep base CMstep fixed and only pass gains via dkick each time)
                    if 'hcor_cal' in upd:
                        CMstep[0] = np.asarray(upd['hcor_cal']).ravel()
                    if 'vcor_cal' in upd:
                        CMstep[1] = np.asarray(upd['vcor_cal']).ravel()

                    if 'quads' in upd:
                        quads_fit = np.asarray(upd['quads']).ravel()

                    if 'skew_quads' in upd:
                        skew_quads_fit = np.asarray(upd['skew_quads']).ravel()

                    # MOST IMPORTANT: commit lattice by replacing live ring with the accepted temp ring
                    ring = ring_tmp
                    current_fit_parameters = new_vec

                    break
                else:
                    # REJECT: do not touch ring or state; increase lambda
                    LMlambda *= 10.0
                    if LMlambda > max_lm_lambda:
                        print("  λ exceeded maximum; stop inner loop.")
                        break

            if not accepted:
                fit_results = np.zeros(Jw.shape[1])


        # GN de-normalization and application (LM handled above)
        elif algorithm.lower() == "gn":

            progress.emit(
                "gn_calculation",
                progress.iteration_fraction(iteration, 0.72),
                "Running Gauss–Newton calculation.",
                iteration=iteration,
            )

            fit_results, Ivec, S = solve_step_gn(
                Jw, y, svd_selection_method, svd_threshold, cut_,
                show_svd_plot, tag=f"GN it{it + 1}", weights_flat=weights_flat,
                model_orm_flat=y_model, measured_orm_flat=y_meas,
                svd_selection_callback=svd_selection_callback,
            )

            if 'delta_rf' in fit_list:
                fit_results = remove_rf_normalization(fit_list, rfStep, fit_results, nHBPM, nVBPM, nHorCOR, nVerCOR,
                                                      quads_ords, quads_tilt_ind, skew_ords)

            # 2) De-normalize (if used)
            if apply_normalization and (norm_factors is not None):
                nf = np.asarray(norm_factors)
                nf = np.diag(nf) if nf.ndim == 2 and nf.shape[0] == nf.shape[1] else nf.ravel()
                fit_results = fit_results / nf

            # 6) Update the parameter vector (so history/returns are correct)
            current_fit_parameters = current_fit_parameters + np.asarray(fit_results).ravel()

            # 3) Unpack into a dict of physical knobs
            fit_dict = _pack_fit_dict(
                current_fit_parameters, fit_list, nHBPM, nVBPM, nHorCOR, nVerCOR,
                n_quads=len(quads_ords) if quads_ords is not None else 0,
                n_skew=len(skew_ords) if skew_ords is not None else 0,
                n_quads_tilt=len(quads_tilt_ind) if quads_tilt_ind is not None else 0
            )

            # 4) Update non-lattice state (keep conventions same as LM)
            if 'hbpm_gain' in fit_dict: hbpm_gain = fit_dict['hbpm_gain']
            if 'vbpm_gain' in fit_dict: vbpm_gain = fit_dict['vbpm_gain']
            if 'hbpm_coupling' in fit_dict: hbpm_coupling = fit_dict['hbpm_coupling']
            if 'vbpm_coupling' in fit_dict: vbpm_coupling = fit_dict['vbpm_coupling']
            if 'hcor_coupling' in fit_dict: HCMCoupling = fit_dict['hcor_coupling']
            if 'vcor_coupling' in fit_dict: VCMCoupling = fit_dict['vcor_coupling']
            if 'HCMEnergyShift' in fit_dict: HCMEnergyShift = fit_dict['HCMEnergyShift']
            if 'VCMEnergyShift' in fit_dict: VCMEnergyShift = fit_dict['VCMEnergyShift']
            if 'delta_rf' in fit_dict: rfStep = float(np.asarray(fit_dict['delta_rf']).ravel()[0])
            if 'quads_tilt' in fit_list and ('quads_tilt' in fit_dict):
                deltaqt = np.asarray(fit_dict['quads_tilt']).ravel()

            # If you use calibrated CM steps, update consistently (same convention as LM)
            if 'hcor_cal' in fit_dict:
                CMstep[0] = np.asarray(fit_dict['hcor_cal']).ravel()
            if 'vcor_cal' in fit_dict:
                CMstep[1] = np.asarray(fit_dict['vcor_cal']).ravel()

            if 'quads' in fit_dict:
                quads_fit = np.asarray(fit_dict['quads']).ravel()

            if 'skew_quads' in fit_dict:
                skew_quads_fit = np.asarray(fit_dict['skew_quads']).ravel()

            # 5) Apply lattice changes to ring
            _apply_fit_to_ring(ring, fit_dict, quads_ords, quads_tilt_ind, skew_ords, quad_individuals,
            skew_individuals, tilt_individuals,fit_cfg)




        else:
            raise ValueError("algorithm must be 'lm' or 'gn'")

        # --- Recompute chi²  ---
        progress.emit(
            "final_model_calculation",
            progress.iteration_fraction(iteration, 0.87),
            "Calculating corrected model response and iteration results.",
            iteration=iteration,
        )
        cfg3 = RMConfig(dkick=[CMstep[0], CMstep[1]],
                        bpm_ords=used_bpms_ords, cm_ords=used_cor_ords,
                        cav_ords=CAVords,
                        HCMCoupling=HCMCoupling, VCMCoupling=VCMCoupling,
                        rfStep=rfStep, includeDispersion=includeDispersion,
                        calculator=response_matrix_calculator, Frequency=Frequency, HarmNumber=HarmNumber,
                        fixedpathlength=fixedpathlength)
        final_orm_started = time.perf_counter()
        _trace_calculator(calculator_trace_callback, "final_model_orm", cfg3.calculator)
        orm_model_after = response_matrix(ring, config=cfg3)
        final_orm_seconds = time.perf_counter() - final_orm_started
        C_bpms_after = _build_C_matrix(hbpm_gain, hbpm_coupling, vbpm_coupling, vbpm_gain)
        orm_model_after = _build_C_matrix(hbpm_gain, hbpm_coupling, vbpm_coupling, vbpm_gain) @ orm_model_after

        _apply_corrector_energy_shifts(orm_model_after, energy_shift_dispersion, HCMEnergyShift, VCMEnergyShift)

        y_model_after_ = orm_model_after.reshape(-1, 1, order="F")
        if filter_orm_terms:
            _, y_model_after, _, _, _, _ = select_orm_terms(
                orm_measured.reshape(-1, 1, order="F"), y_model_after_, None, None, nHBPM,
                nVBPM, nHorCOR, nVerCOR, includeDispersion, orm_terms
            )

        # chi2_after = compute_chi_squared(y_meas, y_model_after[keep_mask],
        #                                 J=Jw, bpm_noise=weights_flat)

        chi2_after = compute_chi_squared_(
            Mmeas=orm_measured.reshape(-1, 1, order="F"),
            Mmodel=y_model_after_,
            Mstd=weights_flat_chi_,
            nHBPM=nHBPM, nVBPM=nVBPM, nHorCOR=nHorCOR, nVerCOR=nVerCOR,
            include_dispersion=includeDispersion,
            remove_coupling_=filter_orm_terms, iNoCoupling=iNoCoupling_chi,
            iOutliers=iOut_coupled,
            n_fit_parameters=J_
        )

        iOut_coupled_persistent = iOut_coupled
        iNoCoupling_chi_persistent = iNoCoupling_chi

        print(f"Chi² after correction: {chi2_after:.4e}")

        chi2_history.append(chi2_after)

        if iteration_metrics_callback is not None:
            residual_after = np.asarray(orm_measured) - np.asarray(orm_model_after)
            orm_residual = residual_after[:, :nHorCOR + nVerCOR]
            selected_orm_indices, _, _ = build_orm_term_indices(
                nHBPM, nVBPM, nHorCOR, nVerCOR, False, orm_terms
            )
            selected_residual = orm_residual.reshape(-1, order="F")[selected_orm_indices]
            selected_rows = selected_orm_indices % (nHBPM + nVBPM)
            horizontal_residual = selected_residual[selected_rows < nHBPM]
            vertical_residual = selected_residual[selected_rows >= nHBPM]

            def _residual_metrics(values):
                finite = np.asarray(values, dtype=float)
                finite = finite[np.isfinite(finite)]
                if not finite.size:
                    return {"rms": None, "max_abs": None}
                return {
                    "rms": float(np.sqrt(np.mean(finite ** 2))),
                    "max_abs": float(np.max(np.abs(finite))),
                }

            iteration_metrics_callback({
                "iteration": int(it + 1),
                "chi2_before": float(chi2_before),
                "chi2_after": float(chi2_after),
                "orm_terms": orm_terms,
                "orm_points_used": int(selected_residual.size),
                "orm_residual": _residual_metrics(selected_residual),
                "horizontal_orm_residual": _residual_metrics(horizontal_residual),
                "vertical_orm_residual": _residual_metrics(vertical_residual),
                "timings": {
                    "model_orm_seconds": float(model_orm_seconds),
                    "jacobian_seconds": float(jacobian_seconds),
                    "trial_orm_seconds": float(trial_orm_seconds),
                    "final_orm_seconds": float(final_orm_seconds),
                    "total_orm_seconds": float(
                        model_orm_seconds + trial_orm_seconds + final_orm_seconds
                    ),
                    "iteration_seconds": float(time.perf_counter() - iteration_started),
                    "cumulative_seconds": float(time.perf_counter() - iterations_started),
                },
                "fit_parameters": np.asarray(current_fit_parameters, dtype=float).copy(),
                "blocks": blocks,
                "ring": ring,
                "orm_model": np.asarray(orm_model_after, dtype=float).copy(),
            })

        if calculate_delta_chi2 ==True:

            print(f"Calculating delta Chi² for all fit paramaters from iteration 0 ...")
            p_initial_iter = current_fit_parameters.copy()  ########
            p_initial_global = inetial_fit_parameters.copy()


            delta_chi2_iter, chi2_nominal = compute_delta_chi2(
                ring=ring,
                p_final=current_fit_parameters,
                p_initial=p_initial_global, ####
                fit_list=fit_list,
                nHBPM=nHBPM, nVBPM=nVBPM,
                nHorCOR=nHorCOR, nVerCOR=nVerCOR,
                quads_ords=quads_ords,
                quads_tilt_ind=quads_tilt_ind,
                skew_ords=skew_ords,
                quad_individuals=quad_individuals,
                skew_individuals=skew_individuals,
                tilt_individuals=tilt_individuals,
                fit_cfg=fit_cfg,
                used_bpms_ords=used_bpms_ords,
                used_cor_ords=used_cor_ords,
                CAVords=CAVords,
                CMstep=CMstep,
                rfStep=rfStep,
                HCMCoupling=HCMCoupling,
                VCMCoupling=VCMCoupling,
                hbpm_gain=hbpm_gain,
                hbpm_coupling=hbpm_coupling,
                vbpm_coupling=vbpm_coupling,
                vbpm_gain=vbpm_gain,
                HCMEnergyShift=HCMEnergyShift,
                VCMEnergyShift=VCMEnergyShift,
                orm_measured=orm_measured,
                weights_flat_chi_=weights_flat_chi_,
                includeDispersion=includeDispersion,
                iNoCoupling_chi=iNoCoupling_chi_persistent,
                iOut_coupled=iOut_coupled_persistent,
                J_=J_,
                response_matrix_calculator=response_matrix_calculator, Frequency=Frequency, HarmNumber=HarmNumber,
                fixedpathlength=fixedpathlength, energy_shift_dispersion=energy_shift_dispersion, remove_coupling_=filter_orm_terms,
            )

            delta_chi2_history.append(delta_chi2_iter)
            group_delta = compute_group_delta_chi2(delta_chi2_iter, blocks)

            print("\nΔχ² contribution per group:")
            for k, v in group_delta.items():
                print(f"{k:20s}  sum={v['sum']:.3e}   rms={v['rms']:.3e}   max={v['max']:.3e}")
            group_delta_history.append(group_delta)
            print(f"Calculating delta Chi² DONE ...")
        # Save iteration

        fit_results_all.append(current_fit_parameters.copy())
        # fit_dict_all[it] = _pack_fit_dict(
        #    current_fit_parameters,
        #    fit_list, nHBPM, nVBPM, nHorCOR, nVerCOR,
        #    n_quads=len(quads_ords) if quads_ords is not None else 0,
        #    n_skew=len(skew_ords) if skew_ords is not None else 0,
        #    n_quads_tilt=len(quads_tilt_ind) if quads_tilt_ind is not None else 0
        # )

        fit_dict_all[it] = build_full_fit_state(
            hbpm_gain=hbpm_gain,
            vbpm_gain=vbpm_gain,
            hbpm_coupling=hbpm_coupling,
            vbpm_coupling=vbpm_coupling,
            HCMCoupling=HCMCoupling,
            VCMCoupling=VCMCoupling,
            HCMEnergyShift=HCMEnergyShift,
            VCMEnergyShift=VCMEnergyShift,
            rfStep=rfStep,
            quads=quads_fit,
            skew_quads=skew_quads_fit,
            quads_tilt=deltaqt,
            CMstep=CMstep
        )

        progress.emit(
            "iteration_complete",
            progress.iteration_fraction(iteration, 1.0),
            f"Completed outer iteration {iteration} of {nIter}.",
            iteration=iteration,
        )

    progress.emit(
        "final_results", 0.97,
        "Preparing final LOCO model and return results.",
        iteration=nIter,
    )
    print(f"LOCO {algorithm.upper()} completed! :).")

    # if continue_from_previous and previous_fit_results is not None:
    #    fit_results_all = previous_fit_results + fit_results_all
    #    fit_dict_all = {**previous_fit_dict, **fit_dict_all}
    result = (
        fit_results_all,
        fit_dict_all,
        ring,
        orm_model_after,
        C_bpms_after,
        chi2_history,
        delta_chi2_history,
        blocks
    )
    progress.emit(
        "completed", 1.0, "LOCO completed successfully.", iteration=nIter
    )
    return result


# ----------------------- SAVE DICTIONARY -----------------------

from pathlib import Path


def save_fit_dict(fit_dict, output_path: Path):
    """
    Save a LOCO fit_dict to JSON, converting NumPy and non-serializable types safely.
    Falls back to .npz if the data is mostly numeric arrays.
    """

    def _to_jsonable(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (list, tuple)):
            return [_to_jsonable(xx) for xx in x]
        if isinstance(x, dict):
            return {kk: _to_jsonable(vv) for kk, vv in x.items()}
        if isinstance(x, (np.bool_)):
            return bool(x)
        if x is None or isinstance(x, (str, bool, int, float)):
            return x
        # Fallback: represent unknown objects as string
        return str(x)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_path.with_suffix(".json")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(fit_dict), f, ensure_ascii=False, indent=4)

    print(f"[info] Saved fit_dict to {json_path}")
    return json_path


# ----------------------- Extract Correction Value -----------------------

def last_by_sorted_key(d):
    def norm(k):
        # try numeric sort first; fallback to string
        try:
            return (0, float(k))
        except Exception:
            return (1, str(k))

    last_key = sorted(d.keys(), key=norm)[-1]
    return d[last_key]


def get_quads_block(fit_vec):
    """
    Extract (quads_fit, skew_fit) from the *last* entry of fit_vec.

    Accepted last-entry formats:
      - dict with keys 'quads' and optionally 'skew' or 'skew_quads'
      - tuple/list like (quads, skew)
      - plain ndarray/sequence of quads only
    Returns:
      (np.ndarray, np.ndarray)  # skew may be empty if not available
    Missing values -> np.nan.
    """
    # empty / None guard
    if fit_vec is None:
        return np.asarray(np.nan), np.asarray(np.nan)
    try:
        last = fit_vec[-1]  # works for list/tuple/ndarray
    except Exception:
        # fit_vec is scalar or not indexable
        last = fit_vec

    # Case 1: dict-like
    if isinstance(last, dict):
        quads = np.asarray(last.get('quads', np.nan), dtype=float)
        # accept several possible names for skew block
        skew = last.get('skew', last.get('skew_quads', np.nan))
        skew = np.asarray(skew, dtype=float)
        return quads, skew

    # Case 2: tuple/list: (quads, skew) or just [quads]
    if isinstance(last, (list, tuple)):
        if len(last) == 0:
            return np.asarray(np.nan), np.asarray(np.nan)
        if len(last) >= 2:
            quads = np.asarray(last[0], dtype=float)
            skew = np.asarray(last[1], dtype=float)
            return quads, skew
        # single-entry -> treat as quads only
        return np.asarray(last[0], dtype=float), np.asarray([])

    # Case 3: NumPy array
    if isinstance(last, np.ndarray):
        # If it's a structured array with named fields, try fields first
        if last.dtype.names:
            q = last[last.dtype.names[0]] if 'quads' not in last.dtype.names else last['quads']
            quads = np.asarray(q, dtype=float)
            if 'skew' in last.dtype.names:
                skew = np.asarray(last['skew'], dtype=float)
            elif 'skew_quads' in last.dtype.names:
                skew = np.asarray(last['skew_quads'], dtype=float)
            else:
                skew = np.asarray([])
            return quads, skew
        # plain numeric array -> assume it's quads only
        return np.asarray(last, dtype=float), np.asarray([])

    # Fallback: unknown type -> return NaNs
    return np.asarray(np.nan), np.asarray(np.nan)


def get_fit_param_block(fit_dict, name):
    """
    Return a fit-parameter block from the LAST iteration.
    """
    if not fit_dict:
        raise ValueError("Empty fit_dict")

    last_key = max(fit_dict)
    inner = fit_dict[last_key]

    if not isinstance(inner, dict):
        raise TypeError(f"Iteration {last_key} is not a dict")

    if name not in inner:
        raise KeyError(
            f"Parameter '{name}' not found in last iteration. "
            f"Available: {list(inner.keys())}"
        )

    return np.asarray(inner[name], dtype=float)
def _calculator_execution_plan(response_matrix_calculator, quad_jacobian_calculator):
    """Return canonical independent calculator choices used by the fit."""
    response_aliases = {
        "linear": "Linear", "analytical": "Analytical",
        "numerical": "Numerical", "tracking": "Numerical",
    }
    response = response_aliases.get(str(response_matrix_calculator).strip().lower())
    if response is None:
        raise ValueError(
            f"Unknown response_matrix_calculator={response_matrix_calculator!r}. "
            "Choose 'Linear', 'Analytical', or 'Tracking'."
        )
    jacobian = str(quad_jacobian_calculator).strip().capitalize()
    if jacobian not in {"Numerical", "Analytical"}:
        raise ValueError(
            f"Unknown quad_jacobian_calculator={quad_jacobian_calculator!r}. "
            "Choose 'Numerical' or 'Analytical'."
        )
    return {
        "response_matrix_calculator": response,
        "normal_quad_jacobian": jacobian,
        "numerical_jacobian_orm_calculator": response if jacobian == "Numerical" else None,
    }


def _normalize_analytical_implementation(value):
    """Validate the public normal analytical-Jacobian implementation choice."""
    implementation = str(value).strip().lower()
    if implementation not in {"legacy", "vectorized"}:
        raise ValueError(
            f"Unknown analytical_implementation={value!r}. "
            "Choose 'legacy' or 'vectorized'."
        )
    return implementation


def _normalize_analytical_dispersion_calculator(value, *, fallback):
    """Resolve the independent backend for the analytical-J dispersion column.

    ``None`` deliberately preserves the historical behavior by inheriting the
    model ORM calculator.  ``Numerical`` is accepted only as the canonical
    internal form of the public ``Tracking`` model-calculator choice.
    """
    inherited = value is None
    candidate = fallback if inherited else value
    key = str(candidate).strip().lower()
    aliases = {"linear": "Linear", "analytical": "Analytical", "tracking": "Tracking"}
    if inherited:
        aliases["numerical"] = "Tracking"
    calculator = aliases.get(key)
    if calculator is None:
        raise ValueError(
            f"Unknown analytical_dispersion_calculator={value!r}. "
            "Choose 'Linear', 'Analytical', or 'Tracking'."
        )
    return calculator


def _normalize_skew_analytical_implementation(value):
    """Validate the public skew analytical-Jacobian implementation choice."""
    implementation = str(value).strip().lower()
    if implementation not in {"legacy", "vectorized"}:
        raise ValueError(
            f"Unknown skew_analytical_implementation={value!r}. "
            "Choose 'legacy' or 'vectorized'."
        )
    return implementation


def _normalize_skew_dispersion_worker(value):
    mode = str(value).strip().lower()
    aliases = {
        "legacy": "legacy_full_orm",
        "legacy_full_orm": "legacy_full_orm",
        "full_orm": "legacy_full_orm",
        "rf_only": "rf_only",
    }
    normalized = aliases.get(mode)
    if normalized is None:
        raise ValueError(
            f"Unknown skew_analytical_dispersion_worker={value!r}. "
            "Choose 'legacy_full_orm' or 'rf_only'."
        )
    return normalized


def _normalize_dispersion_difference(value):
    normalized = str(value).strip().lower()
    if normalized not in {"central", "forward"}:
        raise ValueError(
            f"Unknown analytical dispersion difference {value!r}; "
            "choose 'central' or 'forward'."
        )
    return normalized


def _trace_calculator(callback, stage, calculator):
    if callback is not None:
        callback({"stage": stage, "calculator": calculator})
