"""Reconcile native saved-fit state and persist its physical identity."""

from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import at
import numpy as np

from .config import BLOCK_ORDER
from .set_parameters import _get_attr_scalar, _read_tilt

MAGNETIC_BLOCKS = {"quads", "skew_quads", "quads_tilt"}
METADATA_FILE = "continuation.json"
RESUME_LATTICE_FILE = "ring_pyloco.mat"
RESUME_PARAMETERS = ("fit_dict.pkl", "fit_results.npy", "blocks.pkl")
ALIGNMENT_FIELDS = (
    "_referencepoint", "_dx", "_dy", "_dz", "_pitch", "_yaw", "_tilt", "_tilt_frame",
)


def lattice_identity(ring):
    return [[el.FamName, type(el).__name__, float(el.Length)] for el in ring]


def _same_values(first, second):
    return np.allclose(first, second, rtol=1e-10, atol=1e-12)


def parameter_values(values, size, name):
    array = np.asarray(values, dtype=float)
    if array.ndim > 1 or array.size != size or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain {size} finite values in parameter order.")
    return np.atleast_1d(array).copy()


def saved_parameters(history, vectors, blocks, metadata):
    """Read legacy histories, using saved block slices when supplied."""
    previous = {}
    if history is not None:
        if isinstance(history, np.ndarray) and history.shape == ():
            history = history.item()
        if not isinstance(history, Mapping) or not history:
            raise ValueError("Previous fit dictionary must be a nonempty iteration mapping.")
        if set(history) <= set(BLOCK_ORDER):
            latest = history
        else:
            def iteration(key):
                try:
                    return float(key)
                except (TypeError, ValueError):
                    raise ValueError("Previous fit dictionary iteration keys must be numeric.") from None

            latest = history[max(history, key=iteration)]
        if not isinstance(latest, Mapping):
            raise ValueError("The last previous fit dictionary entry must map parameter blocks to values.")
        unknown = set(latest) - set(BLOCK_ORDER)
        if unknown:
            raise ValueError(f"Unknown previous fit parameter blocks: {sorted(unknown)}.")
        previous = {name: values for name, values in latest.items()
                    if values is not None and np.size(values)}

    if previous and not (metadata or {}).get("selection"):
        warnings.warn(
            "Legacy continuation dictionary has no saved device identities. "
            "The caller must ensure the saved block selections and ordering match.",
            UserWarning, stacklevel=3,
        )
    if vectors is None:
        return previous
    raw = np.asarray(vectors, dtype=object)
    if raw.ndim == 0 or not raw.size:
        raise ValueError("Previous fit vector history must be a nonempty vector or iteration history.")
    vector = vectors if raw.ndim == 1 and np.isscalar(raw[0]) else vectors[-1]
    if metadata is not None and "blocks" in metadata:
        saved = {name: slice(*span) for name, span in metadata["blocks"].items()}
        cursor = 0
        for name in BLOCK_ORDER:
            if name in saved:
                span = saved[name]
                if span.start != cursor or span.stop <= cursor:
                    raise ValueError("Previous fit vector block ordering or dimensions are invalid.")
                cursor = span.stop
        if set(saved) - set(BLOCK_ORDER):
            raise ValueError("Previous fit vector contains unknown parameter blocks.")
    else:
        saved = blocks
        warnings.warn(
            "Legacy continuation vector has no saved block layout. "
            "The caller must ensure the current parameter order and selection are identical.",
            UserWarning, stacklevel=3,
        )
    expected_size = max((span.stop for span in saved.values()), default=0)
    vector = parameter_values(vector, expected_size, "Previous fit vector")
    for name, span in saved.items():
        values = vector[span]
        if name in previous and not _same_values(
            parameter_values(previous[name], values.size, f"Previous block {name!r}"), values,
        ):
            raise ValueError(f"Previous fit vector and dictionary disagree for {name!r}.")
        previous[name] = values
    return previous


def reconcile_magnets(original, fitted, model, previous, descriptors, old_descriptors,
                      reference, old_reference, *, infer_lattice_tilt=False):
    """Validate or apply saved magnetic values, keeping each original roll."""
    for name in BLOCK_ORDER:
        if name not in MAGNETIC_BLOCKS:
            continue
        description = descriptors.get(name, old_descriptors.get(name))
        if description is None:
            if name in previous:
                raise ValueError(f"Previous {name!r} values have no verifiable element selection.")
            continue
        groups = description["groups"]
        if not groups:
            continue
        is_tilt = name == "quads_tilt"
        if is_tilt:
            entrance, exit, method = description["field"]
            read = lambda element: _read_tilt(element, entrance, exit)
        else:
            attr, index = description["field"]
            read = lambda element: _get_attr_scalar(element, attr, index)
        values = previous.get(name)
        if values is not None:
            values = parameter_values(values, len(groups), f"Previous block {name!r}")
        inferred = []
        for j, group in enumerate(groups):
            if is_tilt and method == "add":
                for ordinal in group:
                    key = str(ordinal)
                    if key in old_reference:
                        origin = old_reference[key]
                        if abs(read(original[ordinal]) - origin) > 1e-12:
                            raise ValueError(f"Original lattice disagrees with saved tilt reference at element {ordinal}.")
                    elif fitted is not None and values is None and not infer_lattice_tilt:
                        origin = read(fitted[ordinal])
                    else:
                        origin = read(original[ordinal])
                    if not np.isfinite(origin):
                        raise ValueError(f"Nonfinite original tilt reference at element {ordinal}.")
                    reference[ordinal] = origin
                offsets = [reference[i] for i in group]
            else:
                offsets = np.zeros(len(group))
            if fitted is not None:
                observed = np.asarray([read(model[i]) for i in group]) - offsets
                if values is not None and not _same_values(observed, values[j]):
                    raise ValueError(
                        f"Previous fitted lattice disagrees with {name!r} at elements {group}: "
                        f"expected {values[j]!r}, found {observed.tolist()}."
                    )
                if is_tilt and method == "add" and values is None and (infer_lattice_tilt or old_reference):
                    if not _same_values(observed, observed[0]):
                        raise ValueError(f"Cannot recover one relative tilt for fitted group {group}.")
                    inferred.append(observed[0])
        if values is not None:
            previous[name] = values
        elif inferred:
            previous[name] = np.asarray(inferred)


def invalidate_continuation(directory, *, lattice_path=None):
    """Withdraw the resume lattice before replacing any artifact in its set."""
    directory = Path(directory)
    (lattice_path or directory / RESUME_LATTICE_FILE).unlink(missing_ok=True)
    (directory / METADATA_FILE).unlink(missing_ok=True)


def read_continuation_metadata(directory, *, ring_path=None, fit_dict_path=None,
                               fit_results_path=True):
    directory = Path(directory)
    path = directory / METADATA_FILE
    if not path.is_file():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    fingerprints = state.get("artifact_sha256", {}) if isinstance(state, Mapping) else None
    if not isinstance(fingerprints, Mapping):
        raise ValueError("Invalid saved continuation metadata.")
    paths = {
        RESUME_LATTICE_FILE: ring_path or directory / RESUME_LATTICE_FILE,
        "fit_dict.pkl": fit_dict_path or directory / "fit_dict.pkl",
        "fit_results.npy": directory / "fit_results.npy" if fit_results_path is True else fit_results_path,
        "blocks.pkl": directory / "blocks.pkl",
    }
    for name, digest in fingerprints.items():
        if name == "fit_results.npy" and fit_results_path is None:
            continue
        artifact = paths.get(name)
        if artifact is None or not artifact.is_file() or sha256(artifact.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Saved continuation metadata does not match {name}.")
    return state


def load_continuation_metadata(ring, directory, **artifact_paths):
    state = read_continuation_metadata(directory, **artifact_paths)
    if state is not None:
        ring._loco_continuation = state
    elif (Path(directory) / "blocks.pkl").is_file():
        # Both legacy loaders already read trusted local pickle artifacts.
        import pickle
        with (Path(directory) / "blocks.pkl").open("rb") as stream:
            blocks = pickle.load(stream)
        if not isinstance(blocks, Mapping) or not all(isinstance(v, slice) for v in blocks.values()):
            raise ValueError("Invalid previous fit block layout in blocks.pkl.")
        ring._loco_continuation = {"blocks": {k: [v.start, v.stop] for k, v in blocks.items()}}


def save_continuation_lattice(ring, path, *, metadata=False):
    """Save physical roll matrices without replaying stale PyAT alignment metadata."""
    state = getattr(ring, "_loco_continuation", None)
    if state is not None:
        tilt = state.get("magnets", {}).get("quads_tilt")
        if tilt is not None and tilt["field"][:2] == ["R1", "R2"]:
            ring = ring.deepcopy()
            for group in tilt["groups"]:
                for ordinal in group:
                    element = ring[ordinal]
                    if not any(hasattr(element, field) for field in ALIGNMENT_FIELDS):
                        continue
                    angle = _read_tilt(element, "R1", "R2")
                    # Keep alignment metadata if PyAT can regenerate all four
                    # physical transforms with the fitted roll. Otherwise the
                    # explicit matrices and translations are the source of truth.
                    trial = deepcopy(element)
                    trial.tilt = angle
                    transforms = ("R1", "R2", "T1", "T2")
                    if all(_same_values(getattr(trial, name, 0), getattr(element, name, 0))
                           for name in transforms):
                        element._tilt = angle
                    else:
                        for field in ALIGNMENT_FIELDS:
                            if hasattr(element, field):
                                delattr(element, field)
    path = Path(path)
    if not metadata:
        at.save_lattice(ring, str(path))
        return
    invalidate_continuation(path.parent, lattice_path=path)
    # Publish the resume lattice last. A failed sidecar write must not leave
    # a fitted MAT file that either loader can mistake for a legacy result.
    with TemporaryDirectory(prefix=".continuation-", dir=path.parent) as directory:
        staged_ring = Path(directory) / path.name
        at.save_lattice(ring, str(staged_ring))
        if state is not None:
            artifacts = {name: path.parent / name for name in RESUME_PARAMETERS}
            artifacts[RESUME_LATTICE_FILE] = staged_ring
            fingerprints = {name: sha256(file.read_bytes()).hexdigest()
                            for name, file in artifacts.items() if file.is_file()}
            staged_metadata = Path(directory) / METADATA_FILE
            staged_metadata.write_text(
                json.dumps(state | {"artifact_sha256": fingerprints}, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            staged_metadata.replace(path.parent / METADATA_FILE)
        try:
            staged_ring.replace(path)
        except OSError:
            (path.parent / METADATA_FILE).unlink(missing_ok=True)
            raise
