"""Stage C release-readiness checks for staged fits and saved artifact failures."""

from copy import deepcopy
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from pyLOCO.config import FitInitConfig
from pyLOCO.continuation import METADATA_FILE
from pyLOCO.gui.backend import _load_resume_mapping, _save_outputs
from pyLOCO.gui.main_window import MainWindow
from pyLOCO.measured_machine.workflow import load_resume_state
from pyLOCO.pyloco import save_fit_dict
from test_continuation import run
from test_tilt_initialization import case, direct, physical_angle, put_tilt


def save_gui(directory, result):
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "run_request.json").write_text("{}", encoding="utf-8")
    return _save_outputs(directory, result[0], result[1], result[2], result[3],
                         result[4], result[5], result[6], result[7], save_fit_dict)


def resume_config(directory):
    return dict(enabled=True, directory=directory, fit_results_file="fit_results.npy")


@pytest.mark.parametrize("legacy", [False, True])
def test_three_stages_keep_inactive_cumulative_tilt(case, tmp_path, legacy):
    original, q, options = case
    put_tilt(original, q, 200e-6)
    target = original.deepcopy()
    put_tilt(target, q, 250e-6)
    tilt = dict(fit_list=["quads_tilt"], quads_tilt_ind=[q], fit_cfg=FitInitConfig(quads_tilt_method="add"))
    _, _, _, first = run(original.deepcopy(), direct(target, options, False), options, algorithm="gn", **tilt)

    def persist_and_load(result, name):
        directory = tmp_path / name / "results"
        save_gui(directory, result)
        if legacy:
            (directory / METADATA_FILE).unlink()
        loaded = load_resume_state(resume_config(directory), tmp_path)
        return dict(continue_from_previous=True, previous_ring=loaded["ring"],
                    previous_fit_dict=loaded["fit_dict"], previous_fit_results=loaded["fit_results"])

    state = persist_and_load(first, "one")
    # Legacy blocks.pkl stores slices without identities. Explicit tilt
    # selections tell the inactive stage which lattice rolls to preserve.
    inactive_selection = dict(quads_tilt_ind=[q], fit_cfg=tilt["fit_cfg"]) if legacy else {}
    second_target = first[2].deepcopy()
    second_target[q].K += 0.01
    start, _, _, second = run(original.deepcopy(), direct(second_target, options, False), options,
                              algorithm="gn", **state, **inactive_selection)
    np.testing.assert_allclose(start["orm_model"], direct(first[2], options, False), atol=1e-14)
    assert physical_angle(second[2][q]) == pytest.approx(physical_angle(first[2][q]), abs=1e-15)
    np.testing.assert_array_equal(second[1][0]["quads_tilt"], first[1][0]["quads_tilt"])
    assert second[2]._loco_continuation["tilt_reference"][str(q)] == pytest.approx(200e-6)
    state = persist_and_load(second, "two")
    third_target = second[2].deepcopy()
    put_tilt(third_target, q, 300e-6)
    start, _, _, third = run(original.deepcopy(), direct(third_target, options, False), options,
                             algorithm="gn", **state, **tilt)
    np.testing.assert_array_equal(start["fit_parameters"], first[1][0]["quads_tilt"])
    assert physical_angle(start["ring"][q]) == pytest.approx(physical_angle(first[2][q]), abs=1e-15)
    assert third[2][q].K == second[2][q].K
    assert third[0][-1][0] == pytest.approx(100e-6, abs=1e-9)
    assert physical_angle(third[2][q]) == pytest.approx(300e-6, abs=1e-9)


def test_failed_metadata_write_invalidates_saved_gui_result(case, tmp_path, monkeypatch):
    ring, q, options = case
    target = ring.deepcopy()
    target[q].K += 0.01
    _, _, _, result = run(ring, direct(target, options, False), options, algorithm="gn")
    directory = tmp_path / "results"
    save_gui(directory, result)
    assert MainWindow._completed_result_state_error(directory) == ""
    previous_metadata = (directory / METADATA_FILE).read_bytes()
    write = Path.write_text

    def fail_metadata(path, *args, **kwargs):
        if METADATA_FILE in path.name:
            raise OSError("injected continuation write failure")
        return write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_metadata)
    new = deepcopy(result)
    new[2]._loco_continuation["selection"]["bpm"].reverse()
    assert json.loads(previous_metadata)["selection"] != new[2]._loco_continuation["selection"]
    with pytest.raises(OSError, match="injected continuation write failure"):
        save_gui(directory, new)
    assert not (directory / METADATA_FILE).exists()
    assert not (directory / "ring_pyloco.mat").exists()
    assert "incomplete" in MainWindow._completed_result_state_error(directory)
    with pytest.raises(ValueError, match="incomplete"):
        _load_resume_mapping(resume_config(directory), lambda _: None)
    with pytest.raises(FileNotFoundError, match="missing"):
        load_resume_state(resume_config(directory), tmp_path)


def test_stale_metadata_rejected_by_both_resume_loaders(case, tmp_path):
    ring, q, options = case
    target = ring.deepcopy()
    target[q].K += 0.01
    _, _, _, result = run(ring, direct(target, options, False), options, algorithm="gn")
    directory = tmp_path / "results"
    save_gui(directory, result)
    (directory / "fit_results.npy").unlink()
    dictionary_only = resume_config(directory) | {"fit_results_file": None}
    assert _load_resume_mapping(dictionary_only, lambda _: None)["fit_results"] is None
    assert load_resume_state(resume_config(directory), tmp_path)["fit_results"] is None
    save_gui(directory, result)
    with (directory / "fit_dict.pkl").open("wb") as stream:
        incompatible = deepcopy(result[1])
        incompatible[0]["quads"] += 0.01
        pickle.dump(incompatible, stream)
    assert "metadata does not match fit_dict.pkl" in MainWindow._completed_result_state_error(directory)
    with pytest.raises(ValueError, match="metadata.*fit_dict.pkl"):
        _load_resume_mapping(resume_config(directory), lambda _: None)
    with pytest.raises(ValueError, match="metadata.*fit_dict.pkl"):
        load_resume_state(resume_config(directory), tmp_path)
