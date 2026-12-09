# pyLOCO

pyLOCO is a Python implementation of the Linear Optics from Closed Orbits (LOCO)
for fitting accelerator models to measured or error-simulated data.

LOCO reference: J. Safranek, “Experimental determination of storage ring
optics using orbit response measurements,” *NIM A* 388 (1997), 27–36,
[doi:10.1016/S0168-9002(97)00309-4](https://doi.org/10.1016/S0168-9002(97)00309-4).


## Install and launch

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install accelerator-pyloco
```

To run the repository examples, clone the source and install it in the active environment.

```bash
git clone https://github.com/elafmusa/pyLOCO.git
cd pyLOCO
python -m pip install -e .
```

## GUI

Launch the graphical interface from the activated environment.

```bash
pyloco-gui
```

Alternatively, launch it with Python:

```bash
python -m pyLOCO.gui.app
```

On Windows, activate the environment with `.venv\Scripts\activate` instead of
`source .venv/bin/activate`.

## Recommended examples

If you are new to pyLOCO, start with the self-contained quadrupole-error example. Run it from the repository root.

```bash
python3 Examples/reconstruct_quadrupoles_errors_examples/reconstruct_multiple_quad_errors/example_multiple_quad_errors.py
```

For a real measured-machine application, use the PETRA III coupling example:

```bash
python3 Examples/PETRAIII/example_measured_coupling.py
```

Its settings are in the file below. Point the configuration at your local measurement data.

```text
Examples/PETRAIII/pyloco_config_coupling.yaml
```

## Longitudinal conditions for fitting

- `pyloco(..., fixedpathlength=None)` (or omitting the argument) preserves
  the historical 4D fixed-momentum fit. Explicit `False` selects the same
  condition. Explicit `True` adds the first-order fixed-path-length
  correction to the corrector ORM columns. Use Linear or Analytical with
  numerical lattice Jacobians for this mode, without fitting corrector-energy
  shifts. Recompute cached Jacobians when changing the condition.
- Tracking (Numerical) computes the 4D fixed-momentum ORM. Full native 6D
  ORM calculations are unsupported. The standalone RF-response helper can
  still use a native 6D lattice with an active cavity.
- Analytical retains its uncoupled transverse point-kick approximation at
  the corrector entrance. Use Linear or, at fixed momentum, Tracking when
  finite-length corrector effects are important.
- `fixedmomentum` is a legacy fit keyword, not a calculator mode switch.
  The `HCMEnergyShift` and `VCMEnergyShift` fit blocks select additive
  momentum-shift terms and require measured RF response vectors. Supply
  `measured_rf_step` if their signed measurement separation differs from
  the initial model `rfStep`. Omitting it uses the incoming `rfStep`,
  before any resume or trial update. `includeDispersion` independently
  controls whether the RF response column enters the fit objective.

## Tests

Install pytest and run:

```bash
python3 -m pip install pytest
python3 -m pytest
```

## More information

- [Examples and which one to choose](Examples/README.md)
- [Measured-machine configuration](Examples/measured_machine/README.md)
- [pyAML configuration and device access](docs/pyaml.md)
- [PETRA III measurement example](Examples/PETRAIII/measurments/README.md)
- [PETRA III GUI files](Examples/PETRAIII/GUI/README.md)
- [Testing guide](tests/README.md)


Questions or suggestions: <elaf.musa@desy.de>

## Citing pyLOCO

If pyLOCO contributes to your work, please cite:

> E. Musa, I. Agapov, K. Paraschou, J. Keil, and S. Liuzzo, “PyLOCO: A Python Framework for Linear Optics Correction in Storage Rings,” presented at the 17th International Particle Accelerator Conference (IPAC’26), Deauville, France, May 2026, paper WEP5011. [JACoW contribution](https://indico.jacow.org/event/95/contributions/13338/)

```bibtex
@inproceedings{musa_pyloco_ipac26,
  author = {Musa, Elaf and Agapov, Ilya and Paraschou, Konstantinos and Keil, Joachim and Liuzzo, Simone},
  title = {PyLOCO: A Python Framework for Linear Optics Correction in Storage Rings},
  booktitle = {Proceedings of the 17th International Particle Accelerator Conference (IPAC'26)},
  address = {Deauville, France},
  year = {2026},
  month = {May},
  note = {Paper WEP5011},
  url = {https://indico.jacow.org/event/95/contributions/13338/}
}
```
