# SimPy Network Simulator

Discrete-event simulator of wireless IoT networks built on
[SimPy](https://simpy.readthedocs.io). Nodes are placed in an area and talk to
a gateway through standard-based radio models (3GPP and IEEE), with physical
layer, MAC, traffic, energy and metrics.

## Features

| Layer | What is modelled |
|---|---|
| Radio | 5G NR (3GPP TR 38.901: UMa, UMi, RMa, InH, O2I penetration), Wi-Fi HaLow (IEEE 802.11ah), NB-IoT and LTE-M (3GPP Rel-13), Rician/Rayleigh fast fading |
| PHY | Thermal noise, link budget, SINR, NR numerology / CQI / data rate (TS 38.101-1, 38.214, 38.306), 802.11ah MCS and sensitivity |
| MAC | 802.11 DCF (CSMA/CA) with collisions and hidden terminals, cellular uplink scheduler (round robin / proportional fair, HARQ) |
| Traffic | Periodic, Poisson and 3GPP TR 45.820 Annex E (IoT reporting) |
| Energy | Battery, tx/rx/idle/sleep power, PSM, eDRX and TWT |
| Results | Coverage, PDR, delay, throughput, energy and battery lifetime, 95 % confidence intervals, CSV/JSON export |

## Quick start

```
# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r scratch\requirements.txt
.venv\Scripts\python.exe scratch\main_simulation.py --nNodes=50 --verbose=true

# Linux / macOS
python3 -m venv .venv
.venv/bin/python -m pip install -r scratch/requirements.txt
.venv/bin/python scratch/main_simulation.py --nNodes=50 --verbose=true
```

More examples:

```
python scratch/main_simulation.py --nNodes=50 --radio=5g --verbose=true
python scratch/main_simulation.py --nNodes=40 --radio=nbiot --traffic=periodic --simulIteration=5
python scratch/main_simulation.py --nNodes=40 --config=scratch/examples/config.json --output=results
```

Run the tests:

```
python -m pytest scratch/tests
```

## Repository layout

```
scratch/   network simulator (entry point: scratch/main_simulation.py)
src/       SimPy 4.1.2 source (used when SimPy is not installed)
tests/     SimPy test suite
docs/      SimPy documentation
```

The simulator is documented in [`scratch/README.md`](../scratch/README.md):
command-line options, settings file, model details and how to extend it.

## Author

The network simulator (`scratch/`) was written by Daniel Frazão.

## License

SimPy is distributed under the MIT license (see [`LICENSE.rst`](../LICENSE.rst)).
The original SimPy README is kept in [`README.rst`](../README.rst).
