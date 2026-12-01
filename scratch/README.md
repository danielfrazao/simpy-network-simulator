# SimPy wireless IoT network simulation

Discrete-event simulation of wireless IoT networks built on SimPy: static
nodes, area coverage, radio propagation models (3GPP / IEEE), physical
layer, MAC layer, traffic, energy, metrics and configuration.

## Structure

```
scratch/
  main_simulation.py   # entry point: CLI, SimPy environment, iterations, export
  settings.py          # settings dataclasses + JSON/YAML loader
  network.py           # assembles nodes + gateway + radio + MAC + traffic + energy
  node.py              # Node class and static node placement
  coverage.py          # area coverage (grid based)
  radio/               # propagation models (common RadioProfile interface)
    base.py            #   RadioProfile: path loss, shadowing, LOS, RSSI
    nr5g.py            #   5G NR - 3GPP TR 38.901 (UMa, UMi, RMa, InH mixed/open)
    o2i.py             #   O2I penetration - TR 38.901 7.4.3 (low, high, car)
    fading.py          #   Rician/Rayleigh fast fading, K-factor TR 38.901, Jakes
    wifi_halow.py      #   Wi-Fi HaLow - IEEE 802.11ah TGah model
    cellular_iot.py    #   NB-IoT and LTE-M - TR 36.942 / TR 45.820 / TR 36.888
  phy/                 # physical layer
    units.py, noise.py #   dB/dBm conversions, thermal noise
    link.py            #   link budget, SINR, (attenuated) Shannon - TR 36.942
    nr_phy.py          #   numerology, N_RB (TS 38.101-1), CQI (TS 38.214), rate (TS 38.306)
    halow_phy.py       #   802.11ah MCS 0-10, rates, sensitivity, S1G timing
  mac/                 # medium access (SimPy processes)
    packet.py          #   Packet and PacketFactory
    traffic.py         #   periodic, Poisson, TR 45.820 Annex E (MAR) traffic
    channel.py         #   LinkTable + SharedChannel (CCA, interference, collisions)
    csma_ca.py         #   802.11 DCF (CSMA/CA) with S1G timing
    scheduler.py       #   cellular uplink scheduler (RR / PF, HARQ)
  energy/              # energy
    battery.py         #   battery capacity and lifetime
    power_model.py     #   tx/rx/idle/sleep power, presets, EnergyMonitor
    power_saving.py    #   PSM, eDRX, TWT
  metrics/             # results
    collector.py       #   PDR, delay, throughput, 95 % confidence intervals
    export.py          #   CSV / JSON export
  examples/config.json # example settings file
  tests/               # pytest suite (one file per feature)
```

## Setup

From the repository root, create a virtual environment and install the
dependencies:

```
# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r scratch\requirements.txt

# Linux / macOS
python3 -m venv .venv
.venv/bin/python -m pip install -r scratch/requirements.txt
```

If SimPy is not installed, `main_simulation.py` and the tests use the SimPy
source in `src/` of this repository. PyYAML is optional (YAML settings).

In PyCharm: select `.venv` as the project interpreter, mark `scratch` as
*Sources Root* and create a Python run configuration with script
`scratch/main_simulation.py` and the repository root as working directory.

## Run

From the repository root:

```
python scratch/main_simulation.py --nNodes=50 --simulIteration=1 --verbose=true
python scratch/main_simulation.py --nNodes=50 --radio=5g --verbose=true
python scratch/main_simulation.py --nNodes=50 --radio=nbiot --traffic=periodic
python scratch/main_simulation.py --nNodes=40 --config=scratch/examples/config.json --output=results
```

| Argument | Default | Description |
|---|---|---|
| `--nNodes` | 50 | Number of nodes |
| `--simulIteration` | 1 | Number of independent iterations |
| `--verbose` | false | Print positions, RSSI sample and coverage over time |
| `--seed` | 42 | Base random seed (iteration *i* places nodes with `seed + i`) |
| `--radio` | wifi | `wifi`, `5g`, `nbiot` or `ltem` |
| `--traffic` | none | `none`, `periodic`, `poisson` or `tr45820` |
| `--config` | - | JSON/YAML settings file (see `settings.py`) |
| `--output` | - | Directory for CSV/JSON results |

Command-line arguments override the settings file. Without `--traffic`
the simulation only places the nodes and measures the coverage.

## Tests

```
python -m pytest scratch/tests
```

194 tests, one file per feature: `test_base`, `test_radio_wifi`,
`test_radio_nr5g`, `test_radio_cellular_iot`, `test_fading`, `test_phy`,
`test_mac`, `test_energy`, `test_metrics`, `test_settings`, `test_network`.

## How it works

- Nodes are placed at random **static** positions (reproducible by seed).
  Radio, traffic and MAC use independent random streams, so changing them
  never moves the nodes.
- `radio.rssi_dbm(distance, rng)` gives the RSSI at a distance. Without
  `rng` it is deterministic; with `rng` the LOS state and log-normal
  shadowing are random.
- A SimPy process (`coverage_monitor`) samples the coverage every time step.
- With traffic enabled, every node sends packets to a gateway at the
  center of the area:
  - **Wi-Fi HaLow:** 802.11 DCF over a shared channel with carrier sense,
    interference, collisions, hidden terminals, retries and ACKs. The MCS
    comes from the received power at the access point.
  - **5G / NB-IoT / LTE-M:** a base-station uplink scheduler (round robin
    or proportional fair) with HARQ. 5G picks the number of PRBs that
    maximizes the rate (power-limited UE); NB-IoT/LTE-M use repetitions
    (coverage enhancement) when the coupling loss exceeds 144 dB.
  - Each node has an `EnergyMonitor` (tx/rx/idle/sleep) with a battery and
    an optional power-saving policy (PSM, eDRX, TWT).
- Results: PDR, delay (mean, p50, p95, max), throughput, drops by reason,
  energy, power, battery lifetime; mean and 95 % CI over iterations.

## Radio models

```python
from radio import create_radio

wifi = create_radio('wifi', scenario='indoor', frequency_hz=868e6)
nr = create_radio('5g', scenario='UMi', o2i='low', los_mode='auto')
nb = create_radio('nbiot', extra_loss_db=20)   # deep indoor
nr.rssi_dbm(120)          # mean RSSI (dBm)
nr.rssi_dbm(120, rng)     # with random LOS state + shadowing
nb.coverage_class(150)    # CE level and repetitions
```

| Radio | Standard | Scenarios | Defaults |
|---|---|---|---|
| `5g` | 3GPP TR 38.901 7.4 (Table 7.4.1-1, 7.4.2-1), O2I 7.4.3 | `UMa`, `UMi`, `RMa`, `InH` | 3.5 GHz (n78), 20 MHz, 30 kHz SCS |
| `wifi` | IEEE 802.11ah TGah (outdoor = 3GPP TR 36.814 macro at 900 MHz; indoor = TGn D) | `macro`, `pico`, `indoor` | 900 MHz, 1 MHz, 20 dBm |
| `nbiot` | 3GPP Rel-13; TR 36.942 macro path loss, TR 45.820 | - | 900 MHz, 180 kHz, 23 dBm, MCL 164 dB |
| `ltem` | 3GPP Rel-13; TR 36.942 macro path loss, TR 36.888 | - | 900 MHz, 1.08 MHz, 23 dBm, MCL 155.7 dB |

Why Wi-Fi HaLow for IoT: sub-1 GHz (long range, wall penetration), low
power (Target Wake Time) and thousands of stations per access point.

Power presets in `energy/power_model.py` are illustrative: replace them
with the datasheet of the module you want to model (or override them in
the settings file under `energy.power_profile`).

## Extending

- New radio: subclass `RadioProfile`, implement `mean_path_loss_db` and
  `shadowing_std_db` (optionally `los_probability`), then
  `register_radio('name', MyProfile)`.
- If node positions change during a run, call
  `network.links.refresh(nodes)` so the link table follows the nodes.
- New time series: `metrics.record('name', env.now, value)`; it is
  exported to `iteration_<i>_series.csv` and averaged in the summary.

## Author

Daniel Frazão
