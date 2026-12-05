# CAOS-IDS: evaluation pitfalls in cross-architecture open-set IoT malware detection

This repository holds the code, configuration and per-seed results for the paper
*Pseudo-Replication, Architecture Leakage and Threshold Drift in Cross-Architecture Open-Set
IoT Malware Detection* (M. Z. Ahmed, J. Singh, H. Fatima).

The CIC-YNU-IoTMal2026 dataset is **not** included. Download it from the Canadian Institute for
Cybersecurity (https://www.unb.ca/cic/datasets/ynu-iot-2026.html) and place it at `../Dataset`
relative to this folder, with one sub-folder per architecture (`arm/`, `mips/`, `mipsel/`, `x86/`).
The IoT-23 replication uses the public IoT-23 dataset (Garcia et al., 2020,
doi:10.5281/zenodo.4743746, CC BY 4.0).

## Layout

| Path | Contents |
|---|---|
| `config_caos.yaml` | Every training and evaluation setting used in the paper |
| `data/caos/schema.json` | Final 377-feature cross-architecture schema (44 leaking features excluded) |
| `src/caos/` | Schema, splits, model, losses, training, metrics, cluster bootstrap, figures, tables |
| `src/caos/tests/` | Unit tests (`python -m pytest src/caos/tests -q`) |
| `results/caos/E*.json` | Per-seed results of experiments E1–E7 (seeds 42–46) |
| `results/caos/baselines/` | Per-seed results of RF, XGBoost, LightGBM and the plain MLP |
| `results/caos/cluster_eval/` | Hash-cluster bootstrap intervals, design effects, calibration rules, ARM diagnostic |
| `results/caos/dose_response*/` | Leakage dose-response (proxy models and full CAOS-IDS) |
| `results/caos/arch_std/` | Per-architecture standardisation runs |
| `results/caos/tables/` | LaTeX tables as generated from the results |
| `results/caos/iot23/` | IoT-23 pseudo-replication results |

## Setup

Python 3.12, CUDA 12.1 (CPU works but is slow):

```
python -m venv venv312
venv312/Scripts/python -m pip install -r requirements_caos.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

## Reproduce

Run every command from this folder.

```
python src/caos/census.py --data-root ../Dataset --out results/caos/census.csv
python src/caos/build_dataset.py --data-root ../Dataset --schema data/caos/schema.json --out-dir data/caos/fused
python src/caos/run_experiments.py --config config_caos.yaml --all        # E1-E7, five seeds, resumable
python src/caos/run_cluster_eval.py --n-boot 1000                         # cluster bootstrap, design effect, calibration
python src/caos/run_cluster_eval.py --only deff --deff-all-models
python src/caos/run_cluster_eval.py --only drift,lofo
python src/caos/dose_response.py                                          # leakage dose-response (proxies)
python src/caos/compute_queue.py                                          # full-model dose-response and E5b arch-std units
python src/caos/run_arch_std.py
python src/caos/arm_diagnostic.py                                         # ARM open-set diagnostic (saved predictions)
python src/caos/iot23_replication.py ../Dataset_IoT23                     # IoT-23 replication
python src/caos/tables.py --out-dir results/caos/tables
python src/caos/figures.py --results-dir results/caos --out-dir results/caos/figures
```

`run_experiments.py` writes prediction dumps to `results/caos/predictions/`. Those dumps are
required by `run_cluster_eval.py` and `arm_diagnostic.py`, and are not included here because of
their size (several GB).

For IoT-23, download `bro/conn.log.labeled` of each of the 23 scenarios from
https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/ into
`../Dataset_IoT23/<scenario>.conn.log.labeled`. The paper used the first 30 MB of each log
(`curl -r 0-31457279`). Two scenarios (CTU-Honeypot-Capture-7-1 and CTU-IoT-Malware-Capture-43-1)
returned HTTP 404 at this location, so the paper uses the remaining 21; a file without valid
flow rows contributes no flows.

## License

Code: MIT (see `LICENSE`). The datasets keep their own licences.
