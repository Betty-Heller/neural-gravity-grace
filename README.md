# neural-gravity-grace

Deep learning-based signal separation and de-noising of GRACE/GRACE-FO temporal gravity data.

The algorithm is based on a multi-channel U-Net architecture and separates individual signal and noise components when given their sum. It is trained on simulated temporal gravity signal and noise components and subsequently tested on real GRACE/GRACE-FO data.

This code builds upon the [neural-gravity](https://github.com/Betty-Heller/neural-gravity) software (Heller-Kaikov et al., 2026). It extends neural-gravity with:
- the preprocessing of real GRACE Level 2B data;
- the preprocessing of the simulated noise;
- testing the trained model on real data.

## Folder structure

The code expects the following folder structure (the repository is the `Code/` folder):

```
<project>/
├── Code/                        # this repository
│   ├── preprocess_sim_data.py   # download + preprocess ESA ESM 3 components (B, H, I)
│   ├── preprocess_noise_data.py # preprocess simulated GRACE-type noise (G_30d_MC_corr)
│   ├── preprocess_real_data.py  # download + preprocess COST-G Level 2B and GFZ GAC data
│   ├── variables.py             # all settings (components, years, network and training parameters)
│   ├── main_local.py            # runs the pipeline on a local machine
│   ├── main_cluster.py          # runs the pipeline on an HPC cluster (started by run_cluster.sbatch)
│   ├── run_cluster.sbatch       # SLURM job script
│   ├── pipeline/                # pipeline steps 01 (training data), 01a (real input data), 02 (training), 03 (test), 04 (test on real data)
│   ├── functions/               # helper, data handling, training and plotting functions
│   └── cartopy_data/            # coastline shapefiles for plotting
├── Data/                        # created by the preprocessing scripts
│   ├── ESA_ESM/{B,H,I,G_30d_MC_corr}/720h_168h_shifted_yearly_mean_subtracted/
│   └── COSTG_RL02_GRAVIS_L2B_noATMmass/unfiltered/720h_yearly_mean_subtracted/
└── Models/<model_id>/           # one folder per run (training/test data, checkpoints, logs, figures, copy of the code)
```

## Installation

Tested with Python 3.13 on Linux, with an NVIDIA GPU:

```bash
mkdir <project> && cd <project>
git clone https://github.com/Betty-Heller/neural-gravity-grace Code
cd Code
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

See the comments in `requirements.txt` for GPU-specific notes and for CPU-only machines. The download steps of the preprocessing scripts also need `wget` and `gunzip`.

## Usage

All scripts are run from within `Code/`.

1. **Preprocess the data.** Each script writes to `../Data/` and deletes its downloads and intermediate files at the end:
   ```bash
   python preprocess_sim_data.py    # ESA ESM 3 (2007–2020); ~20 GB of temporary disk space per component
   python preprocess_noise_data.py  # needs the noise sample file (see below)
   python preprocess_real_data.py   # COST-G Level 2B + GFZ GAC (2002–2025)
   ```
2. **Adjust the settings** in `variables.py` if needed. The defaults are those used in the paper:
   - components B, H, I and G_30d_MC_corr;
   - training years 2007–2018, validation year 2019, test year 2020.
3. **Run the pipeline:**
   ```bash
   python main_local.py                 # local machine
   sbatch run_cluster.sbatch            # HPC cluster (first adapt the paths and resources in run_cluster.sbatch and the data_folder in main_cluster.py)
   ```
   The pipeline does the following steps:
   - creates the training and test data;
   - trains the model;
   - tests it on the simulated test year;
   - applies it to the real GRACE/GRACE-FO data.

   All results are written to `../Models/<model_id>/`.

## Data

- **ESA Earth System Model 3:** downloaded automatically from [GFZ ISDC](https://isdc-data.gfz.de/future_missions/esaesm/ESAESM3/).
- **COST-G RL02 Level 2B (GravIS)** and **GFZ GAC (RL06/RL06.3):** downloaded automatically from [GFZ ISDC](https://isdc-data.gfz.de/).
- **Simulated GRACE-type noise** (Monte Carlo simulations, TUM; Schlaak et al., 2026): available upon request from Marius Schlaak. Put the file in the folder Data/G_30d_MC_noise/.

## License and citation

The code is licensed under the [MIT License](LICENSE). If you use it, please cite the paper below (see also [CITATION.cff](CITATION.cff)).

## References

- Heller-Kaikov B, Schlaak M, Pail R, Soja B: De-noising and Signal Separation in GRACE-type Temporal Gravity Data Using Deep Learning (*in preparation*).
- Heller-Kaikov B, Pail R, Werner M (2026): Neural network-based framework for signal separation in spatio-temporal gravity data. Comput Geosci 207:106057. https://doi.org/10.1016/j.cageo.2025.106057
