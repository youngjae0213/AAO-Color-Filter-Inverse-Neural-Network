# AAO Color Filter · Probabilistic Inverse Design

Given a target transmittance spectrum, a mixture density network (MDN) proposes geometries for a nanoporous AAO Fabry–Perot filter. **Different geometries can produce similar optical responses**, so the MDN models a distribution for each parameter. A forward neural network (FNN) predicts the candidates' spectra so they can be screened before FDTD re-simulation. [Forward surrogate](https://github.com/youngjae0213/AAO-Color-Filter-Forward-Neural-Network) · [Paper](https://doi.org/10.1021/acsaom.6c00260)

![MIDAS workflow from a target spectrum through Gaussian mixture predictions, FNN screening and FDTD verification](assets/inverse-design-workflow.png)

## What the study evaluated

- **Design.** Use a full transmittance spectrum at 1 nm intervals from 400 to 700 nm. For each geometry parameter, predict the mean μ, standard deviation σ and weight π of each Gaussian component. Pore radius, period and AAO thickness varied in the study. Both Ag layers were fixed at 20 nm.
- **Screening.** Run candidate geometries through the FNN, convert both spectra to CIE Lab and compute **CIEDE2000 (ΔE₀₀)**. The study used ΔE₀₀ ≤ 2 as the color-matching threshold and re-simulated selected designs with FDTD.
- **Published result.** Table S1 reports **71.8%** of **3,374 independent test samples** at ΔE₀₀ ≤ 2, with a median ΔE₀₀ of **0.88**. [Article and Supporting Information](https://doi.org/10.1021/acsaom.6c00260)

## Run the example

Use Python 3.11 in a virtual environment. The five spectra come from the example workbook in the companion repository. The example checks that training and sampling run on CPU.

```bash
python -m pip install -r requirements.txt
python mdn_inverse_design.py train --data dataset_example.csv --epochs 2 --device cpu --output-dir outputs/demo
python mdn_inverse_design.py predict --data dataset_example.csv --checkpoint outputs/demo/mdn_spectrum.pt --samples 4 --output outputs/demo/candidates.csv
```

The output includes candidate 0, formed from the mean of the highest-weight component for each parameter, plus the requested random draws. Sampled candidates are bounded by the training ranges. A geometry check flags non-positive dimensions and overlapping pores (`2 × radius > period`). A candidate that passes this check can be evaluated with the FNN.

## Train and validate with your data

Use a CSV or the first worksheet of an XLSX workbook. Training requires all five geometry columns and the selected optical response. Prediction requires only that response, with the mode determined from the checkpoint.

| Role | Required columns |
| --- | --- |
| Geometry, in nm | `r_nm`, `p_nm`, `topAg_nm`, `AAO_nm`, `botAg_nm` |
| Spectrum, transmittance fraction | `T_400` through `T_700`, inclusive |
| Lab, when using `--input lab` | `L`, `a`, `b` |

Train the companion FNN on the same spectrum table, row order and seed to align the held-out split. Provide its checkpoint to score the MDN's held-out representative predictions and new target candidates.

```bash
python mdn_inverse_design.py train --data data/spectra.csv --forward-checkpoint ../AAO-Color-Filter-Forward-Neural-Network/outputs/midas/fnn_spectrum.pt --output-dir outputs/midas
python mdn_inverse_design.py predict --data data/targets.csv --checkpoint outputs/midas/mdn_spectrum.pt --forward-checkpoint ../AAO-Color-Filter-Forward-Neural-Network/outputs/midas/fnn_spectrum.pt --samples 300 --minimum-sigma 0.05 --output outputs/midas/candidates.csv
```

With forward validation, candidates are ordered by ΔE₀₀ within each target. The export includes target and predicted Lab, ΔE₀₀, and spectrum RMSE for candidates that pass the geometry check. Spectral color integration uses D65 and the CIE 1931 2° observer. The sampling width floor of 0.05 is in normalized geometry space and matches the inference setting described for the two examples in Figure S2. FDTD generation and final re-simulation are run separately using an electromagnetic solver.

The default `midas` profile uses six hidden layers (64, 128, 128, 128, 128, 128), ten mixture components per parameter, Adam and negative log-likelihood. Training standardizes the optical inputs and min–max scales the geometry. The softmax temperature starts at 2.5 and decreases to 1. This implementation selects its checkpoint by validation NLL and uses a seeded split. The article's benchmark uses the original dataset and experiment setup. [Publication and data availability](https://doi.org/10.1021/acsaom.6c00260)

## Outputs

| File | Contents |
| --- | --- |
| `mdn_spectrum.pt` or `mdn_lab.pt` | Trained model, mixture count, preprocessing and column order |
| `history.csv` | Training and validation negative log-likelihood by epoch |
| `test_predictions.xlsx` | Actual and predicted geometry for held-out rows, plus forward scores when enabled |
| Candidate CSV or XLSX | Candidate geometries, geometry checks and optional FNN validation scores |

## Earlier Lab workflow

Run `train --input lab --profile baseline` with a Lab training table. For color scoring, pair it with the companion Lab checkpoint. Trusted legacy `mdn_best.pt`, `FNN_T.pth`, and `FNN_Lab.pth` files from the original scripts can be opened with `--trust-legacy-checkpoint`.

The [original example workbook](results/example_predictions.xlsx) records an earlier Lab run. Its historical `DeltaE` column uses Euclidean Lab distance (ΔE₇₆). Its `t_AAO` and `t_Ag_top` headers are transposed in both geometry sections. New exports label the geometry by name and report CIEDE2000 when a forward checkpoint is provided.

## Citation

H. J. Cho, Y. Lee, K. W. Jeong, D. Lee, and Y. S. Do. “Probabilistic Inverse Design of Nanoporous Fabry–Perot Color Filters via Mixture Density Networks.” *ACS Applied Optical Materials* 4 (7), 2155–2164 (2026). H. J. Cho and Y. Lee contributed equally. [DOI 10.1021/acsaom.6c00260](https://doi.org/10.1021/acsaom.6c00260).
