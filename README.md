# AAO Color Filter · Probabilistic Inverse Design

Given a target transmittance spectrum, a mixture density network (MDN) proposes geometries for a nanoporous AAO Fabry–Perot color filter. A forward neural network (FNN) predicts the candidates’ spectra, a color calculation measures how closely they match the target, and selected candidates are checked with finite-difference time-domain (FDTD) simulations.

[Quick start](#quick-start) · [Spectrum to color](#how-the-color-difference-is-calculated) · [Companion FNN](https://github.com/youngjae0213/AAO-Color-Filter-Forward-Neural-Network) · [Paper](https://doi.org/10.1021/acsaom.6c00260)

![MIDAS workflow showing a synthetic target spectrum, MDN candidate generation, FNN screening with color difference, and FDTD verification](assets/inverse-design-workflow.png)

## Why the inverse problem has multiple answers

Pore radius, pore period and AAO cavity thickness all influence the optical path. A change in one dimension can offset a change in another, giving two distinct filters similar transmittance spectra. A model that produces one geometry by minimizing squared parameter error can average across plausible designs. The average geometry can have an optical response that misses the target.

MIDAS uses the full **400–700 nm target spectrum** as the inverse input. The spectrum retains wavelength information that is collapsed when it is converted to three color coordinates. The study generated spectra for **22,491** FDTD-simulated geometries, varying pore radius, pore period and AAO thickness while holding both silver layers at **20 nm**. [Study methods](https://doi.org/10.1021/acsaom.6c00260)

## From a spectrum to candidate filters

| Step | What happens |
| --- | --- |
| **1. Learn the geometry distributions** | Standardize the 301 transmittance values and min–max scale the geometry. For each parameter, the MDN predicts the mean μ, standard deviation σ and weight π of each Gaussian component. Negative log-likelihood rewards distributions that assign high likelihood to the training geometries. |
| **2. Generate candidate structures** | Candidate 0 takes the mean of the highest-weight component for each parameter. For additional candidates, draw a component using its weight, sample its Gaussian and convert the result back to nanometers. The sampler bounds each parameter to its training range and holds constant dimensions at their training values. |
| **3. Screen the optical response** | The mixtures are per parameter, so a combination can still be invalid. The script flags non-positive dimensions and pore overlap, then uses the FNN to predict a spectrum for each remaining candidate. It reports spectral RMSE and orders the candidates by **ΔE<sub>2000</sub>** (CIEDE2000) within each target. |
| **4. Confirm selected candidates** | Re-simulate shortlisted geometries with an electromagnetic solver to check the FNN prediction. FDTD can confirm whether a candidate reproduces the intended optical response under the modeled conditions. |

This workflow lets several geometries remain useful even if they differ from the geometry that generated the target. A low ΔE<sub>2000</sub> indicates a close color match under the chosen viewing conditions. Spectral RMSE additionally shows how closely the curves agree wavelength by wavelength.

## How the color difference is calculated

The research workflow first converted spectra to color coordinates in MATLAB (`Lab.m`), then compared pairs of Lab coordinates in Python (`DeltaE2000.py`). Both steps run in Python in this repository. See [`forward_validation.py`](forward_validation.py).

1. **Weight the spectrum by the viewing conditions.** For each wavelength from 400 through 700 nm, multiply the transmittance by the D65 illuminant power and each of the CIE 1931 2° observer color-matching functions, x̄, ȳ and z̄. D65 represents a standard daylight illuminant.
2. **Integrate to CIE XYZ.** Sum the three weighted curves and normalize so a fully transmitting filter gives Y = 1 (Y = 100 on the original MATLAB scale). Use the original MATLAB D65 reference white (95.047, 100.000, 108.883 on the Y = 100 scale) to convert XYZ into CIE L\*a\*b\*, where L\* represents lightness, a\* the green–red axis and b\* the blue–yellow axis.
3. **Compare the two Lab triplets.** Apply the CIEDE2000 formula to the target and predicted colors. It weights differences in lightness, chroma and hue. The study treats **ΔE<sub>2000</sub> ≤ 2** as the color-match threshold. [Study evaluation method](https://doi.org/10.1021/acsaom.6c00260)

The Python version obtains the D65 spectrum and observer functions from Colour and uses its implementation of the color difference formula. During color conversion the code bounds transmittance to [0, 1]. The spectrum RMSE is calculated from the original predicted values. Historical MATLAB workbooks supplied their own sampled tables, so the coordinates can differ slightly when the same spectra are processed here.

## What the study reports

After the MDN-proposed geometries were evaluated with FDTD, **71.8%** of **3,374 independent test samples** had ΔE<sub>2000</sub> ≤ 2, with a median ΔE<sub>2000</sub> of **0.88** (Supporting Information, Table S2). Figure 4 compares the target FDTD spectra with responses from MDN-proposed geometries evaluated by both the FNN and FDTD. The FNN supports large-scale screening, and the FDTD runs check selected structures against the original simulation method. [Article and Supporting Information](https://doi.org/10.1021/acsaom.6c00260)

## Quick start

Use Python 3.11 in a virtual environment. The [synthetic example](dataset_example.csv) contains 18 fictional geometries and analytically generated spectra. The companion FNN repository uses the same example. This run checks training and sampling on CPU.

```bash
python -m pip install -r requirements.txt
python mdn_inverse_design.py train --data dataset_example.csv --epochs 2 --device cpu --output-dir outputs/demo
python mdn_inverse_design.py predict --data dataset_example.csv --checkpoint outputs/demo/mdn_spectrum.pt --samples 4 --output outputs/demo/candidates.csv
```

## Train and validate with your own spectra

Use a CSV or the first worksheet of an XLSX workbook. Training requires the geometry and one optical response. Prediction only requires the response used to train the checkpoint.

| Role | Columns |
| --- | --- |
| Geometry, in nm | `r_nm` (pore radius), `p_nm` (pore period), `topAg_nm`, `AAO_nm`, `botAg_nm` |
| Spectrum, transmittance fraction | `T_400` through `T_700`, inclusive, at 1 nm intervals |
| Coordinates for the direct Lab workflow | `L`, `a`, `b` |

Train the [companion FNN](https://github.com/youngjae0213/AAO-Color-Filter-Forward-Neural-Network#train-on-your-fdtd-data) on the same table, row order and seed to align the held-out split. Then pass its `fnn_spectrum.pt` checkpoint to the MDN commands.

```bash
python mdn_inverse_design.py train --data data/spectra.csv --forward-checkpoint ../AAO-Color-Filter-Forward-Neural-Network/outputs/midas/fnn_spectrum.pt --output-dir outputs/midas
python mdn_inverse_design.py predict --data data/targets.csv --checkpoint outputs/midas/mdn_spectrum.pt --forward-checkpoint ../AAO-Color-Filter-Forward-Neural-Network/outputs/midas/fnn_spectrum.pt --samples 300 --minimum-sigma 0.05 --output outputs/midas/candidates.csv
```

The `midas` profile uses six hidden layers (64, 128, 128, 128, 128, 128) and ten mixture components for each parameter. It trains with Adam for 2,000 epochs by default, uses a softmax temperature that decreases from 2.5 to 1, and selects the checkpoint by validation negative log-likelihood. The example inference command draws 300 additional candidates with a minimum Gaussian width of 0.05 in normalized geometry space, as used for the two illustrative targets in Supporting Information Figure S2. The published benchmark uses the original research data and experiment setup. [Article and Supporting Information](https://doi.org/10.1021/acsaom.6c00260)

## Read the outputs

| File | Use |
| --- | --- |
| `mdn_spectrum.pt` or `mdn_lab.pt` | Load the trained model, mixture count, preprocessing and column order |
| `history.csv` | Review training and validation negative log-likelihood by epoch |
| `test_predictions.xlsx` | Compare actual and representative predicted geometry for held-out rows |
| Candidate CSV or XLSX | Inspect and sort proposed geometries for each target |

With a forward checkpoint, the held-out and candidate files include target and predicted Lab and `delta_e_2000`. Spectrum mode also includes `spectrum_rmse`. Rows that fail the geometry check retain their candidate values with blank scores.

## Earlier Lab workflow

Use `train --input lab --profile baseline` for the earlier Lab-to-geometry workflow and pair it with an FNN Lab checkpoint for color scoring. Trusted legacy `mdn_best.pt`, `FNN_T.pth`, and `FNN_Lab.pth` files can be opened with `--trust-legacy-checkpoint`.

## Reuse and research data

The demonstration data and the example spectra in the workflow figure are synthetic. For code or figure reuse inquiries, contact the repository owner. For the study results and research data requests, see the article and its data availability statement. [Article and Supporting Information](https://doi.org/10.1021/acsaom.6c00260)

## Citation

H. J. Cho, Y. Lee, K. W. Jeong, D. Lee, and Y. S. Do. “Probabilistic Inverse Design of Nanoporous Fabry–Perot Color Filters via Mixture Density Networks.” *ACS Applied Optical Materials* 4 (7), 2155–2164 (2026). H. J. Cho and Y. Lee contributed equally. [DOI 10.1021/acsaom.6c00260](https://doi.org/10.1021/acsaom.6c00260).
