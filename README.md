# Unsupervised Ocean Feature Discovery from SWOT SSHA using Sparse Autoencoders

**Yao Yu** · Scripps Institution of Oceanography, UCSD

> *Can we let satellite data tell us what ocean features are there — without any human labels?*

This repository applies **sparse autoencoders (SAEs)** — a mechanistic interpretability tool developed for understanding large language models — to SWOT KaRIn sea surface height anomaly (SSHA) data. The model learns a dictionary of physically interpretable ocean features entirely unsupervised.

---

## Highlights

- 🌊 **Unsupervised** — no hand labels required; features emerge from data alone
- 🧠 **Mechanistic interpretability** applied to Earth science for the first time
- 🛰️ **SWOT KaRIn** — exploits the first wide-swath satellite altimeter at 2 km resolution
- 🗺️ **Geographic & temporal analysis** — where and when each feature type occurs
- 🌋 **Taylor column detection** — novel SAE-based method for seamount-trapped vortices

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| `00_ssha_data_prep.ipynb` | Load SWOT L2 NetCDF, quality masking, swath splitting, 24×24 patch extraction with Hann window normalization |
| `01_build_sae.ipynb` | SAE architecture, training loop, λ tuning, loss curves |
| `02_visualize_features.ipynb` | Feature atlas, manual categorization, geographic activation maps, temporal coherence |
| `03_taylor_columns.ipynb` | Taylor column detection pipeline — variance maps, seamount cross-reference, temporal analysis |

---

## Method

### Data
- **Source**: SWOT L2 KaRIn Expert SSH (`ssha_karin_2`) — Cal/Val phase (~2,700 files, 1-day repeat)
- **Region**: California Current + Gulf Stream (Cal/Val ground tracks)
- **Preprocessing**: quality masking → swath split → 24×24 px (48×48 km) patches → z-score + 2D Hann window
- **Split**: 80% train / 20% validation (~230,000 / 57,000 patches)

### Sparse Autoencoder
```
Input (24×24) → Encoder [Conv(1→16→32→64) + MaxPool×2 + Linear] → Latent (512, ReLU sparse)
             → Decoder [Linear + Upsample×2 + Conv(64→32→16→1)] → Reconstruction (24×24)

Loss = MSE(reconstruction, input) + λ × mean(|latent|)
```
- **λ = 0.03** (tuned to achieve 5–15% active neurons per patch)
- Optimizer: Adam lr=1e-3, ReduceLROnPlateau(patience=5)
- 50 epochs, batch size 64

### Feature Interpretation
Each neuron's **receptive field** = average of the top-30 patches that maximally activate it. Averaging cancels noise and reveals the coherent structure the neuron detects.

---

## Results (Cal/Val phase)

### Discovered Feature Categories (66 active neurons)

| Category | Count | Description |
|----------|-------|-------------|
| `warm_eddy` | 9 | Circular positive SSHA — anticyclonic |
| `cold_eddy` | 11 | Circular negative SSHA — cyclonic |
| `dipole` | 13 | Warm+cold pair — eddy interactions |
| `front` | 5 | Elongated linear SSH gradients |
| `strain` | 15 | Saddle / multi-pole deformation fields |
| `noise` | 13 | No coherent structure |

### Geographic Activation Maps
- **Fronts & strain**: preferentially activate at high latitudes (ACC, subpolar fronts, Gulf Stream extension)
- **Warm/cold eddies**: ubiquitous across all latitudes
- **Noise**: uniformly distributed — validates classification

### Temporal Coherence (Cal/Val 1-day repeat, ~98 days)
- **N454 (warm_eddy)** at California Current: fires at every orbit pass → persistent warm eddy presence
- **N177 (front)** at Gulf Stream: clear downward trend April→July 2023 → seasonal SST gradient weakening captured without any temporal labels

---

## Taylor Column Detection

Taylor columns are topographically trapped vortices above seamounts. A key insight:

> MDT removes the permanent (mean) Taylor column signal. In SSHA, the column appears as **alternating warm and cold anomalies** around the seamount mean — so we look for **variance** of combined eddy activation, not mean.

**Detection score** = persistence × variance at each grid cell, cross-referenced with the Wessel seamount catalog.

**Priority Cal/Val targets**: Davidson Seamount (35.7°N, 122.4°W), Pioneer Seamount (37.0°N, 123.4°W)

---

## Connection to Mechanistic Interpretability

This work applies the same mathematical framework as Anthropic's ["Towards Monosemanticity"](https://transformer-circuits.pub/2023/monosemantic-features) to geophysical data. Where Anthropic's SAE finds semantic features inside a language model's activations, our SAE finds physical features inside ocean satellite observations.

> *"The same mathematics that finds concepts inside Claude finds features inside the ocean."*

To our knowledge, this is the first application of mechanistic interpretability techniques to Earth science data.

---

## Planned Validation

1. **AVISO eddy atlas** — precision/recall of warm/cold eddy neuron activations vs. tracked eddy positions
2. **PACE chlorophyll-a** — cold eddy upwelling → chlorophyll hotspots collocated with cold_eddy neurons
3. **Oceananigans simulation** — numerical model with known Taylor column for ground truth comparison

---

## Requirements

```bash
pip install numpy scipy matplotlib cartopy netCDF4 torch torchvision
```

---

## Citation

If you use this code or build on this work, please cite:

```
Yu, Y. (2024). Unsupervised Ocean Feature Discovery from SWOT SSHA using Sparse Autoencoders.
GitHub: https://github.com/[your-username]/[repo-name]
Scripps Institution of Oceanography, University of California San Diego.
```

---

## License

MIT License © 2024 Yao Yu

Permission is hereby granted, free of charge, to any person obtaining a copy of this software to use, copy, modify, and distribute, subject to the condition that the original author (**Yao Yu, Scripps Institution of Oceanography, UCSD**) is credited in any derivative work, publication, or redistribution.

---

*Questions or collaborations: yaoyu.9404@gmail.com*
