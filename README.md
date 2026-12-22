# DermDefer: Who Pays for Safe Skin Cancer Triage? Skin-Tone Fairness of Deferral and Conformal Prediction

Official code for **DermDefer** (IEEE EMBC 2027, under review).

Deferring uncertain cases to a clinician and returning conformal prediction sets are the two standard ways to make a classifier safe. DermDefer audits both across Fitzpatrick skin types on frozen dermatology foundation models (CLIP, MONET, DINOv2), and proposes **Mal-Max**, a conformal malignancy threshold calibrated on a few malignant cases of dark skin that needs no skin type at deployment.

## Findings

Fitzpatrick17k, 16,040 images, three classes (benign, malignant, non-neoplastic), 5-fold cross-validation repeated 3 times.

- **Deferral works as a fairness safety valve.** Without V-VI images in training, CLIP misses 7.3 points more cancers on types V-VI than on I-II under full automation (p = 0.026); the gap is +0.1 when 20% of cases are deferred. The price is a higher referral rate for dark skin.
- **Marginal conformal sets over-cover dark skin** (V-VI minus I-II coverage: +4.0 to +4.3 points, p < 0.001).
- **Group-conditional calibration equalizes coverage but lowers malignant coverage on dark skin** to 86.6% (CLIP), 87.5% (MONET) and 85.3% (DINOv2) at a 90% target.
- **Mal-Max**: `q_mal = max(q_mal_calibration, q_mal_dark)`. With 10 or more malignant V-VI calibration cases, mean malignant coverage on types V-VI is 91.0 to 94.0%. With 20 cases the overall false malignant alarm rises from 24.5% to 34.4% (CLIP).
- **Mal-Max-PAC** controls the coverage of the given calibration set (probability at least 90%) instead of the average; it needs at least 22 malignant cases and costs more false alarms (47.1% for CLIP with 50 cases).

Conformal quantiles use the exact split-conformal definition, the ceil((n+1)(1-alpha))-th smallest calibration score.

## Repository structure

```
DermDefer/
├── D01_selective_audit.ipynb            # 1. selective prediction: risk-coverage, deferral rate, missed malignancy per group
├── D02_conformal.ipynb                  # 2. conformal prediction: marginal, group, class, group x class; LAC and APS
├── D03_malignancy_calibration.ipynb     # 3. Mal-Max, Mal-Max-PAC, Mal-Tone, Mal-Pooled vs. number of malignant V-VI cases
├── results/                             # generated: *_summary.txt, CSV, LaTeX tables (large .npz/.npy files are not tracked)
└── figures/                             # generated figures (PDF + PNG)
```

Run the notebooks in order: D03 reuses the per-fold probabilities saved by D02. Each notebook writes `results/<name>_summary.txt`.

## Requirements

```bash
conda create -n skin311 python=3.11 -y && conda activate skin311
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Tested on a single NVIDIA GTX 1080 Ti (11 GB).

## Data and expected layout

No images or annotations are redistributed here. Request [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) from its authors.

```
skin/
├── FairDerm/data/               # meta.csv, summary.json, features/img_{clip_l14,monet,dinov2_l}.npy
└── DermDefer/                   # this repository
```

The notebooks read the cleaned metadata, folds and frozen features from `../FairDerm/data`, which is produced by the data-preparation and feature-extraction notebooks of the [FairDerm](https://github.com/CH-YellowOrange/FairDerm) repository.

## Citation

```bibtex
@inproceedings{huang2027dermdefer,
  title     = {DermDefer: Who Pays for Safe Skin Cancer Triage? Skin-Tone Fairness of Deferral and Conformal Prediction},
  author    = {Huang, Cheng and Li, Yanmei and Hao, Zongbo and Chen, Anlong and Wang, Xiangxiang and Fan, Manping and Yu, Yongbin and Lin, Mao},
  booktitle = {Under review},
  year      = {2027}
}
```

## License

Code is released for research use. The datasets and pretrained encoders keep their own licenses.
