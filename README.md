# Robust Detection of Breast Cancer Metastases in Histopathology Images

Course project (AI). A controlled comparison of stain normalization, stain
augmentation and their combination on one baseline architecture (an
ImageNet-pretrained ResNet-18), evaluated on Camelyon17-WILDS with a hospital
held out at test time.

**Group members:** Widad Fatima Khan, Myrah Hussain, Romaisa Shazad

## Question
Hospitals stain their slides differently. A model trained on some hospitals can
get worse on a hospital it has never seen. Which cheap fix helps, and why?

Methods compared (same network, same data subset, same training budget):

| Method | What it does |
|---|---|
| `baseline` | flips and 90-degree rotations only |
| `hed` | random per-channel scaling in HED stain space during training |
| `vahadane` | Vahadane-style stain normalization to one reference (per-slide stain estimate) |
| `both` | normalization, then HED augmentation |

## Data and splits
Camelyon17-WILDS, 96x96 patches, a class-balanced subset sampled by slide.

| Split | Hospitals | Slides | Patches | Use |
|---|---|---|---|---|
| train | 0, 3, 4 | 24 | 40,000 | fit the model |
| id_val | 0, 3, 4 | 6 (held-out slides) | 8,000 | choose the decision threshold |
| ood_val | 1 | 10 | 8,000 | unseen-hospital validation |
| test | 2 | 10 | 85,054 (all) | sealed; scored once on 28 Nov 2026 with every setting frozen |

The official `id_val` split shares every slide with `train`, so we hold out whole
slides ourselves (checked by `tests/test_splits.py`).

## Final results (main ResNet-18, all patches, mean ± std over 5 seeds)
| Method | Hosp. 1 accuracy | Hosp. 1 AUC | Hosp. 2 accuracy | Hosp. 2 sensitivity | Hosp. 2 AUC | Hosp. 2 drop won back |
|---|---|---|---|---|---|---|
| baseline | 0.868 ± 0.014 | 0.977 | 0.735 ± 0.032 | 0.471 | 0.936 | – |
| hed | 0.887 ± 0.007 | 0.976 | 0.783 ± 0.019 | 0.568 | 0.958 | 22% |
| vahadane | 0.914 ± 0.004 | 0.974 | 0.939 ± 0.007 | 0.890 | 0.983 | 91% |
| both | 0.906 ± 0.010 | 0.971 | 0.953 ± 0.005 | 0.919 | 0.990 | 96% |

- On the sealed hospital 2 the baseline misses about half the tumours; normalisation wins back
  91–96% of the accuracy drop and raises AUC, so the hypothesis (a fix closes at least half the
  gap) holds there. On hospital 1 the gain comes mostly from the threshold (AUC flat).
- Pathology-pretrained backbones (`resnet18_histo`, `resnet50_histo`) start higher than the ImageNet
  ResNet-18 on hospital 2 without normalisation (baseline 0.803 and 0.761 against 0.735; 3 seeds
  against 5), but with normalisation all three reach 0.939–0.965, so the colour fix matters more
  than the pretraining.
- Metastasis size (ITC / micro / macro) measured from patches matches CAMELYON17's slide labels
  on 44 of 50 slides. On hospital 2 the baseline would under-stage 5 of 10 slides; normalisation
  about 1.
- Ablations (hospital 1, 3 seeds): HED strength σ (0.05 / 0.1 / 0.4) and the normalisation
  reference (one lab instead of pooled) change accuracy by at most 2 points, and AUC stays at
  0.946–0.958. Both does best with light HED (σ = 0.05: 0.885, level with normalisation alone).
- Leave-one-hospital-out (train on four hospitals, test on 8,000 patches of the fifth, 3 seeds):
  normalisation and Both give the largest gains where the baseline drops most (hospital 2:
  0.822 → 0.920–0.928; hospital 4: 0.859 → 0.925–0.945) but lower accuracy with hospital 1 held
  out (0.843 → 0.822 and 0.789). HED never falls below the baseline. Mean over the five folds:
  baseline 0.866, HED 0.889, normalisation 0.896, Both 0.897 (`results/summary/loho.csv`).

## ConvNeXt-Tiny (added 5 Dec 2026, mean ± std over 3 seeds)
A 2022 architecture (ConvNeXt-Tiny, torchvision ImageNet weights, 27.8 M parameters) with the same
recipe as the ResNet-18 (σ = 0.2, pooled reference, 5 epochs, 40,000 patches). Tag `bb_convnext`.

| Method | Hosp. 1 sample accuracy | Hosp. 1 (all patches) accuracy | Hosp. 2 accuracy | Hosp. 2 sensitivity | Hosp. 2 AUC | Hosp. 2 drop won back |
|---|---|---|---|---|---|---|
| baseline | 0.869 ± 0.005 | 0.896 ± 0.006 | 0.860 ± 0.022 | 0.729 | 0.959 | – |
| hed | 0.868 ± 0.007 | 0.892 ± 0.004 | 0.908 ± 0.018 | 0.828 | 0.972 | about 50% |
| vahadane | 0.900 ± 0.010 | 0.927 ± 0.008 | 0.953 ± 0.001 | 0.918 | 0.989 | 91% |
| both | 0.905 ± 0.008 | 0.930 ± 0.005 | 0.961 ± 0.002 | 0.938 | 0.992 | 94% |

- Without any colour fix ConvNeXt is more robust than the ResNet-18 on the sealed hospital 2
  (0.860 against 0.735, sensitivity 0.729 against 0.471). With normalisation the models end up
  close (ConvNeXt 0.953 / 0.961; ResNet-18 0.939 / 0.953; ResNet-50 histology 0.963 / 0.965), so the
  colour fix matters more than the architecture, and the order both >= vahadane > hed > baseline
  is the same as for the ResNet-18.
- ConvNeXt was run and scored on hospital 2 after the other models, as an additional comparison.
  The ResNet-18 stays the main model and no setting was chosen or changed using these numbers.
  Only 3 seeds and one test hospital; the ConvNeXt baseline varies between seeds (± 0.022).
- The 12 runs were repeated on a second Colab machine and gave identical result files.

Every result file is in `results/` (see `results/README.md`).

## Interim results (unseen hospital 1, 8,000-patch sample, mean ± std over 5 seeds)
| Method | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---|---|---|
| baseline | 0.852 ± 0.010 | 0.959 ± 0.013 | 0.746 ± 0.031 | 0.959 ± 0.003 |
| hed | 0.864 ± 0.005 | 0.935 ± 0.015 | 0.794 ± 0.019 | 0.956 ± 0.006 |
| vahadane | 0.884 ± 0.004 | 0.839 ± 0.007 | 0.930 ± 0.007 | 0.954 ± 0.005 |
| both | 0.872 ± 0.012 | 0.786 ± 0.025 | 0.958 ± 0.007 | 0.946 ± 0.007 |

Reading these numbers (preliminary, one validation hospital, subset of the data):
- Normalization gives the clearest accuracy gain (about +3 points). HED gives a
  smaller one. Combining the two did not beat normalization alone.
- AUC does not improve for any method. The accuracy gains mostly come from the
  decision threshold (picked on same-hospital validation) landing better on the new
  hospital: the baseline over-calls tumour there, normalization under-calls it.
- Failure analysis (CAM heatmaps, used to investigate errors and not as proof of
  what the model reasons): remaining errors concentrate in a few slides and in dense
  lymphocyte-like tissue, tissue edges and blank patches; baseline and HED make
  mostly the same confident mistakes.

## Run it
Colab (GPU), see `notebooks/run_experiments.ipynb`:

```
python scripts/run_experiments.py --root /content/data --cache <cache> --out <results> \
    --n_train 40000 --epochs 5 --seeds 0 1 2 3 4 --methods baseline hed vahadane both \
    --tag v3 --ckpt_dir <ckpt>
python scripts/make_figures.py --cache <cache> --results <results> --out <figures> --tag v3
python scripts/failure_analysis.py --root /content/data --cache <cache> --ckpt_dir <ckpt> \
    --results <results> --out <out> --tag v3 --methods baseline hed
```

Tests (CPU, synthetic data): `python -m pytest tests -q`

## Final experiments (for the final report)
Run `notebooks/final_experiments.ipynb` top to bottom (Colab, T4). Every run is resumable.
Settings are frozen (σ = 0.2, pooled reference, 5 epochs, 40,000 patches, threshold from id_val).

| Part | What | Script |
|---|---|---|
| Ablations | HED σ = 0.05 / 0.1 / 0.4; normalisation reference from one lab (h0, h3, h4) | `run_experiments.py --sigma`, `--ref` |
| Backbones | `resnet18_histo` (Ciga et al. 2022), `resnet50_histo` (Kang et al. 2023), `convnext_tiny` (added 5 Dec 2026) | `run_experiments.py --backbone --weights_path` |
| Final test | every patch of hospital 1, then the one-time test on hospital 2 | `predict_hospital.py` |
| Leave-one-hospital-out | train on four hospitals, test on the fifth, for all five | `run_experiments.py --split loho --test_hospital H --unseal_test` |
| Metastasis size | ITC / micro / macro per slide from tumour calls, vs CAMELYON17 slide labels | `metastasis_size.py` |
| Tables | everything above as small CSV / markdown tables | `summarize.py` |

Hospital 2 can only be loaded with `--unseal_test`. Histology weights are downloaded by the
notebook (URLs in `src/models.py`) and read without executing anything stored in the file.

## Status (30 Nov 2026)
- Done on real data: main study rerun from scratch (matches the interim exactly), histology
  backbones, scoring of every hospital-1 patch, the one-time hospital-2 test, metastasis size.
- Done: σ and reference ablations (27 runs) and leave-one-hospital-out (60 runs).
- All planned experiments are complete (131 training runs in `results/runs`).
- Added 5 Dec 2026: ConvNeXt-Tiny, 4 methods x 3 seeds (12 runs), scored on every hospital-1 patch and on hospital 2.
- Dropped: the compact CNN trained from scratch (replaced by the two published backbones) and
  the equivariant model (stretch goal), for time.
