# E-RAG: Region Adjacency Graphs Enhanced with Detected Objects for Remote Sensing Scene Classification

> **PT:** Código, auditoria, variantes e todos os resultados do meu TCC em Ciência da Computação (PUC Minas, 2026), base de um artigo em preparação. O E-RAG acrescenta ao grafo de superpixels um nó, com a sua classe, para cada objeto detectado com alta confiança. No MLRSNet, superou o RAG em 0,82 ponto (IC 95% [0,62; 1,03]); os controles mostram que o ganho vem de saber corretamente quais objetos estão na imagem.

Graph networks over superpixel region adjacency graphs (RAGs) classify remote sensing scenes with few parameters and no pre-training, but each node only describes what a region *looks like*. The **Enhanced RAG (E-RAG)** adds one node, labeled with its class, for each object that a detector finds with high confidence, and leaves the rest of the graph untouched. On MLRSNet (46 scenes), with an adapted BRMv2, the E-RAG improved accuracy over the RAG by **0.82 percentage points (95% CI [0.62, 1.03]) in all five seeds**, and by 2.67 points in the 29.7% of test images that received object nodes. A set of controls shows *where* the gain comes from: knowing **which** objects are present. Their position, shape and the meaning of the language embedding add no measurable gain.

**Paper:** J. P. M. Murta, J. P. O. Batisteli, S. J. F. Guimarães and Z. K. G. Patrocínio Jr., "E-RAG: Semantically Enhanced Region Adjacency Graphs for Remote Sensing Classification", in preparation.
**Thesis (PT):** undergraduate thesis, PUC Minas, IMScience lab, 2026.

> **Status:** the adapted BRMv2 code (`models/brm.py`, `models/gatedgcn.py`), by João Pedro O. Batisteli, will be added once its release is authorized; until then, it can be requested by email (see Contact).

![E-RAG construction](doc/img/pipeline.png)

*E-RAG for a `storage_tank` image: DISF superpixels, detected objects (Faster R-CNN), object regions from the box (top) or from the U²-Net mask (bottom), and the final graph with object nodes in orange.*

**Contents:**
[1. Idea](#1-idea) ·
[2. Main results](#2-main-results-full-dataset) ·
[3. Variants](#3-variants) ·
[4. Pilot results](#4-pilot-results) ·
[5. CLIP as a reference](#5-reference-clip-alone) ·
[6. Data audit](#6-data-audit) ·
[7. Pipeline details](#7-pipeline-details) ·
[8. Visual examples](#8-visual-examples) ·
[9. SAM masks](#9-sam-masks-exploratory) ·
[10. How it was run](#10-how-it-was-run) ·
[11. Repository](#11-repository)

## 1. Idea

1. **Superpixels:** DISF splits the image into 50 regions, which become the nodes of a RAG.
2. **Detection:** a Faster R-CNN fine-tuned on the aerial dataset DIOR finds objects; only boxes with confidence ≥ 0.6 are kept.
3. **Object node:** the pixels of each object leave the superpixels and form a new node, flagged as an object.
4. **Class:** the detected class is encoded by a CLIP text embedding.
5. **Classification:** an adapted BRMv2 receives the visual attributes, the class vector and the object flag in separate branches.

An image with no detection keeps its RAG unchanged, so the method does not need the detector to find every object.

## 2. Main results (full dataset)

MLRSNet after the audit (section 6): 63,952 training and 21,297 test images, 5 seeds (1, 16, 20, 58, 123), mean ± standard deviation.

| Variant (code) | Accuracy | Balanced acc. | Kappa | Object mAP | Parameters |
|---|---|---|---|---|---|
| RAG (`a`) | 91.46 ± 0.09 | 91.41 | 91.26 | 92.37 | 285,646 |
| **E-RAG (`i`)** | **92.28 ± 0.15** | 92.24 | 92.10 | 92.62 | 318,478 |
| Mask (`e`) | 92.35 ± 0.20 | 92.30 | 92.17 | 92.72 | 318,478 |
| FT-CLIP (`g`) | 92.21 ± 0.11 | 92.19 | 92.04 | 92.68 | 318,478 |
| Classes-only (`c`)\* | 92.42 ± 0.17 | 92.40 | 92.25 | 92.98 | 288,334 |

\* Exploratory, defined after the pilot.

Paired differences per test image (mean over seeds, 95% bootstrap CI). "With object nodes" is the 29.7% of the test set where the E-RAG has at least one object node.

| Comparison | Whole test | Holm p | With object nodes | Without | Seeds |
|---|---|---|---|---|---|
| E-RAG − RAG | **+0.82 [+0.62, +1.03]** | 0.0004 | +2.67 [+2.18, +3.15] | +0.04 | + in 5 of 5 |
| FT-CLIP − RAG | +0.75 [+0.55, +0.96] | 0.0004 | +2.61 | −0.03 | + in 5 of 5 |
| FT-CLIP − E-RAG | −0.07 [−0.21, +0.08] | 0.73 | −0.05 | −0.07 | 1 +, 4 − |
| Mask − E-RAG | +0.07 [−0.10, +0.23] | 0.73 | −0.16 | +0.15 | 3 +, 2 − |
| Classes-only − RAG\* | +0.97 [+0.77, +1.17] | — | +2.75 [+2.30, +3.20] | +0.21 | + in 5 of 5 |
| E-RAG − Classes-only\* | −0.14 [−0.31, +0.02] | — | −0.09 [−0.41, +0.23] | −0.17 | 3 +, 2 − |

\* Exploratory: outside the Holm correction, which covers only the first four comparisons, fixed before the final runs.

**How to read it:**
- The gain is confirmed and sits entirely in the images where the detector finds an object.
- The mask and the fine-tuned CLIP change nothing, as in the pilot.
- Classes-only, which gives the RAG only a 0/1 vector of the detected classes, matches the E-RAG.
- **By scene,** E-RAG vs. RAG is significant in 9 of 46 scenes, all in favor of the E-RAG: tennis court +7.5, basketball court +6.3, stadium +4.5, airplane +3.0, storage tank +3.0, baseball diamond +2.5, overpass +2.3, commercial area +2.1 and industrial area +1.3. Tables: `resultados/analise_brm_full_N50_lam1/por_classe_*.csv`.

## 3. Variants

The code uses one letter per variant (`configs.yaml`); the paper uses names. All variants share the same RAG, model and training. Each control changes one element of the object information.

| Name | Code | Object node | Class vector | Question | Run on |
|---|---|---|---|---|---|
| RAG | `a` | — | — | baseline | pilot, full |
| E-RAG | `i` | box | CLIP | does the object node help? | pilot, full |
| Mask | `e` | U²-Net mask | CLIP | does a tighter node help? | pilot, full |
| Classes-only\* | `c` | — | 0/1 vector of detected classes, added to the graph readout | are the classes enough? | pilot, full |
| No-vector | `h` | U²-Net mask | none | the node alone | pilot |
| Random-vector | `k` | U²-Net mask | fixed random vector per class | identity only | pilot |
| Shuffled | `l` | U²-Net mask | class drawn from all training detections | wrong class | pilot |
| FT-CLIP | `g` | box | CLIP fine-tuned on MLRSNet | tuned embedding | pilot, full |
| COCO | `b` | U²-Net mask | CLIP of COCO classes, detector with original COCO weights | generic detector | pilot |
| Low-confidence | `i3` | box | CLIP | more, less certain boxes (conf 0.3) | pilot |
| Zero-vector | `j` | — | 512 zeros | dimensionality control | pilot (1 seed) |
| SAM\* | `s` | SAM mask (box prompt) | CLIP | precise shape | pilot |

\* Exploratory, defined after the pilot.

## 4. Pilot results

500 images per scene (13,800 / 4,600 / 4,580 test images), nested in the full split, 3 seeds (1, 16, 58).

| Variant | Accuracy | Comparison | Whole test | With object nodes |
|---|---|---|---|---|
| RAG (`a`) | 84.80 ± 0.72 | — | — | — |
| E-RAG (`i`) | 86.35 ± 0.24 | i − a | +1.54 [+0.87, +2.23] | +5.80 [+4.26, +7.35] |
| Mask (`e`) | 86.72 ± 0.33 | e − i | +0.37 [−0.15, +0.90] | −0.19 |
| Classes-only (`c`) | 86.92 ± 0.25 | c − a | +2.12 [+1.48, +2.76] | +6.24 [+4.82, +7.66] |
| | | i − c | −0.57 [−1.11, −0.03] | −0.43 [−1.37, +0.48] |
| No-vector (`h`) | 85.68 ± 0.30 | h − a | +0.88 [+0.23, +1.56] | +3.20 [+1.65, +4.74] |
| Random-vector (`k`) | 86.51 ± 0.76 | k − e | −0.20 [−0.70, +0.30] | −0.21 [−0.99, +0.53] |
| Shuffled (`l`) | 85.25 ± 0.08 | l − e | −1.47 [−2.05, −0.90] | −4.21 |
| FT-CLIP (`g`) | 86.03 ± 0.45 | g − i | −0.32 [−0.84, +0.18] | −0.22 |
| COCO (`b`) | 82.76 ± 0.07 | b − a | −2.05 [−2.74, −1.35] | −4.34 |
| Low-confidence (`i3`) | 86.03 ± 0.55 | i3 − i | −0.31 [−0.90, +0.27] | +0.43 |
| Zero-vector (`j`) | 85.20 (1 seed) | j − a | −0.07 [−1.00, +0.87] | — |
| SAM (`s`) | 86.46 ± 0.52 | s − i | +0.11 [−0.41, +0.63] | +0.17 [−0.58, +0.92] |
| | | s − c | −0.47 [−1.00, +0.06] | −0.22 [−1.01, +0.60] |

**Decomposition of the gain** (images with object nodes):

| Part | Comparison | Points |
|---|---|---|
| The object becomes a flagged node | No-vector − RAG | +3.20 [+1.65, +4.74] |
| Knowing **which** object it is (any fixed code per class) | Random-vector − No-vector | +2.40 [+1.12, +3.65] |
| The **meaning** of the CLIP vector, beyond identity | Mask − Random-vector | +0.21, not significant |

The class must be right: a wrong class (Shuffled) or a generic detector (COCO) is worse than no class at all.

**Robustness** (E-RAG − RAG in the pilot):

| Study | Whole test | With object nodes |
|---|---|---|
| BRMv2, λ = 1, 50 superpixels (reference) | +1.54 [+0.87, +2.23] | +5.80 |
| GCN instead of BRMv2 (RAG 76.29, E-RAG 80.28) | +3.99 [+3.12, +4.87] | +13.22 |
| λ = 0, no object-label head | +0.84 [+0.15, +1.54] | +5.37 |
| 150 superpixels | +0.60 [−0.08, +1.27] | +4.29 |
| 250 superpixels | +1.52 [+0.84, +2.22] | +5.37 |

The gain does not depend on the architecture or on the auxiliary task, and it does not shrink with smaller superpixels.

## 5. Reference: CLIP alone

CLIP (ViT-B/32, about 88 M parameters, pre-trained on 400 M image-text pairs) against the BRMv2 (0.3 M parameters, no pre-training).

| Classifier | Pilot test (4,580) | Full test (21,297) |
|---|---|---|
| CLIP zero-shot | 47.2% | 47.7% |
| CLIP + linear probe, same training images | 91.5% | 93.95% |
| E-RAG (BRMv2) | 86.4% | 92.3% |
| RAG (BRMv2) | 84.8% | 91.5% |

CLIP is an upper reference, not a direct competitor. The lightweight argument holds for the classifier, not for the pipeline, which also runs DISF and the detector. The two models err on different images: in the pilot, the E-RAG is right and the probe wrong in 214 images (the reverse in 454).

## 6. Data audit

The official MLRSNet splits leak images between training and test, so the dataset was audited and split again. Code: `scripts/etapa1/`; tables: `data/tabelas/`.

| Removed | Images |
|---|---|
| Exact copies | 2,198 |
| Near duplicates | 135 |
| Different size (600 × 600 instead of 256 × 256) | 224 |
| Same image in two scenes (exact or near copy) | 8 |
| Empty label | 10 |
| **Total** | **2,575** of 109,161 |

- **The copies leaked 537 images** between the official training and test splits.
- **New split:** of the remaining 106,586 images, stratified by scene with seed 42, 63,952 / 21,317 / 21,317 (`data/split.json`). Without copies, the leak disappears by construction.
- **Pilot:** 500 images per scene, nested in that split (`data/split_500.json`).
- **Excluded from all test metrics:** the 20 test images seen during the visual inspection (`data/tabelas/imagens_vistas_no_teste.csv`).

**Scene types** (our grouping, `data/tabelas/tabela_1_4.csv`):
- **Object-centered (27):** airplane, airport, baseball diamond, basketball court, bridge, commercial area, dense residential area, freeway, ground track field, harbor port, industrial area, intersection, mobile home park, overpass, park, parking lot, parkway, railway station, roundabout, shipping yard, stadium, storage tank, swimming pool, tennis court, transmission tower, vegetable greenhouse, wind turbine.
- **Object-free (16):** bareland, beach, chaparral, cloud, desert, eroded farmland, farmland, forest, golf course, lake, meadow, mountain, river, snowberg, terrace, wetland.
- **Mixed (3):** island, railway, sparse residential area.

**Detector coverage:**
- The DIOR classes name 16 of the 60 MLRSNet object labels, present in 51.5% of the images (79.6% of the object-centered ones).
- The COCO classes name 3 labels (35.1%).
- Per scene: `data/tabelas/cobertura_por_cena.csv`.

## 7. Pipeline details

### 7.1 Visual inspection (parameter choice)
Before any training, 94 images (in three batches, plus control images from object-free scenes) were inspected to fix the detector threshold and the U²-Net crop. The decision rules were written before counting. The boxes and masks were annotated by an AI model (Claude, Anthropic), and the first author validated it with a blind agreement test on two classes: all 20 mask judgments agreed, and the only disagreement was about two whole boxes. Full report: `doc/Inspecao_resultado.md`.

**Confidence threshold:** the lowest value in {0.6, 0.7, 0.8} with at least 90% correct object boxes.

| conf | Correct boxes | Object-centered images with a detection | Object-free images with a detection |
|---|---|---|---|
| 0.5 | 87.1% | 59.9% | 2.2% |
| **0.6** | **90.1% (154/171)** | **57.0%** | 2.0% |
| 0.7 | 92.0% | 53.3% | 1.5% |
| 0.8 | 92.2% | 48.9% | 1.2% |

**U²-Net crop:** among five settings (margin 0.25 or 0.50, square or aspect-preserving), a 25% margin keeping the aspect ratio gave the most good masks, **66 of the 154 correct boxes (42.9%)**. Masks work on compact, contrasted objects (storage tanks, airplanes, baseball fields) and fail on thin or low-contrast ones (bridges, wind turbines, small ships in harbors). No false object node appeared in the 16 control images.

### 7.2 Object nodes
- Objects enter in decreasing order of confidence; a box more than 80% inside another box of the same class is dropped.
- The object's pixels leave the superpixels and form a new node with the same 18 attributes; background fragments under 30 px are merged into the most similar neighbor.
- **Mask variant:** each box is cropped with a 25% margin and segmented by U²-Net. A mask is rejected if it is empty, covers under 5% of the box or over 95% of the crop, or if its bounding box has IoU < 0.5 with the detected box. A rejected object becomes the whole box if its confidence is ≥ 0.8, and is dropped otherwise. Stadiums always use the box.
- **Coverage** (pilot, E-RAG): 29.8% of the images have at least one object node (48.6% of object-centered, 2.0% of object-free); the median is 1 per image and the maximum 49.

### 7.3 Training and statistics
- **Hyperparameters:**
  - Adam (β = 0.9, 0.98), lr 10⁻³, weight decay 3 × 10⁻⁶, batch 64, up to 300 epochs.
  - ReduceLROnPlateau on validation accuracy (patience 10), early stopping (patience 25), gradient-norm clipping at 5, state size 64.
  - They were frozen before the comparisons (`src/hparams.py`). Tuning on the pilot validation set changed nothing.
- **Model selection:** the saved model is the one with the best validation scene accuracy.
- **Statistics:**
  - Paired difference per test image, averaged over the seeds, with a 95% CI from a bootstrap of 10,000 resamples of the test images.
  - Holm correction over the four confirmatory comparisons.
  - Sign per seed and an exact McNemar test per seed.
  - Code: `scripts/analyze.py`.
- **GPU nondeterminism:** PyG's neighborhood sum is not deterministic on GPU. The same seed trained twice gave 85.26% and 84.28% (pilot, RAG), so single runs are not compared; seeds and paired tests are.

## 8. Visual examples

Panels from the visual inspection (section 7.1). Each row shows the detector boxes (green: became an object node; red: rejected), the U²-Net output inside each box, and the final E-RAG (object nodes in color, superpixel borders in yellow). The panels were drawn during the inspection, with confidence 0.5, so some low-score boxes appear that the final threshold (0.6) removes.

### What the detector finds and misses

![Detector examples](doc/img/exemplos/detector.jpg)

- **(a)** All eight storage tanks are found, and every mask follows its tank.
- **(b)** Two adjacent basketball courts: the masks overlap, and one court invades the other. The object inserted first, with the higher score, keeps the shared pixels.
- **(c)** Eight tennis courts, only two detected, with no apparent reason.
- **(d)** The oblique view makes the trees lean over the court edges, hiding the courts from the detector.
- **(e)** Real cars, but under 10 px per side: all boxes are dropped, and the graph stays a plain RAG.

### Detector errors

![Detector errors](doc/img/exemplos/erros.jpg)

- **(a)** A roof next to a lake becomes a "harbor" (0.78). The surrounding water, that is, the background context, misleads the detector, and the wrong class enters the graph.
- **(b)** Several boxes on the same bridges. The containment rule drops the boxes inside another box of the same class, and the remaining box becomes the object node.
- **(c)** One "ship" box covers a row of five small boats, and the harbor boxes overlap: objects are grouped instead of separated.
- **(d)** Generic detector (COCO, confidence 0.15): a stadium labeled "clock" (0.75) becomes an object node. Ground-level classes on aerial images explain why the COCO variant is worse than the plain RAG.

### Masks and whole boxes

![Mask examples](doc/img/exemplos/mascaras.jpg)

- **(a)** The mask follows the running track and the field. For non-rectangular objects, a polygonal region describes the shape better than a box.
- **(b)** Oblique view and shadow: U²-Net segments the tower's shadow, not the thin turbine.
- **(c)** U²-Net does not find the bridge, so the object becomes the whole box, which is mostly water.
- **(d)** Object #3, an airplane on the diagonal: its whole box carries a lot of background.
- **(e)** A thin wind turbine fills about 10% of its whole box, so the node describes the ground, not the object.

### Crop margin

![Margin example](doc/img/exemplos/margem.jpg)

The same stadium in the five crop settings. With a 25% margin, U²-Net segments only the field and the mask is rejected; with 50%, it covers the stadium. Since the best setting depends on the image, stadiums always use the box.

### U²-Net vs. SAM

*Pending: the same objects segmented by U²-Net and by SAM.*

## 9. SAM masks (exploratory)

The U²-Net gave a good mask for only 42.9% of the correct boxes, so the Mask variant never tested a precise shape. The **SAM** variant (`s`) replaces U²-Net with SAM (ViT-H), prompted by the detected box, and keeps all other rules.

**Rule written before the result** (pilot, images with object nodes):
- If s − i and s − c have CIs above zero, a well-cut shape adds information.
- If the CIs contain zero, the Classes-only conclusion holds.
- s − e measures the improvement of the mask itself.

SAM cuts far better: only 625 of its 21,924 object nodes (2.9%) fell back to the whole box, against 44.8% with U²-Net.

| Comparison | Whole test | With object nodes | Seeds (with object nodes) |
|---|---|---|---|
| s − i | +0.11 [−0.41, +0.63] | +0.17 [−0.58, +0.92] | 2 +, 1 − |
| s − c | −0.47 [−1.00, +0.06] | −0.22 [−1.01, +0.60] | 1 +, 1 −, 1 tie |
| s − e | −0.26 [−0.79, +0.26] | +0.72 [−0.27, +1.71] | + in 3 of 3 |
| s − a | +1.65 [+0.97, +2.31] | +6.06 [+4.54, +7.61] | + in 3 of 3 |

**Result:** the CIs of s − i and s − c contain zero, so **the Classes-only conclusion holds**: even a precise shape adds no measurable information beyond knowing which objects are present. The SAM mask may improve on U²-Net (s − e positive in all seeds on images with object nodes), but the CI crosses zero. In images *without* object nodes, where s and e receive the same graph, s − e is −0.69 [−1.33, −0.03]: differences of this size are within the run-to-run noise of the pilot.

Generation: 6.7 h for 23,000 graphs on one T4 (SAM adds ≈ 0.7 s per image), no failures. Notebook: `kaggle/05_sam_piloto.ipynb`; tables: `resultados/analise_sam/`.

## 10. How it was run

**Environment:** everything that needed a GPU ran on Kaggle notebooks (NVIDIA Tesla T4); the visual inspection, the CLIP tables and the analyses ran locally, on CPU. Python 3.11, torch 2.4.1 (CUDA 12.1), torch-geometric 2.8.1, torch-scatter 2.1.2, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.9.1. `kaggle/setup.sh` creates this environment inside the notebook; provenance of each run: `doc/Procedencia_dos_dados.md`.

**Running it:**

```bash
git clone --recurse-submodules https://github.com/joaopmurta/e-brm.git
cd e-brm
pip install -r requirements.txt      # install torch for your CUDA version first
# DISF: build from DISF/ (see DISF/README)

python downloaders/download_mlrs.py  # MLRSNet
python downloaders/download_dior.py  # DIOR, to fine-tune the detector
python downloaders/download_clip.py

bash shell/generate.sh               # graphs for each variant
bash shell/train.sh                  # variants × seeds
bash shell/test.sh                   # metrics and tables in resultados/
```

Variables such as `CONFIGS`, `SUBSET` and `EXTRA` choose what to run (examples at the top of each script). Failures go to `falhas.txt`.

## 11. Repository

| Folder | Contents |
|---|---|
| `src/graph_builder/` | Parallel graph generation (RAG and E-RAG) |
| `src/utils/` | Graph dataset, CLIP table, detection evaluation, metrics, run bookkeeping |
| `models/` | GCN and U²-Net; the adapted BRMv2 and GatedGCN will be added once authorized |
| `scripts/` | Training, testing, detector and CLIP fine-tuning, dataset audit, analyses, visual inspection |
| `kaggle/` | Notebooks 01–05 and the environment setup |
| `shell/` | Full runs: `generate.sh`, `train.sh`, `test.sh` |
| `configs.yaml` | One entry per variant (detector, object node, CLIP) |
| `data/` | Splits and audit tables |
| `resultados/` | Summaries, comparisons and per-scene tables |
| `doc/` | Decision log, validations, inspection report, provenance |
| `tests/` | Tests of graph building, model and detection evaluation |
| `DISF/` | DISF submodule |

**Stack:** Python · PyTorch · PyTorch Geometric · torchvision · Hugging Face Transformers · segment-anything · scikit-image · OpenCV · pandas

**Credits:**
- **BRMv2:** J. P. O. Batisteli et al., 2025. Code by João Pedro O. Batisteli, adapted here.
- **DISF:** Belém et al., 2020.
- **U²-Net:** Qin et al., 2020.
- **SAM:** Kirillov et al., 2023.
- **CLIP:** Radford et al., 2021.
- **Datasets:** MLRSNet (Qi et al., 2020), DIOR (Li et al., 2020).

**Citation:** the BibTeX entry will be added once the paper is published.

**Contact:** joaopedrodemelomurta@gmail.com
