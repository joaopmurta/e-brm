# E-RAG: Region Adjacency Graphs Enhanced with Detected Objects for Remote Sensing Scene Classification

> **PT:** Código, auditoria, variantes e todos os resultados do meu TCC em Ciência da Computação (PUC Minas, 2026), base do artigo submetido ao IGARSS 2027. O E-RAG acrescenta ao grafo de superpixels um nó, com a sua classe, para cada objeto detectado com alta confiança. No MLRSNet, superou o RAG em 0,82 ponto (IC 95% [0,62; 1,03]); os controles mostram que o ganho vem de saber corretamente quais objetos estão na imagem.

Graph networks over superpixel region adjacency graphs (RAGs) classify remote sensing scenes with few parameters and no pre-training, but each node only describes what a region *looks like*. The **Enhanced RAG (E-RAG)** adds one node, labeled with its class, for each object that a detector finds with high confidence, and leaves the rest of the graph untouched. On MLRSNet (46 scenes), with an adapted BRMv2, the E-RAG improved accuracy over the RAG by **0.82 percentage points (95% CI [0.62, 1.03]) in all five seeds**, and by 2.67 points in the 29.7% of test images that received object nodes. A set of controls shows *where* the gain comes from: knowing **which** objects are present. Their position, shape and the meaning of the language embedding add no measurable gain.

**Paper:** J. P. M. Murta, J. P. O. Batisteli, S. J. F. Guimarães and Z. K. G. Patrocínio Jr., "E-RAG: Semantically Enhanced Region Adjacency Graphs for Remote Sensing Classification", submitted to IGARSS 2027 (under review).
**Thesis (PT):** undergraduate thesis, PUC Minas, IMScience lab, 2026.

> **Status:** the results of the exploratory SAM variant (section 10) are pending. The adapted BRMv2 code (`models/brm.py`, `models/gatedgcn.py`), by João Pedro O. Batisteli, will be added once its release is authorized; until then, it can be requested by email (see Contact).

![E-RAG construction](doc/img/pipeline.png)

*E-RAG for a `storage_tank` image: DISF superpixels, detected objects (Faster R-CNN), object regions from the box (top) or from the U²-Net mask (bottom), and the final graph with object nodes in orange.*

**Contents:**
[1. Idea](#1-idea) ·
[2. Main results](#2-main-results-full-dataset) ·
[3. Variants](#3-variants) ·
[4. Pilot results](#4-pilot-results) ·
[5. Why the CLIP meaning cannot help](#5-why-the-meaning-of-the-clip-vector-cannot-help) ·
[6. CLIP as a reference](#6-reference-clip-alone) ·
[7. Data audit](#7-data-audit) ·
[8. Pipeline details](#8-pipeline-details) ·
[9. Visual examples](#9-visual-examples) ·
[10. SAM masks](#10-sam-masks-exploratory) ·
[11. How it was run](#11-how-it-was-run) ·
[12. Repository](#12-repository)

## 1. Idea

1. **Superpixels:** DISF splits the image into 50 regions, which become the nodes of a RAG.
2. **Detection:** a Faster R-CNN fine-tuned on the aerial dataset DIOR finds objects; only boxes with confidence ≥ 0.6 are kept.
3. **Object node:** the pixels of each object leave the superpixels and form a new node, flagged as an object.
4. **Class:** the detected class is encoded by a CLIP text embedding.
5. **Classification:** an adapted BRMv2 receives the visual attributes, the class vector and the object flag in separate branches.

An image with no detection keeps its RAG unchanged, so the method does not need the detector to find every object.

## 2. Main results (full dataset)

MLRSNet after the audit (section 7): 63,952 training and 21,297 test images, 5 seeds (1, 16, 20, 58, 123), mean ± standard deviation.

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
| SAM\* | `s` | SAM mask (box prompt) | CLIP | precise shape | pilot (results pending) |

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
| SAM (`s`) | *pending* | s − i, s − c, s − e | *pending* | *pending* |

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

## 5. Why the meaning of the CLIP vector cannot help

The E-RAG uses only CLIP's **text** encoder, and the prompt depends only on the detected class (`"A satellite image containing {class}"`). So the class vector is a **lookup table of 20 fixed vectors**, one per DIOR class; the object's pixels never pass through CLIP.

The model reads that vector through a linear layer $W_c$ (512 → 64). The 20 DIOR vectors are linearly independent (rank 20, checked on the CLIP table built by `scripts/build_clip_table.py`). So for **any** set of 20 class embeddings the model might want, there is a $W_c$ that produces them. That is exactly what a learned embedding per class (a one-hot code) can do. The semantic geometry of CLIP, such as "tennis court" being close to "basketball court", can only change the starting point of training, not what the model can represent.

The experiments agree:
- A fixed random vector per class (Random-vector) is as good as CLIP.
- A CLIP fine-tuned on MLRSNet (FT-CLIP) changes nothing, although it improves image-to-text R@5 on the validation set from 0.195 to 0.635.
- What matters is that the code is **consistent and correct**: shuffling the classes hurts (−4.21 points in images with object nodes).

For language to carry information beyond identity, CLIP would have to see the object itself, for example through the image embedding of the object crop. This is left as future work.

## 6. Reference: CLIP alone

CLIP (ViT-B/32, about 88 M parameters, pre-trained on 400 M image-text pairs) against the BRMv2 (0.3 M parameters, no pre-training).

| Classifier | Pilot test (4,580) | Full test (21,297) |
|---|---|---|
| CLIP zero-shot | 47.2% | 47.7% |
| CLIP + linear probe, same training images | 91.5% | 93.95% |
| E-RAG (BRMv2) | 86.4% | 92.3% |
| RAG (BRMv2) | 84.8% | 91.5% |

CLIP is an upper reference, not a direct competitor. The lightweight argument holds for the classifier, not for the pipeline, which also runs DISF and the detector. The two models err on different images: in the pilot, the E-RAG is right and the probe wrong in 214 images (the reverse in 454).

## 7. Data audit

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

## 8. Pipeline details

### 8.1 Superpixels and RAG
- DISF with 2,000 seeds and 50 superpixels, so every graph has the same size.
- Each node has 18 attributes: mean and standard deviation of R, G, B; mean of L, a, b; mean and standard deviation of the gradient magnitude; eccentricity, solidity, extent and bounding-box aspect ratio; relative area; centroid.
- Each edge holds the distance between centroids, normalized by the image diagonal.

### 8.2 Detector
- **Model:** Faster R-CNN ResNet-50 FPN v2 (torchvision), initialized with COCO weights.
- **Fine-tuning on DIOR:** 12 epochs, batch 2, SGD (lr 0.005, weight decay 10⁻⁴), mixed precision, training scale up to 1,000 px.
- **DIOR test, mAP@0.5:** 0.696 overall; 0.244 on small, 0.563 on medium and 0.877 on large objects.
- **Input size:** MLRSNet images stay at 256 px (`min_size` 256), which gave the best presence F1 on MLRSNet. Enlarging them to 800 px lowered it.
- **Small boxes:** boxes under 10 px per side are dropped.
- Details: `doc/Detector.md`.

### 8.3 Visual inspection (parameter choice)
- **When:** before any training. The decision rules were written before counting.
- **Sample:** 94 images in three batches, plus control images from object-free scenes.
- **Annotation:** the boxes and masks were annotated by an AI model (Claude, Anthropic). The first author validated it with a blind agreement test on two classes (storage tank and tennis court). All 20 mask judgments agreed; the only disagreement was about two whole boxes.
- Full report: `doc/Inspecao_resultado.md`.

**Confidence threshold:** the rule was "the lowest value in {0.6, 0.7, 0.8} with at least 90% correct object boxes".

| conf | Correct boxes (inspection) | MLRSNet: object-centered images with a detection | Object-free images with a detection | Presence F1 |
|---|---|---|---|---|
| 0.5 | 87.1% | 59.9% | 2.2% | 0.605 |
| **0.6** | **90.1% (154/171)** | **57.0%** | 2.0% | **0.608** |
| 0.7 | 92.0% | 53.3% | 1.5% | 0.585 |
| 0.8 | 92.2% | 48.9% | 1.2% | 0.567 |

**U²-Net crop:** good masks / correct boxes. The winner was a 25% margin keeping the aspect ratio.

| Crop | Good masks |
|---|---|
| margin 0.25 | 59/154 (38.3%) |
| margin 0.25, square crop | 63/154 (40.9%) |
| **margin 0.25, keep aspect ratio** | **66/154 (42.9%)** |
| margin 0.50 | 61/154 (39.6%) |
| margin 0.50, keep aspect ratio | 56/154 (36.4%) |

**What the inspection found:**
- **Masks work** on compact, contrasted objects: storage tanks, airplanes, baseball fields.
- **Masks fail** on thin or low-contrast objects (bridges, wind turbines) and on small ships in harbors.
- **Detector errors:** it often calls a car a "ship" in parking lots.
- **Containment:** when a box lies inside another box of the same class, the contained one is dropped. This sometimes keeps the smaller of two boxes (for example, a third of a bridge).
- **Controls:** no false object node in the 16 control images.

### 8.4 Object nodes
- Objects are inserted in decreasing order of confidence. A box more than 80% inside another box of the same class is dropped.
- The object's pixels leave the superpixels and form a new node, described by the same 18 attributes.
- Background fragments under 30 px are merged into the most similar neighbor.
- **Mask variant:**
  - Each box is cropped with a 25% margin, keeping the aspect ratio, and segmented by U²-Net (threshold 0.5).
  - A mask is rejected if no salient object is found, if it covers under 5% of the box or over 95% of the crop, or if its bounding box has IoU < 0.5 with the detected box.
  - A rejected object becomes the whole box if its confidence is ≥ 0.8, and is dropped otherwise.
  - Stadiums always use the box.
- **Graph statistics** (pilot, E-RAG): 29.8% of the images have at least one object node; the median is 1 per image and the maximum 49. Coverage reaches 48.6% of object-centered images and 2.0% of object-free ones.

### 8.5 Model
The BRMv2 (Batisteli et al., 2025) adapted in three points.

**Edges:** the edge distances are projected once, $w_{ij} = W_e d_{ij}$, and shared by three graph processing (GP) modules.

**GP module.** For $\ell = 0, 1, 2$:

$$u_i = h_i^{\ell} + \mathrm{BN}\big(W_2\,\mathrm{BN}(\mathrm{GatedGCN}(\mathrm{BN}(W_1 h^{\ell}), w)_i)\big), \qquad h_i^{\ell+1} = \mathrm{MLP}(u_i)$$

The MLP has two linear layers, each followed by ReLU and BN.

**Readout:** $z = \sum_{\ell} [\max_i h_i^{\ell} \,\|\, \mathrm{mean}_i h_i^{\ell}]$, followed by two linear layers with ReLU (CL).

**Changes:**
1. **Input in three branches:**

   $$h_i^{0} = \mathrm{BN}\big(W_v\,\mathrm{BN}(x_i) + m_i\,(W_c\,t_i + o)\big)$$

   - $x_i$ holds the 18 attributes.
   - $t_i$ is the CLIP vector of the class, scaled by $\sqrt{512}$.
   - $m_i \in \{0,1\}$ is the object flag.
   - $o$ is a learned vector.
   - $W_c$ has no bias, so background nodes and the plain RAG get no contribution.
2. **Per-node normalization:** the LayerNorms inside the GatedGCN are computed per node. In the original code they pooled statistics over all graphs in the batch, so one image's output depended on the others.
3. **Object-label head:** a second CL predicts the 60 object labels. The loss is $\mathcal{L} = \mathcal{L}_{CE} + \lambda\,\mathcal{L}_{BCE}$, with $\lambda = 1$ and a positive-class weight (negatives / positives, capped at 10).

**Classes-only:** adds $W_k c$ to $z$, where $c$ is the 0/1 vector of the detected DIOR classes (2,688 parameters).

**GCN:** three GCN layers with residual connections, with the same input and heads.

### 8.6 Training and statistics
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

## 9. Visual examples

Panels from the visual inspection (section 8.3). Each row shows the detector boxes (green: became an object node; red: rejected), the U²-Net output inside each box, and the final E-RAG (object nodes in color, superpixel borders in yellow). The panels were drawn during the inspection, with confidence 0.5, so some low-score boxes appear that the final threshold (0.6) removes.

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

## 10. SAM masks (exploratory)

The U²-Net gave a good mask for only 42.9% of the correct boxes, so the Mask variant never tested a precise shape. The **SAM** variant (`s`) replaces U²-Net with SAM (ViT-H), prompted by the detected box, and keeps all other rules.

**Rule written before the result** (pilot, images with object nodes):
- If s − i and s − c have CIs above zero, a well-cut shape adds information.
- If the CIs contain zero, the Classes-only conclusion holds.
- s − e measures the improvement of the mask itself.

| Comparison | Whole test | With object nodes |
|---|---|---|
| s − i | *pending* | *pending* |
| s − c | *pending* | *pending* |
| s − e | *pending* | *pending* |

*Pending: the results above, an inspection of the SAM masks on the same 154 correct boxes, the generation time, and a visual comparison with U²-Net.*

## 11. How it was run

Everything that needed a GPU ran on **Kaggle notebooks** (cloud) with **NVIDIA Tesla T4** GPUs. The visual inspection, the CLIP tables and the analyses ran locally, on CPU (WSL).

| Step | Where | Notebook | Time |
|---|---|---|---|
| Detector fine-tuning on DIOR (12 epochs) | Kaggle, T4 | `kaggle/01_finetune_detector.ipynb` | 3.2 h |
| Pilot graphs (RAG, COCO, Mask, E-RAG; 23,000 images each) | Kaggle, T4 | `kaggle/02_gerar_grafos.ipynb` | 4.15 h |
| Full RAG (83,586 new graphs; the pilot's 23,000 are reused) | Kaggle, CPU session | `kaggle/02_gerar_grafos.ipynb` | 5.35 h |
| Full E-RAG graphs (83,586 new) | Kaggle, T4 | `kaggle/02_gerar_grafos.ipynb` | 3.7 h (4.15 h session) |
| Full Mask graphs (83,586 new) | Kaggle, T4 | `kaggle/02_gerar_grafos.ipynb` | 4.6 h (5.06 h session, plus 0.69 h to redo one failed image) |
| Pilot training (17 runs) | Kaggle, T4 ×2 (one run per GPU) | `kaggle/03_treinar.ipynb` | 1.97 h |
| Pilot studies (GCN, λ = 0, 150/250 superpixels) | Kaggle, T4 ×2 | `kaggle/04_estudos_piloto.ipynb` | ≈ 6.5 h |
| Final training (5 variants × 5 seeds) | Kaggle, T4 ×2 | `kaggle/03_treinar.ipynb` | ≈ 1 h per run |
| SAM pilot | Kaggle, T4 | `kaggle/05_sam_piloto.ipynb` | *pending* |

**Cost per image** (one worker):

| Step | Time |
|---|---|
| RAG | 0.59 s |
| Detector | +0.06 s |
| U²-Net | +0.01 s |
| Training epoch (pilot, BRMv2) | ≈ 6 s |
| Training epoch (full, BRMv2) | ≈ 27 s |
| Inference | ≈ 0.2 ms per graph |

**Environment:** Python 3.11, torch 2.4.1 (CUDA 12.1), torch-geometric 2.8.1, torch-scatter 2.1.2, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.9.1. `kaggle/setup.sh` creates this environment inside the notebook.

**Kaggle notes:**
- A session lasts at most 12 h, so every step is resumable: finished items are skipped and the rest restarts.
- Weights and graphs go in as private datasets, checked by sha256.
- Provenance (commits, hashes, splits) for each run: `doc/Procedencia_dos_dados.md`.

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

## 12. Repository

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

**Citation:** the BibTeX entry will be added after the IGARSS 2027 review.

**Contact:** joaopedrodemelomurta@gmail.com
