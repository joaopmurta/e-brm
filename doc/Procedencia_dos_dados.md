# Procedência dos dados

Gerado por `python scripts/procedencia.py` a partir dos manifestos, dos arquivos e do `resultados/results.csv` (não editar à mão). Decisões e regras: `doc/Registro_de_decisoes.md`. Uma divergência entre o documentado e o gravado aparece como **DIVERGE** e faz o script sair com erro.

## 1. Dados: MLRSNet filtrado e partição

- **Origem:** MLRSNet (Qi et al., 2020), no Kaggle como `vigneshwar472/mlrs-net`; aqui em `data/raw/MLRSNet`.
- **Imagens:** 109161 no original; 2575 excluídas; 106586 no conjunto filtrado.
- **Excluídas por motivo:** dimensao_diferente 224; rotulo_vazio 10; copia_exata 2198; cena_ambigua 6; quase_duplicata 135; quase_duplicata_cena_ambigua 2.
- **Partição** (semente 42, proporções {'train': 0.6, 'validation': 0.2, 'test': 0.2}): train 63952, validation 21317, test 21317.
- **sha256 da lista de exclusões** (no split.json): `6c528297d7a179f8a9d60283654e054e6cf126d01a82ba885234dc9fc18f9b05`.

| arquivo | imagens (treino / validação / teste) | sha256 |
|---|---|---|
| `data/split.json` | 63952 / 21317 / 21317 | `4998df62097f0086bf7cd72886378dda6ea59b5b551878e41e0eb86ebefa15c8` |
| `data/split_500.json` | 13800 / 4600 / 4600 | `e3702491f72fd1f978c85d206ab3631e9ee187ca8689e34ae2b12cc5dc33f898` |
| `data/split_110.json` | 3036 / 1012 / 1012 | `8d1861e0e7e8b1e0ac992225dc349ca22ac2043c76138af01f8a0606620f8bdc` |
| `data/exclusoes.csv` |  | `6c528297d7a179f8a9d60283654e054e6cf126d01a82ba885234dc9fc18f9b05` |

- **Imagens de teste vistas na inspeção:** 20 (`data/tabelas/imagens_vistas_no_teste.csv`, sha256 `189dfe1fe5d31cb0…`); saem de todas as métricas de teste (`scripts/test.py`; decisão de 5/11).

## 2. Modelos e pesos

- **Detector DIOR:** fasterrcnn_resnet50_fpn_v2 (torchvision), pré-treinado no COCO, cabeça trocada; 20 classes.
  - Treino: 12 épocas, lote 2, lr 0.005, weight decay 0.0001, semente 42; melhor época 12 (mAP@0,5 de validação 0.8056).
  - Pesos: `saved_models/dior/best.pth`, sha256 `34029c8db94b919e50cbd45bb29cb311cb1f20d816f98a57f127e543b07f7f80`.
- **Detector COCO:** `fasterrcnn_resnet50_fpn_v2` do torchvision com os pesos DEFAULT (sem ajuste).
- **U²-Net:** pesos públicos, sem ajuste; `saved_models/u2net/u2net.pth`, sha256 `10025a17f49cd3208afc342b589890e402ee63123d6f2d289a4a0903695cce58`.
- **CLIP base (ViT-B/32):** `models/clip_encoder`, sha256 `d5853196afb60ca6373692d9af911aacd8fa821af6d4af54720d4eb9c8f5da0a` (ok).
- **CLIP finetunado:** torre de texto + text_projection + logit_scale (torre de imagem congelada); 8 épocas, lote 256, lr 1e-05, semente 42; 63952 imagens de treino (split sha256 `4998df62097f0086…`).
  - Seleção por i2t_R@5: 0.1954 → 0.6346 (época 7); commit `e4ba530`, 2026-11-10T21:30:48.
  - Pesos: `models/clip_specialized/model.safetensors`, sha256 `0895a15686ce12b9d33ba02eeeb5a3af6826eeb2a1a2f3f48bb9dd7c5a7697c0`.

| tabela do CLIP (vetor por classe do detector) | sha256 | conferência |
|---|---|---|
| `clip_table_coco_cru.pt` | `907e8c5277dd434e3b040f3dca9f337c16a25df8ae017b9eba52b71180e5e6b6` | ok |
| `clip_table_dior_cru.pt` | `6e38774a9840e68d8870b469445948a387548ccf00332edd0a7cf1a617c75cd3` | ok |
| `clip_table_dior_finetunado.pt` | `102d5aa0348ceb5553d947b1c41e1134bdd54892e477d69c5406d25b67793d79` | ok |

## 3. Conjuntos de grafos

| pasta | grafos | falhas | gerado em | commit | torch | sha256 do manifesto | split |
|---|---|---|---|---|---|---|---|
| `RAG` | 23000 | 0 | 2026-11-06 | `9a4ac1b` | 2.4.1+cu121 | `a6c3a6bc4ddfb10d…` | ok |
| `b` | 23000 | 0 | 2026-11-06 | `9a4ac1b` | 2.4.1+cu121 | `e68570e05c2f0ea3…` | ok |
| `e` | 23000 | 0 | 2026-11-06 | `9a4ac1b` | 2.4.1+cu121 | `830c8e33629ea808…` | ok |
| `i` | 23000 | 0 | 2026-11-06 | `9a4ac1b` | 2.4.1+cu121 | `550d6f13dce57df7…` | ok |
| `i3` | 23000 | 0 | 2026-11-10 | `e4ba530` | 2.4.1+cu121 | `f8649b890b109889…` | ok |

Os grafos do piloto têm 23.000 imagens (500 por cena); as pastas guardam treino, validação e teste juntos.

## 4. Parâmetros finais do E-RAG, decisões e conferência

Valor documentado (com a decisão que o fixou) contra o valor gravado no manifesto de cada pasta.

| parâmetro | valor | b | e | i | i3 | decisão | regra | onde |
|---|---|---|---|---|---|---|---|---|
| `target_nodes` | 50 | ok | ok | ok | ok | até 7/10 | plano do piloto (H1 e H2 ficam para a varredura) | Train_Test_Validation.md |
| `num_init_seeds` | 2000 | ok | ok | ok | ok | até 4/10 | sementes iniciais do DISF | Data_Pipeline_Validation.md 2.2 |
| `augment` | não | ok | ok | ok | ok | até 4/10 | sem aumento de dados nos grafos | Data_Pipeline_Validation.md |
| `detector_min_size` | 256 | ok | ok | ok | ok | 7/10 (reconfirmado em 22/10) | maior F1 de presença no MLRSNet (validação) | Detector.md |
| `min_caixa_px` | 10 | ok | ok | ok | ok | até 7/10 | caixas com lado < 10 px saem | U2net.md 4.3 |
| `u2net_margem` | 0,25 | ok | ok | ok | ok | 5/11 | maior B/C na inspeção (66/154 = 42,9%), lotes 1 a 3 | Inspecao_resultado.md A3 |
| `u2net_manter_proporcao` | sim | ok | ok | ok | ok | 5/11 | idem (rodada vencedora) | Inspecao_resultado.md A3 |
| `u2net_recorte_quadrado` | não | ok | ok | ok | ok | 5/11 | idem | Inspecao_resultado.md A3 |
| `classes_caixa_inteira` | ['stadium'] | ok | ok | ok | ok | 5/11 | classes de região: stadium → caixa (3 de 5); as demais → máscara | Inspecao_resultado.md A4 |
| `u2net_limiar` | 0,5 | ok | ok | ok | ok | até 7/10 | limiar do sigmoide bruto do U²-Net | U2net.md |
| `u2net_area_min` | 0,05 | ok | ok | ok | ok | 7/10 | máscara < 5% da caixa é rejeitada (áreas só mudam com 3 máscaras boas rejeitadas) | U2net.md 4.3; Proximos_passos.md passo 3 |
| `u2net_area_max` | 0,95 | ok | ok | ok | ok | 7/10 | máscara > 95% do recorte é rejeitada | U2net.md 4.3 |
| `u2net_mascara_na_margem` | sim | ok | ok | ok | ok | 7/10 | a máscara pode ir além da caixa, até o limite do recorte | U2net.md 4.3 |
| `u2net_iou_min` | 0,5 | ok | ok | ok | ok | 7/10 | IoU da caixa da máscara com a caixa detectada < 0,5 → rejeitada | U2net.md 4.3 |
| `u2net_rejeicao` | caixa_se_score | ok | ok | ok | ok | 4/11 (mantida em 5/11) | máscara rejeitada → caixa inteira se score ≥ 0,8; senão descarta (decisão do usuário; teste da caixa inteira) | Inspecao_resultado.md A5 |
| `u2net_rejeicao_score_min` | 0,8 | ok | ok | ok | ok | 7/10 | score mínimo para a caixa inteira | U2net.md 4.3 |
| `contencao_mesma_classe` | 0,8 | ok | ok | ok | ok | 7/10 | caixa contida (> 80%) em outra da mesma classe sai | U2net.md 4.3 |
| `min_resto_px` | 30 | ok | ok | ok | ok | 7/10 | fragmento de superpixel < 30 px é fundido ao vizinho | U2net.md 4.3 |
| `min_fracao_restante` | 0,5 | ok | ok | ok | ok | 7/10 | objeto com < 50% da própria máscara é descartado | U2net.md 4.3 |
| `nms_iou` | nenhum | ok | ok | ok | ok | 4/11 | NMS entre classes desligado (nenhum par de classes com IoU > 0,5 no lote 1) | Proximos_passos.md passo 4 |
| `max_objetos` | nenhum | ok | ok | ok | ok | até 7/10 | sem limite de objetos por imagem | U2net.md |

| configuração | detector | U²-Net | nó-objeto | conf | decisão do conf | sha256 do detector | sha256 do U²-Net |
|---|---|---|---|---|---|---|---|
| `b` | coco | cru | mascara | 0,15 | 7/10: maior F1 de presença do COCO no MLRSNet | pesos do torchvision | `10025a17f49cd320` |
| `e` | dior | cru | mascara | 0,6 | 5/11: menor valor em {0,6; 0,7; 0,8} com ≥ 90% de caixas certas na inspeção (154/171); confirmado pelo usuário ("menos caixas, mas caixas reais") | `34029c8db94b919e` | `10025a17f49cd320` |
| `i` | dior | nenhum | caixa | 0,6 | 5/11: menor valor em {0,6; 0,7; 0,8} com ≥ 90% de caixas certas na inspeção (154/171); confirmado pelo usuário ("menos caixas, mas caixas reais") | `34029c8db94b919e` | `—` |
| `i3` | dior | nenhum | caixa | 0,3 | 10/11: teste da certeza das caixas (i3), regra escrita antes | `34029c8db94b919e` | `—` |

## 5. Treinos e testes

| fase | config. | grafos de | sementes | treino / validação / teste | commit | manifesto | split |
|---|---|---|---|---|---|---|---|
| piloto | `a` | `RAG` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | d588f8c | ok | ok |
| piloto (λ = 0) | `a` | `RAG` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | 32fe2cb | ok | ok |
| piloto (GCN) | `a` | `RAG` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | 32fe2cb | ok | ok |
| piloto (150 nós) | `a` | `RAG/N_150` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | 32fe2cb | — | ok |
| piloto (250 nós) | `a` | `RAG/N_250` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | 32fe2cb | — | ok |
| piloto | `b` | `b` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | d588f8c | ok | ok |
| piloto | `c` | `RAG` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | 5889c27 | ok | ok |
| piloto | `e` | `e` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | d588f8c | ok | ok |
| piloto | `g` | `i` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | e4ba530 | ok | ok |
| piloto | `h` | `e` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | d588f8c | ok | ok |
| piloto | `i` | `i` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | d588f8c | ok | ok |
| piloto (λ = 0) | `i` | `i` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | 32fe2cb | ok | ok |
| piloto (GCN) | `i` | `i` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | 32fe2cb | ok | ok |
| piloto (150 nós) | `i` | `i/N_150` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | 32fe2cb | — | ok |
| piloto (250 nós) | `i` | `i/N_250` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | 32fe2cb | — | ok |
| piloto | `i3` | `i3` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | e4ba530 | ok | ok |
| piloto | `j` | `RAG` | 1 | 13800 / 4600 / 4580 (+20 vistas) | d588f8c | ok | ok |
| piloto | `k` | `e` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | e4ba530 | ok | ok |
| piloto | `l` | `e` | 1, 16, 58 | 13800 / 4600 / 4580 (+20 vistas) | e4ba530 | ok | ok |
| completo | `a` | `RAG` | 1, 16, 20, 58, 123 | 63952 / 21317 / 21297 (+20 vistas) | c765f7a | ok | ok |
| completo | `c` | `RAG` | 1, 16, 20, 58, 123 | 63952 / 21317 / 21297 (+20 vistas) | 6962b93 | ok | ok |
| completo | `e` | `e` | 1, 16, 20, 58, 123 | 63952 / 21317 / 21297 (+20 vistas) | c765f7a | ok | ok |
| completo | `g` | `i` | 1, 16, 20, 58, 123 | 63952 / 21317 / 21297 (+20 vistas) | c765f7a | ok | ok |
| completo | `i` | `i` | 1, 16, 20, 58, 123 | 63952 / 21317 / 21297 (+20 vistas) | c765f7a | ok | ok |

- **Manifesto "—":** os grafos com 150 e 250 nós (estudos do piloto) ficaram só no Kaggle, na saída do notebook 04. Cada conjunto existe numa única versão dele, e o treino conferiu a contagem (23.000) ao extrair.
- **Hiperparâmetros** (congelados em 8/11 no commit `d588f8c`, sem mudança pelo ajuste na b): EMBEDDING_SIZE 64, DROPOUT 0.0, FFN_RESIDUAL False, BATCH_SIZE 64, EPOCHS 300, LR 0.001, WEIGHT_DECAY 3e-06, PACIENCIA_LR 10, PACIENCIA_PARADA 25, CLIP_GRAD 5.0, POS_WEIGHT_MAX 10.0, AVALIAR_TREINO_A_CADA 10, LAMBDA_OBJ 1.0, VIS_DIM 18, CLIP_DIM 512, NUM_OBJECT_CLASSES 60.
- **Treino:** Kaggle, GPU Tesla T4 (dois treinos ao mesmo tempo, um por GPU). Na GPU, a soma por vizinhança do PyG não é determinística: a semente 1 da configuração a, treinada duas vezes, deu 85.26% e 84.28% no teste (`repro_gpu`).

- **Ambiente do treino** (`data/validacao/treino_kaggle/piloto/requirements.lock.txt`): numpy==1.26.4, scikit-learn==1.9.1, scipy==1.17.1, torch==2.4.1+cu121, torch-geometric==2.8.1, torch-scatter==2.1.2+pt24cu121.

## 6. Inspeção visual (artefatos)

Lotes 1 a 3 (94 imagens), regras escritas antes da contagem; resultado em `doc/Inspecao_resultado.md`.

| arquivo | linhas | sha256 |
|---|---|---|
| `data/inspecao/rodadas/anotacao_claude.csv` | 483 | `691bf5802c022150…` |
| `data/inspecao/rodadas/anotacao_claude_caixas.csv` | 131 | `a786fd0fd303e1c8…` |
| `data/inspecao/rodadas/erros_de_metodo.csv` | 2 | `0baa1f7239a1727f…` |
| `data/inspecao/rodadas/sorteio_imagens.csv` | 160 | `b26f1fec148dad93…` |

## 7. Conferência

Nenhuma divergência.
