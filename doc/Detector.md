# Auditoria do detector: fine-tuning no DIOR e uso na geração dos grafos

Arquivos analisados: `finetune_detector.py`, `graph_utils.py` e `dataset_parallel.py` (enviados antes).

## Veredito

A adaptação do Faster R-CNN ao DIOR está montada de forma padrão e correta (troca do preditor, rótulos, caixas horizontais, normalização interna do torchvision). O problema é o que **não** existe:

1. **Nenhuma avaliação.** Não há divisão de validação, mAP, seleção de checkpoint nem medida da qualidade do detector no MLRSNet. Como toda a arquitetura do E-RAG depende do detector, o resultado do Teste 2 não pode ser interpretado sem isso.
2. **O código de geração enviado só carrega o COCO.** O `dataset_parallel.py` instancia `fasterrcnn_resnet50_fpn_v2(weights=DEFAULT)` e o `graph_utils.py` usa `COCO_CLASSES` para o texto. Não há nenhum trecho que carregue os pesos do DIOR ou troque o número de classes.
3. **Diferença de domínio nunca medida:** treino em imagens de 800 px (DIOR) e uso em imagens de 256 px ampliadas (MLRSNet), sem augmentation de escala ou desfoque.
4. **Falsos positivos em cenas de paisagem** (floresta, deserto, rio) não medidos nem controlados, e o limiar de confiança não foi calibrado para o DIOR.

---

## Achado (outubro de 2026): os pesos do fine-tuning antigo têm NaN

O arquivo `fasterrcnn_resnet50_dior_final.pth`, gerado pelo código antigo, carrega sem erro (21 classes, arquitetura correta), mas **não devolve nenhuma caixa**, com qualquer `conf`, em nenhuma imagem testada (`airplane`, `storage_tank`, `harbor_port`, `tennis_court`), com `min_size` 800 ou 256.

- **Causa:** 10 dos 404 tensores do arquivo têm NaN. São as estatísticas (`running_mean`, `running_var`) de camadas de BatchNorm do FPN (`backbone.fpn.layer_blocks.*`) e da cabeça das caixas (`roi_heads.box_head.*`). É o problema do item DM2: na variante v2, essas BatchNorm são comuns e foram atualizadas em modo de treino com lote pequeno e precisão mista.
- **Consequência:** qualquer E-RAG gerado com esses pesos é idêntico ao RAG, sem nenhum erro. Se o Teste 2 antigo usou esse arquivo, ele comparou o RAG com ele mesmo.
- **O que foi feito no gerador:** ao carregar pesos (detector e U²-Net), o código agora para a execução se houver NaN ou inf, antes de gerar qualquer grafo.
- **Para o fine-tuning revisado:** manter as BatchNorm em `eval()` (ou congeladas) durante o treino, e conferir `torch.isfinite` na perda a cada passo e nos pesos antes de salvar.

## Ajustes do fine-tuning no servidor (outubro de 2026)

- **Falta de memória disfarçada.** Na GPU de 8 GB do servidor, imagens densas do DIOR (centenas de veículos) em 1.200 px estouraram a memória. Com o driver 465, o PyTorch 2.4 mostra isso como `nvmlDeviceGetNvLinkRemoteDeviceType ... undefined symbol`, não como "out of memory". O `finetune_detector.py` reconhece as duas formas, pula o lote e registra as imagens no manifesto (`imagens_sem_memoria`), parando se passar de 100 por época.
- **Escala de treino reduzida.** A proposta da seção 6 era sortear a escala entre 0,5× e 1,5×; o treino no servidor usa `--escala_max 1000` (0,5× a 1,2×). Pesa pouco para o uso: as imagens do MLRSNet têm 256 px e são ampliadas para 800 na detecção, então o detector não precisa ver objetos maiores que no treino.
- **Validação por época em 1.000 imagens** (`--max_val`), sorteadas uma vez. Serve só para escolher o checkpoint; a medida do detector é a do DIOR-test.
- **Arquivos abertos.** A validação acumulava tensores vindos dos processos do DataLoader e estourou o limite de arquivos abertos do servidor; corrigido com cópia dos tensores e a estratégia de compartilhamento `file_system`.

> **`conf` do DIOR: 0,6 desde 5 de novembro de 2026** (confirmado pelo usuário; `CONF_DO_DETECTOR`, commit `951f6ff`). Histórico: em 4 de novembro, o `conf` do DIOR passou a ser revisto. Depois da inspeção visual, o usuário decidiu subir o `conf` como decisão rígida para não incluir caixas imprecisas ou falsas, trocando o F1 de presença pela precisão. Regra e resultado em `Proximos_passos.md` (passo 3) e `Inspecao_resultado.md`; avaliação no MLRSNet com `conf` 0,5 a 0,8 em `data/validacao/detector_dior_conf/` (25 imagens por cena: F1 de presença 0,605 / **0,608** / 0,585 / 0,567 e precisão 0,762 / **0,821** / 0,808 / 0,767 com 0,5 / 0,6 / 0,7 / 0,8; imagens objeto-central com detecção 59,9 / 57,0 / 53,3 / 48,9%). A regra da inspeção dá 0,6, que também é o melhor F1 dessa avaliação. O `min_size` 256 não muda.

## Resultado do fine-tuning e escolha de `conf` e `min_size` (7 de outubro de 2026)

**Treino.** 12 épocas, lote 2, precisão mista, escala até 1.000 px; nenhum lote pulado. O mAP@0,5 na amostra de validação subiu de 0,52 (época 1) a 0,80 (época 11, o `best.pth`).

**DIOR-test** (11.738 imagens, `min_size` 800):

| Recorte | mAP@0,5 |
| --- | --- |
| Geral | 0,695 |
| Objetos pequenos (< 32² px) | 0,241 |
| Objetos médios | 0,549 |
| Objetos grandes (≥ 96² px) | 0,876 |

O detector é bom nos objetos grandes e fraco nos pequenos, o que importa para `vehicle` e `ship`.

**MLRSNet, F1 de presença** (2.300 imagens de validação, 50 por classe; média sobre as classes do detector com tag equivalente):

| `min_size` | `conf` | DIOR | COCO |
| --- | --- | --- | --- |
| 256 | 0,15 | 0,573 | **0,444** |
| 256 | 0,3 | 0,591 | 0,404 |
| 256 | 0,5 | **0,585** | 0,362 |
| 512 | 0,15 | 0,537 | 0,381 |
| 512 | 0,3 | 0,562 | 0,341 |
| 512 | 0,5 | 0,566 | 0,284 |
| 800 | 0,15 | 0,465 | 0,386 |
| 800 | 0,3 | 0,495 | 0,319 |
| 800 | 0,5 | 0,487 | 0,256 |

**Decisão, pela regra escrita antes** (maior F1 de presença; em empate de até 0,02, menos detecções nas cenas de paisagem):

- **`min_size` = 256, para os dois detectores.** Não ampliar a imagem é melhor do que o padrão do torchvision (800): no DIOR, 0,59 contra 0,49. É a diferença de domínio do item D3, medida: ampliar 256 → 800 deixa a imagem borrada e os objetos fora da escala do treino.
- **DIOR: `conf` = 0,5.** O maior F1 é o de 0,3 (0,591), mas 0,5 (0,585) está dentro do empate e tem menos detecções em paisagem: média de 4,0% das imagens de `beach`, `chaparral`, `desert`, `forest`, `meadow` e `mountain`, contra 6,7% com 0,3.
- **COCO: `conf` = 0,15.** O maior F1 (0,444), sem empate.

**Leitura.**

- O DIOR é claramente melhor que o COCO na presença (0,59 contra 0,44), e a média do COCO é sobre só 3 classes (`airplane`, `car`, `boat`), contra 16 do DIOR.
- `meadow` é a cena de paisagem com mais falsos positivos (10% das imagens mesmo com `conf` 0,5).
- O custo do `conf` 0,5 é ter menos caixas: 36,6% das imagens têm alguma detecção, contra 43,1% com 0,3. Se as estatísticas da geração mostrarem poucas imagens objeto-central com nó-objeto, 0,3 é a alternativa, dentro do mesmo empate. *(Substituído em 5 de novembro de 2026: o `conf` do DIOR é 0,6, e a fração de imagens com nó-objeto deixou de ser condição para gerar; `Proximos_passos.md`, passo 3.)*

Os valores estão no código: `detector_min_size` em `PARAMS_ERAG` e `CONF_DO_DETECTOR` em `dataset_parallel.py`.

## Novo treino no Kaggle (22 de outubro de 2026)

O servidor ficou fora, e o `best.pth` acima só existia lá. O detector foi treinado de novo no Kaggle (`kaggle/01_finetune_detector.ipynb`, `Kaggle.md`), com os mesmos hiperparâmetros (12 épocas, lote 2, precisão mista, escala até 1.000 px, semente 42) e as mesmas versões de torch e numpy, numa Tesla T4: 3,2 h, nenhum lote pulado, commit `11f7275`, árvore limpa. Melhor época: a 12ª (mAP@0,5 de 0,806 na amostra de validação). sha256 do `best.pth`: `34029c8d…`.

| | Treino do servidor (7/10) | Treino do Kaggle (22/10) |
| --- | --- | --- |
| DIOR-test, geral | 0,695 | **0,696** |
| Pequenos / médios / grandes | 0,241 / 0,549 / 0,876 | 0,244 / 0,563 / 0,877 |
| F1 de presença, `min_size` 256, `conf` 0,15 / 0,3 / 0,5 | 0,573 / 0,591 / 0,585 | 0,581 / **0,594** / 0,588 |
| F1 de presença, `min_size` 512 | 0,537 / 0,562 / 0,566 | 0,534 / 0,561 / 0,579 |
| F1 de presença, `min_size` 800 | 0,465 / 0,495 / 0,487 | 0,459 / 0,482 / 0,493 |
| Detecções em paisagem, `min_size` 256, `conf` 0,15 / 0,3 / 0,5 | ? / 6,7% / 4,0% | 11,3% / 7,3% / **3,3%** |

O treino se reproduziu: as diferenças são da ordem do ruído de uma GPU para outra.

**Decisão, pela mesma regra:** `min_size` 256 (a melhor linha de novo). O maior F1 é o de `conf` 0,3 (0,594); 0,5 (0,588, diferença de 0,006) e 0,15 (0,581, diferença de 0,013) estão dentro do empate de 0,02, e 0,5 tem menos detecções em paisagem (3,3% contra 7,3% e 11,3%). **`conf` do DIOR continua 0,5**; o código não muda. Com `conf` 0,5, as cenas de paisagem com mais detecções são `beach` e `meadow` (6% cada). Relatórios em `data/validacao/detector_dior/`; o ambiente exato, em `saved_models/dior/requirements.lock.txt`.

## 1. Como o detector entra no pipeline hoje

| Etapa | Arquivo | O que acontece |
| --- | --- | --- |
| Treino | `finetune_detector.py` | Faster R-CNN ResNet-50 FPN v2 pré-treinado no COCO, preditor trocado para 21 classes (20 do DIOR + fundo), SGD, 10 épocas, AMP |
| Carga na geração | `dataset_parallel.py` (`init_worker_vision`) | `fasterrcnn_resnet50_fpn_v2(weights=DEFAULT)`: **COCO**, 91 classes. Cada worker de GPU carrega o seu |
| Inferência | `graph_utils.py` | `detector(img_tensor)[0]` sobre a imagem inteira, `no_grad`, filtro `scores >= conf` |
| Caixas | `graph_utils.py` | `astype(int)`, recorte ao tamanho da imagem, descarte de caixas com menos de 10 px em qualquer lado |
| Rótulo | `graph_utils.py` | `COCO_CLASSES[label_id]` vira o texto do CLIP. A linha de `AERIAL_CLASSES` está comentada |
| Uso | `graph_utils.py` | A caixa recorta a imagem, o U²-Net gera a máscara e os superpixels cobertos viram um nó-objeto |

O `label_id` **não é salvo** no grafo: só o vetor do CLIP resultante.

---

## 2. O que está correto

**No fine-tuning**
- **Troca do preditor:** `FastRCNNPredictor(in_features, num_classes)` sobre `roi_heads.box_predictor.cls_score.in_features` é o procedimento certo, também na versão v2.
- **Número de classes:** 21, com o índice 0 reservado ao fundo. `AERIAL_CLASSES` tem as 20 classes do DIOR na ordem do dicionário `class_to_idx`.
- **Caixas horizontais** (HBB): apropriadas para o Faster R-CNN. O código procura as anotações "Horizontal Bounding Boxes".
- **Tratamento das caixas:** recorte aos limites da imagem, troca de xmin/xmax e ymin/ymax invertidos, descarte de caixas com menos de 4 px.
- **Pré-processamento:** `to_tensor` em [0, 1]; a normalização e o redimensionamento ficam dentro do modelo do torchvision, então treino e inferência são consistentes.
- **Camadas treináveis:** com pesos pré-treinados, o torchvision congela as primeiras camadas do backbone (padrão de 3 blocos treináveis); `params` inclui só o que tem `requires_grad`.
- **`collate_fn`**, `drop_last`, lista de imagens ordenada, `set_to_none=True`, `cudnn.benchmark=False`.
- Um checkpoint por época e um final.

**No uso na geração**
- `detector.eval()` e `torch.no_grad()`.
- Passar um tensor `[1, 3, H, W]` ao detector funciona (o torchvision itera sobre a primeira dimensão).
- A imagem RGB em `uint8` vira tensor em [0, 1] por `ToTensor`, o mesmo formato do treino.
- Os rótulos dos `keep` estão alinhados com as caixas.
- O recorte da caixa ao tamanho da imagem antes do U²-Net.

---

## 3. Problemas, por gravidade

### Alta

**D1. Sem avaliação nem seleção de checkpoint.**
O script usa todo o `JPEGImages-trainval` para treinar e não mede nada: nem perda de validação, nem mAP. Salva 10 checkpoints por época e o "final" (que é a época 10, com taxa de aprendizado de 1e-6). Você não sabe se o modelo é bom, qual época é a melhor, nem se as classes pequenas (vehicle, ship, chimney) foram aprendidas.
*Correção:* treinar em `train`, escolher em `val` por mAP@0,5, avaliar no `test` do DIOR e, se quiser, refazer com `trainval` e número de épocas fixo. (No DIOR, pelo que sei, são ~5,9 mil imagens de treino, ~5,9 mil de validação e ~11,7 mil de teste; confira na sua cópia.)

**D2. A geração não carrega o detector finetunado.**
No código enviado, `init_worker_vision` constrói o COCO e o `graph_utils.py` traduz os ids por `COCO_CLASSES`. Se o Teste 2 usou o DIOR, foi por outra versão do código, não reproduzível a partir dos arquivos enviados. Com o DIOR e a linha do COCO ativa, o id 1 vira "person" em vez de "airplane". Além disso, o carregamento precisa reconstruir a arquitetura com 21 classes antes do `load_state_dict` (seção 8).
*Correção:* o detector, o arquivo de pesos e a lista de classes vêm do `configs.yaml`; o grafo guarda `obj_class`.

**D3. Diferença de domínio nunca medida.**
O DIOR tem imagens de 800×800 e o MLRSNet, de 256×256. Na inferência, o modelo amplia a imagem de 256 para ~800 px (cerca de 3,1×), o que a deixa desfocada e altera a escala aparente dos objetos em relação ao treino. O treino não tem nenhuma augmentation de escala, desfoque nem recorte. Não sabemos se o detector funciona bem nas imagens do MLRSNet.
*Correção:* augmentation de escala e desfoque no treino, e medir o desempenho **no MLRSNet** (seção 7).

**D4. Falsos positivos em paisagens e limiar não calibrado.**
O E-RAG só ajuda se as detecções forem corretas. Em floresta, deserto ou rio, uma detecção é um falso positivo por definição, e ela vira um nó-objeto com rótulo errado. O limiar `conf` (0,15 na versão antiga, 0,2 no plano) foi herdado do COCO e não tem relação com a calibração do modelo no DIOR.
*Correção:* medir a taxa de imagens de paisagem com pelo menos uma detecção, por limiar, e escolher o limiar na validação.

**D5. Objetos aninhados e a ordem de resolução das máscaras.**
No DIOR existem classes-contêiner: `airport` contém `airplane`, `harbor` contém `ship`, `stadium` contém `groundtrackfield`/`baseballfield`, `overpass` e `Expressway-toll-station` contêm `vehicle`. A regra do plano de dados ("maior score primeiro", com `claimed`) faz uma caixa grande de aeroporto, se tiver score maior, ficar com todos os pixels e apagar os aviões. Definir a política é decisão de projeto, não detalhe: por exemplo, ordenar por **área crescente**, de modo que os objetos pequenos guardem os seus pixels e o contêiner receba o resto.

### Média

| # | Onde | Problema | Correção |
| --- | --- | --- | --- |
| DM1 | Agendador | `StepLR(step_size=3, gamma=0.1)` em 10 épocas: a taxa de aprendizado vai a 1e-4 na época 4, 1e-5 na 7 e 1e-6 na 10. As últimas épocas praticamente não treinam. Sem warmup | Warmup de algumas centenas de iterações, depois cosseno ou degraus nos ~70% e ~90% do treino. Escolher na validação |
| DM2 | BatchNorm (verificar) | Na variante **v2** do torchvision, o backbone e as cabeças usam `BatchNorm2d` comum (diferente da v1, que congela). Com `model.train()` e lote de 4, as estatísticas são atualizadas com poucas imagens, o que pode degradar o modelo | Confirmar na sua versão (`print(model.backbone.body.layer1[0].bn1)`); se for `BatchNorm2d`, deixar as BN do backbone em `eval()` ou usar lote maior |
| DM3 | AMP | `scaler.unscale_` e `clip_grad_norm_` foram removidos "para não bugar a GPU", mas cortar a norma do gradiente é o que estabiliza o treino de detectores; o padrão é `scaler.unscale_(optimizer)` seguido de `clip_grad_norm_`. `torch.cuda.amp.autocast/GradScaler` estão obsoletos nas versões recentes (`torch.amp`) | Restaurar o clipping com `unscale_`; investigar a causa real do problema de GPU |
| DM4 | Laço de treino | `torch.cuda.empty_cache()` a cada iteração força sincronização e realocação e deixa o treino lento. `losses.item()` sincroniza a cada passo. Lotes com menos de 2 imagens "válidas" são descartados sem necessidade (o Faster R-CNN aceita 1 imagem) | Remover `empty_cache()`; sincronizar só ao logar; aceitar lotes menores |
| DM5 | Augmentation | Nenhuma. Imagens aéreas são invariantes a flips e rotações de 90° | Flips horizontal e vertical, rotação de 90° (com transformação das caixas), escala aleatória, variação de cor |
| DM6 | Classes ignoradas | `if name not in self.class_to_idx: continue` descarta objetos sem aviso. Se o nome no XML diferir de `AERIAL_CLASSES` (caixa alta/baixa, hífen), classes inteiras somem do treino | Contar e imprimir os nomes ignorados; falhar se passar de um limiar |
| DM7 | Reprodutibilidade | Sem semente, sem manifesto (hash da lista de imagens, hiperparâmetros, versão do torchvision, lista de classes). Pesos em `models/`, enquanto os outros modelos estão em `saved_models/` | `set_seed`, `manifest.json`, `classes.json` ao lado dos pesos, um único diretório de modelos |
| DM8 | Objetos pequenos | Âncoras e `min_size` padrão. No DIOR, `vehicle`, `ship`, `chimney` e `storagetank` são pequenos, e o recorte de 256 px ampliado agrava isso | Avaliar mAP por tamanho (pequeno, médio, grande); considerar `min_size` maior no treino |
| DM9 | Espaço em disco | 10 checkpoints por época (~170 MB cada) mais o final | Guardar só o melhor e o último |

### Baixa

- Sem log de perda por componente (classificação, caixa, RPN) nem curvas.
- Sem distinção entre "detector para avaliação" e "detector para produção" (por exemplo, `box_score_thresh` padrão de 0,05).
- Cada worker de GPU processa uma imagem por vez; agrupar imagens em lote acelera a Fase 2.
- `torch.cuda.empty_cache()` por imagem também na Fase 2 do `dataset_parallel.py`.

---

## 4. O que pode ser melhorado (sem mudar a ideia)

- **NMS entre classes** na inferência (por exemplo, IoU 0,7), para não gerar duas caixas na mesma região com classes diferentes. Cuidado com o aninhamento legítimo do item D5; por isso o NMS deve ser entre classes *parecidas* ou com limiar alto.
- **Limite de detecções por imagem** (top-K por score), para que texturas não gerem dezenas de nós-objeto.
- **`min_size` na inferência** como hiperparâmetro (256, 512, 800): a escolha de ampliar 256 para 800 é um padrão do torchvision, não uma decisão sua. Avalie pela concordância de presença no MLRSNet (seção 7).
- **Limiar por classe** ou calibração dos scores, se a sensibilidade variar muito entre as classes.
- **Salvar as caixas e scores brutos** de cada imagem (CSV/`npz`) na geração, para poder variar `conf` sem reexecutar o detector.

---

## 5. O que falta

1. **Avaliação do detector no DIOR-test:** mAP@0,5 por classe e por tamanho.
2. **Avaliação no MLRSNet** (o que importa para o TCC): concordância de presença com as tags mapeadas (Etapa 1.5 do documento do pipeline) e taxa de falsos positivos em paisagens.
3. **Carregamento correto do detector DIOR** na geração, com verificação do número de classes e da ordem.
4. **Política para objetos aninhados** (D5) e para classes de região grande (airport, stadium, dam), onde a "máscara do U²-Net" tende a ser a caixa inteira.
5. **Manifesto do fine-tuning** e arquivo `classes.json`.
6. **Decisão sobre `conf`, `min_size` e NMS**, tomada na validação (imagens de treino/validação do MLRSNet), nunca no teste.

---

## 6. Proposta de fine-tuning revisado

Os valores são pontos de partida a ajustar na validação.

- **Dados:** treino no `train` do DIOR e seleção no `val`. Opcional: reajuste final em `trainval`, com o número de épocas fixado.
- **Augmentation:** flip horizontal e vertical, rotação de 90°, escala aleatória (por exemplo 0,5× a 1,5×), variação de cor e, com probabilidade de ~0,5, **redução para 256–512 px seguida de ampliação de volta**, para imitar as imagens ampliadas do MLRSNet.
- **Otimização:** SGD com momentum 0,9, `lr≈0,005` a `0,01` para lote de 4 a 8, com warmup de ~500 iterações, cosseno ou degraus a ~70% e ~90%, weight decay 1e-4 a 5e-4, 12 épocas, clipping da norma do gradiente com `unscale_`.
- **BatchNorm:** conferir o item DM2 e, se aplicável, manter as BN do backbone em `eval()`.
- **Seleção:** melhor mAP@0,5 no `val`. Guardar melhor e último.
- **Saída:** `best.pth`, `last.pth`, `classes.json`, `manifest.json` (semente, hash da lista de imagens, hiperparâmetros, versões).

---

## 7. Avaliação do detector

**(a) DIOR-test (qualidade geral).** mAP@0,5 por classe e por tamanho, com `torchmetrics.detection.MeanAveragePrecision` ou `pycocotools`.

**(b) MLRSNet, concordância de presença (o que importa para o E-RAG).**
Para as imagens cujas tags têm equivalente nas 20 classes do DIOR:
- precisão e revocação de *presença* da classe por imagem, por limiar de confiança;
- escolher `conf` (e `min_size`) pelo melhor F1 num subconjunto de imagens **de treino/validação** do MLRSNet.

**(c) MLRSNet, falsos positivos em paisagens.**
Fração de imagens das classes landscape (floresta, deserto, rio, campo…) com pelo menos uma detecção acima do limiar, e o histograma dos rótulos detectados. Para comparação, o mesmo com o COCO cru.

**(d) Sensibilidade.** Repetir (b) e (c) para `min_size` ∈ {256, 512, 800} e `conf` ∈ {0,15, 0,3, 0,5}.

**Como ler:** se (a) é bom e (b) é ruim, o problema é a diferença de domínio (D3). Se (b) é bom e (c) é ruim, o limiar está baixo ou faltam exemplos negativos. Um detector ruim em (b) explica sozinho um E-RAG sem ganho, sem culpar o U²-Net ou o CLIP.

---

## 8. Carregamento correto na geração

```python
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

def load_dior_detector(weights_path, num_classes, device):
    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                       num_classes=num_classes)   # 21 para o DIOR
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)      # estrito: falha se a arquitetura ou as classes divergirem
    return model.to(device).eval()
```

- `num_classes`, o caminho dos pesos e a lista de classes (`classes.json`) vêm do `configs.yaml`.
- Depois de carregar, imprimir `len(classes)` e as duas primeiras classes, e conferir que batem com o `classes.json` do fine-tuning.
- O texto do CLIP e o `obj_class` do grafo usam a lista **da configuração**, nunca `COCO_CLASSES` fixo no código.

---

## 9. Ordem sugerida

1. **Avaliar o detector que você já tem**, sem retreinar: DIOR-test (a), e no MLRSNet (b) e (c). Isso já responde se vale refazer o fine-tuning.
2. Corrigir a carga do detector e o mapeamento de rótulos (D2), e adotar `obj_class` no grafo.
3. Escolher `conf`, `min_size` e NMS na validação (seção 7d).
4. Decidir a política de objetos aninhados (D5) antes de implementar o item 2.8 do documento do pipeline.
5. Se a avaliação (1) mostrar problemas, refazer o fine-tuning com a seção 6, comparando com o modelo atual nas mesmas métricas.
6. Congelar o detector (pesos, classes, `conf`, `min_size`, NMS) e registrá-lo no manifesto da geração.

**Critério de aceite:** mAP@0,5 no DIOR-test reportado; concordância de presença e taxa de falsos positivos no MLRSNet reportadas para o COCO cru e para o DIOR; a geração usando a lista de classes da configuração, verificada por teste automático (por exemplo, uma imagem de avião deve produzir o texto "airplane").