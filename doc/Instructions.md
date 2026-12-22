# Instruções de uso

Todos os comandos são executados a partir da raiz do projeto (`e-brm/`).

## Etapa 1 – Gerar os grafos (RAG e E-RAG)

### 1.1 O que precisa existir antes

| O que | Onde | Necessário para |
| --- | --- | --- |
| Imagens do MLRSNet | `data/raw/MLRSNet/images/{classe}/{imagem}.jpg` | Tudo |
| Splits | `data/split.json`, `data/split_500.json`, `data/split_110.json` | Tudo |
| Configurações | `configs.yaml` (raiz) | Tudo |
| Código do U²-Net | `models/u2net/u2net.py` | E-RAG com máscara (b, e, n) |
| Pesos do U²-Net cru | `saved_models/u2net/u2net.pth` | b, e |
| Pesos do U²-Net finetunado | `saved_models/u2net_finetuned/u2net.pth` | n |
| Pesos do detector DIOR | `saved_models/dior/best.pth` (gerado por `scripts/finetune_detector.py`) | e, i, n |
| Pesos do detector COCO | Baixados pelo torchvision na primeira execução | b |

Se algo faltar, o gerador para em segundos com uma mensagem dizendo o que procurou e onde. Ele também para se os pesos de um modelo tiverem NaN (treino que divergiu). Os caminhos dos pesos são constantes no topo de `src/graph_builder/dataset_parallel.py` (`U2NET_PESOS`, `DETECTORES`).

**Nada precisa ser rodado antes da geração.** Em particular:

- `scripts/build_clip_table.py` **não** é pré-requisito e **não** é chamado pelo gerador. O CLIP não entra nos grafos: o grafo guarda só a classe detectada (`obj_class`), e o vetor do CLIP é montado no treino. A tabela só é necessária antes de **treinar** uma configuração que usa CLIP (ver 1.7).
- O RAG base não precisa ser gerado à parte: toda geração de E-RAG gera antes os RAGs que faltarem. Mesmo assim, a ordem recomendada é gerar a configuração `a` primeiro (ver 1.4).
- Os fine-tunings (detector DIOR, U²-Net, CLIP) são pré-requisito só das configurações que os usam (tabela acima).

### 1.2 Linha de comando

```
python scripts/run_dataset_builder.py --config_id <id> [--subset N] [--target_nodes N] [--conf x] [--overwrite] [--dry_run]
```

| Parâmetro | Obrigatório | Padrão | O que faz |
| --- | --- | --- | --- |
| `--config_id` | **Sim** | — | Configuração do `configs.yaml` a gerar. Sem ele, o script lista as disponíveis |
| `--subset N` | Não | dataset completo | Gera só as imagens de `data/split_N.json` (500 = piloto, 110 = extra). Não muda a pasta de saída |
| `--target_nodes N` | Não | 50 | Número de superpixels do DISF. Cada valor tem a sua pasta (`N_50`, `N_150`...) |
| `--conf x` | Não | 0,2 | Limiar de confiança do detector. Ignorado (com aviso) na configuração `a` |
| `--overwrite` | Não | desligado | Apaga e regera **a pasta da configuração pedida**, inteira |
| `--dry_run` | Não | desligado | Só mostra o plano: pastas, quantos grafos já existem e quantos faltam |

Tudo que descreve uma configuração (detector, U²-Net, tipo de nó-objeto) vem do `configs.yaml`, não da linha de comando.

### 1.3 Configurações

| ID | Gera grafos? | O que gera | Usa os grafos de |
| --- | --- | --- | --- |
| a | Sim | RAG base | — |
| b | Sim | E-RAG: COCO cru + U²-Net cru | — |
| e | Sim | E-RAG: DIOR finetunado + U²-Net cru | — |
| i | Sim | E-RAG: DIOR finetunado, caixa inteira como nó (sem U²-Net) | — |
| n | Sim | E-RAG: DIOR finetunado + U²-Net finetunado | — |
| j | Não | — | a |
| h, k, l | Não | — | e |
| g | Não | — | n |

As configurações que não geram grafos só mudam o que acontece no treino (qual vetor do CLIP é montado). Pedir uma delas ao gerador não é erro: ele avisa de qual configuração os grafos vêm e termina.

### 1.4 Ordem recomendada e exemplos

```bash
# 1. Conferir o plano sem gerar nada
python scripts/run_dataset_builder.py --config_id a --subset 500 --dry_run

# 2. RAG base do piloto (só CPU)
python scripts/run_dataset_builder.py --config_id a --subset 500

# 3. E-RAG do piloto (usa GPU, se houver)
python scripts/run_dataset_builder.py --config_id b --subset 500
python scripts/run_dataset_builder.py --config_id e --subset 500

# 4. Depois, o dataset completo: pula o que o piloto já gerou
python scripts/run_dataset_builder.py --config_id a
python scripts/run_dataset_builder.py --config_id e

# Outra granularidade (pastas separadas, N_150)
python scripts/run_dataset_builder.py --config_id a --subset 500 --target_nodes 150
```

- **Gere a configuração `a` antes das outras.** Todas as configurações de E-RAG leem a mesma pasta de RAG. Com o RAG completo, várias configurações de E-RAG podem ser geradas ao mesmo tempo. Se ainda faltarem RAGs, só uma geração por vez escreve na pasta: a segunda para com um aviso (arquivo `.lock`).
- **Rodar de novo o mesmo comando continua de onde parou:** os grafos que já existem são pulados e as imagens que falharam são tentadas de novo.
- **Mudar um parâmetro de uma pasta que já existe aborta**, mostrando o que mudou (por exemplo `conf: gravado=0.2 | atual=0.3`). Para trocar o valor de propósito, use `--overwrite`. Com uma configuração de E-RAG, o `--overwrite` não toca no RAG base.

### 1.5 O que é gerado

```
data/processed/
├── RAG/N_50/                      RAG base: gerado uma vez, usado por todas as configurações
│   ├── manifest.json              parâmetros com que a pasta foi gerada + versões, data e commit
│   ├── estatisticas.csv           uma linha por imagem gerada
│   ├── falhas.csv                 falhas da última execução, com a etapa do erro
│   ├── RAG_{split}_{classe}_{imagem}.pt
│   └── masks/RAG_{split}_{classe}_{imagem}.npz     mapa de superpixels (não é lido no treino)
└── b/N_50/                        E-RAG da configuração b (mesma estrutura, arquivos ERAG_*)
```

- `{split}` é `train`, `validation` ou `test`, vindo do `split.json`; `{classe}` é o índice da classe de cena (0 a 45).
- Cada `.pt` tem `x` `[N, 18]`, `is_object` `[N, 1]`, `obj_class` `[N]`, `edge_index`, `edge_attr` `[E, 1]`, `y` e `name`. O layout completo está comentado em `src/utils/graph_utils.py`.
- Os nomes dos arquivos de RAG e de E-RAG casam um a um.

### 1.6 Como saber se deu certo

- O resumo no fim de cada fase mostra `n_ok / n_falhas / n_puladas`. Na Fase 2 aparecem também as caixas detectadas, as rejeitadas por regra, os nós-objeto criados e quantas imagens ficaram sem nenhum.
- O comando termina com código de saída 1 se houve alguma falha. Toda falha está em `falhas.csv` com a etapa (`leitura`, `detector`, `u2net`, `montagem_grafo`, `salvamento`).
- `python scripts/run_dataset_builder.py --config_id <id> [--subset N] --dry_run` deve mostrar "0 a gerar" quando a geração está completa.
- **Validação dos grafos** (Etapa 3 do `Data_Pipeline_Validation.md`, itens 3.1 a 3.4). Só lê `data/processed`; não precisa das imagens nem dos modelos:

  ```bash
  python scripts/validate_graphs.py --config_id a --subset 500
  python scripts/validate_graphs.py --config_id b --subset 500
  ```

  Confere manifesto, completude, as assertions em todos os grafos, que RAG e E-RAG têm os mesmos arquivos e que um E-RAG sem nó-objeto é igual ao RAG. Grava `resumo.json`, `problemas.csv`, `por_classe.csv` e `deteccoes.csv` em `data/validacao/{config}_N{target_nodes}_subset{N}/` e termina com código 1 se achar algum problema. Com a tabela de tipos de classe em `data/tabelas/tabela_1_4.csv`, os relatórios saem separados por tipo de cena.

### 1.7 Ferramentas de apoio

**Hiperparâmetros do E-RAG.** O `min_size` do detector, os limiares do U²-Net, a política de rejeição, a margem de contexto, o tamanho mínimo de caixa e de resto, o NMS e o limite de objetos ficam em `PARAMS_ERAG`, em `src/utils/graph_utils.py`. Não são argumentos de linha de comando; entram no `manifest.json`, e mudar qualquer um exige `--overwrite` nas pastas de E-RAG.

**Inspeção visual.** Mostra superpixels, caixas do detector, saída do U²-Net e E-RAG final de uma imagem, com todos os parâmetros ajustáveis. Roda o pipeline ao vivo, sem ler `data/processed`, então serve para escolher parâmetros **antes** de gerar.

```bash
python scripts/inspect_graphs.py --subset 500        # interface em http://127.0.0.1:7860
python scripts/inspect_graphs.py --lote --subset 500 --classes airplane forest --n_por_classe 3 --detector dior
```

Em um servidor remoto: `ssh -L 7860:127.0.0.1:7860 usuario@servidor`. As marcações feitas na interface vão para `data/inspecao/marcacoes.csv`.

**Tabelas da Etapa 1** (`data/tabelas/`): `python scripts/etapa1/build_tables.py` recalcula, sobre o dataset filtrado e os subsets, a matriz cena × objeto, a frequência das tags, o tipo de cada cena (`tabela_1_4.csv`), a cobertura dos detectores e o resumo das exclusões. Precisa dos rótulos em `data/raw/MLRSNet/labels` (ou `--labels_dir`). O mapeamento de tags (`tabela_1_5.csv`) é escrito à mão e é a única entrada manual. Rode de novo se o split ou o mapeamento mudarem.

**Estudo das features de nó** (item 2.9 do documento do pipeline): `python scripts/etapa1/feature_study.py --subset 500` compara, na validação, as features originais com cada grupo candidato. Não é pré-requisito de nada; serve para confirmar a escolha das 18 features.

**Testes** (dados sintéticos, sem modelos): `python tests/test_graph_utils.py` (construtor de grafos e tabela do CLIP) e `python tests/test_detection_eval.py` (mAP e augmentation do detector).

**Tabela do CLIP.** Necessária só antes do treino, uma vez por detector e por variante do CLIP:

```bash
python scripts/build_clip_table.py --detector dior --clip cru          # e, i, k, l, n
python scripts/build_clip_table.py --detector coco --clip cru          # b
python scripts/build_clip_table.py --detector dior --clip finetunado   # g
```

Precisa de `models/clip_encoder/` (cru) ou `models/clip_specialized/` (finetunado) e grava em `data/clip_tables/`.

## Fine-tunings (pré-requisito de algumas configurações)

Nenhum é necessário para as configurações `a` e `b`.

### Detector (DIOR) — configurações e, i, n

Precisa do DIOR em `data/raw/DIOR/` (`downloaders/download_dior.py`).

```bash
python scripts/finetune_detector.py --amp                      # treina no train, escolhe pelo mAP@0,5 no val
python scripts/eval_detector.py --detector dior --dior         # mAP@0,5 no DIOR-test, por classe e por tamanho
python scripts/eval_detector.py --detector dior --mlrsnet      # detecções no MLRSNet, por min_size e conf
python scripts/eval_detector.py --detector coco --mlrsnet      # o mesmo com o COCO cru, para comparar
```

- Saída em `saved_models/dior/`: `best.pth` (o que a geração carrega), `last.pth`, `classes.json`, `manifest.json`.
- Principais parâmetros do treino: `--epochs` (12), `--batch_size` (4), `--lr` (0,005), `--amp`, `--seed` (42), `--overwrite`. `--max_imagens N` faz uma execução de teste.
- `eval_detector.py --mlrsnet` usa imagens de validação do `split.json` (`--split`, `--max_por_classe`, padrão 50). A concordância de presença com as tags só é calculada se existir `data/tabelas/tabela_1_5.csv` (colunas `tag_MLRSNet`, `equivalente_COCO`, `equivalente_DIOR`).

### CLIP — configuração g (só no treino)

Precisa de `models/clip_encoder/` e do dataset com `labels/`.

```bash
python scripts/eval_clip.py --clip cru                 # antes
python scripts/finetune_clip.py                        # treina a torre de texto; escolhe na validação
python scripts/eval_clip.py --clip finetunado          # depois
python scripts/build_clip_table.py --detector dior --clip finetunado
```

- Saída em `models/clip_specialized/`, com `manifest.json` (métricas antes e depois). Se nenhuma época superar o CLIP cru na validação, nada é salvo.
- Principais parâmetros: `--epochs` (8), `--batch_size` (256), `--lr` (1e-5), `--seed` (42), `--overwrite`. `--max_por_classe N` faz uma execução de teste.

### U²-Net — configurações n e g

Ainda não há script (ver `To_do.md`, item 2.2).

## Etapa 2 – Treinar, testar e analisar

### 2.1 O que precisa existir antes

| O que | Onde | Necessário para |
| --- | --- | --- |
| Grafos da configuração (ou da configuração de onde ela reaproveita) | `data/processed/...` (Etapa 1) | Tudo |
| Rótulos de objeto do MLRSNet | `data/raw/MLRSNet/labels/{classe}.csv` | Tudo (alvo da cabeça de objetos) |
| Tabela do CLIP do detector e da variante | `data/clip_tables/` (`scripts/build_clip_table.py`, item 1.7) | Configurações com CLIP cru ou finetunado (b, e, g, i, l, n) |
| Tipos de classe e mapeamento de tags | `data/tabelas/tabela_1_4.csv`, `data/tabelas/tabela_1_5.csv` | Opcional: sem elas, as colunas por tipo de cena e de cobertura saem vazias |

O treino confere o `manifest.json` da pasta de grafos contra a configuração e o `split.json` atual, e para se divergirem ou se faltar o grafo de alguma imagem.

### 2.2 Treino e teste de uma execução

```
python scripts/train.py --config_id <id> --seed <n> [--subset N] [--target_nodes N] [--lambda_obj x] [--modelo brm|gcn] [--overwrite]
python scripts/test.py  (os mesmos argumentos)
```

| Parâmetro | Obrigatório | Padrão | O que faz |
| --- | --- | --- | --- |
| `--config_id` | **Sim** | — | Configuração do `configs.yaml`. Aqui valem **todas**, inclusive as que reaproveitam grafos (h, j, k, l, g) |
| `--seed` | **Sim** | — | Semente de inicialização e de embaralhamento. Não muda a divisão dos dados |
| `--subset N` | Não | dataset completo | 500 = piloto |
| `--target_nodes N` | Não | 50 | Escolhe a pasta de grafos `N_{N}` |
| `--lambda_obj x` | Não | 1,0 | Peso da perda de objetos; `0` treina só a cena |
| `--modelo` | Não | `brm` | `gcn` roda a segunda arquitetura e grava em `runs_gcn/` |
| `--overwrite` | Não | desligado | Apaga a execução existente e a refaz |

- O melhor modelo é o de maior acurácia de **cena** na validação. O teste é usado uma vez, pelo `test.py`.
- Cada execução tem a sua pasta: `runs/{subset_500|full}/N_{target_nodes}/{config_id}/lam{λ}/seed{semente}/`, com `train/` (`best.pth`, `train_log.csv`, `args.json`, cópias do `configs.yaml` e do `hparams.py`) e `test/` (`metrics.json`, `per_class.csv`, `per_object.csv`, `preds.csv`, `confusion.npy`).
- **Rodar de novo o mesmo comando não refaz nada** se a execução já terminou (arquivo `DONE`). Uma execução que caiu no meio recomeça do zero; o que falhou vai para `failed/`, com o traceback, e para `runs/falhas.csv`.
- O `test.py` só roda depois do treino e recusa a execução se o split ou a pasta de grafos mudaram desde o treino.
- Os hiperparâmetros (taxa de aprendizado, lote, paciências, dropout...) ficam em `src/hparams.py`, não na linha de comando.

### 2.3 Ajuste de hiperparâmetros (antes da bateria)

Só na validação, com a configuração b, e depois congelado em `src/hparams.py` para todas as configurações:

```bash
python scripts/train.py --config_id b --seed 1 --subset 500 --ajuste drop02 --hp DROPOUT=0.2
python scripts/train.py --config_id b --seed 1 --subset 500 --ajuste lr5e4 --hp LR=0.0005 WEIGHT_DECAY=0.0001
```

As execuções de ajuste ficam em `runs/ajuste_{etiqueta}/` e não entram na análise. Compare pelo `acc_val_melhor` do `args.json` (ou pelo `train_log.csv`), sem rodar o `test.py`.

Controle de vazamento (a acurácia de teste deve cair para perto de 1/46, ~2%):

```bash
python scripts/train.py --config_id a --seed 1 --subset 500 --ajuste vazamento --embaralhar_rotulos
python scripts/test.py  --config_id a --seed 1 --subset 500 --ajuste vazamento
```

### 2.4 Bateria de configurações

Três shells, um para cada fase. Todos leem as mesmas variáveis (`shell/comum.sh`):

```bash
bash shell/generate.sh     # gera os grafos de a, b, e, i, n, valida cada pasta e gera as tabelas do CLIP
bash shell/train.sh        # treina a, j, b, e, h, i, k, l, n, g nas sementes 1, 16, 58 e 123
bash shell/test.sh         # testa tudo, junta os resultados e roda a análise
```

| Variável | Padrão | O que muda |
| --- | --- | --- |
| `SUBSET` | `500` | Imagens por classe. `SUBSET=""` é o dataset completo |
| `TARGET_NODES` | `50` | Superpixels do DISF (pasta `N_{N}`) |
| `SEEDS` | `1 16 58 123` | Sementes de cada configuração |
| `CONFIGS` | todas | Restringe as configurações, por exemplo `CONFIGS="a j b"` |
| `EXTRA` | vazio | Argumentos a mais para `train.py` e `test.py`: `--modelo gcn`, `--lambda_obj 0` |
| `ANALISE` | vazio | Argumentos a mais para o `analyze.py` do fim do `test.sh` |

```bash
CONFIGS="a b" bash shell/generate.sh                      # só o que não depende de fine-tuning
CONFIGS="a j b" bash shell/train.sh && CONFIGS="a j b" bash shell/test.sh
EXTRA="--modelo gcn" ANALISE="--modelo gcn" CONFIGS="a e" bash shell/train.sh      # depois o test.sh com as mesmas variáveis
TARGET_NODES=250 CONFIGS="a e" bash shell/generate.sh     # varredura de target_nodes
SUBSET="" CONFIGS="a b g" bash shell/train.sh             # execução final
```

- **Ordem:** `generate.sh` só depois da inspeção visual e de fixar os parâmetros do E-RAG; `train.sh` só depois de ajustar e congelar os hiperparâmetros (item 2.3).
- **O que ainda não tem pré-requisito é pulado sem travar a fila.** Uma configuração sem pesos (DIOR, U²-Net finetunado), sem grafos ou sem tabela do CLIP para em segundos e fica registrada em `falhas.txt`; as demais seguem. Hoje, sem nenhum fine-tuning, rodam a, j e b.
- **Depois de qualquer queda, basta rodar o mesmo comando:** o que terminou é pulado. Rode sob `tmux` ou `nohup`.
- O laço externo do treino é a semente: se o tempo acabar, todas as configurações ficam completas nas primeiras sementes.

### 2.5 Resultados e análise

```bash
python scripts/collect_results.py                     # reconstrói resultados/ a partir das execuções concluídas
python scripts/analyze.py --subset 500                # comparações confirmatórias: b-a, e-b, g-e, i-b
python scripts/analyze.py --subset 500 --comparacoes e:a h:e i:e k:e l:e
python scripts/analyze.py --subset 500 --modelo gcn --comparacoes e:a
python scripts/analyze.py --subset 500 --lambda_obj 0 --comparacoes e:a
python scripts/analyze.py --subset 500 --varredura e  # H1 e H2, entre target_nodes 50 e 250
```

- `collect_results.py` grava `resultados/results.csv` (uma linha por execução), `per_class.csv`, `per_object.csv`, `preds/` e `train_logs/`. Só entram execuções com teste concluído.
- `analyze.py` grava em `resultados/analise_{modelo}_{subset}_N{n}_lam{λ}/`: `resumo.csv` e `resumo.tex` (média e desvio entre as sementes), `comparacoes.csv` (diferença pareada por imagem com IC 95% por bootstrap, valor-p com correção de Holm, sinal e McNemar por semente; no total e por fatia), `por_classe.csv` e as figuras.
- A comparação é pareada por imagem e usa a média das sementes comuns às duas configurações. O `analyze.py` para se as duas não tiverem as mesmas imagens de teste.

### 2.6 Testes automáticos

```bash
python tests/test_model.py             # 8 testes de aceite do modelo (BRM e GCN), grafos sintéticos
python tests/test_train_pipeline.py    # treino, teste, coleta e análise de ponta a ponta, dados sintéticos (alguns minutos)
```
