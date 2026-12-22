# Plano de mudanças no treino e no teste (train\_brm.py + test\_brm.py)

Sep 28, 2026 · @joazito

## Veredito

O treino e o teste atuais funcionam bem para **um** experimento, mas não para a matriz de ablação (várias configurações × várias sementes × 2 modelos, em duas escalas (piloto e final)). Quatro problemas podem invalidar as comparações: os rótulos de objetos são zeros, a divisão treino/validação/teste muda com a semente e com a ordem dos arquivos, os checkpoints de configurações diferentes se sobrescrevem, e não há proteção contra queda no meio de uma execução.

### O que está correto

- **Fluxo.** Treino com validação a cada época, checkpoint do melhor modelo, early stopping e teste feito **depois**, carregando o melhor checkpoint. É o desenho certo.
- **Modos.** `model.train()` no treino, `model.eval()` + `torch.no_grad()` na validação e no teste; `shuffle=True` só no treino.
- **Perdas.** `CrossEntropyLoss` para a cena (alvo `long`, forma `[B]`) e `BCEWithLogitsLoss` para os objetos. Limiar em `logits > 0` equivale a probabilidade 0,5, o que está correto.
- **Métricas de cena.** Acurácia, acurácia balanceada e Kappa são boas escolhas para 46 classes.
- **Sanitização de `y`.** `y.view(1)` gera um vetor `[B]` no lote, como a perda espera.
- **Divisão 70/15/15** e a reconstrução do mesmo split no teste funcionam hoje (mesma semente, mesma pasta, mesma ordem de arquivos), mas por coincidência, não por construção (ver P2).
- **Otimizador.** Adam com `ReduceLROnPlateau` em modo `max` sobre a métrica de validação está coerente.

### O que precisa mudar (resumo)

1. Rótulos de objetos reais (`y_obj`) e métricas de objetos de verdade.
2. Um único `split.json` fixo, compartilhado por todas as configurações e sementes.
3. Pastas de saída por execução (configuração + modelo + semente), com o manifesto de dados registrado.
4. Trabalho atômico: uma execução só existe se terminou; tudo o que está no meio é descartado.
5. Uma linha de comando única para qualquer configuração da ablação.
6. Resultados por execução, por classe e por imagem em CSV.

Os seus itens 1 a 7 estão cobertos na seção "O que implementar".

## Estado da implementação (outubro de 2026)

Tudo o que está em "O que implementar" foi codificado: `src/hparams.py`, `src/utils/graph_dataset.py`, `src/utils/treino.py`, `src/utils/metrics.py`, `src/utils/runs.py`, `scripts/train.py`, `scripts/test.py`, `scripts/collect_results.py`, `scripts/analyze.py` e `shell/generate.sh`, `shell/train.sh` e `shell/test.sh`. O uso está no `Instructions.md`, Etapa 2. Diferenças em relação ao texto abaixo:

- **Divisão:** o `split.json` em uso é 60/20/20 (não 70/15/15), então o piloto tem 13.800 / 4.600 / 4.600 imagens e os erros padrão citados mudam um pouco.
- **Caminho da execução:** `runs/{subset}/N_{target_nodes}/{config_id}/lam{λ}/seed{semente}/`. O nível `N_{target_nodes}` foi acrescentado para a varredura de 150 e 250 não colidir com as execuções de 50.
- **GCN:** não há `train_gcn.py`. É o mesmo `train.py`/`test.py` com `--modelo gcn`, gravando em `runs_gcn/`.
- **CLIP por lote:** o vetor do CLIP não é guardado em cada grafo do cache; é montado a cada lote, no dispositivo, a partir de `obj_class` (item 3.7.7).
- **Modo de ajuste:** `--ajuste ETIQUETA --hp CHAVE=valor`, em `runs/ajuste_{etiqueta}/`; o controle de vazamento é `--embaralhar_rotulos`, só nesse modo.
- **Cobertura:** o `preds.csv` traz `coberta_coco` e `coberta_dior`, e as fatias por cobertura são calculadas no `analyze.py` para qualquer par de configurações.
- **Ainda não feito:** limiar de objetos por rótulo ajustado na validação (opcional do item 3.3), fatia por faixa de número de nós, tabela de custo com o tempo de geração e a matriz de confusão agregada em figura.

## Problemas encontrados

Os quatro primeiros afetam a validade dos resultados.

### P1 (alta). Os rótulos de objetos são zeros

- `y_objects=torch.zeros((1, 60))` está fixo no `Dataset`, no treino e no teste. Portanto a cabeça de objetos aprende a prever "nenhum objeto" e as métricas de objeto do teste (F1, exact match) são vazias.
- O efeito não é neutro: a perda BCE com peso 1,0 empurra a cabeça, e por ela o tronco compartilhado, para "tudo negativo". Os resultados atuais (63,33%, 62,58%, 63,70%) foram obtidos com essa perda artificial.
- Como a métrica de objetos é 0, `combined_score = (acc + 0) / 2`, então hoje a seleção do melhor modelo equivale a escolher pela acurácia de cena. Isso muda assim que os rótulos reais entrarem (ver P5).
- Correção: ler o `.csv` do MLRSNet e montar `y_obj` `[1, 60]` pelo nome da imagem (contrato de dados do documento do modelo).

### P2 (alta). A divisão treino/validação/teste não é confiável

- `glob(...)` não é ordenado e `random_split` usa a semente do processo. Logo, **cada semente gera uma divisão diferente**, e o desvio entre sementes mistura variação de inicialização com variação da amostra de teste.
- RAG e E-RAG estão em pastas diferentes. Se a ordem de listagem ou o número de arquivos diferir (falhas na Fase 2, por exemplo), a mesma semente produz **conjuntos de teste diferentes**. Aí o teste pareado (McNemar) fica inválido e a comparação, injusta.
- O `test_brm.py` recalcula a divisão em vez de ler a que foi usada no treino. Se a pasta mudar entre o treino e o teste, o teste pode incluir imagens de treino, sem nenhum aviso.
- A divisão não é estratificada por classe.
- Correção: um `split.json` fixo (item 1.2 do documento do pipeline), com nomes de imagens, lido por treino e teste. Gravar no checkpoint os nomes usados e verificar que treino, validação e teste não se sobrepõem.

### P3 (alta). As saídas de configurações diferentes colidem

- O checkpoint se chama `{RAG|E-RAG}_{pasta}_seed{seed}.pth`. As configurações b, c, e, g, h, i… são todas "E-RAG" na mesma pasta base, então **cada uma sobrescreve a anterior**.
- O caminho `/Disco01/joaomp/TCC/data/processed/...` está fixo no código, e o tipo de grafo só distingue RAG de E-RAG (`--use_enrichment`).
- Correção: identificar a execução por `config_id + modelo + semente`, e ler o caminho dos dados de um arquivo de configuração.

### P4 (alta). Sem proteção contra queda

- O checkpoint é gravado direto no destino final. Uma queda durante a gravação deixa um arquivo corrompido, e nada indica que a execução ficou incompleta.
- Correção: pasta temporária por execução, gravação atômica e marcador de conclusão (ver item 3.6).

### Problemas menores

| # | Gravidade | Onde | Problema | Correção |
| --- | --- | --- | --- | --- |
| P5 | Média | `train_brm.py` | O melhor modelo é escolhido por `(acc + F1 de objetos)/2`. Com objetos reais, a seleção passa a depender de uma métrica secundária | Selecionar pela acurácia de cena na validação (ou a perda de cena), igual em todas as configurações |
| P6 | Média | Agendador e early stopping | `ReduceLROnPlateau(patience=10)` e parada com paciência 15: o LR cai após 10 épocas ruins e só restam 5 para aproveitar | Paciência de parada \~20–30, ou 2 a 3 vezes a do agendador. Decidir na validação e congelar |
| P7 | Média | Desempenho | Cada época relê os `.pt` do disco (inclusive o `mask` de 128 KB) e `edge_index` faz o trajeto GPU → CPU → GPU (`.type(torch.LongTensor).to(device)`) | Ver item 3.7 |
| P8 | Média | `Dataset` | Se `edge_attr` é `None`, o código o substitui por 1 sem avisar, escondendo o problema P3 do documento do modelo | Falhar com erro; o gerador deve sempre salvar `[E, 1]` |
| P9 | Média | Sementes | Só `torch.cuda.manual_seed` e `torch.manual_seed`/`np.random.seed`. Falta `random.seed`, `cuda.manual_seed_all` e um `Generator` para o `DataLoader` | Uma função `set_seed` única; o `scatter` do GatedGCN continua não determinístico, então registre as sementes e apresente médias |
| P10 | Média | Entrada do modelo | A dimensão vem de `full_dataset[0]` (uma só imagem) | Ler do manifesto/config, junto com as flags `use_clip` e `use_is_object` |
| P11 | Baixa | `test_brm.py` | `plot_scene_confusion_matrix` usa `plt` e `sns`, cujos imports estão comentados: quebraria se chamada | Reativar os imports ou salvar a matriz em CSV/`.npy` e desenhar em outro script |
| P12 | Baixa | Métricas de treino | A acurácia de treino é medida com o modelo em `train()` (BatchNorm em modo de treino), então não é comparável à de validação | Rotular como "treino (modo treino)" e, se quiser a comparação limpa, avaliar o treino em `eval()` a cada N épocas |

## O que implementar

Os números entre parênteses são os seus itens.

### 3.1 Uma linha de comando para qualquer ablação (item 3)

Cada configuração da matriz do documento do pipeline é uma entrada do `configs.yaml`, o mesmo arquivo usado na geração dos grafos. O treino lê dele `graphs_from` (de onde vêm os grafos) e `clip` (qual tabela do CLIP montar no `Dataset`):

```yaml
b:
  descricao: E-RAG com COCO cru, U2-Net cru, CLIP cru
  clip: cru            # cru | finetunado | aleatorio | embaralhado | zeros | nenhum
  use_is_object: true
h:
  descricao: E-RAG com DIOR finetunado, U2-Net cru, sem CLIP
  graphs_from: e       # usa os grafos gerados para a configuração e
  clip: nenhum
  use_is_object: true
```

Execução: `python train.py --config_id b --seed 1 --subset 500` e `python test.py --config_id b --seed 1 --subset 500`. O teste usa os mesmos argumentos e localiza a execução de treino pelo mesmo caminho. Sem `--subset`, é a execução final (dataset completo). Os antigos `--fase` e `--model` deixam de existir: a fase é derivada do `--subset`, e este pipeline usa sempre o BRM.

| Argumento | Função |
| --- | --- |
| `--config_id` | **Obrigatório.** Chave do `configs.yaml`. Se faltar ou não existir, para com uma mensagem pedindo para especificar e lista os IDs disponíveis |
| `--seed` | **Obrigatório.** Semente de inicialização e de embaralhamento. **Não** altera a divisão dos dados |
| `--lambda_obj` | Opcional. Peso da perda de objetos; o padrão vem do `hparams.py` (por exemplo 1,0). `0` desliga a cabeça de objetos (só cena) |
| `--subset N` | Opcional. Usa só as imagens do subconjunto de N por classe do `split.json` (500 = piloto, 110 = extra); cada imagem mantém o seu conjunto (treino, validação, teste). Sem ele, usa o dataset completo (execução final) |
| `--target_nodes N` | Opcional (padrão 50). Escolhe a pasta de grafos `processed/{config}/N_{N}`, onde `{config}` é o `graphs_from` da configuração ou o próprio `config_id`. Exceção: a configuração a (e as que têm `graphs_from: a`) lê a pasta global do RAG base, `processed/RAG/N_{N}` |
| `--overwrite` | Opcional. Apaga a execução existente e a refaz |

Os hiperparâmetros congelados (taxa de aprendizado, weight decay, dropout e pacientes, além do valor padrão do λ) e os caminhos fixos (dataset, `processed` e `RUNS_DIR`) ficam em um arquivo de constantes, `hparams.py`, importado por treino e teste. Só um modo de ajuste, com uma etiqueta própria, pode sobrescrevê-los.

`RUNS_DIR` é a pasta onde ficam **todas as saídas de cada execução**: os pesos (`best.pth`), o log por época, as métricas, as predições e as matrizes (itens 3.5 e 3.6), não só os `.pth`. Por isso não precisa ser um argumento: é uma constante.

Como o λ pode mudar entre execuções, ele entra no caminho da execução (`lam{λ}`) e no manifesto. Assim, o estudo com `--lambda_obj 0` não sobrescreve as execuções com λ = 1 nem é pulado por um `DONE` de outra execução.

Ao iniciar, o script lê o `manifest.json` da pasta de grafos (documento do pipeline, item 2.1), confere com o esperado pela configuração e **aborta** se divergirem. O hash do manifesto e o do `split.json` vão para todos os arquivos de saída.

**Pipeline da GCN.** É separado e simplificado (`train_gcn.py`), sem esta interface completa. Reaproveita o `Dataset`, o `split.json`, o `configs.yaml`, as métricas e o formato de saída, e grava em `runs_gcn/`. O `collect_results.py` junta `runs/` e `runs_gcn/` (coluna `modelo`). Os detalhes ficam para quando você enviar o código da GCN.

### 3.2 Acurácia por classe (item 1)

- No teste, montar a matriz de confusão 46×46 e derivar, por classe: **acurácia por classe** (recall = acertos / suporte), precisão, F1 e suporte.
- Salvar `confusion.npy` e um `per_class.csv` em formato longo: `config_id, modelo, semente, classe_idx, classe_nome, tipo_da_classe, suporte, recall, precisao, f1`. O `tipo_da_classe` (landscape, objeto-central, mista) vem da tabela da Etapa 1.4 do documento do pipeline.
- Nomes das classes: gravar `class_names.json` uma vez (ordem alfabética das pastas, a mesma do gerador) e ler dele, nunca reconstruir.
- Agregar depois: média e desvio entre as sementes por classe, a diferença E-RAG menos RAG por classe, e as mesmas médias por **tipo de classe**.
- **Cuidado com a amostra.** No piloto (500 por classe) são 3.450 imagens de teste, 75 por classe: erro padrão de \~0,8 ponto na acurácia geral e de \~5 pontos em uma classe isolada. No teste final (dataset completo) são \~16,4 mil imagens, \~356 por classe: \~0,4 ponto no geral e \~2,4 pontos por classe. Compare classes agrupadas por tipo e trate a tabela por classe do piloto como exploratória; a do teste final tem valor analítico.

### 3.3 Métricas e perda de objetos (item 2)

- Alvo real `y_obj` `[B, 60]` lido do `.csv` do MLRSNet (contrato de dados do documento do modelo).
- Perda: `BCEWithLogitsLoss` com `pos_weight` por rótulo calculado **só no treino** (negativos ÷ positivos, com teto, por exemplo 10). O peso λ vem de `--lambda_obj`.
- **Dois índices de objetos no teste, como na cena:** **mAP macro** (independe de limiar; é o principal) e **F1 macro em 0,5**. Não use acurácia simples: com 60 rótulos e de 1 a 13 positivos por imagem, prever "nenhum objeto" já acerta mais de 90% das posições. AP e F1 por rótulo ficam no `per_object.csv`, com suporte. Exact match, perda de Hamming e F1 micro podem ser calculados, mas ficam fora do `results.csv`. Ignorar no macro os rótulos sem positivos no teste.
- Opcional: limiar por rótulo ajustado na validação e aplicado no teste, reportado ao lado do 0,5.
- Com λ = 0 a cabeça de objetos não é treinada. Nesse caso, registrar as métricas de objetos como vazias em vez de reportar um número sem sentido.
- Na validação, logar o mAP de objetos a cada época, mas **não** usar para escolher o melhor modelo (P5).
- Decisão sobre λ: rodar a matriz principal com o valor definido no modelo (por exemplo λ = 1) e repetir com λ = 0 pelo menos para a (RAG) e a melhor configuração do E-RAG, como já descrito no documento do modelo.

### 3.4 Log durante o treino (item 4)

- No início, imprimir e gravar: `config_id`, modelo, semente, **número de parâmetros** (total e por módulo, para ver o custo do ramo do CLIP), λ, hiperparâmetros, hash do split e do manifesto, dispositivo.
- Uma linha por época, no terminal e em `train_log.csv`: `época, tempo, lr, perda_treino (cena/objetos), acurácia_treino, perda_val, acurácia_val, diferença treino−val, mAP_objetos_val, melhor até agora, épocas sem melhora`.
- Aviso automático quando a diferença treino−val passar de \~0,2 (sinal de sobreajuste, ver o documento do modelo).
- Rotular a acurácia de treino como medida em modo de treino (P12).
- No final, imprimir um resumo: melhor época, melhor acurácia de validação, tempo total.

### 3.5 Resultados em CSV (item 5)

Três níveis de arquivo, todos com a identificação da execução:

| Arquivo | Granularidade | Para que serve |
| --- | --- | --- |
| `results.csv` | Uma linha por execução de teste | Tabela principal do TCC |
| `per_class.csv` e `per_object.csv` | Uma linha por execução × classe (ou rótulo) | Análise por classe e por tipo de classe |
| `preds/{run_id}.csv` | Uma linha por imagem de teste | Teste pareado (McNemar), fatiamento e análise de erros |

**Colunas do `results.csv`:**

- **Identificação:** `run_id`, `config_id`, `subset` (500, 110 ou completo), `fase` (derivada: piloto, extra ou final), `descricao`, `modelo`, `semente`, `lambda_obj`, `data_dir`, `hash_split`, `hash_manifesto`, `commit_git`, `data_hora`.
- **Tamanho e custo:** `n_params`, `n_treino`, `n_val`, `n_teste`, `melhor_epoca`, `epocas_rodadas`, `tempo_treino_s`.
- **Cena:** `acc_val_melhor`, `acc_teste`, `acc_balanceada`, `kappa`, `f1_macro_cena`, `top3_acc`, `perda_teste`.
- **Por tipo de classe (Etapa 1.4):** `acc_landscape`, `acc_objeto_central`, `acc_mista`.
- **Por conteúdo do grafo:** `acc_com_nos_objeto` e `acc_sem_nos_objeto` (imagens com pelo menos um nó-objeto e sem nenhum), `n_nos_medio`. Vêm do CSV de estatísticas do gerador, casado pelo nome da imagem. Respondem diretamente se o ganho está onde o E-RAG realmente cria objetos. Acrescente `acc_coberta` e `acc_nao_coberta`: imagens com pelo menos uma tag de objeto que o detector consegue nomear (marcação do item 1.5 do documento do pipeline) contra as demais. Nas não cobertas o esperado é ficar igual ao RAG; se piorar, o E-RAG está prejudicando.
- **Objetos:** `obj_mAP` e `obj_f1_macro` (os dois índices de objetos), mais a fatia `obj_mAP_coberto` e `obj_mAP_nao_coberto` (rótulos que o detector consegue nomear contra os demais). Todos vazios quando λ = 0.

O `preds/{run_id}.csv` traz: nome da imagem, classe verdadeira, classe predita, probabilidade máxima, top-3, `n_nos`, `n_nos_objeto`. Guarde as predições: com elas dá para refazer qualquer análise sem retreinar.

O `results.csv` **não é escrito pelos jobs**. Ele é reconstruído por um `collect_results.py` a partir das pastas concluídas (item 3.6). Assim ele nunca fica pela metade, e execuções paralelas não disputam o mesmo arquivo.

### 3.6 Trabalho atômico e retomável (item 6)

Unidade de trabalho: um **job** = treino ou teste de `(config_id, modelo, semente)`. Cada job tem sua pasta:

```
runs/{subset}/{config_id}/lam{lambda}/seed{semente}/   # {subset}: subset_500, subset_110 ou full
  train/  best.pth  train_log.csv  args.json  DONE
  test/   metrics.json  per_class.csv  per_object.csv  preds.csv  confusion.npy  DONE
```

Regras:

1. O job escreve tudo em uma pasta temporária (`train.tmp-<pid>/`). Ao terminar, grava o arquivo `DONE` como **última** escrita e renomeia a pasta temporária para `train/` com `os.replace`. A renomeação de pasta no mesmo disco é atômica: ou a pasta final existe completa, ou não existe.
2. Ao iniciar, se `train/DONE` existe, o job termina com "já concluído" e código 0.
3. Se sobrou uma pasta `.tmp-*` de uma queda anterior, ela é **apagada e o job recomeça do zero**. Isso é o que você pediu: o que estava no meio é descartado, o que já concluiu permanece. Não há retomada no meio do treino.
4. O teste só roda se `train/DONE` existe e confere o hash do split e do manifesto gravados no treino. Se não conferir, aborta.
5. Se dois processos puderem pegar o mesmo job (execução em paralelo), usar `os.mkdir("lock")` como trava, que é atômica. Uma trava com PID morto é removida.
6. Exceção no job: mover o temporário para `failed/` com o traceback, registrar em `falhas.csv` e sair com código diferente de zero. Perda `NaN` também é falha explícita.
7. `collect_results.py` só lê pastas com `DONE`.

**Shell idempotente.** Sem `set -e` e sem estado no shell: depois de qualquer queda basta rodá-lo de novo, que pula tudo que já tem `DONE`. O laço externo é a **semente**, não a configuração, para que, se o tempo acabar, você tenha todas as configurações completas nas primeiras sementes (comparação pareada já utilizável).

```bash
SUBSET="--subset 500"   # piloto; deixar vazio para a execução final
for seed in 1 16 20; do   # final: acrescentar 58 123 3009 se sobrar tempo
  for cfg in a b e g h i j k l m n; do
    python train.py --config_id $cfg --seed $seed $SUBSET || echo "$SUBSET $cfg $seed train" >> falhas.txt
    python test.py  --config_id $cfg --seed $seed $SUBSET || echo "$SUBSET $cfg $seed test"  >> falhas.txt
  done
done
python collect_results.py
```

Rode sob `tmux` ou `nohup`. Se decidir rodar vários processos ao mesmo tempo (item 3.7), divida os jobs entre eles pela trava do item 5. Na prática, as configurações entram na ordem P1 a P4 da seção "Estratégia de escala", não todas de uma vez: filtre a lista `cfg` em cada etapa.

### 3.7 Otimizações (item 7)

Ordenadas pelo ganho esperado. **Meça antes:** registre no log o tempo de dados e o tempo de forward/backward de uma época, para saber se o gargalo é disco ou GPU.

1. **Cache do dataset.** Montar uma vez, por configuração, um arquivo `dataset_cache.pt` com a lista de grafos já sanitizados e **sem `mask`**, marcado com o hash do manifesto. Treino e teste carregam tudo em memória. Hoje cada época relê milhares de arquivos `.pt` (cada um com 128 KB de máscara).
2. **Vários jobs ao mesmo tempo na mesma GPU.** Os grafos são pequenos e não saturam a GPU. Rodar 2 a 4 processos costuma dar o maior ganho de tempo total, com a trava do item 3.6.
3. **`DataLoader` com dados em memória:** `num_workers=0` (ou `persistent_workers=True`) e `pin_memory=True`. Processos de leitura só valem a pena quando os dados vêm do disco.
4. **Sem viagem GPU → CPU → GPU:** remover `.type(torch.LongTensor).to(device)` em `edge_index`; já chega como `long` no dispositivo.
5. **Predições acumuladas na GPU** e um único `.cpu()` por época, em vez de `.cpu().numpy()` a cada lote.
6. **Acurácia de treino limpa (`eval()`) só a cada N épocas** (P12), não a toda época.
7. **Memória do CLIP.** Se o cache pesar, guardar `clip` só para os nós-objeto (`[n_obj, 512]` mais o índice) ou em `float16`.

Não recomendo ainda: precisão mista e `torch.compile` (ganho pequeno e risco com o `scatter` do GatedGCN), e aumentar o tamanho do lote (muda a dinâmica do treino; só se for decidido no ajuste de hiperparâmetros e for igual em todas as configurações).

## Sugestões adicionais (item 8)

### Protocolo estatístico

- **Um `analyze.py` separado** que lê `results.csv` e `preds/`: média e desvio das sementes por configuração, intervalo de confiança por bootstrap **sobre as imagens de teste** (pareado entre configurações) e McNemar por semente. Tudo isso só é válido porque o `split.json` é o mesmo em todas as execuções (P2).
- **Cuidado com Wilcoxon com poucas sementes:** com 3 sementes o menor valor-p bilateral possível é 0,25 e com 6 é \~0,031, então ele quase não tem poder. Use o bootstrap sobre imagens como critério principal e a consistência do sinal entre as sementes como apoio.
- **Múltiplas comparações.** Com 11 configurações, aplique correção (Holm) ou declare de antemão quais comparações são as confirmatórias: b contra a, e contra b, g contra e, i contra b.
- Escrever no documento, antes de olhar os resultados, o que conta como "ganho" (por exemplo, IC da diferença acima de zero).

### Protocolo de dados

- **Sementes variam só a inicialização e o embaralhamento**; a divisão é fixa. Se quiser robustez à amostra, faça um estudo separado com validação cruzada estratificada, sem trocar o protocolo principal.
- **O teste é usado uma vez por checkpoint.** Hiperparâmetros e limiares só na validação, com a configuração b, e depois congelados (documento do modelo, item 3.7).
- **Imagens de teste vistas na inspeção visual ficam fora das métricas** (desde 5 de novembro de 2026). 20 imagens da inspeção eram do teste (`data/tabelas/imagens_vistas_no_teste.csv`). O `scripts/test.py` tira essas imagens de todas as métricas e do `preds.csv`, e grava a acurácia com elas à parte (`acc_teste_com_excluidas`, `n_excluidas_inspecao`).
- **Antes do piloto:** rodar uma semente em a e b para achar bugs de configuração e de CSV sem gastar dias. A decisão de escala está na seção "Estratégia de escala".

### Controles de sanidade

- **Teste de vazamento:** treinar com rótulos de cena embaralhados. A acurácia deve cair perto de 1/46 (\~2%); se ficar bem acima, há vazamento entre treino e teste ou nos dados.
- **Referências triviais:** classe mais frequente e chute aleatório, registrados no `results.csv`.
- **Interseção de divisões:** um teste automático que falha se qualquer imagem estiver em mais de um conjunto (treino, validação, teste).

### Estabilidade do treino

- `clip_grad_norm_` (por exemplo 1 a 5) como hiperparâmetro congelado, e falha explícita com perda `NaN` ou infinita.
- O `scatter` do GatedGCN não é determinístico, então duas execuções com a mesma semente podem diferir um pouco. Não tente forçar determinismo total; registre as sementes e apresente médias.

### Custo-benefício (importante para a defesa)

- Registrar o **tempo de geração por imagem** de cada configuração (detector, U²-Net, CLIP) e o tempo de inferência do modelo. O TCC testa se a complexidade do E-RAG "vale a pena"; ganho de acurácia sem o custo ao lado conta só metade da história. O CSV de estatísticas do gerador (item 2.12 do documento do pipeline) já pode trazer os tempos.

### Reprodutibilidade e apresentação

- Cada execução grava `args.json`, cópia do `configs.yaml` e do `hparams.py`, versões de `torch`, `torch_geometric`, `torch_scatter`, `transformers`, o hash do commit e o hash do manifesto. Marque o commit com uma tag antes de iniciar a matriz e não altere o código durante ela.
- Scripts que geram **tudo** a partir dos CSV: tabelas em LaTeX, barras da diferença E-RAG menos RAG por classe e por tipo de classe, matriz de confusão agregada e curvas de treino (a partir de `train_log.csv`). Nenhum número copiado à mão.

### Custo total previsto

**Piloto** (500 por classe, 3 sementes): 48 treinos sobre 16.100 grafos, sendo 24 do BRM em a, b, e, h, i, j, k e l, 6 da GCN, 6 do estudo com λ = 0 e 12 da varredura de `target_nodes`, mais 6 quando n e g estiverem prontos. **Final** (dataset completo, 3 sementes): 15 treinos sobre \~76,4 mil grafos, sendo 9 do BRM em a, b e g e 6 da GCN em a e g; 30 com seis sementes. O cache do dataset e o paralelismo do item 3.7 valem o esforço, sobretudo na fase final. Se decidir dispensar a linha j (equivalente à a com o ramo do CLIP separado), o piloto perde 3 treinos.

## Estratégia de escala: fase piloto e testes finais

A geração completa (\~109 mil imagens por conjunto de grafos) é cara. A ideia é gastar esse custo **só se** um piloto menor mostrar que o E-RAG vale o esforço. O plano tem duas fases e um extra opcional.

| Fase | Imagens por classe | Total | Treino / validação / teste | Erro padrão da acurácia geral\* |
| --- | --- | --- | --- | --- |
| Piloto | 500 | 23.000 | 16.100 / 3.450 / 3.450 | \~0,8 ponto |
| Final | todas (\~2.373 em média) | 109.161 | \~76,4 mil / \~16,4 mil / \~16,4 mil | \~0,4 ponto |
| Extra opcional (só no fim) | 110 | 5.060 | 3.542 / 736 / 782 | \~1,7 ponto |

\* Para acurácia perto de 65%. O erro padrão de uma **diferença pareada** entre duas configurações costuma ser menor, e o bootstrap pareado do `analyze.py` o calcula direto.

A curva de dados (110, 500, completo) **não** será feita como estudo próprio: não há tempo. O piloto de 500 e o teste final já formam dois pontos; o de 110 entra só se sobrar tempo (última subseção).

### Amostragem aninhada (importante)

- O `split.json` é **um só**, feito sobre o dataset completo, estratificado por classe (70/15/15).
- O piloto **não** é uma nova divisão. Ele é uma subamostra com semente fixa, que **mantém o conjunto de cada imagem**: por classe, 350 de treino, 75 de validação e 75 de teste. O subconjunto de 110 é aninhado dentro do de 500 (77 / 16 / 17 por classe).
- Consequências: nenhuma imagem do treino do piloto aparece no teste final, então as decisões tomadas com o piloto não contaminam o teste final; os grafos gerados no piloto são reaproveitados na geração completa (o gerador pula o que já existe); e os pontos da curva são comparáveis.
- Isso substitui o `glob(...)[:110]` antigo. Os resultados de 110 imagens obtidos antes (63,33%, 62,58%, 63,70%) vieram do código com os problemas descritos nos três documentos e não entram nesta análise.
- **Não mude `conf` nem as regras do U²-Net depois do piloto**, e fixe o `target_nodes` escolhido pela varredura (subseção "Varredura de `target_nodes`") antes de gerar a escala completa: os grafos do piloto seriam reaproveitados com parâmetros diferentes dos novos.

### Fase piloto: o que fazer

**Pré-condições:** as Etapas 1 a 3 do documento do pipeline concluídas para cada conjunto de grafos, o modelo e o treino corrigidos e os testes de aceite aprovados.

1. **Escrever a regra de decisão** (subseção seguinte) antes de gerar qualquer resultado.
2. **Gerar os grafos do piloto** (23 mil imagens, com `--subset 500`) para cada conjunto necessário (ver "Conjuntos de grafos e custo"). Registrar o tempo de geração por imagem, o tamanho em disco por grafo e o tempo por época de treino. Esses três números decidem a viabilidade da fase final.
3. **Ajustar e congelar os hiperparâmetros** na validação do piloto, com a configuração b (dropout, weight decay, pacientes, `residual` do FFN, λ). A mesma lista congelada vale para todas as configurações e para a GCN.
4. **Sementes:** 3 por configuração (1, 16 e 20). Com 3.450 imagens de teste, o erro de amostragem domina; as sementes servem para medir a variação de inicialização, e três bastam para uma decisão de seguir ou parar. Não sobra espaço para as seis do plano original nesta fase.
5. **Ordem, com parada em cada etapa:**
   - **P1:** a, b e j (RAG, tudo cru e RAG com zeros). Conferir as estatísticas por imagem do E-RAG (item 2.12 do documento do pipeline) *antes* de ler a acurácia. Se quase nenhuma imagem objeto-central tiver nó-objeto, o E-RAG ≈ RAG e é preciso corrigir a geração, não interpretar a acurácia.
   - **P2:** depois do finetune do detector validado, e, h e i.
   - **P3:** só se P1 e P2 mostrarem sinal: k e l (controles do CLIP), a GCN em a e na melhor configuração, e λ = 0 em a e na melhor.
   - **P4:** n e g, quando os finetunes do U²-Net e do CLIP estiverem validados.
   - **P5:** varredura de `target_nodes` (150 e 250, além do 50 que já existe) com a e a melhor configuração, para testar H1 e H2 (subseção seguinte). Depois de P2, porque precisa da melhor configuração.
6. **Execuções previstas:** 24 treinos do BRM em a, b, e, h, i, j, k e l (8 configurações × 3 sementes), 6 da GCN, 6 do estudo com λ = 0, 12 da varredura de `target_nodes` (a e a melhor × 150 e 250 × 3 sementes) e mais 6 para n e g. Cada um sobre 16.100 grafos de treino, ou seja, \~1/5 do treino final.

### Varredura de `target_nodes`: hipóteses H1 e H2

Mais `target_nodes` significa superpixels **menores**. As hipóteses vêm do item 1.6 do documento do pipeline e são testadas no piloto.

| `target_nodes` | Superpixel (área) | Lado aproximado |
| --- | --- | --- |
| 50 | \~1.300 px | \~36 px |
| 150 | \~440 px | \~21 px |
| 250 | \~260 px | \~16 px |

- **H1 (granularidade ideal depende da escala do objeto).** Um único `target_nodes` não serve a objetos de tamanhos diferentes: 50 tende a ser melhor nas cenas de objeto grande (estádio, aeroporto), 250 nas de objeto pequeno (carros), e 150 fica no meio.
- **H2 (o ganho do E-RAG diminui quando `target_nodes` aumenta).** Com 50 nós os superpixels são grandes e o RAG não isola objetos, então o E-RAG ajuda mais; com 250 nós o próprio RAG já isola boa parte deles, e há menos para o E-RAG corrigir. É um efeito diferente do de H1; os dois podem ocorrer juntos.

**Desenho:**

- Valores: 50, 150 e 250. Os de 50 já existem (etapas P1 e P2); a varredura acrescenta 150 e 250.
- Configurações: **a** (RAG) e **a melhor do E-RAG** (escolhida em P2 pela acurácia de validação). Só no piloto.
- Sementes: 1, 16 e 20. Hiperparâmetros: os congelados no piloto com `target_nodes=50`; tratar como limitação, porque grafos maiores podem pedir outros valores.
- Grupos de escala: a coluna `Object scale` da tabela do item 1.4 (pequeno, médio, grande), com as cenas sem objeto como controle.

**Medidas e critérios de confirmação** (propostas; fixar por escrito antes de ver os resultados):

- **H1:** a diferença de acurácia entre `target_nodes` = 250 e 50 é **maior** no grupo de objeto pequeno do que no de objeto grande. Diferença das diferenças com IC 95% por bootstrap pareado acima de zero.
- **H2:** o ganho E-RAG menos RAG em `target_nodes` = 250 é **menor** do que em 50, no total e por grupo de escala. IC 95% da diferença abaixo de zero.
- Para as duas, olhar também o número de nós-objeto por imagem e por escala (estatísticas da geração): separa "o detector não achou" de "os superpixels ficaram grossos demais".

**Cuidados:**

- Um carro (\~50 px²) é menor que o superpixel de 250 nós (\~260 px²). Um resultado nulo no grupo pequeno não refuta H1 ou H2; pode indicar que a faixa testada ainda é grossa para esse objeto.
- O grupo "pequeno" mistura muitas cenas urbanas em que carros são a única tag discreta; o grupo "grande" tem menos cenas. Comparar os grupos como estimativas, com o erro padrão correspondente.
- Cada valor é um conjunto de grafos separado, e com 250 nós os grafos têm \~5× mais nós: geração e treino mais caros.
- A caixa mínima de 10 px do gerador pode excluir objetos pequenos; se for alterada, registrar como hiperparâmetro.

**Escolha do `target_nodes` final:** o de maior acurácia de **validação** geral na melhor configuração. Se a diferença entre dois valores cair dentro do intervalo de confiança, o menor (mais barato). Fixar antes de gerar a escala completa.

### Como interpretar o piloto: a regra de "vale a pena"

Escreva esta regra **antes** de ver qualquer acurácia. Os limiares abaixo são propostas; ajuste e fixe por escrito.

**Procedimento de leitura, nesta ordem:**

1. **Saúde do pipeline.** Estatísticas por imagem: fração de imagens objeto-central com pelo menos um nó-objeto, falhas de geração, histograma de rótulos detectados. Sem isso, a acurácia não é interpretável.
2. **Comparação principal.** A configuração de E-RAG com melhor acurácia de **validação** (nunca a de teste) contra a. Diferença pareada por imagem, com intervalo de confiança de 95% por bootstrap sobre as imagens de teste, usando a média das três sementes para cada imagem.
3. **Fatias.** A mesma diferença nas imagens "cobertas" e "não cobertas" (item 1.5 do documento do pipeline), por tipo de classe (objeto-central, mista, landscape) e nas imagens com e sem nós-objeto.
4. **Controles.** h, i, k e l contra e (e contra g, quando existir).
5. **Objetos.** mAP e F1 macro da cabeça de objetos, para a e o E-RAG.
6. **Custo.** Tempo de geração extrapolado para 109 mil imagens e espaço em disco.

**Critérios para seguir para os testes finais:**

| # | Critério | Proposta |
| --- | --- | --- |
| 1 | Pipeline saudável | Falhas de geração < 0,5%. A fração de imagens objeto-central com nó-objeto é registrada, mas não é condição (decisão de 5/11/2026: `conf` 0,6 dá ~46,6%; `Proximos_passos.md`, passos 3 e 7) |
| 2 | Ganho na fatia relevante | Diferença nas imagens cobertas ≥ +1,0 ponto e limite inferior do IC 95% acima de zero |
| 3 | Sem dano fora da fatia | Nas imagens não cobertas, limite inferior do IC acima de −1,0 ponto |
| 4 | Consistência | Mesmo sinal da diferença nas três sementes |
| 5 | Não é artefato | k e l não reproduzem metade ou mais do ganho. Se h (sem CLIP) ou i (caixa) reproduzem o ganho, a peça extra não é necessária |
| 6 | Custo viável | O tempo de geração e o disco da escala completa cabem no prazo |

Segue-se para a escala completa quando 1, 2, 3, 4 e 6 valem. O critério 5 decide **qual** configuração escalar. O ganho geral também é reportado, mas não decide: com cobertura de detector parcial, o efeito geral tende a ser o efeito da fatia multiplicado pela fração de imagens cobertas.

**Cenários e decisões:**

| Cenário | O que se vê | Decisão |
| --- | --- | --- |
| A. Ganho claro | Critérios 1 a 6 satisfeitos | Seguir: escala completa com a, a melhor configuração e g |
| B. Ganho localizado | Ganho só nas cobertas, neutro fora | Seguir e relatar como ganho localizado |
| C. Peça dispensável | h ou i reproduzem o ganho de e | Seguir com a configuração mais simples e barata; o TCC discute que a peça extra não se paga |
| D. Neutro com IC estreito | Diferença perto de zero, IC dentro de ±1 ponto | Resultado negativo confiável. Não gerar tudo. O piloto tende a favorecer o E-RAG (poucos dados), então um ganho ausente aqui dificilmente aparecerá com mais dados |
| E. Inconclusivo | Diferença perto de zero, IC largo (inclui ±1 e mais) | Mais sementes não reduzem o erro de amostragem. Decidir pelo custo: escala completa só com a e a melhor configuração |
| F. E-RAG pior | Limite superior do IC abaixo de zero | Não seguir. Diagnosticar (taxa de nós-objeto, falsos positivos, histograma de rótulos) antes de gerar mais |

**Ressalva.** O piloto pode superestimar o E-RAG: com pouco treino, o conhecimento pronto do CLIP ajuda mais. Um ganho no piloto não garante o mesmo ganho no dataset completo; a fase final existe para isso.

### Testes finais

- **Dados:** o dataset completo, com 109.161 imagens, no mesmo `split.json` do piloto. Teste de \~16,4 mil imagens (\~356 por classe). O erro padrão da acurácia geral fica em \~0,4 ponto e o de uma classe isolada em \~2,4 pontos, então a tabela por classe passa a ter valor analítico.
- **Configurações:** a (RAG), b (tudo cru) e g (tudo finetunado), a lista que você definiu. Se o piloto indicar que outra configuração é a melhor ou a mais simples e suficiente (cenário C), ela substitui ou se soma a essas, ciente de que cada conjunto de grafos a mais custa uma geração completa.
- **GCN:** roda em a e na melhor configuração do E-RAG (g, se ela for a melhor). **Ela reaproveita os mesmos grafos; não é preciso gerar nenhum conjunto adicional.** Só o treino é extra.
- **Sementes:** 3 (1, 16 e 20) no mínimo. Se sobrar tempo, acrescentar 58, 123 e 3009 na comparação principal (a contra a melhor), até chegar às seis.
- **Hiperparâmetros:** os congelados no piloto. Se o diagnóstico de treino contra validação em escala completa indicar problema, ajustar na validação **para todas as configurações ao mesmo tempo** e repetir a.
- **Execuções previstas:** BRM em a, b e g com 3 sementes (9 treinos) e GCN em a e g com 3 sementes (6 treinos): 15 treinos sobre \~76,4 mil grafos cada; 30 se as seis sementes forem usadas.
- **Análise:** a mesma do piloto (IC pareado por bootstrap, fatias por cobertura e por tipo de classe, controles quando existirem) e a tabela por classe.
- **Ordem:** gerar RAG e E-RAG completos, sem `--subset` (o gerador pula o que o piloto já produziu, porque os dois usam a mesma pasta por configuração), rodar a Etapa 3 de validação do documento do pipeline e congelar antes de treinar.

### Conjuntos de grafos e custo

| Conjunto de grafos | Configurações que o usam |
| --- | --- |
| RAG | a, j e a GCN em a |
| E-RAG com COCO e U²-Net crus | b |
| E-RAG com DIOR e U²-Net cru | e, h, k, l (h usa `use_clip=false`; k e l trocam o vetor no `Dataset`) |
| E-RAG com DIOR e U²-Net finetunado | n e g |
| E-RAG com DIOR e caixa retangular | i |

- **Fase final:** 3 conjuntos (RAG, b e g), ou 109.161 × 3 = 327.483 grafos, e não os \~437 mil de quatro conjuntos, porque a GCN reaproveita os grafos.
- **Piloto:** até 5 conjuntos × 23.000 imagens com `target_nodes=50`, mais os conjuntos da varredura (RAG e melhor E-RAG com 150 e 250 nós, ou 4 conjuntos adicionais). O RAG é barato (CPU); o custo está nos conjuntos com detector e U²-Net. Meça no P1 e extrapole.
- **Decisão adotada:** o grafo grava `obj_class` (classe detectada, `-1` no fundo) e o vetor do CLIP é montado no `Dataset` a partir de uma tabela por classe. Trocar o CLIP cru pelo finetunado, por vetor aleatório ou por rótulos embaralhados não exige regerar grafos: g e n compartilham o conjunto com o U²-Net finetunado, e h, k e l saem do conjunto de e. O contrato de dados já foi atualizado nos documentos do modelo (item 3.1) e do pipeline (item 2.9).

### Extra opcional: o ponto de 110 imagens por classe

Se o tempo permitir, **depois** dos testes finais, repetir com o subconjunto de 110 imagens por classe (5.060 imagens).

- **Custo de geração zero:** o subconjunto está aninhado nos 500 do piloto, então os grafos já existem. Só há treino, sobre 3.542 grafos.
- **Configurações:** a e a melhor do E-RAG (mais b e g, se houver tempo), 3 sementes, hiperparâmetros congelados do piloto.
- **Para que serve:** dar um terceiro ponto (110, 500 e completo) e responder à pergunta "o ganho do E-RAG é maior quando há poucos dados?". Com um teste de 782 imagens e erro padrão de \~1,7 ponto, o resultado é **descritivo**, sem valor de decisão. Os hiperparâmetros do piloto podem não ser os ideais nessa escala, e isso deve ser dito ao apresentar o resultado.
- Se não der tempo, o TCC segue apenas com o piloto de 500 e o teste final, e isso é suficiente.

## Ordem de implementação e testes de aceite

### Ordem

1. **Insumos compartilhados:** `split.json` (Etapa 1.2 do documento do pipeline, com o piloto de 500 e o subconjunto de 110 aninhados), `class_names.json`, tabela de tipos de classe (Etapa 1.4), `configs.yaml`, `hparams.py` (constantes, com o valor padrão do λ) e o contrato de dados do gerador (`edge_attr` nunca `None`, `y_obj`, `name`, `mask` fora).
2. **Dataset:** leitura do `.csv` do MLRSNet para `y_obj`, cache em memória, verificação de que treino, validação e teste não se sobrepõem.
3. **`train.py`:** argumentos por `config_id`, `set_seed` único, seleção do melhor modelo pela acurácia de cena, log por época em terminal e CSV, pasta temporária e `DONE`.
4. **`test.py`:** ler o split e os hashes gravados no treino, calcular as métricas de cena e de objetos, e gravar `metrics.json`, `per_class.csv`, `per_object.csv`, `confusion.npy` e `preds.csv`.
5. **`collect_results.py` e o shell** do item 3.6.
6. **Testes de aceite** da tabela abaixo.
7. **Fase piloto** (500 por classe, 3 sementes) na ordem P1 a P4, com ajuste e congelamento dos hiperparâmetros na configuração b, na validação, e decisão de seguir ou parar pela regra escrita antes.
8. **Testes finais** no dataset completo com a, b e g (mais a melhor configuração, se for outra), a GCN em a e na melhor, e o estudo com λ = 0 se houver tempo. Depois, se sobrar tempo, o extra de 110 imagens por classe.
9. **`analyze.py`:** tabelas, intervalos de confiança, testes pareados e figuras.

### Testes de aceite

| # | Teste | Como | Passa quando |
| --- | --- | --- | --- |
| 1 | Divisão | Interseção entre os três conjuntos; mesmas imagens em todas as configurações; contagem por classe em cada conjunto | Interseção vazia; conjuntos idênticos entre configurações; todas as classes presentes nos três; cada imagem do piloto mantém o conjunto que tem no split completo |
| 2 | Rótulos de objetos | Contar rótulos por imagem e a frequência de cada rótulo | 1 a 13 por imagem; frequências batem com a Etapa 1.3 |
| 3 | Queda simulada | `kill -9` no meio de um treino e depois rodar o shell de novo | Sem pasta `train/` para o job interrompido; ele recomeça do zero; jobs concluídos ficam intactos |
| 4 | Idempotência | Rodar o shell completo duas vezes | A segunda execução não treina nem testa nada |
| 5 | Sem colisão | Treinar duas configurações diferentes com a mesma semente | Pastas distintas; o teste de uma recusa o checkpoint da outra (hash do manifesto) |
| 6 | Métricas | Recalcular acurácia, acurácia balanceada e Kappa de forma independente a partir do `preds.csv` | Valores idênticos; soma de cada linha da confusão = suporte da classe |
| 7 | Vazamento | Treinar com rótulos de cena embaralhados | Acurácia de teste perto de 1/46 (\~2%) |
| 8 | Reprodutibilidade | Mesma semente duas vezes | Mesma divisão; acurácias dentro de \~1 ponto percentual |
| 9 | CSV | Incluir uma pasta sem `DONE` e uma com λ = 0 | `collect_results.py` ignora a primeira; métricas de objetos vazias na segunda; nenhuma coluna faltando |
| 10 | Sobreajuste | 64 grafos, \~200 épocas (documento do modelo) | Acurácia de treino perto de 100% |

Com estes testes aprovados, o pipeline de dados, o modelo e o treino/teste ficam prontos para rodar o piloto e, depois, os testes finais. O último passo, depois dos resultados, é a validação dos finetunes.
