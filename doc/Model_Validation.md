# Plano de mudanças no modelo (BRMv2 + GatedGCN)

Sep 28, 2026 · @joazito

## Veredito

A arquitetura do BRMv2 é coerente e roda, mas **do jeito que está ela não consegue usar o CLIP** e tem três problemas que podem distorcer a comparação entre RAG e E-RAG. O GatedGCN está quase certo, com uma exceção séria: as normalizações internas dependem do mini-lote.

### O que está correto

- **Estrutura geral.** Blocos Grapher (GatedGCN) + FFN repetidos três vezes, com pooling de máximo e média (`gmp` + `gap`) por bloco, somados em um vetor de imagem de `2*embedding_size`. Essa combinação é consistente com o que você descreveu.
- **Dimensões.** `node_emb` e `edge_emb1` levam para `embedding_size`, e é isso que o `Grapher`, o `GatedGCNLayer` (`Linear(in_dim, out_dim)`) e a soma residual esperam. O vetor agrupado `x1 + x2 + x3` tem 128 posições, igual à entrada de `CL`.
- **Pooling por grafo.** `gmp(x, batch_index)` e `gap(x, batch_index)` usam o índice de lote corretamente, então cada imagem gera um vetor.
- **Duas cabeças.** `scene_classifier` e `object_classifier` devolvem logits brutos, adequados para `CrossEntropyLoss` (cena) e `BCEWithLogitsLoss` (rótulos de objeto, multi-label).
- **GatedGCN.** A mensagem `sigmoid(LN(Dx_i + Ex_j + Ce))`, a agregação normalizada pela soma dos portões (`/ (soma + 1e-6)`), a atualização `Ax + agregado` e os residuais de nó e de aresta seguem o artigo original. As arestas do seu grafo são simetrizadas, então a direção de propagação não importa.

### O que precisa mudar (resumo)

1. Entrada do modelo: normalizar as features visuais e trocar o vetor único de 520 posições por ramos separados (visual, CLIP, `is_object`).
2. `LayerNorm` do GatedGCN: trocar o modo, porque hoje ele mistura estatísticas de grafos diferentes do mesmo lote.
3. Grafos sem arestas: `edge_attr = None` quebra o `edge_emb1`. A correção é no gerador de grafos e no modelo.
4. Pequenas correções: parâmetro morto (`edge_emb2`), residual do FFN, dropout, cabeça de objetos precisar do `y_obj` no grafo.

Os detalhes, com o porquê de cada item, estão nas próximas seções.

## Estado da implementação (outubro de 2026)

Implementado em `models/gatedgcn.py` (P2), `models/brm.py` (P1, P4, P10, itens 3.2, 3.3 e 3.6) e `models/gcn.py` (segunda arquitetura). Os oito testes de aceite estão em `tests/test_model.py` e passam para os dois modelos.

- **P5 (aresta descartada) foi mantido** como decisão de projeto. Consequência vista no teste 3: a normalização da saída de aresta da convolução (`bn_edge_e`) fica sem gradiente; o teste registra isso como exceção conhecida.
- **P6 (`residual` do FFN) e P9 (dropout, weight decay):** viraram hiperparâmetros em `src/hparams.py` (`FFN_RESIDUAL`, `DROPOUT`, `WEIGHT_DECAY`), a ajustar na validação com a configuração b.
- **P7 / item 3.4 (`area_frac`):** implementado na geração, junto com forma, textura e Lab: `x` tem 18 features (estudo e decisão no item 2.9 do documento do pipeline). O pooling ponderado pela área não foi implementado.
- **`obj_emb`** começa com valores pequenos (desvio 0,02) em vez de zero.

## Problemas encontrados

Ordenados por gravidade. Os três primeiros podem invalidar conclusões.

### P1 (alta). O CLIP é numericamente invisível na entrada

- `node_emb = Linear(node_feature_size, embedding_size)` recebe o vetor bruto: RGB e posição em 0–255 e, no E-RAG, 512 componentes do CLIP com norma 1 (cada uma perto de 0,04). Depois da projeção, a contribuição do CLIP é ordens de grandeza menor que a das cores e da posição.
- O erro se agrava porque `Grapher` soma `x + x_in`: o `x_in` é a projeção **sem normalização** das features brutas, e essa escala grande atravessa o primeiro bloco pelo residual.
- Consequência: o resultado do Teste 1 (e do 2) pode refletir só essa escala, não o valor do CLIP.
- Correção: ver a seção "O que implementar" (normalizar `x_vis`, ramo próprio para o CLIP, flag `is_object`).

### P2 (alta). `LayerNorm` do GatedGCN depende do mini-lote

- `gatedgcn.py` usa `torch_geometric.nn.LayerNorm(out_dim)` em três lugares (`bn_node_x`, `bn_edge_e`, `bn_edge_features`) sem passar `batch`. No PyG, o modo padrão é `"graph"`: sem `batch`, o tensor inteiro (todos os nós e canais de **todos os grafos do lote**) é tratado como um único grafo. A média e o desvio são escalares calculados no lote inteiro.
- Consequências: a saída de uma imagem muda conforme as outras imagens do lote (inclusive na avaliação, porque não há estatística acumulada); o resultado depende do tamanho do lote e da ordem; e o E-RAG, com número de nós diferente do RAG, muda a normalização de todo o lote, um efeito que não tem relação com o método.
- Verifique na sua versão do PyG (o argumento `mode` existe nas versões recentes). O teste de aceite 1 da última seção comprova o problema em poucos minutos.
- Correção: `LayerNorm(out_dim, mode="node")` (normaliza por nó, independente do lote), ou voltar ao `nn.BatchNorm1d`, que aparece comentado no código original.

### P3 (alta). `edge_attr = None` quebra o modelo

- Em `graph_utils.py`, quando um grafo não tem arestas, `edge_attr` é salvo como `None`. No E-RAG isso é possível, por exemplo se um objeto cobrir a imagem toda e sobrar um único nó. `self.edge_emb1(None)` levanta erro, e um lote com `edge_attr` ausente em alguns grafos e presente em outros é montado de forma inconsistente pelo PyG.
- Correção no gerador: sempre salvar `edge_attr` como tensor `[0, 1]` (e `edge_index` como `[2, 0]`). No modelo, tratar o caso de zero arestas sem falhar.

### Problemas menores

| # | Gravidade | Onde | Problema | Correção |
| --- | --- | --- | --- | --- |
| P4 | Média | `BRMv2.__init__` | `edge_emb2` é criado e nunca usado; `overflow` também. Parâmetros sem gradiente atrapalham auditorias e o DDP | Remover, ou usar `edge_emb2` de fato |
| P5 | Média | `Grapher.forward` | O `edge_attr` atualizado pelo `conv` é descartado: as três camadas recebem sempre a mesma aresta inicial embutida | Decidir se é intencional. Se não, devolver e propagar `e` entre camadas |
| P6 | Média | `FFN(residual=False)` | O caminho de identidade é interrompido em cada bloco (o `Grapher` tem residual, o FFN não). A informação passa só pelo FFN | Testar `residual=True` (já suportado) e escolher pela validação |
| P7 | Média | Pooling | O `gap` trata cada nó igualmente. No RAG os superpixels têm área parecida, mas nó-objeto do E-RAG pode ocupar 30% da imagem e contar como um nó | Adicionar a fração de área do nó como feature (nos dois grafos, para ser justo) |
| P8 | Média | Cabeça de objetos | `object_classifier` precisa de um alvo multi-hot de 60 posições (`y_obj`), que o gerador **não** guarda hoje | Ver a seção "O que implementar" |
| P9 | Média | Regularização | Sem dropout nem weight decay, com poucos milhares de grafos de treino. Alta chance de sobreajuste | Fixar hiperparâmetros na validação e usar os mesmos em todas as configurações |
| P10 | Baixa | Imports | `LayerNorm`, `GraphSizeNorm`, `gdp` e `torch.nn as nn` não são usados em `brm.py` | Limpar |
| P11 | Baixa | Entrada | `data.mask` (128 KB) não deve chegar ao modelo nem ao DataLoader | Remover no dataset (ver item 2.13 do documento do pipeline) |

## O que implementar

### 3.1 Contrato de dados entre gerador e modelo

Cada `Data` salvo deve carregar exatamente:

| Atributo | Forma | Observação |
| --- | --- | --- |
| `x` | `[N, 18]` | RGB médio e desvio, centroide, área, forma, textura e Lab (item 2.9 do documento do pipeline). Bruto, sem o CLIP |
| `obj_class` | `[N]` (`long`) | Índice da classe do detector no nó-objeto; `-1` nos nós de fundo. Base para montar o vetor do CLIP |
| `is_object` | `[N, 1]` | 1 nos nós-objeto, 0 nos demais. No RAG, tudo zero |
| `edge_index` | `[2, E]` | Simétrico. Se E = 0, `[2, 0]` |
| `edge_attr` | `[E, 1]` | **Nunca `None`**. Se E = 0, `[0, 1]` |
| `y` | `[1]` | Classe de cena |
| `y_obj` | `[1, 60]` | Multi-hot dos rótulos de objeto do MLRSNet (`float`). A forma `[1, 60]` faz o lote ficar `[B, 60]` |
| `name` | `str` | Nome da imagem, para casar com o `.csv` do MLRSNet e com o CSV de estatísticas |

O vetor `clip` (`[N, 512]`) **não é gravado no grafo**. O `Dataset` o monta a partir de `obj_class`, indexando uma tabela por classe do detector (cru, finetunado, aleatório fixo ou embaralhado, conforme o campo `clip` do `configs.yaml`), com zeros nos nós de fundo.

O `y_obj` pode ser lido do `.csv` do MLRSNet pelo nome da imagem, dentro do `Dataset`, sem regerar os grafos. Para isso o nome da imagem precisa estar acessível: hoje ele só aparece no nome do arquivo `.pt`. O gerador já grava `data.name`. O `mask` não está mais no `.pt` (fica em `masks/*.npz`, item 2.13 do documento do pipeline), então não há o que remover no `Dataset`.

### 3.2 Encoder de nós (substitui `node_emb`)

O modelo recebe três blocos separados (o `clip` é montado no `Dataset` a partir de `obj_class`, ver item 3.1). Rascunho:

```python
class NodeEncoder(nn.Module):
    def __init__(self, vis_dim, emb, use_clip=False, use_is_object=False, clip_dim=512):
        super().__init__()
        self.bn_vis = nn.BatchNorm1d(vis_dim)
        self.vis = nn.Linear(vis_dim, emb)
        self.use_clip, self.use_is_object = use_clip, use_is_object
        if use_clip:
            self.clip = nn.Linear(clip_dim, emb, bias=False)  # sem bias: fundo (zeros) contribui 0
            self.clip_scale = clip_dim ** 0.5                 # ver nota abaixo
        if use_is_object:
            self.obj_emb = nn.Parameter(torch.zeros(emb))
        self.bn_out = nn.BatchNorm1d(emb)                     # tira a escala do residual (P1)

    def forward(self, x, clip=None, is_object=None):
        h = self.vis(self.bn_vis(x))
        if self.use_clip:
            h = h + self.clip(clip * self.clip_scale) * is_object
        if self.use_is_object:
            h = h + is_object * self.obj_emb
        return self.bn_out(h)
```

- **Por que multiplicar o CLIP por `sqrt(512)`:** um vetor de norma 1 tem componentes de \~0,044. Com a inicialização padrão de `Linear(512, d)`, a saída fica com desvio \~0,03, contra \~0,6 do ramo visual. Reescalar dá ao CLIP um ponto de partida comparável. Alternativa equivalente: `LayerNorm` no vetor projetado.
- **Por que `bias=False` e a máscara `is_object`:** garante que nós de fundo e o RAG não recebam nenhuma contribuição do CLIP, nem constante.
- O `bn_out` normaliza o que entra no primeiro `Grapher`, então o residual `x + x_in` deixa de carregar a escala bruta.

### 3.3 Uma classe, todas as configurações

A matriz de ablação vira combinação de flags e de dados, sem mudar o código do modelo:

| Configuração | `use_clip` | `use_is_object` | Onde está a diferença |
| --- | --- | --- | --- |
| a (RAG) | não | não | `is_object` sempre zero |
| b, e, g (E-RAG com CLIP) | sim | sim | Detector e U²-Net vêm do gerador; o CLIP (cru ou finetunado) vem da tabela escolhida no `configs.yaml` |
| h (E-RAG sem CLIP) | não | sim | Estrutura com objetos marcados, sem semântica |
| k (vetor aleatório por classe) | sim | sim | Trocar a tabela do CLIP no `Dataset`, sobre os grafos de e |
| l (rótulos embaralhados) | sim | sim | Embaralhar `obj_class` no `Dataset`, sobre os grafos de e |
| j (RAG + zeros) | sim | não | Com `bias=False` a saída é idêntica à de (a); fica só como checagem |

Decisão a confirmar: incluir `is_object` também em h. Recomendo que sim, porque a marcação "este nó é um objeto" é informação estrutural, e a pergunta de (h) é "estrutura sem semântica". Se preferir isolar até isso, acrescente uma linha "E-RAG sem CLIP e sem `is_object`".

### 3.4 Área do nó (extra, ligado ao P7)

- Adicionar `area_frac` (pixels do nó / pixels da imagem) como 9ª feature visual, **no RAG e no E-RAG**. Assim a comparação continua justa e o `gap` ganha um dado para lidar com nós de tamanhos muito diferentes.
- Opcional: pooling ponderado pela área, para que a média do grafo seja a média da imagem.
- Mudança no gerador (item 2.9 do documento do pipeline). Exige regerar o RAG, o que já será feito na Etapa 2.

### 3.5 Cabeças e função de perda

- Manter as duas cabeças. A de cena usa `CrossEntropyLoss`; a de objetos, `BCEWithLogitsLoss` sobre `y_obj`, com `pos_weight` se os rótulos forem muito desbalanceados.
- A perda conjunta precisa de um peso λ para a cabeça de objetos. O λ é um argumento do treino (`--lambda_obj`), com valor padrão no arquivo de hiperparâmetros; o valor entra no caminho da execução e no manifesto do treino.
- **Rodar a comparação principal com λ = 0 (só cena) e com λ > 0.** A cabeça de objetos ensina o modelo, com supervisão direta, exatamente o que o E-RAG tenta fornecer pela estrutura. Ela pode diminuir, esconder ou inverter o efeito do E-RAG. Sem o λ = 0, você não sabe qual dos dois está agindo.
- Métrica secundária: F1 ou mAP da cabeça de objetos. É uma hipótese natural de ganho para o E-RAG e vale um resultado próprio.
- A `JointLoss` do `train.py` ainda não foi revista; mande quando quiser.

### 3.6 Robustez

- Aceitar grafos com zero arestas e com um só nó (o GatedGCN funciona com `E = 0`, o gargalo era o `None`).
- **Nunca descartar imagens pelo tamanho do grafo.** Um grafo de um nó só aparece em dois casos: o DISF colapsa uma imagem uniforme (deserto, água) ou a máscara de um objeto cobre a imagem inteira e não sobra fundo. "O detector não achou nada" não gera um nó: gera os \~50 superpixels do DISF, todos com `is_object = 0`. Se o detector acha um objeto enorme, o esperado são dois grupos de nós: o nó-objeto e o fundo que sobrou. Todas essas imagens entram no treino e no teste, e o conjunto de imagens é o mesmo em todas as configurações. O efeito delas é medido depois, por classe e por faixa de número de nós (isso vai para o documento de treino e teste, não para este).
- `forward` recebe `x, clip, is_object, edge_index, edge_attr, batch_index` (ou o objeto `data`). Nenhuma outra chave, para o `mask` nunca entrar.
- Remover `edge_emb2` e `overflow`, ou usá-los (P4).

### 3.7 Hiperparâmetros a fixar antes da matriz

- Dropout na cabeça (`CL`) e nos blocos, weight decay, taxa de aprendizado e o `residual` do FFN (P6): decididos **na validação**, com a configuração b, e depois **congelados** e usados iguais em todas as outras.
- Registrar em cada execução: sementes (1, 16 e 20; mais 58, 123 e 3009 se houver tempo), número de parâmetros, época escolhida, λ e o hash do manifesto dos dados.

## GatedGCN: o que muda e o que não muda

Você está certo em quase tudo: a camada não precisa de mudança de lógica. Só uma alteração é recomendada.

### Mudança recomendada (P2)

Trocar as três `LayerNorm` para o modo por nó:

```python
self.bn_edge_features = LayerNorm(out_dim, mode="node")
self.bn_node_x        = LayerNorm(out_dim, mode="node")
self.bn_edge_e        = LayerNorm(out_dim, mode="node")
```

- Com `mode="node"` cada nó (ou aresta) é normalizado nos seus próprios canais, sem olhar para o resto do lote. O resultado de uma imagem deixa de depender das outras.
- Se a sua versão do PyG não aceitar `mode`, use `nn.LayerNorm(out_dim)` do PyTorch, que já normaliza por vetor, ou o `nn.BatchNorm1d` que está comentado no código original.
- **Consequência para os resultados atuais:** esta mudança altera o modelo. Os 63,33%, 62,58% e 63,70% que você tem foram obtidos com a versão dependente do lote e devem ser refeitos depois das correções, não comparados com os novos.

### O que confirmei que está correto

- Mensagem: `sigmoid(ReLU(LN(D·x_i + E·x_j + C·e)))`; agregação normalizada pela soma dos portões com `1e-6` de estabilidade; atualização `A·x + agregado`; residuais de nó e de aresta. Bate com o Residual Gated Graph ConvNets.
- `dim_size = Bx.shape[0]` no `scatter`, portanto nós sem arestas de entrada recebem zero, sem erro de dimensão.
- O ramo `EquivStablePE` está desligado (`equivstable_pe=False`), então o `PE=None` e o `act()` chamado sem argumento nunca são executados.
- O atributo temporário `self.e` (gravado no `message` e apagado no `update`) funciona em uma única GPU. Só daria problema com `DataParallel` ou `torch.compile`, que você não usa.

### Pontos de atenção (não exigem mudança)

- A camada devolve `(x, e)`. O `Grapher` do `brm.py` descarta o `e` (P5); decisão de projeto, não erro da camada.
- Depende de `torch_scatter`; confira que a versão instalada é compatível com o PyTorch usado no treino.
- O dropout está em 0. Se o item 3.7 decidir usar dropout nos blocos, passe-o para a camada.

## Segunda arquitetura de validação

Objetivo: mostrar que a conclusão sobre o E-RAG não é uma peculiaridade do BRM. Se o E-RAG só ajuda (ou só atrapalha) no BRM, o resultado é sobre o modelo; se o sinal se repete em outra arquitetura de grafo, é sobre o dado.

**Decisão:** a segunda arquitetura é uma rede convolucional de grafos, a **GCN**. Uma CNN sobre os pixels não lê o grafo; ficaria só como referência externa e está fora deste escopo.

### Escopo

- Rodar **só** o RAG (a) e a **melhor configuração do E-RAG**. Não precisa da matriz inteira.
- "Melhor" é decidido pela **acurácia de validação do BRM**, nunca pela do teste. Escolher no teste contamina a comparação.
- Critério de confirmação escrito antes de rodar: a diferença E-RAG menos RAG tem o mesmo sinal que no BRM, com intervalo de confiança calculado sobre as sementes.

### Candidatas

| Modelo | Usa `edge_attr` | Observação |
| --- | --- | --- |
| GCN | Não | Referência simples. A distância entre centroides é perdida |
| GIN / GINE | GIN não, GINE sim | Agregação por soma, expressiva. O GINE usa o atributo de aresta |
| GraphSAGE | Não | Agregação por média ou máximo |
| GATv2 | Sim (`edge_dim`) | Atenção sobre os vizinhos |

**Escolhida: GCN.** Ela ignora `edge_attr`, então a distância entre centroides não entra no modelo, ao contrário do BRM. Isso é aceitável para uma validação, e a diferença deve ser dita ao apresentar os resultados. As demais ficam como opção futura.

### Regras para a comparação ser justa

- Mesmos dados: mesmo split, mesmo `split.json`, mesmo manifesto de dados e mesmas sementes.
- Mesma entrada: reutilizar o `NodeEncoder` do item 3.2 (normalização, ramo do CLIP, `is_object`). Só o miolo convolucional muda.
- Mesmo esqueleto: embedding de mesma dimensão, três camadas, pooling de máximo e média somados entre as camadas, e as duas cabeças com o mesmo λ.
- Orçamento de busca de hiperparâmetros igual ao do BRM, feito na validação. Registrar o número de parâmetros de cada modelo.
- Aplicar o teste de invariância ao lote (teste 1 da seção anterior) também a este modelo.

### O que documentar depois

O protocolo completo (métricas, testes estatísticos, fatiamento por classe) fica no documento de treino e teste. Aqui ficam apenas as decisões de arquitetura acima.

## Ordem de implementação e testes de aceite

### Ordem

1. **Contrato de dados** (item 3.1): `edge_attr` nunca `None`, `y_obj` e `name` disponíveis, `mask` fora do treino, e a decisão sobre `area_frac`. Faz parte da Etapa 2 do documento do pipeline; sem isto o modelo não recebe o que precisa.
2. **`LayerNorm` em modo por nó** no `gatedgcn.py` (P2), a única alteração nesse arquivo.
3. **`NodeEncoder` e as flags** no `brm.py` (itens 3.2 e 3.3), com a limpeza dos parâmetros mortos e dos imports (P4, P10).
4. **Testes de aceite** da tabela abaixo, todos aprovados antes de qualquer treino longo.
5. **Teste de sobreajuste** em um punhado de grafos, para confirmar que o pipeline aprende.
6. **Escolha de hiperparâmetros** na validação, só com a configuração b (item 3.7), e congelamento.
7. **Rodar a matriz de ablação** do documento do pipeline, com as sementes definidas no documento de treino e teste. Depois, rodar a segunda arquitetura (seção anterior) só com a configuração a e a melhor configuração do E-RAG.

### Testes de aceite

| # | Teste | Como | Passa quando |
| --- | --- | --- | --- |
| 1 | Invariância ao lote | `model.eval()`; saída de um grafo sozinho contra a do mesmo grafo dentro de um lote de 8 | Diferença máxima < 1e-5. Falha antes da correção do P2 |
| 2 | Invariância à permutação | Renumerar aleatoriamente nós e arestas de um grafo | Mesma saída (< 1e-5) |
| 3 | Gradiente em todos os parâmetros | Um `backward` e conferir `p.grad` de cada parâmetro | Nenhum parâmetro sem gradiente. Pega o `edge_emb2` |
| 4 | Grafos degenerados | Forward com zero arestas e com um só nó | Sem erro e sem `NaN` |
| 5 | CLIP zerado | `use_clip=True` com `clip = 0` contra `use_clip=False`, mesmos pesos | Logits idênticos (base do controle j) |
| 6 | CLIP chega ao logit | Trocar o `clip` de um nó-objeto | Logit muda em mais de 1e-6 |
| 7 | Escala | Desvio das ativações depois do encoder e de cada bloco; norma da parcela do CLIP contra a do ramo visual | Mesma ordem de grandeza; a parcela do CLIP não é menos de \~10% da visual |
| 8 | Sobreajuste | 64 grafos, \~200 épocas | Acurácia de treino perto de 100% |

Depois desta lista, mande o `train.py`, a `JointLoss` e o script de teste. Eles entram na revisão seguinte.
