# Auditoria do CLIP: uso no E-RAG e fine-tuning

Arquivos analisados: `clip_injector.py`, `graph_utils.py` e `finetune_clip.py` (mais o `dataset_parallel.py` enviado antes, que instancia o injetor).

## Veredito

O uso do CLIP na geração está **tecnicamente correto no mecanismo** (encoder de texto, `no_grad`, `eval`, normalização L2) e o fine-tuning usa a API certa (`return_loss=True`). Mas há problemas que impedem afirmar que o CLIP está sendo usado *bem*:

1. O prompt usado na injeção não tem a forma dos textos do fine-tuning, então o encoder finetunado recebe entradas fora da distribuição em que foi treinado.
2. A escolha de "cru" contra "finetunado" depende de existir uma pasta, e a lista de classes do prompt é trocada comentando uma linha. As duas coisas podem falhar sem erro.
3. O fine-tuning não tem fonte de dados definida, nem validação, nem avaliação antes e depois. Não há como saber se ele melhorou algo, e há risco de vazamento para o teste.
4. A perda contrastiva com lote de 32 e 46 cenas gera muitos falsos negativos.

Correção de um ponto seu: **o `clip_injector.py` é usado.** O `dataset_parallel.py` importa `ContextInjector` e o instancia em cada worker da Fase 2 quando `--use_clip` está ativo. O `graph_utils.py` só recebe a instância como parâmetro (`clip_injector`), por isso não o importa.

---

## 1. Como o CLIP entra hoje no pipeline

| Etapa | Arquivo | O que acontece |
| --- | --- | --- |
| Carga | `clip_injector.py` | Usa `models/clip_specialized` se a pasta existir e não estiver vazia; senão, `models/clip_encoder` |
| Prompt | `clip_injector.py` | `"A satellite image of a {label}."` para o nome da classe detectada |
| Vetor | `clip_injector.py` | `get_text_features` e normalização L2, saída `[n, 512]` |
| Nó | `graph_utils.py` | O nome vem de `COCO_CLASSES[label_id]` e o vetor de 512 posições é concatenado às 8 features do nó-objeto; nós de fundo recebem 512 zeros |
| Fine-tuning | `finetune_clip.py` | Contrastivo imagem-texto sobre `"A satellite image of a {cena} containing {objetos}."`, 5 épocas, `lr=5e-6`, salva em `models/clip_specialized` |

Observação estrutural: o CLIP é usado **só pelo encoder de texto**, e o vetor de um nó-objeto depende **apenas da classe detectada**. Na prática é uma tabela de 20 (DIOR) ou 80 (COCO) vetores fixos. A imagem do objeto nunca passa pelo CLIP.

---

## 2. O que está correto

- **`get_text_features`** devolve o embedding já projetado (512-d nos modelos ViT-B/32 e ViT-B/16), que é o vetor certo para usar fora do CLIP.
- **Normalização L2** do vetor de texto: prática padrão e correta.
- **`@torch.no_grad()` e `model.eval()`** no injetor.
- **`padding=True, truncation=True`** no processador: o CLIP aceita no máximo 77 tokens, e as legendas do fine-tuning cabem nisso.
- **Perda contrastiva** via `model(**batch, return_loss=True)`: é a forma correta no `transformers`.
- **Taxa de aprendizado pequena** (`5e-6`) com `AdamW`: ponto de partida conservador, adequado para não destruir os pesos originais.
- **Legendas em inglês**, alinhadas com o pré-treino do CLIP.
- **`processor.save_pretrained`** junto com o modelo, para poder recarregar tudo da mesma pasta.
- **Redimensionamento:** o processador leva as imagens de 256 px a 224 px sem cortar conteúdo (a menor dimensão vira 224).

---

## 3. Problemas, por gravidade

### Alta

**A1. O prompt da injeção não segue o formato do fine-tuning.**
O fine-tuning treina o encoder com `"A satellite image of a {cena} containing {objetos}."`, em que o nome logo depois de "a" é sempre uma **cena** (airport, harbor_port…). A injeção usa `"A satellite image of a {objeto}."`, colocando um **objeto** no lugar da cena. O encoder finetunado aprendeu que aquela posição é uma categoria de cena, e o vetor sai deslocado do que ele aprendeu a representar. No CLIP cru isso é inofensivo; no finetunado é justamente o que reduz o ganho esperado.
*Correção:* treinar com vários formatos de legenda (ver seção 6) e usar na injeção o formato "só objetos".

**A2. Lista de classes trocada comentando código.**
Em `graph_utils.py` o texto vem de `COCO_CLASSES` e a linha de `AERIAL_CLASSES` está comentada. Com o detector DIOR e a linha de COCO ativa, o id 1 vira "person" em vez de "airplane", e todo o vetor do CLIP é de outra palavra, sem nenhum erro. Também vale conferir que a ordem de `AERIAL_CLASSES` é a do treino do detector.
*Correção:* a classe vem do `configs.yaml` (detector → lista de classes), e o grafo guarda `obj_class`, que é o índice, não a palavra. O texto é resolvido uma vez, fora do grafo.

**A3. "Cru" ou "finetunado" decidido pela existência de uma pasta.**
`ContextInjector` usa `clip_specialized` sempre que a pasta existe e não está vazia. Depois que o fine-tuning rodar, **toda geração "crua" passa a usar o CLIP finetunado** sem aviso, e as configurações b e g deixam de ser distintas. O teste `os.listdir(...)` também não valida o conteúdo.
*Correção:* variante escolhida por parâmetro (`clip: cru | finetunado` no `configs.yaml`), com erro se os arquivos não existirem, e registrada no manifesto.

**A4. Fine-tuning sem fonte de dados definida e com risco de vazamento.**
`TRAIN_CSV` aponta para um `train_split.csv` que nenhum código gera (o próprio script pede "crie o split"). Se esse CSV incluir imagens que depois estarão na validação ou no teste do GNN, o CLIP terá visto as **classes de cena e os objetos** dessas imagens, e essa informação chega ao grafo pelo vetor do nó-objeto.
*Correção:* gerar o CSV a partir do `split.json`, **só com imagens de treino** (o piloto está aninhado no split completo, então o treino completo serve para as duas fases), e usar o conjunto de validação para monitorar. Gravar um manifesto com o hash do split.

**A5. Falsos negativos na perda contrastiva.**
A perda trata todos os outros pares do lote como negativos. Com 46 cenas e lote de 32, em média ~11 pares do lote são da mesma cena, com legendas iguais ou quase iguais (a parte "cena" é idêntica). A perda empurra para longe textos que deveriam ficar juntos.
*Correção:* lote com cenas distintas (amostrador), ou perda que trata pares de mesma legenda como positivos, ou legendas que distingam as imagens (objetos), ou lote maior.

**A6. Nenhuma avaliação do fine-tuning.**
Não há conjunto de validação, nem métrica antes e depois, nem a escolha do melhor checkpoint: salva a última época. Sem isso não dá para afirmar que o fine-tuning melhorou nada, nem que não degradou.
*Correção:* acurácia zero-shot de cena e recuperação imagem↔texto na validação, antes e depois (seção 7).

### Média

| # | Onde | Problema | Correção |
| --- | --- | --- | --- |
| M1 | Caminhos | O código usa `models/clip_encoder` e `models/clip_specialized`; você descreveu os pesos em `saved_models/clip_encoder`. O U²-Net está em `saved_models/u2net`. Se o caminho não existir, `from_pretrained` tenta tratá-lo como um nome de repositório e falha | Um único `MODELS_DIR` em constantes, e verificar que a pasta tem todos os arquivos (seção 7) |
| M2 | Dimensão | `np.zeros(512)` está fixo no fundo. Se o modelo for ViT-L/14, o embedding é de 768 e `np.stack` falha (ou, se falhar em silêncio, gera features desalinhadas) | Ler `model.config.projection_dim` e validar |
| M3 | Texto | Nomes com sublinhado e sem espaço (`baseball_diamond`, `baseballfield`, `storagetank`, `Expressway-Service-area`) tokenizam mal, e "a airplane"/"a airport" erra o artigo | Dicionário `classe → frase` e função de artigo (a/an) |
| M4 | Vocabulário | O fine-tuning vê o vocabulário de tags do MLRSNet. Os nomes do detector (`chimney`, `dam`, `Expressway-toll-station`) não estão nele | Usar, no prompt, o nome da tag equivalente do MLRSNet quando existir (tabela da Etapa 1.5 do documento do pipeline) |
| M5 | Otimizador | `weight_decay=0.2` em todos os parâmetros, incluindo biases, LayerNorm e `logit_scale`. O padrão do CLIP exclui esses; sem warmup nem decaimento da taxa | Dois grupos de parâmetros; warmup de 5 a 10% e decaimento cosseno |
| M6 | Reprodutibilidade | Sem semente; salva só a última época; sem manifesto (dados, hiperparâmetros, hash do split) | `set_seed`, melhor checkpoint e `manifest.json` |
| M7 | Alvo do fine-tuning | As duas torres são treinadas, mas o GNN usa só o texto. A torre de imagem muda e não é aproveitada | Congelar a torre de imagem (ou treinar só o texto), o que também reduz o esquecimento |
| M8 | Eficiência | O injetor recalcula o texto a cada objeto e carrega o CLIP inteiro (com a torre de imagem) em cada worker. O `DataLoader` do fine-tuning usa `num_workers=0` com o pré-processamento na thread principal | Pré-calcular a tabela por classe (uma vez, offline); `CLIPTextModelWithProjection` se só o texto importa; `num_workers>0` com um `collate_fn` de nível de módulo (a `lambda` não funciona com `spawn`) |
| M9 | Caminho de imagens | O fine-tuning espera `image_path` como `Images/...` sobre `data/raw/MLRSNet`, mas o gerador lê `data/raw/MLRSNet/images/{classe}/*.jpg` (minúsculo). Em Linux, a diferença de caixa quebra | Um único mapeamento de caminhos, gerado a partir do `split.json` |

### Baixa

- O método se chama `get_global_context`, mas devolve embeddings de texto por rótulo. Renomear (por exemplo `text_embeddings`) evita confusão.
- Sem `autocast` em fp16/bf16, o fine-tuning é mais lento do que precisa.
- A ordem das tags em `objects` é fixa; embaralhar a cada amostra evita que o modelo aprenda a posição.

---

## 4. O que pode ser melhorado (sem mudar a ideia)

- **Tabela por classe, com vários prompts.** Calcular o vetor de cada classe como a média (normalizada) de vários prompts, por exemplo `"a satellite image of {x}"`, `"an aerial photo of {x}"`, `"a remote sensing image of {x}"`. É prática padrão de zero-shot e reduz a sensibilidade a uma frase.
- **Salvar a tabela**, `clip_table_{cru|finetunado}.pt`, com o tensor `[n_classes_do_detector, 512]` na ordem da lista de classes do detector. Isso encaixa com o campo `obj_class` do plano de dados e tira o CLIP do gerador.
- **Aumento de dados no fine-tuning:** flips e rotações de 90 graus são seguros para imagens aéreas.
- **Escolher a variante do CLIP com evidência:** hoje o `clip_encoder` é um CLIP genérico. Existem CLIPs treinados em imagens de sensoriamento remoto (RemoteCLIP e GeoRSCLIP, pelo que sei; confirme repositórios, licenças e versões atuais). Como o uso é só de texto, o ganho de um CLIP de domínio está no espaço de texto de objetos aéreos. Vale como configuração exploratória.
- **Objetivo mais alinhado ao uso:** o nó-objeto representa o *recorte de um objeto*. Um fine-tuning contrastivo entre **recortes de objetos** e seu rótulo teria mais a ver com o uso do que imagens de cena inteira, mas exige caixas. O DIOR tem caixas para 20 classes, e o MLRSNet não.

---

## 5. O que falta

1. **Script que gera a tabela de embeddings por classe** (com prompts em conjunto, variante `cru` e `finetunado`), reaproveitando o código do `ContextInjector`.
2. **Geração do CSV de fine-tuning a partir do `split.json`** (treino) e de um CSV de validação.
3. **Script de avaliação do CLIP** (zero-shot de cena, recuperação e sanidade dos embeddings), rodado antes e depois do fine-tuning.
4. **Manifesto do fine-tuning** com hiperparâmetros, semente, hash do split, variante do modelo base e métricas.
5. **Validação de arquivos do modelo** (config, tokenizador e pesos completos) na inicialização.
6. **Controles do CLIP** já previstos na matriz: vetor aleatório por classe (k) e rótulos embaralhados (l), que dizem se o conteúdo semântico importa ou só a identidade da classe.
7. **Decisão sobre imagem versus texto:** se o GNN vai usar só o texto da classe (como hoje) ou também o embedding visual do recorte.

---

## 6. Proposta de fine-tuning revisado

Os valores são pontos de partida a ajustar na validação.

- **Dados:** só imagens de treino do `split.json`; validação com as de validação. Nada do teste.
- **Legendas:** sortear, por amostra, entre três formatos:
  1. `"A satellite image of {a/an} {cena}."`
  2. `"A satellite image containing {objetos}."`
  3. `"A satellite image of {a/an} {cena} containing {objetos}."`

  Com sublinhados trocados por espaços, a ordem das tags embaralhada e as tags limitadas a um número razoável. O formato 2 é o que o pipeline usa na injeção, com um único objeto.
- **Lote:** o maior que a GPU permitir (o CLIP se beneficia de mais negativos). Amostrador que evita duas imagens da mesma cena no lote, ou perda que trata legendas iguais como positivas.
- **Parâmetros treinados:** torre de texto com `lr≈1e-5`; torre de imagem congelada (ou com `lr≈5e-6`).
- **Otimização:** `AdamW`, `weight_decay≈0,1` sem incidir em biases, LayerNorm e `logit_scale`, warmup de 5 a 10% e decaimento cosseno, precisão mista, semente fixa.
- **Épocas e seleção:** 5 a 10, com o melhor checkpoint escolhido pela recuperação ou pela acurácia zero-shot na validação.
- **Saída:** pasta versionada (`clip_finetuned_{data}`), `manifest.json` e a tabela por classe já gerada. Nunca sobrescrever `clip_encoder`, e nunca deixar a escolha de variante depender de existir a pasta.

---

## 7. Verificações para fazer agora

**Que modelo é o `clip_encoder`?**

```python
from transformers import CLIPModel, CLIPProcessor
path = "saved_models/clip_encoder"   # ajuste ao caminho real
m = CLIPModel.from_pretrained(path)
print(m.config.projection_dim)                 # 512 = ViT-B/32 ou B/16; 768 = ViT-L/14
print(m.config.vision_config.patch_size, m.config.vision_config.image_size)
p = CLIPProcessor.from_pretrained(path)        # falha se faltarem arquivos do tokenizador
```

Arquivos esperados na pasta: `config.json`, `preprocessor_config.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` (ou `tokenizer.json`), `special_tokens_map.json` e `model.safetensors`.

**Sanidade da tabela de classes (COCO e DIOR):**

- norma de cada vetor igual a 1;
- matriz de similaridade de cosseno entre as classes: vetores distintos e com estrutura (avião perto de aeroporto, longe de tanque de armazenamento);
- as mesmas frases com o CLIP cru e com o finetunado: a similaridade entre classes muda no sentido esperado.

**Avaliação do fine-tuning (validação, antes e depois):**

- acurácia zero-shot de cena com prompts das 46 classes;
- recuperação imagem→texto e texto→imagem (R@1 e R@5);
- opcional: o mesmo em um conjunto genérico, para medir o esquecimento.

**Qual CLIP cada geração usou:** conferir nos logs e manifestos que as gerações "cruas" não pegaram `clip_specialized` por efeito de A3.

---

## 8. Ordem sugerida

1. Descobrir o modelo base e validar os arquivos (seção 7).
2. Corrigir A2 e A3 (classes e variante por configuração) e adotar `obj_class` no grafo, como no plano de dados.
3. Gerar a tabela por classe do CLIP cru, com prompts em conjunto e formato "só objetos".
4. Gerar os CSVs de fine-tuning (treino e validação) a partir do `split.json`.
5. Reescrever o fine-tuning com as mudanças da seção 6 e o script de avaliação da seção 7.
6. Comparar cru contra finetunado na avaliação do CLIP **antes** de gastar treino de GNN.
7. Gerar a tabela finetunada e usar as configurações d/g (e os controles k e l) na matriz.

**Critério de aceite do fine-tuning:** melhora sobre o CLIP cru na recuperação e no zero-shot de cena da validação, sem uso de dados de validação ou teste no treino, com manifesto completo. O teste final do GNN é a validação definitiva de que ele serve para o uso.