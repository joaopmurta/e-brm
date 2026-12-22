# Plano de correções e validação do pipeline RAG / E-RAG (TCC)

Sep 28, 2026 · @joazito

## Visão geral

Antes de treinar qualquer modelo, o pipeline de geração de grafos precisa estar correto, medido e auditável. O trabalho tem três etapas sequenciais, e cada uma protege a seguinte.

1. **Etapa 1 – Entender o dataset.** Descobrir quais classes do MLRSNet têm objetos discretos e quais são só paisagem (landscape: floresta, campo) e quantas imagens têm cada rótulo de objeto. Isso diz onde o E-RAG pode ajudar e onde não deve.
2. **Etapa 2 – Corrigir e estender o código de geração.** Implementar as correções já discutidas, a nova construção do nó-objeto a partir da máscara do U²-Net e o fluxo de ablação.
3. **Etapa 3 – Validar os grafos gerados.** Rodar checagens automáticas e visuais para garantir que não há erro de índice silencioso, que os conjuntos RAG/E-RAG são idênticos e que o E-RAG realmente cria nós-objeto.

Só depois disso vêm modelo, treino e teste (ver a última seção), e por fim a validação dos finetunes.

**Convenção deste documento:** cada item traz *o que fazer*, *por quê* e *como saber que está pronto* (critério de aceite). Itens marcados com \[P\] são pré-requisito dos seguintes na mesma etapa.

## Etapa 1 – Análise do dataset (antes de mexer no código)

Objetivo: saber, com números, em quais das 46 classes de cena um E-RAG pode ajudar e qual é o teto de cobertura de cada detector. Tudo aqui é só leitura de dados, sem GPU.

### 1.1 Inventário de imagens por classe \[P\]

- Contar imagens por classe de cena, no dataset completo e nos subconjuntos de 110 e 500 por classe.
- Conferir dimensões (esperado 256×256), imagens corrompidas, nomes de arquivo duplicados entre classes, conteúdo duplicado (hash) e rótulos vazios. Os achados estão no item 1.1-A.
- Critério de aceite: tabela `classe, n_imagens_total, n_no_subset`, salva em CSV.

---

### ⚠️ 1.1-A Inconsistências encontradas e alterações no dataset \[P\] — REPORTAR NO TCC

> **ALTERAÇÃO DO DATASET.** O inventário do item 1.1 encontrou defeitos no MLRSNet tal como distribuído. Decidimos **não usar a pasta `splits/` fornecida** e criar um split novo com exclusões, mantendo o dataset original intacto. Os resultados do TCC são sobre um **MLRSNet filtrado** (\~106,6 mil das 109.161 imagens, \~2,4% removido), e isso precisa constar na metodologia e ser dito à banca. As tabelas completas estão no Google Sheets.

#### Inconsistências identificadas

- **Conteúdo duplicado:** 2.202 cópias excedentes em 1.726 grupos (nomes diferentes, mesma imagem; resultado idêntico por hash de bytes e de pixels).
- **Vazamento entre os splits fornecidos:** 537 casos entre train e test, 490 entre train e validation, 194 entre test e validation, todos causados pelas cópias.
- **Dimensão:** 224 imagens são 600×600 em vez de 256×256, todas da classe `beach` e nenhuma delas cópia.
- **Rótulos de objeto vazios:** 10 imagens (9 de `eroded_farmland`, 1 de `island`).

#### Como cada inconsistência é tratada (nesta ordem)

Nenhum arquivo é apagado. Um script versionado gera `exclusoes.csv` (`imagem, classe, motivo, grupo, imagem_mantida`) e o `split.json` só contém o que não está nessa lista.

1. **Remover as 224 imagens 600×600.** O pipeline assume 256×256 no tamanho do superpixel por `target_nodes` (item 1.6), nos limites em pixels (item 2.8) e nas posições usadas como feature. Redimensionar criaria imagens interpoladas, com escala de objeto diferente das demais.
2. **Remover as 10 imagens com rótulos vazios.** Não atrapalham a classificação de cena, mas violam o formato "1 a 13 rótulos" e distorcem os itens 1.3 a 1.5. Remover mantém uma única lista de imagens para tudo.
3. **Deduplicar as cópias exatas.** Manter uma imagem por grupo (o primeiro nome em ordem alfabética) e excluir as demais. Exceção: nos 2 grupos em que a classe de cena diverge (6 imagens, entre `basketball_court` e `tennis_court`), o rótulo é ambíguo e o **grupo inteiro** sai.
4. **Deduplicar as quase-duplicatas** sobre o que restou: 136 pares confirmados (pHash de 64 bits com Hamming ≤ 4 e erro médio absoluto ≤ 5 em miniatura 32×32). Mesma regra do passo 3; o par que cruza classes de cena (`farmland_1934` e `meadow_955`) sai inteiro.
5. **Gerar o split novo** (treino/validação/teste, estratificado por classe, seed fixa) sobre a lista filtrada. Com um conteúdo por imagem, o vazamento some por construção.
6. **Sortear os subsets** a partir do split total: 500 imagens por classe e 110 por classe (aninhado no de 500), para os testes iniciais. O de 110 não será necessariamente usado. Detalhes no item 1.2.

**Rótulos de objeto das cópias (proposta, a confirmar):** em 626 grupos as cópias têm a mesma classe de cena, mas rótulos de objeto diferentes (principalmente `trees`, `bare soil`, `road` e `buildings`). Proposta: ficam os rótulos da imagem mantida, sem união nem interseção. Isso não afeta a classificação de cena, só os itens 1.3 a 1.5, e mostra que os rótulos de objeto do MLRSNet têm ruído de anotação.

#### Impacto por classe

- 28 das 46 classes não perdem nenhuma imagem com as remoções por dimensão e cópia exata.
- **Só duas classes são afetadas de forma considerável:** `cloud` perde 45,6% (de 1.798 para 978: 785 cópias exatas e 35 quase-duplicatas) e `tennis_court` perde 28,1% (de 2.500 para 1.798), quase tudo por cópias exatas. Não há alternativa: são imagens repetidas, e mantê-las inflaria o treino e vazaria para o teste. As duas continuam com mais de 500 imagens, então os subsets não são afetados.
- As demais perdem menos de 10%: `terrace` (9,1%), `beach` (9,0%, pelas 600×600), `commercial_area` (8,2%) e outras abaixo de 3,5%.
- **Números finais** (depois de todas as exclusões): 2.575 imagens removidas, 106.586 no dataset filtrado (63.952 / 21.317 / 21.317). A tabela por classe e por motivo está em `data/tabelas/remocoes_por_classe.csv`, e o diagnóstico do dataset original em `data/tabelas/diagnostico_original/`.
- As quase-duplicatas se concentram em `cloud` (35), `mountain` (32) e `commercial_area` (31).

#### Verificações extras que confirmaram o plano

- **Rótulos dentro dos grupos duplicados:** 1.098 grupos com rótulos idênticos, 626 só com rótulos de objeto divergentes e 2 com classe de cena divergente. Justifica a exceção do passo 3.
- **Distribuição por classe das remoções:** resumida acima. Justifica aceitar a perda em `cloud` e `tennis_court`.
- **Critério de duplicata:** hash de bytes e de pixels coincidem. O hash perceptual achou 233 pares candidatos, 136 confirmados (0,13% do dataset); 12 pares conferidos visualmente, todos a mesma cena.
- **Sobreposição entre os conjuntos:** zero entre 600×600 e cópias. Dimensão e cópias removem 2.426 imagens (restam 106.735); com os grupos ambíguos, os rótulos vazios e as quase-duplicatas, restam cerca de 106,6 mil. O número exato sai do script.
- **Limite conhecido:** o pHash pega recompressão e pequenos deslocamentos, mas não recortes com sobreposição parcial grande. Pode restar alguma quase-duplicata entre splits.

**Critério de aceite:** refazer o inventário do item 1.1 sobre a lista filtrada e obter zero duplicatas exatas, zero vazamento, zero rótulos vazios e uma única dimensão; tabela `classe, n_original, n_removidas_por_motivo, n_final`; hash do `exclusoes.csv` no `manifest.json` (item 2.1).

#### O que dizer no TCC

- Quais inconsistências foram encontradas, a regra e a ordem de cada exclusão, e a contagem por motivo e por classe.
- Que o dataset original não foi alterado: a filtragem é uma lista de exclusão reproduzível, com script e seed.
- Que o split é próprio e por quê (o fornecido tem vazamento entre treino, validação e teste).
- Que `cloud` e `tennis_court` ficaram bem menores, por serem as classes com mais cópias, e que isso muda o balanceamento entre classes.
- Os limiares da detecção de quase-duplicatas e o limite do método (recortes com sobreposição parcial não são detectados).
- Que a comparação com números publicados sobre o MLRSNet completo é aproximada: o conjunto difere em \~2,4% e o protocolo de split é outro.

---

### 1.2 Split e subset determinísticos \[P\]

- **Pré-requisito:** a lista de exclusão do item 1.1-A. O split é gerado sobre o dataset filtrado e substitui a pasta `splits/` fornecida.
- Gerar **uma vez** um arquivo `split.json` (por imagem, estratificado por classe, seed fixa) com treino/validação/teste. Todos os experimentos leem esse mesmo arquivo.
- Os subconjuntos (500 por classe para o piloto e 110 aninhado dentro dele, ver o documento de treino e teste) ficam no próprio `split.json`, sorteados com semente sobre `sorted(glob(...))`, e não de `glob(...)[:110]`. Cada imagem mantém o conjunto (treino, validação, teste) que tem no split completo. É isso que o argumento `--subset N` lê.
- Hoje o `split_name` está fixo em `'train'` no código de geração. Passar a usar o nome do split vindo do arquivo.
- Por quê: se cada teste sortear imagens diferentes, a comparação entre RAG e E-RAG mistura o efeito do método com o efeito da amostra.

### 1.3 Rótulos de objetos do MLRSNet

- **Formato confirmado.** O MLRSNet tem 46 categorias de cena e 60 rótulos de objeto predefinidos (de 1 a 13 por imagem), entregues em arquivos .csv, sem caixas nem contagem de instâncias. Logo, "quantas vezes o avião aparece" significa o número de imagens que têm o rótulo: uma imagem com três aviões conta uma vez. Como não há caixas, a qualidade do detector só pode ser medida por presença de classe (item 3.5), não por localização.
- Contar a frequência de cada rótulo de objeto no dataset e no subset.
- Montar a matriz classe de cena × rótulo de objeto (proporção de imagens de cada cena que contêm cada rótulo).
- Critério de aceite: CSV da matriz e um gráfico de barras das frequências.

### 1.4 Classificar as 46 classes em tipos

- **Objetivo:** dar a cada uma das 46 classes de cena uma etiqueta prévia (**objeto-central**, **landscape** ou **mista**), para escrever a hipótese *antes* de ver os resultados. O cálculo usa só as anotações do MLRSNet e não depende de nenhum detector.
- **Passo 1 – separar as 60 tags de objeto em dois grupos, à mão:** "coisa discreta" (avião, navio, carro, tanque, ponte…) e "área" (grama, árvores, água, areia, neve…). Registrar a lista completa no documento. As tags ambíguas (prédios, estrada) exigem uma decisão sua, também registrada.
- **Passo 2 – para cada uma das 46 cenas, calcular a fração de imagens que têm pelo menos uma tag de coisa discreta.** Conta imagens, não objetos. Exemplo com números inventados: `harbor_port` tem 100 imagens e 85 têm a tag "navio", então a fração é 0,85; `forest` tem 110 imagens e 4 têm a tag "carro", então a fração é 0,04.
- **Passo 3 – aplicar limiares escritos antes de olhar qualquer resultado.** Sugestão: fração ≥ 0,5 é objeto-central, ≤ 0,2 é landscape, o meio é mista. **Landscape** designa cenas de área vasta, sem coisas discretas (floresta, deserto, rio, campo). O valor exato dos limiares é decisão sua e precisa estar registrado, para poder ser defendido no TCC.
- **Classificação provisória por nome da cena** (a ser confirmada ou corrigida pela fração dos passos 1 e 2): objeto-central: airplane, airport, baseball\_diamond, basketball\_court, bridge, ground\_track\_field, harbor\_port, overpass, railway\_station, shipping\_yard, stadium, storage\_tank, swimming\_pool, tennis\_court, transmission\_tower, wind\_turbine, roundabout, intersection. Landscape: bareland, beach, chaparral, cloud, desert, eroded\_farmland, farmland, forest, island, lake, meadow, mountain, river, snowberg, terrace, wetland. Mista: commercial\_area, dense\_residential\_area, sparse\_residential\_area, industrial\_area, freeway, parkway, railway, park, parking\_lot, mobile\_home\_park, golf\_course, vegetable\_greenhouse.
- Por quê: o ganho esperado do E-RAG se concentra nas classes objeto-central. Assim, o resultado por classe (etapa de treino e teste) passa a ter uma hipótese prévia: o E-RAG deve ajudar nas objeto-central e ficar neutro nas landscape.
- Critério de aceite: tabela `classe, tipo, fração_com_objeto, n_imagens` e a lista das 60 tags com o grupo de cada uma.

### 1.5 Cobertura dos detectores por rótulo de objeto (extra)

- **A cobertura é por objeto, não por cena.** Os objetos não são usados para classificar a cena, então comparar o nome da cena com o nome da classe do detector não mede o que importa. A tabela por nome de cena que serviu de primeiro palpite (DIOR 32,58% das imagens, COCO 3,90%) fica descartada.
- Mapear as 60 tags de objeto do MLRSNet para o vocabulário do COCO (80 classes) e do DIOR (20 classes), à mão e com uma tabela explícita (tag → classe equivalente, ou nenhuma).
- Contar: (a) quantas tags têm equivalente em cada detector; (b) quantas imagens têm pelo menos uma tag coberta; (c) o mesmo restrito às imagens das cenas objeto-central (item 1.4), que é o número que realmente limita o ganho do E-RAG.
- Marcar cada imagem como **coberta** (tem pelo menos uma tag que o detector consegue nomear) ou **não coberta**. Essa marcação é usada depois para fatiar os resultados de treino e teste.
- Por quê: se, por exemplo, só 15% das imagens contêm um objeto que o COCO sabe nomear, o Teste 1 não tem como mostrar ganho grande, e isso não é defeito do método. O mesmo cálculo mostra a vantagem esperada do DIOR. Tags de área (grama, água) não têm equivalente em nenhum detector, e isso é esperado.
- Critério de aceite: tabela `tag_MLRSNet, equivalente_COCO, equivalente_DIOR, n_imagens` e os percentuais das contagens (b) e (c) para cada detector.

### Tabelas da Etapa 1, recalculadas sobre o dataset filtrado

As tabelas dos itens 1.3 a 1.5 foram feitas primeiro sobre o dataset original (109.161 imagens). Depois das exclusões do item 1.1-A e do novo subset, foram **recalculadas** por `scripts/etapa1/build_tables.py` e ficam em `data/tabelas/`:

| Arquivo | Item | Conteúdo |
| --- | --- | --- |
| `cena_x_objeto.csv` | 1.3 | Por cena e tag: imagens com a tag, no total e nos subsets de 500 e 110 |
| `frequencia_tags.csv` | 1.3 | Por tag: grupo (discreta ou área), imagens e equivalentes nos detectores |
| `tabela_1_4.csv` | 1.4 | Tipo de cada cena e escala do objeto |
| `tabela_1_5.csv` | 1.5 | Mapeamento manual: tag do MLRSNet → classe do COCO e do DIOR |
| `cobertura.csv`, `cobertura_por_cena.csv` | 1.5 | Imagens com pelo menos uma tag que o detector nomeia |
| `remocoes_por_classe.csv`, `resumo_dataset.csv` | 1.1-A | O que foi excluído e o tamanho final |
| `diagnostico_original/` | 1.1 | As cinco tabelas do diagnóstico do dataset original (não recalculadas) |

**Item 1.4.** A classificação não mudou com as exclusões: 27 cenas objeto-central, 16 sem-objeto (landscape) e 3 mistas (`sparse_residential_area`, `railway` e `island`). Decisões registradas no `build_tables.py`: contam como "coisa discreta" as tags das listas estrita e ampla; `buildings`, `road`, `railway` e `trail` são ambíguas e não contam; limiares de 0,5 e 0,2.

**Item 1.5.** Das 60 tags, 16 têm equivalente no DIOR e 3 no COCO (`airplane`, `cars` → `car`, `ships` → `boat`). Quatro classes do DIOR não têm tag no MLRSNet: `chimney`, `dam`, `Expressway-Service-area` e `Expressway-toll-station`.

| Conjunto | Imagens | Cobertas pelo DIOR | Cobertas pelo COCO | DIOR, só cenas objeto-central | COCO, só cenas objeto-central |
| --- | --- | --- | --- | --- | --- |
| Dataset filtrado | 106.586 | 51,47% | 35,13% | 79,55% | 56,19% |
| Subset 500 | 23.000 | 51,02% | 34,70% | 79,31% | 55,65% |
| Subset 110 | 5.060 | 51,01% | 34,86% | 78,96% | 55,72% |

No dataset original os valores eram 51,24% (DIOR) e 35,07% (COCO). A cobertura do COCO é alta só porque `cars` aparece em um terço das imagens; em número de tags, ele nomeia 3 de 60.

### 1.6 Hipóteses de granularidade: tamanho dos objetos e `target_nodes` (extra)

- **Referência de tamanho.** Em 256×256 (65.536 px), mais `target_nodes` significa superpixels **menores**: com 50 nós, \~1.300 px (\~36 px de lado); com 150, \~440 px (\~21 px); com 250, \~260 px (\~16 px).
- **Escala do objeto.** A coluna `Object scale` da tabela do item 1.4 (pequeno: carros, containers, piscinas, navios; médio: avião, tanques, quadras, ponte; grande: aeroporto, estádio, porto, campos). É um palpite a validar, na Etapa 3, com a área das caixas realmente detectadas.
- **H1 (granularidade ideal depende da escala do objeto).** Um único valor de `target_nodes` não serve bem a objetos de tamanhos diferentes. Com 50 nós (superpixels grandes), esperamos o melhor resultado nas cenas de objeto grande (estádio, aeroporto: poucos objetos e extensos); com 250 nós (superpixels pequenos), nas cenas de objeto pequeno (carros: muitos e pequenos); com 150 nós, um ponto intermediário.
- **H2 (o ganho do E-RAG diminui quando `target_nodes` aumenta).** Com poucos nós (50), os superpixels são grandes e o RAG não consegue isolar objetos, porque cada superpixel mistura objeto e fundo; o E-RAG separa o objeto e ajuda mais. Com muitos nós (250), os superpixels são pequenos e o próprio RAG já isola boa parte dos objetos, então há menos para o E-RAG corrigir. Os dois efeitos podem aparecer juntos.
- **Cuidado 1: o objeto pode ser menor que o superpixel mesmo com 250 nós.** Um carro tem \~10×5 px (\~50 px²), contra \~260 px² do superpixel de 250 nós; isolá-lo só pela segmentação exigiria \~1.000 nós ou mais (estimativa a medir). Um resultado nulo nas cenas de objeto pequeno não refuta H1 ou H2: pode significar que a faixa testada ainda é grossa para esse objeto.
- **Cuidado 2: no E-RAG, `target_nodes` pesa menos.** O item 2.8 forma o nó-objeto a partir dos pixels da máscara, não dos superpixels inteiros, então um carro pode virar nó em qualquer `target_nodes`, desde que o detector o encontre e a caixa tenha ao menos 10 px (limite do gerador, que talvez precise baixar para objetos pequenos, como hiperparâmetro registrado). Use as estatísticas por imagem (nós-objeto por escala) para separar "o detector não achou" de "`target_nodes` foi grosso demais".
- **Registro.** Escrever H1, H2 e os critérios de confirmação **antes** da varredura. O desenho e a análise estão no documento de treino e teste (seção "Estratégia de escala").
- Critério de aceite: hipóteses e critérios registrados por escrito antes de gerar os grafos da varredura (50, 150 e 250), e a área real dos objetos por escala medida na Etapa 3.

## Etapa 2 – Mudanças no código de geração

Os itens estão em ordem de execução: primeiro a infraestrutura que impede erros silenciosos, depois a lógica do grafo, por fim conveniências. Os números entre parênteses referem-se à sua lista.

### 2.1 Manifesto de execução e checagem de pasta \[P\] (extra)

- Ao criar uma pasta de saída, gravar nela um `manifest.json` com: detector (nome e caminho dos pesos), `conf`, `target_nodes`, U²-Net (pesos), config\_id, seed (se houver augmentation), versões de `torch`, `torchvision`, `transformers`, data e hash do commit.
- Ao reutilizar uma pasta, comparar o manifesto atual com o gravado e **abortar** se divergirem (por exemplo, um `conf` diferente). Como a pasta agora é derivada do `config_id`, não é mais preciso renomear `processed` entre os testes, e um teste nunca reaproveita arquivos de outra configuração sem você perceber.
- Adicionar `--overwrite` para regerar de propósito.

### 2.2 Falhar cedo quando faltar modelo (item 3) \[P\]

- Se `u2net.pth` não existir, levantar exceção em vez de seguir com pesos aleatórios.
- Trocar `try: from u2net import U2NET except ImportError: pass` por um erro explícito. Hoje, sem o import, o initializer do Pool quebra com `NameError` e os workers reiniciam em loop, o que parece um travamento.
- Mesma regra para os pesos do detector (DIOR) e, no treino, para a tabela do CLIP: caminho inexistente ou vazio deve parar a execução com mensagem clara.
- Critério de aceite: apontar para um caminho inválido e ver a execução parar em segundos.

### 2.3 Log de falhas por imagem, com a etapa do erro (item 4) \[P\]

- Cada worker retorna `(status, caminho, etapa, mensagem)` em vez de `True/False`. Etapas: `leitura`, `detector`, `u2net`, `montagem_grafo`, `salvamento`.
- O processo principal agrega e grava `falhas.csv` (imagem, etapa, exceção, traceback resumido) e imprime, ao final, `n_ok / n_falhas / n_puladas (já existiam)`.
- Salvar cada `.pt` em arquivo temporário e usar `os.replace`, para que uma queda no meio da escrita não deixe arquivo corrompido, que seria pulado para sempre pelo `if not exists`.
- Critério de aceite: forçar uma falha (imagem corrompida) e encontrá-la em `falhas.csv` com a etapa certa.

### 2.4 Determinismo (itens 7 e 3.10) \[P\]

- `sorted(glob(...))` em todo lugar (item 7); a amostragem do subset vem do `split.json` da Etapa 1.
- Trocar `hash(str)` por `zlib.crc32(nome.encode())`. O `hash` do Python muda a cada processo, então a seed de uma mesma imagem difere entre a Fase 1 e a Fase 2. Sem augmentation não faz diferença, mas passa a importar assim que o item 2.15 for ativado.

### 2.5 Assertions no RAG (item 14)

Dentro de `build_base_rag`, logo após a segmentação:

- Rótulos contíguos: `set(np.unique(asegments)) == set(range(1, K+1))`.
- `x.shape[0] == K == g_base.number_of_nodes()`.
- `edge_index.max() < x.shape[0]` (quando houver arestas), sem self-loops, simétrico.
- `torch.isfinite(x).all()`.
- Se o DISF devolver menos nós do que o pedido, registrar o número real (não é erro, mas precisa aparecer nas estatísticas).
- Se uma assertion falhar, o erro entra no `falhas.csv` com a etapa `montagem_grafo`.

### 2.6 Interface de linha de comando e configurações (item 5)

Hoje o runner e o `dataset_parallel.py` repetem os argumentos, e a Fase 2 só roda com `--use_clip`. A interface passa a ser mínima: tudo que descreve uma configuração vem do `configs.yaml`, e a linha de comando só escolhe *qual* configuração e *quanto* do dataset.

- `--config_id` **(obrigatório).** Chave do `configs.yaml`. Se faltar ou não existir, o script para com uma mensagem pedindo para especificar e lista os IDs disponíveis.
- `--subset N` (opcional). Usa o subconjunto de N imagens por classe definido no `split.json` (500 = piloto, 110 = extra). Sem `--subset`, gera o dataset inteiro. Se N não existir no `split.json`, erro.
- `--target_nodes N` (padrão 50). Número de superpixels do DISF.
- `--conf x` (padrão 0,2). Limiar do detector. Só vale para configurações com detector; na configuração a é ignorado, com aviso.
- `--overwrite` e `--dry_run` (opcionais). O primeiro apaga e regera **só a pasta da configuração pedida**: com a configuração a, o RAG base; com uma configuração de E-RAG, só o E-RAG dela (o RAG base é preservado). O segundo imprime o plano (configuração, pastas, número de imagens, o que será pulado) sem processar nada.
- **Pastas de saída derivadas, sem argumento.** O RAG base não depende da configuração, então é gerado **uma única vez, em uma pasta global** que todas as configurações usam. Cada configuração de E-RAG guarda só os seus E-RAGs:

  ```
  data/processed/
  ├── RAG/N_{target_nodes}/           RAG base (pasta global): manifest.json, falhas.csv, RAG_*.pt
  ├── b/N_{target_nodes}/             E-RAG da configuração b: manifest.json, falhas.csv, ERAG_*.pt
  └── e/N_{target_nodes}/             E-RAG da configuração e
  ```

  - **Configuração a** (`grafo: rag`) não tem pasta própria: os grafos dela são os da pasta global `RAG/`.
  - As pastas são **independentes do `--subset`**, que só escolhe quais imagens gerar; rodar depois sem ele pula o que o piloto já gerou. Por isso o manifesto guarda o hash do `split.json` completo, e o gerador confere que cada imagem do `split_{N}.json` está no mesmo conjunto (treino, validação, teste) que tem no `split.json`.
  - Os nomes casam um a um entre as pastas: `RAG_{split}_{classe}_{imagem}.pt` e `ERAG_{split}_{classe}_{imagem}.pt` (sem o antigo sufixo `_clip`).
  - O `conf` fica só no manifesto do E-RAG: uma pasta existente com `conf` diferente aborta (item 2.1). O manifesto do RAG não tem `conf` nem detector.
  - Treino e teste usam `--target_nodes` para achar a pasta e `--subset` para escolher as imagens, pelo `split.json`.
- **O que sai da linha de comando:** `--use_clip`, `--erag`, `--detector`, `--u2net_weights`, `--clip` e afins. Tudo isso vem do `configs.yaml`, na raiz do projeto. O CLIP não é mais usado na geração (itens 2.9 e 2.10): o campo `clip` só é lido no treino.
- **Dependências entre configurações:** uma configuração de E-RAG precisa do RAG base das mesmas imagens, com o mesmo `target_nodes`. A Fase 1 roda sempre e é idempotente: gera na pasta global `RAG/` só o que ainda não existe. Regerar o RAG base com `--overwrite` avisa quais pastas de E-RAG foram derivadas dele. Configurações com `graphs_from` (h, k e l reaproveitam e; j reaproveita a) não geram nada: o script avisa qual configuração gerar.
- Valores fixos de infraestrutura (número de workers, caminhos do dataset, de `processed` e dos pesos) ficam em constantes ou no `configs.yaml`, não na linha de comando.
- **Fora da interface por enquanto:** `--augment` (item 2.15).

Exemplo do `configs.yaml`. A geração lê `grafo`, `detector`, `u2net` e `no_objeto`; o treino lê `graphs_from` e `clip`:

```yaml
a:
  descricao: RAG (baseline topológico)
  grafo: rag
b:
  descricao: COCO cru, U2-Net cru, CLIP cru
  grafo: erag
  detector: coco         # coco | dior
  u2net: cru             # cru | finetunado
  no_objeto: mascara     # mascara | caixa
  clip: cru              # usado só no treino
e:
  descricao: DIOR finetunado, U2-Net cru, CLIP cru
  grafo: erag
  detector: dior
  u2net: cru
  no_objeto: mascara
  clip: cru
h:
  descricao: como e, sem CLIP
  graphs_from: e         # não gera nada; reaproveita os grafos de e
  clip: nenhum
```

### 2.7 U²-Net: sigmoide bruto e regras de rejeição (item 1)

- Remover o min-max e usar a saída `d0` em \[0, 1\] (confirmar se o U²-Net do seu repositório já aplica o sigmoide no `d0`; a versão original aplica).
- Rejeitar o recorte quando `max(d0) < 0,5` (o U²-Net não achou objeto), quando a área da máscara for menor que X% da caixa, ou maior que Y%.
- Ao rejeitar, escolher **uma** política e registrar: descartar o objeto, ou usar a caixa inteira como máscara. Tratar X, Y e a política como hiperparâmetros.
- Contar quantas vezes cada regra dispara (vai para o CSV do item 2.12).
- Critério de aceite: nas imagens de floresta ou campo, quase nenhum objeto deve sobreviver ao filtro.

- **Valores adotados (propostas, a confirmar na Etapa 3):** limiar 0,5 sobre o `d0` (que já é um sigmoide no `u2net.py`), X = 5%, Y = 95% e política **descartar**. Ficam em `PARAMS_ERAG` (`graph_utils.py`) e entram no manifesto do E-RAG, então mudar qualquer um exige regerar a pasta. O recorte também aceita uma margem de contexto (`u2net_margem`, padrão 0): a medição que motivou o parâmetro e o que falta decidir estão na seção 4.1 do documento do U²-Net. Outros dois parâmetros do mesmo tipo, desligados por padrão: `u2net_manter_proporcao` (recorte sem deformar) e `classes_caixa_inteira` (classes de região que usam a caixa inteira, sem U²-Net). As contagens por regra aparecem no resumo da Fase 2 e vão para o CSV do item 2.12. *(Valores finais do piloto, fixados em 5 de novembro de 2026 pela inspeção visual: política `caixa_se_score` com score 0,8, margem 0,25 com manter a proporção, `classes_caixa_inteira` = [stadium], limiar e áreas sem mudança. Lista completa e motivo de cada um em `Proximos_passos.md`, passo 5, e em `Registro_de_decisoes.md`.)*

### 2.8 Nova construção do nó-objeto a partir da máscara (ideia central)

- Percorrer as caixas do maior para o menor score. Para cada uma, rodar o U²-Net no recorte e colocar a máscara limpa (maior componente conexo, buracos preenchidos) de volta nas coordenadas da imagem.
- Manter um mapa `claimed` para que dois objetos nunca disputem o mesmo pixel.
- Escrever `id_novo` no mapa de rótulos nos pixels da máscara, **subtraindo-os dos superpixels**. Depois reindexar tudo para `0..N-1`.
- Calcular as features de cada nó com os **pixels do próprio nó**. A precisão do U²-Net passa a chegar ao grafo.
- Calcular a adjacência direto do mapa de rótulos (pares de pixels vizinhos com rótulos diferentes), o que é exato e substitui a remapeação de arestas atual.
- Tratar os restos: superpixel que ficou com menos de \~30 px é fundido ao vizinho mais parecido; superpixel partido em pedaços desconexos é separado em componentes conexos.
- Salvar o mapa de rótulos final (ver 2.13).
- Testes unitários com imagens sintéticas (um quadrado de objeto sobre fundo, dois objetos sobrepostos, objeto que engole um superpixel inteiro): número de nós esperado, arestas simétricas, sem índice fora do intervalo.
- Critério de aceite: nas imagens de teste sintéticas o grafo bate com o esperado, e na inspeção visual da Etapa 3 o nó-objeto acompanha o contorno do objeto.

- **Como ficou implementado:**
  - `detectar_objetos` (detector + U²-Net) devolve as máscaras em ordem de score; `montar_mapa_erag` insere as máscaras no mapa de superpixels, e não depende de nenhum modelo; `grafo_do_mapa` calcula features e arestas a partir do mapa, e é usada **também pelo RAG**. Por isso um E-RAG sem nenhum nó-objeto é idêntico ao RAG da mesma imagem.
  - A adjacência usa vizinhança de 8 pixels, a mesma do `rag_mean_color` do skimage: o RAG novo foi comparado com o antigo em imagens reais e é igual (features e arestas).
  - Ordem dos nós: fundo primeiro (na ordem original dos superpixels), nós-objeto no fim.
  - Só os superpixels que perderam pixels para um objeto são reexaminados. Resto com menos de 30 px (`min_resto_px`) é fundido ao vizinho de cor média mais parecida, preferindo vizinhos de fundo; só entra no objeto se estiver cercado por ele. Um objeto que fica com menos de 30 px depois do `claimed` é rejeitado (contado como sobreposto).
  - `no_objeto: caixa` (configuração i) usa a caixa inteira como máscara, sem U²-Net.
  - O mapa de rótulos final continua no atributo `mask` do `.pt` até o item 2.13.
  - Testes: `python tests/test_graph_utils.py`.

### 2.9 Esquema de features do grafo (itens 2 e 16)

- Guardar as features de forma separada: `x` (8-d visual, bruto; 9-d se a `area_frac` do documento do modelo for adotada), `is_object` (N×1, 0 ou 1) e `obj_class` (N, `long`: índice da classe do detector no nó-objeto, `-1` nos nós de fundo). O vetor do CLIP **não é gravado no grafo**: é montado no `Dataset` por `tabela[obj_class]`, com zeros nos nós de fundo.
- Por quê: trocar o CLIP cru pelo finetunado, por um vetor aleatório, por rótulos embaralhados ou por zeros não exige regerar grafos; g e n compartilham o conjunto de grafos com o U²-Net finetunado; o grafo fica menor (sem 512 posições por nó) e o CLIP sai do gerador.
- O modelo aplica `BatchNorm1d` ao `x`, uma `Linear(512, d)` ao vetor do CLIP montado no `Dataset` e soma o termo de `is_object` (documento do modelo, item 3.2).
- A normalização em si (BatchNorm ou padronização com estatísticas só do treino) é **da etapa do modelo**. Na geração, basta manter as features brutas e com escala documentada.
- Documentar em um comentário no código o layout de cada tensor (índices, unidades, faixa esperada).

- **Como ficou implementado:** o layout está no comentário "LAYOUT DOS TENSORES DO GRAFO" do `graph_utils.py`. RAG e E-RAG gravam os mesmos atributos (`x` com 18 features, `is_object`, `obj_class`, `edge_index`, `edge_attr`, `y`, `name`; o mapa de rótulos fica em `masks/`); no RAG, `is_object` é zero e `obj_class` é `-1`. O `edge_attr` nunca é `None` (com zero arestas, `[0, 1]`). O `obj_class` é o índice na lista de classes do detector **incluindo** a linha `__background__` (COCO: 91 linhas; DIOR: 21), que é a mesma indexação da tabela do CLIP.

#### Escolha das features visuais do nó (estudo de 4 de outubro de 2026)

> **MUDANÇA DE MÉTODO.** O vetor visual de cada nó passou de 8 para **18 features**, no RAG e no E-RAG. Precisa constar na metodologia do TCC.

**Pergunta.** A proposta era acrescentar a fração de área do nó (`area_frac`, item 3.4 do documento do modelo). Antes de decidir, medimos essa e outras candidatas.

**Como foi medido** (`scripts/etapa1/feature_study.py`). Um substituto barato do GNN, sobre o RAG com `target_nodes` 50, no subset de 110 imagens por classe: 3.036 imagens de treino e 1.012 de validação (o teste não foi usado). Cada imagem foi resumida como no pooling do modelo (média, máximo, mínimo e desvio de cada feature sobre os nós), e um classificador linear foi treinado para a cena (46 classes) e para cada tag de objeto.

| Conjunto de features | Features por nó | Acurácia de cena (val) | Diferença | mAP de objetos (val) | Diferença |
| --- | --- | --- | --- | --- | --- |
| Base (as 8 originais) | 8 | 44,8% | — | 38,8% | — |
| Base + área | 9 | 45,0% | +0,2 | 38,9% | +0,1 |
| Base + forma | 12 | 53,8% | +9,0 | 48,8% | +10,0 |
| Base + textura | 10 | 50,6% | +5,8 | 43,1% | +4,4 |
| Base + Lab | 11 | 48,4% | +3,7 | 42,5% | +3,7 |
| Todas | 18 | 58,7% | +13,9 | 54,3% | +15,6 |
| Todas menos área | 17 | 59,4% | +14,6 | 54,5% | +15,7 |
| Todas menos forma | 14 | 51,8% | +7,0 | 46,6% | +7,8 |
| Todas menos textura | 16 | 56,7% | +12,0 | 51,9% | +13,1 |
| Todas menos Lab | 15 | 56,8% | +12,1 | 52,0% | +13,2 |

Com 1.012 imagens de validação, o erro padrão da acurácia é de cerca de 1,5 ponto: diferenças abaixo de ~3 pontos não são distinguíveis.

**Leitura.**

- **Forma** (excentricidade, solidez, extensão, proporção da caixa) é o grupo que mais ajuda: +9 pontos sozinha, e a retirada dela custa 7. Os superpixels do DISF seguem as estruturas da imagem, então a forma deles carrega informação da cena (alongados em estradas e rios, compactos em campos).
- **Textura** (média e desvio da magnitude do gradiente) vem em seguida: +5,8 sozinha. O desvio do gradiente é a feature isolada com mais informação sobre a cena.
- **Lab** ajuda menos (+3,7 sozinha, cerca de 2 pontos sobre as demais), no limite do que o estudo distingue.
- **Área: redundante no RAG.** +0,2 ponto, dentro do ruído. A média da área sobre os nós é sempre 1/N, e a distribuição dos tamanhos dos superpixels diz pouco sobre a cena.
- As posições do centroide quase não têm informação isolada; ficam porque o atributo das arestas depende delas.

**Decisão.** As 18 features: as 8 originais, mais área, forma (4), textura (2) e Lab (3). A lista, na ordem das colunas de `x`, é `FEATURES_DO_NO` em `src/utils/graph_utils.py`.

- **Por que a área entra, apesar de redundante aqui:** o estudo é sobre o RAG. No E-RAG um nó-objeto pode ocupar 30% da imagem e pesar no pooling como um nó qualquer (P7 do documento do modelo); a área é o que permite ao modelo distinguir esse caso. Custa uma coluna e, no estudo, a diferença de mantê-la ou tirá-la (0,7 ponto) está dentro do ruído.
- **Por que Lab entra:** ganho pequeno, mas consistente nas duas medidas, e custo desprezível.

**Limites, para dizer no TCC.**

- É um classificador linear sobre resumos, não o GNN: o GNN pode extrair parte dessa informação das 8 features originais e da estrutura do grafo, então o ganho real pode ser menor.
- Só o RAG foi medido. As features valem para todos os nós, de fundo e de objeto, nos dois grafos, então a comparação RAG contra E-RAG continua justa; mas o efeito no E-RAG não foi medido.
- A proporção da caixa do estudo era largura/altura; no gerador ficou lado menor/lado maior, limitada a [0, 1]. Vale repetir o estudo no servidor com `--subset 500` para confirmar com a definição final.
- O RAG deixa de ser uma réplica das 8 features do trabalho de referência. Se a comparação com esse trabalho for importante, uma execução extra só com as 8 colunas originais é possível sem regerar grafos (elas são as 8 primeiras colunas de `x`).

### 2.10 CLIP: tabela pré-computada e prompts limpos (itens 8 e 9)

- Criar um dicionário explícito `rótulo_do_detector → frase` (por exemplo `baseballfield → baseball field`, `storagetank → storage tank`, `Expressway-Service-area → expressway service area`). Escolher o artigo certo ("an airplane", não "a airplane").
- Calcular os embeddings **uma vez por classe e por variante do CLIP** (cru, finetunado) e salvar em `clip_table_{variante}.pt`, um tensor `[n_classes_do_detector, 512]` na ordem da lista de classes do detector. O `Dataset` monta o vetor de cada nó-objeto por `tabela[obj_class]`. O gerador não carrega o CLIP.
- Conferir que o template de prompt é o mesmo usado no finetuning do CLIP. Se o finetuning usou outro texto, o embedding sai fora da distribuição.
- Conferir que os testes que devem ser comparados usam o **mesmo** CLIP. Hoje o código escolhe `clip_specialized` se existir e, senão, `clip_encoder`, o que pode trocar o modelo sem aviso. A variante passa a vir do campo `clip` do `configs.yaml` e é registrada no manifesto do treino.
- Manter a normalização L2 (já está correta).

- **Como ficou implementado:** `python scripts/build_clip_table.py --detector dior --clip cru` grava `data/clip_tables/clip_table_{detector}_{variante}.pt` (o nome inclui o detector, porque a tabela segue a lista de classes dele). O arquivo guarda a tabela, a lista de classes, os prompts e o template. O template é único, `"A satellite image containing {frase}."` (o formato "só objetos" do documento do CLIP, com um único objeto), e o dicionário rótulo → frase está em `src/utils/clip_table.py`. As linhas `__background__` e `N/A` ficam zeradas.
- **Template alinhado com o fine-tuning (resolvido):** os três formatos de legenda ficam em um só lugar, `src/utils/clip_table.py` (`TEMPLATE_CENA`, `TEMPLATE_OBJETOS`, `TEMPLATE_CENA_OBJETOS`). O `scripts/finetune_clip.py` sorteia um deles por amostra, com as tags embaralhadas e limitadas a 8, e lê só as imagens de treino do `split.json`. A tabela usa o formato "só objetos", então o encoder finetunado vê no treino a forma de frase que recebe depois. Um CLIP finetunado com o script antigo (legenda única `"... of a {cena} containing {objetos}."`) não serve para a tabela: precisa ser treinado de novo. O resto do fine-tuning revisado (validação, amostrador, grupos de parâmetros) continua pendente, no documento do CLIP.

### 2.11 Controles para a comparação justa (itens 12 e ablação)

- **RAG + zeros:** RAG com 512 zeros acrescentados. Controla a diferença de dimensionalidade entre 8-d e 520-d. Vale para a linha (a) da matriz.
- **E-RAG com vetor aleatório fixo por classe de objeto detectado:** troca o embedding do CLIP por um vetor aleatório, constante para cada classe do detector. Mede se o *conteúdo semântico* do CLIP importa, ou se só saber "este nó é de tal classe" já basta.
- **Cuidado:** o vetor aleatório constante deve ser por **classe do detector**, nunca por classe de cena, porque o segundo vazaria o rótulo que o modelo tem de prever.
- **E-RAG com rótulos embaralhados:** mantém os nós-objeto e sorteia o rótulo entre as detecções. Se o resultado não piorar, o CLIP não está sendo usado. Este controle e o anterior são aplicados no `Dataset`, sobre os grafos de e, sem regerar nada.

- **Como ficou implementado** (`src/utils/clip_table.py`, para o `Dataset` do treino chamar): `carregar_tabela(modo, detector)` devolve a tabela do modo (`cru`, `finetunado`, `aleatorio`, `zeros`/`nenhum`; `embaralhado` usa a tabela do CLIP cru) e `montar_clip(obj_class, tabela)` devolve o vetor `[N, 512]`, com zeros no fundo. No modo `embaralhado`, `embaralhar_obj_class` troca o rótulo de cada nó-objeto por um sorteado entre **todas as detecções do conjunto de treino** (preserva a frequência das classes e quebra a ligação entre nó e rótulo), com sorteio fixo por imagem. **Decisão confirmada.** A ligação com o `Dataset` entra junto com o código de treino.

### 2.12 Estatísticas por imagem em CSV (item 15)

- **Intuito:** transformar "o E-RAG ajudou?" em algo medido. Se 80% das imagens terminam com zero nós-objeto, o E-RAG é praticamente o RAG e uma diferença de acurácia é ruído. Sem o CSV, você só descobre isso depois de gastar dias de treino.
- Uma linha por imagem: nome, classe de cena, n de superpixels do DISF, n de caixas acima do `conf`, n de caixas válidas (≥10 px), n de objetos rejeitados por cada regra do U²-Net, n de nós-objeto finais, fração de pixels cobertos por objetos, n total de nós, n de arestas, rótulos detectados e scores, tempo por etapa.
- Também permite responder depois: quais classes de cena geram mais objetos, se o `conf` está alto ou baixo demais, e onde o detector está inventando objetos.

- **Como ficou implementado:** cada pasta tem um `estatisticas.csv`, com uma linha por imagem gerada, escrita assim que o worker termina (modo "append": as imagens puladas mantêm a linha de quando foram geradas, e uma queda no meio não perde o que já foi escrito). O `--overwrite` apaga o arquivo junto com os grafos.
  - RAG: `imagem, classe_cena, split, n_nos, n_arestas, t_leitura, t_montagem, t_salvamento`.
  - E-RAG: as mesmas, mais `n_superpixels`, `n_caixas`, `n_caixas_validas`, `rej_nms`, `rej_limite`, `rej_sem_objeto`, `rej_area_pequena`, `rej_area_grande`, `rej_sobreposto`, `n_nos_objeto`, `frac_pixels_objeto`, `n_superpixels_partidos`, `n_restos_fundidos`, `t_detector`, `t_u2net`, e duas colunas de texto: `deteccoes` (tudo acima do `conf`, como `classe:score|...`) e `nos_objeto` (só o que virou nó, como `classe:score:área|...`).

### 2.13 O atributo `mask` (item 10)

- O RAG guarda em cada grafo o mapa de segmentos completo: 256×256 posições em `int16`, ou 128 KB por grafo. Ele é útil para construir o E-RAG e para desenhar a segmentação, mas não é feature.
- No treino, o PyG carrega e agrupa todos os atributos do `Data`. A máscara inflaria a memória e o tempo do DataLoader, e o `Batch` tentaria concatenar tensores 2-D que não têm nada a ver com nós.
- Ação: guardar os mapas de rótulos em arquivos separados (por exemplo `.npz` comprimido, em uma pasta `masks/`), fora do `.pt` que o modelo lê. O E-RAG grava o seu mapa final da mesma forma, para inspeção visual. Se preferir manter a máscara dentro do RAG, removê-la com um `transform` do dataset antes do treino.

- **Como ficou implementado:** o mapa de rótulos sai do `.pt` e vai para `masks/{mesmo nome do .pt}.npz` (`int16`, comprimido, chave `mask`), tanto no RAG quanto no E-RAG. A Fase 2 lê o mapa de superpixels do RAG desse arquivo. O `Dataset` não precisa mais remover nada.

  ```
  data/processed/RAG/N_50/
  ├── manifest.json, falhas.csv, estatisticas.csv
  ├── RAG_train_0_airplane_10.pt
  └── masks/RAG_train_0_airplane_10.npz
  ```

### 2.14 Runner (item 11)

- Usar `sys.executable` em vez de `"python"`. A string `"python"` é resolvida pelo PATH, que pode apontar para outro interpretador (outro conda env, outro venv, o Python do sistema) e assim faltarem `torch`, `disf` ou `transformers`, ou aparecerem versões diferentes das que você usou. `sys.executable` é exatamente o interpretador que está rodando o runner.
- Usar `subprocess.run(cmd, check=True)` (ou testar o `returncode`) para que uma falha do script filho apareça, em vez de o runner terminar "com sucesso".
- Repassar `sys.argv[1:]` ao script principal em vez de redefinir os argumentos. Hoje o runner e o `dataset_parallel.py` repetem o `argparse` e podem divergir; a lista de argumentos fica em um só lugar.

- **Feito** junto com o item 2.6: o runner só repassa `sys.argv[1:]`, usa `sys.executable` e devolve o código de saída do gerador.

### 2.15 Pipeline de augmentation, desligado por padrão (item 6)

- Só ativa com `--augment`. Aplicar **somente ao split de treino**; validação e teste nunca recebem augmentation.
- Uma augmentation por imagem original em uma lista pequena e explícita; o nome do arquivo carrega o índice `aug{k}`. A seed vem de `crc32` (item 2.4), e a mesma imagem aumentada é usada nas Fases 1 e 2 para a máscara do DISF alinhar com a imagem.
- Fora da interface atual: você disse que provavelmente não usará. Se for usar, acrescentar `--augment` (desligado por padrão) e garantir que a flag nunca seja aceita sem efeito, como acontece hoje.

- **Estado:** a flag `--augment` foi removida da interface no item 2.6, então não há mais flag aceita sem efeito. O manifesto grava `augment: false`. Nada mais foi implementado aqui.

### 2.16 Extras opcionais

- **NMS entre classes:** aplicar NMS independente de classe, para que a mesma região não receba duas caixas (por exemplo "boat" e "surfboard"). O `claimed` do item 2.8 já mitiga, mas o NMS reduz o número de recortes do U²-Net.
- **Limite de objetos por imagem** (top-K por score), para evitar grafos com dezenas de objetos espúrios em imagens texturizadas.
- **U²-Net em lote:** empilhar os recortes de uma imagem em um único batch.

- **Como ficou implementado:** NMS entre classes e limite de objetos existem em `PARAMS_ERAG` (`nms_iou` e `max_objetos`), **desligados por padrão** (`None`), e entram no manifesto. As contagens `rej_nms` e `rej_limite` vão para o `estatisticas.csv`. O U²-Net em lote não foi feito: é só otimização de tempo.

## Etapa 3 – Validação dos grafos gerados (antes de treinar)

Objetivo: só treinar sobre dados que passaram em checagens automáticas e visuais. Rodar a Etapa 3 para cada configuração da matriz de ablação, usando as estatísticas da Etapa 2 (item 2.12).

### 3.1 Integridade e completude \[P\]

- Ler o `falhas.csv` e o resumo final de cada configuração. Investigar toda falha, não só contá-las.
- Verificar que o conjunto de arquivos do RAG e o de cada E-RAG são **idênticos** (mesmas imagens, mesmo split). Comparar acurácias em conjuntos diferentes invalida o teste.
- Verificar que cada pasta tem um `manifest.json` coerente com a configuração pretendida.

### 3.2 Varredura de assertions no dataset inteiro (item A)

- Reexecutar sobre todos os `.pt`: rótulos contíguos, índices de aresta dentro do intervalo, ausência de self-loops, simetria, ausência de `NaN`/`inf`, `y` dentro de 0..45.
- Conectividade: número de componentes conexas por grafo e nós isolados. Um grafo derivado de segmentação deveria ser quase sempre conexo; muitos isolados indicam bug na adjacência.
- Distribuição do número de nós: o DISF pediu 50, quanto ele realmente entregou? No E-RAG, quantos nós a mais ou a menos que o RAG da mesma imagem?
- Faixas das features (RGB em 0–255, posição dentro da imagem, `obj_class` entre 0 e o número de classes do detector menos 1 nos nós-objeto e `-1` nos demais, coerente com `is_object`).
- Sanidade cruzada: quando o E-RAG não cria nenhum nó-objeto, seu grafo deve ser igual ao do RAG da mesma imagem.

### 3.3 Histograma de rótulos detectados (item B)

- Contar, por detector, quantas vezes cada classe foi detectada e mantida após o `conf`.
- No COCO, esperar rótulos espúrios como `person`, `boat`, `car` em textura. Comparar com o vocabulário do MLRSNet (tabela da Etapa 1.5).
- Separar o histograma por tipo de cena (landscape vs objeto-central): em cenas landscape, um número alto de detecções sinaliza falsos positivos.

### 3.4 Taxa de nós-objeto (item C)

- % de imagens com **zero** nós-objeto, por configuração, por classe de cena e por tipo de classe.
- % de caixas que geram um nó-objeto (o restante foi descartado por tamanho, pela regra do U²-Net ou pelo `claimed`).
- Distribuição da fração de pixels ocupada por objetos.
- Leitura: se a maioria das imagens de classes objeto-central termina sem nó-objeto, o E-RAG ≈ RAG e é preciso ajustar `conf`, as regras do U²-Net ou `target_nodes` antes de qualquer treino.

### 3.5 Concordância detector × rótulos do MLRSNet (extra)

- Para as imagens cujo rótulo de objeto tem equivalente no vocabulário do detector (Etapa 1.5), calcular se a classe correspondente foi detectada (presença, precisão e recall por rótulo).
- É uma medida barata da qualidade do detector *neste* domínio, antes e depois do finetune (a validação formal dos finetunes vem depois).

### 3.6 Inspeção visual (item D)

- Adaptar o seu script para gerar, por imagem, um painel: imagem original, bordas dos superpixels, caixas do detector com rótulo e score, máscara do U²-Net e mapa final de nós colorido, com os nós-objeto destacados.
- Amostra de cerca de 50 imagens com seed fixa: \~25 de classes objeto-central, \~15 landscape e \~10 aleatórias, mais os casos extremos do CSV (muitos objetos, zero objetos com detecções, regra de rejeição do U²-Net disparada).
- Para cada imagem, registrar: a caixa está no objeto? a máscara acompanha o contorno? o rótulo faz sentido? os superpixels vizinhos ficaram razoáveis depois da subtração?
- Salvar as marcações como CSV, para citar no TCC.

- **Como ficou implementado:** `scripts/inspect_graphs.py`. Roda o pipeline ao vivo, com o mesmo código da geração, sobre imagens do split.
  - **Interface** (`python scripts/inspect_graphs.py --subset 500`, abre em `http://127.0.0.1:7860`): escolha de imagem, `target_nodes`, detector (COCO ou DIOR), `conf`, origem do nó-objeto (U²-Net cru, finetunado ou caixa inteira), limiares e política de rejeição, NMS e limite de objetos. Mostra cinco painéis (original, superpixels do DISF, caixas do detector, saída do U²-Net, E-RAG final), a tabela de detecções com o motivo de cada rejeição e um formulário que grava as quatro perguntas acima em `data/inspecao/marcacoes.csv`, junto com as opções usadas.
  - **Lote** (`--lote --classes ... --n_por_classe N`): salva um PNG com os cinco painéis por imagem e um `deteccoes.csv` em `data/inspecao/paineis/`.

### 3.7 Escolha de `target_nodes` e `conf` (varredura)

- **`conf` (0,15, 0,3, 0,5):** varredura **só com as estatísticas dos itens 3.2 a 3.6**, sem treinar.
- **`target_nodes` (50, 150 e 250):** por serem hipóteses (H1 e H2, item 1.6), exigem treino. Rodam no piloto, com a configuração a e a melhor do E-RAG (documento de treino e teste). Antes de treinar, conferir nas estatísticas o número de nós por imagem e o de nós-objeto por escala em cada valor.
- Escolher os valores com uma regra escrita antes de olhar os números, e usar a validação (nunca o teste) para escolher.

### 3.8 Critérios de liberação

Os limiares abaixo são propostas para você ajustar e fixar por escrito.

| Critério | Proposta |
| --- | --- |
| Falhas de geração | < 0,5% das imagens, todas explicadas |
| Conjuntos RAG e E-RAG | Idênticos |
| Assertions do item 3.2 | 100% aprovadas |
| Imagens de classes objeto-central com ≥ 1 nó-objeto | Definir o mínimo aceitável (por exemplo 50%) |
| Inspeção visual (item 3.6) | ≥ 80% das imagens com máscara e rótulo aceitáveis |
| Manifesto | Presente e coerente em todas as pastas |

### 3.9 Congelar os dados

- Depois de aprovar, não mexer mais na pasta. Registrar o hash do manifesto e do `split.json` junto aos resultados de treino. Qualquer mudança posterior no código de geração exige regerar e revalidar.

## Matriz de ablação

Uma única matriz reúne as configurações e os controles. Em todas, o split, o subset e o conjunto de sementes de treino devem ser os mesmos. O detector padrão é o DIOR finetunado; o COCO cru fica só como referência (b). Os IDs foram mantidos, então não há c, d nem f.

### Configurações

| ID | Detector | U²-Net | CLIP | O que isola / por que incluir |
| --- | --- | --- | --- | --- |
| a | — | — | — | Baseline topológico (RAG) |
| b | COCO cru (referência) | cru | cru | Efeito de tudo "cru", com um detector fraco no domínio |
| e | DIOR (finetunado) | cru | cru | Efeito do finetune do detector, comparado com b |
| g | DIOR (finetunado) | finetunado | finetunado | Tudo finetunado (usa os grafos de n) |
| h | DIOR (finetunado) | cru | não | Estrutura com objetos, sem semântica. Contra a isola o efeito da estrutura; contra e isola o efeito do CLIP |
| i | DIOR (finetunado), caixa retangular como nó | não (sem U²-Net) | cru | Mede o valor real do U²-Net, que é a sua hipótese central |
| j | — (RAG) | — | 512 zeros | Controle de dimensionalidade (8-d contra 520-d) |
| k | E-RAG | cru | vetor aleatório fixo por classe do detector | Controle semântico: o CLIP importa pelo significado ou só pela identidade da classe? |
| l | E-RAG | cru | rótulos embaralhados | Controle negativo: se não piorar, o CLIP não está sendo usado |
| m | — | — | embedding global da imagem inteira | (Opcional) Linha de base forte: se um vetor global já resolve, a estrutura por objetos é dispensável. Um revisor provavelmente perguntará |
| n | DIOR (finetunado) | finetunado | cru | Efeito do finetune do U²-Net com o detector já bom; completa a cadeia e → n → g sem ficar só no "um fator por vez" |

### Ordem sugerida de execução

1. **Já possíveis, sem finetune:** a, j e b.
2. **Depois do finetune do detector validado:** e, h, i (com DIOR), k e l.
3. **Depois dos demais finetunes validados:** n, g (e m, se decidir incluir).

### Observações

- O desenho "um fator por vez" (a partir da configuração b) mede cada efeito isolado, mas não mede interações (por exemplo, U²-Net finetunado só ajuda se o detector também for bom). É por isso que sugeri n.
- Cada configuração é treinada com 3 sementes (1, 16 e 20) no piloto e nos testes finais, e com as seis (acrescentando 58, 123 e 3009) na comparação principal se sobrar tempo (ver o documento de treino e teste). A comparação usa intervalo de confiança e teste pareado; uma única execução não distingue diferenças de meio ponto percentual.

## Depois: modelo, treino, teste e finetunes

Estes itens ficam para depois da Etapa 3. Estão listados só para não se perderem.

- **Modelo:** `BatchNorm1d` (ou padronização com estatísticas só do treino) nas features visuais, `Linear(512, d)` para o CLIP e concatenação com `is_object` (item 16).
- **Treino:** mesmo split e mesmas sementes em todas as configurações; validação para escolher época e hiperparâmetros, teste usado uma única vez.
- **Avaliação:** acurácia geral e **por classe** (item 13), com a divisão landscape / objeto-central da Etapa 1.4; intervalo de confiança e teste pareado (McNemar) entre configurações. Especificar de que é a média (sementes, folds ou classes).
- **Validação dos finetunes (por último):** detector (mAP no conjunto de validação do DIOR e a concordância do item 3.5 no MLRSNet), U²-Net (IoU das máscaras contra uma amostra anotada) e CLIP (mesmo template de prompt do finetuning, recuperação texto-imagem).
- **Revisar juntos:** código do modelo, do treino e do teste, quando você enviar.
