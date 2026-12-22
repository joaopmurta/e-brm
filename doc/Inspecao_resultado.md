# Resultado da inspeção visual (passos 3 e 4) e proposta de parâmetros para o piloto

Regras de decisão: `Proximos_passos.md`, passos 3 e 4, todas escritas antes da contagem. A parte A é o resultado final (lotes 1 a 3, noite de 4 de novembro de 2026); a parte B é o resultado parcial dos lotes 1 e 2 (tarde de 4 de novembro), que ficou como registro. Os números da parte A saem de `python scripts/analise_inspecao.py --conf 0.6 --saida doc/inspecao_numeros.md` (não editar à mão).

# Parte A. Resultado final: lotes 1 a 3 juntos

## A1. O que mudou desde o resultado parcial

Depois do relatório parcial (parte B), o usuário decidiu (regras em `Proximos_passos.md`, passo 3, escritas antes de sortear o lote 3):

- **subir o `conf`**, como decisão rígida para não incluir caixas imprecisas ou falsas. Regra: o menor valor em {0,6; 0,7; 0,8} com pelo menos 90% de caixas de objeto certas na inspeção;
- **manter a caixa inteira** (`u2net_rejeicao = caixa_se_score`), contando que a atenção do modelo dê pouco peso a esses nós;
- **repetir a inspeção num conjunto novo de imagens** (lote 3), comparar com os lotes 1 e 2 e decidir no conjunto único, com um intervalo de confiança por reamostragem das imagens.

Lote 3 (sorteado com semente 3, sem repetir imagem já vista): 18 imagens do passo 3 (2 por classe), 15 do passo 4 (3 por classe, entre as que têm caixa de região) e 10 controles (2 por classe, sem filtro). Analisado pelo Claude caixa a caixa (`data/inspecao/rodadas/anotacao_claude_caixas.csv`), com os mesmos critérios. Nos lotes 1 e 2, as caixas de score abaixo de 0,8 também foram anotadas uma a uma, para aplicar o `conf` maior.

Por que o `conf` pode ser aplicado depois da inspeção: um `conf` maior só tira as caixas de score menor e não muda o resultado das outras. As caixas de maior score escolhem os pixels primeiro, e a regra de contenção descarta a de menor score. Então os painéis gerados com 0,5 servem para qualquer `conf` maior, tirando as caixas abaixo dele.

## A2. `conf`

Fração de caixas de objeto certas no passo 3 (fora as de classe de região):

| conjunto | 0,5 | 0,6 | 0,7 | 0,8 |
|---|---|---|---|---|
| lotes 1–2 | 111/129 = 86,0% | 97/110 = 88,2% | 86/94 = 91,5% | 71/79 = 89,9% |
| lote 3 | 65/73 = 89,0% | 57/61 = 93,4% | 52/56 = 92,9% | 48/50 = 96,0% |
| **lotes 1–3** | 176/202 = 87,1% | **154/171 = 90,1%** | 138/150 = 92,0% | 119/129 = 92,2% |

- **Pela regra, `conf` = 0,6**, o menor valor com pelo menos 90%.
- **O resultado está no limite.** Com uma caixa certa a menos, 0,6 cai para 89,5% e a regra iria para 0,7.
  - Há 6 caixas de score ≥ 0,6 cuja detecção marquei como dúvida: os barcos pequenos da harbor_port 45 (#5 a #8, de 0,67 a 0,76), um barco da harbor_port 431 (#20, 0,82) e o "avião" da parking_lot 690 (#6, 0,77).
  - Se fossem erradas, ficaria 86,5% com 0,6, 89,3% com 0,7 e 91,5% com 0,8: a regra daria 0,8.
- **As decisões seguintes não mudam com 0,6, 0,7 ou 0,8** (seções A3 e A4; tabelas de 0,7 e 0,8 em `inspecao_numeros.md`). Só mudam o nível de B/C (43%, 46% e 52%) e o número de objetos.
- **Custo, medido no MLRSNet** (validação, 25 primeiras imagens de cada uma das 46 cenas, `min_size` 256; `data/validacao/detector_dior_conf/`):

| `conf` | cenas objeto-central: imagens com detecção | cenas sem objeto: imagens com detecção (falsos positivos) | F1 de presença (média das classes) | precisão | revocação |
|---|---|---|---|---|---|
| 0,5 | 59,9% | 2,2% | 0,605 | 0,762 | 0,582 |
| **0,6** | **57,0%** | 2,0% | **0,608** | **0,821** | 0,571 |
| 0,7 | 53,3% | 1,5% | 0,585 | 0,808 | 0,537 |
| 0,8 | 48,9% | 1,2% | 0,567 | 0,767 | 0,510 |

  - **0,6 tem o maior F1 de presença e a maior precisão no MLRSNet.** A inspeção e a avaliação no MLRSNet apontam para o mesmo valor.
  - **O critério do passo 7** pede pelo menos 50% das imagens objeto-central com nó-objeto. A fração com detecção é o teto da fração com nó, porque algumas caixas são rejeitadas.
    - Com 0,6 o teto é 57%.
    - Com 0,7 cai para 53%, perto do limite.
    - Com 0,8 fica abaixo de 50% já no teto.
    - **Medido depois, no teste da caixa inteira (A5):** com 0,6, a fração com nó-objeto é 46,6%, abaixo dos 50%. O usuário manteve 0,6 e tirou a cobertura das condições do passo 7 (A7).
  - **Cenas objeto-central com menos de 50% de imagens com detecção a 0,6:** vegetable_greenhouse, shipping_yard, transmission_tower, swimmimg_pool, industrial_area, airport, railway_station, commercial_area, park, roundabout e freeway. São classes sem equivalente no DIOR ou em que o objeto é pequeno.

## A3. Recorte do U²-Net (passo 3), com `conf` 0,6

| rodada | lotes 1–2 | lote 3 | **lotes 1–3** | caixas inteiras ruins (1–3) |
|---|---|---|---|---|
| margem 0,25 | 38/97 = 39,2% | 21/57 = 36,8% | 59/154 = 38,3% | 14/29 |
| margem 0,25 + recorte quadrado | 41/97 = 42,3% | 22/57 = 38,6% | 63/154 = 40,9% | 12/25 |
| **margem 0,25 + manter proporção** | 44/97 = 45,4% | 22/57 = 38,6% | **66/154 = 42,9%** | **12/23** |
| margem 0,50 | 40/97 = 41,2% | 21/57 = 36,8% | 61/154 = 39,6% | 11/26 |
| margem 0,50 + manter proporção | 36/97 = 37,1% | 20/57 = 35,1% | 56/154 = 36,4% | 15/36 |

- **Vence a margem 0,25 com manter a proporção**, por 3 caixas, sem empate (o empate da regra é de até 2). Com `conf` 0,7 e 0,8 vence a mesma, também sem empate.
- **O desempate do recorte quadrado deixou de importar.** Ele só decidia com `conf` 0,5, nos lotes 1 e 2.
- **Replicação.** No lote 3 as cinco rodadas ficam a até 2 caixas uma da outra: tudo empata, e a vencedora dos lotes 1 e 2 está no empate. Pela regra escrita antes, o resultado é **estável**. O lote 3 não contradiz os lotes 1 e 2, mas também não reforça: nele, o recorte quase não importa.
- **Intervalo de confiança** (reamostrando as 40 imagens com caixa certa, 5.000 vezes), para a diferença de B/C da vencedora contra cada outra rodada:
  - contra a margem 0,25 sem nada: [+0,6%, +8,4%], o único que não inclui o zero;
  - contra a margem 0,50 com proporção: [+0,0%, +16,1%];
  - contra o recorte quadrado: [−1,6%, +6,3%];
  - contra a margem 0,50: [−2,0%, +10,1%].
  - **Conclusão:** a escolha entre as 3 melhores rodadas não é distinguível com 40 imagens. A regra escolhe, mas a diferença é pequena.
- **As máscaras marcadas como dúvida mudam todas as rodadas quase por igual** (no lote 3, 3 ou 4 caixas por rodada). A ordem não muda.
- **Abaixo de 50% com `conf` 0,6 (42,9%) e 0,7 (46,4%).** Pela regra, registra-se que o U²-Net cru não segmenta bem estes objetos, e **e contra i é a comparação principal do piloto**. Com 0,8 seria 52,1%.

## A4. Classes de região (passo 4), na rodada vencedora, com `conf` 0,6

Imagens por representação escolhida. Conta só a imagem com caixa da classe de região de score ≥ 0,6.

| classe | lotes 1–2 | lote 3 | **lotes 1–3** | decisão |
|---|---|---|---|---|
| stadium | caixa 2, máscara 1 | caixa 1, máscara 1 | **caixa 3, máscara 2** | **caixa** (entra em `classes_caixa_inteira`) |
| groundtrackfield | caixa 1, máscara 1 | máscara 2, caixa 1 | **máscara 3, caixa 2** | máscara |
| harbor | nenhum nó 2 | máscara 2, caixa 1 | **nenhum nó 2, máscara 2, caixa 1** | sem maioria → máscara |
| airport | sem caixa | nenhum nó 1, caixa 1 | **nenhum nó 1, caixa 1** | sem maioria → máscara |
| golffield | sem caixa | sem caixa de score ≥ 0,6 | sem dado | máscara (padrão) |

- **Não é estável entre os conjuntos** em stadium e harbor:
  - **stadium:** caixa nos lotes 1 e 2, empate no lote 3.
  - **harbor:** nenhum nó nos lotes 1 e 2, máscara no lote 3. Nas marinas do lote 3 o U²-Net recorta os píeres, e nas dos lotes 1 e 2 não.
  - Pela regra escrita antes, registra-se que **a melhor representação dessas classes depende das imagens**. A decisão sai do conjunto único.
- **Com `conf` 0,7 e 0,8 a decisão é a mesma.** O harbor fica sem maioria (a harbor_port 22, com caixas de 0,57 a 0,63, sai).
- **Consequências:**
  - `classes_caixa_inteira` = [stadium];
  - nenhuma classe fica sem nó-objeto, então **o parâmetro novo e o código das "classes sem nó" não são necessários**;
  - e contra i mede máscara contra caixa em todas as classes, menos stadium.

## A5. Política de rejeição (caixas inteiras)

- **Na rodada vencedora, 12 de 23 caixas inteiras de máscara rejeitada são ruins (52%).** A regra de 3 de novembro ("mais da metade ruim → `descartar`") mandaria descartar.
- **A decisão do usuário de 4 de novembro prevalece: a caixa inteira fica (`caixa_se_score`).** Ela foi tomada depois do relatório parcial, quando a fração era 37,5% (6/16, outra rodada e `conf` 0,5). A regra de 3/11 fica registrada como **substituída por decisão do usuário**, com o número que ela daria.
- **As ruins são quase todas de objetos finos ou na diagonal:**
  - turbinas eólicas (4 imagens, todas as rodadas);
  - pontes na diagonal (bridge 1253, 1308 e 2399);
  - um ônibus na diagonal (basketball_court 2454);
  - a caixa que junta 3 carros (parking_lot 546);
  - um carro na diagonal (parking_lot 924);
  - barcos.
- **As boas são caixas justas em objetos alinhados:** tanques, carros e quadras.
- **No modelo:** o nó de caixa inteira tem extensão e solidez perto de 1 (features 10 e 11), o que permite à atenção reconhecê-lo. O `estatisticas.csv` de cada geração conta `n_caixa_inteira` por imagem, para ver se as configurações com muitas caixas inteiras rendem menos.

**Teste da caixa inteira (5 de novembro de 2026, pedido do usuário; regra escrita antes, em `Proximos_passos.md`; números em `data/validacao/caixa_inteira/resultado.md`).**
- **Amostra:** 324 imagens de validação das cenas objeto-central, com os parâmetros propostos.
- **Os objetos cuja máscara é rejeitada são "fundo com rótulo".**
  - A caixa reconhece a classe só 4,2 pontos melhor que o anel de fundo em volta (87,6% contra 83,5%, 117 objetos de 4 classes).
  - Nos objetos com máscara aceita, a máscara supera o fundo por 8,5 pontos.
  - Com forma e tamanho, a máscara reconhece a classe 7,6 pontos melhor que a caixa (78,1% contra 70,5%).
  - **A intuição do usuário se confirma:** a caixa de um objeto que o U²-Net não separa do fundo não carrega informação visual do objeto.
- **Descartar custa caro:** 41,6% dos nós-objeto, e as imagens objeto-central com nó-objeto caem de 46,6% para 32,7%.
- **Pela regra escrita antes, a caixa inteira fica.** Ela entra no grafo pelo rótulo (o vetor do CLIP da classe), não pela aparência.
- **Coerente com a decisão do `conf` (A7):** a caixa inteira só entra com score ≥ 0,8, então é um objeto provavelmente real. O critério para um objeto entrar é ser real, não ter máscara.

## A6. Duplicatas, controles e estabilidade por classe

- **Duplicatas:** nenhuma nos 3 lotes. Os pares de classes diferentes no mesmo objeto (ship e vehicle no mesmo carro, na parking_lot 2396) tiveram a segunda caixa rejeitada. `nms_iou` fica desligado.
- **Controles:** nenhum nó-objeto falso nas 16 imagens (6 dos lotes 1–2, 10 do lote 3), em nenhuma rodada.
  - A dense_residential_area 1317 teve 6 caixas de carro, todas rejeitadas por serem pequenas.
  - A shipping_yard 2325 teve 3 caixas inteiras em carros de verdade, que não são erro.
- **Áreas mínima e máxima e IoU mínimo:** nenhuma regra rejeitou 3 máscaras boas ou mais. Ficam como estão.
- **B/C por classe**, lotes 1–2 contra lote 3 (somando as 5 rodadas, `conf` 0,6). É a resposta à pergunta "o resultado depende das imagens?":

| comportamento | classes (lotes 1–2 / lote 3) |
|---|---|
| estável e bom | storage_tank (91% / 98%), airplane (75% / 100%), baseball_diamond (100% / 67%) |
| estável e médio | parking_lot (30% / 36%) |
| estável e ruim | bridge (4% / 0%), harbor_port (0% / 1%, navios pequenos demais), wind_turbine (20% / 0%) |
| **depende da imagem** | basketball_court (17% / 75%), tennis_court (65% / 17%) |

- **O que explica as quadras:**
  - **basketball_court:** nos lotes 1 e 2, quadras apagadas ou sob sombra; no lote 3, quadras com contraste.
  - **tennis_court:** no lote 3, os carros da rua (caixas certas e pequenas) entram em C e baixam a fração.

## A7. Proposta de `PARAMS_ERAG` para o piloto

| parâmetro | hoje no código | proposta |
|---|---|---|
| `conf` do DIOR (`CONF_DO_DETECTOR`) | 0,5 | **0,6** (regra; 0,7 e 0,8 dão as mesmas decisões) |
| `detector_min_size` | 256 | igual |
| `u2net_margem` | 0,0 | **0,25** |
| `u2net_manter_proporcao` | False | **True** |
| `u2net_recorte_quadrado` | False | False |
| `classes_caixa_inteira` | groundtrackfield, harbor, stadium | **stadium** |
| `u2net_rejeicao` / `score_min` | `caixa_se_score` / 0,8 | igual (decisão do usuário; a regra de 3/11 daria `descartar`) |
| `u2net_limiar`, `u2net_area_min`, `u2net_area_max`, `u2net_iou_min` | 0,5 / 0,05 / 0,95 / 0,5 | igual |
| `u2net_mascara_na_margem`, `contencao_mesma_classe`, `min_resto_px`, `min_fracao_restante` | sim / 0,8 / 30 / 0,5 | igual (não avaliados à parte) |
| `nms_iou`, `max_objetos` | None | igual |

Não precisa de código novo.
- **A regra dá 0,6**, no limite.
- **O MLRSNet confirma 0,6:** é o de maior F1 e de maior precisão. O teto de 57% de imagens objeto-central com detecção fica acima dos 50% do passo 7, mas a fração com nó-objeto, medida depois no teste da caixa inteira, é 46,6%.
- **Com 0,7 ou 0,8**, a fração cairia mais.

**Decisão do usuário (5 de novembro de 2026): `conf` 0,6, e a proposta inteira desta seção vale.** Fixada no código no commit `951f6ff`.
- **A cobertura deixa de ser condição.** O critério do passo 7 (pelo menos 50% das imagens objeto-central com nó-objeto; se falhar, baixar o `conf`) foi revisto depois de ver os 46,6%, e fica registrado como desvio.
- **Motivo, nas palavras do usuário:** menos caixas, mas caixas reais (mais provavelmente). O E-RAG não é "todos os objetos da imagem precisam contribuir", e sim "os objetos identificáveis, provavelmente, irão contribuir".
- **Leitura no piloto:** a imagem sem nó-objeto tem o grafo igual ao do RAG. O efeito do E-RAG é lido também só nas imagens com nó-objeto (`acc_com_nos_objeto`, no `scripts/test.py`).
- **O COCO (config b) fica com 0,15**, escolhido pelo maior F1 de presença (`Detector.md`).
  - O DIOR a 0,6 também tem o maior F1 entre 0,5 e 0,8, na mesma amostra. Na avaliação de outubro, em outra amostra, 0,3 e 0,5 empataram (0,594 e 0,588), e 0,6 não foi medido.
  - Os dois detectores ficam, então, perto do ponto de maior F1, e a comparação b contra e é sobretudo entre detectores.
  - O COCO a 0,15 põe caixas falsas (no teste de fumaça: carros numa meadow e numa quadra de tênis). É o comportamento do detector genérico que a config b representa.

# Parte B. Resultado parcial: lotes 1 e 2 (tarde de 4 de novembro de 2026)

A proposta desta parte foi substituída pela parte A. Fica como registro do que foi visto e decidido antes do lote 3.

## Quem anotou e onde estão os dados

- **Análise:** feita pelo Claude, a pedido do usuário, nas 30 imagens da inspeção (passo 3 nos lotes 1 e 2, controles e passo 4), olhando o painel e a ficha ampliada de cada imagem nas 5 rodadas. O usuário tinha anotado parte do passo 3; essa anotação e um teste cego de concordância estão guardados em `data/inspecao/rodadas/registro/` (seção 9).
- **Planilha com a análise:** `data/inspecao/rodadas/analise_claude.xlsx`, gerada por `python scripts/planilha_inspecao.py --anotacao claude` a partir de `data/inspecao/rodadas/anotacao_claude.csv`. Os resumos da planilha aplicam as regras por fórmula; os números abaixo são os mesmos.
- **Imagens:**
  - lote 1: 20 imagens do passo 3, sorteadas com semente 0, mais 6 de controle e 15 do passo 4;
  - lote 2: 10 imagens do passo 3, sorteadas em 4 de novembro com `scripts/sortear_imagens_inspecao.py`.
  - Das 30 imagens do passo 3, 24 têm caixas; nelas há 111 caixas certas (C).
- **Critérios usados nos casos de fronteira** (marcados com "dúvida" na planilha):
  - **Máscara boa:** cobre uns 2/3 do objeto ou mais, e quase nada fora dele.
  - **Caixa inteira ruim:** o objeto ocupa menos da metade da caixa (objeto na diagonal, fino ou pequeno), ou a caixa pega outro objeto.
  - **C exige a classe certa:** "ship" sobre um carro não entra.
  - **Classes de região fora de C:** caixas de groundtrackfield, harbor e stadium não entram em C no passo 3.

## 1. Proposta de parâmetros

| parâmetro | hoje | proposta | de onde vem |
|---|---|---|---|
| detector, `conf`, `detector_min_size` | DIOR, 0,5, 256 | igual | seção 6 |
| `u2net_margem` | 0,0 | **0,25** | seção 2 |
| `u2net_manter_proporcao` | False | False | seção 2 |
| `u2net_recorte_quadrado` | False | **True** | seção 2 |
| `u2net_limiar`, `u2net_area_min`, `u2net_area_max`, `u2net_iou_min` | 0,5 / 0,05 / 0,95 / 0,5 | igual | seção 7 |
| `u2net_rejeicao` (`score_min`) | `caixa_se_score` (0,8) | igual | seção 3 |
| `classes_caixa_inteira` | groundtrackfield, harbor, stadium | **nenhuma** | seção 4 |
| classes sem nó-objeto (parâmetro novo) | não existe | **harbor** | seção 4 |
| `contencao_mesma_classe`, `min_resto_px`, `min_fracao_restante` | 0,8 / 30 / 0,5 | igual | não avaliados à parte |
| `nms_iou`, `max_objetos` | None | igual | seção 5 |

O parâmetro "classes sem nó-objeto" exige código novo em `graph_utils.py` (as caixas dessas classes são ignoradas antes do U²-Net), com teste.

Proposta: aplicá-lo a todas as configurações que usam o detector (b, e, i, ...), para que a comparação e contra i não seja confundida pelo porto.

## 2. Recorte do U²-Net (passo 3)

Regra: vence a maior B/C somada. Em empate de até 2 caixas, vence a de menor margem e sem manter a proporção.

| rodada | B/C | caixas inteiras ruins |
|---|---|---|
| margem 0,25 | 40/111 = 36,0% | 8/19 |
| **margem 0,25 + recorte quadrado** | **45/111 = 40,5%** | **6/16** |
| margem 0,25 + manter proporção | 47/111 = 42,3% | 6/14 |
| margem 0,50 | 44/111 = 39,6% | 5/17 |
| margem 0,50 + manter proporção | 39/111 = 35,1% | 7/24 |

- **Empate:** a maior é a margem 0,25 com proporção (47). A margem 0,25 com quadrado (45) fica a 2 caixas e empata. A margem 0,50 (44) fica a 3 e sai.
- **Desempate:** as duas têm a mesma margem. Pela letra da regra, vence a que não liga `u2net_manter_proporcao`, ou seja, a do **recorte quadrado**.
  - O quadrado também evita a deformação, só que com pixels da própria imagem no lugar da faixa de preenchimento.
  - Se o quadrado contasse como "manter a proporção", a regra não desempataria, e o natural seria a maior B/C: a de proporção.
- **Sensibilidade às dúvidas:** se as máscaras marcadas como dúvida forem consideradas ruins, a ordem muda:
  - margem 0,25 com proporção cai para 43;
  - margem 0,25 com quadrado cai para 44;
  - margem 0,50 fica em 44.
  - Nesse caso o quadrado vence pelas duas leituras do desempate. Ele vence em 3 das 4 combinações (dúvidas boas ou ruins, e as duas leituras do desempate) e empata na quarta. Por isso é a proposta.
- **Abaixo de 50% em todas as rodadas.**
  - Sem harbor_port, onde 18 navios de menos de 10 px são descartados antes do U²-Net, a rodada do quadrado fica em 45/93 = 48,4%.
  - Pela regra, registra-se que o U²-Net cru não segmenta bem estes objetos; a geração segue, e **a comparação e contra i passa a ser a mais importante do piloto**.

B/C por classe:

| classe | m0,25 | m0,25 quadrado | m0,25 proporção | m0,50 | m0,50 proporção |
|---|---|---|---|---|---|
| airplane | 9/12 | 10/12 | 9/12 | 9/12 | 8/12 |
| baseball_diamond | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| basketball_court | 2/6 | 0/6 | 3/6 | 0/6 | 0/6 |
| bridge | 0/5 | 1/5 | 0/5 | 0/5 | 0/5 |
| harbor_port | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 |
| parking_lot | 11/47 | 15/47 | 15/47 | 18/47 | 16/47 |
| storage_tank | 13/14 | 14/14 | 14/14 | 12/14 | 11/14 |
| tennis_court | 3/5 | 3/5 | 3/5 | 3/5 | 1/5 |
| wind_turbine | 0/2 | 0/2 | 1/2 | 0/2 | 1/2 |

Leitura por tipo de objeto:
- **Funcionam bem:** objetos compactos e com contraste (tanques, aviões, campos de beisebol). As rodadas pouco diferem.
- **Carros (estacionamentos):** a margem 0,25 sem nada é a pior, e as outras ficam próximas.
- **Quadras:** o recorte grande (margem 0,50) junta quadras vizinhas na mesma máscara.
- **Falham:** pontes e turbinas eólicas falham quase sempre, por serem finas ou terem pouco contraste. Os navios dos portos são pequenos demais.

## 3. Política de rejeição

Regra: na rodada vencedora, se mais da metade das caixas inteiras de máscara rejeitada for ruim, `u2net_rejeicao` passa a `descartar`.

- **Resultado na margem 0,25 com quadrado:** 6 de 16 são ruins (37,5%). **Fica `caixa_se_score`.**
  - As ruins são de objetos na diagonal ou finos: turbinas, a passarela da bridge 1253, a caixa de 3 carros e um carro na diagonal no parking_lot 546, e os barcos do harbor_port 1943.
  - As boas são caixas justas em objetos alinhados: quadras e carros paralelos à caixa.
- **Na outra candidata (margem 0,25 com proporção):** 6 de 14 (42,9%). O resultado é o mesmo.
- **Esta é a decisão mais sensível ao critério.**
  - A anotação parcial do usuário marcava como ruim quase toda caixa inteira de carro ou avião: 11 de 12 na margem 0,25, contra 4 de 12 com o critério acima.
  - Com aquele critério, a regra daria `descartar`.
  - A config i (caixa inteira para todos os objetos) continua na matriz e mede o efeito da caixa de qualquer jeito.

## 4. Classes de região (passo 4)

Regra: por classe, na rodada vencedora do passo 3, vence a representação escolhida em 2 das 3 imagens. Sem maioria, fica a máscara.

| imagem | m0,25 | **m0,25 quadrado** | m0,25 proporção | m0,50 | m0,50 proporção |
|---|---|---|---|---|---|
| ground_track_field 16 | caixa | caixa | caixa | caixa | caixa |
| ground_track_field 969 | máscara | máscara | máscara | máscara | máscara |
| stadium 1081 | máscara | máscara | caixa | máscara | máscara |
| stadium 1972 | caixa | máscara | caixa | máscara | máscara |
| stadium 831 | máscara | máscara | máscara | máscara | máscara |
| harbor_port 1743 | nenhum nó | nenhum nó | nenhum nó | nenhum nó | nenhum nó |
| harbor_port 526 | nenhum nó | nenhum nó | nenhum nó | máscara | nenhum nó |

Imagens sem objeto de região, que não contam: ground_track_field 2254 (o detector achou duas quadras de basquete), harbor_port 655, as 3 de airport e as 3 de golf_course (nenhuma detecção a 0,5).

Na margem 0,25 com quadrado:
- **groundtrackfield:** 1 a 1, sem maioria → **máscara**. Sai de `classes_caixa_inteira`.
  - Na 16, a máscara pega o gramado e não a pista. Na 969, cobre pista e campo.
- **stadium:** 3 de 3 → **máscara**. Sai de `classes_caixa_inteira`.
  - Atenção: na margem 0,25 com proporção daria caixa, 2 de 3.
- **harbor:** 2 de 2 → **nenhum nó**.
  - O U²-Net não recorta o píer em nenhuma rodada (sem objeto, fora da caixa ou máscara grande).
  - As caixas de porto se sobrepõem e são quase só água e barcos.
  - Os barcos dentro delas ficam sem nó, por serem pequenos ou estarem sobrepostos à caixa do porto.
- **airport e golffield:** sem dado (nenhuma detecção nas 6 imagens). Ficam como as demais classes: máscara.

Consequência: com `classes_caixa_inteira` vazia, a configuração e passa a ser máscara em todas as classes, o "e puro" que a decisão de 23 de outubro deixava como opção. **e contra i passa a medir máscara contra caixa em todos os objetos.**

## 5. Duplicatas e NMS

- **Nenhuma duplicata** nas 30 imagens: nenhum objeto virou dois nós-objeto em rodada nenhuma.
- **Pares de classes diferentes no mesmo objeto (IoU acima de 0,5):**
  - nas 41 imagens do lote 1, nenhum;
  - no lote 2, dois na parking_lot 2396 (ship e vehicle no mesmo carro). Nos dois, a segunda caixa foi rejeitada por sobreposição.
- **`nms_iou` fica desligado.**

## 6. `conf`

- **Objetos óbvios sem caixa a 0,5:** a tennis_court 1076 (8 quadras, 2 detectadas), a baseball_diamond 17 (2 campos sem caixa), carros nos estacionamentos e as quadras sob árvores da basketball_court 964.
- **O que 0,3 acrescentaria nas 36 imagens do passo 3 e dos controles:** 51 caixas.
  - 39 são veículos e navios, quase todos pequenos demais para o U²-Net.
  - 4 são caixas de porto.
  - Recupera só 5 objetos óbvios: 3 quadras de tênis, 1 campo de beisebol e 1 quadra de basquete.
  - Põe falsos positivos em cenas sem objeto: stadium e groundtrackfield numa piscina (swimmimg_pool 212), uma represa na bridge 1164 e mais um veículo na dense_residential_area 1089.
- **Proposta: manter 0,5.** O ganho é pequeno, e o custo é justamente o tipo de nó-objeto falso que os controles medem. O 0,5 já tinha sido escolhido pela regra do F1 de presença (`Detector.md`).

## 7. Áreas mínima e máxima e IoU mínimo

- Nenhuma dessas regras rejeitou 3 máscaras boas ou mais.
- As rejeições vistas foram de máscaras de fato ruins: só uma pá da turbina, só o círculo central da quadra, saída saturada em todo o recorte, ou duas quadras juntas.
- **Ficam como estão.**

## 8. Controles

- Nas 6 imagens de controle (chaparral, meadow e dense_residential_area), em todas as rodadas, **nenhum nó-objeto falso**.
- A dense_residential_area 1089 teve 5 caixas de veículo, todas rejeitadas. As outras 5 imagens não tiveram detecção.

## 9. Teste de concordância (registro)

**Teste cego** em storage_tank e tennis_court, que o usuário ainda não tinha contado. O C dessas duas o Claude já tinha visto.
- Nas 20 linhas, os dois julgaram igual todas as máscaras.
- As diferenças nos números vieram de definição: o usuário somava as caixas inteiras ao B e contava a caixa de classe de região no C.
- A única diferença de julgamento foi sobre as 2 caixas inteiras da tennis_court 1894 (margem 0,50 com proporção): boas para o usuário, ruins para o Claude.

**Nas classes que o usuário anotou antes** (não cegas para o Claude):
- A maior diferença foi o critério de caixa inteira ruim (seção 3).
- Arquivos em `data/inspecao/rodadas/registro/`: a planilha do usuário antes da comparação, a anotação do Claude e as divergências do teste cego.

## 10. Limitações para o TCC

- O U²-Net cru fica abaixo de 50% de máscaras boas em todas as configurações de recorte (seção 2).
- Objetos finos ou pequenos quase nunca viram máscara: pontes, turbinas, navios de porto e carros menores que 10 px.
- A regra de contenção guarda a caixa de maior score, mesmo quando ela é a menor. Na bridge 215, ficou a caixa com 1/3 da ponte. Na bridge 1253, a caixa grande das duas pontes caiu porque a passarela está dentro dela.
- O detector chama carro de "ship" em estacionamentos (8 de 15 caixas na parking_lot 2396). O nó-objeto fica com a classe errada.
- A inspeção é pequena: 24 imagens com caixas e 111 caixas certas. As diferenças entre rodadas são de poucas caixas.
- Quem anotou: o Claude, com conferência do usuário em um teste cego.

## 11. O que o usuário decide antes de fixar o `PARAMS_ERAG`

1. **Desempate:** o recorte quadrado conta como "sem manter a proporção"? A proposta usa que sim. Senão, o empate cai para a margem 0,25 com proporção, e o stadium vira caixa.
2. **Critério de caixa inteira ruim** (seção 3): com o critério da proposta, `caixa_se_score` fica. Com "toda caixa inteira é ruim", passa a `descartar`.
3. **harbor sem nó-objeto em todas as configurações** (código novo).
4. **`conf` 0,5 mantido.**
