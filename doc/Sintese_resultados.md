# Síntese dos resultados

Atualizado em 11 de novembro de 2026. Junta, num lugar só, o que o piloto e a referência do CLIP mostraram e como
isso muda o enquadramento do trabalho. Os números vêm do `scripts/analyze.py` (pasta
`resultados/analise_brm_subset500_N50_lam1/`) e do `scripts/clip_referencia.py` (`data/validacao/clip_referencia/`).
Regras, datas e decisões: `Proximos_passos.md`, passos 8 e 9, e `Registro_de_decisoes.md`.

## 1. O E-RAG contra o CLIP sozinho

O CLIP sozinho olha a imagem inteira e classifica a cena, sem grafo. É uma referência de modelo grande: o
codificador de imagem ViT-B/32 tem cerca de 88 milhões de parâmetros e foi pré-treinado com 400 milhões de pares de
imagem e texto. O BRMv2 tem 0,3 milhão de parâmetros e nenhum pré-treino.

| Classificador | Teste do piloto (4.580) | Teste completo (21.297) |
|---|---|---|
| CLIP sem treino (zero-shot) | 47,2% | 47,7% |
| CLIP finetunado (zero-shot)¹ | 92,6% | 92,2% |
| **CLIP + camada linear (sonda), treinada no mesmo treino**² | **91,5%** | **94,0%** |
| E-RAG (i), média de 3 sementes | 86,4% | a rodar (testes finais) |
| RAG (a), média de 3 sementes | 84,8% | a rodar (testes finais) |

¹ O CLIP finetunado viu as 63.952 imagens de treino, então no piloto ele não é comparável: o piloto treina com 13.800.
² Regressão logística sobre o vetor de imagem; C escolhido na validação (C = 100, o maior da grade, então a sonda
pode estar um pouco subestimada). No piloto, a sonda usa as mesmas 13.800 imagens de treino; no completo, as 63.952.

**Comparação pareada no teste do piloto** (as mesmas 4.580 imagens):
- i − sonda: **−5,16 [−6,13; −4,21]**;
- a − sonda: −6,70 [−7,66; −5,74].

A sonda vence em todos os tipos de cena (objeto-central 91,3% contra 86,4% da i; sem objeto 92,3% contra 86,7%;
mistas 89,0% contra 83,7%).

**Onde o grafo ganha:** em poucas cenas, como parkway (+6,3 pontos) e dense_residential_area (+2,7). As maiores
perdas são railway_station (−18,0), airport (−14,5), park (−14,3), eroded_farmland (−14,0) e wetland (−12,7).

**Os dois erram em imagens diferentes** (semente 1 da i contra a sonda, 4.580 imagens): em 214 a sonda erra e a i
acerta; em 454, o contrário; em 175, as duas erram.

## 2. Como ler

- **O CLIP é uma referência de teto, não um concorrente direto.** É o contraste que a introdução já faz: modelos
  grandes "alcançam alta acurácia, mas dependem de pré-treino em larga escala e de um número elevado de parâmetros".
- **Ponto honesto para a banca: o argumento de leveza vale para o classificador, não para o pipeline.** O E-RAG roda
  um Faster R-CNN (ResNet-50 com FPN) e o DISF na geração de cada grafo. O custo de gerar um grafo E-RAG não é menor
  que o de passar a imagem pelo CLIP. Melhor ter essa resposta pronta.
- **A complementaridade abre um trabalho futuro natural:** combinar o CLIP e o E-RAG, já que em 214 imagens só o
  E-RAG acerta.

## 3. O que os objetos acrescentam a um modelo de grafos leve

Com o CLIP à frente em acurácia, a pergunta do trabalho deixa de ser "o E-RAG é o melhor classificador?". Ela passa a
ser **"o que os objetos acrescentam a um modelo de grafos leve, e por quê?"**. O protocolo de controles do piloto
responde a ela. Diferenças pareadas no teste do piloto:

**Decomposição do ganho de e − a = +5,8 pontos nas imagens com nó-objeto:**

| Parte do ganho | Comparação | Pontos (fatia com nó-objeto) |
|---|---|---|
| O objeto vira um nó delimitado e marcado | h − a | +3,20 [+1,65; +4,74] |
| Saber **qual** objeto é (qualquer código fixo por classe) | k − h | +2,40 [+1,12; +3,65] |
| O **significado** do CLIP, além da identidade | k − e | −0,21 [−0,99; +0,53], ou seja, ~0 |

**Os demais resultados do piloto:**

| Pergunta | Comparação | Teste inteiro | Leitura |
|---|---|---|---|
| O E-RAG melhora o RAG? | i − a | +1,54 [+0,87; +2,23]; +5,80 [+4,26; +7,35] nas imagens com nó-objeto | sim, onde o detector acha objeto |
| A máscara do U²-Net importa? | e − i | +0,37 [−0,15; +0,90] | não; o método fica com a caixa |
| Caixas a mais e menos certas (`conf` 0,3) ajudam? | i3 − i | −0,31 [−0,90; +0,27] | não acrescentam (a tese "menos caixas, mas certas", na forma fraca) |
| A classe certa importa? | l − e | −1,47 [−2,05; −0,90]; −4,21 nas imagens com nó-objeto | sim; rótulo errado é pior que nenhum (l − h −1,60 na fatia) |
| Um detector genérico serve? | b − a | −2,05 [−2,74; −1,35] | não; objetos errados atrapalham |
| O CLIP finetunado ajuda? | g − i | −0,32 [−0,84; +0,18] | não no piloto (o vetor é um código de classe) |
| Mais parâmetros explicam o ganho? | j − a | −0,07 [−1,00; +0,87] | não |

**A mensagem, em uma frase:** o ganho do E-RAG vem de inserir no grafo os objetos detectados com segurança e de dizer
ao grafo o que eles são. O que importa é a qualidade dos objetos, não a quantidade, a máscara ou o significado do
vetor de linguagem.

## 3b. Robustez do ganho: arquitetura, tarefa auxiliar e número de superpixels (13/11)

| Estudo | i − a no teste inteiro | i − a nas imagens com nó-objeto | Leitura |
|---|---|---|---|
| BRMv2, λ = 1, 50 nós (referência) | +1,54 [+0,87; +2,23] | +5,80 | — |
| GCN no lugar do BRMv2 | +3,99 [+3,12; +4,87] | +13,22 | o ganho não depende da arquitetura e cresce num modelo mais fraco |
| λ = 0 (sem a cabeça de objetos) | +0,84 [+0,15; +1,54] | +5,37 | o ganho não vem da tarefa auxiliar |
| 150 superpixels | +0,60 [−0,08; +1,27] | +4,29 | — |
| 250 superpixels | +1,52 [+0,84; +2,22] | +5,37 | o ganho não cai com superpixels menores (H2 não confirmada) |

O RAG melhora com mais superpixels (+0,70 com 250), e o E-RAG soma o mesmo ganho por cima: as duas coisas são complementares. A H1 (cenas de objeto pequeno ganham mais com mais nós) também não se confirmou.

## 3c. Testes finais: a, i, g e e no conjunto completo, 5 sementes (15/11)

Teste completo, 21.297 imagens; treino com 63.952; média de 5 sementes (1, 16, 58, 20, 123). Números de `resultados/analise_brm_full_N50_lam1/`.

| Configuração | Acurácia | Acurácia balanceada | Kappa | mAP de objetos |
|---|---|---|---|---|
| a (RAG) | 91,46 ± 0,09 | 91,41 | 91,26 | 92,37 |
| i (E-RAG, caixa) | 92,28 ± 0,15 | 92,24 | 92,10 | 92,62 |
| g (i + CLIP ajustado) | 92,21 ± 0,11 | 92,19 | 92,04 | 92,68 |
| e (E-RAG, máscara) | 92,35 ± 0,20 | 92,30 | 92,17 | 92,72 |

**Confirmatórias** (diferença pareada por imagem, IC 95%, Holm sobre as quatro):

| Comparação | Teste inteiro | p de Holm | Com nó-objeto | Sem nó-objeto | Sementes |
|---|---|---|---|---|---|
| i − a | **+0,82 [+0,62; +1,03]** | 0,0004 | +2,67 [+2,18; +3,15] | +0,04 | + nas 5 |
| g − a | +0,75 [+0,55; +0,96] | 0,0004 | +2,61 | −0,03 | + nas 5 |
| g − i | −0,07 [−0,21; +0,08] | 0,73 | −0,05 | −0,07 | 1 + e 4 − |
| e − i | +0,07 [−0,10; +0,23] | 0,73 | −0,16 | +0,15 | 3 + e 2 − |

**Leitura:** o ganho do E-RAG se confirma no conjunto completo e fica todo nas imagens em que o detector acha objeto (29,7% do teste). É menor que no *piloto* (+1,54) porque o RAG sobe de 84,8% para 91,5% com 4,6 vezes mais treino. O CLIP ajustado (g − i) e a máscara (e − i) não mudam nada, como no *piloto*. Por cena (i contra a, 5 sementes), o * aparece em 9 cenas, **todas a favor da i**: tennis court +7,5, basketball court +6,3, stadium +4,5, airplane +3,0, storage tank +3,0, baseball diamond +2,5, overpass +2,3, commercial area +2,1 e industrial area +1,3. A sonda do CLIP chega a 94,0% no mesmo teste.

## 3d. Teste do classificador (configuração c, *piloto*, 15/11, exploratório)

A c é o RAG mais um vetor 0/1 das classes que o detector achou na imagem (as dos nós-objeto da i), sem nó-objeto: sabe **o que** a i sabe, mas não **onde** nem o formato. Teste do *piloto*, 3 sementes; as fatias com nó-objeto são as da i.

| Comparação | Teste inteiro | Com nó-objeto | Sementes |
|---|---|---|---|
| c − a (o que, sem onde) | **+2,12 [+1,48; +2,76]** | **+6,24 [+4,82; +7,66]** | + nas 3 |
| i − a (o E-RAG) | +1,54 [+0,87; +2,23] | +5,80 [+4,26; +7,35] | + nas 3 |
| **i − c** (o que o nó acrescenta) | **−0,57 [−1,11; −0,03]** | −0,43 [−1,37; +0,48] | − nas 3 |
| e − c | −0,20 [−0,75; +0,34] | −0,61 | |
| c − h (o que, contra onde sem o que) | +1,24 [+0,64; +1,84] | +3,52 [+2,19; +4,82] | + nas 3 |

c: 86,92% ± 0,25 (a 84,80; h 85,68; i 86,35; k 86,51); 288.334 parâmetros (a + 2.688).

**Leitura (regra escrita antes):** i − c ficou dentro de ±1 ponto, e o nó-objeto não acrescenta nada à identidade das classes; a regra previa o IC passando pelo zero, e ele ficou inteiro abaixo (a c é um pouco melhor que a i no teste inteiro). Nas imagens com nó-objeto, o IC passa pelo zero. **No *piloto*, basta saber corretamente o que há na imagem:** o "onde" e o formato não acrescentam. A decomposição fica: o nó sem a classe (h − a) dá +3,20 nas imagens com nó-objeto, provavelmente por dizer que há um objeto do DIOR ali; a classe sem o nó (c − a) dá +6,24, tanto quanto ou mais que o E-RAG; somar o onde à classe (i − c) não acrescenta. "Corretamente" continua valendo: a classe errada (l − e = −4,21) e o detector genérico (b − a = −2,05) pioram. Ressalvas: é o *piloto* (13.800 imagens de treino), e o vetor vem do detector, então a c é um classificador com a precisão do detector, não um classificador treinado à parte.

## 3e. A c no conjunto completo (15/11, exploratório)

Mesmo protocolo dos finais (5 sementes, teste com 21.297 imagens), notebook 03 com `CONFIGS = ["c"]` (REF `6962b93`, 3,35 h em 2 GPUs). O vetor das classes vem da i completa (manifesto `550d6f13dce5`, o mesmo das 5 execuções da i). As comparações da c ficam **fora do Holm**: `python scripts/analyze.py --exploratorias c:a i:c` as calcula depois das quatro confirmatórias, que saíram idênticas às de antes (conferido linha a linha).

c: **92,42 ± 0,17** (acurácia balanceada 92,40; mAP de objetos 92,98 ± 0,14, o maior das cinco); 288.334 parâmetros.

| Comparação | Teste inteiro | Com nó-objeto (da i) | Sem nó-objeto | Sementes |
|---|---|---|---|---|
| c − a (o que, sem onde) | **+0,97 [+0,77; +1,17]** | +2,75 [+2,30; +3,20] | +0,21 [+0,00; +0,42] | + nas 5 |
| i − a (referência, confirmatória) | +0,82 [+0,62; +1,03] | +2,67 [+2,18; +3,15] | +0,04 | + nas 5 |
| **i − c** (o que o nó acrescenta) | **−0,14 [−0,31; +0,02]** | −0,09 [−0,41; +0,23] | −0,17 [−0,36; +0,03] | 2 − e 3 + |

**Leitura (regra escrita antes):** i − c ficou dentro de ±1 ponto e o IC passa pelo zero no teste inteiro e nas imagens com nó-objeto, exatamente o caso que a regra lê como "um classificador bastaria". **O conjunto completo confirma o *piloto***, e de forma mais limpa: lá o IC de i − c ficou inteiro abaixo de zero (a c um pouco melhor), aqui as duas não se distinguem. Por cena, c contra i tem o * em 6 das 46 cenas, em direções opostas (a favor da c: bareland, beach, harbor port e parkway; a favor da i: commercial area e stadium), o que é compatível com o acaso de 46 comparações sem correção. c contra a tem o * em 14 cenas (13 a favor da c; chaparral, −0,97, a favor da a), e 7 delas são cenas da lista de i contra a. Tabelas em `resultados/analise_brm_full_N50_lam1/por_classe_c_{a,i}.csv`.
