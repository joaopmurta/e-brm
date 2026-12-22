# Números da inspeção visual (gerado por `python scripts/analise_inspecao.py --conf 0.6 --saida doc/inspecao_numeros.md`, mais a sensibilidade a 0,7 e 0,8)

Não editar à mão: regerar com o comando acima. Interpretação em `Inspecao_resultado.md`.

## Precisão das caixas de objeto por `conf` (passo 3, fora as de classe de região)

| conjunto | `conf` 0.5 | `conf` 0.6 | `conf` 0.7 | `conf` 0.8 |
|---|---|---|---|---|
| lotes 1-2 | 111/129 = 86.0% | 97/110 = 88.2% | 86/94 = 91.5% | 71/79 = 89.9% |
| lote 3 | 65/73 = 89.0% | 57/61 = 93.4% | 52/56 = 92.9% | 48/50 = 96.0% |
| lotes 1-3 | 176/202 = 87.1% | 154/171 = 90.1% | 138/150 = 92.0% | 119/129 = 92.2% |

Regra (menor `conf` em 0,6, 0,7 ou 0,8 com pelo menos 90% de caixas certas nos lotes 1 a 3): **0.6**.

## Passo 3 com `conf` 0.5

| rodada | lotes 1-2: B/C | lote 3: B/C | lotes 1-3: B/C | lotes 1-3: caixas inteiras ruins |
|---|---|---|---|---|
| m0,25 | 40/111 = 36.0% | 24/65 = 36.9% | 64/176 = 36.4% | 14/29 = 48% |
| m0,25 quadrado | 45/111 = 40.5% | 25/65 = 38.5% | 70/176 = 39.8% | 12/25 = 48% |
| m0,25 proporção | 47/111 = 42.3% | 25/65 = 38.5% | 72/176 = 40.9% | 12/23 = 52% |
| m0,50 | 44/111 = 39.6% | 24/65 = 36.9% | 68/176 = 38.6% | 11/26 = 42% |
| m0,50 proporção | 39/111 = 35.1% | 23/65 = 35.4% | 62/176 = 35.2% | 15/36 = 42% |

- lotes 1-2 (23 imagens com caixa certa): vence **m0,25 quadrado**; empate: m0,25 quadrado, m0,25 proporção; caixas inteiras ruins na vencedora: 6/16.
- lote 3 (18 imagens com caixa certa): vence **m0,25 quadrado**; empate: m0,25, m0,25 quadrado, m0,25 proporção, m0,50, m0,50 proporção; caixas inteiras ruins na vencedora: 6/9.
- lotes 1-3 (41 imagens com caixa certa): vence **m0,25 quadrado**; empate: m0,25 quadrado, m0,25 proporção; caixas inteiras ruins na vencedora: 12/25.
  - B/C de m0,25 quadrado menos m0,25: IC 95% [-1.0%, +7.1%] (reamostrando as 41 imagens; 92% das reamostras a favor de m0,25 quadrado)
  - B/C de m0,25 quadrado menos m0,25 proporção: IC 95% [-5.2%, +2.4%] (reamostrando as 41 imagens; 21% das reamostras a favor de m0,25 quadrado)
  - B/C de m0,25 quadrado menos m0,50: IC 95% [-3.0%, +6.4%] (reamostrando as 41 imagens; 65% das reamostras a favor de m0,25 quadrado)
  - B/C de m0,25 quadrado menos m0,50 proporção: IC 95% [-1.6%, +13.4%] (reamostrando as 41 imagens; 90% das reamostras a favor de m0,25 quadrado)

## Passo 3 com `conf` 0.6

| rodada | lotes 1-2: B/C | lote 3: B/C | lotes 1-3: B/C | lotes 1-3: caixas inteiras ruins |
|---|---|---|---|---|
| m0,25 | 38/97 = 39.2% | 21/57 = 36.8% | 59/154 = 38.3% | 14/29 = 48% |
| m0,25 quadrado | 41/97 = 42.3% | 22/57 = 38.6% | 63/154 = 40.9% | 12/25 = 48% |
| m0,25 proporção | 44/97 = 45.4% | 22/57 = 38.6% | 66/154 = 42.9% | 12/23 = 52% |
| m0,50 | 40/97 = 41.2% | 21/57 = 36.8% | 61/154 = 39.6% | 11/26 = 42% |
| m0,50 proporção | 36/97 = 37.1% | 20/57 = 35.1% | 56/154 = 36.4% | 15/36 = 42% |

- lotes 1-2 (23 imagens com caixa certa): vence **m0,25 proporção**; empate: m0,25 proporção; caixas inteiras ruins na vencedora: 6/14.
- lote 3 (17 imagens com caixa certa): vence **m0,25 quadrado**; empate: m0,25, m0,25 quadrado, m0,25 proporção, m0,50, m0,50 proporção; caixas inteiras ruins na vencedora: 6/9.
- lotes 1-3 (40 imagens com caixa certa): vence **m0,25 proporção**; empate: m0,25 proporção; caixas inteiras ruins na vencedora: 12/23.
  - B/C de m0,25 proporção menos m0,25: IC 95% [+0.6%, +8.4%] (reamostrando as 40 imagens; 98% das reamostras a favor de m0,25 proporção)
  - B/C de m0,25 proporção menos m0,25 quadrado: IC 95% [-1.6%, +6.3%] (reamostrando as 40 imagens; 81% das reamostras a favor de m0,25 proporção)
  - B/C de m0,25 proporção menos m0,50: IC 95% [-2.0%, +10.1%] (reamostrando as 40 imagens; 85% das reamostras a favor de m0,25 proporção)
  - B/C de m0,25 proporção menos m0,50 proporção: IC 95% [+0.0%, +16.1%] (reamostrando as 40 imagens; 97% das reamostras a favor de m0,25 proporção)

B/C por classe nos lotes 1 a 3:

| classe | m0,25 | m0,25 quadrado | m0,25 proporção | m0,50 | m0,50 proporção | lotes 1-2 / lote 3 (todas as rodadas) |
|---|---|---|---|---|---|---|
| airplane | 11/14 | 12/14 | 11/14 | 11/14 | 10/14 | 75% / 100% |
| baseball_diamond | 4/5 | 4/5 | 4/5 | 4/5 | 4/5 | 100% / 67% |
| basketball_court | 5/10 | 3/10 | 6/10 | 3/10 | 3/10 | 17% / 75% |
| bridge | 0/8 | 1/8 | 0/8 | 0/8 | 0/8 | 4% / 0% |
| harbor_port | 0/30 | 0/30 | 0/30 | 0/30 | 1/30 | 0% / 1% |
| parking_lot | 13/49 | 15/49 | 16/49 | 17/49 | 14/49 | 30% / 36% |
| storage_tank | 22/24 | 24/24 | 24/24 | 22/24 | 21/24 | 91% / 98% |
| tennis_court | 4/10 | 4/10 | 4/10 | 4/10 | 2/10 | 65% / 17% |
| wind_turbine | 0/4 | 0/4 | 1/4 | 0/4 | 1/4 | 20% / 0% |

## Passo 4: melhor representação (imagens por classe e rodada), `conf` 0.6

**lotes 1-2**

| classe | m0,25 | m0,25 quadrado | m0,25 proporção | m0,50 | m0,50 proporção |
|---|---|---|---|---|---|
| ground_track_field | máscara (sem maioria) (caixa 1, máscara 1) | máscara (sem maioria) (caixa 1, máscara 1) | máscara (sem maioria) (caixa 1, máscara 1) | máscara (sem maioria) (caixa 1, máscara 1) | máscara (sem maioria) (caixa 1, máscara 1) |
| harbor_port | nenhum nó (nenhum nó 2) | nenhum nó (nenhum nó 2) | nenhum nó (nenhum nó 2) | máscara (sem maioria) (nenhum nó 1, máscara 1) | nenhum nó (nenhum nó 2) |
| stadium | máscara (máscara 2, caixa 1) | máscara (máscara 3) | caixa (caixa 2, máscara 1) | máscara (máscara 3) | máscara (máscara 3) |

**lote 3**

| classe | m0,25 | m0,25 quadrado | m0,25 proporção | m0,50 | m0,50 proporção |
|---|---|---|---|---|---|
| airport | máscara (sem maioria) (nenhum nó 1, caixa 1) | máscara (sem maioria) (nenhum nó 1, caixa 1) | máscara (sem maioria) (nenhum nó 1, caixa 1) | máscara (sem maioria) (nenhum nó 1, caixa 1) | máscara (sem maioria) (nenhum nó 1, caixa 1) |
| ground_track_field | máscara (máscara 3) | máscara (máscara 3) | máscara (máscara 2, caixa 1) | máscara (máscara 3) | máscara (máscara 2, caixa 1) |
| harbor_port | máscara (máscara 3) | máscara (máscara 3) | máscara (máscara 2, caixa 1) | máscara (máscara 3) | máscara (sem maioria) (caixa 1, máscara 1, nenhum nó 1) |
| stadium | máscara (sem maioria) (caixa 1, máscara 1) | máscara (sem maioria) (caixa 1, máscara 1) | máscara (sem maioria) (caixa 1, máscara 1) | máscara (sem maioria) (caixa 1, máscara 1) | máscara (máscara 2) |

**lotes 1-3**

| classe | m0,25 | m0,25 quadrado | m0,25 proporção | m0,50 | m0,50 proporção |
|---|---|---|---|---|---|
| airport | máscara (sem maioria) (nenhum nó 1, caixa 1) | máscara (sem maioria) (nenhum nó 1, caixa 1) | máscara (sem maioria) (nenhum nó 1, caixa 1) | máscara (sem maioria) (nenhum nó 1, caixa 1) | máscara (sem maioria) (nenhum nó 1, caixa 1) |
| ground_track_field | máscara (máscara 4, caixa 1) | máscara (máscara 4, caixa 1) | máscara (máscara 3, caixa 2) | máscara (máscara 4, caixa 1) | máscara (máscara 3, caixa 2) |
| harbor_port | máscara (máscara 3, nenhum nó 2) | máscara (máscara 3, nenhum nó 2) | máscara (sem maioria) (nenhum nó 2, máscara 2, caixa 1) | máscara (máscara 4, nenhum nó 1) | nenhum nó (nenhum nó 3, caixa 1, máscara 1) |
| stadium | máscara (máscara 3, caixa 2) | máscara (máscara 4, caixa 1) | caixa (caixa 3, máscara 2) | máscara (máscara 4, caixa 1) | máscara (máscara 5) |

## Controles: nós-objeto errados por rodada

- lotes 1-2 (6 imagens): m0,25 0, m0,25 quadrado 0, m0,25 proporção 0, m0,50 0, m0,50 proporção 0
- lote 3 (10 imagens): m0,25 0, m0,25 quadrado 0, m0,25 proporção 0, m0,50 0, m0,50 proporção 0

## Sensibilidade: passo 3 com `conf` 0,7 e 0,8

## Passo 3 com `conf` 0.7

| rodada | lotes 1-2: B/C | lote 3: B/C | lotes 1-3: B/C | lotes 1-3: caixas inteiras ruins |
|---|---|---|---|---|
| m0,25 | 37/86 = 43.0% | 21/52 = 40.4% | 58/138 = 42.0% | 14/29 = 48% |
| m0,25 quadrado | 38/86 = 44.2% | 22/52 = 42.3% | 60/138 = 43.5% | 12/25 = 48% |
| m0,25 proporção | 42/86 = 48.8% | 22/52 = 42.3% | 64/138 = 46.4% | 12/23 = 52% |
| m0,50 | 37/86 = 43.0% | 21/52 = 40.4% | 58/138 = 42.0% | 11/26 = 42% |
| m0,50 proporção | 35/86 = 40.7% | 20/52 = 38.5% | 55/138 = 39.9% | 15/36 = 42% |

- lotes 1-2 (22 imagens com caixa certa): vence **m0,25 proporção**; empate: m0,25 proporção; caixas inteiras ruins na vencedora: 6/14.
- lote 3 (17 imagens com caixa certa): vence **m0,25 quadrado**; empate: m0,25, m0,25 quadrado, m0,25 proporção, m0,50, m0,50 proporção; caixas inteiras ruins na vencedora: 6/9.
- lotes 1-3 (39 imagens com caixa certa): vence **m0,25 proporção**; empate: m0,25 proporção; caixas inteiras ruins na vencedora: 12/23.
  - B/C de m0,25 proporção menos m0,25: IC 95% [+0.7%, +8.3%] (reamostrando as 39 imagens; 98% das reamostras a favor de m0,25 proporção)
  - B/C de m0,25 proporção menos m0,25 quadrado: IC 95% [-1.4%, +7.9%] (reamostrando as 39 imagens; 88% das reamostras a favor de m0,25 proporção)
  - B/C de m0,25 proporção menos m0,50: IC 95% [-0.8%, +11.5%] (reamostrando as 39 imagens; 93% das reamostras a favor de m0,25 proporção)
  - B/C de m0,25 proporção menos m0,50 proporção: IC 95% [-1.5%, +17.5%] (reamostrando as 39 imagens; 93% das reamostras a favor de m0,25 proporção)

## Passo 3 com `conf` 0.8

| rodada | lotes 1-2: B/C | lote 3: B/C | lotes 1-3: B/C | lotes 1-3: caixas inteiras ruins |
|---|---|---|---|---|
| m0,25 | 36/71 = 50.7% | 21/48 = 43.8% | 57/119 = 47.9% | 14/29 = 48% |
| m0,25 quadrado | 37/71 = 52.1% | 22/48 = 45.8% | 59/119 = 49.6% | 12/25 = 48% |
| m0,25 proporção | 40/71 = 56.3% | 22/48 = 45.8% | 62/119 = 52.1% | 12/23 = 52% |
| m0,50 | 36/71 = 50.7% | 21/48 = 43.8% | 57/119 = 47.9% | 11/26 = 42% |
| m0,50 proporção | 32/71 = 45.1% | 20/48 = 41.7% | 52/119 = 43.7% | 15/36 = 42% |

- lotes 1-2 (21 imagens com caixa certa): vence **m0,25 proporção**; empate: m0,25 proporção; caixas inteiras ruins na vencedora: 6/14.
- lote 3 (16 imagens com caixa certa): vence **m0,25 quadrado**; empate: m0,25, m0,25 quadrado, m0,25 proporção, m0,50, m0,50 proporção; caixas inteiras ruins na vencedora: 6/9.
- lotes 1-3 (37 imagens com caixa certa): vence **m0,25 proporção**; empate: m0,25 proporção; caixas inteiras ruins na vencedora: 12/23.
  - B/C de m0,25 proporção menos m0,25: IC 95% [+0.0%, +8.5%] (reamostrando as 37 imagens; 95% das reamostras a favor de m0,25 proporção)
  - B/C de m0,25 proporção menos m0,25 quadrado: IC 95% [-2.2%, +8.1%] (reamostrando as 37 imagens; 80% das reamostras a favor de m0,25 proporção)
  - B/C de m0,25 proporção menos m0,50: IC 95% [-1.7%, +12.0%] (reamostrando as 37 imagens; 88% das reamostras a favor de m0,25 proporção)
  - B/C de m0,25 proporção menos m0,50 proporção: IC 95% [+0.8%, +19.4%] (reamostrando as 37 imagens; 98% das reamostras a favor de m0,25 proporção)

