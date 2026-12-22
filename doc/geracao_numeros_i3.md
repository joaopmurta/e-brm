# Conferência da geração do piloto

Gerado por `python scripts/conferir_geracao.py numeros` a partir do `estatisticas.csv` de cada pasta (não editar à mão). Critérios em `Proximos_passos.md`, passo 7.

## Configuração i

- Imagens: 23000; com pelo menos um nó-objeto: 6865/23000 = 29.8%.

| tipo de cena | train | validation | test | todos |
|---|---|---|---|---|
| mista | 85/900 = 9.4% | 35/300 = 11.7% | 31/300 = 10.3% | 151/1500 = 10.1% |
| objeto-central | 3917/8100 = 48.4% | 1313/2700 = 48.6% | 1326/2700 = 49.1% | 6556/13500 = 48.6% |
| sem-objeto | 91/4800 = 1.9% | 30/1600 = 1.9% | 37/1600 = 2.3% | 158/8000 = 2.0% |

- **Conferência do passo 7** (objeto-central, validação): 48.6%, contra 46.6% no teste da caixa inteira; limite de defeito 40% → ok.
- Cenas objeto-central, da menor para a maior fração com nó-objeto: vegetable_greenhouse 3%, transmission_tower 4%, industrial_area 5%, shipping_yard 8%, commercial_area 9%, dense_residential_area 11%, park 15%, roundabout 17%, swimmimg_pool 18%, railway_station 24%, airport 27%, mobile_home_park 35%, parkway 38%, intersection 39%, overpass 48%, freeway 54%, basketball_court 66%, bridge 71%, harbor_port 74%, stadium 87%, tennis_court 87%, ground_track_field 90%, wind_turbine 93%, baseball_diamond 96%, parking_lot 97%, airplane 98%, storage_tank 99%.
- Cenas sem objeto com mais nó-objeto (falsos positivos prováveis): golf_course 10.8%, meadow 7.8%, lake 3.2%, snowberg 1.6%, beach 1.2%, river 1.2%.
- Grafos com um nó-objeto de mais de 90% dos pixels: 48/23000 = 0.2% (classe do detector / cena: groundtrackfield / ground_track_field 28, stadium / stadium 14, stadium / ground_track_field 3, airplane / airplane 2, golffield / golf_course 1); grafos com menos de 10 nós: 6/23000 = 0.0%.
- Nós-objeto: 21517 (por imagem com objeto: mediana 1, máximo 49); caixas inteiras na detecção: 23010.
- Classes que viraram nó-objeto: vehicle 7075, storagetank 5934, ship 1533, tenniscourt 1357, harbor 922, airplane 851, baseballfield 702, basketballcourt 647, groundtrackfield 606, windmill 500, stadium 394, bridge 375, overpass 319, airport 102, trainstation 67, dam 47, chimney 34, golffield 31, Expressway-Service-area 17, Expressway-toll-station 4.
- Imagens de teste vistas na inspeção presentes nesta pasta: 20 de 20.
- Tempo médio por imagem, num worker: detector 0.060 s, u2net 0.000 s, montagem 0.144 s; 11.5 KB por grafo.

## Configuração i3

- Imagens: 23000; com pelo menos um nó-objeto: 8513/23000 = 37.0%.

| tipo de cena | train | validation | test | todos |
|---|---|---|---|---|
| mista | 168/900 = 18.7% | 63/300 = 21.0% | 54/300 = 18.0% | 285/1500 = 19.0% |
| objeto-central | 4686/8100 = 57.9% | 1571/2700 = 58.2% | 1579/2700 = 58.5% | 7836/13500 = 58.0% |
| sem-objeto | 227/4800 = 4.7% | 75/1600 = 4.7% | 90/1600 = 5.6% | 392/8000 = 4.9% |

- **Conferência do passo 7** (objeto-central, validação): 58.2%, contra 46.6% no teste da caixa inteira; limite de defeito 40% → ok.
- Cenas objeto-central, da menor para a maior fração com nó-objeto: transmission_tower 6%, vegetable_greenhouse 9%, industrial_area 11%, commercial_area 20%, dense_residential_area 21%, shipping_yard 22%, swimmimg_pool 28%, park 28%, roundabout 35%, airport 42%, mobile_home_park 47%, railway_station 50%, intersection 50%, parkway 50%, freeway 60%, overpass 73%, basketball_court 75%, harbor_port 85%, bridge 86%, stadium 92%, tennis_court 93%, ground_track_field 94%, wind_turbine 96%, baseball_diamond 98%, parking_lot 98%, airplane 99%, storage_tank 100%.
- Cenas sem objeto com mais nó-objeto (falsos positivos prováveis): golf_course 26.0%, meadow 12.2%, lake 9.2%, snowberg 5.4%, desert 4.4%, mountain 4.4%.
- Grafos com um nó-objeto de mais de 90% dos pixels: 58/23000 = 0.3% (classe do detector / cena: groundtrackfield / ground_track_field 30, stadium / stadium 14, bridge / bridge 4, stadium / ground_track_field 3, golffield / golf_course 3, airplane / airplane 2); grafos com menos de 10 nós: 6/23000 = 0.0%.
- Nós-objeto: 26891 (por imagem com objeto: mediana 1, máximo 51); caixas inteiras na detecção: 30566.
- Classes que viraram nó-objeto: vehicle 9463, storagetank 6376, ship 1884, tenniscourt 1602, harbor 1326, airplane 907, baseballfield 826, basketballcourt 780, groundtrackfield 737, bridge 643, overpass 601, windmill 594, stadium 491, trainstation 166, airport 164, dam 118, golffield 103, chimney 53, Expressway-Service-area 48, Expressway-toll-station 9.
- Imagens de teste vistas na inspeção presentes nesta pasta: 20 de 20.
- Tempo médio por imagem, num worker: detector 0.068 s, u2net 0.000 s, montagem 0.164 s; 11.5 KB por grafo.


## Composição dos nós-objeto (caixa inteira contra máscara)

Pelos grafos: nó-objeto com solidez e extensão ≥ 0,99 conta como retângulo (caixa inteira). `python scripts/conferir_geracao.py composicao`.

| configuração | nós-objeto | retângulos | máscaras |
|---|---|---|---|
| i | 21517 | 19452/21517 = 90.4% | 2065/21517 = 9.6% |
| i3 | 26891 | 23956/26891 = 89.1% | 2935/26891 = 10.9% |

- **i**, retângulos por classe (as 12 com mais nós): vehicle 90% de 7075, storagetank 96% de 5934, ship 82% de 1533, tenniscourt 83% de 1357, harbor 59% de 922, airplane 97% de 851, baseballfield 99% de 702, basketballcourt 81% de 647, groundtrackfield 98% de 606, windmill 99% de 500, stadium 92% de 394, bridge 97% de 375.
- **i3**, retângulos por classe (as 12 com mais nós): vehicle 89% de 9463, storagetank 95% de 6376, ship 82% de 1884, tenniscourt 82% de 1602, harbor 59% de 1326, airplane 96% de 907, baseballfield 98% de 826, basketballcourt 81% de 780, groundtrackfield 97% de 737, bridge 95% de 643, overpass 96% de 601, windmill 99% de 594.
