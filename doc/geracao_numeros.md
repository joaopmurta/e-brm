# Conferência da geração do piloto

Gerado por `python scripts/conferir_geracao.py numeros --saida ...` e `composicao --saida ...` a partir das pastas geradas no Kaggle em 6/11/2026 (notebook 02, commit `9a4ac1b`, 4,15 h numa T4; não editar à mão). Critérios em `Proximos_passos.md`, passo 7.

## Configuração b

- Imagens: 23000; com pelo menos um nó-objeto: 7632/23000 = 33.2%.

| tipo de cena | train | validation | test | todos |
|---|---|---|---|---|
| mista | 442/900 = 49.1% | 156/300 = 52.0% | 154/300 = 51.3% | 752/1500 = 50.1% |
| objeto-central | 3586/8100 = 44.3% | 1243/2700 = 46.0% | 1188/2700 = 44.0% | 6017/13500 = 44.6% |
| sem-objeto | 499/4800 = 10.4% | 193/1600 = 12.1% | 171/1600 = 10.7% | 863/8000 = 10.8% |

- **Conferência do passo 7** (objeto-central, validação): 46.0%, contra 46.6% no teste da caixa inteira; limite de defeito 40% → ok.
- Cenas objeto-central, da menor para a maior fração com nó-objeto: vegetable_greenhouse 8%, bridge 17%, airport 20%, transmission_tower 26%, wind_turbine 26%, industrial_area 27%, shipping_yard 27%, railway_station 30%, overpass 32%, basketball_court 32%, park 37%, tennis_court 37%, intersection 39%, parkway 40%, commercial_area 40%, harbor_port 42%, freeway 44%, dense_residential_area 48%, mobile_home_park 48%, ground_track_field 56%, baseball_diamond 57%, roundabout 59%, storage_tank 71%, stadium 82%, airplane 82%, swimmimg_pool 84%, parking_lot 89%.
- Cenas sem objeto com mais nó-objeto (falsos positivos prováveis): lake 56.8%, meadow 26.6%, golf_course 21.2%, terrace 11.8%, river 10.0%, snowberg 8.8%.
- Grafos com um nó-objeto de mais de 90% dos pixels: 272/23000 = 1.2% (classe do detector / cena: bench / freeway 22, clock / stadium 12, book / harbor_port 9, car / bridge 9, train / freeway 8, car / overpass 8); grafos com menos de 10 nós: 109/23000 = 0.5%.
- Nós-objeto: 12468 (por imagem com objeto: mediana 1, máximo 27); caixas inteiras na detecção: 1226.
- Classes que viraram nó-objeto: car 2883, clock 1378, truck 855, airplane 616, cell phone 570, train 531, bird 374, bench 373, person 353, bear 332, traffic light 327, book 324, tv 299, broccoli 267, boat 252, toilet 193, potted plant 188, suitcase 165, bus 151, oven 123, umbrella 120, chair 117, cake 101, keyboard 93, stop sign 86, bowl 82, laptop 78, remote 73, cat 72, bottle 69, microwave 68, scissors 60, pizza 53, bed 52, bicycle 49, motorcycle 49, sink 47, refrigerator 47, parking meter 37, kite 34, cup 31, dog 31, donut 31, vase 28, skis 25, cow 25, elephant 23, frisbee 22, surfboard 21, zebra 21, skateboard 20, sports ball 20, banana 18, backpack 17, snowboard 17, giraffe 17, mouse 14, fire hydrant 13, couch 13, toothbrush 13, teddy bear 13, tie 12, tennis racket 11, handbag 11, sheep 10, horse 8, fork 8, knife 7, apple 7, spoon 6, baseball glove 5, toaster 5, dining table 2, hot dog 1, carrot 1.
- Imagens de teste vistas na inspeção presentes nesta pasta: 20 de 20.
- Tempo médio por imagem, num worker: detector 0.092 s, u2net 0.016 s, montagem 0.246 s; 11.2 KB por grafo.

## Configuração e

- Imagens: 23000; com pelo menos um nó-objeto: 6192/23000 = 26.9%.

| tipo de cena | train | validation | test | todos |
|---|---|---|---|---|
| mista | 65/900 = 7.2% | 26/300 = 8.7% | 19/300 = 6.3% | 110/1500 = 7.3% |
| objeto-central | 3569/8100 = 44.1% | 1192/2700 = 44.1% | 1217/2700 = 45.1% | 5978/13500 = 44.3% |
| sem-objeto | 57/4800 = 1.2% | 22/1600 = 1.4% | 25/1600 = 1.6% | 104/8000 = 1.3% |

- **Conferência do passo 7** (objeto-central, validação): 44.1%, contra 46.6% no teste da caixa inteira; limite de defeito 40% → ok.
- Cenas objeto-central, da menor para a maior fração com nó-objeto: vegetable_greenhouse 1%, transmission_tower 2%, industrial_area 3%, shipping_yard 4%, commercial_area 6%, dense_residential_area 8%, park 9%, roundabout 12%, railway_station 14%, swimmimg_pool 16%, airport 20%, parkway 30%, mobile_home_park 30%, intersection 31%, overpass 33%, freeway 48%, bridge 59%, basketball_court 60%, harbor_port 69%, tennis_court 85%, stadium 86%, ground_track_field 88%, wind_turbine 91%, baseball_diamond 96%, parking_lot 96%, airplane 98%, storage_tank 99%.
- Cenas sem objeto com mais nó-objeto (falsos positivos prováveis): meadow 7.2%, golf_course 5.6%, lake 2.2%, cloud 0.8%, river 0.8%, beach 0.6%.
- Grafos com um nó-objeto de mais de 90% dos pixels: 21/23000 = 0.1% (classe do detector / cena: stadium / stadium 14, stadium / ground_track_field 3, groundtrackfield / ground_track_field 2, airplane / airplane 2); grafos com menos de 10 nós: 3/23000 = 0.0%.
- Nós-objeto: 19071 (por imagem com objeto: mediana 1, máximo 49); caixas inteiras na detecção: 9987.
- Classes que viraram nó-objeto: vehicle 5959, storagetank 5622, ship 1384, tenniscourt 1218, airplane 824, harbor 691, baseballfield 681, groundtrackfield 581, basketballcourt 553, windmill 471, stadium 404, bridge 285, overpass 187, airport 77, trainstation 41, chimney 33, dam 25, golffield 21, Expressway-Service-area 11, Expressway-toll-station 3.
- Imagens de teste vistas na inspeção presentes nesta pasta: 20 de 20.
- Tempo médio por imagem, num worker: detector 0.075 s, u2net 0.009 s, montagem 0.200 s; 11.5 KB por grafo.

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


## Composição dos nós-objeto (caixa inteira contra máscara)

Pelos grafos: nó-objeto com solidez e extensão ≥ 0,99 conta como retângulo (caixa inteira). `python scripts/conferir_geracao.py composicao`.

| configuração | nós-objeto | retângulos | máscaras |
|---|---|---|---|
| b | 12468 | 1193/12468 = 9.6% | 11275/12468 = 90.4% |
| e | 19071 | 8549/19071 = 44.8% | 10522/19071 = 55.2% |
| i | 21517 | 19452/21517 = 90.4% | 2065/21517 = 9.6% |

- **b**, retângulos por classe (as 12 com mais nós): car 10% de 2883, clock 6% de 1378, truck 4% de 855, airplane 13% de 616, cell phone 2% de 570, train 20% de 531, bird 16% de 374, bench 27% de 373, person 22% de 353, bear 3% de 332, traffic light 11% de 327, book 10% de 324.
- **e**, retângulos por classe (as 12 com mais nós): vehicle 42% de 5959, storagetank 44% de 5622, ship 45% de 1384, tenniscourt 61% de 1218, airplane 38% de 824, harbor 36% de 691, baseballfield 6% de 681, groundtrackfield 15% de 581, basketballcourt 54% de 553, windmill 76% de 471, stadium 90% de 404, bridge 78% de 285.
- **i**, retângulos por classe (as 12 com mais nós): vehicle 90% de 7075, storagetank 96% de 5934, ship 82% de 1533, tenniscourt 83% de 1357, harbor 59% de 922, airplane 97% de 851, baseballfield 99% de 702, basketballcourt 81% de 647, groundtrackfield 98% de 606, windmill 99% de 500, stadium 92% de 394, bridge 97% de 375.

## RAG do Kaggle contra o RAG local

`python scripts/conferir_geracao.py comparar data/processed/RAG_local/N_50 data/processed/RAG/N_50` (saída em `data/validacao/geracao_kaggle/comparacao_RAG_local_kaggle.txt`): **23000 de 23000 grafos idênticos**, em todos os tensores e na máscara de superpixels. O RAG local foi gerado na CPU (torch 2.4.1+cpu, commit f5f6758, 19/10/2026); o do Kaggle, na T4 (torch 2.4.1+cu121, commit 9a4ac1b, 6/11/2026). O controle de vazamento e a reprodutibilidade, feitos com o RAG local, valem para o do Kaggle.
