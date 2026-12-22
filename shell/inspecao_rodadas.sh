#!/bin/bash
# Painéis da inspeção visual (Proximos_passos.md, passos 3 e 4), sem interface, na CPU.
#
#     bash shell/inspecao_rodadas.sh
#
# 5 rodadas de recorte do U2-Net (a margem 0 saiu na primeira inspeção):
#   margem 0,25 e 0,5, com e sem manter a proporção, e recorte quadrado com margem 0,25.
# Passo 3: as mesmas 20 imagens em todas as rodadas (2 por classe, semente 0), com as classes de
#          região da inspeção (groundtrackfield, harbor, stadium) e conf 0,5. Conta-se C (caixas certas), N (viraram nó) e B (máscara boa).
# Controles do passo 3: 2 imagens de chaparral (0% de imagens com detecção na validação),
#          meadow (6%, a paisagem com mais falsos positivos) e dense_residential_area (84%, 4,8
#          detecções por imagem numa cena que não é um objeto). Não entram na regra B/C: registram
#          os falsos positivos que viram nós-objeto. Pasta passo3_controle/.
# Passo 4: 3 imagens de cada classe de região, SEM caixa inteira (--regioes vazio), para comparar
#          a máscara com a caixa.
# Lote 2 do passo 3 (4 de novembro de 2026): imagens a mais nas classes em que a contagem parcial ficou
#          inconclusiva, e a classe wind_turbine. Sorteadas com
#              python scripts/sortear_imagens_inspecao.py --lote 2 --seed 1 airplane:2 basketball_court:2 bridge:2 \
#                  harbor_port:1 parking_lot:1 wind_turbine:2
#          (registro em data/inspecao/rodadas/sorteio_imagens.csv). Vão para as mesmas pastas do passo 3.
# Lote 3 (4 de novembro de 2026): replicação com imagens novas (Proximos_passos.md, passo 3), sorteadas com
#              python scripts/sortear_imagens_inspecao.py --lote 3 --seed 3 airplane:2 storage_tank:2 tennis_court:2 \
#                  basketball_court:2 bridge:2 harbor_port:2 parking_lot:2 baseball_diamond:2 wind_turbine:2
#              python scripts/sortear_imagens_inspecao.py --lote 3 --seed 3 --criterio regiao airport:3 stadium:3 \
#                  ground_track_field:3 golf_course:3 harbor_port:3
#              python scripts/sortear_imagens_inspecao.py --lote 3 --seed 3 --criterio nenhum chaparral:2 meadow:2 \
#                  dense_residential_area:2 swimmimg_pool:2 shipping_yard:2
#          As 5 rodadas num processo só (--rodadas_padrao), imagem por imagem.
# Saída: data/inspecao/rodadas/passo{3,4}/<classe>/<classe>__<id>__margem-..__proporcao-..__quadrado-...png
#        e um deteccoes__<rodada>.csv por rodada. Log em logs/inspecao_rodadas.log.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export U2NET_LOTE=2 PYTHONUNBUFFERED=1   # lote pequeno do U2-Net: na CPU, o de 16 estoura a memória
PY=${PY:-python}
SAIDA=data/inspecao/rodadas
PASSO3="airplane storage_tank tennis_court basketball_court bridge harbor_port parking_lot shipping_yard baseball_diamond swimmimg_pool"
CONTROLE="chaparral meadow dense_residential_area"
PASSO4="airport stadium ground_track_field golf_course harbor_port"
LOTE2="airplane_1140 airplane_635 basketball_court_1530 basketball_court_250 bridge_1253 bridge_1164 harbor_port_45
       parking_lot_2396 wind_turbine_212 wind_turbine_1473"
LOTE3_P3="airplane_313 airplane_1414 storage_tank_769 storage_tank_1974 tennis_court_1723 tennis_court_2258
          basketball_court_2454 basketball_court_2458 bridge_2399 bridge_1308 harbor_port_431 harbor_port_507
          parking_lot_924 parking_lot_2419 baseball_diamond_141 baseball_diamond_1699 wind_turbine_641 wind_turbine_619"
LOTE3_CONTROLE="chaparral_929 chaparral_2004 meadow_943 meadow_1983 dense_residential_area_1134 dense_residential_area_1317
                swimmimg_pool_1474 swimmimg_pool_1008 shipping_yard_306 shipping_yard_2325"
LOTE3_P4="airport_1017 airport_1164 airport_110 stadium_1044 stadium_1750 stadium_767 ground_track_field_1629
          ground_track_field_749 ground_track_field_2205 golf_course_1846 golf_course_697 golf_course_2337
          harbor_port_22 harbor_port_1735 harbor_port_1797"
# ETAPAS escolhe o que rodar (padrão: tudo). Ex.: ETAPAS="controle" bash shell/inspecao_rodadas.sh
ETAPAS=${ETAPAS:-"passo3 controle passo4 lote2 lote3"}
# Valores da inspeção, explícitos (5/11/2026): os padrões do código passaram a ser os finais do piloto (conf 0,6,
# margem 0,25 com manter a proporção, classes_caixa_inteira = stadium), e os painéis dos lotes 1 a 3 foram gerados com
# conf 0,5 e as classes de região groundtrackfield, harbor e stadium (CONF_DA_INSPECAO e REGIOES_DA_INSPECAO no
# scripts/inspect_graphs.py). O passo 4 continua sem caixa inteira (--regioes vazio).
INSPECAO="--conf 0.5"
REGIOES_P3="--regioes groundtrackfield harbor stadium"
RODADAS=(
  "--margem 0.25 --no-manter_proporcao --no-recorte_quadrado"
  "--margem 0.25 --manter_proporcao --no-recorte_quadrado"
  "--margem 0.5 --no-manter_proporcao --no-recorte_quadrado"
  "--margem 0.5 --manter_proporcao --no-recorte_quadrado"
  "--margem 0.25 --no-manter_proporcao --recorte_quadrado"
)
for rodada in "${RODADAS[@]}"; do
  if [[ " $ETAPAS " == *" passo3 "* ]]; then
    echo "== $(date '+%F %T') passo 3: $rodada"
    $PY scripts/inspect_graphs.py --lote --subset 500 --seed 0 --n_por_classe 2 --classes $PASSO3 $rodada $INSPECAO $REGIOES_P3 --pasta $SAIDA/passo3
  fi
  if [[ " $ETAPAS " == *" controle "* ]]; then
    echo "== $(date '+%F %T') controles do passo 3: $rodada"
    $PY scripts/inspect_graphs.py --lote --subset 500 --seed 0 --n_por_classe 2 --classes $CONTROLE $rodada $INSPECAO $REGIOES_P3 --pasta $SAIDA/passo3_controle
  fi
  if [[ " $ETAPAS " == *" passo4 "* ]]; then
    echo "== $(date '+%F %T') passo 4: $rodada"
    $PY scripts/inspect_graphs.py --lote --subset 500 --seed 0 --n_por_classe 3 --classes $PASSO4 $rodada $INSPECAO --regioes --pasta $SAIDA/passo4
  fi
  if [[ " $ETAPAS " == *" lote2 "* ]]; then
    echo "== $(date '+%F %T') passo 3, lote 2: $rodada"
    $PY scripts/inspect_graphs.py --lote --subset 500 --imagens $LOTE2 $rodada $INSPECAO $REGIOES_P3 --pasta $SAIDA/passo3
  fi
done
if [[ " $ETAPAS " == *" lote3 "* ]]; then
  echo "== $(date '+%F %T') lote 3: passo 3, controles e passo 4 (5 rodadas cada)"
  $PY scripts/inspect_graphs.py --lote --subset 500 --imagens $LOTE3_P3 --rodadas_padrao $INSPECAO $REGIOES_P3 --pasta $SAIDA/passo3
  $PY scripts/inspect_graphs.py --lote --subset 500 --imagens $LOTE3_CONTROLE --rodadas_padrao $INSPECAO $REGIOES_P3 --pasta $SAIDA/passo3_controle
  $PY scripts/inspect_graphs.py --lote --subset 500 --imagens $LOTE3_P4 --rodadas_padrao $INSPECAO --regioes --pasta $SAIDA/passo4
fi
echo "== $(date '+%F %T') FIM"
