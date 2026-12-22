#!/bin/bash
# Testa todas as execuções já treinadas e monta as tabelas de resultados (Instructions.md, Etapa 2).
# Use as MESMAS variáveis do train.sh.
#
#   bash shell/test.sh
#   CONFIGS="a j b" bash shell/test.sh
#
# Para cada execução grava acurácia, acurácia balanceada (média por classe), kappa, F1 macro,
# top-3 e as métricas de objetos (mAP e F1 macro), além de per_class.csv (acurácia de cada
# classe de cena), per_object.csv (AP e F1 de cada tag) e preds.csv (uma linha por imagem).
# No fim, collect_results.py junta tudo em resultados/results.csv e analyze.py gera as
# comparações. Execuções sem treino concluído são puladas e ficam em falhas.txt.
source "$(dirname "$0")/comum.sh"

for seed in $SEEDS; do
  for cfg in $CONFIGS_TREINO; do
    ARGS="--config_id $cfg --seed $seed $SUBSET_ARG --target_nodes $TARGET_NODES $EXTRA"
    python scripts/test.py $ARGS || echo "$(date -Is) test $ARGS" >> falhas.txt
  done
done

python scripts/collect_results.py
# Cada configuração de E-RAG contra o RAG (a), mais as comparações entre elas que isolam uma peça.
python scripts/analyze.py $SUBSET_ARG --target_nodes $TARGET_NODES $ANALISE \
  --comparacoes b:a e:a i:a n:a g:a e:b i:e h:e k:e l:e n:e g:n j:a || echo "$(date -Is) analyze" >> falhas.txt
echo "Resultados em resultados/results.csv e resultados/analise_*/."
