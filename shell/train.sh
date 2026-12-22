#!/bin/bash
# Treina todas as configurações, em todas as sementes (Instructions.md, Etapa 2).
#
#   bash shell/train.sh                                   # piloto: 10 configurações x sementes 1 16 58 123, 50 nós
#   CONFIGS="a j b" bash shell/train.sh                   # só as que já têm grafos
#   EXTRA="--modelo gcn" CONFIGS="a e" bash shell/train.sh
#   EXTRA="--lambda_obj 0" CONFIGS="a e" bash shell/train.sh
#
# Sem `set -e` e sem estado: depois de qualquer queda, basta rodar de novo. O que já terminou
# (arquivo DONE) é pulado; o que estava no meio recomeça do zero. O laço externo é a SEMENTE:
# se o tempo acabar, todas as configurações ficam completas nas primeiras sementes.
# Uma configuração sem grafos ou sem tabela do CLIP para em segundos e fica em falhas.txt.
# Rode sob tmux ou nohup.
source "$(dirname "$0")/comum.sh"

for seed in $SEEDS; do
  for cfg in $CONFIGS_TREINO; do
    ARGS="--config_id $cfg --seed $seed $SUBSET_ARG --target_nodes $TARGET_NODES $EXTRA"
    python scripts/train.py $ARGS || echo "$(date -Is) train $ARGS" >> falhas.txt
  done
done
echo "Treinos concluídos. Falhas (se houver) em falhas.txt. Próximo passo: bash shell/test.sh"
