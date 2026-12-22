#!/bin/bash
# Gera os grafos de todas as configurações e as tabelas do CLIP (Instructions.md, Etapa 1).
#
#   bash shell/generate.sh                      # piloto: subset 500, 50 nós, configurações a b e i n
#   CONFIGS="a b" bash shell/generate.sh        # só o que não depende de fine-tuning
#   CONF=0.3 CONFIGS="a b e i" bash shell/generate.sh   # com o limiar do detector escolhido na inspeção
#   SUBSET="" bash shell/generate.sh            # dataset completo (pula o que o piloto já gerou)
#
# A configuração a (RAG base) vem primeiro: todas as outras leem a pasta dela.
# Uma configuração cujos pesos ainda não existem (DIOR, U2-Net finetunado) para em segundos,
# fica registrada em falhas.txt e a próxima segue. Rodar de novo só gera o que falta.
# Rode DEPOIS da inspeção visual: os parâmetros do E-RAG (PARAMS_ERAG) ficam gravados no
# manifesto de cada pasta, e mudá-los depois exige regerar com --overwrite.
source "$(dirname "$0")/comum.sh"

for cfg in $CONFIGS_GERACAO; do
  ARGS="--config_id $cfg $SUBSET_ARG --target_nodes $TARGET_NODES"
  # O --conf só vai para as configurações com detector (a configuração a não usa).
  CONF_ARG=""
  [ -n "$CONF" ] && [ "$cfg" != "a" ] && CONF_ARG="--conf $CONF"
  python scripts/run_dataset_builder.py $ARGS $CONF_ARG || echo "$(date -Is) geracao $ARGS $CONF_ARG" >> falhas.txt
  # Validação dos grafos (Etapa 3): só lê data/processed. Problemas ficam em data/validacao/.
  python scripts/validate_graphs.py $ARGS || echo "$(date -Is) validacao $ARGS" >> falhas.txt
done

# Tabelas do CLIP: o treino das configurações com CLIP precisa delas (não entram nos grafos).
python scripts/build_clip_table.py --detector coco --clip cru || echo "$(date -Is) clip_table coco cru" >> falhas.txt
python scripts/build_clip_table.py --detector dior --clip cru || echo "$(date -Is) clip_table dior cru" >> falhas.txt
[ -d models/clip_specialized ] && { python scripts/build_clip_table.py --detector dior --clip finetunado || echo "$(date -Is) clip_table dior finetunado" >> falhas.txt; }
echo "Geração concluída. Falhas (se houver) em falhas.txt."
