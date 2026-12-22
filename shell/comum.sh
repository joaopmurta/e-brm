# Variáveis comuns a generate.sh, train.sh e test.sh. Todas podem ser trocadas na chamada:
#     CONFIGS="a b" SEEDS="1 16" bash shell/train.sh
#
# SUBSET        imagens por classe (500 = piloto). Vazio = dataset completo.
# TARGET_NODES  superpixels do DISF.
# SEEDS         sementes de cada configuração.
# EXTRA         argumentos a mais para train.py e test.py (ex.: "--modelo gcn", "--lambda_obj 0").
SUBSET="${SUBSET-500}"
TARGET_NODES="${TARGET_NODES-50}"
SEEDS="${SEEDS-1 16 58 123}"
EXTRA="${EXTRA-}"
# CONF          limiar do detector na geração. Vazio = o padrão de cada detector (CONF_DO_DETECTOR: coco 0,15; dior 0,6).
#               Se definido, vale para TODAS as configurações com detector.
CONF="${CONF-}"
# ANALISE       argumentos a mais só para o analyze.py no fim do test.sh (ex.: "--modelo gcn", "--lambda_obj 0").
ANALISE="${ANALISE-}"

# Configurações que GERAM grafos (configs.yaml): a = RAG base; b = COCO; e, i = DIOR; n = DIOR + U2-Net finetunado.
CONFIGS_GERACAO="${CONFIGS-a b e i n}"
# Todas as configurações de TREINO. h, k, l usam os grafos de e; j usa os de a; g usa os de n.
CONFIGS_TREINO="${CONFIGS-a j b e h i k l n g}"

# Saída do Python sem buffer: com nohup e redirecionamento para arquivo, sem isto o log só
# aparece em blocos grandes, e o acompanhamento com tail fica parado por muito tempo.
export PYTHONUNBUFFERED=1

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
SUBSET_ARG=""
[ -n "$SUBSET" ] && SUBSET_ARG="--subset $SUBSET"
