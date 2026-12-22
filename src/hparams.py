"""
Hiperparâmetros congelados e caminhos fixos do treino e do teste
(Train_Test_Validation.md, item 3.1; Model_Validation.md, item 3.7).

Os valores abaixo são o PONTO DE PARTIDA. O procedimento é: ajustar na validação do piloto,
com a configuração b (python scripts/train.py --ajuste ... --hp CHAVE=valor), escrever aqui os
valores escolhidos e não mexer mais. Todas as configurações e a GCN usam os mesmos.
Cada execução guarda uma cópia deste arquivo.

CONGELADO em 8/11/2026: o ajuste na b (notebook 03 do Kaggle, commit e8eb97d; Proximos_passos.md, passo 8) não
mudou nada. Nenhuma das 5 variações melhorou a acurácia de validação em 0,5 ponto sobre estes valores (base 83,76%;
DROPOUT 0,2 +0,04; DROPOUT 0,4 -0,17; WEIGHT_DECAY 1e-4 -0,52; FFN_RESIDUAL -0,87; LR 5e-4 -1,67).
"""
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ----- Caminhos -----
# Os grafos, os splits e o configs.yaml usam os caminhos do gerador (PROCESSED_DIR, SPLIT_DIR e
# CONFIGS_PATH em src/graph_builder/dataset_parallel.py); as tags de objeto, o LABELS_DIR de
# src/utils/tabelas.py. Assim a geração e o treino nunca apontam para pastas diferentes.
CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "cache")                  # grafos já carregados, por conjunto
# Todas as saídas de cada execução (pesos, logs, métricas, predições), uma pasta por modelo.
RUNS_DIR = {"brm": os.path.join(PROJECT_ROOT, "runs"), "gcn": os.path.join(PROJECT_ROOT, "runs_gcn")}
RESULTADOS_DIR = os.path.join(PROJECT_ROOT, "resultados")                # saída do collect_results.py e do analyze.py

# ----- Dados -----
NUM_OBJECT_CLASSES = 60     # tags de objeto do MLRSNet
VIS_DIM = 18                # features visuais por nó (FEATURES_DO_NO em src/utils/graph_utils.py)
CLIP_DIM = 512

# ----- Modelo -----
EMBEDDING_SIZE = 64
DROPOUT = 0.0               # dropout na entrada das cabeças
FFN_RESIDUAL = False        # residual no FFN de cada bloco (Model_Validation.md, P6)

# ----- Treino -----
BATCH_SIZE = 64
EPOCHS = 300
LR = 1e-3
WEIGHT_DECAY = 3e-6
PACIENCIA_LR = 10           # ReduceLROnPlateau sobre a acurácia de validação
PACIENCIA_PARADA = 25       # early stopping: 2 a 3 vezes a paciência do agendador (P6)
CLIP_GRAD = 5.0             # norma máxima do gradiente
LAMBDA_OBJ = 1.0            # peso da perda de objetos (padrão de --lambda_obj; 0 desliga a cabeça)
POS_WEIGHT_MAX = 10.0       # teto do pos_weight da perda de objetos
AVALIAR_TREINO_A_CADA = 10  # épocas entre as medições da acurácia de treino em modo eval (P12)
LIMITE_SOBREAJUSTE = 0.2    # aviso quando (acurácia de treino - de validação) passa disto

# Chaves que o modo de ajuste (--ajuste ETIQUETA --hp CHAVE=valor) pode sobrescrever.
AJUSTAVEIS = ("EMBEDDING_SIZE", "DROPOUT", "FFN_RESIDUAL", "BATCH_SIZE", "EPOCHS", "LR", "WEIGHT_DECAY",
              "PACIENCIA_LR", "PACIENCIA_PARADA", "CLIP_GRAD", "POS_WEIGHT_MAX", "AVALIAR_TREINO_A_CADA")

def como_dicionario():
    """Os hiperparâmetros em vigor (depois de um eventual --hp), para gravar no args.json."""
    return {chave: globals()[chave] for chave in AJUSTAVEIS + ("LAMBDA_OBJ", "VIS_DIM", "CLIP_DIM", "NUM_OBJECT_CLASSES")}
