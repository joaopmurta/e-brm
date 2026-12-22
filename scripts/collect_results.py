"""
Junta os resultados de todas as execuções CONCLUÍDAS (Train_Test_Validation.md, itens 3.5 e 3.6).

    python scripts/collect_results.py

Lê runs/ e runs_gcn/ e reconstrói, em resultados/:
  results.csv          uma linha por execução de teste (tabela principal)
  per_class.csv        uma linha por execução x classe de cena
  per_object.csv       uma linha por execução x tag de objeto
  preds/{run_id}.csv   uma linha por imagem de teste
  train_logs/{run_id}.csv

Só entram pastas com test/DONE: uma execução pela metade nunca aparece. Nenhum job escreve
nestes arquivos; eles são sempre refeitos do zero, então podem ser apagados sem perda.
"""
import os
import sys
import csv
import json
import shutil

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
from src import hparams as hp

# Ordem fixa das colunas do results.csv (item 3.5).
COLUNAS = [
    "run_id", "config_id", "subset", "fase", "target_nodes", "ajuste", "descricao", "modelo", "semente", "lambda_obj",
    "data_dir", "hash_split", "hash_manifesto", "commit_git", "data_hora",
    "n_params", "n_treino", "n_val", "n_teste", "n_excluidas_inspecao", "melhor_epoca", "epocas_rodadas", "tempo_treino_s", "tempo_teste_s",
    "acc_val_melhor", "acc_teste", "acc_teste_com_excluidas", "acc_balanceada", "kappa", "f1_macro_cena", "top3_acc", "perda_teste",
    "acc_landscape", "acc_objeto_central", "acc_mista",
    "acc_com_nos_objeto", "acc_sem_nos_objeto", "n_nos_medio", "acc_coberta", "acc_nao_coberta",
    "obj_mAP", "obj_f1_macro", "obj_mAP_coberto", "obj_mAP_nao_coberto",
    "acc_classe_mais_frequente", "acc_chute",
]
# Entraram em 5/11/2026 (imagens de teste vistas na inspeção, fora das métricas): execuções testadas antes não as têm
# e ficam com vazio. O analyze.py recusa comparar execuções com imagens de teste diferentes.
OPCIONAIS = {"n_excluidas_inspecao", "acc_teste_com_excluidas"}


def ler_csv(caminho):
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def gravar_csv(caminho, linhas, campos=None):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos or (list(linhas[0]) if linhas else []))
        writer.writeheader()
        writer.writerows(linhas)

def main():
    saida = hp.RESULTADOS_DIR
    for sub in ("preds", "train_logs"):
        shutil.rmtree(os.path.join(saida, sub), ignore_errors=True)
        os.makedirs(os.path.join(saida, sub))

    resultados, por_classe, por_objeto, sem_teste = [], [], [], 0
    for raiz in hp.RUNS_DIR.values():
        for pasta, subpastas, _ in os.walk(raiz):
            if "failed" in subpastas:
                subpastas.remove("failed")
            if not os.path.isfile(os.path.join(pasta, "train", "DONE")):
                continue
            if not os.path.isfile(os.path.join(pasta, "test", "DONE")):
                sem_teste += 1
                continue
            with open(os.path.join(pasta, "test", "metrics.json"), encoding="utf-8") as f:
                metricas = json.load(f)
            faltando = [c for c in COLUNAS if c not in metricas and c not in OPCIONAIS]
            if faltando:
                raise SystemExit(f"\n[ERRO] {pasta}: metrics.json sem as colunas {faltando}.")
            resultados.append({c: metricas.get(c, "") for c in COLUNAS})
            por_classe += ler_csv(os.path.join(pasta, "test", "per_class.csv"))
            por_objeto += ler_csv(os.path.join(pasta, "test", "per_object.csv"))
            shutil.copy(os.path.join(pasta, "test", "preds.csv"), os.path.join(saida, "preds", f"{metricas['run_id']}.csv"))
            shutil.copy(os.path.join(pasta, "train", "train_log.csv"), os.path.join(saida, "train_logs", f"{metricas['run_id']}.csv"))

    resultados.sort(key=lambda r: (str(r["ajuste"]), str(r["subset"]), r["target_nodes"], r["modelo"], r["config_id"], r["lambda_obj"], r["semente"]))
    gravar_csv(os.path.join(saida, "results.csv"), resultados, COLUNAS)
    gravar_csv(os.path.join(saida, "per_class.csv"), por_classe)
    gravar_csv(os.path.join(saida, "per_object.csv"), por_objeto)
    print(f"{len(resultados)} execuções concluídas em {saida}/results.csv" + (f" ({sem_teste} treinadas ainda sem teste)" if sem_teste else ""))

if __name__ == "__main__":
    main()
