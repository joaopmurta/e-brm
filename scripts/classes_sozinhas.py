"""
Acurácia de cena só com o vetor de classes detectadas (o mesmo da configuração c), sem o grafo, e só com os 60 rótulos
verdadeiros do MLRSNet (pergunta: o detector resolve a cena sozinho? e se a c recebesse
os rótulos verdadeiros?). Análise exploratória, no piloto: regressão logística (padrões do scikit-learn), treino do
piloto -> teste do piloto, sem as 20 imagens de teste vistas na inspeção.

    python scripts/classes_sozinhas.py

Lê o cache dos grafos da i no piloto (data/cache/i_N50_subset500.pt, de onde saem as classes da c) e os rótulos do
MLRSNet; grava resultados/analise_brm_subset500_N50_lam1/classes_sozinhas.csv. Nenhum número é digitado à mão.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
from src.utils import tabelas
from src.utils.clip_table import CLASSES_DO_DETECTOR

CACHE = os.path.join(PROJECT_ROOT, "data", "cache", "i_N50_subset500.pt")
VISTAS = os.path.join(PROJECT_ROOT, "data", "tabelas", "imagens_vistas_no_teste.csv")
SAIDA = os.path.join(PROJECT_ROOT, "resultados", "analise_brm_subset500_N50_lam1", "classes_sozinhas.csv")


def main():
    conjuntos = torch.load(CACHE, weights_only=False)["conjuntos"]
    vistas = {a.rsplit(".", 1)[0] for a in pd.read_csv(VISTAS)["arquivo"]}
    cenas = sorted({g.cena for grafos in conjuntos.values() for g in grafos})
    tags_das_imagens = tabelas.tags_por_imagem(cenas)
    tags = sorted({t for lista in tags_das_imagens.values() for t in lista})
    indice = {t: k for k, t in enumerate(tags)}
    n_classes = len(CLASSES_DO_DETECTOR["dior"])

    def montar(grafos, tirar_vistas):
        classes, rotulos, cena = [], [], []
        for g in grafos:
            if tirar_vistas and g.name in vistas:
                continue
            v = np.zeros(n_classes)
            v[g.obj_class[g.obj_class >= 0].unique().numpy()] = 1
            r = np.zeros(len(tags))
            r[[indice[t] for t in tags_das_imagens[g.name]]] = 1
            classes.append(v); rotulos.append(r); cena.append(int(g.y.view(-1)[0]))
        return np.array(classes), np.array(rotulos), np.array(cena)

    c_tr, r_tr, y_tr = montar(conjuntos["train"], False)
    c_te, r_te, y_te = montar(conjuntos["test"], True)
    com_no = c_te.sum(axis=1) > 0          # as imagens em que a i tem nó-objeto
    saida = []
    for entrada, x_tr, x_te in (("classes detectadas (c)", c_tr, c_te), ("rótulos verdadeiros (60)", r_tr, r_te)):
        modelo = LogisticRegression(max_iter=5000).fit(x_tr, y_tr)
        acerto = modelo.predict(x_te) == y_te
        for fatia, m in (("todas", np.ones(len(y_te), bool)), ("com nó-objeto", com_no), ("sem nó-objeto", ~com_no)):
            saida.append({"entrada": entrada, "fatia": fatia, "n_imagens": int(m.sum()),
                          "acuracia": round(100 * acerto[m].mean(), 2)})
    tab = pd.DataFrame(saida)
    tab.to_csv(SAIDA, index=False)
    print(tab.to_string(index=False)); print(f"Gravado em {SAIDA}")


if __name__ == "__main__":
    main()
