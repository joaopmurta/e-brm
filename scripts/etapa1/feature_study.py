"""
Estudo das features de nó (Model_Validation.md, P7 e item 3.4; Data_Pipeline_Validation.md, item 2.9).

Pergunta: além das 8 features originais (média e desvio de R, G, B e centroide), vale acrescentar
a área do nó (`area_frac`) ou outras (forma, textura, outro espaço de cor)? O resultado e a
escolha (as 18 de FEATURES_DO_NO) estão no item 2.9 do Data_Pipeline_Validation.md.

    python scripts/etapa1/feature_study.py --subset 110          # ~4 mil imagens; alguns minutos em CPU

Como mede (é um substituto barato do GNN, não o GNN):
  1. Gera os superpixels do DISF de cada imagem e calcula, por nó, as features candidatas.
  2. Resume cada imagem como o modelo faz no pooling: média, máximo, mínimo e desvio de cada
     feature sobre os nós.
  3. Treina um classificador linear no conjunto de TREINO e mede na VALIDAÇÃO (nunca no teste):
       - cena: acurácia (46 classes);
       - objetos: mAP macro das 60 tags (um classificador por tag).
  4. Compara: as 8 atuais, as 8 + cada grupo candidato, todas, e todas menos cada grupo.

Grava data/validacao/features/resultados.csv (uma linha por conjunto de features) e
por_feature.csv (informação mútua de cada feature isolada com a cena).

Limite: o estudo é sobre o RAG. No E-RAG a área varia muito mais (um nó-objeto pode ocupar
30% da imagem), então o que a área vale aqui é um piso do que vale lá.
"""
import os
import sys
import csv
import argparse
from multiprocessing import Pool

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "src", "graph_builder"))

from src.utils.graph_utils import features_dos_nos, GRUPOS_DE_FEATURES as GRUPOS

def features_candidatas(image_rgb, rotulos):
    """{grupo: matriz [N, k]}: as colunas de features_dos_nos (as mesmas do gerador), separadas por grupo."""
    x = features_dos_nos(image_rgb, rotulos)
    saida, inicio = {}, 0
    for grupo, nomes in GRUPOS.items():
        saida[grupo] = x[:, inicio:inicio + len(nomes)]
        inicio += len(nomes)
    return saida

def resumir(features):
    """Resumo da imagem como no pooling do modelo: média, máximo, mínimo e desvio de cada feature sobre os nós."""
    return {grupo: np.concatenate([m.mean(0), m.max(0), m.min(0), m.std(0)]) for grupo, m in features.items()}

def processar(args):
    caminho, target_nodes = args
    import dataset_parallel as dp
    from disf import DISF_Superpixels
    cv2.setNumThreads(0)
    imagem = dp.ler_imagem(caminho)
    rotulos, _ = DISF_Superpixels(np.int32(imagem), dp.NUM_INIT_SEEDS, target_nodes)
    return resumir(features_candidatas(imagem, rotulos + 1))

def main():
    parser = argparse.ArgumentParser(description="Estudo das features de nó (cena e objetos)")
    parser.add_argument("--subset", type=int, default=110, help="Subconjunto do split usado no estudo")
    parser.add_argument("--target_nodes", type=int, default=50)
    parser.add_argument("--processos", type=int, default=6)
    args = parser.parse_args()

    import dataset_parallel as dp
    from src.utils import tabelas
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import average_precision_score
    from sklearn.feature_selection import mutual_info_classif
    from tqdm import tqdm

    imagens, caminho_split = dp.carregar_split(args.subset)
    imagens = [i for i in imagens if i[2] in ("train", "validation")]       # o teste fica de fora
    classes = dp._ler_json(caminho_split)["classes"]
    tags_das_imagens = tabelas.tags_por_imagem(classes)
    tags = sorted({t for lista in tags_das_imagens.values() for t in lista})

    with Pool(args.processos) as pool:
        resumos = list(tqdm(pool.imap(processar, [(img, args.target_nodes) for img, _, _ in imagens], chunksize=16),
                            total=len(imagens), desc="DISF + features"))
    y = np.array([idx for _, idx, _ in imagens])
    y_obj = np.array([[t in tags_das_imagens[os.path.basename(img).split('.')[0]] for t in tags] for img, _, _ in imagens])
    treino = np.array([sp == "train" for _, _, sp in imagens])

    def matriz(grupos):
        return np.stack([np.concatenate([r[g] for g in grupos]) for r in resumos])

    def avaliar(grupos):
        X = matriz(grupos)
        modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        acuracia = modelo.fit(X[treino], y[treino]).score(X[~treino], y[~treino])
        aps = []
        for t in range(len(tags)):
            if y_obj[treino, t].sum() < 5 or y_obj[~treino, t].sum() == 0:
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(X[treino], y_obj[treino, t])
            aps.append(average_precision_score(y_obj[~treino, t], m.decision_function(X[~treino])))
        return acuracia, float(np.mean(aps)), X.shape[1]

    extras = [g for g in GRUPOS if g != "base"]
    conjuntos = {"base (8 atuais)": ["base"]}
    conjuntos.update({f"base + {g}": ["base", g] for g in extras})
    conjuntos["todas"] = list(GRUPOS)
    conjuntos.update({f"todas - {g}": [x for x in GRUPOS if x != g] for g in extras})
    conjuntos["base + area + textura"] = ["base", "area", "textura"]

    saida = os.path.join(PROJECT_ROOT, "data", "validacao", "features")
    os.makedirs(saida, exist_ok=True)
    linhas = []
    acc_base = mAP_base = None
    for nome, grupos in conjuntos.items():
        acuracia, mAP, dim = avaliar(grupos)
        if acc_base is None:
            acc_base, mAP_base = acuracia, mAP
        linhas.append({"conjunto": nome, "features_por_no": sum(len(GRUPOS[g]) for g in grupos), "dim_do_resumo": dim,
                       "acc_cena_val": round(acuracia, 4), "dif_acc": round(acuracia - acc_base, 4),
                       "mAP_objetos_val": round(mAP, 4), "dif_mAP": round(mAP - mAP_base, 4)})
        print(linhas[-1], flush=True)
    with open(os.path.join(saida, "resultados.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0])); writer.writeheader(); writer.writerows(linhas)

    # Cada feature isolada: informação mútua do seu resumo (média sobre os nós) com a cena.
    nomes = [f for g in GRUPOS for f in GRUPOS[g]]
    medias = np.stack([np.concatenate([r[g][:len(GRUPOS[g])] for g in GRUPOS]) for r in resumos])
    im = mutual_info_classif(medias[treino], y[treino], random_state=0)
    por_feature = sorted(({"feature": n, "grupo": next(g for g in GRUPOS if n in GRUPOS[g]), "informacao_mutua_com_a_cena": round(float(v), 4)}
                          for n, v in zip(nomes, im)), key=lambda l: -l["informacao_mutua_com_a_cena"])
    with open(os.path.join(saida, "por_feature.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(por_feature[0])); writer.writeheader(); writer.writerows(por_feature)
    print(f"\n{int(treino.sum())} imagens de treino, {int((~treino).sum())} de validação. Relatórios em {saida}")

if __name__ == "__main__":
    main()
