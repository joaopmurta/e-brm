"""
Métricas de cena e de objetos (Train_Test_Validation.md, itens 3.2 e 3.3).
Recebem tensores em CPU: logits e alvos de um conjunto inteiro.
"""
import numpy as np
import torch
from sklearn.metrics import (confusion_matrix, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             average_precision_score)


def metricas_de_cena(logits, y, classes):
    """Devolve (métricas gerais, linhas por classe, matriz de confusão [linha = verdadeira, coluna = predita])."""
    y = y.numpy()
    predito = logits.argmax(dim=1).numpy()
    top3 = logits.topk(min(3, logits.shape[1]), dim=1).indices.numpy()
    confusao = confusion_matrix(y, predito, labels=range(len(classes)))

    gerais = {
        "acc_teste": float((predito == y).mean()),
        "acc_balanceada": float(balanced_accuracy_score(y, predito)),
        "kappa": float(cohen_kappa_score(y, predito)),
        "f1_macro_cena": float(f1_score(y, predito, average="macro", zero_division=0)),
        "top3_acc": float((top3 == y[:, None]).any(axis=1).mean()),
        "perda_teste": float(torch.nn.functional.cross_entropy(logits, torch.as_tensor(y))),
    }
    por_classe = []
    for i, nome in enumerate(classes):
        suporte, preditas = int(confusao[i].sum()), int(confusao[:, i].sum())
        recall = confusao[i, i] / suporte if suporte else 0.0          # acurácia da classe
        precisao = confusao[i, i] / preditas if preditas else 0.0
        por_classe.append({"classe_idx": i, "classe_nome": nome, "suporte": suporte, "recall": round(float(recall), 4),
                           "precisao": round(float(precisao), 4),
                           "f1": round(float(2 * recall * precisao / (recall + precisao)), 4) if recall + precisao else 0.0})
    return gerais, por_classe, confusao

def metricas_de_objetos(logits, y_obj, tags):
    """
    Dois índices, como na cena: mAP macro (independe de limiar; o principal) e F1 macro com
    limiar 0,5 (logit > 0). Tags sem nenhum positivo no conjunto ficam fora das médias.
    Devolve (métricas gerais, linhas por tag).
    """
    y, pontuacao = y_obj.numpy(), logits.numpy()
    predito = pontuacao > 0
    por_tag = []
    for i, tag in enumerate(tags):
        positivos = int(y[:, i].sum())
        if positivos == 0:
            por_tag.append({"tag": tag, "suporte": 0, "AP": "", "f1": ""})
            continue
        por_tag.append({"tag": tag, "suporte": positivos,
                        "AP": round(float(average_precision_score(y[:, i], pontuacao[:, i])), 4),
                        "f1": round(float(f1_score(y[:, i], predito[:, i], zero_division=0)), 4)})
    validas = [linha for linha in por_tag if linha["suporte"] > 0]
    return {"obj_mAP": float(np.mean([linha["AP"] for linha in validas])),
            "obj_f1_macro": float(np.mean([linha["f1"] for linha in validas]))}, por_tag
