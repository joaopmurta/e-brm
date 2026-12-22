"""
Teste de uma execução já treinada. Usa os mesmos argumentos do treino e localiza a execução
pelo mesmo caminho. Train_Test_Validation.md, itens 3.2, 3.3, 3.5 e 3.6.

    python scripts/test.py --config_id b --seed 1 --subset 500

Só roda se o treino terminou (train/DONE), e confere que o split e o manifesto dos grafos são
os mesmos do treino. As imagens de teste vistas na inspeção visual (data/tabelas/imagens_vistas_no_teste.csv)
ficam fora de todas as métricas e do preds.csv; a acurácia com elas vai só para o metrics.json
(acc_teste_com_excluidas, n_excluidas_inspecao). Grava em .../test/:
  metrics.json     uma linha do results.csv (cena, fatias, objetos)
  per_class.csv    recall (acurácia por classe), precisão, F1 e suporte de cada classe de cena
  per_object.csv   AP e F1 de cada tag de objeto
  preds.csv        uma linha por imagem de teste (para o teste pareado e as fatias do analyze.py)
  confusion.npy    matriz de confusão 46x46
"""
import os
import sys
import csv
import json
import time
from datetime import datetime

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src import hparams as hp
from src.utils import runs, tabelas
from src.utils.graph_dataset import resolver_config, carregar_conjuntos
from src.utils.metrics import metricas_de_cena, metricas_de_objetos
from src.utils.treino import set_seed, criar_modelo, criar_loader, prever
from train import argumentos

# Nome da coluna de acurácia de cada tipo de cena da tabela do item 1.4.
COLUNA_DO_TIPO = {"objeto-central": "acc_objeto_central", "sem-objeto": "acc_landscape", "landscape": "acc_landscape", "mista": "acc_mista"}


def gravar_csv(caminho, linhas):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0]))
        writer.writeheader()
        writer.writerows(linhas)

def media(valores):
    return float(np.mean(valores)) if len(valores) else ""

def testar(args, job, cfg, treino):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(args.seed)
    # Os hiperparâmetros do modelo são os do treino (um ajuste pode ter mudado o tamanho do embedding).
    for chave, valor in treino["hparams"].items():
        setattr(hp, chave, valor)

    conjuntos, info = carregar_conjuntos(cfg, args.subset, args.target_nodes)
    # [3.6, regra 4] O teste recusa um treino feito com outro split ou outra pasta de grafos.
    for chave in ("hash_split", "hash_manifesto", "hash_manifesto_classes"):
        # hash_manifesto_classes: só na configuração c (None nas demais e nos treinos anteriores a ela).
        if info.get(chave) != treino.get(chave):
            raise SystemExit(f"\n[ERRO] {chave} mudou desde o treino ({str(treino.get(chave))[:12]} -> {str(info.get(chave))[:12]}). Treine de novo.")
    # As imagens de teste vistas na inspeção visual (Proximos_passos.md, passo 3) saem de todas as métricas abaixo.
    # A acurácia com elas fica só para registro (acc_teste_com_excluidas).
    teste_completo = conjuntos["test"]
    vistas = tabelas.imagens_vistas_no_teste()
    manter = torch.tensor([g.name not in vistas for g in teste_completo], dtype=torch.bool)
    teste = [g for g, fica in zip(teste_completo, manter.tolist()) if fica]
    classes, tags = info["classes"], info["tags"]

    model = criar_modelo(args.modelo, cfg, len(classes))
    checkpoint = torch.load(os.path.join(job.pasta, "train", "best.pth"), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    # [Custo] Tempo de inferência do modelo sobre o conjunto de teste (grafos já em memória).
    inicio = time.time()
    cena, objetos, y, y_obj = prever(model, criar_loader(teste_completo, embaralhar=False), info["tabela_clip"].to(device), cfg, device)
    tempo_teste = time.time() - inicio
    acc_com_excluidas = float((cena.argmax(1) == y).float().mean())
    cena, objetos, y, y_obj = cena[manter], objetos[manter], y[manter], y_obj[manter]

    gerais, por_classe, confusao = metricas_de_cena(cena, y, classes)
    acertou = (cena.argmax(1) == y).numpy()
    tipos = tabelas.tipos_de_cena()
    identificacao = {"run_id": treino["run_id"], "config_id": args.config_id, "modelo": args.modelo, "semente": args.seed}

    # ----- Fatias (item 3.5) -----
    fatias = {"acc_landscape": "", "acc_objeto_central": "", "acc_mista": ""}
    tipo_das_imagens = np.array([tipos.get(g.cena, "") for g in teste])
    for tipo, coluna in COLUNA_DO_TIPO.items():
        if (tipo_das_imagens == tipo).any():
            fatias[coluna] = media(acertou[tipo_das_imagens == tipo])
    # Por conteúdo do grafo: o ganho está onde o E-RAG realmente criou objetos?
    n_nos = np.array([g.x.shape[0] for g in teste])
    n_objetos = np.array([int(g.is_object.sum()) for g in teste])
    fatias.update({"acc_com_nos_objeto": media(acertou[n_objetos > 0]), "acc_sem_nos_objeto": media(acertou[n_objetos == 0]),
                   "n_nos_medio": float(n_nos.mean())})
    # Cobertura (item 1.5): imagens com pelo menos uma tag que o detector sabe nomear. Precisa de
    # data/tabelas/tabela_1_5.csv. Fica no preds.csv para os dois detectores, para o analyze.py fatiar qualquer par.
    tags_das_imagens = [{tags[i] for i in torch.nonzero(linha).flatten().tolist()} for linha in y_obj]
    coberta = {}
    for detector in ("coco", "dior"):
        mapa = tabelas.mapa_de_tags(detector)
        nomeaveis = set().union(*mapa.values()) if mapa else None
        coberta[detector] = None if mapa is None else np.array([bool(t & nomeaveis) for t in tags_das_imagens])
    fatias.update({"acc_coberta": "", "acc_nao_coberta": ""})
    if cfg["detector"] and coberta[cfg["detector"]] is not None:
        fatias.update({"acc_coberta": media(acertou[coberta[cfg["detector"]]]), "acc_nao_coberta": media(acertou[~coberta[cfg["detector"]]])})

    # ----- Objetos (item 3.3): vazios com lambda = 0, porque a cabeça não foi treinada -----
    metricas_obj = {"obj_mAP": "", "obj_f1_macro": "", "obj_mAP_coberto": "", "obj_mAP_nao_coberto": ""}
    por_tag = [{"tag": tag, "suporte": int(y_obj[:, i].sum()), "AP": "", "f1": ""} for i, tag in enumerate(tags)]
    if args.lambda_obj > 0:
        gerais_obj, por_tag = metricas_de_objetos(objetos, y_obj, tags)
        metricas_obj.update(gerais_obj)
        mapa = tabelas.mapa_de_tags(cfg["detector"]) if cfg["detector"] else None
        if mapa:
            nomeaveis = set().union(*mapa.values())
            metricas_obj["obj_mAP_coberto"] = media([l["AP"] for l in por_tag if l["suporte"] and l["tag"] in nomeaveis])
            metricas_obj["obj_mAP_nao_coberto"] = media([l["AP"] for l in por_tag if l["suporte"] and l["tag"] not in nomeaveis])

    # ----- Referências triviais (controles de sanidade) -----
    frequencia = np.bincount(y.numpy(), minlength=len(classes))
    referencias = {"acc_classe_mais_frequente": float(frequencia.max() / frequencia.sum()), "acc_chute": 1 / len(classes)}

    metricas = {
        **identificacao, "subset": treino["subset"], "fase": treino["fase"], "target_nodes": args.target_nodes,
        "ajuste": treino["ajuste"], "descricao": cfg["descricao"], "lambda_obj": args.lambda_obj,
        "data_dir": treino["data_dir"], "hash_split": treino["hash_split"], "hash_manifesto": treino["hash_manifesto"],
        "commit_git": treino["commit_git"], "data_hora": datetime.now().isoformat(timespec="seconds"),
        "n_params": treino["n_params"], "n_treino": treino["n_treino"], "n_val": treino["n_val"], "n_teste": len(teste),
        "n_excluidas_inspecao": len(teste_completo) - len(teste), "acc_teste_com_excluidas": acc_com_excluidas,
        "melhor_epoca": treino["melhor_epoca"], "epocas_rodadas": treino["epocas_rodadas"], "tempo_treino_s": treino["tempo_treino_s"],
        "tempo_teste_s": round(tempo_teste, 3),
        "acc_val_melhor": treino["acc_val_melhor"], **gerais, **fatias, **metricas_obj, **referencias,
    }
    with open(os.path.join(job.tmp, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    gravar_csv(os.path.join(job.tmp, "per_class.csv"), [{**identificacao, **linha, "tipo_da_classe": tipos.get(linha["classe_nome"], "")} for linha in por_classe])
    gravar_csv(os.path.join(job.tmp, "per_object.csv"), [{**identificacao, **linha} for linha in por_tag])
    np.save(os.path.join(job.tmp, "confusion.npy"), confusao)

    probabilidades = torch.softmax(cena, dim=1)
    top3 = cena.topk(min(3, cena.shape[1]), dim=1).indices
    gravar_csv(os.path.join(job.tmp, "preds.csv"), [{
        "imagem": g.name, "classe_verdadeira": classes[int(y[i])], "classe_predita": classes[int(cena[i].argmax())],
        "acertou": int(acertou[i]), "prob_max": round(float(probabilidades[i].max()), 4),
        "top3": "|".join(classes[int(c)] for c in top3[i]), "n_nos": int(n_nos[i]), "n_nos_objeto": int(n_objetos[i]),
        "coberta_coco": "" if coberta["coco"] is None else int(coberta["coco"][i]),
        "coberta_dior": "" if coberta["dior"] is None else int(coberta["dior"][i]),
    } for i, g in enumerate(teste)])

    print(f"\n{treino['run_id']} | teste: {len(teste)} imagens, fora {len(teste_completo) - len(teste)} vistas na inspeção "
          f"(acurácia com elas: {acc_com_excluidas:.4f})")
    print(f"  Cena: acurácia {gerais['acc_teste']:.4f} | balanceada {gerais['acc_balanceada']:.4f} | kappa {gerais['kappa']:.4f} | "
          f"F1 macro {gerais['f1_macro_cena']:.4f} | top-3 {gerais['top3_acc']:.4f}")
    print(f"  Com nó-objeto: {fatias['acc_com_nos_objeto']} | sem nó-objeto: {fatias['acc_sem_nos_objeto']} | nós por grafo: {fatias['n_nos_medio']:.1f}")
    print(f"  Objetos: mAP {metricas_obj['obj_mAP']} | F1 macro {metricas_obj['obj_f1_macro']}" + ("  (vazio: lambda = 0)" if args.lambda_obj == 0 else ""))

def main(argv=None):
    args = argumentos("Teste de uma execução treinada").parse_args(argv)
    cfg = resolver_config(args.config_id)
    pasta = runs.pasta_da_execucao(args.modelo, args.subset, args.target_nodes, args.config_id, args.lambda_obj, args.seed, args.ajuste)
    if not os.path.isfile(os.path.join(pasta, "train", "DONE")):
        raise SystemExit(f"\n[ERRO] O treino desta execução não terminou (sem train/DONE em {pasta}).")
    with open(os.path.join(pasta, "train", "args.json"), encoding="utf-8") as f:
        treino = json.load(f)

    job = runs.Job(pasta, "test", args.overwrite)
    if not job.iniciar():
        return 0
    try:
        testar(args, job, cfg, treino)
        job.concluir()
    except BaseException as erro:
        job.falhar(erro)
        raise
    return 0

if __name__ == "__main__":
    sys.exit(main())
