"""
Treino de uma execução: (configuração, semente) com o BRM ou a GCN.
Train_Test_Validation.md, itens 3.1, 3.4 e 3.6.

    python scripts/train.py --config_id b --seed 1 --subset 500
    python scripts/train.py --config_id a --seed 1 --subset 500 --lambda_obj 0      # só cena
    python scripts/train.py --config_id a --seed 1 --subset 500 --modelo gcn        # segunda arquitetura

Ajuste de hiperparâmetros (na validação, com a configuração b; fica em runs/ajuste_{etiqueta}/
e não entra na matriz):
    python scripts/train.py --config_id b --seed 1 --subset 500 --ajuste drop02 --hp DROPOUT=0.2

O melhor modelo é o de maior acurácia de CENA na validação (P5). O teste é um script à parte.
"""
import os
import sys
import csv
import json
import time
import shutil
import argparse
from datetime import datetime
from importlib import metadata

import torch
from sklearn.metrics import average_precision_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
from src import hparams as hp
from src.utils import runs
from src.utils.graph_dataset import resolver_config, carregar_conjuntos, dp
from src.utils.manifest import descrever_ambiente
from src.utils.treino import (set_seed, criar_modelo, contar_parametros, criar_loader, forward_lote, prever,
                              pos_weight_do_treino, JointLoss, MODELOS)

COLUNAS_LOG = ["epoca", "tempo_s", "lr", "perda_treino_cena", "perda_treino_objetos", "acc_treino_modo_treino",
               "acc_treino_modo_eval", "perda_val", "acc_val", "dif_treino_val", "mAP_objetos_val", "melhor_acc_val",
               "epocas_sem_melhora"]


def argumentos(descricao):
    """Os mesmos argumentos no treino e no teste: o teste localiza a execução pelo mesmo caminho."""
    parser = argparse.ArgumentParser(description=descricao)
    parser.add_argument("--config_id", default=None, help="Configuração do configs.yaml (obrigatório)")
    parser.add_argument("--seed", type=int, required=True, help="Semente de inicialização e de embaralhamento. Não muda a divisão dos dados")
    parser.add_argument("--lambda_obj", type=float, default=hp.LAMBDA_OBJ, help=f"Peso da perda de objetos (padrão {hp.LAMBDA_OBJ}); 0 = só cena")
    parser.add_argument("--subset", type=int, default=0, help="Imagens por classe (500 = piloto). Sem ele, dataset completo")
    parser.add_argument("--target_nodes", type=int, default=50, help="Escolhe a pasta de grafos N_{N}")
    parser.add_argument("--modelo", default="brm", choices=sorted(MODELOS), help="brm (padrão) ou gcn (segunda arquitetura, grava em runs_gcn/)")
    parser.add_argument("--overwrite", action="store_true", help="Apaga a execução existente e a refaz")
    parser.add_argument("--ajuste", default=None, metavar="ETIQUETA", help="Modo de ajuste: grava em runs/ajuste_{ETIQUETA}/")
    parser.add_argument("--hp", nargs="*", default=[], metavar="CHAVE=valor", help=f"Só com --ajuste. Chaves: {', '.join(hp.AJUSTAVEIS)}")
    parser.add_argument("--embaralhar_rotulos", action="store_true",
                        help="Controle de vazamento: treina com os rótulos de cena embaralhados (exige --ajuste)")
    return parser

def aplicar_ajuste(args, parser):
    """Só o modo de ajuste, com etiqueta própria, pode sobrescrever o hparams.py."""
    if (args.hp or args.embaralhar_rotulos) and not args.ajuste:
        parser.error("--hp e --embaralhar_rotulos só valem com --ajuste ETIQUETA")
    for item in args.hp:
        chave, _, valor = item.partition("=")
        if chave not in hp.AJUSTAVEIS:
            parser.error(f"--hp {chave}: não é ajustável. Chaves: {', '.join(hp.AJUSTAVEIS)}")
        atual = getattr(hp, chave)
        setattr(hp, chave, valor.lower() in ("1", "true", "sim") if isinstance(atual, bool) else type(atual)(valor))

def treinar(args, job, cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(args.seed)

    conjuntos, info = carregar_conjuntos(cfg, args.subset, args.target_nodes)
    treino, validacao = conjuntos["train"], conjuntos["validation"]
    if args.embaralhar_rotulos:
        # [Controle de sanidade] Com os rótulos de treino embaralhados, a acurácia de teste tem
        # de cair para perto de 1/46. Se ficar bem acima, há vazamento.
        # A validação também é embaralhada (com outra permutação): ela escolhe o melhor checkpoint
        # e guia o agendador. Com os rótulos verdadeiros, a seleção escolhia a época em que mais
        # classes caíam por acaso no próprio rótulo (os rótulos de objeto, que não são embaralhados,
        # agrupam as imagens por classe no tronco), e esse acaso passava para o teste: 4,9% em vez
        # de ~2% na primeira execução, com a validação da última época em 3,0%.
        def embaralhar(conjunto, semente):
            ordem = torch.randperm(len(conjunto), generator=torch.Generator().manual_seed(semente))
            rotulos = [conjunto[i].y.clone() for i in ordem]
            conjunto = [g.clone() for g in conjunto]
            for g, y in zip(conjunto, rotulos):
                g.y = y
            return conjunto
        treino = embaralhar(treino, args.seed)
        validacao = embaralhar(validacao, args.seed + 1)

    tabela_clip = info["tabela_clip"].to(device)
    model = criar_modelo(args.modelo, cfg, len(info["classes"])).to(device)
    n_params, params_por_modulo = contar_parametros(model)
    loss_fn = JointLoss(args.lambda_obj, pos_weight_do_treino(treino).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.LR, betas=(0.9, 0.98), eps=1e-9, weight_decay=hp.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=hp.PACIENCIA_LR, min_lr=1e-6, factor=0.5)
    loader_treino = criar_loader(treino, embaralhar=True, seed=args.seed)
    loader_treino_eval = criar_loader(treino, embaralhar=False)
    loader_validacao = criar_loader(validacao, embaralhar=False)

    run_id = runs.id_da_execucao(args.modelo, args.subset, args.target_nodes, args.config_id, args.lambda_obj, args.seed, args.ajuste)
    # [3.4] Cabeçalho da execução, no terminal e (ao final) no args.json.
    print("\n" + "=" * 78)
    print(f"{run_id}\n{cfg['descricao']}")
    print(f"Grafos: {info['data_dir']} | treino {len(treino)}, validação {len(validacao)} | dispositivo: {device}")
    print(f"use_clip: {cfg['use_clip']} (clip: {cfg['clip']}) | use_is_object: {cfg['use_is_object']} | lambda_obj: {args.lambda_obj:g}")
    print(f"Parâmetros: {n_params} " + str(params_por_modulo))
    print(f"split {info['hash_split'][:12]} | manifesto {info['hash_manifesto'][:12]} | {hp.como_dicionario()}")
    if cfg.get("classes_de"):
        print(f"Vetor das classes da imagem: de {cfg['classes_de']} ({cfg['n_classes_imagem']} classes do detector), "
              f"manifesto {info['hash_manifesto_classes'][:12]}")
    print("=" * 78)

    melhor = {"epoca": 0, "acc_val": -1.0}
    sem_melhora, inicio = 0, time.time()
    with open(os.path.join(job.tmp, "train_log.csv"), "w", newline="", encoding="utf-8") as f_log:
        log = csv.DictWriter(f_log, fieldnames=COLUNAS_LOG)
        log.writeheader()
        for epoca in range(1, hp.EPOCHS + 1):
            inicio_epoca = time.time()
            model.train()
            soma_cena = soma_objetos = acertos = total = 0
            for lote in loader_treino:
                lote = lote.to(device)
                optimizer.zero_grad()
                logits_cena, logits_objetos = forward_lote(model, lote, tabela_clip, cfg)
                perda, perda_cena, perda_objetos = loss_fn(logits_cena, lote.y, logits_objetos, lote.y_obj)
                if not torch.isfinite(perda):
                    raise RuntimeError(f"Perda não finita na época {epoca}")     # falha explícita (item 3.6, regra 6)
                perda.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), hp.CLIP_GRAD)
                optimizer.step()
                n = lote.y.shape[0]
                soma_cena += float(perda_cena) * n; soma_objetos += float(perda_objetos) * n
                acertos += int((logits_cena.argmax(1) == lote.y).sum()); total += n

            cena, objetos, y, y_obj = prever(model, loader_validacao, tabela_clip, cfg, device)
            acc_val = float((cena.argmax(1) == y).float().mean())
            perda_val = float(torch.nn.functional.cross_entropy(cena, y))
            # [3.3] O mAP de objetos é registrado, mas NÃO escolhe o melhor modelo (P5).
            mAP = ""
            if args.lambda_obj > 0:
                com_positivos = y_obj.sum(0) > 0
                mAP = round(float(average_precision_score(y_obj[:, com_positivos].numpy(), objetos[:, com_positivos].numpy(), average="macro")), 4)
            # [P12] A acurácia de treino de toda época é medida em modo de treino (BatchNorm em
            # modo de treino). A medida limpa, em eval(), só a cada AVALIAR_TREINO_A_CADA épocas.
            acc_treino_eval = ""
            if epoca % hp.AVALIAR_TREINO_A_CADA == 0:
                c, _, yt, _ = prever(model, loader_treino_eval, tabela_clip, cfg, device)
                acc_treino_eval = round(float((c.argmax(1) == yt).float().mean()), 4)

            if acc_val > melhor["acc_val"]:
                melhor, sem_melhora = {"epoca": epoca, "acc_val": acc_val}, 0
                torch.save({"model_state_dict": model.state_dict(), "epoca": epoca, "acc_val": acc_val}, os.path.join(job.tmp, "best.pth"))
            else:
                sem_melhora += 1

            acc_treino = acertos / total
            linha = {"epoca": epoca, "tempo_s": round(time.time() - inicio_epoca, 2), "lr": optimizer.param_groups[0]["lr"],
                     "perda_treino_cena": round(soma_cena / total, 4), "perda_treino_objetos": round(soma_objetos / total, 4),
                     "acc_treino_modo_treino": round(acc_treino, 4), "acc_treino_modo_eval": acc_treino_eval,
                     "perda_val": round(perda_val, 4), "acc_val": round(acc_val, 4), "dif_treino_val": round(acc_treino - acc_val, 4),
                     "mAP_objetos_val": mAP, "melhor_acc_val": round(melhor["acc_val"], 4), "epocas_sem_melhora": sem_melhora}
            log.writerow(linha); f_log.flush()
            aviso = "  [!] possível sobreajuste" if linha["dif_treino_val"] > hp.LIMITE_SOBREAJUSTE else ""
            print(f"Época {epoca:3d} | {linha['tempo_s']:6.1f}s | lr {linha['lr']:.1e} | perda cena {linha['perda_treino_cena']:.4f} obj {linha['perda_treino_objetos']:.4f} | "
                  f"acc treino (modo treino) {acc_treino:.4f} | val: perda {perda_val:.4f} acc {acc_val:.4f} mAP {mAP} | "
                  f"melhor {melhor['acc_val']:.4f} (época {melhor['epoca']}) | sem melhora {sem_melhora}{aviso}")

            if sem_melhora >= hp.PACIENCIA_PARADA:
                print(f"[!] Parada antecipada na época {epoca}.")
                break
            scheduler.step(acc_val)

    tempo_total = time.time() - inicio
    # [Reprodutibilidade] Tudo que identifica a execução fica na pasta dela.
    shutil.copy(dp.CONFIGS_PATH, os.path.join(job.tmp, "configs.yaml"))
    shutil.copy(hp.__file__, os.path.join(job.tmp, "hparams.py"))
    ambiente = descrever_ambiente(PROJECT_ROOT)
    for pacote in ("torch_geometric", "torch_scatter"):
        try:
            ambiente[pacote] = metadata.version(pacote)
        except metadata.PackageNotFoundError:
            ambiente[pacote] = None
    with open(os.path.join(job.tmp, "args.json"), "w", encoding="utf-8") as f:
        json.dump({
            "run_id": run_id, "config_id": args.config_id, "descricao": cfg["descricao"], "config": cfg,
            "modelo": args.modelo, "semente": args.seed, "lambda_obj": args.lambda_obj,
            "subset": args.subset or "completo", "fase": runs.fase(args.subset), "target_nodes": args.target_nodes,
            "ajuste": args.ajuste or "", "rotulos_embaralhados": args.embaralhar_rotulos,
            "data_dir": info["data_dir"], "hash_split": info["hash_split"], "hash_manifesto": info["hash_manifesto"],
            "hash_manifesto_classes": info["hash_manifesto_classes"],
            "hparams": hp.como_dicionario(), "classes": info["classes"], "tags": info["tags"],
            "n_params": n_params, "n_params_por_modulo": params_por_modulo,
            "n_treino": len(treino), "n_val": len(validacao),
            "melhor_epoca": melhor["epoca"], "acc_val_melhor": melhor["acc_val"], "epocas_rodadas": epoca,
            "tempo_treino_s": round(tempo_total, 1), "dispositivo": str(device),
            "commit_git": ambiente["commit"], "ambiente": ambiente, "data_hora": datetime.now().isoformat(timespec="seconds"),
        }, f, indent=2, ensure_ascii=False)
    print(f"\nMelhor época: {melhor['epoca']} | melhor acurácia de validação: {melhor['acc_val']:.4f} | tempo total: {tempo_total:.0f}s")

def main(argv=None):
    parser = argumentos("Treino do BRM / GCN sobre os grafos de uma configuração")
    args = parser.parse_args(argv)
    aplicar_ajuste(args, parser)
    cfg = resolver_config(args.config_id)

    job = runs.Job(runs.pasta_da_execucao(args.modelo, args.subset, args.target_nodes, args.config_id, args.lambda_obj, args.seed, args.ajuste),
                   "train", args.overwrite)
    if not job.iniciar():
        return 0
    try:
        treinar(args, job, cfg)
        job.concluir()
    except BaseException as erro:
        job.falhar(erro)
        raise
    return 0

if __name__ == "__main__":
    sys.exit(main())
