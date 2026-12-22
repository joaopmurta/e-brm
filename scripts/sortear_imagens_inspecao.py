"""
Sorteia imagens a mais para a inspeção visual (Proximos_passos.md, passo 3), sem repetir as já vistas.

    python scripts/sortear_imagens_inspecao.py --lote 2 --seed 1 airplane:2 bridge:2 overpass:2

Por classe de cena, as imagens do split_500 são embaralhadas com uma semente própria da classe ("<seed>:<classe>"),
e a ordem não depende do que já foi inspecionado. Percorrendo essa ordem, a imagem que já tem painel em
data/inspecao/rodadas/ (ou que já foi sorteada antes) é pulada, e nas outras roda só o detector, com os valores da
geração (DIOR, conf 0,5, min_size 256). O critério de aceite (--criterio):
  u2net   (padrão) pelo menos uma caixa que chega ao U2-Net: classe fora de classes_caixa_inteira e os dois lados com
          pelo menos min_caixa_px. Imagem sem caixa assim não muda a contagem B/C de nenhuma rodada (passo 3).
  regiao  pelo menos uma caixa de classe de região (airport, golffield, groundtrackfield, harbor, stadium): passo 4.
  nenhum  sem filtro (controles): roda o detector só para registrar as caixas.

Cada imagem testada (aceita ou pulada) vai para data/inspecao/rodadas/sorteio_imagens.csv. No fim saem os nomes
aceitos, para o --imagens do inspect_graphs.py (shell/inspecao_rodadas.sh).
"""
import argparse
import csv
import glob
import os
import random
import re
import sys
from datetime import date

import torch
import torchvision.transforms as T

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "src", "graph_builder"))
import dataset_parallel as dp
from src.utils.graph_utils import PARAMS_ERAG
from inspect_graphs import CONF_DA_INSPECAO, REGIOES_DA_INSPECAO, Modelos, imagens_por_classe

RODADAS_DIR = os.path.join(PROJECT_ROOT, "data", "inspecao", "rodadas")
REGISTRO = os.path.join(RODADAS_DIR, "sorteio_imagens.csv")
COLUNAS = ["lote", "data", "seed", "classe_cena", "imagem", "posicao", "caixas", "caixas_para_o_u2net", "caixas_de_regiao",
           "criterio", "resultado"]
PADRAO_PNG = re.compile(r"^(?P<classe>.+?)__(?P<id>[^_]+)__margem-")


def ja_vistas():
    """Nomes (classe_id) com painel em data/inspecao/rodadas/ e os já sorteados; e os (lote, classe, critério) já sorteados."""
    nomes = set()
    for png in glob.glob(os.path.join(RODADAS_DIR, "*", "*", "*.png")):
        m = PADRAO_PNG.match(os.path.basename(png))
        if m:
            nomes.add(f"{m['classe']}_{m['id']}")
    lotes = set()   # (lote, classe, critério) já sorteados
    if os.path.exists(REGISTRO):
        with open(REGISTRO, newline="", encoding="utf-8") as f:
            for linha in csv.DictReader(f):
                lotes.add((int(linha["lote"]), linha["classe_cena"], linha["criterio"]))
                if linha["resultado"] == "aceita":
                    nomes.add(linha["imagem"])
    return nomes, lotes


REGIOES_P4 = {"airport", "golffield", "groundtrackfield", "harbor", "stadium"}   # classes do detector do passo 4


def contar_caixas(caminho, detector, classes, conf, device):
    """(caixas acima do conf, caixas que chegariam ao U2-Net, caixas de classe de região do passo 4)."""
    imagem = dp.ler_imagem(caminho)
    with torch.no_grad():
        preds = detector(T.ToTensor()(imagem).unsqueeze(0).to(device))[0]
    manter = preds["scores"] >= conf
    caixas = preds["boxes"][manter].cpu().numpy().astype(int)
    rotulos = preds["labels"][manter].cpu().numpy()
    # Classes de região da inspeção (as do PARAMS_ERAG quando os lotes 2 e 3 foram sorteados), não as finais.
    minimo, regioes = PARAMS_ERAG["min_caixa_px"], set(REGIOES_DA_INSPECAO)
    para_o_u2net = sum(classes[int(r)] not in regioes and (x2 - x1) >= minimo and (y2 - y1) >= minimo
                       for (x1, y1, x2, y2), r in zip(caixas, rotulos))
    de_regiao = sum(classes[int(r)] in REGIOES_P4 for r in rotulos)
    return len(caixas), int(para_o_u2net), int(de_regiao)


def main():
    parser = argparse.ArgumentParser(description="Sorteio de imagens a mais para a inspeção visual")
    parser.add_argument("pedidos", nargs="+", help="classe:quantidade, por exemplo airplane:2")
    parser.add_argument("--lote", type=int, required=True, help="Número do lote, gravado no registro (2, 3, ...)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--subset", type=int, default=500)
    parser.add_argument("--detector", default="dior", choices=sorted(dp.DETECTORES))
    parser.add_argument("--criterio", default="u2net", choices=["u2net", "regiao", "nenhum"])
    args = parser.parse_args()

    pedidos = [(p.split(":")[0], int(p.split(":")[1])) for p in args.pedidos]
    # Só treino e validação: imagem de teste não entra em decisão de método (achado de 5/11/2026: os lotes 1 a 3
    # tinham 20 imagens de teste, que saem das métricas de teste).
    imagens, _ = dp.carregar_split(args.subset)
    permitidas = {os.path.basename(c).split(".")[0] for c, _, sp in imagens if sp in ("train", "validation")}
    por_classe = {classe: {n: c for n, c in nomes.items() if n in permitidas}
                  for classe, nomes in imagens_por_classe(args.subset).items()}
    desconhecidas = [classe for classe, _ in pedidos if classe not in por_classe]
    if desconhecidas:
        raise SystemExit(f"Classes fora do split: {desconhecidas}")
    vistas, lotes = ja_vistas()
    repetidas = [classe for classe, _ in pedidos if (args.lote, classe, args.criterio) in lotes]
    if repetidas:
        raise SystemExit(f"O lote {args.lote} já tem sorteio de {repetidas} em {REGISTRO}; use outro número.")

    modelos = Modelos()
    detector, classes = modelos.detector(args.detector, PARAMS_ERAG["detector_min_size"])
    conf = CONF_DA_INSPECAO if args.detector == "dior" else dp.CONF_DO_DETECTOR[args.detector]   # o da inspeção
    registro, aceitas = [], []
    for classe, quantidade in pedidos:
        ordem = sorted(por_classe[classe])
        random.Random(f"{args.seed}:{classe}").shuffle(ordem)
        n = 0
        for posicao, nome in enumerate(ordem, 1):
            if n == quantidade:
                break
            if nome in vistas:
                continue
            caixas, para_o_u2net, de_regiao = contar_caixas(por_classe[classe][nome], detector, classes, conf, modelos.device)
            aceita = {"u2net": para_o_u2net > 0, "regiao": de_regiao > 0, "nenhum": True}[args.criterio]
            resultado = "aceita" if aceita else f"pulada: critério {args.criterio}"
            registro.append([args.lote, date.today().isoformat(), args.seed, classe, nome, posicao, caixas, para_o_u2net,
                             de_regiao, args.criterio, resultado])
            print(f"{nome}: {caixas} caixas, {para_o_u2net} para o U2-Net, {de_regiao} de região -> {resultado}", flush=True)
            if aceita:
                aceitas.append(nome)
                n += 1
        if n < quantidade:
            print(f"[ATENÇÃO] {classe}: só {n} de {quantidade} imagens com caixa para o U2-Net")

    novo = not os.path.exists(REGISTRO)
    with open(REGISTRO, "a", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        if novo:
            escritor.writerow(COLUNAS)
        escritor.writerows(registro)
    print(f"\nRegistro em {REGISTRO}\nAceitas ({len(aceitas)}): {' '.join(aceitas)}")


if __name__ == "__main__":
    main()
