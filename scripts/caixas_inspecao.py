"""
Anotação por caixa da inspeção visual (Proximos_passos.md, passo 3), para aplicar um `conf` maior depois da inspeção.

Um `conf` maior só tira as caixas de score menor e não muda o resultado das outras (as caixas de maior score escolhem
os pixels primeiro, e a contenção descarta a de menor score). Então B, C e as caixas inteiras ruins de um `conf` maior
saem da inspeção feita com 0,5, tirando as caixas abaixo dele. Para isso é preciso saber, caixa a caixa, se ela está
certa e, em cada rodada, se a máscara (ou a caixa inteira) dela é boa.

    python scripts/caixas_inspecao.py modelo passo3 --imagens airplane_313 ...   # planilha CSV para anotar
    python scripts/caixas_inspecao.py conferir                                     # confere com os deteccoes__*.csv
    python scripts/caixas_inspecao.py linhas --lote 3        # C, B e caixas ruins por linha, no anotacao_claude.csv

O arquivo é data/inspecao/rodadas/anotacao_claude_caixas.csv, uma linha por caixa:
  lote, etapa, classe_cena, imagem, caixa (o # do CSV), classe, score, certa (sim / nao / regiao),
  r1..r5 (uma por rodada, na ordem de RODADAS): 'boa' ou 'ruim' quando a caixa virou nó-objeto (máscara ou caixa
  inteira) naquela rodada, vazio quando foi rejeitada; e observacao.
Nos lotes 1 e 2 (anotados por linha, em anotacao_claude.csv) só estão as caixas de score abaixo de 0,8, que é o que
muda com o `conf`; no lote 3 estão todas.
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RODADAS_DIR = os.path.join(PROJECT_ROOT, "data", "inspecao", "rodadas")
ARQUIVO = os.path.join(RODADAS_DIR, "anotacao_claude_caixas.csv")
RODADAS = ["margem-0.25__proporcao-nao__quadrado-nao", "margem-0.25__proporcao-nao__quadrado-sim",
           "margem-0.25__proporcao-sim__quadrado-nao", "margem-0.50__proporcao-nao__quadrado-nao",
           "margem-0.50__proporcao-sim__quadrado-nao"]
COLUNAS = ["lote", "etapa", "classe_cena", "imagem", "caixa", "classe", "score", "certa", "r1", "r2", "r3", "r4", "r5",
           "observacao"]


def resultado_curto(r):
    """M = máscara, C = caixa inteira de máscara rejeitada, R = caixa de classe de região, - = rejeitada."""
    if r == "nó-objeto":
        return "M"
    if r == "nó-objeto (caixa inteira)":
        return "R"
    if r.startswith("nó-objeto (caixa inteira;"):
        return "C"
    return "-"


def ler_deteccoes(etapa):
    """{(imagem, caixa): {"classe", "score", "classe_cena", rodada: resultado curto}}."""
    caixas = defaultdict(dict)
    for caminho in glob.glob(os.path.join(RODADAS_DIR, etapa, "deteccoes__*.csv")):
        with open(caminho, encoding="utf-8") as f:
            for l in csv.DictReader(f):
                d = caixas[(l["imagem"], int(l["#"]))]
                d.update({"classe": l["classe"], "score": float(l["score"]), "classe_cena": l["classe_cena"]})
                d[l["rodada"]] = resultado_curto(l["resultado"])
    return caixas


def ler():
    if not os.path.exists(ARQUIVO):
        return []
    with open(ARQUIVO, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def conferir():
    """Cada linha anotada casa com o CSV de detecções (classe e score) e só tem boa/ruim onde a caixa virou nó."""
    problemas = 0
    deteccoes = {etapa: ler_deteccoes(etapa) for etapa in ("passo3", "passo3_controle", "passo4")}
    for l in ler():
        d = deteccoes[l["etapa"]].get((l["imagem"], int(l["caixa"])))
        if d is None or d["classe"] != l["classe"] or abs(d["score"] - float(l["score"])) > 1e-3:
            print(f"[!] {l['imagem']} #{l['caixa']}: não casa com o deteccoes (classe/score)")
            problemas += 1
            continue
        for k, rodada in enumerate(RODADAS, 1):
            virou_no = d.get(rodada) in ("M", "C")
            if bool(l[f"r{k}"]) != virou_no and l["certa"] != "regiao":
                print(f"[!] {l['imagem']} #{l['caixa']} r{k}: anotado '{l[f'r{k}']}', resultado {d.get(rodada)}")
                problemas += 1
    print(f"{len(ler())} caixas anotadas, {problemas} problemas")
    return problemas


def modelo(etapa, imagens, lote):
    """Linhas em branco (certa e r1..r5 a preencher) para as caixas das imagens, com o resultado de cada rodada."""
    deteccoes = ler_deteccoes(etapa)
    w = csv.writer(sys.stdout)
    for (imagem, caixa), d in sorted(deteccoes.items()):
        if imagem in imagens:
            w.writerow([lote, etapa, d["classe_cena"], imagem, caixa, d["classe"], f"{d['score']:.3f}", "",
                        *[d.get(r, "?") for r in RODADAS], ""])


def linhas(lote):
    """
    Escreve no anotacao_claude.csv (por linha, o que a planilha lê) as linhas do passo 3 das imagens do lote, tiradas da
    anotação por caixa: C = caixas certas (fora as de região); por rodada, B = caixas certas que viraram máscara boa e
    caixas inteiras ruins = caixas inteiras (máscara rejeitada) julgadas ruins. As linhas antigas dessas imagens saem.
    """
    destino = os.path.join(RODADAS_DIR, "anotacao_claude.csv")
    det = ler_deteccoes("passo3")
    caixas = [l for l in ler() if int(l["lote"]) == lote and l["etapa"] == "passo3"]
    por_imagem = defaultdict(list)
    for l in caixas:
        por_imagem[l["imagem"]].append(l)
    with open(destino, newline="", encoding="utf-8") as f:
        existentes = list(csv.DictReader(f))
    colunas = list(existentes[0].keys())
    novas = []
    for imagem, cxs in sorted(por_imagem.items()):
        classe = cxs[0]["classe_cena"]
        id_imagem = imagem[len(classe) + 1:]
        duvida = "sim" if any("dúvida" in l["observacao"] for l in cxs) else ""
        obs_c = "; ".join(f"#{l['caixa']} {l['classe']}: {l['observacao']}" for l in cxs if l["certa"] == "nao" and l["observacao"])
        novas.append({"aba": "P3 caixas certas", "classe": classe, "imagem": id_imagem, "rodada": "",
                      "C": sum(l["certa"] == "sim" for l in cxs), "duvida": duvida, "observacao": obs_c})
        for k, rodada in enumerate(RODADAS, 1):
            res = lambda l: det[(imagem, int(l["caixa"]))].get(rodada)
            b = sum(l["certa"] == "sim" and res(l) == "M" and l[f"r{k}"] == "boa" for l in cxs)
            ruins = sum(res(l) == "C" and l[f"r{k}"] == "ruim" for l in cxs)
            n_cx = sum(res(l) == "C" for l in cxs)
            obs = "; ".join(f"#{l['caixa']} {l['observacao']}" for l in cxs if l["observacao"] and res(l) in ("M", "C"))
            novas.append({"aba": "P3 mascaras", "classe": classe, "imagem": id_imagem, "rodada": rodada, "B": b,
                          "caixas_ruins": ruins if n_cx else "", "duplicatas": 0, "duvida": duvida, "observacao": obs})
    feitas = {(n["aba"], n["classe"], str(n["imagem"])) for n in novas}
    existentes = [l for l in existentes if (l["aba"], l["classe"], l["imagem"]) not in feitas]
    with open(destino + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, colunas, extrasaction="ignore")
        w.writeheader()
        w.writerows(existentes + [{c: n.get(c, "") for c in colunas} for n in novas])
    os.replace(destino + ".tmp", destino)
    print(f"{len(por_imagem)} imagens do lote {lote} -> {len(novas)} linhas em {destino}")


def main():
    parser = argparse.ArgumentParser(description="Anotação por caixa da inspeção visual")
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("modelo")
    m.add_argument("etapa", choices=["passo3", "passo3_controle", "passo4"])
    m.add_argument("--imagens", nargs="+", required=True)
    m.add_argument("--lote", type=int, default=3)
    sub.add_parser("conferir")
    li = sub.add_parser("linhas")
    li.add_argument("--lote", type=int, default=3)
    args = parser.parse_args()
    if args.cmd == "modelo":
        modelo(args.etapa, set(args.imagens), args.lote)
    elif args.cmd == "linhas":
        linhas(args.lote)
    else:
        sys.exit(1 if conferir() else 0)


if __name__ == "__main__":
    main()
