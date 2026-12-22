"""
Regras dos passos 3 e 4 da inspeção visual (Proximos_passos.md) aplicadas à anotação do Claude, por conjunto de
imagens (lotes 1–2 e lote 3) e no conjunto único, com um `conf` maior aplicado depois (filtrando as caixas pelo score).

    python scripts/analise_inspecao.py [--conf 0.7] [--saida doc/inspecao_numeros.md]

Entradas, em data/inspecao/rodadas/:
  anotacao_claude.csv         lotes 1 e 2, por linha (C por imagem; B e caixas inteiras ruins por rodada; passo 4;
                              controles)
  anotacao_claude_caixas.csv  por caixa: nos lotes 1 e 2, só as de score < 0,8 (o que muda com o `conf`); no lote 3,
                              todas
  sorteio_imagens.csv         o lote de cada imagem (as que não estão lá são do lote 1)
  passo*/deteccoes__*.csv     o resultado de cada caixa em cada rodada

Saídas: as tabelas no terminal e, com --saida, num arquivo Markdown.
"""
import argparse
import csv
import glob
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from caixas_inspecao import ARQUIVO as CAIXAS, RODADAS, ler_deteccoes, RODADAS_DIR

CURTO = dict(zip(RODADAS, ["m0,25", "m0,25 quadrado", "m0,25 proporção", "m0,50", "m0,50 proporção"]))
LINHAS = os.path.join(RODADAS_DIR, "anotacao_claude.csv")
SORTEIO = os.path.join(RODADAS_DIR, "sorteio_imagens.csv")
CONFS = (0.5, 0.6, 0.7, 0.8)
REGIOES_P3 = {"groundtrackfield", "harbor", "stadium"}   # classes_caixa_inteira quando os painéis foram gerados
# Ordem de desempate (Proximos_passos.md, passo 3): menor margem; depois, sem manter a proporção (o recorte quadrado
# não liga u2net_manter_proporcao); depois, a maior B.
DESEMPATE = {RODADAS[0]: (0.25, 0), RODADAS[1]: (0.25, 0), RODADAS[2]: (0.25, 1), RODADAS[3]: (0.50, 0), RODADAS[4]: (0.50, 1)}


def lotes():
    lote = {}
    if os.path.exists(SORTEIO):
        with open(SORTEIO, newline="", encoding="utf-8") as f:
            for l in csv.DictReader(f):
                if l["resultado"] == "aceita":
                    lote[l["imagem"]] = int(l["lote"])
    return lote


def ler_csv(caminho):
    with open(caminho, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------
# Passo 3: B, C e caixas inteiras por imagem e rodada, com um conf
# ------------------------------------------------------------------
def imagens_passo3(conf):
    """
    {imagem: {"lote", "classe", "C", rodada: (B, caixas inteiras, ruins)}} no `conf` dado, só imagens com C > 0.
    Lotes 1 e 2: a anotação por linha menos as caixas de score < conf (anotadas por caixa). Lote 3: só por caixa.
    """
    lote_de = lotes()
    det = ler_deteccoes("passo3")
    caixas = [l for l in ler_csv(CAIXAS) if l["etapa"] == "passo3"] if os.path.exists(CAIXAS) else []
    por_imagem_caixas = defaultdict(list)
    for l in caixas:
        por_imagem_caixas[l["imagem"]].append(l)
    # Caixas inteiras de máscara rejeitada por imagem e rodada, no conf (do deteccoes; só score >= 0,8 viram caixa inteira)
    cx = defaultdict(int)
    for (imagem, _), d in det.items():
        for r in RODADAS:
            if d.get(r) == "C" and d["score"] >= conf:
                cx[(imagem, r)] += 1
    resultado = {}
    linhas = ler_csv(LINHAS)
    C_linhas = {f"{l['classe']}_{l['imagem']}": int(l["C"]) for l in linhas if l["aba"] == "P3 caixas certas" and l["C"] != ""}
    B_linhas = {(f"{l['classe']}_{l['imagem']}", l["rodada"]): (int(l["B"]), int(l["caixas_ruins"] or 0))
                for l in linhas if l["aba"] == "P3 mascaras" and l["B"] != ""}
    # Lotes 1 e 2 (anotação por linha); o lote 3 vai pelo caminho por caixa, que tem todas as caixas
    for imagem, c in C_linhas.items():
        if lote_de.get(imagem, 1) == 3:
            continue
        abaixo = [l for l in por_imagem_caixas[imagem] if float(l["score"]) < conf]
        c_conf = c - sum(l["certa"] == "sim" for l in abaixo)
        if c_conf <= 0:
            continue
        classe = imagem.rsplit("_", 1)[0]
        reg = {"lote": lote_de.get(imagem, 1), "classe": classe, "C": c_conf}
        for k, r in enumerate(RODADAS, 1):
            b, ruins = B_linhas[(imagem, r)]
            b -= sum(l["certa"] == "sim" and l[f"r{k}"] == "boa" and det[(imagem, int(l["caixa"]))].get(r) == "M" for l in abaixo)
            reg[r] = (b, cx[(imagem, r)], ruins)
        resultado[imagem] = reg
    # Lote 3 (anotação por caixa)
    for imagem, cxs in por_imagem_caixas.items():
        if lote_de.get(imagem, 1) != 3:
            continue
        acima = [l for l in cxs if float(l["score"]) >= conf]
        c_conf = sum(l["certa"] == "sim" for l in acima)
        if c_conf <= 0:
            continue
        reg = {"lote": lote_de.get(imagem, 3), "classe": cxs[0]["classe_cena"], "C": c_conf}
        for k, r in enumerate(RODADAS, 1):
            res = lambda l: det[(imagem, int(l["caixa"]))].get(r)
            b = sum(l["certa"] == "sim" and res(l) == "M" and l[f"r{k}"] == "boa" for l in acima)
            ruins = sum(res(l) == "C" and l[f"r{k}"] == "ruim" for l in acima)
            reg[r] = (b, cx[(imagem, r)], ruins)
        resultado[imagem] = reg
    return resultado


def somar(imagens, nomes):
    """{rodada: [B, C, caixas inteiras, ruins]}."""
    s = {r: [0, 0, 0, 0] for r in RODADAS}
    for n in nomes:
        reg = imagens[n]
        for r in RODADAS:
            b, cx, ruins = reg[r]
            s[r][0] += b
            s[r][1] += reg["C"]
            s[r][2] += cx
            s[r][3] += ruins
    return s


def vencedora(soma):
    """Regra do passo 3: maior B (C é igual em todas as rodadas); empate de até 2 caixas -> desempate."""
    melhor = max(v[0] for v in soma.values())
    empate = [r for r in RODADAS if melhor - soma[r][0] <= 2]
    return min(empate, key=lambda r: (*DESEMPATE[r], -soma[r][0])), empate


def bootstrap(imagens, nomes, a, b, n=5000, semente=0):
    """IC de 95% da diferença de B/C entre as rodadas a e b, reamostrando imagens."""
    rng = random.Random(semente)
    difs = []
    for _ in range(n):
        amostra = [rng.choice(nomes) for _ in nomes]
        s = somar(imagens, amostra)
        c = s[a][1]
        difs.append((s[a][0] - s[b][0]) / c if c else 0.0)
    difs.sort()
    return difs[int(0.025 * n)], difs[int(0.975 * n)], sum(d > 0 for d in difs) / n


# ------------------------------------------------------------------
# Precisão das caixas por conf (caixas de objeto, fora as de classe de região)
# ------------------------------------------------------------------
def precisao_por_conf():
    """{conjunto: {conf: (certas, total)}} das caixas de objeto do passo 3."""
    lote_de = lotes()
    det = ler_deteccoes("passo3")
    caixas = {(l["imagem"], int(l["caixa"])): l for l in ler_csv(CAIXAS) if l["etapa"] == "passo3"}
    linhas = ler_csv(LINHAS)
    C_linhas = {f"{l['classe']}_{l['imagem']}": int(l["C"]) for l in linhas if l["aba"] == "P3 caixas certas" and l["C"] != ""}
    # Lotes 1 e 2: as caixas de score >= 0,8 não estão no arquivo por caixa; as certas são C menos as certas abaixo de 0,8.
    out = defaultdict(lambda: {c: [0, 0] for c in CONFS})
    por_imagem = defaultdict(list)
    for (imagem, n), d in det.items():
        por_imagem[imagem].append((n, d))
    for imagem, lista in por_imagem.items():
        lote = lote_de.get(imagem, 1)
        conjunto = "lotes 1-2" if lote in (1, 2) else "lote 3"
        # Caixas de classe de região (classes_caixa_inteira do passo 3) ficam fora, aceitas ou não.
        objetos = [(n, d) for n, d in lista if d["classe"] not in REGIOES_P3]
        if conjunto == "lotes 1-2":
            if imagem not in C_linhas:
                continue
            certas_baixas = {n for n, d in objetos if (imagem, n) in caixas and caixas[(imagem, n)]["certa"] == "sim"}
            erradas_baixas = {n for n, d in objetos if (imagem, n) in caixas and caixas[(imagem, n)]["certa"] == "nao"}
            altas = [(n, d) for n, d in objetos if (imagem, n) not in caixas]
            certas_altas = C_linhas[imagem] - len(certas_baixas)
            for conf in CONFS:
                total = sum(d["score"] >= conf for n, d in objetos)
                certas = certas_altas * (1 if conf <= 0.8 else 0) + sum(det[(imagem, n)]["score"] >= conf for n in certas_baixas)
                # as altas (>= 0,8) entram em todos os conf desta lista
                out[conjunto][conf][0] += certas
                out[conjunto][conf][1] += total
        else:
            for conf in CONFS:
                for n, d in objetos:
                    if d["score"] >= conf and (imagem, n) in caixas:
                        out[conjunto][conf][1] += 1
                        out[conjunto][conf][0] += caixas[(imagem, n)]["certa"] == "sim"
    for conf in CONFS:
        out["lotes 1-3"][conf] = [out["lotes 1-2"][conf][0] + out["lote 3"][conf][0],
                                  out["lotes 1-2"][conf][1] + out["lote 3"][conf][1]]
    return out


# ------------------------------------------------------------------
# Passo 4 e controles
# ------------------------------------------------------------------
CLASSE_DO_DETECTOR = {"airport": "airport", "stadium": "stadium", "ground_track_field": "groundtrackfield",
                      "golf_course": "golffield", "harbor_port": "harbor"}


def passo4(conf=0.5):
    """
    {conjunto: {classe: {rodada: Counter(representação)}}}, da anotação por linha (todos os lotes). Com `conf`, a imagem
    só conta se tiver uma caixa da classe de região da cena com score >= conf (as outras sairiam com o `conf` maior).
    """
    lote_de = lotes()
    maior = defaultdict(float)
    for (imagem, _), d in ler_deteccoes("passo4").items():
        maior[(imagem, d["classe"])] = max(maior[(imagem, d["classe"])], d["score"])
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for l in ler_csv(LINHAS):
        if l["aba"] == "P4 regioes" and l["melhor_representacao"]:
            nome = f"{l['classe']}_{l['imagem']}"
            if maior[(nome, CLASSE_DO_DETECTOR[l["classe"]])] < conf:
                continue
            conjunto = "lotes 1-2" if lote_de.get(nome, 1) in (1, 2) else "lote 3"
            for c in (conjunto, "lotes 1-3"):
                out[c][l["classe"]][l["rodada"]][l["melhor_representacao"]] += 1
    return out


def controles():
    lote_de = lotes()
    out = defaultdict(lambda: defaultdict(int))
    imagens = defaultdict(set)
    for l in ler_csv(LINHAS):
        if l["aba"] == "Controles" and l["nos_objeto_errados"] != "":
            nome = f"{l['classe']}_{l['imagem']}"
            conjunto = "lotes 1-2" if lote_de.get(nome, 1) in (1, 2) else "lote 3"
            out[conjunto][l["rodada"]] += int(l["nos_objeto_errados"])
            imagens[conjunto].add(nome)
    return out, imagens


# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Regras da inspeção aplicadas à anotação do Claude")
    parser.add_argument("--conf", type=float, default=None, help="conf para o passo 3 (padrão: o da regra dos 90%%)")
    parser.add_argument("--saida", default=None, help="Arquivo Markdown com as tabelas")
    args = parser.parse_args()
    linhas_md = []
    p = lambda s="": (print(s), linhas_md.append(s))

    # conf
    prec = precisao_por_conf()
    p("## Precisão das caixas de objeto por `conf` (passo 3, fora as de classe de região)\n")
    p("| conjunto | " + " | ".join(f"`conf` {c}" for c in CONFS) + " |")
    p("|---|" + "---|" * len(CONFS))
    for conjunto in ("lotes 1-2", "lote 3", "lotes 1-3"):
        p(f"| {conjunto} | " + " | ".join(f"{a}/{t} = {a / t:.1%}" if t else "-" for a, t in (prec[conjunto][c] for c in CONFS)) + " |")
    candidatos = [c for c in CONFS[1:] if prec["lotes 1-3"][c][1] and prec["lotes 1-3"][c][0] / prec["lotes 1-3"][c][1] >= 0.9]
    conf_regra = min(candidatos) if candidatos else max(CONFS[1:], key=lambda c: prec["lotes 1-3"][c][0] / max(prec["lotes 1-3"][c][1], 1))
    conf = args.conf or conf_regra
    p(f"\nRegra (menor `conf` em 0,6, 0,7 ou 0,8 com pelo menos 90% de caixas certas nos lotes 1 a 3): **{conf_regra}**."
      + (f" Tabelas abaixo com `conf` {conf}." if conf != conf_regra else ""))

    # passo 3
    for conf_tab in sorted({0.5, conf}):
        imagens = imagens_passo3(conf_tab)
        p(f"\n## Passo 3 com `conf` {conf_tab}\n")
        p("| rodada | " + " | ".join(["lotes 1-2: B/C", "lote 3: B/C", "lotes 1-3: B/C", "lotes 1-3: caixas inteiras ruins"]) + " |")
        p("|---|---|---|---|---|")
        conjuntos = {"lotes 1-2": [n for n, r in imagens.items() if r["lote"] in (1, 2)],
                     "lote 3": [n for n, r in imagens.items() if r["lote"] == 3]}
        conjuntos["lotes 1-3"] = conjuntos["lotes 1-2"] + conjuntos["lote 3"]
        somas = {c: somar(imagens, ns) for c, ns in conjuntos.items()}
        for r in RODADAS:
            celulas = []
            for c in ("lotes 1-2", "lote 3", "lotes 1-3"):
                b, cc, _, _ = somas[c][r]
                celulas.append(f"{b}/{cc} = {b / cc:.1%}" if cc else "-")
            _, _, n_cx, ruins = somas["lotes 1-3"][r]
            celulas.append(f"{ruins}/{n_cx}" + (f" = {ruins / n_cx:.0%}" if n_cx else ""))
            p(f"| {CURTO[r]} | " + " | ".join(celulas) + " |")
        p("")
        for c, ns in conjuntos.items():
            if not ns:
                continue
            v, empate = vencedora(somas[c])
            p(f"- {c} ({len(ns)} imagens com caixa certa): vence **{CURTO[v]}**; empate: {', '.join(CURTO[r] for r in empate)}; "
              f"caixas inteiras ruins na vencedora: {somas[c][v][3]}/{somas[c][v][2]}.")
        todas = conjuntos["lotes 1-3"]
        if todas:
            v, empate = vencedora(somas["lotes 1-3"])
            for outra in RODADAS:
                if outra != v:
                    lo, hi, p_pos = bootstrap(imagens, todas, v, outra)
                    p(f"  - B/C de {CURTO[v]} menos {CURTO[outra]}: IC 95% [{lo:+.1%}, {hi:+.1%}] "
                      f"(reamostrando as {len(todas)} imagens; {p_pos:.0%} das reamostras a favor de {CURTO[v]})")
        if conf_tab == conf and todas:
            p("\nB/C por classe nos lotes 1 a 3:\n")
            p("| classe | " + " | ".join(CURTO[r] for r in RODADAS) + " | lotes 1-2 / lote 3 (todas as rodadas) |")
            p("|---|" + "---|" * (len(RODADAS) + 1))
            for classe in sorted({imagens[n]["classe"] for n in todas}):
                ns = [n for n in todas if imagens[n]["classe"] == classe]
                s = somar(imagens, ns)
                por_lote = []
                for c in ("lotes 1-2", "lote 3"):
                    s_l = somar(imagens, [n for n in ns if n in conjuntos[c]])
                    b = sum(s_l[r][0] for r in RODADAS); cc = sum(s_l[r][1] for r in RODADAS)
                    por_lote.append(f"{b / cc:.0%}" if cc else "-")
                p(f"| {classe} | " + " | ".join(f"{s[r][0]}/{s[r][1]}" for r in RODADAS) + f" | {' / '.join(por_lote)} |")

    # passo 4
    p4 = passo4(conf)
    p(f"\n## Passo 4: melhor representação (imagens por classe e rodada), `conf` {conf}\n")
    for conjunto in ("lotes 1-2", "lote 3", "lotes 1-3"):
        p(f"**{conjunto}**\n")
        p("| classe | " + " | ".join(CURTO[r] for r in RODADAS) + " |")
        p("|---|" + "---|" * len(RODADAS))
        for classe in sorted(p4[conjunto]):
            celulas = []
            for r in RODADAS:
                cont = p4[conjunto][classe][r]
                n = sum(cont.values())
                top, k = cont.most_common(1)[0] if cont else ("-", 0)
                ganha = top if k * 2 > n or (n == 3 and k >= 2) else "máscara (sem maioria)"
                celulas.append(f"{ganha} ({', '.join(f'{x} {y}' for x, y in cont.most_common())})" if n else "-")
            p(f"| {classe} | " + " | ".join(celulas) + " |")
        p("")

    # controles
    ctrl, imgs = controles()
    p("## Controles: nós-objeto errados por rodada\n")
    for conjunto in ("lotes 1-2", "lote 3"):
        if imgs[conjunto]:
            p(f"- {conjunto} ({len(imgs[conjunto])} imagens): " + ", ".join(f"{CURTO[r]} {ctrl[conjunto][r]}" for r in RODADAS))

    if args.saida:
        with open(args.saida, "w", encoding="utf-8") as f:
            f.write("\n".join(linhas_md) + "\n")
        print(f"\nTabelas em {args.saida}")


if __name__ == "__main__":
    main()
