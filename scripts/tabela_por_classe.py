"""
Tabela por cena dos testes finais (decisão do usuário em 13/11/2026): para cada uma das 46 cenas, a acurácia média das
sementes na referência e na configuração X, com o ganho entre parênteses e um * quando o IC 95% pareado por bootstrap
(reamostrando as imagens de teste daquela cena) exclui o zero. O * é descritivo, sem correção para as 46 comparações.

    python scripts/tabela_por_classe.py                          # finais: g contra a
    python scripts/tabela_por_classe.py --x i                    # i contra a
    python scripts/tabela_por_classe.py --subset 500             # ensaio com o piloto
    python scripts/tabela_por_classe.py --por_bloco 10 --ordem ganho

Grava em resultados/analise_brm_{full|subset500}_N50_lam1/:
  por_classe_{X}_{ref}.csv   uma linha por cena: imagens, acurácias, diferença, IC 95%, valor-p e o *
  por_classe_{X}_{ref}.tex   a tabela em LaTeX, em 4 blocos de cenas (linhas: cena / ref / X, com o ganho abaixo)
Nada é digitado à mão: os números saem de resultados/preds/ (os acertos por imagem de cada semente).
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src import hparams as hp
from src.utils import tabelas
from analyze import execucoes, acertos_por_imagem, bootstrap


def num(v, sinal=False):
    """Pontos percentuais com vírgula e uma casa; o sinal de menos em modo matemático."""
    texto = f"{abs(v):.1f}".replace(".", ",")
    if v < 0 and round(abs(v), 1) > 0:
        return f"$-${texto}"
    return ("+" if sinal else "") + texto


def por_classe(x, ref, linhas_x, linhas_ref, rng):
    acertos_x, fixas = acertos_por_imagem(linhas_x)
    acertos_ref, _ = acertos_por_imagem(linhas_ref)
    sementes = sorted(set(acertos_x.columns) & set(acertos_ref.columns))
    imagens = acertos_x.index.intersection(acertos_ref.index)
    if len(imagens) != len(acertos_x) or len(imagens) != len(acertos_ref):
        raise SystemExit(f"\n[ERRO] {x} e {ref} não têm as mesmas imagens de teste: a comparação pareada não vale.")
    ax, ar = acertos_x.loc[imagens, sementes].mean(axis=1), acertos_ref.loc[imagens, sementes].mean(axis=1)
    classe = fixas.loc[imagens, "classe_verdadeira"]
    tipos = tabelas.tipos_de_cena()
    linhas = []
    for nome in sorted(classe.unique()):
        m = classe == nome
        inferior, superior, p = bootstrap((ax[m] - ar[m]).values, rng)
        linhas.append({"classe": nome, "tipo": tipos.get(nome, ""), "n_imagens": int(m.sum()),
                       "sementes": " ".join(map(str, sementes)),
                       f"acc_{ref}": round(100 * ar[m].mean(), 2), f"acc_{x}": round(100 * ax[m].mean(), 2),
                       "diferenca": round(100 * (ax[m] - ar[m]).mean(), 2),
                       "ic95_inf": round(100 * inferior, 2), "ic95_sup": round(100 * superior, 2), "p_bootstrap": round(p, 4),
                       "marcada": bool(inferior > 0 or superior < 0)})
    return pd.DataFrame(linhas), sementes


# Nome de exibição: o MLRSNet grafa a pasta da piscina como "swimmimg_pool".
NOMES = {"swimmimg_pool": "swimming pool"}
EXTENSO = {1: "uma", 2: "duas", 3: "três", 4: "quatro", 5: "cinco"}


def tabela_latex(tab, x, ref, por_bloco, largura_cm, n_sementes):
    """
    Blocos equilibrados de até `por_bloco` cenas. Em cada bloco: os nomes das cenas, a acurácia da referência e a de X,
    com o ganho entre parênteses logo abaixo (ao lado, as 46 cenas não cabem em 4 blocos na largura do texto).
    """
    n_blocos = -(-len(tab) // por_bloco)
    tamanhos = [len(tab) // n_blocos + (1 if i < len(tab) % n_blocos else 0) for i in range(n_blocos)]
    inicios = np.cumsum([0] + tamanhos)
    blocos = [tab.iloc[inicios[i]:inicios[i + 1]] for i in range(n_blocos)]
    colunas = max(len(b) for b in blocos)
    coluna = (f">{{\\centering\\arraybackslash\\hyphenpenalty=10000\\exhyphenpenalty=10000}}"
              f"p{{{largura_cm:.2f}cm}}")
    saida = ["% Gerado por scripts/tabela_por_classe.py; não editar à mão.",
             "\\begin{table}[t]", "\\centering", "\\setlength{\\tabcolsep}{1.5pt}", "\\renewcommand{\\arraystretch}{0.85}",
             "\\noindent\\resizebox{\\textwidth}{!}{\\scriptsize%",
             f"\\begin{{tabular}}{{l*{{{colunas}}}{{{coluna}}}}}", "\\toprule"]
    for b, bloco in enumerate(blocos):
        vazias = " &" * (colunas - len(bloco))
        nomes = " & ".join(NOMES.get(n, n.replace("_", " ")) for n in bloco["classe"])
        saida.append(f" & {nomes}{vazias} \\\\")
        saida.append("\\midrule")
        saida.append(f"{ref} & " + " & ".join(num(v) for v in bloco[f"acc_{ref}"]) + f"{vazias} \\\\")
        celulas = [f"{num(v)}\\newline({num(d, sinal=True)}){'$^*$' if mk else ''}"
                   for v, d, mk in zip(bloco[f"acc_{x}"], bloco["diferenca"], bloco["marcada"])]
        saida.append(f"{x} & " + " & ".join(celulas) + f"{vazias} \\\\")
        saida.append("\\bottomrule" if b == len(blocos) - 1 else "\\midrule")
    saida += ["\\end{tabular}}%",
              f"\\caption{{Acurácia por cena no teste, em \\% (média das {EXTENSO.get(n_sementes, n_sementes)} sementes), "
              f"e, entre parênteses, a diferença entre {x} e {ref}. $^*$: intervalo de confiança de 95\\% sem o zero.}}",
              f"\\label{{tab:por_classe}}", "\\end{table}"]
    return "\n".join(saida) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tabela por cena: acurácia da referência e de X, com o ganho e o *")
    parser.add_argument("--x", default="g")
    parser.add_argument("--ref", default="a")
    parser.add_argument("--subset", type=int, default=0, help="500 = piloto; 0 = testes finais")
    parser.add_argument("--por_bloco", type=int, default=12, help="cenas por bloco da tabela (46 cenas)")
    parser.add_argument("--largura_cm", type=float, default=1.42, help="largura de cada coluna de cena (a tabela é ajustada à largura do texto)")
    parser.add_argument("--ordem", choices=["nome", "tipo", "ganho"], default="nome")
    parser.add_argument("--seed", type=int, default=0, help="semente do bootstrap")
    args = parser.parse_args(argv)

    resultados = pd.read_csv(os.path.join(hp.RESULTADOS_DIR, "results.csv"))
    linhas = execucoes(resultados, "brm", args.subset, 50, hp.LAMBDA_OBJ)
    linhas_x, linhas_ref = linhas[linhas["config_id"] == args.x], linhas[linhas["config_id"] == args.ref]
    if linhas_x.empty or linhas_ref.empty:
        raise SystemExit(f"\n[ERRO] Sem execuções de {args.x} ou {args.ref} com subset {args.subset}.")
    tab, sementes = por_classe(args.x, args.ref, linhas_x, linhas_ref, np.random.default_rng(args.seed))
    if args.ordem == "tipo":
        tab = tab.sort_values(["tipo", "classe"], kind="stable")
    elif args.ordem == "ganho":
        tab = tab.sort_values("diferenca", ascending=False, kind="stable")

    etiqueta = "analise_brm_" + (f"subset{args.subset}" if args.subset else "full") + f"_N50_lam{hp.LAMBDA_OBJ:g}"
    saida = os.path.join(hp.RESULTADOS_DIR, etiqueta)
    os.makedirs(saida, exist_ok=True)
    base = os.path.join(saida, f"por_classe_{args.x}_{args.ref}")
    tab.to_csv(base + ".csv", index=False)
    with open(base + ".tex", "w", encoding="utf-8") as f:
        f.write(tabela_latex(tab, args.x, args.ref, args.por_bloco, args.largura_cm, len(sementes)))
    marcadas = tab[tab["marcada"]]
    print(f"{args.x} contra {args.ref}, sementes {' '.join(map(str, sementes))}, {len(tab)} cenas, "
          f"{int(tab['n_imagens'].sum())} imagens")
    print(f"Cenas com *: {len(marcadas)} ({(marcadas['diferenca'] > 0).sum()} a favor da {args.x}, "
          f"{(marcadas['diferenca'] < 0).sum()} a favor da {args.ref})")
    print(f"Gravado em {base}.csv e .tex")


if __name__ == "__main__":
    main()
