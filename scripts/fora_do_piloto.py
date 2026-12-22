"""
Diferenças pareadas dos testes finais só nas imagens de teste que NÃO estão no piloto (pedido do orientador em 20/11/2026:
o conjunto completo contém o piloto, então os finais ampliam a avaliação, mas não são um conjunto independente).

    python scripts/fora_do_piloto.py                   # i:a c:a i:c g:i e:i
    python scripts/fora_do_piloto.py --comparacoes i:a

Mesmo bootstrap do scripts/analyze.py (10.000 reamostragens das imagens, média das sementes em cada imagem), com um
gerador próprio (semente 0), para não mudar os números do comparacoes.csv. O teste do piloto sai do split_500.json.
Grava resultados/analise_brm_full_N50_lam1/fora_do_piloto.csv. Nenhum número é digitado à mão.
"""
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src import hparams as hp
from analyze import execucoes, acertos_por_imagem, bootstrap


def teste_do_piloto():
    with open(os.path.join(PROJECT_ROOT, "data", "split_500.json"), encoding="utf-8") as f:
        teste = json.load(f)["splits"]["test"]
    if isinstance(teste, dict):
        teste = [n for v in teste.values() for n in v]
    return {os.path.splitext(os.path.basename(n if isinstance(n, str) else n[0]))[0] for n in teste}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Comparações dos finais fora das imagens de teste do piloto")
    parser.add_argument("--comparacoes", nargs="*", default=["i:a", "c:a", "i:c", "g:i", "e:i"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    resultados = pd.read_csv(os.path.join(hp.RESULTADOS_DIR, "results.csv"))
    linhas = execucoes(resultados, "brm", 0, 50, hp.LAMBDA_OBJ)
    piloto, rng, saida = teste_do_piloto(), np.random.default_rng(args.seed), []
    for par in args.comparacoes:
        x, _, ref = par.partition(":")
        ax, _ = acertos_por_imagem(linhas[linhas["config_id"] == x])
        ar, _ = acertos_por_imagem(linhas[linhas["config_id"] == ref])
        sementes = sorted(set(ax.columns) & set(ar.columns))
        imagens = ax.index.intersection(ar.index)
        no_piloto = imagens.isin(list(piloto))
        if no_piloto.sum() == 0:
            raise SystemExit("\n[ERRO] Nenhuma imagem do teste do piloto foi achada no teste completo: confira os nomes.")
        fora = imagens[~no_piloto]
        d = ax.loc[fora, sementes].mean(axis=1) - ar.loc[fora, sementes].mean(axis=1)
        inf, sup, p = bootstrap(d.values, rng)
        saida.append({"comparacao": f"{x} - {ref}", "n_imagens_fora_do_piloto": len(fora), "n_imagens_do_piloto": int(no_piloto.sum()),
                      "diferenca": round(100 * d.mean(), 2), "ic95_inf": round(100 * inf, 2), "ic95_sup": round(100 * sup, 2), "p_bootstrap": round(p, 4)})
    tab = pd.DataFrame(saida)
    caminho = os.path.join(hp.RESULTADOS_DIR, "analise_brm_full_N50_lam1", "fora_do_piloto.csv")
    tab.to_csv(caminho, index=False)
    print(tab.to_string(index=False)); print(f"Gravado em {caminho}")


if __name__ == "__main__":
    main()
