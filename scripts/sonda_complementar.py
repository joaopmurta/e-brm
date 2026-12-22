"""
Erros da sonda linear do CLIP contra os da i no teste completo, por semente (pergunta:
a tabela completa, e não só as imagens em que a i acerta e a sonda erra).

    python scripts/sonda_complementar.py

Lê data/validacao/clip_referencia/preds_sonda_completo.csv e resultados/preds/brm_full_N50_i_lam1_seed*.csv; grava
resultados/analise_brm_full_N50_lam1/sonda_complementar.csv. Nenhum número é digitado à mão.
"""
import os

import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SONDA = os.path.join(PROJECT_ROOT, "data", "validacao", "clip_referencia", "preds_sonda_completo.csv")
PREDS = os.path.join(PROJECT_ROOT, "resultados", "preds", "brm_full_N50_i_lam1_seed{}.csv")
SAIDA = os.path.join(PROJECT_ROOT, "resultados", "analise_brm_full_N50_lam1", "sonda_complementar.csv")
SEMENTES = (1, 16, 20, 58, 123)


def main():
    sonda = pd.read_csv(SONDA).set_index("imagem")["acertou"]
    saida = []
    for semente in SEMENTES:
        i = pd.read_csv(PREDS.format(semente)).set_index("imagem")["acertou"]
        imagens = i.index.intersection(sonda.index)
        i, s = i.loc[imagens], sonda.loc[imagens]
        saida.append({"semente": semente, "n_imagens": len(imagens),
                      "i_acerta_sonda_erra": int(((i == 1) & (s == 0)).sum()),
                      "sonda_acerta_i_erra": int(((i == 0) & (s == 1)).sum()),
                      "as_duas_erram": int(((i == 0) & (s == 0)).sum()),
                      "erros_da_sonda": int((s == 0).sum()), "erros_da_i": int((i == 0).sum())})
    tab = pd.DataFrame(saida)
    tab["fracao_dos_erros_da_sonda_que_a_i_acerta"] = (100 * tab["i_acerta_sonda_erra"] / tab["erros_da_sonda"]).round(1)
    tab.to_csv(SAIDA, index=False)
    print(tab.to_string(index=False)); print(f"Gravado em {SAIDA}")


if __name__ == "__main__":
    main()
