"""
Análise dos resultados (Train_Test_Validation.md, "Protocolo estatístico" e "Como interpretar o piloto").

    python scripts/collect_results.py                    # antes: reconstrói resultados/
    python scripts/analyze.py --subset 500               # piloto, BRM, comparações confirmatórias
    python scripts/analyze.py --subset 500 --comparacoes e:a h:e i:e k:e l:e
    python scripts/analyze.py --subset 500 --modelo gcn --comparacoes e:a
    python scripts/analyze.py --subset 500 --varredura e     # hipóteses H1 e H2 (target_nodes 50 e 250)
    python scripts/analyze.py --exploratorias c:a i:c        # finais: as confirmatórias e, fora do Holm, as exploratórias

Lê resultados/results.csv, per_class.csv e preds/ e grava em resultados/analise_{...}/:
  resumo.csv / resumo.tex   média e desvio entre as sementes, por configuração
  comparacoes.csv           X contra a referência: diferença pareada por imagem, IC 95% por
                            bootstrap sobre as imagens de teste, valor-p (com correção de Holm só
                            nas de --comparacoes; as de --exploratorias ficam sem p_holm),
                            sinal por semente e McNemar por semente; no total e por fatia
                            (tipo de cena, com/sem nó-objeto, coberta/não coberta)
  por_classe.csv            acurácia por classe de cena e diferença para a referência
  diferenca_por_classe_{X}_vs_{ref}.png, curvas_de_treino.png
  custo.csv                 por configuração: tempo de geração por imagem (por etapa), horas para o
                            dataset completo, disco por grafo, tempo de treino e de inferência,
                            ao lado da acurácia e do ganho sobre a referência
  varredura.csv             (com --varredura) H1 e H2

Nenhum número deve ser copiado à mão: as tabelas do TCC saem destes arquivos.
A comparação pareada só é válida porque todas as execuções usam o mesmo split.json.
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
from src import hparams as hp
from src.utils import tabelas

# Comparações confirmatórias dos testes finais, declaradas antes de vê-los ("Múltiplas comparações"). Fixadas em
# 10/11/2026, depois do piloto, com os finais a, i, g e e (Proximos_passos.md passo 9): o E-RAG contra o RAG, a versão
# final contra o RAG, o CLIP finetunado e a máscara. Antes eram b:a, e:b, g:e, i:b.
CONFIRMATORIAS = ["i:a", "g:a", "g:i", "e:i"]
METRICAS = ["acc_teste", "acc_balanceada", "kappa", "f1_macro_cena", "top3_acc", "acc_objeto_central", "acc_landscape", "acc_mista",
            "acc_com_nos_objeto", "acc_sem_nos_objeto", "obj_mAP", "obj_f1_macro", "acc_val_melhor", "n_nos_medio", "tempo_treino_s"]
N_BOOTSTRAP = 10000


def execucoes(resultados, modelo, subset, target_nodes, lambda_obj):
    r = resultados[(resultados["modelo"] == modelo) & (resultados["subset"].astype(str) == str(subset or "completo"))
                   & (resultados["target_nodes"] == target_nodes) & np.isclose(resultados["lambda_obj"], lambda_obj)
                   & (resultados["ajuste"].fillna("") == "")]
    return r

def acertos_por_imagem(linhas):
    """DataFrame [imagem x semente] com 0/1, mais as colunas fixas da imagem (classe, n_nos_objeto, cobertura)."""
    por_semente, fixas = {}, None
    for _, linha in linhas.iterrows():
        preds = pd.read_csv(os.path.join(hp.RESULTADOS_DIR, "preds", f"{linha['run_id']}.csv")).set_index("imagem")
        por_semente[int(linha["semente"])] = preds["acertou"]
        fixas = preds[["classe_verdadeira", "n_nos_objeto", "coberta_coco", "coberta_dior"]]
    return pd.DataFrame(por_semente), fixas

def bootstrap(diferencas, rng):
    """IC 95% e valor-p bilateral da média das diferenças por imagem, reamostrando as imagens."""
    d = np.asarray(diferencas, dtype=float)
    medias = d[rng.integers(0, len(d), (N_BOOTSTRAP, len(d)))].mean(axis=1)
    p = 2 * min((medias <= 0).mean(), (medias >= 0).mean())
    return np.percentile(medias, 2.5), np.percentile(medias, 97.5), min(1.0, max(p, 1 / N_BOOTSTRAP))

def holm(valores_p):
    """Correção de Holm: devolve os valores-p ajustados, na ordem de entrada."""
    ordem = np.argsort(valores_p)
    ajustados, maior = np.empty(len(valores_p)), 0.0
    for posicao, i in enumerate(ordem):
        maior = max(maior, (len(valores_p) - posicao) * valores_p[i])
        ajustados[i] = min(1.0, maior)
    return ajustados

def comparar(x, ref, linhas_x, linhas_ref, tipos, detector_x, rng, nos_objeto=None):
    """
    Uma linha por fatia: X contra a referência, pareado por imagem, com a média das sementes comuns.
    `nos_objeto` (Series imagem -> número de nós-objeto): de onde vêm as fatias com e sem nó-objeto, quando X não tem
    nó-objeto no grafo (configuração c: as da i, de onde saem as classes). Sem ele, as do próprio X.
    """
    acertos_x, fixas_x = acertos_por_imagem(linhas_x)
    acertos_ref, _ = acertos_por_imagem(linhas_ref)
    sementes = sorted(set(acertos_x.columns) & set(acertos_ref.columns))
    imagens = acertos_x.index.intersection(acertos_ref.index)
    if len(imagens) != len(acertos_x) or len(imagens) != len(acertos_ref):
        raise SystemExit(f"\n[ERRO] {x} e {ref} não têm as mesmas imagens de teste: a comparação pareada não vale.")
    ax, ar, fixas = acertos_x.loc[imagens, sementes], acertos_ref.loc[imagens, sementes], fixas_x.loc[imagens]
    diferenca = ax.mean(axis=1) - ar.mean(axis=1)

    tipo = fixas["classe_verdadeira"].map(tipos).fillna("")
    fatias = {"todas": pd.Series(True, index=imagens)}
    fatias.update({f"tipo: {t}": tipo == t for t in sorted(set(tipo)) if t})
    n_nos = fixas["n_nos_objeto"] if nos_objeto is None else nos_objeto.reindex(imagens)
    fatias.update({"com nó-objeto": n_nos > 0, "sem nó-objeto": n_nos == 0})
    coluna = f"coberta_{detector_x}" if detector_x else None
    if coluna and fixas[coluna].notna().any():
        fatias.update({"coberta": fixas[coluna] == 1, "não coberta": fixas[coluna] == 0})

    linhas = []
    for nome, mascara in fatias.items():
        if mascara.sum() == 0:
            continue
        inferior, superior, p = bootstrap(diferenca[mascara].values, rng)
        por_semente = [(ax.loc[mascara, s].mean() - ar.loc[mascara, s].mean()) for s in sementes]
        # McNemar exato por semente: só contam as imagens em que as duas configurações discordam.
        mcnemar = []
        for s in sementes:
            so_x = int(((ax.loc[mascara, s] == 1) & (ar.loc[mascara, s] == 0)).sum())
            so_ref = int(((ax.loc[mascara, s] == 0) & (ar.loc[mascara, s] == 1)).sum())
            mcnemar.append(binomtest(so_x, so_x + so_ref, 0.5).pvalue if so_x + so_ref else 1.0)
        linhas.append({
            "comparacao": f"{x} - {ref}", "fatia": nome, "n_imagens": int(mascara.sum()), "sementes": " ".join(map(str, sementes)),
            f"acc_x": round(ax[mascara].values.mean(), 4), "acc_ref": round(ar[mascara].values.mean(), 4),
            "diferenca": round(diferenca[mascara].mean(), 4), "ic95_inf": round(inferior, 4), "ic95_sup": round(superior, 4),
            "p_bootstrap": round(p, 4), "p_holm": "",
            "sinal_por_semente": " ".join("+" if v > 0 else "-" if v < 0 else "0" for v in por_semente),
            "dif_por_semente": " ".join(f"{100 * v:+.2f}" for v in por_semente),
            "mesmo_sinal_em_todas": len({np.sign(v) for v in por_semente}) == 1,
            "mcnemar_p_por_semente": " ".join(f"{v:.4f}" for v in mcnemar),
        })
    return linhas

def figura_por_classe(por_classe, x, ref, saida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dados = por_classe.sort_values(f"dif_{x}_{ref}")
    cores = dados["tipo_da_classe"].map({"objeto-central": "tab:blue", "sem-objeto": "tab:green", "landscape": "tab:green", "mista": "tab:orange"}).fillna("gray")
    fig, eixo = plt.subplots(figsize=(8, 0.22 * len(dados) + 1.5))
    eixo.barh(dados["classe_nome"], 100 * dados[f"dif_{x}_{ref}"], color=cores)
    eixo.axvline(0, color="black", linewidth=0.8)
    eixo.set_xlabel(f"Diferença de acurácia por classe, {x} - {ref} (pontos percentuais)")
    eixo.set_title("azul: objeto-central | verde: landscape | laranja: mista")
    fig.tight_layout(); fig.savefig(os.path.join(saida, f"diferenca_por_classe_{x}_vs_{ref}.png"), dpi=150); plt.close(fig)

def figura_curvas(linhas, saida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, eixo = plt.subplots(figsize=(8, 4.5))
    for config, grupo in linhas.groupby("config_id"):
        curvas = [pd.read_csv(os.path.join(hp.RESULTADOS_DIR, "train_logs", f"{r}.csv"))["acc_val"] for r in grupo["run_id"]]
        media = pd.concat(curvas, axis=1).mean(axis=1)       # média das sementes, até onde cada uma foi
        eixo.plot(range(1, len(media) + 1), media, label=config)
    eixo.set_xlabel("Época"); eixo.set_ylabel("Acurácia de validação (média das sementes)"); eixo.legend(title="Configuração")
    fig.tight_layout(); fig.savefig(os.path.join(saida, "curvas_de_treino.png"), dpi=150); plt.close(fig)

def varredura(resultados, args, config, saida, rng):
    """
    H1 e H2 (item 1.6 do documento do pipeline; "Varredura de target_nodes" no de treino e teste),
    entre target_nodes 50 e 250, com a configuração `config` e o RAG (a).
      H2: (config - a) em 250 menos (config - a) em 50. Esperado: negativo.
      H1: (250 - 50) nas cenas de objeto pequeno menos (250 - 50) nas de objeto grande, na
          configuração `config`. Esperado: positivo.
    """
    escalas = tabelas.escalas_de_cena()
    media = {}
    for n in (50, 250):
        for c in ("a", config):
            linhas = execucoes(resultados, args.modelo, args.subset, n, args.lambda_obj)
            linhas = linhas[linhas["config_id"] == c]
            if linhas.empty:
                raise SystemExit(f"\n[ERRO] --varredura: faltam execuções de '{c}' com target_nodes {n}.")
            acertos, fixas = acertos_por_imagem(linhas)
            media[(c, n)] = acertos.mean(axis=1)
    imagens = media[("a", 50)].index
    escala = fixas.loc[imagens, "classe_verdadeira"].map(escalas).fillna("")
    linhas = []
    h2 = (media[(config, 250)] - media[("a", 250)]) - (media[(config, 50)] - media[("a", 50)])
    inferior, superior, p = bootstrap(h2.loc[imagens].values, rng)
    linhas.append({"hipotese": "H2", "medida": f"ganho de {config} sobre a em 250, menos o ganho em 50", "esperado": "< 0",
                   "valor": round(h2.mean(), 4), "ic95_inf": round(inferior, 4), "ic95_sup": round(superior, 4), "p_bootstrap": round(p, 4)})
    ganho_de_nos = (media[(config, 250)] - media[(config, 50)]).loc[imagens]
    if not escalas:
        print(f"[!] H1 não calculada: falta a coluna 'Object scale' de {tabelas.TABELA_TIPOS}.")
    else:
        pequeno, grande = ganho_de_nos[escala == "pequeno"].values, ganho_de_nos[escala == "grande"].values
        # Os dois grupos têm imagens diferentes: cada um é reamostrado separadamente.
        amostras = (pequeno[rng.integers(0, len(pequeno), (N_BOOTSTRAP, len(pequeno)))].mean(axis=1)
                    - grande[rng.integers(0, len(grande), (N_BOOTSTRAP, len(grande)))].mean(axis=1))
        linhas.append({"hipotese": "H1", "medida": f"(250 - 50) em objeto pequeno menos (250 - 50) em objeto grande, config {config}", "esperado": "> 0",
                       "valor": round(pequeno.mean() - grande.mean(), 4), "ic95_inf": round(np.percentile(amostras, 2.5), 4),
                       "ic95_sup": round(np.percentile(amostras, 97.5), 4),
                       "p_bootstrap": round(min(1.0, 2 * min((amostras <= 0).mean(), (amostras >= 0).mean())), 4)})
    pd.DataFrame(linhas).to_csv(os.path.join(saida, "varredura.csv"), index=False)
    print(pd.DataFrame(linhas).to_string(index=False))

def custo_da_geracao(pasta):
    """Tempo médio por imagem (por etapa) e disco por grafo de uma pasta de grafos, a partir do estatisticas.csv da geração."""
    caminho = os.path.join(pasta, "estatisticas.csv")
    if not os.path.isfile(caminho):
        return None
    estatisticas = pd.read_csv(caminho)
    tempos = {c: float(estatisticas[c].mean()) for c in estatisticas.columns if c.startswith("t_")}
    grafos = [f for f in os.listdir(pasta) if f.endswith(".pt")][:2000]
    mascaras = os.path.join(pasta, "masks")
    kb = np.mean([os.path.getsize(os.path.join(pasta, f)) for f in grafos]) / 1024 if grafos else np.nan
    if grafos and os.path.isdir(mascaras):
        kb += np.mean([os.path.getsize(os.path.join(mascaras, f[:-3] + ".npz")) for f in grafos if os.path.exists(os.path.join(mascaras, f[:-3] + ".npz"))] or [0]) / 1024
    return {"tempos": tempos, "total": sum(tempos.values()), "kb_por_grafo": kb, "n": len(estatisticas)}

def tabela_de_custo(linhas, resumo, referencia, target_nodes, saida):
    """
    [Custo-benefício, Train_Test_Validation.md] O ganho de acurácia de cada configuração ao lado
    do que ela custa: geração (medida por imagem durante a própria geração), treino e inferência.
    "Vale a pena?" se responde com esta tabela: uma configuração que ganha 0,5 ponto e dobra o
    tempo de geração é uma conclusão diferente de uma que ganha 3 pontos pelo mesmo custo.
    """
    from src.utils.graph_dataset import resolver_config, pasta_dos_grafos, dp
    n_completo = dp._ler_json(os.path.join(dp.SPLIT_DIR, "split.json")).get("meta", {}).get("n_final")
    rag = custo_da_geracao(os.path.join(dp.PROCESSED_DIR, dp.PASTA_RAG, f"N_{target_nodes}"))
    tabela = []
    for config in resumo.index:
        cfg = resolver_config(config)
        do_config = linhas[linhas["config_id"] == config]
        linha = {"config_id": config, "grafos_de": cfg["fonte"],
                 "acc_teste_media": resumo.loc[config, "acc_teste_media"],
                 f"ganho_sobre_{referencia}": round(resumo.loc[config, "acc_teste_media"] - resumo.loc[referencia, "acc_teste_media"], 4) if referencia in resumo.index else ""}
        erag = custo_da_geracao(pasta_dos_grafos(cfg, target_nodes)[0]) if cfg["grafo"] == "erag" else None
        if rag:
            # O E-RAG sempre paga também o RAG base (a Fase 1 da geração).
            total = rag["total"] + (erag["total"] if erag else 0)
            linha.update({"geracao_s_por_imagem": round(total, 4), "geracao_rag_s": round(rag["total"], 4),
                          "geracao_detector_s": round(erag["tempos"].get("t_detector", 0), 4) if erag else 0,
                          "geracao_u2net_s": round(erag["tempos"].get("t_u2net", 0), 4) if erag else 0,
                          # Soma dos tempos de todas as imagens, em um único worker. Com W workers em paralelo, divida por W.
                          "geracao_dataset_completo_h_1_worker": round(total * n_completo / 3600, 2) if n_completo else "",
                          "kb_por_grafo": round((erag or rag)["kb_por_grafo"], 1)})
        # O tempo de teste cobre todas as imagens previstas, inclusive as vistas na inspeção (que saem só das métricas).
        excluidas = (pd.to_numeric(do_config["n_excluidas_inspecao"], errors="coerce").fillna(0)
                     if "n_excluidas_inspecao" in do_config else 0)
        n_previstas = do_config["n_teste"] + excluidas
        linha.update({"n_params": int(do_config["n_params"].iloc[0]),
                      "treino_min_media": round(do_config["tempo_treino_s"].mean() / 60, 2),
                      "treino_s_por_epoca": round((do_config["tempo_treino_s"] / do_config["epocas_rodadas"]).mean(), 2),
                      "inferencia_ms_por_imagem": round(1000 * (do_config["tempo_teste_s"] / n_previstas).mean(), 3)})
        tabela.append(linha)
    tabela = pd.DataFrame(tabela)
    tabela.to_csv(os.path.join(saida, "custo.csv"), index=False)
    if not rag:
        print("[!] custo.csv sem as colunas de geração: não achei o estatisticas.csv da pasta de RAG.")
    print(f"\nCusto por configuração:\n{tabela.to_string(index=False)}")

def main(argv=None):
    parser = argparse.ArgumentParser(description="Tabelas, intervalos de confiança e testes pareados")
    parser.add_argument("--subset", type=int, default=0, help="500 = piloto. Sem ele, execução final")
    parser.add_argument("--target_nodes", type=int, default=50)
    parser.add_argument("--modelo", default="brm", choices=sorted(hp.RUNS_DIR))
    parser.add_argument("--lambda_obj", type=float, default=hp.LAMBDA_OBJ)
    parser.add_argument("--comparacoes", nargs="*", default=CONFIRMATORIAS, metavar="X:REF",
                        help=f"Pares 'configuração:referência'. Padrão (confirmatórias): {' '.join(CONFIRMATORIAS)}")
    parser.add_argument("--exploratorias", nargs="*", default=[], metavar="X:REF",
                        help="Pares calculados depois das de --comparacoes e fora do Holm (a c nos finais: c:a i:c)")
    parser.add_argument("--referencia", default="a", help="Configuração de referência da tabela de custo (padrão: a, o RAG)")
    parser.add_argument("--varredura", default=None, metavar="CONFIG", help="H1 e H2 entre target_nodes 50 e 250, com esta configuração e o RAG")
    parser.add_argument("--seed", type=int, default=0, help="Semente do bootstrap")
    args = parser.parse_args(argv)

    caminho = os.path.join(hp.RESULTADOS_DIR, "results.csv")
    if not os.path.isfile(caminho):
        raise SystemExit(f"\n[ERRO] {caminho} não existe. Rode antes: python scripts/collect_results.py")
    resultados = pd.read_csv(caminho)
    linhas = execucoes(resultados, args.modelo, args.subset, args.target_nodes, args.lambda_obj)
    if linhas.empty:
        raise SystemExit("\n[ERRO] Nenhuma execução concluída com esses filtros (modelo, subset, target_nodes, lambda_obj).")
    etiqueta = f"analise_{args.modelo}_" + (f"subset{args.subset}" if args.subset else "full") + f"_N{args.target_nodes}_lam{args.lambda_obj:g}"
    saida = os.path.join(hp.RESULTADOS_DIR, etiqueta)
    os.makedirs(saida, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tipos = tabelas.tipos_de_cena()

    # ----- Média e desvio entre as sementes, por configuração -----
    resumo = linhas.groupby("config_id").agg(n_sementes=("semente", "nunique"), descricao=("descricao", "first"),
                                              n_params=("n_params", "first"), n_teste=("n_teste", "first"))
    for metrica in METRICAS:
        valores = pd.to_numeric(linhas[metrica], errors="coerce")
        resumo[f"{metrica}_media"] = valores.groupby(linhas["config_id"]).mean().round(4)
        resumo[f"{metrica}_desvio"] = valores.groupby(linhas["config_id"]).std().round(4)
    resumo.to_csv(os.path.join(saida, "resumo.csv"))
    tabela = pd.DataFrame({m: (100 * resumo[f"{m}_media"]).round(2).astype(str) + " ± " + (100 * resumo[f"{m}_desvio"]).round(2).astype(str)
                           for m in ("acc_teste", "acc_balanceada", "f1_macro_cena", "obj_mAP")})
    tabela.insert(0, "sementes", resumo["n_sementes"])
    with open(os.path.join(saida, "resumo.tex"), "w", encoding="utf-8") as f:
        f.write(tabela.to_latex())
    print(f"\n{etiqueta}: média ± desvio entre as sementes (em %)\n{tabela.to_string()}")

    # ----- Comparações pareadas -----
    detector_de = {}
    from src.utils.graph_dataset import resolver_config
    comparacoes = []
    # As exploratórias vêm depois: o gerador do bootstrap chega às de --comparacoes no mesmo estado, e os números delas
    # não mudam por haver exploratórias.
    pares = [(par, "confirmatoria") for par in args.comparacoes] + [(par, "exploratoria") for par in args.exploratorias]
    for par, papel in pares:
        x, _, ref = par.partition(":")
        lx, lref = linhas[linhas["config_id"] == x], linhas[linhas["config_id"] == ref]
        if lx.empty or lref.empty:
            print(f"[!] Comparação {x} - {ref} pulada: faltam execuções concluídas de " + (x if lx.empty else ref))
            continue
        cfg_x = resolver_config(x)
        detector_de[x], nos_objeto = cfg_x["detector"], None
        if cfg_x["classes_de"]:
            # Configuração c: o grafo não tem nó-objeto; as fatias e a cobertura são as da configuração de onde saem as classes.
            fonte = cfg_x["classes_de"]
            detector_de[x] = cfg_x["classes_fonte"]["detector"]
            lf = linhas[linhas["config_id"] == fonte]
            if lf.empty:
                print(f"[!] {x}: sem execuções de {fonte}, as fatias com e sem nó-objeto ficam as do próprio {x} (vazias)")
            else:
                nos_objeto = acertos_por_imagem(lf.iloc[:1])[1]["n_nos_objeto"]
        comparacoes += [dict(linha, papel=papel) for linha in comparar(x, ref, lx, lref, tipos, detector_de[x], rng, nos_objeto)]
    if comparacoes:
        comparacoes = pd.DataFrame(comparacoes)
        # Holm sobre a fatia "todas" das comparações de --comparacoes; as exploratórias ficam de fora (p_holm vazio).
        gerais = (comparacoes["fatia"] == "todas") & (comparacoes["papel"] == "confirmatoria")
        comparacoes.loc[gerais, "p_holm"] = holm(comparacoes.loc[gerais, "p_bootstrap"].values).round(4)
        comparacoes.to_csv(os.path.join(saida, "comparacoes.csv"), index=False)
        print("\nComparações (diferença pareada por imagem, IC 95% por bootstrap):")
        print(comparacoes[["comparacao", "fatia", "n_imagens", "diferenca", "ic95_inf", "ic95_sup", "p_holm", "sinal_por_semente"]].to_string(index=False))

    # ----- Por classe de cena -----
    por_classe = pd.read_csv(os.path.join(hp.RESULTADOS_DIR, "per_class.csv"))
    por_classe = por_classe[por_classe["run_id"].isin(linhas["run_id"])]
    recall = por_classe.pivot_table(index=["classe_nome", "tipo_da_classe"], columns="config_id", values="recall", aggfunc="mean", dropna=False).round(4)
    recall = recall.reset_index()
    for par in args.comparacoes + args.exploratorias:
        x, _, ref = par.partition(":")
        if x in recall and ref in recall:
            recall[f"dif_{x}_{ref}"] = (recall[x] - recall[ref]).round(4)
            try:
                figura_por_classe(recall, x, ref, saida)
            except Exception as e:      # a figura é um extra: sem matplotlib, as tabelas saem do mesmo jeito
                print(f"[!] Figura por classe não gerada ({type(e).__name__}: {e})")
    recall.to_csv(os.path.join(saida, "por_classe.csv"), index=False)
    try:
        figura_curvas(linhas, saida)
    except Exception as e:
        print(f"[!] Curvas de treino não geradas ({type(e).__name__}: {e})")

    tabela_de_custo(linhas, resumo, args.referencia, args.target_nodes, saida)

    if args.varredura:
        print(f"\nVarredura de target_nodes (H1 e H2), configuração {args.varredura}:")
        varredura(resultados, args, args.varredura, saida, rng)
    print(f"\nArquivos em {saida}")

if __name__ == "__main__":
    main()
