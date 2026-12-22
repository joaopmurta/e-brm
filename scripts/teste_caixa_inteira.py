"""
Teste da caixa inteira (Proximos_passos.md, passo 3): o nó de caixa inteira carrega informação visual do objeto,
ou é fundo com rótulo?

    python scripts/teste_caixa_inteira.py coletar [--por_cena 12] [--parte 1/2]   # detector e U2-Net, grava os CSVs
    python scripts/teste_caixa_inteira.py analisar                     # aplica a regra escrita antes

Amostra: as `por_cena` primeiras imagens de VALIDAÇÃO de cada cena objeto-central (data/tabelas/tabela_1_4.csv), fora
as já inspecionadas. Detector e U2-Net com os parâmetros propostos para o piloto (conf 0,6; margem 0,25 com manter a
proporção; classes_caixa_inteira = [stadium]), com u2net_rejeicao = descartar para registrar todas as rejeições.

Para cada caixa que chega ao U2-Net, as 18 features do nó (features_dos_nos, as mesmas do grafo) em três regiões:
a caixa (o nó de caixa inteira), a máscara do U2-Net (quando aceita) e um anel de fundo em volta da caixa (a caixa
aumentada em metade do lado, menos a caixa). Desfecho: máscara aceita; rejeitada com score >= 0,8 (viraria caixa
inteira com caixa_se_score); rejeitada com score < 0,8 (descartada nas duas políticas).

Saídas em data/validacao/caixa_inteira/: objetos.csv (uma linha por caixa), imagens.csv (nós-objeto por imagem com
cada política) e resultado.md (a análise).
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "src", "graph_builder"))

SAIDA = os.path.join(PROJECT_ROOT, "data", "validacao", "caixa_inteira")
CONF = 0.6
PARAMS_PROPOSTOS = {"u2net_margem": 0.25, "u2net_manter_proporcao": True, "u2net_recorte_quadrado": False,
                    "classes_caixa_inteira": ["stadium"], "u2net_rejeicao": "descartar"}
SCORE_CAIXA = 0.8          # u2net_rejeicao_score_min: com caixa_se_score, a rejeitada vira caixa inteira daqui para cima
REJEICOES_U2NET = {"rej_sem_objeto", "rej_area_pequena", "rej_area_grande", "rej_desalinhada"}
NOMES = ["r_media", "g_media", "b_media", "r_desvio", "g_desvio", "b_desvio", "cx", "cy", "area_frac", "excentricidade",
         "solidez", "extensao", "proporcao_da_caixa", "gradiente_media", "gradiente_desvio", "l_media", "a_media", "b_lab_media"]
APARENCIA = [0, 1, 2, 3, 4, 5, 13, 14, 15, 16, 17]     # cor, desvio (homogeneidade), gradiente, Lab
TAMANHO_FORMA = [8, 9, 10, 11, 12]                      # área, excentricidade, solidez, extensão, proporção da caixa
REGIOES = ("caixa", "mascara", "anel")


# ------------------------------------------------------------------
# Coleta
# ------------------------------------------------------------------
def features_da_regiao(features_dos_nos, imagem, regiao):
    """As 18 features de nó de uma região booleana (mesma função do grafo), ou None se a região for vazia."""
    if not regiao.any():
        return None
    rotulos = np.where(regiao, 1, 2).astype(np.int32)
    if regiao.all():
        rotulos[:] = 1
    return features_dos_nos(imagem, rotulos)[0]


def coletar(por_cena, parte=(1, 1), max_objetos=8):
    import torch
    import dataset_parallel as dp
    from inspect_graphs import Modelos
    from src.utils.clip_eval import amostras_do_split
    from src.utils.graph_utils import PARAMS_ERAG, detectar_objetos, features_dos_nos
    from sortear_imagens_inspecao import ja_vistas

    tipos = {}
    with open(os.path.join(PROJECT_ROOT, "data", "tabelas", "tabela_1_4.csv"), encoding="utf-8") as f:
        for l in csv.DictReader(f):
            tipos[l["Scene Class"]] = l["Our Category"]
    vistas, _ = ja_vistas()
    amostras, _ = amostras_do_split("validation", None)
    amostras = [(a[0], a[1]) for a in amostras if tipos.get(a[1]) == "objeto-central"]
    por_cena_lista = defaultdict(list)
    for caminho, cena in amostras:
        nome = os.path.basename(caminho).split(".")[0]
        if nome not in vistas and len(por_cena_lista[cena]) < por_cena:
            por_cena_lista[cena].append(caminho)

    # Parte k de n: as cenas em rodízio, para dividir a coleta entre processos.
    k, n_partes = parte
    cenas = sorted(por_cena_lista)[k - 1::n_partes]
    por_cena_lista = {c: por_cena_lista[c] for c in cenas}
    params = dict(PARAMS_ERAG)
    params.update(PARAMS_PROPOSTOS)
    # Na CPU o U2-Net leva ~9 s por recorte: no máximo `max_objetos` caixas por imagem (as de maior score). Não muda se a
    # imagem tem nó-objeto; tira caixas de estacionamentos e tanques, que já passam do limite de 60 por classe.
    params["max_objetos"] = max_objetos
    sufixo = "" if n_partes == 1 else f"_{k}de{n_partes}"
    modelos = Modelos()
    detector, classes = modelos.detector("dior", params["detector_min_size"])
    u2net = modelos.u2net("cru")
    os.makedirs(SAIDA, exist_ok=True)
    cab_obj = ["imagem", "cena", "classe", "score", "largura", "altura", "desfecho", "motivo", "fracao_mascara"] + \
              [f"{r}_{n}" for r in REGIOES for n in NOMES]
    cab_img = ["imagem", "cena", "caixas", "mascaras", "caixas_inteiras_se_score", "regiao", "nos_caixa_se_score", "nos_descartar"]
    with open(os.path.join(SAIDA, f"objetos{sufixo}.csv"), "w", newline="", encoding="utf-8") as fo, \
         open(os.path.join(SAIDA, f"imagens{sufixo}.csv"), "w", newline="", encoding="utf-8") as fi:
        wo, wi = csv.writer(fo), csv.writer(fi)
        wo.writerow(cab_obj)
        wi.writerow(cab_img)
        total = sum(len(v) for v in por_cena_lista.values())
        feitas = 0
        for cena in sorted(por_cena_lista):
            for caminho in por_cena_lista[cena]:
                nome = os.path.basename(caminho).split(".")[0]
                imagem = dp.ler_imagem(caminho)
                altura, largura = imagem.shape[:2]
                detalhes = []
                with torch.no_grad():
                    detectar_objetos(imagem, detector, u2net, CONF, modelos.device, params, detalhes=detalhes, class_names=classes)
                n = Counter()
                for reg in detalhes:
                    classe = classes[reg["classe"]] if isinstance(reg["classe"], (int, np.integer)) else reg["classe"]
                    if reg["motivo"] is None and reg.get("caixa_inteira"):
                        n["regiao"] += 1          # classe de região: caixa inteira por regra, nas duas políticas
                        continue
                    if reg["motivo"] is not None and reg["motivo"] not in REJEICOES_U2NET:
                        continue                  # caixa pequena, contida, NMS: nem chega ao U2-Net
                    x1, y1, x2, y2 = [int(v) for v in reg["caixa"]]
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(largura, x2), min(altura, y2)
                    caixa = np.zeros((altura, largura), bool)
                    caixa[y1:y2, x1:x2] = True
                    mx, my = 0.5 * (x2 - x1), 0.5 * (y2 - y1)
                    fora = np.zeros_like(caixa)
                    fora[max(0, int(y1 - my)):min(altura, int(np.ceil(y2 + my))), max(0, int(x1 - mx)):min(largura, int(np.ceil(x2 + mx)))] = True
                    anel = fora & ~caixa
                    if reg["motivo"] is None:
                        desfecho, mascara = "mascara", reg["mascara"]
                        n["mascaras"] += 1
                    else:
                        desfecho = "caixa_inteira" if reg["score"] >= SCORE_CAIXA else "descartada"
                        mascara = None
                        n["caixas_inteiras_se_score"] += desfecho == "caixa_inteira"
                    n["caixas"] += 1
                    feats = [features_da_regiao(features_dos_nos, imagem, r) if r is not None else None
                             for r in (caixa, mascara, anel)]
                    linha = [nome, cena, classe, f"{reg['score']:.3f}", x2 - x1, y2 - y1, desfecho, reg["motivo"] or "",
                             "" if reg.get("fracao") is None else f"{reg['fracao']:.3f}"]
                    for f in feats:
                        linha += [""] * len(NOMES) if f is None else [f"{v:.5g}" for v in f]
                    wo.writerow(linha)
                nos_se_score = n["mascaras"] + n["caixas_inteiras_se_score"] + n["regiao"]
                wi.writerow([nome, cena, n["caixas"], n["mascaras"], n["caixas_inteiras_se_score"], n["regiao"],
                             nos_se_score, n["mascaras"] + n["regiao"]])
                fo.flush(); fi.flush()
                feitas += 1
                print(f"[{feitas}/{total}] {nome}: {n['caixas']} caixas no U2-Net, {n['mascaras']} máscaras, "
                      f"{n['caixas_inteiras_se_score']} viram caixa inteira", flush=True)


# ------------------------------------------------------------------
# Análise
# ------------------------------------------------------------------
def acuracia(X, y, repeticoes=20, semente=0):
    """Acurácia balanceada (média e faixa de 95% entre repetições) de uma regressão logística com validação cruzada."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    valores = []
    for r in range(repeticoes):
        modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        pred = cross_val_predict(modelo, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=semente + r))
        valores.append(balanced_accuracy_score(y, pred))
    return float(np.mean(valores)), float(np.percentile(valores, 2.5)), float(np.percentile(valores, 97.5))


def matriz(linhas, regiao, colunas):
    return np.array([[float(l[f"{regiao}_{NOMES[c]}"]) for c in colunas] for l in linhas])


def grupo(linhas, minimo=8, maximo=60, semente=0):
    """Classes com pelo menos `minimo` objetos, no máximo `maximo` por classe (sorteio fixo)."""
    rng = np.random.default_rng(semente)
    por_classe = defaultdict(list)
    for l in linhas:
        por_classe[l["classe"]].append(l)
    saida = []
    for classe, ls in sorted(por_classe.items()):
        if len(ls) >= minimo:
            idx = rng.permutation(len(ls))[:maximo]
            saida += [ls[i] for i in sorted(idx)]
    return saida


def analisar():
    import glob
    objetos, imagens = [], []
    for caminho in sorted(glob.glob(os.path.join(SAIDA, "objetos*.csv"))):
        with open(caminho, encoding="utf-8") as f:
            objetos += list(csv.DictReader(f))
    for caminho in sorted(glob.glob(os.path.join(SAIDA, "imagens*.csv"))):
        with open(caminho, encoding="utf-8") as f:
            imagens += list(csv.DictReader(f))
    md = []
    p = lambda s="": (print(s), md.append(s))

    p("# Teste da caixa inteira\n")
    p(f"{len(imagens)} imagens de validação de cenas objeto-central; {len(objetos)} caixas chegaram ao U2-Net "
      f"(`conf` {CONF}, margem 0,25 com manter a proporção).\n")
    desf = Counter(l["desfecho"] for l in objetos)
    p(f"Desfecho: {desf['mascara']} máscaras aceitas, {desf['caixa_inteira']} rejeitadas com score ≥ 0,8 (viram caixa "
      f"inteira com `caixa_se_score`), {desf['descartada']} rejeitadas com score < 0,8 (descartadas nas duas políticas).\n")
    p("| classe | caixas | máscara aceita | viraria caixa inteira | descartada |")
    p("|---|---|---|---|---|")
    por_classe = defaultdict(Counter)
    for l in objetos:
        por_classe[l["classe"]][l["desfecho"]] += 1
    for classe, c in sorted(por_classe.items(), key=lambda kv: -sum(kv[1].values())):
        p(f"| {classe} | {sum(c.values())} | {c['mascara']} | {c['caixa_inteira']} | {c['descartada']} |")

    # Cobertura
    com_se_score = sum(int(l["nos_caixa_se_score"]) > 0 for l in imagens)
    com_descartar = sum(int(l["nos_descartar"]) > 0 for l in imagens)
    nos_se_score = sum(int(l["nos_caixa_se_score"]) for l in imagens)
    nos_descartar = sum(int(l["nos_descartar"]) for l in imagens)
    p(f"\n## Cobertura\n")
    p(f"- Imagens objeto-central com pelo menos um nó-objeto: `caixa_se_score` {com_se_score}/{len(imagens)} = "
      f"{com_se_score / len(imagens):.1%}; `descartar` {com_descartar}/{len(imagens)} = {com_descartar / len(imagens):.1%}.")
    p(f"- Nós-objeto: {nos_se_score} com `caixa_se_score`, {nos_descartar} com `descartar` "
      f"({1 - nos_descartar / max(nos_se_score, 1):.1%} a menos).")
    perdidas = Counter(l["cena"] for l in imagens if int(l["nos_caixa_se_score"]) > 0 and int(l["nos_descartar"]) == 0)
    if perdidas:
        p(f"- Imagens que ficariam sem nenhum nó-objeto com `descartar`, por cena: " +
          ", ".join(f"{c} {n}" for c, n in perdidas.most_common()))
    cobertura_ok = com_descartar / len(imagens) >= 0.5

    # Separabilidade
    p("\n## As features do nó reconhecem a classe do objeto?\n")
    p("Acurácia balanceada (regressão logística, validação cruzada de 5 partes repetida 20 vezes; média e faixa de 95% "
      "entre as repetições). Aparência = média e desvio de RGB, gradiente e Lab (11 features).\n")
    resultados = {}
    for nome_grupo, filtro in [("viraria caixa inteira", lambda l: l["desfecho"] == "caixa_inteira"),
                               ("máscara aceita", lambda l: l["desfecho"] == "mascara")]:
        ls = grupo([l for l in objetos if filtro(l) and l["anel_r_media"] != ""])
        classes = Counter(l["classe"] for l in ls)
        y = np.array([l["classe"] for l in ls])
        p(f"**{nome_grupo}**: {len(ls)} objetos em {len(classes)} classes com pelo menos 8 "
          f"({', '.join(f'{c} {n}' for c, n in classes.most_common())}); acaso = {1 / max(len(classes), 1):.1%}.\n")
        if len(classes) < 2:
            p("Classes insuficientes.\n")
            resultados[nome_grupo] = None
            continue
        linhas_tab = []
        regioes = ["caixa", "anel"] + (["mascara"] if nome_grupo == "máscara aceita" else [])
        res = {}
        for regiao in regioes:
            res[regiao] = acuracia(matriz(ls, regiao, APARENCIA), y)
            linhas_tab.append(f"| {regiao} (aparência) | {res[regiao][0]:.1%} [{res[regiao][1]:.1%}, {res[regiao][2]:.1%}] |")
        for regiao in ["caixa"] + (["mascara"] if nome_grupo == "máscara aceita" else []):
            r = acuracia(matriz(ls, regiao, APARENCIA + TAMANHO_FORMA), y)
            linhas_tab.append(f"| {regiao} (aparência + tamanho + forma) | {r[0]:.1%} [{r[1]:.1%}, {r[2]:.1%}] |")
        p("| features | acurácia balanceada |")
        p("|---|---|")
        for t in linhas_tab:
            p(t)
        p("")
        resultados[nome_grupo] = (res, len(ls), classes)

    # Distâncias (descritivo): a caixa se parece mais com o anel de fundo ou com a máscara?
    ok = [l for l in objetos if l["desfecho"] == "mascara" and l["anel_r_media"] != ""]
    if ok:
        todas = np.vstack([matriz(ok, r, APARENCIA) for r in REGIOES])
        media, desvio = todas.mean(0), todas.std(0) + 1e-9
        z = {r: (matriz(ok, r, APARENCIA) - media) / desvio for r in REGIOES}
        d_caixa_mascara = np.linalg.norm(z["caixa"] - z["mascara"], axis=1)
        d_caixa_anel = np.linalg.norm(z["caixa"] - z["anel"], axis=1)
        d_mascara_anel = np.linalg.norm(z["mascara"] - z["anel"], axis=1)
        p("## Distâncias de aparência (máscara aceita; features padronizadas)\n")
        p(f"- Mediana da distância caixa–máscara {np.median(d_caixa_mascara):.2f}, caixa–anel {np.median(d_caixa_anel):.2f}, "
          f"máscara–anel {np.median(d_mascara_anel):.2f}.")
        p(f"- Em {np.mean(d_caixa_anel < d_caixa_mascara):.0%} dos objetos a caixa fica mais perto do anel de fundo que da "
          f"própria máscara.")
        fr = [float(l["fracao_mascara"]) for l in ok if l["fracao_mascara"]]
        if fr:
            p(f"- A máscara ocupa, na mediana, {np.median(fr):.0%} da caixa (quartis {np.percentile(fr, 25):.0%} e "
              f"{np.percentile(fr, 75):.0%}).")

    # Regra
    p("\n## Regra (escrita antes, Proximos_passos.md, passo 3)\n")
    rej, aceitas = resultados.get("viraria caixa inteira"), resultados.get("máscara aceita")
    decisao, motivo = "caixa_se_score", ""
    if aceitas is None or aceitas[0]["mascara"][0] - aceitas[0]["anel"][0] < 0.05:
        motivo = "controle de poder: a máscara não reconhece a classe 5 pontos melhor que o fundo; o teste não decide"
    elif rej is None or rej[1] < 40 or sum(n >= 8 for n in rej[2].values()) < 3:
        motivo = "amostra insuficiente de objetos que virariam caixa inteira; o teste não decide"
    else:
        ganho = rej[0]["caixa"][0] - rej[0]["anel"][0]
        if ganho <= 0.05:
            if cobertura_ok:
                decisao = "descartar"
                motivo = f"a caixa reconhece a classe {ganho * 100:+.1f} pontos em relação ao fundo (≤ 5): não traz informação visual do objeto"
            else:
                motivo = (f"a caixa não traz informação visual do objeto ({ganho * 100:+.1f} pontos), mas descartar deixaria "
                          f"menos de 50% das imagens objeto-central com nó-objeto")
        else:
            motivo = f"a caixa reconhece a classe {ganho * 100:+.1f} pontos melhor que o fundo (> 5): carrega informação do objeto"
    p(f"**Resultado: `u2net_rejeicao` = `{decisao}`** ({motivo}).")
    with open(os.path.join(SAIDA, "resultado.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\nRelatório em {os.path.join(SAIDA, 'resultado.md')}")


def main():
    parser = argparse.ArgumentParser(description="Teste da caixa inteira")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coletar")
    c.add_argument("--por_cena", type=int, default=12)
    c.add_argument("--parte", default="1/1", help="k/n: coleta só as cenas k, k+n, ... (para dividir entre processos)")
    c.add_argument("--max_objetos", type=int, default=8)
    sub.add_parser("analisar")
    args = parser.parse_args()
    if args.cmd == "coletar":
        coletar(args.por_cena, tuple(int(x) for x in args.parte.split("/")), args.max_objetos)
    else:
        analisar()


if __name__ == "__main__":
    main()
