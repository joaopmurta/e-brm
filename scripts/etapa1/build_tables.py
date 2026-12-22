"""
Tabelas da Etapa 1 do Data_Pipeline_Validation.md, recalculadas sobre o dataset FILTRADO
(as imagens do data/split.json) e sobre os subsets de 500 e 110 imagens por classe.

    python scripts/etapa1/build_tables.py
    python scripts/etapa1/build_tables.py --labels_dir /caminho/para/MLRSNet/labels

Lê:  data/split.json, data/split_500.json, data/split_110.json, data/exclusoes.csv,
     os rótulos (labels/{cena}.csv) e data/tabelas/tabela_1_5.csv (mapeamento manual das tags).
Grava em data/tabelas/:
  cena_x_objeto.csv        (item 1.3) por cena e tag: imagens com a tag, no total e nos subsets
  frequencia_tags.csv      (item 1.3) por tag: grupo (discreta/área), imagens, equivalentes
  tabela_1_4.csv           (item 1.4) tipo de cada cena: objeto-central, sem-objeto ou mista
  cobertura.csv            (item 1.5) imagens com pelo menos uma tag que cada detector nomeia
  cobertura_por_cena.csv   (item 1.5) o mesmo, por classe de cena
  remocoes_por_classe.csv  (item 1.1-A) o que foi excluído, por classe e por motivo
  resumo_dataset.csv       (item 1.1-A) original, excluído e final; por conjunto e por subset

O diagnóstico do dataset ORIGINAL (antes das exclusões) está em data/tabelas/diagnostico_original/
e não é recalculado aqui: é o registro do que foi encontrado.
"""
import os
import sys
import csv
import json
import argparse
from collections import Counter, defaultdict

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(PROJECT_ROOT)
from src.utils import tabelas
from src.utils.graph_utils import COCO_CLASSES, AERIAL_CLASSES

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SAIDA = os.path.join(DATA_DIR, "tabelas")

# ----- Item 1.4: decisões registradas (vieram do gerar_tab.py usado na primeira versão da tabela) -----
# Tags que contam como "coisa discreta". Estrita: compactas e delimitáveis. Ampla: estruturas e
# regiões delimitadas. A tabela usa as duas listas. As demais são "área" (cobertura do solo) ou
# ambíguas (buildings, road, railway, trail), e NÃO contam.
DISCRETA_ESTRITA = ["airplane", "ships", "cars", "tanks", "containers", "transmission tower", "wind turbine", "swimming pool",
                    "tennis court", "basketball court", "baseball diamond", "football field", "bridge"]
DISCRETA_AMPLA = ["dock", "habor", "runway", "overpass", "stadium", "airport", "railway station", "roundabout", "factory",
                  "greenhouse", "mobile home", "track", "crosswalk", "parking lot"]
AMBIGUA = ["buildings", "road", "railway", "trail"]
# Limiares, fixados antes de olhar resultados: fração de imagens com tag discreta.
LIMIAR_OBJETO_CENTRAL, LIMIAR_SEM_OBJETO = 0.5, 0.2
# Escala típica do objeto em imagens de 256 px (palpite, a validar com a área das caixas detectadas).
ESCALA = {**{t: "pequeno" for t in ["cars", "containers", "swimming pool", "ships", "transmission tower", "wind turbine"]},
          **{t: "medio" for t in ["airplane", "tanks", "tennis court", "basketball court", "bridge", "crosswalk", "mobile home", "greenhouse", "factory"]},
          **{t: "grande" for t in ["airport", "stadium", "baseball diamond", "football field", "track", "runway", "habor", "dock", "overpass",
                                   "roundabout", "railway station", "parking lot"]}}
ORDEM_ESCALA = {"pequeno": 1, "medio": 2, "grande": 3}


def gravar(nome, linhas):
    with open(os.path.join(SAIDA, nome), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0]))
        writer.writeheader()
        writer.writerows(linhas)
    print(f"  {nome}: {len(linhas)} linhas")

def imagens_do_split(nome):
    """{cena: conjunto de nomes de imagem (sem extensão)} e {imagem: conjunto (train/validation/test)}."""
    with open(os.path.join(DATA_DIR, nome), encoding="utf-8") as f:
        split = json.load(f)
    por_cena, conjunto = defaultdict(set), {}
    for sp, cenas in split["splits"].items():
        for cena, arquivos in cenas.items():
            for arquivo in arquivos:
                por_cena[cena].add(os.path.splitext(arquivo)[0])
                conjunto[os.path.splitext(arquivo)[0]] = sp
    return split, por_cena, conjunto

def main():
    parser = argparse.ArgumentParser(description="Recalcula as tabelas da Etapa 1 sobre o dataset filtrado")
    parser.add_argument("--labels_dir", default=tabelas.LABELS_DIR, help="Pasta com os .csv de rótulos do MLRSNet")
    args = parser.parse_args()
    os.makedirs(SAIDA, exist_ok=True)

    split, total, conjunto = imagens_do_split("split.json")
    _, sub500, _ = imagens_do_split("split_500.json")
    _, sub110, _ = imagens_do_split("split_110.json")
    cenas = split["classes"]
    tags_de = tabelas.tags_por_imagem(cenas, args.labels_dir)          # inclui as imagens excluídas
    originais = Counter(nome.rsplit("_", 1)[0] for nome in tags_de)     # imagens por cena no dataset original
    todas_as_tags = sorted({t for nome in conjunto for t in tags_de[nome]})
    print(f"Dataset filtrado: {len(conjunto)} imagens, {len(cenas)} cenas, {len(todas_as_tags)} tags. Gravando em {SAIDA}:")

    # ----- 1.3 Cena x objeto -----
    linhas = []
    for cena in cenas:
        contagem = {nome: Counter(t for img in imagens[cena] for t in tags_de[img]) for nome, imagens in (("total", total), ("500", sub500), ("110", sub110))}
        for tag in sorted(contagem["total"]):
            linhas.append({"Scene Class": cena, "# images": len(total[cena]), "# images (subset 500)": len(sub500[cena]),
                           "# images (subset 110)": len(sub110[cena]), "Object Class": tag, "# In Image": contagem["total"][tag],
                           "# In Image (subset 500)": contagem["500"][tag], "# In Image (subset 110)": contagem["110"][tag]})
    gravar("cena_x_objeto.csv", linhas)

    # ----- 1.3 / 1.5 Frequência das tags e equivalentes nos detectores -----
    mapa = {d: tabelas.mapa_de_tags(d) for d in ("coco", "dior")}
    if mapa["coco"] is None:
        raise SystemExit(f"\n[ERRO] Falta o mapeamento manual das tags: {tabelas.TABELA_TAGS}")
    for detector, classes in (("coco", COCO_CLASSES), ("dior", AERIAL_CLASSES)):
        desconhecidas = [c for c in mapa[detector] if c not in classes]
        if desconhecidas:
            raise SystemExit(f"\n[ERRO] {tabelas.TABELA_TAGS}: classes que não existem no detector {detector}: {desconhecidas}")
        fora = [t for tags in mapa[detector].values() for t in tags if t not in todas_as_tags]
        if fora:
            raise SystemExit(f"\n[ERRO] {tabelas.TABELA_TAGS}: tags que não existem nos rótulos: {fora}")
    equivalente = {d: {tag: classe for classe, tags in mapa[d].items() for tag in tags} for d in mapa}
    grupo = {**{t: "discreta_estrita" for t in DISCRETA_ESTRITA}, **{t: "discreta_ampla" for t in DISCRETA_AMPLA}, **{t: "ambigua" for t in AMBIGUA}}
    frequencia = {nome: Counter(t for imagens in conj.values() for img in imagens for t in tags_de[img]) for nome, conj in (("total", total), ("500", sub500))}
    gravar("frequencia_tags.csv", [{"tag_MLRSNet": tag, "grupo": grupo.get(tag, "area"), "# In Image": frequencia["total"][tag],
                                    "# In Image (subset 500)": frequencia["500"][tag], "escala": ESCALA.get(tag, ""),
                                    "equivalente_DIOR": equivalente["dior"].get(tag, ""), "equivalente_COCO": equivalente["coco"].get(tag, "")}
                                   for tag in todas_as_tags])

    # ----- 1.4 Tipo de cada cena -----
    discretas = set(DISCRETA_ESTRITA + DISCRETA_AMPLA)
    linhas = []
    for cena in cenas:
        imagens = total[cena]
        com_objeto = sum(bool(discretas & set(tags_de[img])) for img in imagens)
        fracao = com_objeto / len(imagens)
        tipo = "objeto-central" if fracao >= LIMIAR_OBJETO_CENTRAL else ("sem-objeto" if fracao <= LIMIAR_SEM_OBJETO else "mista")
        freq = Counter(t for img in imagens for t in tags_de[img] if t in discretas)
        dominantes = [ESCALA[t] for t, n in freq.items() if n / len(imagens) >= 0.5 and t in ESCALA]
        linhas.append({"Scene Class": cena, "Our Category": tipo, "Fraction": round(fracao, 4), "# Images": com_objeto, "# Total Images": len(imagens),
                       # Escala da cena: a maior entre as tags discretas presentes em pelo menos metade das imagens.
                       "Object scale": max(dominantes, key=ORDEM_ESCALA.get) if dominantes and tipo != "sem-objeto" else "",
                       "Top discrete tags": ", ".join(f"{t} ({n / len(imagens):.2f})" for t, n in freq.most_common(3))})
    linhas.sort(key=lambda l: -l["Fraction"])
    gravar("tabela_1_4.csv", linhas)
    print("    " + ", ".join(f"{tipo}: {n}" for tipo, n in Counter(l["Our Category"] for l in linhas).items()))

    # ----- 1.5 Cobertura: imagens com pelo menos uma tag que o detector sabe nomear -----
    nomeaveis = {d: set(equivalente[d]) for d in equivalente}
    def coberta(img, detector):
        return bool(nomeaveis[detector] & set(tags_de[img]))
    linhas = []
    for nome, conj in (("dataset filtrado", total), ("subset 500", sub500), ("subset 110", sub110)):
        imagens = [img for cena in cenas for img in conj[cena]]
        centrais = [img for l in linhas_tipo(SAIDA) if l["Our Category"] == "objeto-central" for img in conj[l["Scene Class"]]]
        linha = {"conjunto": nome, "n_imagens": len(imagens)}
        for d in ("dior", "coco"):
            n = sum(coberta(img, d) for img in imagens)
            nc = sum(coberta(img, d) for img in centrais)
            linha.update({f"cobertas_{d}": n, f"pct_cobertas_{d}": round(100 * n / len(imagens), 2),
                          # (c) do item 1.5: o mesmo, só nas cenas objeto-central. É o que limita o ganho do E-RAG.
                          f"pct_cobertas_{d}_em_objeto_central": round(100 * nc / len(centrais), 2)})
        linhas.append(linha)
    gravar("cobertura.csv", linhas)
    gravar("cobertura_por_cena.csv", [{"Scene Class": cena, "n_imagens": len(total[cena]),
                                       "pct_cobertas_dior": round(100 * sum(coberta(i, "dior") for i in total[cena]) / len(total[cena]), 2),
                                       "pct_cobertas_coco": round(100 * sum(coberta(i, "coco") for i in total[cena]) / len(total[cena]), 2)} for cena in cenas])
    print(f"    tags com equivalente: DIOR {len(nomeaveis['dior'])} de {len(todas_as_tags)}, COCO {len(nomeaveis['coco'])} de {len(todas_as_tags)}")
    print(f"    classes do detector sem tag no MLRSNet: DIOR {sorted(set(AERIAL_CLASSES[1:]) - set(mapa['dior']))}")

    # ----- 1.1-A O que foi excluído -----
    with open(os.path.join(DATA_DIR, "exclusoes.csv"), encoding="utf-8") as f:
        exclusoes = list(csv.DictReader(f))
    motivos = sorted({e["motivo"] for e in exclusoes})
    por_classe = defaultdict(Counter)
    for e in exclusoes:
        por_classe[e["classe"]][e["motivo"]] += 1
    linhas = []
    for cena in cenas:
        removidas = sum(por_classe[cena].values())
        linhas.append({"classe": cena, "n_original": originais[cena], **{m: por_classe[cena][m] for m in motivos},
                       "n_removidas": removidas, "pct_removido": round(100 * removidas / originais[cena], 2), "n_final": len(total[cena])})
        assert originais[cena] - removidas == len(total[cena]), cena
    linhas.sort(key=lambda l: -l["pct_removido"])
    gravar("remocoes_por_classe.csv", linhas)

    contagem_split = Counter(conjunto.values())
    resumo = [{"item": "imagens no dataset original", "quantidade": sum(originais.values())}]
    resumo += [{"item": f"excluídas: {m}", "quantidade": sum(por_classe[c][m] for c in cenas)} for m in motivos]
    resumo += [{"item": "excluídas (total)", "quantidade": len(exclusoes)}, {"item": "imagens no dataset filtrado", "quantidade": len(conjunto)}]
    resumo += [{"item": f"dataset filtrado: {sp}", "quantidade": contagem_split[sp]} for sp in ("train", "validation", "test")]
    for nome, arquivo in (("subset 500", "split_500.json"), ("subset 110", "split_110.json")):
        _, _, conj = imagens_do_split(arquivo)
        c = Counter(conj.values())
        resumo.append({"item": f"{nome}: total (train / validation / test)", "quantidade": f"{len(conj)} ({c['train']} / {c['validation']} / {c['test']})"})
    gravar("resumo_dataset.csv", resumo)

def linhas_tipo(saida):
    with open(os.path.join(saida, "tabela_1_4.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))

if __name__ == "__main__":
    main()
