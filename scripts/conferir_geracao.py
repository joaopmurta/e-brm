"""
Conferência da geração do piloto (Proximos_passos.md, passo 7; Kaggle.md, seção 8).

    python scripts/conferir_geracao.py comparar data/processed/RAG_local/N_50 data/processed/RAG/N_50
    python scripts/conferir_geracao.py numeros --configs b e i --saida data/validacao/conferencia_geracao.md

comparar: dois RAGs da mesma configuração, grafo a grafo (todos os tensores) e máscara a máscara. Diz se são
          idênticos; se não, onde diferem e quanto. Serve para saber se o controle de vazamento e a
          reprodutibilidade, feitos com o RAG local, valem para o RAG do Kaggle.
numeros:  os números do passo 7 a partir do estatisticas.csv de cada configuração: imagens com nó-objeto por
          tipo de cena e por split, grafos dominados por um nó-objeto, classes que viraram nó e tempos.
composicao: quantos nós-objeto são caixa inteira (retângulo) e quantos são máscara, contados nos grafos.

    python scripts/conferir_geracao.py composicao --configs b e i --saida data/validacao/conferencia_geracao.md
"""
import argparse
import csv
import glob
import os
import sys
from collections import Counter, defaultdict

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
from src.utils import tabelas

# Teste da caixa inteira (5/11/2026): 46,6% das imagens objeto-central de validação com nó-objeto, antes das
# perdas do montar_mapa_erag. Abaixo de 40% na geração = defeito (Proximos_passos.md, passo 7).
COBERTURA_DO_TESTE, LIMITE_DE_DEFEITO = 0.466, 0.40
DOMINANTE = 0.9   # nó-objeto com mais que esta fração dos pixels da imagem


def comparar(pasta_a, pasta_b):
    import torch
    torch.set_num_threads(1)
    nomes_a = sorted(os.path.basename(p) for p in glob.glob(os.path.join(pasta_a, "*.pt")))
    nomes_b = set(os.path.basename(p) for p in glob.glob(os.path.join(pasta_b, "*.pt")))
    so_a, so_b = sorted(set(nomes_a) - nomes_b), sorted(nomes_b - set(nomes_a))
    print(f"{len(nomes_a)} grafos em A, {len(nomes_b)} em B | só em A: {len(so_a)} | só em B: {len(so_b)}")
    iguais, difs, max_dif, mascaras_dif = 0, Counter(), defaultdict(float), 0
    exemplos = []
    for i, nome in enumerate(n for n in nomes_a if n in nomes_b):
        ga = torch.load(os.path.join(pasta_a, nome), weights_only=False)
        gb = torch.load(os.path.join(pasta_b, nome), weights_only=False)
        diferentes = []
        for chave in sorted(set(ga.keys()) | set(gb.keys())):
            va, vb = getattr(ga, chave, None), getattr(gb, chave, None)
            if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor):
                if va.shape != vb.shape:
                    diferentes.append(chave)
                    max_dif[chave] = float("inf")
                elif not torch.equal(va, vb):
                    diferentes.append(chave)
                    max_dif[chave] = max(max_dif[chave], float((va.double() - vb.double()).abs().max()))
            elif va != vb:
                diferentes.append(chave)
        ma = np.load(os.path.join(pasta_a, "masks", nome.replace(".pt", ".npz")))["mask"]
        mb = np.load(os.path.join(pasta_b, "masks", nome.replace(".pt", ".npz")))["mask"]
        if ma.shape != mb.shape or not np.array_equal(ma, mb):
            mascaras_dif += 1
            diferentes.append("mascara")
        if diferentes:
            difs.update(diferentes)
            if len(exemplos) < 5:
                exemplos.append((nome, diferentes))
        else:
            iguais += 1
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1} comparados")
    total = len(nomes_a) - len(so_a)
    print(f"\nIdênticos (todos os tensores e a máscara): {iguais} de {total}")
    if difs:
        print("Campos diferentes (nº de grafos): " + ", ".join(f"{k} {v}" for k, v in difs.most_common()))
        print("Maior diferença absoluta por tensor: " + ", ".join(f"{k} {v:.3g}" for k, v in sorted(max_dif.items())))
        print(f"Máscaras de superpixels diferentes: {mascaras_dif}")
        for nome, campos in exemplos:
            print(f"  ex.: {nome}: {campos}")
    return iguais == total and not so_a and not so_b


def ler_estatisticas(config, target_nodes):
    pasta = os.path.join(PROJECT_ROOT, "data", "processed", config if config != "a" else "RAG", f"N_{target_nodes}")
    with open(os.path.join(pasta, "estatisticas.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f)), pasta


def nos_objeto(linha):
    """[(classe, score, área em pixels)] dos nós-objeto da imagem."""
    if not linha.get("nos_objeto"):
        return []
    return [(c, float(s), int(a)) for c, s, a in (item.rsplit(":", 2) for item in linha["nos_objeto"].split("|"))]


def pct(parte, todo):
    return f"{parte}/{todo} = {100 * parte / todo:.1f}%" if todo else "—"


def numeros(configs, target_nodes, saida):
    tipos = tabelas.tipos_de_cena()
    vistas = tabelas.imagens_vistas_no_teste()
    linhas_md = ["# Conferência da geração do piloto", "",
                 "Gerado por `python scripts/conferir_geracao.py numeros` a partir do `estatisticas.csv` de cada pasta "
                 "(não editar à mão). Critérios em `Proximos_passos.md`, passo 7.", ""]
    for config in configs:
        linhas, pasta = ler_estatisticas(config, target_nodes)
        n = len(linhas)
        com = [l for l in linhas if int(l["n_nos_objeto"]) > 0]
        linhas_md += [f"## Configuração {config}", "", f"- Imagens: {n}; com pelo menos um nó-objeto: {pct(len(com), n)}."]

        # Cobertura por tipo de cena e por split.
        tabela = defaultdict(lambda: [0, 0])
        for l in linhas:
            for chave in ((tipos.get(l["classe_cena"], "?"), "todos"), (tipos.get(l["classe_cena"], "?"), l["split"])):
                tabela[chave][0] += int(l["n_nos_objeto"]) > 0
                tabela[chave][1] += 1
        splits = ["train", "validation", "test", "todos"]
        linhas_md += ["", "| tipo de cena | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
        for tipo in sorted({t for t, _ in tabela}):
            linhas_md.append(f"| {tipo} | " + " | ".join(pct(*tabela[(tipo, s)]) for s in splits) + " |")
        oc_val = tabela[("objeto-central", "validation")]
        if oc_val[1]:
            frac = oc_val[0] / oc_val[1]
            veredito = "abaixo do limite de defeito: conferir a geração" if frac < LIMITE_DE_DEFEITO else "ok"
            linhas_md += ["", f"- **Conferência do passo 7** (objeto-central, validação): {100 * frac:.1f}%, contra "
                          f"{100 * COBERTURA_DO_TESTE:.1f}% no teste da caixa inteira; limite de defeito "
                          f"{100 * LIMITE_DE_DEFEITO:.0f}% → {veredito}."]

        # Cenas objeto-central com menos nó-objeto.
        por_cena = defaultdict(lambda: [0, 0])
        for l in linhas:
            if tipos.get(l["classe_cena"]) == "objeto-central":
                por_cena[l["classe_cena"]][0] += int(l["n_nos_objeto"]) > 0
                por_cena[l["classe_cena"]][1] += 1
        ordem = sorted(por_cena, key=lambda c: por_cena[c][0] / por_cena[c][1])
        linhas_md.append("- Cenas objeto-central, da menor para a maior fração com nó-objeto: " +
                         ", ".join(f"{c} {100 * por_cena[c][0] / por_cena[c][1]:.0f}%" for c in ordem) + ".")
        sem_obj = defaultdict(lambda: [0, 0])
        for l in linhas:
            if tipos.get(l["classe_cena"]) in ("sem-objeto", "landscape"):
                sem_obj[l["classe_cena"]][0] += int(l["n_nos_objeto"]) > 0
                sem_obj[l["classe_cena"]][1] += 1
        piores = sorted(sem_obj, key=lambda c: -sem_obj[c][0] / sem_obj[c][1])[:6]
        linhas_md.append("- Cenas sem objeto com mais nó-objeto (falsos positivos prováveis): " +
                         ", ".join(f"{c} {100 * sem_obj[c][0] / sem_obj[c][1]:.1f}%" for c in piores) + ".")

        # Grafos dominados por um nó-objeto e grafos pequenos.
        dominados, pequenos, classes_dom = 0, 0, Counter()
        for l in com:
            objs = nos_objeto(l)
            frac_total = float(l["frac_pixels_objeto"] or 0)
            if not objs or frac_total <= 0:
                continue
            pixels = sum(a for _, _, a in objs) / frac_total
            maior = max(objs, key=lambda o: o[2])
            if maior[2] / pixels > DOMINANTE:
                dominados += 1
                classes_dom[(maior[0], l["classe_cena"])] += 1
        for l in linhas:
            pequenos += int(l["n_nos"]) < 10
        linhas_md.append(f"- Grafos com um nó-objeto de mais de {100 * DOMINANTE:.0f}% dos pixels: {pct(dominados, n)}"
                         + (" (classe do detector / cena: " + ", ".join(f"{c} / {s} {k}" for (c, s), k in classes_dom.most_common(6)) + ")" if dominados else "")
                         + f"; grafos com menos de 10 nós: {pct(pequenos, n)}.")

        # Nós-objeto: total, por imagem, por classe, caixa inteira.
        todos = [o for l in com for o in nos_objeto(l)]
        por_classe = Counter(c for c, _, _ in todos)
        n_ci = sum(int(l.get("n_caixa_inteira") or 0) for l in linhas)
        por_img = [int(l["n_nos_objeto"]) for l in com]
        linhas_md.append(f"- Nós-objeto: {len(todos)} (por imagem com objeto: mediana {int(np.median(por_img)) if por_img else 0}, "
                         f"máximo {max(por_img) if por_img else 0}); caixas inteiras na detecção: {n_ci}.")
        linhas_md.append("- Classes que viraram nó-objeto: " + ", ".join(f"{c} {k}" for c, k in por_classe.most_common()) + ".")

        # Imagens de teste vistas na inspeção (saem das métricas de teste).
        teste = {l["imagem"] for l in linhas if l["split"] == "test"}
        linhas_md.append(f"- Imagens de teste vistas na inspeção presentes nesta pasta: {len(vistas & teste)} de {len(vistas)}.")

        # Tempo e disco.
        tempos = {k: np.mean([float(l[k]) for l in linhas if l.get(k)]) for k in ("t_detector", "t_u2net", "t_montagem") if linhas[0].get(k) is not None}
        tamanho = sum(os.path.getsize(p) for p in glob.glob(os.path.join(pasta, "*.pt"))) / n / 1024
        linhas_md.append("- Tempo médio por imagem, num worker: " + ", ".join(f"{k[2:]} {v:.3f} s" for k, v in tempos.items())
                         + f"; {tamanho:.1f} KB por grafo.")
        linhas_md.append("")
    texto = "\n".join(linhas_md)
    print(texto)
    if saida:
        os.makedirs(os.path.dirname(saida), exist_ok=True)
        with open(saida, "w", encoding="utf-8") as f:
            f.write(texto + "\n")
        print(f"\nGravado em {saida}")


def composicao(configs, target_nodes, saida):
    """
    Quantos nós-objeto de cada configuração são retângulos (caixa inteira) e quantos são máscara, pelos próprios
    grafos: um nó com solidez e extensão (features 10 e 11) de pelo menos 0,99 é um retângulo. Na configuração i
    (tudo caixa) a fração deve ficar perto de 100%; é o controle do critério.
    """
    import torch
    from src.utils.graph_utils import AERIAL_CLASSES, COCO_CLASSES, FEATURES_DO_NO
    torch.set_num_threads(1)
    i_sol, i_ext = FEATURES_DO_NO.index("solidez"), FEATURES_DO_NO.index("extensao")
    linhas_md = ["", "## Composição dos nós-objeto (caixa inteira contra máscara)", "",
                 "Pelos grafos: nó-objeto com solidez e extensão ≥ 0,99 conta como retângulo (caixa inteira). "
                 "`python scripts/conferir_geracao.py composicao`.", "",
                 "| configuração | nós-objeto | retângulos | máscaras |", "|---|---|---|---|"]
    por_classe_md = []
    for config in configs:
        linhas, pasta = ler_estatisticas(config, target_nodes)
        nomes_classes = COCO_CLASSES if "coco" in open(os.path.join(pasta, "manifest.json"), encoding="utf-8").read() else AERIAL_CLASSES
        total, retang, por_classe = 0, 0, defaultdict(lambda: [0, 0])
        for caminho in glob.glob(os.path.join(pasta, "*.pt")):
            g = torch.load(caminho, weights_only=False)
            objeto = g.is_object.view(-1).bool()
            if not objeto.any():
                continue
            x = g.x[objeto]
            ret = (x[:, i_sol] >= 0.99) & (x[:, i_ext] >= 0.99)
            for c, r in zip(g.obj_class[objeto].tolist(), ret.tolist()):
                por_classe[nomes_classes[int(c)]][0] += 1
                por_classe[nomes_classes[int(c)]][1] += int(r)
            total += int(objeto.sum())
            retang += int(ret.sum())
        linhas_md.append(f"| {config} | {total} | {pct(retang, total)} | {pct(total - retang, total)} |")
        maiores = sorted(por_classe, key=lambda c: -por_classe[c][0])[:12]
        por_classe_md.append(f"- **{config}**, retângulos por classe (as 12 com mais nós): " + ", ".join(
            f"{c} {100 * por_classe[c][1] / por_classe[c][0]:.0f}% de {por_classe[c][0]}" for c in maiores) + ".")
    texto = "\n".join(linhas_md + [""] + por_classe_md)
    print(texto)
    if saida:
        with open(saida, "a", encoding="utf-8") as f:
            f.write(texto + "\n")
        print(f"\nAcrescentado a {saida}")


def main():
    parser = argparse.ArgumentParser(description="Conferência da geração do piloto")
    sub = parser.add_subparsers(dest="comando", required=True)
    p = sub.add_parser("comparar", help="Compara dois RAGs grafo a grafo")
    p.add_argument("pasta_a")
    p.add_argument("pasta_b")
    p = sub.add_parser("numeros", help="Números do passo 7 a partir do estatisticas.csv")
    p.add_argument("--configs", nargs="+", default=["b", "e", "i"])
    p.add_argument("--target_nodes", type=int, default=50)
    p.add_argument("--saida", default=None)
    p = sub.add_parser("composicao", help="Nós-objeto que são caixa inteira, contados nos grafos")
    p.add_argument("--configs", nargs="+", default=["b", "e", "i"])
    p.add_argument("--target_nodes", type=int, default=50)
    p.add_argument("--saida", default=None, help="Acrescenta ao fim deste arquivo (o do comando numeros)")
    args = parser.parse_args()
    if args.comando == "comparar":
        sys.exit(0 if comparar(args.pasta_a, args.pasta_b) else 1)
    if args.comando == "composicao":
        composicao(args.configs, args.target_nodes, args.saida)
        return
    numeros(args.configs, args.target_nodes, args.saida)


if __name__ == "__main__":
    main()
