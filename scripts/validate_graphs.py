"""
Validação dos grafos gerados (Etapa 3 do Data_Pipeline_Validation.md, itens 3.1 a 3.4).

    python scripts/validate_graphs.py --config_id a --subset 500
    python scripts/validate_graphs.py --config_id b --subset 500 --target_nodes 50

Só lê data/processed (não precisa das imagens nem dos modelos). Para uma configuração de
E-RAG, valida também o RAG base das mesmas imagens e a relação entre os dois.

Grava em data/validacao/{config}_N{target_nodes}[_subset{N}]/:
  resumo.json      números gerais e os critérios de liberação (item 3.8)
  problemas.csv    uma linha por problema encontrado (vazio = nada a corrigir)
  por_classe.csv   por classe de cena: imagens, nós, nós-objeto, imagens sem nó-objeto
  deteccoes.csv    por classe do detector e tipo de cena: detecções e nós-objeto
  presenca.csv     (item 3.5) precisão e revocação de presença por classe do detector, contra as
                   tags do MLRSNet. Só com data/tabelas/tabela_1_5.csv e os rótulos em data/raw.

Termina com código de saída 1 se houver algum problema.
"""
import os
import sys
import csv
import json
import argparse
from collections import Counter, defaultdict

import numpy as np
import torch
from tqdm import tqdm
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "src", "graph_builder"))
import dataset_parallel as dp
from src.utils.graph_utils import checar_rotulos_contiguos, checar_grafo, FEATURES_DO_NO
from src.utils.manifest import sha256_arquivo
from src.utils import tabelas

VALIDACAO_DIR = os.path.join(PROJECT_ROOT, "data", "validacao")
ATRIBUTOS = ["edge_attr", "edge_index", "is_object", "name", "obj_class", "x", "y"]


def concordancia_com_tags(erags, estatisticas, nome_detector):
    """
    [3.5] Presença por classe do detector: a classe foi detectada na imagem (acima do conf da
    geração) x a imagem tem uma tag equivalente do MLRSNet. Precisa de data/tabelas/tabela_1_5.csv e
    dos .csv de rótulos; sem eles, devolve None.
    """
    mapa = tabelas.mapa_de_tags(nome_detector)
    if mapa is None or not os.path.isdir(tabelas.LABELS_DIR):
        return None
    cenas = sorted({os.path.basename(os.path.dirname(img)) for img in erags})
    tags = tabelas.tags_por_imagem(cenas)
    linhas = []
    for classe, equivalentes in sorted(mapa.items()):
        vp = fp = fn = 0
        for img, (g, _) in erags.items():
            tem = bool(equivalentes & set(tags.get(g.name, [])))
            detectadas = {item.rsplit(":", 1)[0] for item in filter(None, (estatisticas.get(g.name, {}).get("deteccoes") or "").split("|"))}
            detectou = classe in detectadas
            vp, fp, fn = vp + (tem and detectou), fp + (detectou and not tem), fn + (tem and not detectou)
        precisao = vp / (vp + fp) if vp + fp else 0.0
        revocacao = vp / (vp + fn) if vp + fn else 0.0
        linhas.append({"classe_detector": classe, "tags_equivalentes": "|".join(sorted(equivalentes)), "n_imagens_com_a_tag": vp + fn,
                       "precisao": round(precisao, 4), "revocacao": round(revocacao, 4),
                       "f1": round(2 * precisao * revocacao / (precisao + revocacao), 4) if precisao + revocacao else 0.0})
    return linhas

def ler_csv(caminho):
    if not os.path.isfile(caminho):
        return None
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def checar_um_grafo(caminho_pt, n_classes_detector, n_cenas):
    """Assertions do item 3.2 em um grafo. Devolve (Data, medidas); levanta AssertionError se algo falhar."""
    g = torch.load(caminho_pt, map_location="cpu", weights_only=False)
    assert sorted(g.keys()) == ATRIBUTOS, f"atributos {sorted(g.keys())}"
    with np.load(dp.caminho_mascara(caminho_pt)) as arquivo:
        mapa = arquivo["mask"]
    altura, largura = mapa.shape

    N = checar_rotulos_contiguos(mapa)                       # rótulos contíguos 1..N
    checar_grafo(g.x, g.edge_index, N)                       # índices, self-loops, simetria, NaN/inf
    E = g.edge_index.shape[1]
    assert g.x.shape == (N, len(FEATURES_DO_NO)), f"x com forma {tuple(g.x.shape)}"
    assert g.edge_attr.shape == (E, 1), f"edge_attr com forma {tuple(g.edge_attr.shape)}"
    assert g.is_object.shape == (N, 1) and g.obj_class.shape == (N,), "is_object/obj_class com forma errada"
    assert 0 <= int(g.y) < n_cenas, f"y = {int(g.y)}"

    # Faixas das features (layout em graph_utils.py).
    assert g.x[:, 0:3].min() >= 0 and g.x[:, 0:3].max() <= 255, "média de cor fora de [0, 255]"
    assert g.x[:, 3:6].min() >= 0 and g.x[:, 3:6].max() <= 128, "desvio de cor fora de [0, 128]"
    assert g.x[:, 6].min() >= 0 and g.x[:, 6].max() <= largura - 1, "x do centroide fora da imagem"
    assert g.x[:, 7].min() >= 0 and g.x[:, 7].max() <= altura - 1, "y do centroide fora da imagem"
    assert g.x[:, 8:13].min() >= 0 and g.x[:, 8:13].max() <= 1, "área ou forma fora de [0, 1]"
    assert g.x[:, 13:15].min() >= 0, "gradiente negativo"
    assert g.x[:, 15:18].min() >= 0 and g.x[:, 15:18].max() <= 255, "Lab fora de [0, 255]"
    if E > 0:
        assert g.edge_attr.min() >= 0 and g.edge_attr.max() <= 1, "edge_attr fora de [0, 1]"
    eh_objeto = g.is_object[:, 0] > 0
    assert bool(((g.obj_class >= 0) == eh_objeto).all()), "is_object não bate com obj_class"
    assert int(g.obj_class.min()) >= -1, "obj_class menor que -1"
    if n_classes_detector is None:
        assert not bool(eh_objeto.any()), "RAG com nó-objeto"
    else:
        assert int(g.obj_class.max()) < n_classes_detector, f"obj_class {int(g.obj_class.max())} fora do detector"

    # Conectividade: um grafo de segmentação deveria ser conexo.
    adjacencia = coo_matrix((np.ones(E), (g.edge_index[0].numpy(), g.edge_index[1].numpy())), shape=(N, N))
    n_componentes, _ = connected_components(adjacencia, directed=False)
    n_isolados = N - len(np.unique(g.edge_index.numpy())) if N > 1 else 0
    return g, {"n_nos": N, "n_arestas": E // 2, "n_objetos": int(eh_objeto.sum()), "n_componentes": int(n_componentes), "n_isolados": int(n_isolados)}

def validar_pasta(pasta, prefixo, imagens, target_nodes, caminho_split, n_cenas, problemas):
    """Itens 3.1 e 3.2 em uma pasta. Devolve (resumo, {caminho da imagem: (Data, medidas)})."""
    nome_pasta = os.path.relpath(pasta, dp.PROCESSED_DIR)
    def problema(tipo, alvo, detalhe):
        problemas.append({"pasta": nome_pasta, "tipo": tipo, "alvo": alvo, "detalhe": detalhe})

    # --- 3.1 Manifesto, falhas e completude ---
    n_classes_detector = None
    caminho_manifesto = os.path.join(pasta, "manifest.json")
    if not os.path.isfile(caminho_manifesto):
        problema("manifesto", "manifest.json", "ausente")
        config = {}
    else:
        config = dp._ler_json(caminho_manifesto)["config"]
        if config.get("target_nodes") != target_nodes:
            problema("manifesto", "target_nodes", f"gravado {config.get('target_nodes')}, pedido {target_nodes}")
        if config.get("split_sha256") != sha256_arquivo(caminho_split):
            problema("manifesto", "split_sha256", "a pasta foi gerada com outro split.json")
        if config.get("grafo") == "erag":
            n_classes_detector = len(dp.DETECTORES[config["detector"]]["classes"])

    falhas = ler_csv(os.path.join(pasta, "falhas.csv")) or []
    for linha in falhas:
        problema("falha_de_geracao", os.path.basename(linha["imagem"]), f"{linha['etapa']}: {linha['excecao']} {linha['mensagem']}")

    esperados = {img: dp.caminho_grafo(pasta, prefixo, split_name, idx, img) for img, idx, split_name in imagens}
    presentes = {img: c for img, c in esperados.items() if os.path.exists(c)}
    for img in sorted(set(esperados) - set(presentes)):
        problema("grafo_ausente", os.path.basename(img), "sem .pt")

    estatisticas = ler_csv(os.path.join(pasta, "estatisticas.csv"))
    if estatisticas is None:
        problema("estatisticas", "estatisticas.csv", "ausente")
        estatisticas = []
    com_linha = Counter(linha["imagem"] for linha in estatisticas)
    for nome, vezes in com_linha.items():
        if vezes > 1:
            problema("estatisticas", nome, f"{vezes} linhas para a mesma imagem")

    # --- 3.2 Varredura das assertions ---
    grafos = {}
    for img, caminho_pt in tqdm(sorted(presentes.items()), desc=f"Checando {nome_pasta}"):
        nome = os.path.basename(img).split('.')[0]
        try:
            grafos[img] = checar_um_grafo(caminho_pt, n_classes_detector, n_cenas)
        except Exception as e:
            problema("assertion", nome, f"{type(e).__name__}: {e}")
            continue
        if nome not in com_linha:
            problema("estatisticas", nome, "grafo sem linha no estatisticas.csv")

    medidas = [m for _, m in grafos.values()]
    nos = np.array([m["n_nos"] for m in medidas]) if medidas else np.array([0])
    arestas = np.array([m["n_arestas"] for m in medidas]) if medidas else np.array([0])
    resumo = {
        "pasta": nome_pasta,
        "config": config,
        "esperados": len(esperados), "presentes": len(presentes), "aprovados_nas_assertions": len(grafos),
        "falhas_de_geracao": len(falhas),
        "nos": {"min": int(nos.min()), "media": round(float(nos.mean()), 2), "max": int(nos.max()),
                "diferente_do_pedido": int((nos != target_nodes).sum()) if prefixo == "RAG" else None},
        # Arestas não direcionadas (cada par de nós vizinhos conta uma vez).
        "arestas": {"min": int(arestas.min()), "media": round(float(arestas.mean()), 2), "max": int(arestas.max())},
        "grafos_desconexos": sum(m["n_componentes"] > 1 for m in medidas),
        "grafos_com_no_isolado": sum(m["n_isolados"] > 0 for m in medidas),
    }
    return resumo, grafos, {linha["imagem"]: linha for linha in estatisticas}


def main():
    parser = argparse.ArgumentParser(description="Validação dos grafos gerados (Etapa 3)")
    parser.add_argument("--config_id", required=True, help="Configuração do configs.yaml (a = só o RAG base)")
    parser.add_argument("--subset", type=int, default=0, help="Valida as imagens de data/split_N.json. Sem ele, o split completo")
    parser.add_argument("--target_nodes", type=int, default=50)
    args = parser.parse_args()

    cfg = dp.carregar_config(args.config_id)
    imagens, caminho_split = dp.carregar_split(args.subset, checar_imagens=False)
    n_cenas = len(dp._ler_json(caminho_split)["classes"])
    tipos = tabelas.tipos_de_cena()
    problemas = []

    dir_rag = os.path.join(dp.PROCESSED_DIR, dp.PASTA_RAG, f"N_{args.target_nodes}")
    resumo_rag, rags, _ = validar_pasta(dir_rag, "RAG", imagens, args.target_nodes, caminho_split, n_cenas, problemas)
    resumo = {"config_id": args.config_id, "subset": args.subset or "completo", "target_nodes": args.target_nodes, "rag": resumo_rag}

    saida = os.path.join(VALIDACAO_DIR, f"{args.config_id}_N{args.target_nodes}" + (f"_subset{args.subset}" if args.subset else ""))
    os.makedirs(saida, exist_ok=True)
    por_classe, deteccoes = [], []

    if cfg["grafo"] == "erag":
        dir_erag = os.path.join(dp.PROCESSED_DIR, args.config_id, f"N_{args.target_nodes}")
        resumo_erag, erags, estatisticas = validar_pasta(dir_erag, "ERAG", imagens, args.target_nodes, caminho_split, n_cenas, problemas)
        resumo["erag"] = resumo_erag

        # --- 3.1 Conjuntos idênticos / 3.2 sanidade cruzada: E-RAG sem nó-objeto == RAG ---
        resumo["conjuntos_rag_e_erag_identicos"] = set(rags) == set(erags)
        for img in sorted(set(rags) ^ set(erags)):
            problemas.append({"pasta": resumo_erag["pasta"], "tipo": "conjunto_diferente", "alvo": os.path.basename(img),
                              "detalhe": "só no RAG" if img in rags else "só no E-RAG"})
        sem_objeto = [img for img, (_, m) in erags.items() if m["n_objetos"] == 0 and img in rags]
        diferentes = [img for img in sem_objeto if not (torch.equal(erags[img][0].x, rags[img][0].x)
                                                         and torch.equal(erags[img][0].edge_index, rags[img][0].edge_index))]
        for img in diferentes:
            problemas.append({"pasta": resumo_erag["pasta"], "tipo": "sanidade_cruzada", "alvo": os.path.basename(img),
                              "detalhe": "E-RAG sem nó-objeto difere do RAG"})
        resumo["erag_sem_objeto_igual_ao_rag"] = f"{len(sem_objeto) - len(diferentes)} de {len(sem_objeto)}"

        # --- 3.4 Taxa de nós-objeto, por classe de cena e por tipo ---
        grupos = defaultdict(list)
        for img, (g, m) in erags.items():
            grupos[os.path.basename(os.path.dirname(img))].append((m, estatisticas.get(g.name, {})))
        for cena in sorted(grupos):
            itens = grupos[cena]
            n = len(itens)
            caixas = sum(int(e.get("n_caixas", 0) or 0) for _, e in itens)
            objetos = sum(m["n_objetos"] for m, _ in itens)
            por_classe.append({
                "classe_cena": cena, "tipo": tipos.get(cena, ""), "n_imagens": n,
                "n_sem_no_objeto": sum(m["n_objetos"] == 0 for m, _ in itens),
                "pct_com_no_objeto": round(100 * sum(m["n_objetos"] > 0 for m, _ in itens) / n, 1),
                "nos_objeto_por_imagem": round(objetos / n, 2),
                "nos_por_imagem": round(sum(m["n_nos"] for m, _ in itens) / n, 1),
                "arestas_por_imagem": round(sum(m["n_arestas"] for m, _ in itens) / n, 1),
                "caixas_acima_do_conf": caixas,
                "pct_caixas_que_viram_no": round(100 * objetos / caixas, 1) if caixas else "",
                "frac_pixels_objeto_media": round(float(np.mean([float(e.get("frac_pixels_objeto", 0) or 0) for _, e in itens])), 4),
            })
        for tipo in sorted({linha["tipo"] for linha in por_classe}):
            do_tipo = [linha for linha in por_classe if linha["tipo"] == tipo]
            n = sum(linha["n_imagens"] for linha in do_tipo)
            resumo.setdefault("pct_imagens_com_no_objeto_por_tipo", {})[tipo or "sem tipo"] = round(
                100 * (n - sum(linha["n_sem_no_objeto"] for linha in do_tipo)) / n, 1)

        # --- 3.3 Histograma de classes detectadas, por tipo de cena ---
        contagem = defaultdict(Counter)
        for img, (g, _) in erags.items():
            tipo = tipos.get(os.path.basename(os.path.dirname(img)), "sem tipo")
            linha = estatisticas.get(g.name, {})
            for item in filter(None, (linha.get("deteccoes") or "").split("|")):
                contagem[(item.rsplit(":", 1)[0], tipo)]["detectadas"] += 1
            for item in filter(None, (linha.get("nos_objeto") or "").split("|")):
                contagem[(item.rsplit(":", 2)[0], tipo)]["viraram_no"] += 1
        deteccoes = [{"classe_detector": classe, "tipo_de_cena": tipo, "detectadas": c["detectadas"], "viraram_no": c["viraram_no"]}
                     for (classe, tipo), c in sorted(contagem.items(), key=lambda kv: -kv[1]["detectadas"])]

        # --- 3.5 Concordância detector x tags do MLRSNet ---
        presenca = concordancia_com_tags(erags, estatisticas, resumo_erag["config"].get("detector", cfg["detector"]))
        if presenca is None:
            print(f"[!] Item 3.5 não calculado: falta {tabelas.TABELA_TAGS} ou a pasta de rótulos {tabelas.LABELS_DIR}.")
    else:
        # Para o RAG, a tabela por classe traz só o número de nós.
        grupos = defaultdict(list)
        for img, (_, m) in rags.items():
            grupos[os.path.basename(os.path.dirname(img))].append(m)
        por_classe = [{"classe_cena": cena, "tipo": tipos.get(cena, ""), "n_imagens": len(ms),
                       "nos_por_imagem": round(sum(m["n_nos"] for m in ms) / len(ms), 1),
                       "arestas_por_imagem": round(sum(m["n_arestas"] for m in ms) / len(ms), 1)} for cena, ms in sorted(grupos.items())]

    # --- 3.8 Critérios de liberação (os limiares são decisão registrada no documento) ---
    alvo = resumo.get("erag", resumo_rag)
    resumo["criterios"] = {
        "pct_falhas_de_geracao": round(100 * alvo["falhas_de_geracao"] / max(1, alvo["esperados"]), 3),
        "pct_aprovados_nas_assertions": round(100 * alvo["aprovados_nas_assertions"] / max(1, alvo["esperados"]), 3),
        "manifesto_presente": bool(alvo["config"]),
        "n_problemas": len(problemas),
    }

    def gravar_csv(nome, linhas, campos=None):
        with open(os.path.join(saida, nome), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=campos or (list(linhas[0]) if linhas else []))
            writer.writeheader()
            writer.writerows(linhas)
    with open(os.path.join(saida, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)
    gravar_csv("problemas.csv", problemas, ["pasta", "tipo", "alvo", "detalhe"])
    gravar_csv("por_classe.csv", por_classe)
    if deteccoes:
        gravar_csv("deteccoes.csv", deteccoes)
    if cfg["grafo"] == "erag" and presenca:
        gravar_csv("presenca.csv", presenca)

    print("\n" + "=" * 70)
    for chave in ("rag", "erag"):
        if chave in resumo:
            r = resumo[chave]
            print(f"{r['pasta']}: {r['presentes']} de {r['esperados']} grafos | aprovados nas assertions: {r['aprovados_nas_assertions']} | "
                  f"falhas de geração: {r['falhas_de_geracao']}")
            print(f"  nós por grafo: mín {r['nos']['min']}, média {r['nos']['media']}, máx {r['nos']['max']} | "
                  f"arestas por grafo: mín {r['arestas']['min']}, média {r['arestas']['media']}, máx {r['arestas']['max']}")
            print(f"  desconexos: {r['grafos_desconexos']} | com nó isolado: {r['grafos_com_no_isolado']}")
    if "erag" in resumo:
        print(f"Conjuntos RAG e E-RAG idênticos: {resumo['conjuntos_rag_e_erag_identicos']} | "
              f"E-RAG sem nó-objeto igual ao RAG: {resumo['erag_sem_objeto_igual_ao_rag']}")
        print(f"% de imagens com nó-objeto, por tipo de cena: {resumo.get('pct_imagens_com_no_objeto_por_tipo', {})}")
    tipos_de_problema = Counter(p["tipo"] for p in problemas)
    print(f"Problemas: {len(problemas)} {dict(tipos_de_problema) if problemas else ''}")
    print(f"Relatórios em {saida}")
    print("=" * 70)
    sys.exit(1 if problemas else 0)

if __name__ == "__main__":
    main()
