"""
Documento de procedência dos dados (To_do.md, seção 7; pedido de alta importância de 23/10/2026).

    python scripts/procedencia.py              # gera doc/Procedencia_dos_dados.md e confere
    python scripts/procedencia.py --conferir   # só confere; sai com erro se algo divergir

É só registro: como cada conjunto foi criado, com todos os parâmetros finais, a regra e a data de cada decisão,
ambiente, commits e hashes. Nenhum número é escrito à mão: tudo sai dos manifestos das pastas de grafos, do
split.json, dos manifestos dos modelos, dos arquivos (sha256) e do resultados/results.csv. A conferência automática
compara os valores dos manifestos com os valores documentados (PARAMETROS, abaixo) e os hashes entre si (o detector e
o U²-Net de cada pasta contra os arquivos locais, o split de cada pasta e de cada treino contra o split.json, o
manifesto de cada treino contra o da pasta que ele leu, as tabelas do CLIP contra as dos notebooks do Kaggle).
O texto do TCC é escrito à parte.
"""
import os
import sys
import csv
import json
import glob
import hashlib
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
SAIDA = os.path.join(PROJECT_ROOT, "doc", "Procedencia_dos_dados.md")
PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
TARGET_NODES = 50

# Valor final de cada parâmetro do PARAMS_ERAG e dos manifestos, com a decisão (data, regra, onde). A conferência exige
# que os manifestos de todas as pastas de E-RAG tenham exatamente estes valores (as exceções por configuração ficam em
# POR_CONFIG). Fonte: doc/Registro_de_decisoes.md.
PARAMETROS = {
    "target_nodes": (50, "até 7/10", "plano do piloto (H1 e H2 ficam para a varredura)", "Train_Test_Validation.md"),
    "num_init_seeds": (2000, "até 4/10", "sementes iniciais do DISF", "Data_Pipeline_Validation.md 2.2"),
    "augment": (False, "até 4/10", "sem aumento de dados nos grafos", "Data_Pipeline_Validation.md"),
    "detector_min_size": (256, "7/10 (reconfirmado em 22/10)", "maior F1 de presença no MLRSNet (validação)", "Detector.md"),
    "min_caixa_px": (10, "até 7/10", "caixas com lado < 10 px saem", "U2net.md 4.3"),
    "u2net_margem": (0.25, "5/11", "maior B/C na inspeção (66/154 = 42,9%), lotes 1 a 3", "Inspecao_resultado.md A3"),
    "u2net_manter_proporcao": (True, "5/11", "idem (rodada vencedora)", "Inspecao_resultado.md A3"),
    "u2net_recorte_quadrado": (False, "5/11", "idem", "Inspecao_resultado.md A3"),
    "classes_caixa_inteira": (["stadium"], "5/11", "classes de região: stadium → caixa (3 de 5); as demais → máscara",
                              "Inspecao_resultado.md A4"),
    "u2net_limiar": (0.5, "até 7/10", "limiar do sigmoide bruto do U²-Net", "U2net.md"),
    "u2net_area_min": (0.05, "7/10", "máscara < 5% da caixa é rejeitada (áreas só mudam com 3 máscaras boas rejeitadas)",
                       "U2net.md 4.3; Proximos_passos.md passo 3"),
    "u2net_area_max": (0.95, "7/10", "máscara > 95% do recorte é rejeitada", "U2net.md 4.3"),
    "u2net_mascara_na_margem": (True, "7/10", "a máscara pode ir além da caixa, até o limite do recorte", "U2net.md 4.3"),
    "u2net_iou_min": (0.5, "7/10", "IoU da caixa da máscara com a caixa detectada < 0,5 → rejeitada", "U2net.md 4.3"),
    "u2net_rejeicao": ("caixa_se_score", "4/11 (mantida em 5/11)", "máscara rejeitada → caixa inteira se score ≥ 0,8; "
                       "senão descarta (decisão do usuário; teste da caixa inteira)", "Inspecao_resultado.md A5"),
    "u2net_rejeicao_score_min": (0.8, "7/10", "score mínimo para a caixa inteira", "U2net.md 4.3"),
    "contencao_mesma_classe": (0.8, "7/10", "caixa contida (> 80%) em outra da mesma classe sai", "U2net.md 4.3"),
    "min_resto_px": (30, "7/10", "fragmento de superpixel < 30 px é fundido ao vizinho", "U2net.md 4.3"),
    "min_fracao_restante": (0.5, "7/10", "objeto com < 50% da própria máscara é descartado", "U2net.md 4.3"),
    "nms_iou": (None, "4/11", "NMS entre classes desligado (nenhum par de classes com IoU > 0,5 no lote 1)",
                "Proximos_passos.md passo 4"),
    "max_objetos": (None, "até 7/10", "sem limite de objetos por imagem", "U2net.md"),
}
# O que muda entre as configurações de E-RAG (configs.yaml).
POR_CONFIG = {
    "b": {"detector": "coco", "u2net": "cru", "no_objeto": "mascara", "conf": 0.15},
    "e": {"detector": "dior", "u2net": "cru", "no_objeto": "mascara", "conf": 0.6},
    "i": {"detector": "dior", "u2net": "nenhum", "no_objeto": "caixa", "conf": 0.6},
    "i3": {"detector": "dior", "u2net": "nenhum", "no_objeto": "caixa", "conf": 0.3},
}
DECISAO_CONF = {
    0.6: ("5/11", "menor valor em {0,6; 0,7; 0,8} com ≥ 90% de caixas certas na inspeção (154/171); confirmado pelo "
                  "usuário (\"menos caixas, mas caixas reais\")", "Inspecao_resultado.md A2"),
    0.15: ("7/10", "maior F1 de presença do COCO no MLRSNet", "Detector.md"),
    0.3: ("10/11", "teste da certeza das caixas (i3), regra escrita antes", "Proximos_passos.md passo 9"),
}
# sha256 conferidos nos notebooks do Kaggle (kaggle/03_treinar.ipynb) e no dataset ebrm-clip-finetunado.
SHA_TABELAS = {"clip_table_coco_cru.pt": "907e8c5277dd434e3b040f3dca9f337c16a25df8ae017b9eba52b71180e5e6b6",
               "clip_table_dior_cru.pt": "6e38774a9840e68d8870b469445948a387548ccf00332edd0a7cf1a617c75cd3",
               "clip_table_dior_finetunado.pt": "102d5aa0348ceb5553d947b1c41e1134bdd54892e477d69c5406d25b67793d79"}
SHA_CLIP_BASE = "d5853196afb60ca6373692d9af911aacd8fa821af6d4af54720d4eb9c8f5da0a"

problemas = []


def sha256(caminho, _cache={}):
    if caminho not in _cache:
        h = hashlib.sha256()
        with open(caminho, "rb") as f:
            for bloco in iter(lambda: f.read(1 << 20), b""):
                h.update(bloco)
        _cache[caminho] = h.hexdigest()
    return _cache[caminho]


def rel(caminho):
    return os.path.relpath(caminho, PROJECT_ROOT)


def conferir(condicao, mensagem):
    if not condicao:
        problemas.append(mensagem)
    return "ok" if condicao else "**DIVERGE**"


def ler_json(caminho):
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def linhas_csv(caminho):
    if not os.path.isfile(caminho):
        return 0
    with open(caminho, encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def fmt(valor):
    if isinstance(valor, float):
        return f"{valor:g}".replace(".", ",")
    if isinstance(valor, bool):
        return "sim" if valor else "não"
    if valor is None:
        return "nenhum"
    return str(valor)


def secao_dados(md):
    split = ler_json(os.path.join(PROJECT_ROOT, "data", "split.json"))
    meta = split["meta"]
    md += ["## 1. Dados: MLRSNet filtrado e partição", "",
           "- **Origem:** MLRSNet (Qi et al., 2020), no Kaggle como `vigneshwar472/mlrs-net`; aqui em `data/raw/MLRSNet`.",
           f"- **Imagens:** {meta['n_original']} no original; {meta['n_excluidas']} excluídas; {meta['n_final']} no conjunto filtrado.",
           "- **Excluídas por motivo:** " + "; ".join(f"{k} {v}" for k, v in meta["excluidas_por_motivo"].items()) + ".",
           f"- **Partição** (semente {meta['seed']}, proporções {meta['proporcoes']}): "
           + ", ".join(f"{k} {v}" for k, v in meta["n_por_split"].items()) + ".",
           f"- **sha256 da lista de exclusões** (no split.json): `{meta['exclusoes_sha256']}`.", ""]
    md += ["| arquivo | imagens (treino / validação / teste) | sha256 |", "|---|---|---|"]
    for nome in ("split.json", "split_500.json", "split_110.json", "exclusoes.csv"):
        caminho = os.path.join(PROJECT_ROOT, "data", nome)
        if not os.path.isfile(caminho):
            continue
        contagem = ""
        if nome.endswith(".json"):
            s = ler_json(caminho)
            contagem = " / ".join(str(sum(len(v) for v in s["splits"][c].values())) for c in ("train", "validation", "test"))
        md.append(f"| `data/{nome}` | {contagem} | `{sha256(caminho)}` |")
    vistas = os.path.join(PROJECT_ROOT, "data", "tabelas", "imagens_vistas_no_teste.csv")
    md += ["", f"- **Imagens de teste vistas na inspeção:** {linhas_csv(vistas)} (`{rel(vistas)}`, sha256 `{sha256(vistas)[:16]}…`); "
           "saem de todas as métricas de teste (`scripts/test.py`; decisão de 5/11).", ""]
    return meta


def secao_modelos(md):
    md += ["## 2. Modelos e pesos", ""]
    dior = os.path.join(PROJECT_ROOT, "saved_models", "dior")
    man = ler_json(os.path.join(dior, "manifest.json"))
    hp = man.get("hiperparametros", {})
    melhor = man.get("melhor", {})
    md += [f"- **Detector DIOR:** {man.get('modelo')}; {len(man.get('classes', [])) - 1} classes.",
           f"  - Treino: {hp.get('epochs')} épocas, lote {hp.get('batch_size')}, lr {hp.get('lr')}, weight decay "
           f"{hp.get('weight_decay')}, semente {hp.get('seed')}; melhor época {melhor.get('epoca')} "
           f"(mAP@0,5 de validação {float(melhor.get('mAP50', 0)):.4f}).",
           f"  - Pesos: `saved_models/dior/best.pth`, sha256 `{sha256(os.path.join(dior, 'best.pth'))}`.",
           "- **Detector COCO:** `fasterrcnn_resnet50_fpn_v2` do torchvision com os pesos DEFAULT (sem ajuste)."]
    u2 = os.path.join(PROJECT_ROOT, "saved_models", "u2net", "u2net.pth")
    md.append(f"- **U²-Net:** pesos públicos, sem ajuste; `saved_models/u2net/u2net.pth`, sha256 `{sha256(u2)}`.")
    base = os.path.join(PROJECT_ROOT, "models", "clip_encoder", "model.safetensors")
    if os.path.isfile(base):
        md.append(f"- **CLIP base (ViT-B/32):** `models/clip_encoder`, sha256 `{sha256(base)}` "
                  f"({conferir(sha256(base) == SHA_CLIP_BASE, 'CLIP base: sha256 diferente do dataset ebrm-clip-base')}).")
    fin = os.path.join(PROJECT_ROOT, "models", "clip_specialized")
    if os.path.isfile(os.path.join(fin, "manifest.json")):
        m = ler_json(os.path.join(fin, "manifest.json"))
        h = m["hiperparametros"]
        md += [f"- **CLIP finetunado:** {m['treinado']}; {h['epochs']} épocas, lote {h['batch_size']}, lr {h['lr']}, "
               f"semente {h['seed']}; {m['dados']['n_treino']} imagens de treino (split sha256 `{m['dados']['split_sha256'][:16]}…`).",
               f"  - Seleção por {m['criterio_de_selecao']}: {m['validacao_antes']['i2t_R@5']:.4f} → {m['melhor']['i2t_R@5']:.4f} "
               f"(época {m['melhor']['epoca']}); commit `{m['ambiente']['commit'][:7]}`, {m['data']}.",
               f"  - Pesos: `models/clip_specialized/model.safetensors`, sha256 `{sha256(os.path.join(fin, 'model.safetensors'))}`."]
    md += ["", "| tabela do CLIP (vetor por classe do detector) | sha256 | conferência |", "|---|---|---|"]
    for nome, esperado in SHA_TABELAS.items():
        caminho = os.path.join(PROJECT_ROOT, "data", "clip_tables", nome)
        if os.path.isfile(caminho):
            md.append(f"| `{nome}` | `{sha256(caminho)}` | {conferir(sha256(caminho) == esperado, f'{nome}: sha256 diferente do Kaggle')} |")
        else:
            md.append(f"| `{nome}` | (não está em data/clip_tables) | — |")
    md.append("")


def secao_grafos(md, meta):
    pastas = sorted(p for p in glob.glob(os.path.join(PROCESSED, "*", f"N_{TARGET_NODES}"))
                    if os.path.basename(os.path.dirname(p)) != "RAG_local")
    sha_split = sha256(os.path.join(PROJECT_ROOT, "data", "split.json"))
    sha_detector = {"dior": sha256(os.path.join(PROJECT_ROOT, "saved_models", "dior", "best.pth"))}
    sha_u2net = sha256(os.path.join(PROJECT_ROOT, "saved_models", "u2net", "u2net.pth"))
    md += ["## 3. Conjuntos de grafos", "",
           "| pasta | grafos | falhas | gerado em | commit | torch | sha256 do manifesto | split |", "|---|---|---|---|---|---|---|---|"]
    manifestos = {}
    for pasta in pastas:
        nome = os.path.basename(os.path.dirname(pasta))
        caminho = os.path.join(pasta, "manifest.json")
        m = ler_json(caminho)
        manifestos[nome] = (m, sha256(caminho))
        n = len(glob.glob(os.path.join(pasta, "*.pt")))
        amb = m["ambiente"]
        ok_split = conferir(m["config"]["split_sha256"] == sha_split, f"{nome}: split do manifesto ≠ split.json")
        md.append(f"| `{nome}` | {n} | {linhas_csv(os.path.join(pasta, 'falhas.csv'))} | {amb['data'][:10]} | "
                  f"`{amb['commit'][:7]}`{' (sujo)' if amb.get('git_sujo') else ''} | {amb['torch']} | "
                  f"`{manifestos[nome][1][:16]}…` | {ok_split} |")
        conferir(not amb.get("git_sujo"), f"{nome}: gerado com a árvore do git suja")
    md += ["", "Os grafos do piloto têm 23.000 imagens (500 por cena); as pastas guardam treino, validação e teste juntos.", ""]

    erag = {k: v for k, v in manifestos.items() if v[0]["config"].get("grafo") == "erag"}
    md += ["## 4. Parâmetros finais do E-RAG, decisões e conferência", "",
           "Valor documentado (com a decisão que o fixou) contra o valor gravado no manifesto de cada pasta.", "",
           "| parâmetro | valor | " + " | ".join(erag) + " | decisão | regra | onde |",
           "|---|---|" + "---|" * len(erag) + "---|---|---|"]
    for param, (valor, data, regra, onde) in PARAMETROS.items():
        celulas = []
        for nome, (m, _) in erag.items():
            gravado = m["config"].get(param)
            celulas.append(conferir(gravado == valor, f"{nome}: {param} = {gravado!r}, documentado {valor!r}"))
        md.append(f"| `{param}` | {fmt(valor)} | " + " | ".join(celulas) + f" | {data} | {regra} | {onde} |")
    md += ["", "| configuração | detector | U²-Net | nó-objeto | conf | decisão do conf | sha256 do detector | sha256 do U²-Net |",
           "|---|---|---|---|---|---|---|---|"]
    for nome, (m, _) in erag.items():
        c = m["config"]
        esperado = POR_CONFIG.get(nome, {})
        for k, v in esperado.items():
            conferir(c.get(k) == v, f"{nome}: {k} = {c.get(k)!r}, esperado {v!r}")
        if c.get("detector") in sha_detector:
            conferir(c.get("detector_sha256") == sha_detector[c["detector"]], f"{nome}: detector ≠ saved_models/dior/best.pth")
        if c.get("u2net") == "cru":
            conferir(c.get("u2net_sha256") == sha_u2net, f"{nome}: U²-Net ≠ saved_models/u2net/u2net.pth")
        d = DECISAO_CONF.get(c.get("conf"), ("?", "?", "?"))
        md.append(f"| `{nome}` | {c.get('detector')} | {c.get('u2net')} | {c.get('no_objeto')} | {fmt(c.get('conf'))} | "
                  f"{d[0]}: {d[1]} | {('`' + c['detector_sha256'][:16] + '`') if c.get('detector_sha256') else 'pesos do torchvision'} | "
                  f"`{(c.get('u2net_sha256') or '—')[:16]}` |")
    md.append("")
    return manifestos


def secao_treinos(md, manifestos):
    caminho = os.path.join(PROJECT_ROOT, "resultados", "results.csv")
    md += ["## 5. Treinos e testes", ""]
    if not os.path.isfile(caminho):
        md += ["(sem `resultados/results.csv`: rode `python scripts/collect_results.py`)", ""]
        return
    import yaml
    configs = yaml.safe_load(open(os.path.join(PROJECT_ROOT, "configs.yaml"), encoding="utf-8"))
    configs = {("n" if k is False else "y" if k is True else str(k)): v for k, v in configs.items()}
    sha_split = sha256(os.path.join(PROJECT_ROOT, "data", "split.json"))
    with open(caminho, encoding="utf-8") as f:
        todas = list(csv.DictReader(f))
    linhas = [l for l in todas if not l["ajuste"]]
    repro = [l for l in todas if l["ajuste"] == "repro_gpu"]
    # Os estudos do piloto (GCN, λ = 0, 150 e 250 nós) usam as mesmas configurações a e i: cada variação é um grupo à
    # parte, e só os treinos com 50 nós são conferidos contra as pastas de data/processed/*/N_50.
    def variacao(l):
        return (int(l["target_nodes"] or TARGET_NODES), l["modelo"] or "brm", float(l["lambda_obj"] or 1))
    padrao = (TARGET_NODES, "brm", 1.0)
    original = [l for l in linhas if l["config_id"] == "a" and l["semente"] == "1" and l["subset"] == "500"
                and variacao(l) == padrao]
    grupos = {}
    for l in linhas:
        grupos.setdefault((l["subset"], l["config_id"], variacao(l)), []).append(l)
    md += ["| fase | config. | grafos de | sementes | treino / validação / teste | commit | manifesto | split |",
           "|---|---|---|---|---|---|---|---|"]
    for (subset, cfg, (nos, modelo, lam)), ls in sorted(grupos.items(), key=lambda kv: (kv[0][:2], kv[0][2] != padrao, kv[0][2])):
        fonte = configs.get(cfg, {}).get("graphs_from", cfg)
        pasta = "RAG" if configs.get(fonte, {}).get("grafo") == "rag" else fonte
        extras = ([f"{nos} nós"] if nos != TARGET_NODES else []) + (["GCN"] if modelo != "brm" else []) \
            + ([f"λ = {lam:g}"] if lam != 1.0 else [])
        fase = ("piloto" if subset == "500" else subset) + (f" ({', '.join(extras)})" if extras else "")
        ok_man = "—"
        if pasta in manifestos and nos == TARGET_NODES:
            ok_man = conferir(all(l["hash_manifesto"] == manifestos[pasta][1] for l in ls),
                              f"treino {cfg} ({fase}): hash do manifesto ≠ manifesto atual de {pasta}")
        ok_split = conferir(all(l["hash_split"] == sha_split for l in ls), f"treino {cfg} ({fase}): split ≠ split.json")
        commits = sorted({l["commit_git"][:7] for l in ls})
        l0 = ls[0]
        md.append(f"| {fase} | `{cfg}` | `{pasta}{'' if nos == TARGET_NODES else f'/N_{nos}'}` | "
                  f"{', '.join(sorted((l['semente'] for l in ls), key=int))} | {l0['n_treino']} / {l0['n_val']} / {l0['n_teste']} "
                  f"(+{l0['n_excluidas_inspecao'] or 0} vistas) | {', '.join(commits)} | {ok_man} | {ok_split} |")
    sys.path.insert(0, PROJECT_ROOT)
    from src import hparams as hp
    md += ["", "- **Manifesto \"—\":** os grafos com 150 e 250 nós (estudos do piloto) ficaram só no Kaggle, na saída do "
           "notebook 04. Cada conjunto existe numa única versão dele, e o treino conferiu a contagem (23.000) ao extrair.",
           "- **Hiperparâmetros** (congelados em 8/11 no commit `d588f8c`, sem mudança pelo ajuste na b): "
           + ", ".join(f"{k} {v}" for k, v in hp.como_dicionario().items()) + ".",
           "- **Treino:** Kaggle, GPU Tesla T4 (dois treinos ao mesmo tempo, um por GPU). Na GPU, a soma por vizinhança "
           "do PyG não é determinística"
           + (f": a semente 1 da configuração a, treinada duas vezes, deu {100 * float(original[0]['acc_teste']):.2f}% e "
              f"{100 * float(repro[0]['acc_teste']):.2f}% no teste (`repro_gpu`)." if repro and original else "."), ""]
    lock = os.path.join(PROJECT_ROOT, "data", "validacao", "treino_kaggle", "piloto", "requirements.lock.txt")
    if os.path.isfile(lock):
        chaves = ("torch", "torch-geometric", "torch-scatter", "numpy", "scikit-learn", "transformers", "scipy")
        versoes = [l.strip() for l in open(lock, encoding="utf-8") if l.split("==")[0].strip().lower() in chaves]
        md += [f"- **Ambiente do treino** (`{rel(lock)}`): " + ", ".join(versoes) + ".", ""]


def secao_inspecao(md):
    md += ["## 6. Inspeção visual (artefatos)", "",
           "Lotes 1 a 3 (94 imagens), regras escritas antes da contagem; resultado em `doc/Inspecao_resultado.md`.", "",
           "| arquivo | linhas | sha256 |", "|---|---|---|"]
    for caminho in sorted(glob.glob(os.path.join(PROJECT_ROOT, "data", "inspecao", "rodadas", "*.csv"))):
        md.append(f"| `{rel(caminho)}` | {linhas_csv(caminho)} | `{sha256(caminho)[:16]}…` |")
    md.append("")


def main():
    parser = argparse.ArgumentParser(description="Documento de procedência dos dados")
    parser.add_argument("--conferir", action="store_true", help="Só confere; não grava o documento")
    args = parser.parse_args()
    md = ["# Procedência dos dados", "",
          "Gerado por `python scripts/procedencia.py` a partir dos manifestos, dos arquivos e do `resultados/results.csv` "
          "(não editar à mão). Decisões e regras: `doc/Registro_de_decisoes.md`. Uma divergência entre o documentado e o "
          "gravado aparece como **DIVERGE** e faz o script sair com erro.", ""]
    meta = secao_dados(md)
    secao_modelos(md)
    manifestos = secao_grafos(md, meta)
    secao_treinos(md, manifestos)
    secao_inspecao(md)
    md += ["## 7. Conferência", ""]
    md += ([f"- {p}" for p in problemas] if problemas else ["Nenhuma divergência."]) + [""]
    if not args.conferir:
        with open(SAIDA, "w", encoding="utf-8") as f:
            f.write("\n".join(md))
        print(f"Gravado em {rel(SAIDA)}")
    if problemas:
        print("\n".join(["DIVERGÊNCIAS:"] + problemas))
        raise SystemExit(1)
    print("Conferência: nenhuma divergência.")


if __name__ == "__main__":
    main()
