"""
Dados do treino e do teste (Train_Test_Validation.md, itens 3.1 e 3.7; Model_Validation.md, item 3.1).

  resolver_config(config_id)   lê o configs.yaml e diz de onde vêm os grafos e como o CLIP entra
  carregar_conjuntos(...)      devolve os grafos de treino, validação e teste, já com y_obj

O que este módulo garante:
  - a divisão vem SEMPRE do split.json (nunca de glob + random_split), então é a mesma em
    todas as configurações e sementes (P2);
  - a pasta de grafos é conferida contra o manifest.json da geração e contra o split atual;
  - se faltar o grafo de qualquer imagem, a execução para: o conjunto de imagens tem de ser
    idêntico entre as configurações;
  - y_obj (60 tags) vem dos .csv de rótulos do MLRSNet (P1: antes era um vetor de zeros).

O vetor do CLIP não fica nos grafos: é montado por lote, a partir de `obj_class`, com a
tabela de src/utils/clip_table.py (ver forward_lote em src/utils/treino.py).
"""
import os
import sys
import yaml
import torch
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(os.path.join(PROJECT_ROOT, "src", "graph_builder"))
import dataset_parallel as dp
from src import hparams as hp
from src.utils import tabelas
from src.utils.manifest import sha256_arquivo
from src.utils.clip_table import carregar_tabela, embaralhar_obj_class, CLIP_DIM, CLASSES_DO_DETECTOR

MODOS_CLIP = ("cru", "finetunado", "aleatorio", "embaralhado", "zeros", "nenhum")


def resolver_config(config_id):
    """
    Configuração de TREINO: segue o `graphs_from` até a configuração que gerou os grafos.
    Devolve um dicionário com a fonte dos grafos, o modo do CLIP e as flags do modelo
    (tabela do item 3.3 do Model_Validation.md).
    """
    dp.exigir_arquivo(dp.CONFIGS_PATH, "Arquivo de configurações")
    with open(dp.CONFIGS_PATH, encoding="utf-8") as f:
        configs = yaml.safe_load(f)
    configs = {("n" if k is False else "y" if k is True else str(k)): v for k, v in configs.items()}
    if config_id not in configs:
        raise SystemExit(f"\n[ERRO] Especifique --config_id. Disponíveis em configs.yaml: {sorted(configs)}")

    proprio = configs[config_id]
    fonte_id = proprio.get("graphs_from", config_id)
    fonte = configs[fonte_id]
    if "grafo" not in fonte:
        raise SystemExit(f"\n[ERRO] '{config_id}' aponta para '{fonte_id}', que também não gera grafos.")

    clip = proprio.get("clip", "nenhum")
    if clip not in MODOS_CLIP:
        raise SystemExit(f"\n[ERRO] Configuração '{config_id}': clip={clip!r} (aceitos: {MODOS_CLIP}).")
    eh_erag = fonte["grafo"] == "erag"
    if not eh_erag and clip not in ("nenhum", "zeros"):
        raise SystemExit(f"\n[ERRO] Configuração '{config_id}': o RAG não tem nós-objeto, então clip só pode ser nenhum ou zeros.")
    # Configuração c: as classes dos nós-objeto de um E-RAG viram um vetor da imagem inteira (o "classificador").
    classes_de = proprio.get("classes_de")
    classes_fonte, n_classes_imagem = None, 0
    if classes_de is not None:
        classes_de = str(classes_de)
        if eh_erag:
            raise SystemExit(f"\n[ERRO] Configuração '{config_id}': classes_de só vale com os grafos do RAG (sem nó-objeto).")
        classes_fonte = resolver_config(classes_de)
        if classes_fonte["grafo"] != "erag" or classes_fonte["classes_de"]:
            raise SystemExit(f"\n[ERRO] Configuração '{config_id}': classes_de={classes_de!r} precisa ser um E-RAG.")
        n_classes_imagem = len(CLASSES_DO_DETECTOR[classes_fonte["detector"]])
    return {
        "config_id": config_id, "descricao": proprio.get("descricao", ""),
        "fonte": fonte_id, "grafo": fonte["grafo"],
        "detector": fonte.get("detector"), "u2net": fonte.get("u2net"), "no_objeto": fonte.get("no_objeto"),
        # Limiar do detector com que os grafos devem ter sido gerados (o manifesto é conferido contra ele).
        "conf": dp.conf_da_config(fonte) if eh_erag else None,
        "clip": clip,
        # a (RAG): sem CLIP e sem is_object. j (RAG + zeros): ramo do CLIP ligado, vetor zero.
        # E-RAG: is_object ligado, inclusive em h (estrutura sem semântica). O campo
        # `use_is_object` do configs.yaml, se existir, tem precedência.
        "use_clip": clip != "nenhum",
        "use_is_object": bool(proprio.get("use_is_object", eh_erag)),
        "classes_de": classes_de, "classes_fonte": classes_fonte, "n_classes_imagem": n_classes_imagem,
    }

def pasta_dos_grafos(cfg, target_nodes):
    """(pasta, prefixo dos arquivos). O RAG base é a pasta global, compartilhada por a e j."""
    if cfg["grafo"] == "rag":
        return os.path.join(dp.PROCESSED_DIR, dp.PASTA_RAG, f"N_{target_nodes}"), "RAG"
    return os.path.join(dp.PROCESSED_DIR, cfg["fonte"], f"N_{target_nodes}"), "ERAG"

def conferir_manifesto(pasta, cfg, target_nodes, caminho_split):
    """Aborta se a pasta de grafos não foi gerada com o que a configuração e o split atual pedem. Devolve o hash do manifesto."""
    caminho = os.path.join(pasta, "manifest.json")
    dp.exigir_arquivo(caminho, "Manifesto da pasta de grafos")
    gravado = dp._ler_json(caminho)["config"]
    esperado = {"grafo": cfg["grafo"], "target_nodes": target_nodes, "split_sha256": sha256_arquivo(caminho_split)}
    if cfg["grafo"] == "erag":
        esperado.update({"detector": cfg["detector"], "u2net": cfg["u2net"], "no_objeto": cfg["no_objeto"], "conf": cfg["conf"]})
    diferencas = [f"  {k}: na pasta={gravado.get(k)!r} | esperado={v!r}" for k, v in esperado.items() if gravado.get(k) != v]
    if diferencas:
        raise SystemExit(f"\n[ERRO] A pasta {pasta} não corresponde à configuração '{cfg['config_id']}':\n" + "\n".join(diferencas))
    return sha256_arquivo(caminho)

def _carregar_grafos(pasta, prefixo, imagens, hash_manifesto, hash_split, etiqueta):
    """Lê os .pt uma vez e guarda em data/cache/ (item 3.7.1). O cache só vale para o mesmo manifesto e o mesmo split."""
    os.makedirs(hp.CACHE_DIR, exist_ok=True)
    caminho_cache = os.path.join(hp.CACHE_DIR, f"{etiqueta}.pt")
    if os.path.isfile(caminho_cache):
        cache = torch.load(caminho_cache, weights_only=False)
        if cache["hash_manifesto"] == hash_manifesto and cache["hash_split"] == hash_split and cache["n"] == len(imagens):
            return cache["conjuntos"]

    faltando = [img for img, idx, sp in imagens if not os.path.exists(dp.caminho_grafo(pasta, prefixo, sp, idx, img))]
    if faltando:
        raise SystemExit(f"\n[ERRO] Faltam {len(faltando)} de {len(imagens)} grafos em {pasta}.\n"
                         f"Primeiras imagens: {[os.path.basename(f) for f in faltando[:3]]}. Gere ou regere antes de treinar.")
    conjuntos = {}
    for img, idx, sp in tqdm(imagens, desc=f"Carregando grafos de {os.path.relpath(pasta, dp.PROCESSED_DIR)}"):
        g = torch.load(dp.caminho_grafo(pasta, prefixo, sp, idx, img), map_location="cpu", weights_only=False)
        if g.edge_attr is None or g.edge_attr.shape != (g.edge_index.shape[1], 1):
            # [P8] Antes, um edge_attr ausente era trocado por 1 em silêncio.
            raise SystemExit(f"\n[ERRO] {g.name}: edge_attr ausente ou com forma errada. O gerador deve salvar [E, 1].")
        g.cena = os.path.basename(os.path.dirname(img))
        conjuntos.setdefault(sp, []).append(g)
    # Atômico: dois treinos da mesma configuração em paralelo (um por GPU, no Kaggle) montam o mesmo cache, e
    # nenhum pode ler o arquivo do outro pela metade. O temporário tem o pid, para os dois não se misturarem.
    temporario = f"{caminho_cache}.{os.getpid()}.tmp"
    torch.save({"hash_manifesto": hash_manifesto, "hash_split": hash_split, "n": len(imagens), "conjuntos": conjuntos}, temporario)
    os.replace(temporario, caminho_cache)
    return conjuntos

def carregar_conjuntos(cfg, subset, target_nodes):
    """
    Devolve (conjuntos, info). `conjuntos`: {"train" | "validation" | "test": lista de Data}.
    Cada Data tem x, edge_index, edge_attr, y, y_obj [1, 60], is_object, obj_class, name e cena.
    `info`: nomes das classes e das tags, hashes, pasta dos grafos e a tabela do CLIP.
    """
    imagens, caminho_split = dp.carregar_split(subset, checar_imagens=False)
    pasta, prefixo = pasta_dos_grafos(cfg, target_nodes)
    hash_manifesto = conferir_manifesto(pasta, cfg, target_nodes, caminho_split)
    hash_split = sha256_arquivo(caminho_split)
    etiqueta = f"{cfg['fonte']}_N{target_nodes}_" + (f"subset{subset}" if subset else "full")
    conjuntos = _carregar_grafos(pasta, prefixo, imagens, hash_manifesto, hash_split, etiqueta)

    # [Teste de aceite 1] Nenhuma imagem em mais de um conjunto.
    nomes = {sp: {g.name for g in grafos} for sp, grafos in conjuntos.items()}
    for a in nomes:
        for b in nomes:
            if a < b and nomes[a] & nomes[b]:
                raise SystemExit(f"\n[ERRO] {len(nomes[a] & nomes[b])} imagens aparecem em '{a}' e em '{b}'.")

    # [P1] y_obj real: multi-hot das tags do MLRSNet, na ordem alfabética das tags.
    classes = dp._ler_json(caminho_split)["classes"]
    tags_das_imagens = tabelas.tags_por_imagem(classes)
    tags = sorted({tag for lista in tags_das_imagens.values() for tag in lista})
    if len(tags) != hp.NUM_OBJECT_CLASSES:
        raise SystemExit(f"\n[ERRO] Os rótulos têm {len(tags)} tags distintas; esperado {hp.NUM_OBJECT_CLASSES}.")
    indice = {tag: i for i, tag in enumerate(tags)}
    for grafos in conjuntos.values():
        for g in grafos:
            g.y_obj = torch.zeros(1, len(tags))
            g.y_obj[0, [indice[tag] for tag in tags_das_imagens[g.name]]] = 1.0

    # Tabela do CLIP do modo da configuração (clip_table.py). No RAG não há nó-objeto: basta uma linha de zeros.
    tabela = carregar_tabela(cfg["clip"], cfg["detector"]) if cfg["detector"] else torch.zeros(1, CLIP_DIM)
    if cfg["clip"] == "embaralhado":
        # [2.11, controle l] O rótulo de cada nó-objeto é trocado por um sorteado entre todas as
        # detecções do TREINO. O is_object não muda: os nós-objeto continuam marcados.
        detectadas = torch.cat([g.obj_class[g.obj_class >= 0] for g in conjuntos["train"]])
        for grafos in conjuntos.values():
            for g in grafos:
                g.obj_class = embaralhar_obj_class(g.obj_class, g.name, detectadas)

    # Configuração c: o vetor das classes detectadas na imagem (1 em cada classe com pelo menos um nó-objeto no E-RAG
    # de origem, 0 nas demais e no fundo), sem dizer onde nem o formato. Os grafos de origem só servem para isto.
    hash_classes = None
    if cfg["classes_de"]:
        fonte = cfg["classes_fonte"]
        pasta_c, prefixo_c = pasta_dos_grafos(fonte, target_nodes)
        hash_classes = conferir_manifesto(pasta_c, fonte, target_nodes, caminho_split)
        etiqueta_c = f"{fonte['fonte']}_N{target_nodes}_" + (f"subset{subset}" if subset else "full")
        de_origem = _carregar_grafos(pasta_c, prefixo_c, imagens, hash_classes, hash_split, etiqueta_c)
        vetores = {}
        for grafos in de_origem.values():
            for g in grafos:
                v = torch.zeros(1, cfg["n_classes_imagem"])
                v[0, g.obj_class[g.obj_class >= 0].unique()] = 1.0
                vetores[g.name] = v
        del de_origem
        for grafos in conjuntos.values():
            for g in grafos:
                g.classes_imagem = vetores[g.name]

    info = {"classes": classes, "tags": tags, "hash_split": hash_split, "hash_manifesto": hash_manifesto,
            "hash_manifesto_classes": hash_classes,
            "data_dir": os.path.relpath(pasta, PROJECT_ROOT), "tabela_clip": tabela}
    return conjuntos, info
