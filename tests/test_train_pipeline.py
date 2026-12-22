"""
Testes de aceite do treino e do teste (doc/Train_Test_Validation.md, tabela "Testes de aceite"),
de ponta a ponta, sobre um conjunto sintético pequeno criado em uma pasta temporária:
4 classes de cena, 200 imagens, RAG e um E-RAG "b", rótulos de objeto, tabela do CLIP.

    python tests/test_train_pipeline.py        (alguns minutos em CPU)

Cobre: divisão (1), rótulos de objetos (2), queda simulada (3), idempotência (4), sem colisão (5),
métricas recalculadas (6), vazamento (7), CSV (9), e ainda a GCN, lambda = 0 e o analyze.py.
"""
import os
import sys
import csv
import json
import shutil
import tempfile

import numpy as np
import torch

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(RAIZ)
sys.path.append(os.path.join(RAIZ, "scripts"))
from src import hparams as hp
from src.utils import tabelas, clip_table, runs
from src.utils import graph_utils as gu
from src.utils.graph_dataset import dp
from src.utils.manifest import sha256_arquivo
import importlib.util
import pytest
pytest.importorskip("models.brm")
import train, collect_results, analyze
# `import test` pegaria o pacote `test` da biblioteca padrão do Python, não o scripts/test.py.
_spec = importlib.util.spec_from_file_location("ebrm_test", os.path.join(RAIZ, "scripts", "test.py"))
test = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(test)

CENAS = ["airplane", "forest", "harbor_port", "meadow"]
N = 16      # target_nodes do mundo sintético: grade 4x4 de superpixels


def criar_mundo(pasta):
    """Monta data/ sintético e aponta as constantes do projeto para ele."""
    rng = np.random.default_rng(0)
    dp.PROCESSED_DIR, dp.SPLIT_DIR = os.path.join(pasta, "processed"), pasta
    dp.DATA_DIR = os.path.join(pasta, "raw", "images")
    tabelas.LABELS_DIR = os.path.join(pasta, "labels")
    tabelas.TABELA_TIPOS, tabelas.TABELA_TAGS = os.path.join(pasta, "tabela_1_4.csv"), os.path.join(pasta, "tabela_1_5.csv")
    tabelas.TABELA_VISTAS = os.path.join(pasta, "imagens_vistas_no_teste.csv")
    clip_table.CLIP_TABLES_DIR = os.path.join(pasta, "clip_tables")
    hp.CACHE_DIR, hp.RESULTADOS_DIR = os.path.join(pasta, "cache"), os.path.join(pasta, "resultados")
    hp.RUNS_DIR = {"brm": os.path.join(pasta, "runs"), "gcn": os.path.join(pasta, "runs_gcn")}
    hp.EPOCHS, hp.BATCH_SIZE, hp.AVALIAR_TREINO_A_CADA, hp.PACIENCIA_PARADA = 8, 16, 4, 100

    # split.json: 30 / 10 / 10 imagens por classe
    split = {"classes": CENAS, "splits": {"train": {}, "validation": {}, "test": {}}}
    for cena in CENAS:
        nomes = [f"{cena}_{i}.jpg" for i in range(50)]
        split["splits"]["train"][cena], split["splits"]["validation"][cena], split["splits"]["test"][cena] = nomes[:30], nomes[30:40], nomes[40:]
    with open(os.path.join(pasta, "split.json"), "w") as f:
        json.dump(split, f)
    sha = sha256_arquivo(os.path.join(pasta, "split.json"))

    # Rótulos: 60 tags; cada imagem tem a tag "principal" da cena e mais uma ou duas.
    tags = [f"tag{i:02d}" for i in range(60)]
    os.makedirs(tabelas.LABELS_DIR)
    for c, cena in enumerate(CENAS):
        with open(os.path.join(tabelas.LABELS_DIR, f"{cena}.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "labels"])
            for i in range(50):
                writer.writerow([f"{cena}_{i}", str([tags[c], tags[4 + (c * 50 + i) % 56]])])
    with open(tabelas.TABELA_TIPOS, "w") as f:
        f.write("Scene Class,Our Category,Object scale\nairplane,objeto-central,medio\nharbor_port,objeto-central,grande\nforest,sem-objeto,\nmeadow,sem-objeto,\n")
    with open(tabelas.TABELA_TAGS, "w") as f:
        f.write("tag_MLRSNet,equivalente_COCO,equivalente_DIOR\ntag00,airplane,airplane\ntag02,boat,ship\ntag05,,\n")
    # Uma imagem de teste "vista na inspeção" (sai das métricas) e uma de treino (não muda nada).
    with open(tabelas.TABELA_VISTAS, "w") as f:
        f.write("classe,arquivo,motivo\nairplane,airplane_45.jpg,vista\nforest,forest_3.jpg,vista\n")

    # Grafos: imagem 64x64 cuja cor média depende da classe (problema fácil de aprender).
    superpixels = (np.indices((64, 64))[0] // 16 * 4 + np.indices((64, 64))[1] // 16 + 1).astype(np.int32)
    dir_rag, dir_b = os.path.join(dp.PROCESSED_DIR, "RAG", f"N_{N}"), os.path.join(dp.PROCESSED_DIR, "b", f"N_{N}")
    os.makedirs(dir_rag); os.makedirs(dir_b)
    for sp, por_cena in split["splits"].items():
        for c, cena in enumerate(CENAS):
            for nome in por_cena[cena]:
                img = np.clip(rng.normal(60 + 45 * c, 25, (64, 64, 3)), 0, 255).astype(np.uint8)
                caminho = os.path.join(dp.DATA_DIR, cena, nome)
                y = torch.tensor([c])
                torch.save(gu.grafo_do_mapa(img, superpixels, y, nome[:-4]), dp.caminho_grafo(dir_rag, "RAG", sp, c, caminho))
                # E-RAG: as cenas "objeto-central" ganham um nó-objeto (classe 5 = airplane, 9 = boat no COCO).
                objetos = []
                if cena in ("airplane", "harbor_port"):
                    mascara = np.zeros((64, 64), dtype=bool); mascara[20:44, 18:46] = True
                    objetos = [{"mascara": mascara, "classe": 5 if cena == "airplane" else 9, "score": 0.9}]
                rotulos, obj_class, _ = gu.montar_mapa_erag(img, superpixels, objetos)
                torch.save(gu.grafo_do_mapa(img, rotulos, y, nome[:-4], obj_class=obj_class), dp.caminho_grafo(dir_b, "ERAG", sp, c, caminho))
    # estatisticas.csv como o da geração (só as colunas de tempo), para a tabela de custo do analyze.py.
    with open(os.path.join(dir_rag, "estatisticas.csv"), "w") as f:
        f.write("imagem,t_leitura,t_montagem,t_salvamento\n" + "x,0.01,0.50,0.01\n" * 10)
    with open(os.path.join(dir_b, "estatisticas.csv"), "w") as f:
        f.write("imagem,t_leitura,t_detector,t_u2net,t_montagem,t_salvamento\n" + "x,0.01,0.06,0.10,0.02,0.01\n" * 10)
    with open(os.path.join(dir_rag, "manifest.json"), "w") as f:
        json.dump({"config": {"grafo": "rag", "target_nodes": N, "split_sha256": sha}}, f)
    with open(os.path.join(dir_b, "manifest.json"), "w") as f:
        json.dump({"config": {"grafo": "erag", "target_nodes": N, "split_sha256": sha, "detector": "coco", "u2net": "cru", "no_objeto": "mascara", "conf": 0.15}}, f)

    # Tabela do CLIP (COCO, cru): vetores aleatórios de norma 1.
    os.makedirs(clip_table.CLIP_TABLES_DIR)
    tabela = torch.randn(len(gu.COCO_CLASSES), 512, generator=torch.Generator().manual_seed(0))
    torch.save({"tabela": tabela / tabela.norm(dim=1, keepdim=True), "classes": list(gu.COCO_CLASSES)}, clip_table.caminho_tabela("coco", "cru"))

def rodar(script, *args):
    return script.main(["--subset", "0", "--target_nodes", str(N), *args])

def pasta(config, seed=1, lam=1.0, modelo="brm", ajuste=None):
    return runs.pasta_da_execucao(modelo, 0, N, config, lam, seed, ajuste)

def metricas(config, **kw):
    with open(os.path.join(pasta(config, **kw), "test", "metrics.json")) as f:
        return json.load(f)

def preds(config, **kw):
    with open(os.path.join(pasta(config, **kw), "test", "preds.csv")) as f:
        return list(csv.DictReader(f))

def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    raiz = tempfile.mkdtemp(prefix="ebrm_teste_")
    try:
        criar_mundo(raiz)

        # --- Treino e teste de a, b, j, com duas sementes em a e b ---
        for config, seed in (("a", 1), ("a", 16), ("b", 1), ("b", 16), ("j", 1)):
            rodar(train, "--config_id", config, "--seed", str(seed)); rodar(test, "--config_id", config, "--seed", str(seed))
        for arquivo in ("metrics.json", "per_class.csv", "per_object.csv", "preds.csv", "confusion.npy", "DONE"):
            assert os.path.isfile(os.path.join(pasta("b"), "test", arquivo)), arquivo
        for arquivo in ("best.pth", "train_log.csv", "args.json", "configs.yaml", "hparams.py", "DONE"):
            assert os.path.isfile(os.path.join(pasta("b"), "train", arquivo)), arquivo
        ma, mb = metricas("a"), metricas("b")
        assert ma["acc_teste"] > 0.8 and mb["acc_teste"] > 0.8, (ma["acc_teste"], mb["acc_teste"])    # o problema é fácil
        assert mb["n_params"] > ma["n_params"]                                                       # ramo do CLIP e is_object
        assert ma["acc_com_nos_objeto"] == "" and mb["acc_com_nos_objeto"] != ""                     # o RAG não tem nó-objeto
        assert mb["acc_objeto_central"] != "" and mb["acc_coberta"] != "" and mb["obj_mAP"] > 0
        print("ok  treino e teste de a, b e j")

        # --- (1) Divisão: mesmas imagens de teste em todas as configurações, sem repetição ---
        nomes_a, nomes_b = [p["imagem"] for p in preds("a")], [p["imagem"] for p in preds("b")]
        assert nomes_a == nomes_b and len(set(nomes_a)) == len(nomes_a) == 39
        print("ok  (1) mesma divisão em todas as configurações")

        # --- Imagem de teste vista na inspeção: fora das métricas e do preds.csv, com a acurácia com ela registrada ---
        assert "airplane_45" not in nomes_b and mb["n_teste"] == 39 and mb["n_excluidas_inspecao"] == 1
        assert isinstance(mb["acc_teste_com_excluidas"], float) and abs(mb["acc_teste_com_excluidas"] - mb["acc_teste"]) <= 1 / 40
        print("ok  imagens de teste vistas na inspeção ficam fora das métricas")

        # --- (6) Métricas recalculadas a partir do preds.csv ---
        from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
        verdadeira, predita = [p["classe_verdadeira"] for p in preds("b")], [p["classe_predita"] for p in preds("b")]
        assert abs(np.mean([v == p for v, p in zip(verdadeira, predita)]) - mb["acc_teste"]) < 1e-9
        assert abs(balanced_accuracy_score(verdadeira, predita) - mb["acc_balanceada"]) < 1e-9
        assert abs(cohen_kappa_score(verdadeira, predita) - mb["kappa"]) < 1e-9
        confusao = np.load(os.path.join(pasta("b"), "test", "confusion.npy"))
        assert confusao.sum(axis=1).tolist() == [9, 10, 10, 10]           # airplane_45 fica fora
        print("ok  (6) métricas batem com o preds.csv")

        # --- (4) Idempotência: rodar de novo não treina nem testa ---
        antes = os.path.getmtime(os.path.join(pasta("a"), "train", "best.pth"))
        rodar(train, "--config_id", "a", "--seed", "1"); rodar(test, "--config_id", "a", "--seed", "1")
        assert os.path.getmtime(os.path.join(pasta("a"), "train", "best.pth")) == antes
        print("ok  (4) idempotência")

        # --- (5) Sem colisão: pastas distintas; o teste recusa grafos diferentes dos do treino ---
        assert pasta("a") != pasta("b") != pasta("j")
        manifesto = os.path.join(dp.PROCESSED_DIR, "b", f"N_{N}", "manifest.json")
        original = open(manifesto).read()
        with open(manifesto, "w") as f:
            json.dump({**json.loads(original), "alterado": True}, f)
        try:
            rodar(test, "--config_id", "b", "--seed", "1", "--overwrite")
            raise AssertionError("o teste deveria ter recusado o manifesto alterado")
        except SystemExit as e:
            assert "hash_manifesto" in str(e)
        open(manifesto, "w").write(original)
        assert os.path.isfile(os.path.join(pasta("b"), "test", "DONE"))          # o teste concluído continuou intacto
        print("ok  (5) sem colisão, e o teste recusa outro manifesto")

        # --- (3) Queda simulada: sobra de pasta temporária e trava de um processo morto ---
        destino = pasta("a", seed=20)
        os.makedirs(os.path.join(destino, "train.tmp-999999")); os.makedirs(os.path.join(destino, "train.lock"))
        open(os.path.join(destino, "train.lock", "dono"), "w").write(f"{__import__('socket').gethostname()}:999999")
        rodar(train, "--config_id", "a", "--seed", "20")
        assert os.path.isfile(os.path.join(destino, "train", "DONE")) and not any(".tmp-" in d or d.endswith(".lock") for d in os.listdir(destino))
        # Falha no meio do treino: nada de train/, e o que havia vai para failed/.
        original_prever, train.prever = train.prever, lambda *a, **k: (_ for _ in ()).throw(RuntimeError("queda simulada"))
        try:
            rodar(train, "--config_id", "b", "--seed", "20")
            raise AssertionError("deveria ter falhado")
        except RuntimeError:
            pass
        train.prever = original_prever
        destino = pasta("b", seed=20)
        assert not os.path.exists(os.path.join(destino, "train")) and os.listdir(os.path.join(destino, "failed"))
        assert os.path.isfile(os.path.join(hp.RUNS_DIR["brm"], "falhas.csv"))
        print("ok  (3) queda: o job recomeça do zero e a falha fica registrada")

        # --- lambda = 0 (só cena) e a GCN ---
        rodar(train, "--config_id", "a", "--seed", "1", "--lambda_obj", "0"); rodar(test, "--config_id", "a", "--seed", "1", "--lambda_obj", "0")
        assert metricas("a", lam=0.0)["obj_mAP"] == "" and pasta("a", lam=0.0) != pasta("a")
        rodar(train, "--config_id", "b", "--seed", "1", "--modelo", "gcn"); rodar(test, "--config_id", "b", "--seed", "1", "--modelo", "gcn")
        assert metricas("b", modelo="gcn")["acc_teste"] > 0.6
        print("ok  lambda = 0 (métricas de objeto vazias) e GCN")

        # --- (7) Vazamento: com os rótulos de treino embaralhados, a acurácia cai para o acaso ---
        extras = ["--ajuste", "vazamento", "--embaralhar_rotulos"]
        rodar(train, "--config_id", "a", "--seed", "1", *extras); rodar(test, "--config_id", "a", "--seed", "1", "--ajuste", "vazamento")
        assert metricas("a", ajuste="vazamento")["acc_teste"] < 0.55, metricas("a", ajuste="vazamento")["acc_teste"]
        print("ok  (7) rótulos embaralhados levam ao acaso (sem vazamento)")

        # --- (9) CSV: só entram execuções com DONE; nenhuma coluna faltando ---
        collect_results.main()
        with open(os.path.join(hp.RESULTADOS_DIR, "results.csv")) as f:
            linhas = list(csv.DictReader(f))
        assert len(linhas) == 8, len(linhas)             # a x2, b x2, j, a com lambda 0, GCN, ajuste; a seed 20 não foi testada
        assert set(linhas[0]) == set(collect_results.COLUNAS)
        assert [l for l in linhas if l["lambda_obj"] == "0.0"][0]["obj_mAP"] == ""
        assert len(os.listdir(os.path.join(hp.RESULTADOS_DIR, "preds"))) == 8
        print("ok  (9) results.csv com as execuções concluídas")

        # --- analyze.py: tabela por configuração e comparação pareada b - a ---
        analyze.main(["--target_nodes", str(N), "--comparacoes", "b:a", "j:a"])
        saida = os.path.join(hp.RESULTADOS_DIR, f"analise_brm_full_N{N}_lam1")
        with open(os.path.join(saida, "comparacoes.csv")) as f:
            comparacoes = list(csv.DictReader(f))
        fatias = {c["fatia"] for c in comparacoes if c["comparacao"] == "b - a"}
        assert {"todas", "tipo: objeto-central", "tipo: sem-objeto", "com nó-objeto", "sem nó-objeto", "coberta", "não coberta"} <= fatias, fatias
        geral = [c for c in comparacoes if c["comparacao"] == "b - a" and c["fatia"] == "todas"][0]
        assert float(geral["ic95_inf"]) <= float(geral["diferenca"]) <= float(geral["ic95_sup"]) and geral["sementes"] == "1 16"
        with open(os.path.join(saida, "custo.csv")) as f:
            custo = {c["config_id"]: c for c in csv.DictReader(f)}
        assert abs(float(custo["a"]["geracao_s_por_imagem"]) - 0.52) < 1e-6 and abs(float(custo["b"]["geracao_s_por_imagem"]) - 0.72) < 1e-6
        assert float(custo["b"]["geracao_u2net_s"]) == 0.1 and float(custo["b"]["inferencia_ms_por_imagem"]) > 0 and custo["j"]["grafos_de"] == "a"
        for arquivo in ("resumo.csv", "resumo.tex", "por_classe.csv"):
            assert os.path.isfile(os.path.join(saida, arquivo)), arquivo
        # --exploratorias (a c nos finais): calculadas depois das de --comparacoes, com os mesmos números, e fora do Holm.
        analyze.main(["--target_nodes", str(N), "--comparacoes", "b:a", "--exploratorias", "j:a"])
        with open(os.path.join(saida, "comparacoes.csv")) as f:
            explor = list(csv.DictReader(f))
        chave = lambda c: (c["comparacao"], c["fatia"], c["diferenca"], c["ic95_inf"], c["ic95_sup"], c["p_bootstrap"])
        assert [chave(c) for c in explor] == [chave(c) for c in comparacoes]
        assert {c["papel"] for c in explor if c["comparacao"] == "j - a"} == {"exploratoria"}
        assert all(c["p_holm"] == "" for c in explor if c["comparacao"] == "j - a")
        geral_b = [c for c in explor if c["comparacao"] == "b - a" and c["fatia"] == "todas"][0]
        assert float(geral_b["p_holm"]) == float(geral_b["p_bootstrap"])     # Holm com uma só comparação
        print("ok  analyze.py")

        # --- Configuração c (classificador, 15/11/2026): o RAG mais o vetor das classes de um E-RAG, sem nó-objeto.
        # No mundo sintético, "cb" tira as classes da b (COCO: 5 = airplane, 9 = boat). ---
        caminho_configs = os.path.join(raiz, "configs.yaml")
        with open(caminho_configs, "w", encoding="utf-8") as f:
            f.write(open(dp.CONFIGS_PATH, encoding="utf-8").read()
                    + "\ncb:\n  descricao: teste da c\n  graphs_from: a\n  clip: nenhum\n  classes_de: b\n")
        configs_originais, dp.CONFIGS_PATH = dp.CONFIGS_PATH, caminho_configs
        try:
            from src.utils.graph_dataset import resolver_config, carregar_conjuntos
            from src.utils.treino import criar_modelo, set_seed
            cfg = resolver_config("cb")
            n_classes = len(clip_table.CLASSES_DO_DETECTOR["coco"])
            assert cfg["n_classes_imagem"] == n_classes and not cfg["use_clip"] and not cfg["use_is_object"]
            conjuntos, info = carregar_conjuntos(cfg, 0, N)
            por_nome = {g.name: g for grafos in conjuntos.values() for g in grafos}
            assert por_nome["airplane_0"].classes_imagem[0].nonzero().flatten().tolist() == [5]
            assert por_nome["harbor_port_0"].classes_imagem[0].nonzero().flatten().tolist() == [9]
            assert por_nome["forest_0"].classes_imagem.sum() == 0 and info["hash_manifesto_classes"]
            assert int(por_nome["airplane_0"].is_object.sum()) == 0              # o grafo é o RAG: nenhum nó-objeto
            # Com a mesma semente, as camadas comuns começam iguais às do a; o único módulo a mais é o das classes.
            set_seed(1); modelo_a = criar_modelo("brm", resolver_config("a"), len(CENAS))
            set_seed(1); modelo_c = criar_modelo("brm", cfg, len(CENAS))
            sa, sc = modelo_a.state_dict(), modelo_c.state_dict()
            assert set(sc) - set(sa) == {"classes_imagem.weight"} and all(torch.equal(sa[k], sc[k]) for k in sa)
            try:
                criar_modelo("gcn", cfg, len(CENAS))
                raise AssertionError("a GCN deveria recusar a c")
            except SystemExit:
                pass
            rodar(train, "--config_id", "cb", "--seed", "1"); rodar(test, "--config_id", "cb", "--seed", "1")
            mc = metricas("cb")
            assert mc["n_params"] == ma["n_params"] + n_classes * 2 * hp.EMBEDDING_SIZE and mc["acc_com_nos_objeto"] == ""
            assert mc["acc_teste"] > 0.8, mc["acc_teste"]
            # O analyze.py tira as fatias com e sem nó-objeto (e a cobertura) da b, de onde vêm as classes.
            collect_results.main()
            analyze.main(["--target_nodes", str(N), "--comparacoes", "cb:a", "b:cb"])
            with open(os.path.join(saida, "comparacoes.csv")) as f:
                comparacoes = list(csv.DictReader(f))
            fatias_c = {c["fatia"]: int(c["n_imagens"]) for c in comparacoes if c["comparacao"] == "cb - a"}
            fatias_b = {c["fatia"]: int(c["n_imagens"]) for c in comparacoes if c["comparacao"] == "b - cb"}
            assert fatias_c["com nó-objeto"] == fatias_b["com nó-objeto"] > 0 and "coberta" in fatias_c, fatias_c
        finally:
            dp.CONFIGS_PATH = configs_originais
        print("ok  configuração c (classificador): vetor das classes, mesmo início do a, treino, teste e fatias")
        print("\nTodos os testes do treino e do teste passaram")
    finally:
        shutil.rmtree(raiz, ignore_errors=True)

if __name__ == "__main__":
    main()
