"""
Funções comuns aos notebooks do Kaggle (doc/Kaggle.md).

Uma sessão do Kaggle dura no máximo 12 h, e uma versão que estoura esse limite perde a saída.
Por isso cada etapa roda com um prazo (`Prazo`) e é encerrada a tempo de salvar o que já foi
feito. Os scripts do projeto são retomáveis: rodar a versão seguinte continua de onde parou.
"""
import fnmatch
import os
import signal
import subprocess
import tarfile
import time

SAIDA = os.environ.get("EBRM_SAIDA", "/kaggle/working")   # a variável só serve para testar fora do Kaggle
# Python 3.11 do ambiente isolado criado pelo kaggle/setup.sh. Todos os scripts do projeto rodam
# com ele; o Python do próprio notebook só clona o repositório.
PY = os.environ.get("EBRM_PY", "/tmp/venv-ebrm/bin/python")
LOGS = os.path.join(SAIDA, "logs")


class Prazo:
    """
    Relógio da sessão, contado de `inicio` (o time.time() da primeira célula do notebook, para
    incluir a instalação). `reserva_h` fica livre no fim para conferir e empacotar a saída.
    """

    def __init__(self, horas, reserva_h=0.75, inicio=None):
        self.fim = (inicio or time.time()) + (horas - reserva_h) * 3600

    def restante_s(self):
        return max(0.0, self.fim - time.time())

    def __str__(self):
        return f"{self.restante_s() / 3600:.1f} h restantes"


def rodar(cmd, nome_log, prazo=None, minimo_s=600, env_extra=None):
    """
    Roda `cmd` (lista) com a saída em logs/<nome_log>.log. Devolve o código de saída,
    "prazo" se foi encerrado pelo prazo, ou "pulado" se não havia tempo para começar.

    O comando vai para um grupo de processos próprio: no prazo, o grupo inteiro é encerrado,
    inclusive os workers do Pool, que sobreviveriam ao processo principal. `env_extra` acrescenta
    variáveis de ambiente (por exemplo, CUDA_VISIBLE_DEVICES para escolher a GPU).
    """
    os.makedirs(LOGS, exist_ok=True)
    caminho_log = os.path.join(LOGS, f"{nome_log}.log")
    limite = None if prazo is None else prazo.restante_s()
    if limite is not None and limite < minimo_s:
        print(f"[pulado] {nome_log}: sem tempo nesta sessão ({prazo})")
        return "pulado"
    print(f"[rodando] {' '.join(cmd)}  ->  logs/{nome_log}.log" + (f"  ({prazo})" if prazo else ""))
    inicio = time.time()
    with open(caminho_log, "a", encoding="utf-8") as log:
        processo = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1", **(env_extra or {})})
        try:
            codigo = processo.wait(timeout=limite)
        except subprocess.TimeoutExpired:
            os.killpg(processo.pid, signal.SIGTERM)
            try:
                processo.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(processo.pid, signal.SIGKILL)
                processo.wait()
            codigo = "prazo"
    print(f"[{codigo}] {nome_log} em {(time.time() - inicio) / 60:.1f} min")
    mostrar_fim_do_log(caminho_log)
    return codigo


def procurar_no_input(sufixo, raiz="/kaggle/input", profundidade=6):
    """
    Arquivos em /kaggle/input cujo caminho termina em `sufixo`, que aceita curingas
    (ex.: "dior/checkpoint.pth", "grafos_*.tar").
    O Kaggle monta datasets em /kaggle/input/datasets/<dono>/<nome>/ e saídas de notebooks em
    outro nível, que pode mudar; por isso a busca desce até `profundidade` níveis. As pastas de
    imagens (centenas de milhares de arquivos) ficam de fora.
    """
    pular = {"images", "labels", "JPEGImages-trainval", "JPEGImages-test", "Annotations", "masks"}
    achados = []
    for pasta, subpastas, arquivos in os.walk(raiz, followlinks=True):
        if pasta[len(raiz):].count(os.sep) >= profundidade:
            subpastas[:] = []
            continue
        subpastas[:] = [s for s in subpastas if s not in pular]
        achados += [os.path.join(pasta, a) for a in arquivos if fnmatch.fnmatch(os.path.join(pasta, a), "*/" + sufixo)]
    return sorted(achados)


def mostrar_fim_do_log(caminho_log, linhas=15):
    """Últimas linhas do log, sem as barras de progresso (tqdm reescreve a linha com \\r)."""
    with open(caminho_log, encoding="utf-8", errors="replace") as f:
        texto = f.read().replace("\r", "\n")
    uteis = [l for l in texto.splitlines() if l.strip() and "it/s]" not in l and "s/it]" not in l]
    print("\n".join("    " + l for l in uteis[-linhas:]))


def empacotar(pasta, destino):
    """Um .tar por pasta de grafos: o Kaggle lida mal com dezenas de milhares de arquivos soltos."""
    with tarfile.open(destino, "w") as tar:
        tar.add(pasta, arcname=os.path.basename(os.path.dirname(pasta)) + "/" + os.path.basename(pasta))
    print(f"{destino}: {os.path.getsize(destino) / 2**20:.0f} MB")


# ==========================================
# TREINO NO KAGGLE (notebook 03)
# ==========================================
# Ajuste dos hiperparâmetros na configuração b, semente 1, um fator por vez a partir do src/hparams.py
# (Proximos_passos.md, passo 8, aprovado em 7/11/2026). Etiqueta -> lista de CHAVE=valor do --hp.
AJUSTE = [("base", []), ("drop02", ["DROPOUT=0.2"]), ("drop04", ["DROPOUT=0.4"]), ("wd1e4", ["WEIGHT_DECAY=0.0001"]),
          ("ffnres", ["FFN_RESIDUAL=True"]), ("lr5e4", ["LR=0.0005"])]
LIMIAR_AJUSTE = 0.005   # uma mudança entra se melhorar a acc_val_melhor em pelo menos 0,5 ponto sobre a base
SEMENTES_PILOTO = (1, 16, 58)
CONFIGS_PILOTO = ("a", "b", "e", "h", "i")   # 3 sementes; j só com a semente 1 (checagem: dentro da variação entre as sementes de a)
MIN_TREINO_S, MIN_TESTE_S = 1200, 120        # tempo mínimo da sessão para começar cada comando
# Testes finais (Proximos_passos.md passo 9, 10/11/2026): a, i, g e e no dataset completo, nessa ordem de prioridade
# (a e por último: se a sessão acabar, é ela que fica para a versão seguinte). Um treino no completo leva ~1 h na T4.
CONFIGS_FINAIS = ("a", "i", "g", "e")
MIN_TREINO_FINAL_S, MIN_TESTE_FINAL_S = 7200, 600


def _args(py, script, cfg, seed, ajuste=None, hps=(), subset=500, target_nodes=50, modelo="brm", lambda_obj=None):
    cmd = [py, f"scripts/{script}", "--config_id", cfg, "--seed", str(seed), "--subset", str(subset),
           "--target_nodes", str(target_nodes)]
    if modelo != "brm":
        cmd += ["--modelo", modelo]
    if lambda_obj is not None:
        cmd += ["--lambda_obj", str(lambda_obj)]
    if ajuste:
        cmd += ["--ajuste", ajuste]
    if hps:
        cmd += ["--hp", *hps]
    return cmd


# Estudos do piloto que o plano previa depois de P1 e P2 (Train_Test_Validation.md, P3 e P5), decididos pelo usuário em
# 11/11/2026 para rodar antes da geração completa da i e da e, num notebook à parte (kaggle/04_estudos_piloto.ipynb):
# a GCN e λ = 0 em a e i com 50 nós (reaproveitam os grafos do piloto) e a varredura de target_nodes (150 e 250) em a e i.
ESTUDOS_PILOTO = ("gcn", "lambda0", "varredura")
# Teste do classificador (15/11/2026, exploratório, depois dos finais de a, i e g): a configuração c no piloto, com as
# 3 sementes, 50 nós, BRM e λ = 1. Roda com CONFIGS = ["c"] (lê os grafos do RAG e, para as classes, os da i).
NOS_VARREDURA = (150, 250)


def jobs_estudos(py=PY, estudos=ESTUDOS_PILOTO, configs=("a", "i"), sementes=None, nos=NOS_VARREDURA):
    """
    Jobs dos estudos do piloto, nesta ordem (os baratos primeiro): GCN, λ = 0 e a varredura. Cada job treina e testa uma
    configuração com uma semente. Com mais nós o treino fica mais lento (cerca de proporcional ao número de nós), então
    o tempo mínimo para começar um treino cresce junto.
    """
    escolhidas = tuple(sementes) if sementes else SEMENTES_PILOTO
    variantes = {"gcn": [{"modelo": "gcn"}], "lambda0": [{"lambda_obj": 0}],
                 "varredura": [{"target_nodes": n} for n in nos], "classificador": [{}]}
    jobs = []
    for estudo in estudos:
        for v in variantes[estudo]:
            n = v.get("target_nodes", 50)
            for cfg in configs:
                for seed in escolhidas:
                    jobs.append({"nome": f"{estudo}_{cfg}_N{n}_seed{seed}",
                                 "cmds": [(_args(py, "train.py", cfg, seed, **v), MIN_TREINO_S * n // 50),
                                          (_args(py, "test.py", cfg, seed, **v), MIN_TESTE_S)]})
    return jobs


def jobs_do_modo(modo, py=PY, combinacao=(), sementes=None, configs=None):
    if modo == "final":
        # Dataset completo (--subset 0), as 3 sementes do piloto; `configs` e `sementes` restringem, para dividir em versões.
        escolhidas = tuple(sementes) if sementes else SEMENTES_PILOTO
        return [{"nome": f"final_{cfg}_seed{seed}",
                 "cmds": [(_args(py, "train.py", cfg, seed, subset=0), MIN_TREINO_FINAL_S),
                          (_args(py, "test.py", cfg, seed, subset=0), MIN_TESTE_FINAL_S)]}
                for cfg in (tuple(configs) if configs else CONFIGS_FINAIS) for seed in escolhidas]
    """
    A lista de jobs de cada modo do notebook 03. Um job é {"nome", "cmds": [(cmd, mínimo de tempo em s)]}.
      teste:      a, j, b, e, h, i com 2 épocas e o teste (confere o ambiente e mede o tempo por época na GPU)
      ajuste:     os 6 treinos do AJUSTE na b, semente 1, só validação
      combinacao: um treino na b com as mudanças de `combinacao` juntas
      clip:       fine-tuning do CLIP (só a torre de texto; scripts/finetune_clip.py, padrões do script) e a tabela do
                  DIOR com o CLIP finetunado. Não depende dos grafos nem do piloto
      piloto:     a, b, e, h, i com as 3 sementes, j com a semente 1, treino e teste, com os hiperparâmetros
                  congelados no src/hparams.py; no fim, a semente 1 de a outra vez (repro_gpu), para medir quanto
                  dois treinos iguais diferem na GPU. `sementes` (ex.: [1]) restringe a uma parte delas, para dividir
                  o piloto em versões curtas; j e repro_gpu vão junto com a semente 1.
                  `configs` (ex.: ["i3", "g"]) troca a lista: só essas configurações, com as sementes escolhidas, sem
                  j nem repro_gpu (as execuções depois do piloto: o teste da certeza das caixas e a g)
    """
    jobs = []
    if modo == "teste":
        for cfg in ("a", "j", "b", "e", "h", "i"):
            jobs.append({"nome": f"teste_{cfg}", "cmds": [(_args(py, "train.py", cfg, 1, "teste", ["EPOCHS=2"]), 0),
                                                          (_args(py, "test.py", cfg, 1, "teste"), 0)]})
    elif modo == "ajuste":
        for etiqueta, hps in AJUSTE:
            jobs.append({"nome": f"ajuste_{etiqueta}", "cmds": [(_args(py, "train.py", "b", 1, etiqueta, hps), MIN_TREINO_S)]})
    elif modo == "combinacao":
        if not combinacao:
            raise ValueError("COMBINACAO vazia: o resumo do ajuste diz se ela é necessária")
        jobs.append({"nome": "ajuste_combinacao", "cmds": [(_args(py, "train.py", "b", 1, "combinacao", list(combinacao)), MIN_TREINO_S)]})
    elif modo == "clip":
        jobs.append({"nome": "clip_finetuning", "cmds": [([py, "scripts/finetune_clip.py"], MIN_TREINO_S),
                                                         ([py, "scripts/build_clip_table.py", "--detector", "dior", "--clip", "finetunado"], 0)]})
    elif modo == "piloto":
        escolhidas = tuple(sementes) if sementes else SEMENTES_PILOTO
        desconhecidas = [x for x in escolhidas if x not in SEMENTES_PILOTO]
        if desconhecidas:
            raise ValueError(f"Sementes fora do piloto: {desconhecidas} (as do piloto são {SEMENTES_PILOTO})")
        lista = tuple(configs) if configs else None
        for seed in escolhidas:
            for cfg in lista or (CONFIGS_PILOTO + (("j",) if seed == 1 else ())):
                jobs.append({"nome": f"{cfg}_seed{seed}", "cmds": [(_args(py, "train.py", cfg, seed), MIN_TREINO_S),
                                                                  (_args(py, "test.py", cfg, seed), MIN_TESTE_S)]})
        if 1 in escolhidas and not lista:
            jobs.append({"nome": "a_seed1_repro_gpu", "cmds": [(_args(py, "train.py", "a", 1, "repro_gpu"), MIN_TREINO_S),
                                                               (_args(py, "test.py", "a", 1, "repro_gpu"), MIN_TESTE_S)]})
    else:
        raise ValueError(f"MODO desconhecido: {modo}")
    return jobs


def rodar_fila(jobs, prazo, n_gpus):
    """
    Roda os jobs em max(1, n_gpus) filas paralelas, uma por GPU (CUDA_VISIBLE_DEVICES), na ordem da lista. Os
    comandos de um job rodam em sequência e param no primeiro que não terminar com 0. Devolve
    {nome: [código de cada comando]}; um comando sem tempo para começar fica "pulado".
    """
    import queue
    import threading
    fila = queue.Queue()
    for job in jobs:
        fila.put(job)
    resultado = {}

    def trabalhador(gpu):
        # 2 threads por processo: o Kaggle tem 4 CPUs para os dois treinos.
        env = {"CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu), "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        while True:
            try:
                job = fila.get_nowait()
            except queue.Empty:
                return
            codigos = []
            for i, (cmd, minimo) in enumerate(job["cmds"]):
                codigo = rodar(cmd, f"{job['nome']}_{i}", prazo, minimo_s=minimo, env_extra=env)
                codigos.append(codigo)
                if codigo != 0:
                    break
            resultado[job["nome"]] = codigos

    filas = [threading.Thread(target=trabalhador, args=(g,)) for g in (range(n_gpus) if n_gpus else [None])]
    for t in filas:
        t.start()
    for t in filas:
        t.join()
    return resultado


def limpar_runs_incompletos(raiz):
    """Antes de empacotar: tira travas e pastas temporárias de jobs encerrados pelo prazo. Na sessão seguinte
    (outra máquina) a trava pareceria de um job em andamento; sem ela, o job recomeça do zero."""
    import shutil
    removidos = 0
    for pasta, subpastas, _ in os.walk(raiz):
        for s in list(subpastas):
            if s.endswith(".lock") or ".tmp-" in s:
                shutil.rmtree(os.path.join(pasta, s))
                subpastas.remove(s)
                removidos += 1
    return removidos


def resumo_ajuste(raiz="runs"):
    """
    Tabela do ajuste (acc_val_melhor de cada etiqueta do AJUSTE) e a regra do passo 8 aplicada: entram as
    mudanças com pelo menos LIMIAR_AJUSTE sobre a base; do dropout, a melhor das duas. Devolve (linhas, mudancas).
    """
    import glob
    import json
    linhas = {}
    for caminho in glob.glob(os.path.join(raiz, "ajuste_*", "subset_500", "N_50", "b", "lam1", "seed1", "train", "args.json")):
        etiqueta = caminho.split(os.sep)[-8][len("ajuste_"):]
        with open(caminho, encoding="utf-8") as f:
            a = json.load(f)
        linhas[etiqueta] = {"acc_val_melhor": a["acc_val_melhor"], "melhor_epoca": a["melhor_epoca"],
                            "epocas_rodadas": a["epocas_rodadas"], "tempo_min": round(a["tempo_treino_s"] / 60, 1)}
    print(f"{'etiqueta':12s} {'acc_val':>8s} {'vs base':>8s} {'época':>6s} {'épocas':>7s} {'min':>6s}")
    base = linhas.get("base", {}).get("acc_val_melhor")
    for etiqueta, _ in AJUSTE + [("combinacao", [])]:
        if etiqueta in linhas:
            l = linhas[etiqueta]
            dif = "" if base is None else f"{100 * (l['acc_val_melhor'] - base):+.2f}"
            print(f"{etiqueta:12s} {100 * l['acc_val_melhor']:8.2f} {dif:>8s} {l['melhor_epoca']:6d} {l['epocas_rodadas']:7d} {l['tempo_min']:6.1f}")
    faltam = [e for e, _ in AJUSTE if e not in linhas]
    if base is None or faltam:
        print(f"\nFaltam execuções do ajuste: {faltam}. A regra só se aplica com todas.")
        return linhas, None
    hps = dict(AJUSTE)
    candidatas = {e: linhas[e]["acc_val_melhor"] - base for e, _ in AJUSTE if e != "base"}
    drop = max(("drop02", "drop04"), key=lambda e: candidatas[e])
    entram = [e for e, d in candidatas.items() if d >= LIMIAR_AJUSTE and (not e.startswith("drop") or e == drop)]
    mudancas = [h for e in entram for h in hps[e]]
    print(f"\nRegra (passo 8): entram {entram or 'nenhuma'} -> {mudancas or 'o src/hparams.py fica como está'}")
    if len(entram) >= 2:
        print(f"Duas ou mais: rodar MODO = \"combinacao\" com COMBINACAO = {mudancas}. A combinação fica se não for pior "
              f"que a melhor sozinha ({max(entram, key=lambda e: candidatas[e])}).")
    return linhas, mudancas
