"""
Pastas de execução e trabalho atômico (Train_Test_Validation.md, item 3.6).

Um job (treino ou teste de uma execução) escreve tudo em uma pasta temporária e só no fim a
renomeia para o nome definitivo, depois de gravar o arquivo DONE. Ou a pasta final existe
completa, ou não existe: uma queda no meio nunca deixa um resultado pela metade.

    runs/{subset}/N_{target_nodes}/{config_id}/lam{lambda}/seed{semente}/
        train/   best.pth  train_log.csv  args.json  configs.yaml  hparams.py  DONE
        test/    metrics.json  per_class.csv  per_object.csv  preds.csv  confusion.npy  DONE

Diferença em relação ao documento: o caminho ganhou o nível N_{target_nodes}, para a
varredura de target_nodes (150 e 250) não colidir com as execuções de 50.
"""
import os
import csv
import shutil
import socket
import traceback
from datetime import datetime

import psutil

from src import hparams as hp


def etiqueta_subset(subset):
    return f"subset_{subset}" if subset else "full"

def fase(subset):
    return {0: "final", 500: "piloto", 110: "extra"}.get(subset, f"subset_{subset}")

def id_da_execucao(modelo, subset, target_nodes, config_id, lambda_obj, seed, ajuste=None):
    prefixo = f"ajuste-{ajuste}_" if ajuste else ""
    return f"{prefixo}{modelo}_{etiqueta_subset(subset)}_N{target_nodes}_{config_id}_lam{lambda_obj:g}_seed{seed}"

def pasta_da_execucao(modelo, subset, target_nodes, config_id, lambda_obj, seed, ajuste=None):
    base = hp.RUNS_DIR[modelo]
    if ajuste:
        # Execuções de ajuste de hiperparâmetros ficam à parte e não entram na matriz.
        base = os.path.join(base, f"ajuste_{ajuste}")
    return os.path.join(base, etiqueta_subset(subset), f"N_{target_nodes}", config_id, f"lam{lambda_obj:g}", f"seed{seed}")


class Job:
    """
        job = Job(pasta_da_execucao(...), "train", overwrite)
        if not job.iniciar():      # já concluído
            return
        try:
            ... escreve em job.tmp ...
            job.concluir()
        except BaseException as e:
            job.falhar(e); raise
    """
    def __init__(self, pasta, nome, overwrite=False):
        self.pasta, self.nome, self.overwrite = pasta, nome, overwrite
        self.final = os.path.join(pasta, nome)
        self.trava = os.path.join(pasta, f"{nome}.lock")
        self.tmp = os.path.join(pasta, f"{nome}.tmp-{os.getpid()}")

    def concluido(self):
        return os.path.isfile(os.path.join(self.final, "DONE"))

    def iniciar(self):
        os.makedirs(self.pasta, exist_ok=True)
        if self.concluido() and not self.overwrite:
            print(f"[{self.nome}] já concluído: {self.final}")
            return False
        # Trava: os.mkdir é atômico. Uma trava de um processo morto nesta máquina é removida.
        try:
            os.mkdir(self.trava)
        except FileExistsError:
            dono = ""
            if os.path.isfile(os.path.join(self.trava, "dono")):
                with open(os.path.join(self.trava, "dono")) as f:
                    dono = f.read().strip()
            maquina, _, pid = dono.partition(":")
            if maquina == socket.gethostname() and pid.isdigit() and not psutil.pid_exists(int(pid)):
                shutil.rmtree(self.trava)
                os.mkdir(self.trava)
            else:
                raise SystemExit(f"\n[ERRO] Este job já está rodando em outro processo ({dono}): {self.trava}")
        with open(os.path.join(self.trava, "dono"), "w") as f:
            f.write(f"{socket.gethostname()}:{os.getpid()}")
        # Restos de uma queda anterior são apagados: o job recomeça do zero.
        for resto in os.listdir(self.pasta):
            if resto.startswith(f"{self.nome}.tmp-"):
                shutil.rmtree(os.path.join(self.pasta, resto))
        os.makedirs(self.tmp)
        return True

    def concluir(self):
        with open(os.path.join(self.tmp, "DONE"), "w") as f:      # sempre a ÚLTIMA escrita
            f.write(datetime.now().isoformat(timespec="seconds"))
        if os.path.isdir(self.final):                              # só acontece com --overwrite
            shutil.rmtree(self.final)
        os.replace(self.tmp, self.final)
        shutil.rmtree(self.trava, ignore_errors=True)

    def falhar(self, erro):
        """Guarda o que havia na pasta temporária em failed/, com o traceback, e registra em falhas.csv."""
        if isinstance(erro, SystemExit) and erro.code in (0, None):
            shutil.rmtree(self.tmp, ignore_errors=True)
        elif os.path.isdir(self.tmp):
            destino = os.path.join(self.pasta, "failed", f"{self.nome}-{datetime.now():%Y%m%d_%H%M%S}")
            os.makedirs(os.path.dirname(destino), exist_ok=True)
            os.replace(self.tmp, destino)
            with open(os.path.join(destino, "traceback.txt"), "w", encoding="utf-8") as f:
                f.write("".join(traceback.format_exception(type(erro), erro, erro.__traceback__)))
            raiz = next(r for r in hp.RUNS_DIR.values() if os.path.abspath(self.pasta).startswith(os.path.abspath(r)))
            caminho_falhas = os.path.join(raiz, "falhas.csv")
            novo = not os.path.exists(caminho_falhas)
            with open(caminho_falhas, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if novo:
                    writer.writerow(["data_hora", "job", "pasta", "erro"])
                writer.writerow([datetime.now().isoformat(timespec="seconds"), self.nome, self.pasta, f"{type(erro).__name__}: {erro}"])
        shutil.rmtree(self.trava, ignore_errors=True)
