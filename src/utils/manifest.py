"""
Manifesto de execução (item 2.1 do Data_Pipeline_Validation.md).

Cada pasta de saída (RAG/ e E-RAG/) recebe um manifest.json com duas partes:

  - "config":   tudo que determina o CONTEÚDO dos grafos (target_nodes, split, conf,
                detector, pesos...). Se a pasta já existe e a config gravada for diferente
                da atual, a execução ABORTA: misturar grafos de configurações diferentes
                na mesma pasta é um erro silencioso.
  - "ambiente": versões das bibliotecas, data e commit. Serve de registro; uma diferença
                aqui só gera AVISO, porque não muda o que foi pedido.
"""
import os
import json
import hashlib
import subprocess
from glob import glob
from datetime import datetime
from importlib import metadata

NOME_MANIFESTO = "manifest.json"


def sha256_arquivo(caminho):
    """Hash do conteúdo do arquivo: identifica o split e os pesos sem depender do nome."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def _versao(pacote):
    try:
        return metadata.version(pacote)
    except metadata.PackageNotFoundError:
        return None


def _git(project_root, *args):
    try:
        saida = subprocess.run(["git", *args], cwd=project_root, capture_output=True, text=True, check=True)
        return saida.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def descrever_ambiente(project_root):
    # "-- ." restringe o status à pasta do projeto; código não commitado deixa git_sujo = True,
    # e nesse caso o commit sozinho NÃO identifica o código que gerou os grafos.
    status = _git(project_root, "status", "--porcelain", "--", ".")
    return {
        "torch": _versao("torch"),
        "torchvision": _versao("torchvision"),
        "transformers": _versao("transformers"),
        "data": datetime.now().isoformat(timespec="seconds"),
        "commit": _git(project_root, "rev-parse", "HEAD"),
        "git_sujo": None if status is None else bool(status),
    }


def preparar_pasta(pasta, config, project_root, overwrite=False):
    """
    Cria a pasta de saída e grava o manifesto, ou confere o manifesto se ela já existir.
    Aborta (SystemExit) se a pasta foi gerada com outra configuração.
    """
    caminho = os.path.join(pasta, NOME_MANIFESTO)
    os.makedirs(pasta, exist_ok=True)

    if overwrite:
        # --overwrite: regerar de propósito. Apaga os grafos e registros desta pasta.
        antigos = glob(os.path.join(pasta, "*.pt")) + glob(os.path.join(pasta, "*.tmp*"))
        antigos += glob(os.path.join(pasta, "masks", "*.npz")) + glob(os.path.join(pasta, "masks", "*.tmp*"))
        registros = [caminho, os.path.join(pasta, "falhas.csv"), os.path.join(pasta, "estatisticas.csv")]
        antigos += [p for p in registros if os.path.exists(p)]
        for p in antigos:
            os.remove(p)
        print(f"[manifesto] --overwrite: {len(antigos)} arquivos removidos de {pasta}")

    ambiente = descrever_ambiente(project_root)

    if os.path.exists(caminho):
        with open(caminho, encoding="utf-8") as f:
            gravado = json.load(f)

        chaves = sorted(set(gravado["config"]) | set(config))
        diferencas = [k for k in chaves if gravado["config"].get(k) != config.get(k)]
        if diferencas:
            linhas = [f"  {k}: gravado={gravado['config'].get(k)!r} | atual={config.get(k)!r}" for k in diferencas]
            raise SystemExit(
                f"\n[ERRO manifesto] A pasta {pasta} foi gerada com outra configuração:\n"
                + "\n".join(linhas)
                + "\nUse --overwrite para regerar de propósito."
            )

        for k in ("torch", "torchvision", "transformers", "commit"):
            if gravado["ambiente"].get(k) != ambiente[k]:
                print(f"[AVISO manifesto] {k} mudou desde a criação da pasta: "
                      f"{gravado['ambiente'].get(k)} -> {ambiente[k]}")
        return gravado

    if glob(os.path.join(pasta, "*.pt")):
        # Pasta antiga, de antes do manifesto: não dá para saber com que configuração foi gerada.
        raise SystemExit(
            f"\n[ERRO manifesto] A pasta {pasta} tem grafos mas não tem {NOME_MANIFESTO}.\n"
            "Use --overwrite para regerar de propósito."
        )

    manifesto = {"config": config, "ambiente": ambiente}
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(manifesto, f, indent=2, ensure_ascii=False)
    return manifesto
