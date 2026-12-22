"""Download de um dataset do Kaggle e conferência da estrutura de pastas, comum aos downloaders."""
import os
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))        # está em downloaders/
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))  # sobe um nível até a raiz do projeto
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")


def baixar(dataset_name, destino):
    """Baixa e descompacta `dataset_name` em `destino`. Devolve False se o download falhar."""
    os.makedirs(destino, exist_ok=True)
    try:
        print(f"Conectando à API do Kaggle para baixar '{dataset_name}'...")
        # Chama a API do Kaggle via subprocess para baixar e descompactar na hora
        subprocess.run(["kaggle", "datasets", "download", "-d", dataset_name, "-p", destino, "--unzip"], check=True)
        return True
    except FileNotFoundError:
        print("\n[ERRO] O comando 'kaggle' não foi encontrado no sistema.")
        print("Instale com: pip install kaggle")
    except subprocess.CalledProcessError as e:
        print(f"\n[ERRO] O download falhou. Verifique se o seu arquivo ~/.kaggle/kaggle.json está configurado "
              f"corretamente e se o dataset '{dataset_name}' ainda está disponível.")
        print(f"Detalhe do erro: {e}")
    return False

def conferir(destino, esperados):
    """
    `esperados`: {caminho relativo: descrição}. O resto do projeto lê exatamente esses caminhos;
    se o dataset do Kaggle vier com outra organização, é melhor saber agora do que na geração.
    """
    faltando = {rel: desc for rel, desc in esperados.items() if not os.path.exists(os.path.join(destino, rel))}
    if faltando:
        print(f"\n[ATENÇÃO] Download concluído, mas a estrutura em {destino} não é a esperada. Faltam:")
        for rel, desc in faltando.items():
            print(f"  - {rel}  ({desc})")
        print(f"Encontrado em {destino}: {sorted(os.listdir(destino))}")
        return False
    print(f"\nSucesso! Estrutura conferida em: {destino}")
    return True
