import subprocess
import sys
import os

def main():
    # Caminho do script principal
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    builder_script = os.path.join(project_root, "src", "graph_builder", "dataset_parallel.py")

    # [2.14] Os argumentos são repassados como vieram: a lista de argumentos fica em um só
    # lugar (dataset_parallel.py). sys.executable é o mesmo Python que está rodando este
    # runner, em vez do "python" que o PATH resolver.
    cmd = [sys.executable, builder_script] + sys.argv[1:]

    # O código de saída do gerador é devolvido, para uma falha não parecer sucesso.
    sys.exit(subprocess.run(cmd).returncode)

if __name__ == "__main__":
    main()
