#!/bin/bash
# Prepara o e-brm num notebook do Kaggle (doc/Kaggle.md). Roda da raiz do repositório clonado:
#
#     bash kaggle/setup.sh
#
# 1. Cria um ambiente isolado com Python 3.11 (o do notebook local) e instala nele as MESMAS
#    versões do ambiente local (torch 2.4.1, numpy 1.26.4...). O Python do Kaggle é mais novo e
#    não tem o torch 2.4.1 nem o numpy 1.26.4; e um grafo salvo com numpy 2 pode não abrir com o
#    numpy 1.26 do notebook local. Pillow e OpenCV também ficam fixos: a decodificação do JPEG
#    muda os pixels, e os pixels mudam os grafos.
#    Os scripts rodam com esse Python: $EBRM_PY (padrão /tmp/venv-ebrm/bin/python).
# 2. Compila o DISF (submódulo) para esse Python.
# 3. Liga os datasets do Kaggle (MLRSNet, DIOR) em data/raw/ e copia os pesos do U2-Net.
# 4. Confere tudo e imprime um resumo.
set -e
cd "$(dirname "$0")/.."
VENV=/tmp/venv-ebrm
PY=$VENV/bin/python
# cu121 roda tanto na T4 quanto na P100. Fora do Kaggle (teste), TORCH_INDEX pode apontar para /whl/cpu.
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}

echo "== 1/4 Ambiente Python 3.11 e pacotes"
pip install -q uv
[ -x "$PY" ] || uv venv -q -p 3.11 "$VENV"
uv pip install -q -p "$PY" torch==2.4.1 torchvision==0.19.1 --index-url "$TORCH_INDEX"
uv pip install -q -p "$PY" numpy==1.26.4 "pandas<3" scipy==1.17.1 scikit-image==0.26.0 scikit-learn==1.9.1 \
    opencv-python-headless==4.11.0.86 pillow==12.3.0 torch_geometric==2.8.1 psutil PyYAML tqdm matplotlib \
    setuptools  # o setup.py do DISF usa distutils; o setuptools o fornece
# torch_scatter (o GatedGCN do modelo, só o treino usa): a roda pronta do PyG para o torch 2.4 e a CUDA 12.1, na mesma
# versão do notebook local (2.1.2). Fora do Kaggle, PYG_INDEX e SCATTER apontam para a roda de CPU (+pt24cpu).
PYG_INDEX=${PYG_INDEX:-https://data.pyg.org/whl/torch-2.4.0+cu121.html}
SCATTER=${SCATTER:-2.1.2+pt24cu121}
uv pip install -q -p "$PY" "torch-scatter==$SCATTER" --find-links "$PYG_INDEX"
# transformers: o CLIP (fine-tuning e tabelas, notebook 03 no modo clip), na versão do notebook local, que gerou as tabelas cruas.
uv pip install -q -p "$PY" transformers==4.57.6 tokenizers==0.22.2 safetensors==0.8.0 huggingface_hub==0.36.2
# segment-anything: o SAM da configuração s (notebook 05), na versão do notebook local.
uv pip install -q -p "$PY" segment-anything==1.0

echo "== 2/4 DISF"
# Com o código vindo de um .tar (notebook 05), não há .git: o DISF já vem com o código.
[ -d .git ] && git submodule update --init --quiet
(cd DISF && make lib > /dev/null && "$PY" python3/setup.py build_ext --inplace > /dev/null 2>&1)
cp DISF/disf*.so "$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['platlib'])")"/

echo "== 3/4 Dados e pesos"
mkdir -p data/raw saved_models/u2net logs
# Os datasets ficam em /kaggle/input/<nome>/; a pasta exata muda conforme o Kaggle, então procura.
MLRS=$(dirname "$(find /kaggle/input -maxdepth 4 -type d -name images -path '*mlrs*' 2>/dev/null | head -1)")
DIOR=$(dirname "$(find /kaggle/input -maxdepth 4 -type d -name ImageSets 2>/dev/null | head -1)")
[ -d "$MLRS/images" ] && ln -sfn "$MLRS" data/raw/MLRSNet && echo "MLRSNet: $MLRS" || echo "MLRSNet: NÃO ENCONTRADO (adicione o dataset 'MLRS Net' de vigneshwar472 como input)"
[ -d "$DIOR/ImageSets" ] && ln -sfn "$DIOR" data/raw/DIOR && echo "DIOR:    $DIOR" || echo "DIOR:    não encontrado (só o notebook 01 precisa)"
U2NET=$(find /kaggle/input -maxdepth 6 -name u2net.pth 2>/dev/null | head -1)
if [ -n "$U2NET" ]; then
  cp "$U2NET" saved_models/u2net/u2net.pth
  # Mesmo arquivo do notebook local (sha256 conferido em 2026-10-22).
  echo "10025a17f49cd3208afc342b589890e402ee63123d6f2d289a4a0903695cce58  saved_models/u2net/u2net.pth" | sha256sum -c --quiet \
    && echo "U2-Net:  ok ($U2NET)" || { echo "U2-Net:  sha256 DIFERENTE do local"; exit 1; }
else
  echo "U2-Net:  não encontrado (o notebook 02 precisa do dataset ebrm-pesos)"
fi

echo "== 4/4 Conferência"
"$PY" - <<'EOF'
import subprocess, sys, torch, numpy, PIL, cv2, torch_geometric, torch_scatter, transformers, disf, segment_anything
print(f"Python {sys.version.split()[0]} | torch {torch.__version__} | numpy {numpy.__version__} | Pillow {PIL.__version__} | "
      f"OpenCV {cv2.__version__} | PyG {torch_geometric.__version__} | torch_scatter {torch_scatter.__version__} | "
      f"transformers {transformers.__version__}")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NENHUMA (ligue o acelerador)")
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
sujo = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout.strip()
print(f"commit {commit}" + (" | ATENÇÃO: árvore com mudanças, o manifesto vai marcar git_sujo:\n" + sujo if sujo else " | árvore limpa"))
EOF
