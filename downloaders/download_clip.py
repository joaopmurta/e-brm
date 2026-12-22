"""
Baixa o CLIP base (openai/clip-vit-base-patch32) para models/clip_encoder/.

    python downloaders/download_clip.py
"""
import os
from transformers import CLIPProcessor, CLIPModel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))        # está em downloaders/
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))  # sobe um nível até a raiz do projeto
# ViT-B/32: embedding de 512 posições, que é o que a tabela do CLIP e o modelo esperam.
MODELO = "openai/clip-vit-base-patch32"

def main():
    caminho_salvar = os.path.join(PROJECT_ROOT, 'models', 'clip_encoder')
    if os.path.isdir(caminho_salvar) and os.listdir(caminho_salvar):
        print(f"{caminho_salvar} já tem um modelo. Apague a pasta para baixar de novo.")
        return
    os.makedirs(caminho_salvar, exist_ok=True)

    modelo = CLIPModel.from_pretrained(MODELO, use_safetensors=True)
    processador = CLIPProcessor.from_pretrained(MODELO)

    # Salva na nossa pasta local
    modelo.save_pretrained(caminho_salvar)
    processador.save_pretrained(caminho_salvar)

    print(f"\nSucesso! Arquivos salvos em: {caminho_salvar} (projection_dim = {modelo.config.projection_dim})")

if __name__ == "__main__":
    main()
