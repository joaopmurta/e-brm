import os
import torch
from transformers import CLIPProcessor, CLIPModel

# [2.6] Pasta de cada variante do CLIP, dentro de models/. A variante vem do campo
# `clip` do configs.yaml.
CLIP_DIRS = {"cru": "clip_encoder", "finetunado": "clip_specialized"}

def resolver_caminho_clip(variante):
    """
    Caminho do CLIP da variante pedida ("cru" ou "finetunado"). Não há mais fallback:
    antes, o finetunado era usado se a pasta existisse e o base caso contrário, o que
    podia trocar o modelo entre dois testes sem aviso.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    return os.path.join(project_root, "models", CLIP_DIRS[variante])

class ContextInjector:
    """
    [2.10] Usado só por scripts/build_clip_table.py, uma vez por detector e por variante.
    O gerador de grafos não carrega mais o CLIP.
    """
    def __init__(self, device='cpu', variante='cru'):
        self.device = device

        model_path = resolver_caminho_clip(variante)
        if not os.path.isdir(model_path) or not os.listdir(model_path):
            raise SystemExit(f"\n[ERRO] Pasta do CLIP ({variante}) não encontrada ou vazia: {model_path}")

        self.processor = CLIPProcessor.from_pretrained(model_path)
        self.model = CLIPModel.from_pretrained(model_path).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def text_embeddings(self, prompts):
        """
        Recebe uma lista de prompts JÁ PRONTOS (o template fica em clip_table.py) e devolve
        os embeddings de texto normalizados (shape: [len(prompts), 512]).
        """
        # Tokeniza e envia para o dispositivo
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)

        # Text Encoder + projeção do CLIP. É o que get_text_features faz no transformers 4.x;
        # escrito por extenso porque, no 5.x, get_text_features deixou de devolver um tensor.
        saida = self.model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        text_features = self.model.text_projection(saida.pooler_output)

        # Normalização L2 (Extremamente recomendada em embeddings do CLIP para manter estabilidade na GNN)
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

        return text_features
