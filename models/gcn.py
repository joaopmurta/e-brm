# GCN: segunda arquitetura de validação (doc/Model_Validation.md, "Segunda arquitetura de validação").
#
# Serve para conferir se a conclusão sobre o E-RAG se repete fora do BRM. As regras para a
# comparação ser justa estão no documento: mesma entrada (o NodeEncoder do BRM), mesmo
# esqueleto (três camadas, pooling de máximo e média somado entre as camadas, duas cabeças) e
# mesma dimensão de embedding. Só o miolo convolucional muda.
#
# Diferença que precisa ser dita ao apresentar os resultados: a GCN ignora `edge_attr`, então
# a distância entre centroides não entra no modelo, ao contrário do BRM.

import torch
from torch_geometric.nn import GCNConv, BatchNorm
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
from models.brm import NodeEncoder, CL


class GCN(torch.nn.Module):
    def __init__(self, vis_dim, num_scene_classes, num_object_classes, edge_feature_size=1, embedding_size=64,
                 use_clip=False, use_is_object=False, clip_dim=512, dropout=0.0, ffn_residual=False):
        super().__init__()
        # `edge_feature_size` e `ffn_residual` existem só para a assinatura ser a mesma do BRMv2.
        self.node_encoder = NodeEncoder(vis_dim, embedding_size, use_clip, use_is_object, clip_dim)
        self.convs = torch.nn.ModuleList([GCNConv(embedding_size, embedding_size) for _ in range(3)])
        self.bns = torch.nn.ModuleList([BatchNorm(in_channels=embedding_size) for _ in range(3)])

        self.scene_classifier = CL((2*embedding_size), num_scene_classes, dropout)
        self.object_classifier = CL((2*embedding_size), num_object_classes, dropout)

    def forward(self, x, edge_index, edge_attr, batch_index, clip=None, is_object=None):
        x = self.node_encoder(x, clip, is_object)
        x_pooled = 0
        for conv, bn in zip(self.convs, self.bns):
            x = x + bn(torch.relu(conv(x, edge_index)))      # residual, como no Grapher do BRM
            x_pooled = x_pooled + torch.cat([gmp(x, batch_index), gap(x, batch_index)], dim=1)

        return self.scene_classifier(x_pooled), self.object_classifier(x_pooled)
