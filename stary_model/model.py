from ._vocab_table import *
from torch import nn, Tensor
import torch


class StaryModel(nn.Module):
    def __init__(self, embedding_dim = 128, num_layers = 6, nhead = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab.size, embedding_dim)
        self.transformer = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=embedding_dim, nhead=nhead, batch_first=True),
            num_layers
        )
        self.linear = nn.Linear(embedding_dim, vocab.size)

    def forward(self, data: Tensor, tgt_mask = None):
        return self.linear(self.transformer(tgt=self.embed(data), memory=None, tgt_mask=tgt_mask))
