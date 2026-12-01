"""Encode current stack and continuation relations into frame context.

Relation rows join the catalog and current object table. Each frame pools its
rows and receives its encoded program. Prepared parent indexes carry that
context to children in depth order. Gradients reach the shared encoders
through the joins.
"""

import torch
from torch import nn

from manabot.policy.prepare import Prepared


class ContinuationEncoder(nn.Module):
    def __init__(self, width: int, relation_features: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(relation_features + 4 * width, width),
            nn.Tanh(),
            nn.Linear(width, width),
        )
        self.parent_projection: nn.Sequential | None = None

    def encode_rows(
        self,
        batch: Prepared[torch.Tensor],
        objects: torch.Tensor,
        definitions: torch.Tensor,
    ) -> torch.Tensor:
        """Project prepared relations; padding contributes neither context nor gradients."""
        features = [batch.relation_features]
        for indexes, mask in zip(
            batch.relation_objects, batch.relation_object_masks, strict=True
        ):
            linked = objects.flatten(0, 1)[indexes].view(
                *batch.relation_valid.shape, objects.shape[-1]
            )
            features.append(linked.masked_fill((mask == 0).unsqueeze(-1), 0))
        features.extend((definitions[:, :, 0], definitions[:, :, 1]))
        encoded = self.projection(torch.cat(features, -1))
        return encoded.masked_fill((batch.relation_valid == 0).unsqueeze(-1), 0)

    def frame_context(
        self,
        batch: Prepared[torch.Tensor],
        encoded: torch.Tensor,
        program_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        """Pool relations and programs by frame, then pass context to children."""
        flat = encoded.flatten(0, 1)
        indexes = batch.frame_indexes.unsqueeze(-1).expand_as(flat)
        pooled = torch.zeros_like(flat).scatter_add(0, indexes, flat)
        valid = batch.relation_valid.flatten()
        counts = torch.zeros_like(valid).scatter_add(0, batch.frame_indexes, valid)
        context = pooled / counts.clamp_min(1).unsqueeze(-1)
        if program_tokens is not None:
            assert (
                batch.facts.programs is not None
                and batch.facts.programs.joins is not None
            )
            frames = batch.facts.programs.joins.frames
            context = context.index_add(0, frames, program_tokens.to(context.dtype))
        for level in batch.frame_parents:
            assert self.parent_projection is not None
            inputs = torch.cat((context[level.parents], context[level.children]), -1)
            delta = self.parent_projection(inputs)
            context = context.index_add(0, level.children, delta.to(context.dtype))
        return context.view_as(encoded)
