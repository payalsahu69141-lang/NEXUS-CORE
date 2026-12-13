"""Order-sensitive recurrent predictor for controlled UEL memory experiments."""
from __future__ import annotations
from typing import Sequence

import torch
from torch import nn
from .experience import STATE_DIM
from .model import DEFAULT_ACTIONS


class UELSequenceModel(nn.Module):
    """GRU history encoder; unlike mean pooling, it can represent event order.

    Inputs and outputs are normalized to [0, 1]. This is an experimental
    architecture, not evidence of general intelligence.
    """
    def __init__(
        self, action_vocabulary: Sequence[str] = DEFAULT_ACTIONS, *,
        context_dim: int = 0, hidden_dim: int = 48, history_dim: int = 32,
        max_history: int = 5,
    ) -> None:
        super().__init__()
        if not action_vocabulary or len(set(action_vocabulary)) != len(action_vocabulary):
            raise ValueError("action_vocabulary must be non-empty and unique")
        if context_dim < 0 or hidden_dim < 1 or history_dim < 1 or max_history < 1:
            raise ValueError("model dimensions and max_history must be positive")
        self.action_vocabulary=tuple(action_vocabulary)
        self.action_to_index={name:i for i,name in enumerate(self.action_vocabulary)}
        self.context_dim=context_dim
        self.hidden_dim=hidden_dim
        self.history_dim=history_dim
        self.max_history=max_history
        self.history_encoder=nn.GRU(STATE_DIM,history_dim,batch_first=True)
        input_dim=STATE_DIM+len(self.action_vocabulary)+context_dim+history_dim
        self.head=nn.Sequential(
            nn.Linear(input_dim,hidden_dim),nn.GELU(),
            nn.Linear(hidden_dim,hidden_dim//2 or 1),nn.GELU(),
            nn.Linear(hidden_dim//2 or 1,STATE_DIM),nn.Sigmoid(),
        )

    def forward(self,state:torch.Tensor,action_index:torch.Tensor,
                history:torch.Tensor,history_lengths:torch.Tensor,
                context:torch.Tensor|None=None)->torch.Tensor:
        if state.ndim!=2 or state.shape[1]!=STATE_DIM:
            raise ValueError(f"state must have shape [batch, {STATE_DIM}]")
        batch=state.shape[0]
        if action_index.shape!=(batch,) or history.ndim!=3:
            raise ValueError("invalid action or history tensor shape")
        if history.shape[0]!=batch or history.shape[1]!=self.max_history or history.shape[2]!=STATE_DIM:
            raise ValueError("history tensor has incorrect shape")
        if history_lengths.shape!=(batch,) or torch.any(history_lengths<0) or torch.any(history_lengths>self.max_history):
            raise ValueError("history_lengths must be in [0, max_history]")
        if self.context_dim:
            if context is None or context.shape!=(batch,self.context_dim):
                raise ValueError("context tensor has incorrect shape")
        else:
            context=state.new_zeros((batch,0))
        one_hot=torch.nn.functional.one_hot(
            action_index.long(),num_classes=len(self.action_vocabulary)
        ).to(dtype=state.dtype,device=state.device)
        safe_lengths=history_lengths.clamp(min=1).to(device="cpu")
        packed=nn.utils.rnn.pack_padded_sequence(
            history, safe_lengths, batch_first=True, enforce_sorted=False
        )
        _,hidden=self.history_encoder(packed)
        encoded=hidden[-1]
        encoded=encoded*(history_lengths>0).to(state.device,dtype=state.dtype).unsqueeze(1)
        return self.head(torch.cat((state,one_hot,context,encoded),dim=1))

    def encode_actions(self,actions:Sequence[str],device:torch.device|None=None)->torch.Tensor:
        try:
            indices=[self.action_to_index[action] for action in actions]
        except KeyError as exc:
            raise ValueError(f"unknown action: {exc.args[0]}") from exc
        return torch.tensor(indices,dtype=torch.long,device=device)
