"""Training and evaluation for the recurrent ordered-history model."""
from __future__ import annotations
import math
from typing import Sequence
import torch
from torch import nn
from .experience import Experience,STATE_DIM
from .sequence_model import UELSequenceModel


def _prepare(model:UELSequenceModel,records:Sequence[Experience],device:torch.device):
    if not records:
        raise ValueError("at least one experience is required")
    if any(not x.verified for x in records):
        raise ValueError("sequence training accepts verified experiences only")
    ids=[];previous=None;seen=set();history=[]
    for item in records:
        if item.episode_id!=previous:
            if item.episode_id in seen:
                raise ValueError("episodes must be contiguous")
            seen.add(item.episode_id);previous=item.episode_id
            history=[]
        history.append(tuple(v/100.0 for v in item.observed_state))
    states=torch.tensor([[v/100.0 for v in x.previous_state] for x in records],dtype=torch.float32,device=device)
    actions=model.encode_actions([x.action for x in records],device=device)
    targets=torch.tensor([[v/100.0 for v in x.observed_state] for x in records],dtype=torch.float32,device=device)
    if model.context_dim:
        if any(len(x.context)!=model.context_dim for x in records):
            raise ValueError("experience context dimension does not match model")
        contexts=torch.tensor([x.context for x in records],dtype=torch.float32,device=device)
    else:
        contexts=torch.zeros((len(records),0),dtype=torch.float32,device=device)
    # Reconstruct ordered prefix history without including the current outcome.
    sequences=[];lengths=[];prior=[];active=None
    for item in records:
        if item.episode_id!=active:
            active=item.episode_id;prior=[]
        recent=prior[-model.max_history:]
        sequences.append(recent)
        lengths.append(len(recent))
        prior.append(tuple(v/100.0 for v in item.observed_state))
    padded=torch.zeros((len(records),model.max_history,STATE_DIM),dtype=torch.float32,device=device)
    for i,seq in enumerate(sequences):
        if seq:
            padded[i,:len(seq)]=torch.tensor(seq,dtype=torch.float32,device=device)
    lens=torch.tensor(lengths,dtype=torch.long,device=device)
    return states,actions,padded,lens,contexts,targets


def _predict(model,parts):
    states,actions,history,lengths,contexts,targets=parts
    return model(states,actions,history,lengths,contexts)


def train_sequence_model(
    model:UELSequenceModel,experiences:Sequence[Experience],*,
    epochs:int=25,batch_size:int=32,learning_rate:float=1e-3,
    seed:int=9107,device:str="cpu",
)->tuple[float,...]:
    if epochs<1 or batch_size<1 or not math.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError("training settings must be positive and finite")
    target_device=torch.device(device);model.to(target_device)
    parts=_prepare(model,experiences,target_device)
    n=len(experiences);optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    generator=torch.Generator(device="cpu").manual_seed(seed);history=[]
    for _ in range(epochs):
        model.train();order=torch.randperm(n,generator=generator).tolist()
        total=0.0;seen=0
        for start in range(0,n,batch_size):
            ix=torch.tensor(order[start:start+batch_size],dtype=torch.long,device=target_device)
            optimizer.zero_grad(set_to_none=True)
            pred=model(parts[0][ix],parts[1][ix],parts[2][ix],parts[3][ix],parts[4][ix])
            loss=nn.functional.mse_loss(pred,parts[5][ix])
            loss.backward();optimizer.step()
            total+=float(loss.detach())*len(ix);seen+=len(ix)
        history.append(total/seen)
    return tuple(history)


@torch.no_grad()
def evaluate_sequence_model(model:UELSequenceModel,experiences:Sequence[Experience],*,device:str="cpu")->float:
    target_device=torch.device(device);model.to(target_device)
    parts=_prepare(model,experiences,target_device);model.eval()
    return float(nn.functional.mse_loss(_predict(model,parts),parts[5]).item())


@torch.no_grad()
def evaluate_sequence_model_episode_ends(
    model: UELSequenceModel,
    experiences: Sequence[Experience],
    *,
    device: str = "cpu",
) -> float:
    """Evaluate only the final transition of each contiguous episode."""
    target_device = torch.device(device)
    model.to(target_device)
    parts = _prepare(model, experiences, target_device)
    final_indices = [
        index for index, item in enumerate(experiences)
        if index == len(experiences) - 1
        or experiences[index + 1].episode_id != item.episode_id
    ]
    if not final_indices:
        raise ValueError("at least one complete episode is required")
    index = torch.tensor(final_indices, dtype=torch.long, device=target_device)
    model.eval()
    predictions = _predict(model, parts)
    return float(nn.functional.mse_loss(predictions[index], parts[5][index]).item())
