"""Synthetic task where identical event sets in different orders imply different outcomes."""
from __future__ import annotations
from dataclasses import dataclass
import random
from .experience import Experience


@dataclass(frozen=True)
class OrderedHistoryData:
    train: tuple[Experience,...]
    validation: tuple[Experience,...]
    test: tuple[Experience,...]
    probe_episode_ids: frozenset[str]


def _split(prefix:str,count:int,rng:random.Random,steps:int=3)->tuple[Experience,...]:
    rows=[]
    for i in range(count):
        episode_id=f"{prefix}-{i:04d}"
        order=(20.0,80.0) if rng.randrange(2)==0 else (80.0,20.0)
        current=(50.0,50.0,40.0)
        observations=(
            (order[0],50.0,40.0),
            (order[1],50.0,40.0),
            (50.0,50.0,order[1]),
        )
        for step,observed in enumerate(observations):
            rows.append(Experience(
                previous_state=current,action="WAIT",predicted_state=current,
                observed_state=observed,source="synthetic_ordered_history",
                model_version="ordered-history-v1",verified=True,
                episode_id=episode_id,timestamp=f"{episode_id}-step-{step:02d}",
            ))
    return tuple(rows)


def generate_ordered_history_data(
    *,train_episodes:int=160,validation_episodes:int=40,
    test_episodes:int=40,seed:int=9107,
)->OrderedHistoryData:
    counts=(train_episodes,validation_episodes,test_episodes)
    if any(not isinstance(n,int) or n<1 for n in counts):
        raise ValueError("all episode counts must be positive integers")
    rng=random.Random(seed)
    train=_split("ordered-train",train_episodes,rng)
    validation=_split("ordered-validation",validation_episodes,rng)
    test=_split("ordered-test",test_episodes,rng)
    probes=frozenset(
        row.episode_id for row in test
        if row.timestamp.endswith("step-02")
    )
    return OrderedHistoryData(train,validation,test,probes)
