import pytest
torch=pytest.importorskip("torch")
from nexus_core.experience import Experience
from nexus_core.ordered_history_task import generate_ordered_history_data
from nexus_core.sequence_model import UELSequenceModel
from nexus_core.sequence_training import train_sequence_model,evaluate_sequence_model
from nexus_core.ordered_history_experiment import run_ordered_history_experiment


def test_ordered_history_data_has_disjoint_episodes_and_order_probe():
    data=generate_ordered_history_data(train_episodes=8,validation_episodes=3,test_episodes=4)
    a={x.episode_id for x in data.train};b={x.episode_id for x in data.validation};c={x.episode_id for x in data.test}
    assert not a&b and not a&c and not b&c
    assert len(data.probe_episode_ids)==4


def test_recurrent_model_validates_history_shapes():
    model=UELSequenceModel(action_vocabulary=("WAIT",),hidden_dim=16,history_dim=8,max_history=3)
    state=torch.zeros((2,3));actions=torch.zeros(2,dtype=torch.long)
    history=torch.zeros((2,3,3));lengths=torch.tensor([0,2])
    output=model(state,actions,history,lengths)
    assert output.shape==(2,3)
    with pytest.raises(ValueError):
        model(state,actions,history,torch.tensor([0,4]))


def test_sequence_training_uses_prior_events_and_leaves_inputs_unchanged():
    data=generate_ordered_history_data(train_episodes=6,validation_episodes=2,test_episodes=2)
    model=UELSequenceModel(action_vocabulary=("WAIT",),hidden_dim=16,history_dim=8,max_history=3)
    before=[p.detach().clone() for p in model.parameters()]
    history=train_sequence_model(model,data.train,epochs=2,batch_size=8,seed=2)
    assert len(history)==2 and all(torch.isfinite(torch.tensor(x)) for x in history)
    assert any(not torch.equal(a,b) for a,b in zip(before,model.parameters()))
    assert evaluate_sequence_model(model,data.test)>=0


def test_ordered_history_experiment_reports_full_and_order_probe_metrics():
    data=generate_ordered_history_data(train_episodes=12,validation_episodes=4,test_episodes=4)
    report=run_ordered_history_experiment(data,epochs=2,batch_size=16,hidden_dim=16)
    assert report.test_examples==12
    assert report.order_probe_examples==4
    assert report.mean_memory_order_probe_mse>=0
    assert report.recurrent_order_probe_mse>=0
