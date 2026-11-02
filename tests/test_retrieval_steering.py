from types import SimpleNamespace

import pytest
import torch

from robot_memory.retrieval_steering import ActionMemory, RetrievalSteerer


def _memory() -> ActionMemory:
    keys = torch.tensor([[1.0, 0.0], [0.0, 5.0], [1.0, 1.0]])
    return ActionMemory(keys, torch.zeros(3, 2, 2), ["a", "b", "b"], [0, 10, 20])


def test_nearest_uses_cosine_similarity():
    index, similarity = _memory().nearest(torch.tensor([0.0, 0.1]))
    assert index == 1
    assert similarity == pytest.approx(1.0)


def test_random_from_task_stays_in_task_and_keeps_global_rng():
    memory = _memory()
    torch.manual_seed(0)
    expected = torch.rand(1)
    torch.manual_seed(0)
    picks = {memory.random_from_task("b", torch.Generator().manual_seed(s)) for s in range(30)}
    assert picks == {1, 2}
    assert torch.rand(1) == expected
    with pytest.raises(ValueError):
        memory.random_from_task("missing", torch.Generator())


class _Vlm:
    def forward(self, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache):
        return [inputs_embeds[0], None], None


class _Model:
    config = SimpleNamespace(chunk_size=4, max_action_dim=3, num_steps=5, use_cache=True)
    vlm_with_expert = _Vlm()

    def _rtc_enabled(self):
        return False

    def sample_noise(self, shape, device):
        return torch.randn(shape, device=device)

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state):
        embs = torch.tensor([[[2.0, 2.0], [4.0, 4.0], [100.0, 100.0]]])
        return embs, torch.tensor([[True, True, False]]), torch.zeros(1, 3, dtype=torch.bool)

    def denoise_step(self, prefix_pad_masks, past_key_values, x_t, timestep):
        return torch.randn_like(x_t)


def _policy():
    return SimpleNamespace(model=_Model(), config=SimpleNamespace(n_action_steps=4), reset=lambda: None)


def test_constant_steering_lands_on_the_selected_prior_and_logs_the_plan():
    prior = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    queries = []

    def select(query):
        queries.append(query)
        return prior, {"index": 7}

    steerer = RetrievalSteerer(_policy(), select, beta=1.0, schedule="constant")
    actions = steerer._sample_actions(None, None, None, None, torch.zeros(1, 2))
    assert torch.allclose(actions[0], prior, atol=1e-4)
    assert torch.equal(queries[0], torch.tensor([3.0, 3.0]))
    assert steerer.plans == [{"index": 7}]
    steerer._original_reset = lambda: None
    steerer._reset()
    assert steerer.plans == []


def test_last_kv_query_pools_the_final_cache_layer():
    keys = torch.tensor([[[[1.0, 3.0], [3.0, 5.0], [100.0, 100.0]]]])
    cache = SimpleNamespace(layers=[SimpleNamespace(keys=keys * 50, values=keys * 50), SimpleNamespace(keys=keys, values=keys + 1)])
    policy = _policy()
    policy.model.vlm_with_expert = SimpleNamespace(forward=lambda **kwargs: ([kwargs["inputs_embeds"][0], None], cache))
    queries = []

    def select(query):
        queries.append(query)
        return torch.zeros(4, 3), {}

    steerer = RetrievalSteerer(policy, select, beta=1.0, schedule="early", query="last_kv")
    steerer._sample_actions(None, None, None, None, torch.zeros(1, 2))
    assert torch.equal(queries[0], torch.tensor([2.0, 4.0, 3.0, 5.0]))


def test_batches_are_rejected():
    steerer = RetrievalSteerer(_policy(), lambda q: (torch.zeros(4, 3), {}), beta=1.0, schedule="early")
    with pytest.raises(ValueError):
        steerer._sample_actions(None, None, None, None, torch.zeros(2, 2))
