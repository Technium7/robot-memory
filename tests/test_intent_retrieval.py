"""Coverage, intention reranking, abstention, and bounded steering."""

import torch

from robot_memory.dtw import paired_dtw
from robot_memory.flow_steering import (
    bounded_prior_weight,
    guided_velocity,
    integrate_noise_at_one,
    steering_prior_weight,
    temporal_mask_values,
)
from robot_memory.heldout import candidate_mask
from robot_memory.oracle_retrieval import dtw_distances
from robot_memory.intent_retrieval import (
    AsymmetricCompressor,
    abstain_from_intention,
    apply_standardizer,
    assert_disjoint_ids,
    assert_memory_held_out,
    blend_action_chunks,
    combined_retrieval_score,
    consensus_keep_mask,
    cosine_rank,
    cross_encoder_contrastive_loss,
    cross_task_pair_mask,
    direction_candidate_indices,
    finite_softmax_weights,
    fit_standardizer,
    is_near_oracle,
    oracle_distance_recovery,
    pairwise_ranking_loss,
    prefix_signals,
    net_command_displacement,
    select_episode_slice,
    select_hard_negatives,
    select_union_member,
    signal_preset,
    union_candidate_records,
)
from robot_memory.intent_steering import (
    IntentionReranker,
    best_union_row,
    count_velocity_evaluations,
    preserve_global_rng,
)


def _stats():
    return {
        "cosine": {"mean": 0.5, "std": 0.1, "zero_std": False},
        "l2": {"mean": 1.0, "std": 0.5, "zero_std": False},
        "direction": {"mean": 0.0, "std": 1.0, "zero_std": False},
        "displacement": {"mean": 0.2, "std": 0.1, "zero_std": False},
    }


def test_held_out_task_filter_drops_the_query_task():
    tasks = ["stick-push-v3", "sweep-into-v3", "stick-push-v3"]
    mask = candidate_mask(tasks, "stick-push-v3", same_task=False)
    assert mask == [False, True, False]
    assert_memory_held_out(tasks, "stick-push-v3")


def test_restricted_oracle_recovery_and_zero_denominator():
    recovered = oracle_distance_recovery(1.0, 0.4, 0.2)
    assert recovered["zero_denominator"] is False
    assert abs(recovered["recovery"] - 0.75) < 1e-8
    tied = oracle_distance_recovery(0.2, 0.2, 0.2)
    assert tied["zero_denominator"] is True
    assert tied["recovery"] == 1.0
    unmatched = oracle_distance_recovery(0.2, 0.5, 0.2)
    assert unmatched["zero_denominator"] is True
    assert unmatched["recovery"] is None
    assert is_near_oracle(0.21, 0.2)
    assert not is_near_oracle(0.5, 0.2)
    scores = torch.tensor([0.1, 0.9, 0.4, 0.9])
    allowed = torch.tensor([True, True, False, True])
    assert cosine_rank(scores, 1, allowed) == 1
    assert cosine_rank(scores, 3, allowed) == 1
    assert cosine_rank(scores, 0, allowed) == 3


def test_stationary_motion_has_no_false_direction():
    mean = torch.zeros(4)
    std = torch.ones(4)
    query = torch.zeros(5, 4)
    moving = torch.zeros(5, 4)
    moving[:, 0] = 0.2
    still = torch.zeros(5, 4)
    signals = prefix_signals(query, torch.stack([still, moving]), mean, std, horizon=5)
    assert bool(signals["direction_valid"][0])
    assert float(signals["direction"][0]) == 1.0
    assert not bool(signals["direction_valid"][1])
    assert not abstain_from_intention(
        None, 0.0, direction_min=0.0, displacement_max=None, query_stationary=True, memory_stationary=True
    )
    assert abstain_from_intention(
        None, 1.0, direction_min=0.0, displacement_max=None, query_stationary=False, memory_stationary=True
    )


def test_zero_std_standardizer_and_top3_weights():
    stats = fit_standardizer(torch.tensor([2.0, 2.0, 2.0]))
    assert stats["zero_std"] is True
    assert torch.equal(apply_standardizer(torch.tensor([2.0, 9.0]), stats), torch.zeros(2))
    weights = finite_softmax_weights(torch.tensor([1.0, 0.0, -1.0, float("nan")]), 1.0)
    assert abs(float(weights.sum()) - 1.0) < 1e-6
    assert float(weights[-1]) == 0.0
    assert float(weights[0]) > float(weights[1]) > float(weights[2])
    chunks = torch.zeros(3, 2, 6)
    chunks[:, :, 0] = torch.tensor([1.0, 3.0, 5.0])[:, None]
    blended = blend_action_chunks(chunks, weights[:3] / weights[:3].sum())
    assert blended.shape == (2, 6)
    assert torch.equal(blended[:, 4:], chunks[0, :, 4:])


def test_intention_rerank_prefers_the_matching_prefix_and_can_abstain():
    mean = torch.zeros(4)
    std = torch.ones(4)
    chunks = torch.zeros(3, 6, 4)
    chunks[0, :, 0] = -1.0
    chunks[1, :, 0] = 1.0
    chunks[2, :, 0] = 0.2

    class _Retriever:
        def __init__(self):
            self.action_chunks = chunks
            self.embeddings = torch.eye(3)
            self.task_ids = ["a", "b", "c"]
            self.episode_ids = ["e0", "e1", "e2"]

        def rank(self, embedding, k):
            del embedding
            return torch.arange(k), torch.tensor([0.99, 0.5, 0.4])

    estimate = torch.zeros(6, 4)
    estimate[:, 0] = 1.0
    preset = signal_preset("direction")
    reranker = IntentionReranker(
        _Retriever(),
        signal="direction",
        stats=_stats(),
        mean=mean,
        std=std,
        horizon=5,
        candidate_m=3,
        blend="top1",
        lambdas=preset["lambdas"],
    )
    placeholder = reranker.retrieve(torch.ones(4))
    assert torch.allclose(placeholder[:, 0], torch.full((6,), -1.0))
    chosen = reranker.rerank_clean_action(estimate)
    assert chosen is not None
    assert torch.allclose(chosen[:5, 0], torch.ones(5))
    assert reranker.last_diagnostics["selected_index"] == 1
    assert reranker.last_diagnostics["selected_source_task"] == "b"
    assert reranker.last_diagnostics["selected_episode_id"] == "e1"
    assert reranker.last_diagnostics["selected_direction_valid"] is True
    assert reranker.last_diagnostics["selected_direction"] > 0.99
    assert len(reranker.last_diagnostics["weights"]) == len(reranker.last_diagnostics["source_tasks"])
    assert abs(sum(reranker.last_diagnostics["weights"]) - 1.0) < 1e-6
    opposing = IntentionReranker(
        _Retriever(),
        signal="direction",
        stats=_stats(),
        mean=mean,
        std=std,
        horizon=5,
        candidate_m=3,
        blend="softmax",
        abstain=True,
        direction_min=0.5,
    )
    opposing.retrieve(torch.ones(4))
    sideways = torch.zeros(6, 4)
    sideways[:, 1] = 1.0
    assert opposing.rerank_clean_action(sideways) is None
    assert opposing.last_diagnostics["abstain"] is True
    raw = torch.zeros(2, 6, 4)
    raw[0, :, 0] = 0.2
    raw[0, :, 1] = 3.0
    raw[1, :, 0] = 1.0
    raw[1, :, 1] = 1.0
    clipped = raw.clone()
    clipped[..., :2] = clipped[..., :2].clamp(-1.0, 1.0)

    class _SplitRetriever(_Retriever):
        def __init__(self):
            super().__init__()
            self.action_chunks = raw

        def rank(self, embedding, k):
            del embedding
            return torch.arange(k), torch.tensor([0.99, 0.5])

    query = torch.zeros(6, 4)
    query[:, 0] = 1.2
    query[:, 1] = 4.0
    split = IntentionReranker(
        _SplitRetriever(),
        signal="direction",
        stats=_stats(),
        mean=mean,
        std=std,
        horizon=5,
        candidate_m=2,
        blend="top1",
        lambdas=preset["lambdas"],
        score_chunks=clipped,
        prior_chunks=raw,
        clip_intention=True,
    )
    split.retrieve(torch.ones(4))
    selected = split.rerank_clean_action(query)
    assert selected is not None
    assert split.last_diagnostics["selected_index"] == 1
    assert torch.allclose(selected[:, :2], torch.ones(6, 2))
    assert len(opposing.last_diagnostics["weights"]) == 3
    assert sum(opposing.last_diagnostics["weights"]) == 0.0
    keep = consensus_keep_mask(
        torch.tensor([1.0, 0.2, -0.4]),
        torch.tensor([True, True, True]),
        threshold=0.0,
        anchor=0,
    )
    assert keep.tolist() == [True, True, False]


def test_first_velocity_is_reused_and_bounded_scale_hits_the_endpoints():
    calls = {"n": 0}

    def denoise(x, time):
        del time
        calls["n"] += 1
        return torch.zeros_like(x)

    noise = torch.zeros(1, 4, 2)
    noise[:, :, 0] = 1.0
    seen = {}

    def hook(x_t, velocity, prior, mask):
        seen["velocity"] = velocity.detach().clone()
        seen["noise"] = x_t.detach().clone()
        return torch.ones_like(prior), mask

    integrated = integrate_noise_at_one(
        denoise,
        noise,
        torch.zeros_like(noise),
        4,
        beta=1.0,
        schedule="constant",
        on_first_velocity=hook,
    )
    assert calls["n"] == 4
    assert torch.equal(seen["noise"], noise)
    assert count_velocity_evaluations(4) == 4
    base = torch.full_like(noise, 3.0)
    untouched = guided_velocity(
        base, noise, torch.ones_like(noise), torch.tensor([0.5]), beta=1.0, schedule="early", memory_scale=0.0
    )
    assert torch.equal(untouched, base)
    full = guided_velocity(
        base, noise, torch.ones_like(noise), torch.tensor([0.5]), beta=1.0, schedule="early", memory_scale=1.0
    )
    existing = guided_velocity(
        base, noise, torch.ones_like(noise), torch.tensor([0.5]), beta=1.0, schedule="early"
    )
    assert torch.allclose(full, existing)
    time = torch.tensor([1.0, 0.25])
    mask = torch.tensor([[1.0], [0.0]])
    scaled = bounded_prior_weight(time, mask, 0.5, 1.0)
    assert torch.allclose(scaled, steering_prior_weight(time, mask, 0.5))
    assert torch.equal(bounded_prior_weight(time, mask, 0.5, 0.0), torch.zeros(2, 1))
    assert float(bounded_prior_weight(torch.tensor([1.0]), torch.tensor([[1.0]]), 2.0, 0.25)) == 0.25
    assert integrated.shape == noise.shape


def test_asymmetric_encoder_shapes_and_hard_negative_split():
    model = AsymmetricCompressor(query_steps=16, memory_steps=5, scene_dim=8, embed_dim=4)
    scene = torch.randn(2, 8)
    query_actions = torch.randn(2, 16, 4)
    memory_actions = torch.randn(2, 5, 4)
    query = model.encode_query(scene, query_actions)
    memory = model.encode_memory(scene, memory_actions)
    assert query.shape == (2, 4)
    assert memory.shape == (2, 4)
    assert torch.allclose(query.norm(dim=-1), torch.ones(2), atol=1e-5)
    query_ids = {id(parameter) for parameter in model.query_encoder.parameters()}
    memory_ids = {id(parameter) for parameter in model.memory_encoder.parameters()}
    assert query_ids.isdisjoint(memory_ids)
    tasks = ["a", "a", "b"]
    episodes = ["e0", "e1", "e2"]
    allowed = cross_task_pair_mask(tasks, episodes)
    assert allowed.tolist() == [
        [False, False, True],
        [False, False, True],
        [True, True, False],
    ]
    cosine = torch.tensor([0.99, 0.9, 0.2, 0.8])
    distance = torch.tensor([0.05, 1.5, 1.5, 0.04])
    keep = torch.tensor([True, True, True, True])
    picked = select_hard_negatives(cosine, distance, keep, shortlist=3, n_negatives=1, min_distance=1.0)
    assert picked.tolist() == [1]
    assert_disjoint_ids(["e0"], ["e9"], name="episode")
    try:
        assert_disjoint_ids(["e0"], ["e0"], name="episode")
    except ValueError:
        pass
    else:
        raise AssertionError("overlapping evaluation ids were accepted")
    loss = pairwise_ranking_loss(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0]), 0.2)
    assert abs(float(loss) - 0.6) < 1e-6
    distances = torch.tensor([[0.0, 1.0, 0.1], [1.0, 0.0, 0.1], [0.1, 0.1, 0.0]])
    objective = cross_encoder_contrastive_loss(
        torch.nn.functional.normalize(torch.eye(3), dim=-1),
        torch.nn.functional.normalize(torch.eye(3), dim=-1),
        distances,
        allowed,
        tau_z=0.2,
        tau_a=0.5,
    )
    assert torch.isfinite(objective)
    scores = combined_retrieval_score(
        torch.tensor([0.2, 0.9]),
        {
            "l2": torch.tensor([2.0, 0.1]),
            "direction": torch.tensor([float("nan"), 1.0]),
            "direction_valid": torch.tensor([False, True]),
            "displacement": torch.tensor([0.4, 0.0]),
        },
        _stats(),
        signal_preset("cosine_l2")["lambdas"],
        use_cosine=True,
    )
    assert torch.isfinite(scores).all()
    assert float(scores[1]) > float(scores[0])


def test_diagnostic_rng_does_not_change_the_rollout_stream():
    torch.manual_seed(3)
    expected = torch.randn(4)
    torch.manual_seed(3)

    def draw_extra():
        torch.randn(8)
        return torch.zeros(1)

    preserve_global_rng(draw_extra)
    assert torch.equal(torch.randn(4), expected)


def test_realistic_union_selection_does_not_use_a_privileged_distance():
    signals = {
        "l2": torch.tensor([0.2, 0.9, 0.4]),
        "direction": torch.tensor([0.1, 0.95, float("nan")]),
    }
    assert select_union_member(signals, "l2") == 0
    assert select_union_member(signals, "direction") == 1
    undefined = {
        "l2": torch.tensor([0.4, 0.2]),
        "direction": torch.tensor([float("nan"), float("nan")]),
    }
    assert select_union_member(undefined, "direction") == 1


def test_union_row_selects_the_expert_match_outside_the_visual_list():
    bank = torch.zeros(3, 5, 4)
    bank[1, :, 0] = 1.0
    bank[2, :, 1] = 1.0
    query = bank[2]
    index, distance, local = best_union_row(query, bank, torch.tensor([0, 1, 2]))
    assert index == 2 and local == 2 and distance < 1e-5
    missed = best_union_row(query, bank, torch.tensor([0, 1]))
    assert missed[0] != 2
    assert missed[1] > distance


def test_steering_prefix_and_dtw_definitions_agree():
    mask = temporal_mask_values(50, 5, "hard")
    assert torch.equal(mask[:5], torch.ones(5))
    assert torch.equal(mask[5:], torch.zeros(45))
    weight = bounded_prior_weight(torch.tensor([0.4]), mask.unsqueeze(-1), 0.5, 0.5)
    assert float(weight[0]) == torch.tensor(0.4).pow(0.5).mul(0.5).item()
    assert float(weight[5]) == 0.0
    left = torch.tensor([[[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
    right = torch.tensor([[[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]])
    assert torch.allclose(dtw_distances(left, right)[0, 0], paired_dtw(left, right)[0])


def test_action_path_retrieves_the_matching_direction_and_dedupes():
    mean = torch.zeros(4)
    std = torch.ones(4)
    actions = torch.zeros(4, 5, 4)
    actions[0, :, 0] = 1.0
    actions[1, :, 1] = 1.0
    actions[2] = 0
    displacement = net_command_displacement(actions, mean, std, horizon=5)
    allowed = torch.tensor([True, True, True, False])
    chosen = direction_candidate_indices(displacement[0], displacement, allowed, 2)
    assert chosen["mode"] == "direction"
    assert int(chosen["index"][0]) == 0
    still = direction_candidate_indices(torch.zeros(3), displacement, allowed, 2)
    assert still["mode"] == "stationary"
    assert still["index"].tolist() == [2]
    merged = union_candidate_records(
        [
            ("visual", torch.tensor([1, 0]), torch.tensor([0.9, 0.8])),
            ("action", torch.tensor([0, 2]), torch.tensor([0.7, 0.6])),
        ]
    )
    assert merged["index"] == [1, 0, 2]
    assert merged["source"] == ["visual", "visual", "action"]
    development = [f"ep-{index}" for index in range(100)]
    assert select_episode_slice(development, 0, 30)[-1] == "ep-29"
    assert select_episode_slice(development, 30, 30)[0] == "ep-30"
    assert select_episode_slice(development, 30, 30)[-1] == "ep-59"


def test_distilled_reranker_overrides_the_visual_top1():
    from robot_memory.oracle_selector import CandidateScorer, DistilledReranker, selector_features

    mean = torch.zeros(4)
    std = torch.ones(4)
    chunks = torch.zeros(2, 6, 4)
    chunks[0, :, 0] = 1.0
    chunks[1, :, 0] = -1.0
    estimate = torch.zeros(6, 4)
    estimate[:, 0] = 1.0
    signals = prefix_signals(estimate, chunks, mean, std, horizon=5)
    features = selector_features(torch.tensor([0.2, 0.9]), signals)
    assert features.shape == (2, 8)
    assert float(features[0, 3]) < float(features[1, 3])

    class _LowL2(CandidateScorer):
        def forward(self, values):
            return -values[:, 3]

    class _Retriever:
        def __init__(self):
            self.action_chunks = chunks
            self.embeddings = torch.eye(2)
            self.task_ids = ["a", "b"]
            self.episode_ids = ["e0", "e1"]

        def rank(self, embedding, k):
            del embedding, k
            return torch.tensor([1, 0]), torch.tensor([0.9, 0.2])

    reranker = DistilledReranker(_Retriever(), _LowL2(), mean, std, horizon=5, candidate_m=2)
    assert torch.allclose(reranker.retrieve(torch.ones(4))[:, 0], -torch.ones(6))
    chosen = reranker.rerank_clean_action(estimate)
    assert chosen is not None
    assert torch.allclose(chosen[:, 0], torch.ones(6))
    assert reranker.last_diagnostics["selected_index"] == 0


def test_blend_weights_reject_a_partial_sum():
    chunks = torch.zeros(2, 2, 4)
    try:
        blend_action_chunks(chunks, torch.tensor([0.2, 0.2]))
    except ValueError:
        return
    raise AssertionError("weights that do not sum to one were accepted")
