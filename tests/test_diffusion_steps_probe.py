"""Exercise the pinned Euler helper and real last-H steering on a CPU fixture."""

from collections import deque
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from robot_memory.flow_probe import FlowProbe
from robot_memory.retrieved_steering import CosineRetriever, RetrievedActionSteerer


def preprocess_observation(observation):
    return observation


def _rollout(policy, env, seed, *, steps=21):
    policy.reset()
    state = env.reset(seed=[seed], options={"new_rollout": True})
    for _ in range(steps):
        state = preprocess_observation(state)
        with torch.inference_mode():
            action = policy.select_action(state)
        state, *_ = env.step(action.numpy())


class _Env:
    def reset(self, *, seed, options):
        self.reset_seed = seed
        self.steps = 0
        self.actions = []
        return torch.ones((1, 4))

    def step(self, action):
        self.steps += 1
        self.actions.append(action.copy())
        return torch.ones((1, 4)), np.zeros(1), None, None, {}


class _Backbone:
    def forward(self, *, inputs_embeds):
        return inputs_embeds


class _Model:
    def __init__(self, budget, flow):
        self.config = SimpleNamespace(num_steps=budget, chunk_size=50, max_action_dim=4)
        self.vlm_with_expert = _Backbone()
        self.sample_noise = flow.sample_noise
        self.flow = flow
        self.invalid = False

    def _rtc_enabled(self):
        return False

    def denoise_step(self, *, x_t, timestep, **kwargs):
        self.vlm_with_expert.forward(inputs_embeds=[None, x_t])
        return torch.full_like(x_t, float("nan") if self.invalid else 0.5)

    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state):
        noise = self.sample_noise((1, 50, 4), state.device)
        self.vlm_with_expert.forward(inputs_embeds=[state, None])
        return self.flow.euler_integrate(
            lambda x, t: self.denoise_step(x_t=x, timestep=t), noise, self.config.num_steps,
        )


class _Policy(torch.nn.Module):
    def __init__(self, budget, flow):
        super().__init__()
        self.register_parameter("dummy", torch.nn.Parameter(torch.zeros(1), requires_grad=False))
        self.model = _Model(budget, flow)
        self.reset()

    def reset(self):
        self._queues = {"action": deque(maxlen=20)}

    def select_action(self, state):
        queue = self._queues["action"]
        if not queue:
            chunk = self.model.sample_actions(None, None, None, None, state)
            queue.extend(chunk[0, :20].unsqueeze(1))
        return queue.popleft()


def _prefix_stub(model, *args):
    model.vlm_with_expert.forward(inputs_embeds=[args[-1], None])
    return object(), torch.ones((1, 1), dtype=torch.bool), torch.ones((1, 2))


class FlowProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Isolate the real pinned sampler from LeRobot's full optional GPU stack.
        source = Path(__file__).resolve().parents[1]
        source /= "third_party/lerobot/src/lerobot/policies/common/flow_matching.py"
        if not source.is_file():
            raise unittest.SkipTest("Initialize the pinned LeRobot submodule for the sampler check")
        spec = spec_from_file_location("_pinned_lerobot_flow_matching", source)
        cls.flow = module_from_spec(spec)
        spec.loader.exec_module(cls.flow)

    def test_budgets_paired_noise_one_step_and_reset(self):
        condition_hashes = []
        for budget in (10, 8, 6, 4, 1):
            for memory in (False, True):
                with self.subTest(budget=budget, memory=memory):
                    policy = _Policy(budget, self.flow).eval()
                    env = _Env()
                    runtime = {"policy": policy, "env": env, "torch": torch, "device": "cpu"}
                    retriever = CosineRetriever(torch.ones((1, 2)), torch.ones((1, 50, 4)))
                    steerer = RetrievedActionSteerer(
                        policy, torch.nn.Identity(), "last_h", retriever,
                        beta=1.0, schedule="pow:0.5", steer_steps=25,
                        schedule_from_cosine=lambda cosine: 0.5,
                    )
                    manager = steerer if memory else nullcontext()
                    retriever_timer = (lambda: steerer._retrieval_s) if memory else None
                    with patch("robot_memory.kv_cache.pooled_prefix_output", _prefix_stub), manager:
                        for _ in range(2):
                            probe = FlowProbe(runtime, budget, audit=True, retrieval_timer=retriever_timer)
                            torch.manual_seed(7)
                            with probe.observe(_rollout):
                                _rollout(policy, env, seed=7)
                            self.assertEqual(env.reset_seed, [7])
                            self.assertEqual(env.steps, 21)
                            self.assertEqual(len(probe.plans), 2)
                            self.assertGreater(probe.environment_reset_seconds, 0)
                            self.assertGreater(probe.environment_step_seconds, 0)
                            for plan in probe.plans:
                                self.assertEqual(plan["noise_draws"], 1)
                                self.assertEqual(plan["denoiser_calls"], budget)
                                self.assertEqual(plan["prefix_calls"], 1)
                                self.assertEqual(plan["extra_backbone_calls"], 0)
                                self.assertGreater(plan["inference_seconds"], plan["denoise_seconds"])
                                if memory:
                                    self.assertGreater(plan["retrieval_seconds"], 0)
                            if memory:
                                self.assertEqual(steerer.n_chunks, 2)
                                self.assertEqual(len(steerer.retrieval_log), 2)
                                if budget == 1:
                                    np.testing.assert_allclose(env.actions[0], 1., atol=1e-6)
                            condition_hashes.append([p["noise_sha256"] for p in probe.plans])
        self.assertTrue(all(hashes == condition_hashes[0] for hashes in condition_hashes))
        self.assertNotEqual(*condition_hashes[0])

    def test_nonfinite_action_never_reaches_simulator(self):
        policy = _Policy(1, self.flow).eval()
        policy.model.invalid = True
        env = _Env()
        runtime = {"policy": policy, "env": env, "torch": torch, "device": "cpu"}
        probe = FlowProbe(runtime, 1)
        with self.assertRaisesRegex(FloatingPointError, "non-finite action chunk"):
            with probe.observe(_rollout):
                _rollout(policy, env, seed=7)
        self.assertEqual(env.steps, 0)
