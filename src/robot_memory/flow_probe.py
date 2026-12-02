"""Observe SmolVLA replan latency and flow calls without changing its RNG."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
from inspect import unwrap
from math import isfinite
from sys import modules
from time import perf_counter
from unittest.mock import patch


class FlowProbe:
    def __init__(self, runtime, steps, *, audit=False, retrieval_timer=None):
        self.runtime = runtime
        self.steps = steps
        self.audit = audit
        self.retrieval_timer = retrieval_timer
        self.plans = []
        self.environment_reset_seconds = 0.
        self.environment_step_seconds = 0.
        self.peak_cuda_allocated_bytes = None

    @contextmanager
    def observe(self, rollout):
        import numpy as np

        policy = self.runtime["policy"]
        env = self.runtime["env"]
        model = policy.model
        torch = self.runtime["torch"]
        device = torch.device(self.runtime["device"])
        sample = model.sample_actions
        denoise = model.denoise_step
        noise = model.sample_noise
        forward = model.vlm_with_expert.forward
        select = policy.select_action
        module = modules[unwrap(rollout).__module__]
        preprocess = module.preprocess_observation
        reset = env.reset
        step = env.step
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            stream = torch.cuda.current_stream(device)
            denoise_events = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in range(self.steps)
            ]
            # Materialize events before the timing boundary, including the first timed replan.
            for pair in denoise_events:
                for event in pair:
                    event.record(stream)
        plan = None
        started = None

        def synchronize():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elif device.type == "mps":
                torch.mps.synchronize()

        def begin(observation):
            nonlocal started
            if not policy._queues["action"]:
                synchronize()
                started = perf_counter()
            return preprocess(observation)

        def reset_env(*args, **kwargs):
            start = perf_counter()
            result = reset(*args, **kwargs)
            self.environment_reset_seconds += perf_counter() - start
            return result

        def step_env(action):
            if not np.isfinite(action).all():
                raise FloatingPointError("Policy produced a non-finite environment action")
            start = perf_counter()
            result = step(action)
            self.environment_step_seconds += perf_counter() - start
            if not np.isfinite(result[1]).all():
                raise FloatingPointError("Environment produced a non-finite reward")
            return result

        def draw(*args, **kwargs):
            value = noise(*args, **kwargs)
            plan["noise_draws"] += 1
            placed_on_requested_device = value.device.type == device.type and (
                device.index is None or value.device.index == device.index
            )
            if value.dtype != torch.float32 or not placed_on_requested_device:
                raise RuntimeError(f"Unexpected SmolVLA noise placement: {value.dtype} on {value.device}")
            if self.audit:
                plan["noise"] = value.detach()
            return value

        def velocity(*args, **kwargs):
            index = plan["denoiser_calls"]
            if index >= self.steps:
                raise RuntimeError(f"SmolVLA exceeded the denoiser budget of {self.steps}")
            plan["denoiser_calls"] += 1
            if self.audit or not self.plans:
                plan["times"].append(kwargs["timestep"].detach())
            if device.type == "cuda":
                start, end = denoise_events[index]
                start.record(stream)
                result = denoise(*args, **kwargs)
                end.record(stream)
                return result
            if device.type == "cpu":
                start = perf_counter()
                result = denoise(*args, **kwargs)
                plan["denoise_seconds"] += perf_counter() - start
                return result
            return denoise(*args, **kwargs)

        def backbone(*args, **kwargs):
            plan["backbone_calls"] += 1
            if kwargs["inputs_embeds"][0] is not None:
                plan["prefix_calls"] += 1
            return forward(*args, **kwargs)

        def sample_chunk(*args, **kwargs):
            nonlocal plan
            if policy.training or not torch.is_inference_mode_enabled():
                raise RuntimeError("SmolVLA replan must run in evaluation and inference mode")
            if device.type == "cuda" and torch.is_autocast_enabled():
                raise RuntimeError("The benchmark evaluator does not use CUDA autocast")
            plan = dict(
                noise_draws=0, denoiser_calls=0, backbone_calls=0, prefix_calls=0,
                times=[], denoise_seconds=0.,
            )
            chunk = sample(*args, **kwargs)
            plan["chunk"] = chunk
            return chunk

        def select_action(*args, **kwargs):
            nonlocal started, plan
            result = select(*args, **kwargs)
            if plan is not None:
                synchronize()
                if started is None:
                    raise RuntimeError("No observation timing boundary for replan")
                plan["inference_seconds"] = perf_counter() - started
                # Validate every predicted action, even the unused suffix, after stopping the timer.
                if not torch.isfinite(plan.pop("chunk")).all().item():
                    raise FloatingPointError("SmolVLA produced a non-finite action chunk")
                if plan["noise_draws"] != 1 or plan["denoiser_calls"] != self.steps:
                    raise RuntimeError(f"Unexpected flow budget or noise draws at replan {len(self.plans)}")
                plan["extra_backbone_calls"] = (
                    plan["backbone_calls"] - plan["prefix_calls"] - plan["denoiser_calls"]
                )
                if plan["prefix_calls"] != 1 or plan["extra_backbone_calls"] != 0:
                    raise RuntimeError(f"Unexpected SmolVLA backbone calls at replan {len(self.plans)}: {plan}")
                if device.type == "cuda":
                    plan["denoise_seconds"] = sum(start.elapsed_time(end) for start, end in denoise_events) / 1000
                elif device.type != "cpu":
                    plan["denoise_seconds"] = None
                if self.retrieval_timer is not None:
                    plan["retrieval_seconds"] = self.retrieval_timer()
                    if not isfinite(plan["retrieval_seconds"]) or plan["retrieval_seconds"] < 0:
                        raise RuntimeError("Invalid memory retrieval timing")
                if self.audit:
                    initial_noise = plan.pop("noise").cpu().contiguous()
                    noise_bytes = bytes(initial_noise.view(torch.uint8).flatten().tolist())
                    plan["noise_sha256"] = sha256(noise_bytes).hexdigest()
                if plan["times"]:
                    plan["times"] = torch.stack(plan["times"]).flatten().cpu().tolist()
                    expected = torch.tensor([1 + i * (-1 / self.steps) for i in range(self.steps)])
                    torch.testing.assert_close(torch.tensor(plan["times"]), expected, rtol=0, atol=1e-7)
                else:
                    del plan["times"]
                self.plans.append(plan)
                plan = None
            started = None
            return result

        with ExitStack() as stack:
            # Patch the rollout's original import so timing starts at raw observation conversion.
            stack.enter_context(patch.object(module, "preprocess_observation", begin))
            stack.enter_context(patch.object(env, "reset", reset_env))
            stack.enter_context(patch.object(env, "step", step_env))
            stack.enter_context(patch.object(policy, "select_action", select_action))
            stack.enter_context(patch.object(model, "sample_actions", sample_chunk))
            stack.enter_context(patch.object(model, "sample_noise", draw))
            stack.enter_context(patch.object(model, "denoise_step", velocity))
            stack.enter_context(patch.object(model.vlm_with_expert, "forward", backbone))
            yield
        if not self.plans:
            raise RuntimeError("No SmolVLA replans were observed")
        if device.type == "cuda":
            self.peak_cuda_allocated_bytes = torch.cuda.max_memory_allocated(device)
