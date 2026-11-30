"""Observe SmolVLA replan latency and flow calls without changing its RNG."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
from inspect import unwrap
from sys import modules
from time import perf_counter
from unittest.mock import patch


class FlowProbe:
    def __init__(self, runtime, steps, *, audit=False):
        self.runtime = runtime
        self.steps = steps
        self.audit = audit
        self.plans = []

    @contextmanager
    def observe(self, rollout):
        policy = self.runtime["policy"]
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

        def draw(*args, **kwargs):
            value = noise(*args, **kwargs)
            plan["noise_draws"] += 1
            if self.audit:
                plan["noise"] = value.detach()
            return value

        def velocity(*args, **kwargs):
            plan["denoiser_calls"] += 1
            if self.audit or not self.plans:
                plan["times"].append(kwargs["timestep"].detach())
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(torch.cuda.current_stream(device))
                result = denoise(*args, **kwargs)
                end.record(torch.cuda.current_stream(device))
                plan["denoise_events"].append((start, end))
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
            plan = dict(
                noise_draws=0, denoiser_calls=0, backbone_calls=0, prefix_calls=0,
                times=[], denoise_events=[], denoise_seconds=0.,
            )
            return sample(*args, **kwargs)

        def select_action(*args, **kwargs):
            nonlocal started, plan
            result = select(*args, **kwargs)
            if plan is not None:
                synchronize()
                if started is None:
                    raise RuntimeError("No observation timing boundary for replan")
                plan["inference_seconds"] = perf_counter() - started
                if plan["noise_draws"] != 1 or plan["denoiser_calls"] != self.steps:
                    raise RuntimeError(f"Unexpected flow budget or noise draws at replan {len(self.plans)}")
                plan["extra_backbone_calls"] = (
                    plan["backbone_calls"] - plan["prefix_calls"] - plan["denoiser_calls"]
                )
                events = plan.pop("denoise_events")
                if device.type == "cuda":
                    plan["denoise_seconds"] = sum(start.elapsed_time(end) for start, end in events) / 1000
                elif device.type != "cpu":
                    plan["denoise_seconds"] = None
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
            stack.enter_context(patch.object(policy, "select_action", select_action))
            stack.enter_context(patch.object(model, "sample_actions", sample_chunk))
            stack.enter_context(patch.object(model, "sample_noise", draw))
            stack.enter_context(patch.object(model, "denoise_step", velocity))
            stack.enter_context(patch.object(model.vlm_with_expert, "forward", backbone))
            yield
        if not self.plans:
            raise RuntimeError("No SmolVLA replans were observed")
