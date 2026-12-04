import torch

from robot_memory.flow_steering import (
    action_chunk,
    cosine_gamma_exponent,
    guided_velocity,
    integrate_noise_at_one,
    similarity_steering_beta,
)


def test_constant_full_steering_lands_on_the_prior():
    torch.manual_seed(0)
    prior = torch.randn(2, 6, 4)
    noise = torch.randn(2, 6, 4)

    def denoise(x, _time):
        return torch.randn_like(x)

    cleaned = integrate_noise_at_one(
        denoise, noise, prior, num_steps=10, beta=1.0, schedule="constant"
    )
    assert torch.allclose(cleaned, prior, atol=1e-5)


def test_schedule_holder_replaces_the_schedule_after_the_first_velocity():
    noise = torch.zeros(1, 4, 1)
    prior = torch.ones(1, 4, 1)

    def denoise(x, _time):
        return torch.zeros_like(x)

    holder = ["pow:4.00000000"]

    def hook(x_t, _v_base, current, mask):
        holder[0] = "constant"
        return current, mask

    updated = integrate_noise_at_one(
        denoise,
        noise,
        prior,
        num_steps=4,
        beta=1.0,
        schedule="pow:4.00000000",
        on_first_velocity=hook,
        schedule_holder=holder,
    )
    constant = integrate_noise_at_one(
        denoise, noise, prior, num_steps=4, beta=1.0, schedule="constant"
    )
    powered = integrate_noise_at_one(
        denoise, noise, prior, num_steps=4, beta=1.0, schedule="pow:4.00000000"
    )
    assert holder == ["constant"]
    assert torch.allclose(updated, constant, atol=1e-5)
    assert not torch.allclose(updated, powered, atol=1e-5)


def test_zero_beta_ignores_the_prior():
    noise = torch.zeros(1, 3, 2)
    prior = torch.ones(1, 3, 2)

    def denoise(x, _time):
        return torch.ones_like(x)

    guided = integrate_noise_at_one(
        denoise, noise, prior, num_steps=4, beta=0.0, schedule="constant"
    )
    unguided = integrate_noise_at_one(
        denoise, noise, prior, num_steps=4, beta=0.0, schedule="early"
    )
    assert torch.allclose(guided, unguided)
    assert not torch.allclose(guided, prior)


def test_early_schedule_scales_gamma_by_time():
    x_t = torch.zeros(1, 1, 1)
    prior = torch.ones(1, 1, 1)
    v_base = torch.zeros(1, 1, 1)
    time = torch.tensor([0.5])
    mixed = guided_velocity(v_base, x_t, prior, time, beta=1.0, schedule="early")
    # gamma = 0.5, v_c = (0 - 1) / 0.5 = -2, so v = 0.5 * -2 = -1
    assert torch.allclose(mixed, torch.full_like(mixed, -1.0))


def test_sqrt_schedule_lies_between_linear_and_constant():
    x_t = torch.zeros(1, 1, 1)
    prior = torch.ones(1, 1, 1)
    v_base = torch.zeros(1, 1, 1)
    time = torch.tensor([0.25])
    kwargs = {"v_base": v_base, "x_t": x_t, "prior": prior, "time": time, "beta": 1.0}
    square = guided_velocity(**kwargs, schedule="square")
    early = guided_velocity(**kwargs, schedule="early")
    sqrt = guided_velocity(**kwargs, schedule="sqrt")
    constant = guided_velocity(**kwargs, schedule="constant")
    # v_c = -4. gamma is 0.0625, 0.25, 0.5, and 1, so the mix is -0.25, -1, -2, and -4.
    assert torch.allclose(square, torch.full_like(square, -0.25))
    assert torch.allclose(early, torch.full_like(early, -1.0))
    assert torch.allclose(sqrt, torch.full_like(sqrt, -2.0))
    assert torch.allclose(constant, torch.full_like(constant, -4.0))


def test_power_schedule_keeps_more_gamma_as_the_exponent_falls():
    from robot_memory.flow_steering import steering_strength

    time = torch.tensor([0.25])
    # For t in (0, 1), a smaller positive exponent stays closer to 1.
    sqrt = steering_strength(time, "sqrt")
    mild = steering_strength(time, "pow:0.4")
    strong = steering_strength(time, "pow:0.1")
    assert torch.allclose(sqrt, time.sqrt())
    assert torch.allclose(mild, time.pow(0.4))
    assert float(sqrt) < float(mild) < float(strong) < 1.0


def test_cosine_gamma_matches_square_at_one_and_linear_at_zero():
    x_t = torch.zeros(1, 1, 1)
    prior = torch.ones(1, 1, 1)
    v_base = torch.zeros(1, 1, 1)
    time = torch.tensor([0.25])
    kwargs = {"v_base": v_base, "x_t": x_t, "prior": prior, "time": time, "beta": 1.0, "schedule": "constant"}
    confident = guided_velocity(**kwargs, cosine=1.0)
    unsure = guided_velocity(**kwargs, cosine=0.0)
    negative = guided_velocity(**kwargs, cosine=-0.3)
    square = guided_velocity(v_base, x_t, prior, time, beta=1.0, schedule="square")
    early = guided_velocity(v_base, x_t, prior, time, beta=1.0, schedule="early")
    # v_c = -4. gamma(0.25) is 0.25^2 = 0.0625 when cosine is 1, and 0.25 when cosine is 0.
    assert cosine_gamma_exponent(1.0) == 2.0
    assert cosine_gamma_exponent(-0.3) == 1.0
    assert torch.allclose(confident, square)
    assert torch.allclose(unsure, early)
    assert torch.allclose(negative, early)


def test_similarity_beta_is_the_positive_part_of_the_retrieved_cosine():
    assert similarity_steering_beta(0.87) == 0.87
    assert similarity_steering_beta(0.0) == 0.0
    assert similarity_steering_beta(-0.4) == 0.0


def test_masked_gamma_leaves_the_tail_on_the_base_field():
    x_t = torch.zeros(1, 4, 1)
    prior = torch.ones(1, 4, 1)
    v_base = torch.full((1, 4, 1), 3.0)
    time = torch.tensor([0.5])
    mask = torch.tensor([[[1.0], [1.0], [0.0], [0.0]]])
    mixed = guided_velocity(v_base, x_t, prior, time, beta=1.0, schedule="early", mask=mask)
    # gamma = 0.5 on the prefix. v_c = (0 - 1) / 0.5 = -2.
    # v = 0.5 * 3 + 0.5 * -2 = 0.5. The tail has gamma 0, so it stays on v_base.
    assert torch.allclose(mixed[:, :2], torch.full((1, 2, 1), 0.5))
    assert torch.allclose(mixed[:, 2:], v_base[:, 2:])


def test_constant_prefix_steering_lands_on_the_stored_prefix_only():
    torch.manual_seed(0)
    noise = torch.randn(2, 6, 4)
    full = torch.randn(2, 6, 4)
    short = full[:, :2].contiguous()

    def denoise(x, _time):
        return torch.zeros_like(x)

    from_full = integrate_noise_at_one(
        denoise, noise, full, num_steps=8, beta=1.0, schedule="constant", steer_steps=2
    )
    from_short = integrate_noise_at_one(
        denoise, noise, short, num_steps=8, beta=1.0, schedule="constant"
    )
    assert torch.allclose(from_full[:, :2], full[:, :2], atol=1e-5)
    assert torch.allclose(from_full[:, 2:], noise[:, 2:], atol=1e-5)
    assert torch.allclose(from_full, from_short, atol=1e-5)


def test_full_horizon_mask_matches_unmasked_steering():
    torch.manual_seed(1)
    noise = torch.randn(1, 5, 2)
    prior = torch.randn(1, 5, 2)

    def denoise(x, _time):
        return x * 0.1

    masked = integrate_noise_at_one(
        denoise, noise, prior, num_steps=6, beta=0.7, schedule="sqrt", steer_steps=5
    )
    plain = integrate_noise_at_one(denoise, noise, prior, num_steps=6, beta=0.7, schedule="sqrt")
    assert torch.allclose(masked, plain, atol=1e-5)


def test_action_chunk_repeats_the_last_action():
    actions = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    chunk = action_chunk(actions, start=2, chunk_size=4)
    assert torch.equal(chunk[0], actions[2])
    assert torch.equal(chunk[1], actions[2])
    assert torch.equal(chunk[-1], actions[2])


def test_steer_time_min_matches_unsteered_velocity_at_and_below_cutoff():
    x_t = torch.zeros(1, 2, 1)
    prior = torch.ones(1, 2, 1)
    v_base = torch.full((1, 2, 1), 3.0)
    late = guided_velocity(
        v_base, x_t, prior, torch.tensor([0.2]), beta=1.0, schedule="constant", steer_time_min=0.2
    )
    earlier = guided_velocity(
        v_base, x_t, prior, torch.tensor([0.3]), beta=1.0, schedule="constant", steer_time_min=0.2
    )
    assert torch.allclose(late, v_base)
    assert not torch.allclose(earlier, v_base)


def test_steer_time_min_leaves_the_last_two_euler_evals_unsteered():
    noise = torch.zeros(1, 4, 1)
    prior = torch.ones(1, 4, 1)
    times = []

    def denoise(x, time):
        times.append(round(float(time[0]), 5))
        return torch.zeros_like(x)

    guided = integrate_noise_at_one(
        denoise, noise, prior, num_steps=10, beta=1.0, schedule="constant", steer_time_min=0.2
    )
    unguided = integrate_noise_at_one(denoise, noise, prior, num_steps=10, beta=0.0, schedule="constant")
    full = integrate_noise_at_one(denoise, noise, prior, num_steps=10, beta=1.0, schedule="constant")
    assert times[:10] == [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    assert not torch.allclose(guided, full)
    assert not torch.allclose(guided, unguided)


def test_steer_time_min_one_tenth_unsteers_only_the_last_euler_eval():
    x_t = torch.zeros(1, 2, 1)
    prior = torch.ones(1, 2, 1)
    v_base = torch.full((1, 2, 1), 3.0)
    last = guided_velocity(
        v_base, x_t, prior, torch.tensor([0.1]), beta=1.0, schedule="constant", steer_time_min=0.1
    )
    previous = guided_velocity(
        v_base, x_t, prior, torch.tensor([0.2]), beta=1.0, schedule="constant", steer_time_min=0.1
    )
    assert torch.allclose(last, v_base)
    assert not torch.allclose(previous, v_base)


def test_rts_init_takes_six_unsteered_steps_from_t0():
    from robot_memory.retrieve_then_steer import expected_euler_steps, integrate_from_start_time, mix_start_state

    noise = torch.zeros(1, 3, 1)
    prior = torch.ones(1, 3, 1)
    start = mix_start_state(prior, noise, 0.6)
    assert torch.allclose(start, torch.full_like(start, 0.4))
    times = []

    def denoise(x, time):
        times.append(round(float(time[0]), 5))
        return torch.zeros_like(x)

    actions, steps = integrate_from_start_time(denoise, start, 0.6, 10)
    assert steps == expected_euler_steps(0.6, 10) == 6
    assert times == [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    assert torch.allclose(actions, start)
