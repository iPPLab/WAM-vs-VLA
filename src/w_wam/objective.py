import jax
import jax.numpy as jnp

from comparison import flow_match as flow


def draws(keys, latent_shape, action_shape, config, *, distribution="training"):
    if distribution not in ("training", "uniform"):
        raise ValueError("unknown validation timestep distribution")

    def draw(raw):
        tv, ta, nv, na = jax.random.split(jax.random.wrap_key_data(raw), 4)
        vs = config.video_scheduler.train_shift if distribution == "training" else 1.0
        acs = config.action_scheduler.train_shift if distribution == "training" else 1.0
        return (
            flow.sample_training_t(tv, 1, vs, 1000)[0],
            flow.sample_training_t(ta, 1, acs, 1000)[0],
            jax.random.normal(nv, latent_shape),
            jax.random.normal(na, action_shape),
        )

    return jax.vmap(draw)(keys)


def loss_details(model, batch, *, distribution="training"):
    raw = {k: v for k, v in batch.items() if k not in ("sample_weight", "rng_data")}
    inputs = model.build_inputs(raw)
    tv, ta, nv, na = draws(
        batch["rng_data"],
        inputs.latents.shape[1:],
        inputs.action.shape[1:],
        model.config,
        distribution=distribution,
    )
    z = flow.add_noise(inputs.latents, nv, tv, 1000).at[:, :, 0].set(inputs.latents[:, :, 0])
    a = flow.add_noise(inputs.action, na, ta, 1000)
    pv, pa = model.predict(z, a, tv, ta, inputs.context, inputs.context_mask)
    ev = (pv.astype(jnp.float32) - (nv - inputs.latents).astype(jnp.float32))[:, :, 1:] ** 2
    ea = (pa.astype(jnp.float32) - (na - inputs.action).astype(jnp.float32)) ** 2
    va = ~inputs.action_is_pad
    vi = ~jnp.all(inputs.image_is_pad[:, 1:].reshape(inputs.latents.shape[0], -1, 4), axis=-1)
    acount = va.sum(1) * ea.shape[-1]
    vcount = vi.sum(1) * ev.shape[1] * ev.shape[3] * ev.shape[4]
    asum = (ea * va[:, :, None]).sum((1, 2))
    vsum = (ev * vi[:, None, :, None, None]).sum((1, 2, 3, 4))
    action = asum / jnp.maximum(acount, 1)
    video = vsum / jnp.maximum(vcount, 1)
    weighted_action = action * flow.training_weight(ta)
    weighted_video = video * flow.training_weight(tv)
    weights = batch["sample_weight"]
    total = (
        model.config.loss.lambda_action * weighted_action
        + model.config.loss.lambda_video * weighted_video
    )
    return dict(
        loss_sum=jnp.sum(total * weights),
        count=weights.sum(),
        action=action,
        video=video,
        weighted_action=weighted_action,
        weighted_video=weighted_video,
        action_error_sum=asum,
        action_count=acount,
        video_error_sum=vsum,
        video_count=vcount,
        t_action=ta / 1000,
        t_video=tv / 1000,
        sample_weight=weights,
    )


def loss(model, batch):
    d = loss_details(model, batch)
    return d["loss_sum"] / jnp.maximum(d["count"], 1)
