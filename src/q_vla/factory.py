def initialization_model_config(config):
    from dataclasses import replace

    from .config import VLAConfig

    options = config["model"]
    if "architecture" in options:
        if "config" in options:
            raise ValueError("choose model.config OR model.architecture, not both")
        base = VLAConfig.from_mapping(options["architecture"])
    else:
        base = VLAConfig.load(options["config"])
    return replace(
        base, **{key: options[key] for key in ("action_rope", "text_conditioning") if key in options}
    )


def training_model_config(config):
    from dataclasses import replace

    from .checkpoints.schema import parameter_shapes

    base = initialization_model_config(config)
    options = config["training"]
    length = options.get("action_horizon", base.action_horizon)
    if type(length) is not int or length <= 0:
        raise ValueError("training.action_horizon must be a positive integer")
    result = replace(
        base,
        action_horizon=length,
        compute_dtype=options.get("compute_dtype", base.compute_dtype),
        loss_reduction=options.get("loss_reduction", base.loss_reduction),
        timestep_loss_weighting=options.get("timestep_loss_weighting", base.timestep_loss_weighting),
        action_padding_attention=options.get("action_padding_attention", base.action_padding_attention),
    )
    if parameter_shapes(result) != parameter_shapes(base):
        raise ValueError("training horizon changes initialization parameter shapes")
    if "remat_modules" in options:
        result = replace(result, remat_modules=tuple(options["remat_modules"]))
    if "timestep_sampling" in options:
        from .timestep_sampling import TimestepSamplingConfig

        result = replace(
            result,
            training_timestep_sampling=TimestepSamplingConfig.from_mapping(
                options["timestep_sampling"]
            ),
        )
    return result
