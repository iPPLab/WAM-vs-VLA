def parameter_shapes(c):
    result = {}

    def linear(name, inp, out, bias=True):
        result[name + ".weight"] = (out, inp)
        if bias:
            result[name + ".bias"] = (out,)

    def norm(name, width, bias=False):
        result[name + ".weight"] = (width,)
        if bias:
            result[name + ".bias"] = (width,)

    a, t, v = (c.action, c.text, c.vision)
    linear("state_proj", c.state_dim, t.hidden_size)
    result["language_model.embed_tokens.weight"] = (t.vocab_size, t.hidden_size)
    norm("language_model.norm", t.hidden_size)
    for i in range(t.num_hidden_layers):
        p = f"language_model.layers.{i}"
        norm(p + ".input_layernorm", t.hidden_size)
        norm(p + ".post_attention_layernorm", t.hidden_size)
        for proj, heads in (
            ("q", t.num_attention_heads),
            ("k", t.num_key_value_heads),
            ("v", t.num_key_value_heads),
        ):
            linear(p + f".self_attn.{proj}_proj", t.hidden_size, heads * t.head_dim, False)
        linear(p + ".self_attn.o_proj", t.num_attention_heads * t.head_dim, t.hidden_size, False)
        norm(p + ".self_attn.q_norm", t.head_dim)
        norm(p + ".self_attn.k_norm", t.head_dim)
        linear(p + ".mlp.gate_proj", t.hidden_size, t.intermediate_size, False)
        linear(p + ".mlp.up_proj", t.hidden_size, t.intermediate_size, False)
        linear(p + ".mlp.down_proj", t.intermediate_size, t.hidden_size, False)
    linear(
        "visual.patch_embed.proj",
        v.in_channels * v.temporal_patch_size * v.patch_size**2,
        v.hidden_size,
    )
    result["visual.pos_embed.weight"] = (v.num_position_embeddings, v.hidden_size)
    for i in range(v.depth):
        p = f"visual.blocks.{i}"
        norm(p + ".norm1", v.hidden_size, True)
        norm(p + ".norm2", v.hidden_size, True)
        linear(p + ".attn.qkv", v.hidden_size, 3 * v.hidden_size)
        linear(p + ".attn.proj", v.hidden_size, v.hidden_size)
        linear(p + ".mlp.linear_fc1", v.hidden_size, v.intermediate_size)
        linear(p + ".mlp.linear_fc2", v.intermediate_size, v.hidden_size)
    for p, post in [("visual.merger", False)] + [
        (f"visual.deepstack_merger_list.{i}", True) for i in range(len(v.deepstack_visual_indexes))
    ]:
        merged = v.hidden_size * v.spatial_merge_size**2
        norm(p + ".norm", merged if post else v.hidden_size, True)
        linear(p + ".linear_fc1", merged, merged)
        linear(p + ".linear_fc2", merged, t.hidden_size)
    p = "action_expert"
    linear(p + ".action_encoder", c.action_dim, a.hidden_dim)
    linear(p + ".head", a.hidden_dim, c.action_dim)
    linear(p + ".time_embedding.0", a.freq_dim, a.hidden_dim)
    linear(p + ".time_embedding.2", a.hidden_dim, a.hidden_dim)
    linear(p + ".time_projection.1", a.hidden_dim, 6 * a.hidden_dim)
    for i in range(a.num_layers):
        p = f"action_expert.blocks.{i}"
        result[p + ".modulation"] = (1, 6, a.hidden_dim)
        linear(p + ".ffn.0", a.hidden_dim, a.ffn_dim)
        linear(p + ".ffn.2", a.ffn_dim, a.hidden_dim)
        for attn in ("self_attn",):
            width = a.num_heads * a.attn_head_dim
            for proj in ("q", "k", "v"):
                linear(p + f".{attn}.{proj}", a.hidden_dim, width)
            linear(p + f".{attn}.o", width, a.hidden_dim)
            norm(p + f".{attn}.norm_q", width)
            norm(p + f".{attn}.norm_k", width)
    return result
