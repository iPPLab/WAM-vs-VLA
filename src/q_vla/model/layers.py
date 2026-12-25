import jax
import jax.numpy as jnp


def attention(q, k, v, mask):
    logits = (
        jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=jnp.float32) / q.shape[-1] ** 0.5
    )
    mask = mask[:, None]
    weights = jax.nn.softmax(jnp.where(mask, logits, jnp.finfo(jnp.float32).min), -1)
    weights = jnp.where(mask, weights, 0).astype(v.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, v).reshape(*q.shape[:2], -1)


def split_rope(x, angles):
    angles = jnp.concatenate((angles, angles), -1)[:, :, None]
    u, v = jnp.split(x.astype(jnp.float32), 2, -1)
    return (
        x.astype(jnp.float32) * jnp.cos(angles) + jnp.concatenate((-v, u), -1) * jnp.sin(angles)
    ).astype(x.dtype)


def text_angles(pos, c):
    inv = c.rope_theta ** (-jnp.arange(0, c.head_dim, 2, dtype=jnp.float32) / c.head_dim)
    pos = pos.astype(jnp.float32)
    out = pos[..., 0, None] * inv
    index = jnp.arange(c.head_dim // 2)
    for axis in (1, 2):
        selected = (index % 3 == axis) & (index < c.mrope_section[axis] * 3)
        out = jnp.where(selected, pos[..., axis, None] * inv, out)
    return out


class Ops:
    def __init__(self, weights, dtype, mesh=None, remat=False):
        self.weights, self.dtype = (weights, dtype)
        self.mesh, self.remat = (mesh, remat)

    def p(self, name):
        value = self.weights[name].astype(self.dtype)
        if self.mesh is not None and self.mesh.shape.get("tensor", 1) > 1:
            from ..sharding import constrain, tensor_axis

            axes = [None] * value.ndim
            axis = tensor_axis(name)
            if axis is not None:
                axes[axis] = "tensor"
            value = constrain(value, self.mesh, axes)
        return value

    def linear(self, x, p):
        y = jnp.matmul(x.astype(self.dtype), self.p(p + ".weight").T)
        if p + ".bias" in self.weights:
            y = y + self.p(p + ".bias")
        from ..sharding import activation, tensor_axis

        return activation(y, self.mesh, tensor=tensor_axis(p + ".weight") == 0)

    def norm(self, x, p=None, eps=1e-06, rms=False):
        z = x.astype(jnp.float32)
        if not rms:
            z = z - z.mean(-1, keepdims=True)
        z = (z * jax.lax.rsqrt(jnp.mean(z * z, -1, keepdims=True) + eps)).astype(x.dtype)
        if p is not None:
            z = z * self.p(p + ".weight")
            if p + ".bias" in self.weights:
                z = z + self.p(p + ".bias")
        return z

    def text_block(self, x, angles, mask, p, c):
        z = self.norm(x, p + ".input_layernorm", c.rms_norm_eps, True)
        a = p + ".self_attn"
        q = self.linear(z, a + ".q_proj").reshape(*x.shape[:2], c.num_attention_heads, c.head_dim)
        k = self.linear(z, a + ".k_proj").reshape(*x.shape[:2], c.num_key_value_heads, c.head_dim)
        v = self.linear(z, a + ".v_proj").reshape(k.shape)
        q = split_rope(self.norm(q, a + ".q_norm", c.rms_norm_eps, True), angles)
        k = split_rope(self.norm(k, a + ".k_norm", c.rms_norm_eps, True), angles)
        repeat = c.num_attention_heads // c.num_key_value_heads
        x = x + self.linear(
            attention(q, jnp.repeat(k, repeat, 2), jnp.repeat(v, repeat, 2), mask), a + ".o_proj"
        )
        z = self.norm(x, p + ".post_attention_layernorm", c.rms_norm_eps, True)
        z = jax.nn.silu(self.linear(z, p + ".mlp.gate_proj")) * self.linear(z, p + ".mlp.up_proj")
        return (x + self.linear(z, p + ".mlp.down_proj"), k, v)

    def action_qkv(self, x, p, c, action_angles):
        q = self.norm(self.linear(x, p + ".q"), p + ".norm_q", c.eps, True).reshape(
            *x.shape[:2], c.num_heads, c.attn_head_dim
        )
        k = self.norm(self.linear(x, p + ".k"), p + ".norm_k", c.eps, True).reshape(
            *x.shape[:2], c.num_heads, c.attn_head_dim
        )
        v = self.linear(x, p + ".v").reshape(k.shape)
        return split_rope(q, action_angles), split_rope(k, action_angles), v

    def merger(self, x, p, c, post):
        width = c.hidden_size * c.spatial_merge_size**2
        if post:
            x = x.reshape(x.shape[0], -1, width)
        x = self.norm(x, p + ".norm").reshape(x.shape[0], -1, width)
        return self.linear(
            jax.nn.gelu(self.linear(x, p + ".linear_fc1"), approximate=False), p + ".linear_fc2"
        )

    def vision(self, batch, c):
        x = self.linear(batch["patches"], "visual.patch_embed.proj")
        x += (
            self.p("visual.pos_embed.weight")[batch["vision_pos_indices"]]
            * batch["vision_pos_weights"][..., None].astype(x.dtype)
        ).sum(-2)
        d = c.hidden_size // c.num_heads
        inv = 10000.0 ** (-jnp.arange(0, d // 2, 2, dtype=jnp.float32) / (d // 2))
        angles = (batch["vision_coords"].astype(jnp.float32)[..., None] * inv).reshape(
            *x.shape[:2], d // 2
        )
        g = batch["vision_groups"]
        mask = (g[:, :, None] == g[:, None]) & (g[:, :, None] >= 0) & (g[:, None] >= 0)
        deep = []
        for i in range(c.depth):
            p = f"visual.blocks.{i}"

            def block(x, p=p):
                q, k, v = jnp.moveaxis(
                    self.linear(self.norm(x, p + ".norm1"), p + ".attn.qkv").reshape(
                        *x.shape[:2], 3, c.num_heads, d
                    ),
                    2,
                    0,
                )
                x = x + self.linear(
                    attention(split_rope(q, angles), split_rope(k, angles), v, mask), p + ".attn.proj"
                )
                z = jax.nn.gelu(
                    self.linear(self.norm(x, p + ".norm2"), p + ".mlp.linear_fc1"), approximate=True
                )
                x = x + self.linear(z, p + ".mlp.linear_fc2")
                return x

            x = (jax.checkpoint(block) if self.remat else block)(x)
            if i in c.deepstack_visual_indexes:
                deep.append(self.merger(x, f"visual.deepstack_merger_list.{len(deep)}", c, True))
        return (self.merger(x, "visual.merger", c, False), tuple(deep))
