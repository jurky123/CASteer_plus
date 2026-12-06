"""FLUX joint attention, pre-output-projection edits on image queries only.

Inference-only CUDA pilot for unmasked FLUX.1 attention. LSE is obtained from
the same flash-attention operator that computes each normalized attention.
"""

import torch
from diffusers.models.transformers.transformer_flux import (
    _get_qkv_projections,
    apply_rotary_emb,
    FluxAttnProcessor,
)


def attend(q, k, v):
    result = torch.ops.aten._scaled_dot_product_flash_attention.default(
        q.contiguous(), k.contiguous(), v.contiguous(), 0.0, False, False
    )
    return result[0], result[1][..., : q.shape[-2]]


class JointProcessor:
    def __init__(self, state, name):
        self.state = state
        self.name = name
        self.native = FluxAttnProcessor()

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        state = self.state
        if not state.active:
            return self.native(
                attn,
                hidden_states,
                encoder_hidden_states,
                attention_mask,
                image_rotary_emb,
            )
        if attention_mask is not None:
            raise ValueError("This FLUX image pilot expects unmasked native attention.")
        q, k, v, eq, ek, ev = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )

        def heads(x):
            return x.unflatten(-1, (attn.heads, -1))

        q, k, v = attn.norm_q(heads(q)), attn.norm_k(heads(k)), heads(v)
        dual = encoder_hidden_states is not None
        nt = encoder_hidden_states.shape[1] if dual else state.text_length
        if dual:
            q = torch.cat((attn.norm_added_q(heads(eq)), q), dim=1)
            k = torch.cat((attn.norm_added_k(heads(ek)), k), dim=1)
            v = torch.cat((heads(ev), v), dim=1)
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
            k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        joint, logz = attend(q, k, v)
        qi = q[:, :, nt:]
        cross, logzt = attend(qi, k[:, :, :nt], v[:, :, :nt])
        mass = (logzt - logz[:, :, nt:]).exp().unsqueeze(-1)
        joint_img = joint[:, :, nt:]

        def flat(x):
            return x.transpose(1, 2).flatten(2).squeeze(0).float()

        if state.audit and self.name not in state.audit_values:
            self_out, logzi = attend(qi, k[:, :, nt:], v[:, :, nt:])
            self_mass = (logzi - logz[:, :, nt:]).exp().unsqueeze(-1)
            residual = (
                mass * cross.float() + self_mass * self_out.float() - joint_img.float()
            )
            state.audit_values[self.name] = dict(
                rel_rms=float(residual.norm() / joint_img.float().norm()),
                max_mass_sum_error=float((mass + self_mass - 1).abs().max()),
                mean_text_mass=float(mass.mean()),
            )
        key = state.step, self.name
        spatial = getattr(state, "spatial", None)
        gate = spatial(key, qi, k[:, :, :nt]) if spatial is not None else None
        shadow = spatial is not None and spatial.shadow
        if not shadow and state.capture is not None:
            state.capture(key, flat(cross), flat(joint_img))
        if not shadow and state.config is not None:
            u, w, tau = state.config[key]
            x = flat(joint_img if state.whole else cross)
            if getattr(state, "refine_project", None) is not None:
                delta = state.refine_project(key, x, u, gate)
            else:
                delta = -2 * ((x @ u.T - tau).clamp_min(0) * w) @ u
                if gate is not None:
                    delta = delta * gate.unsqueeze(-1)
            delta = delta.reshape(q.shape[0], -1, attn.heads, v.shape[-1]).transpose(1, 2)
            if not state.whole:
                delta = delta * mass
            joint = joint.clone()
            joint[:, :, nt:] = (joint_img.float() + delta).to(joint.dtype)
        out = joint.transpose(1, 2).flatten(2)
        if dual:
            txt, img = out.split((nt, out.shape[1] - nt), dim=1)
            return attn.to_out[1](attn.to_out[0](img.contiguous())), attn.to_add_out(
                txt.contiguous()
            )
        return out
