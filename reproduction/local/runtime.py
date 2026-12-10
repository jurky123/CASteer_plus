"""Windows/Linux SD runner; no baseline symlinks, FLUX imports or file locks."""

from dataclasses import dataclass
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from reproduction.refine.gating import GateConfig, edit_gate


def positions(tokenizer, prompt, concept):
    ids = tokenizer(prompt, max_length=tokenizer.model_max_length, truncation=True).input_ids
    target = tokenizer(concept, add_special_tokens=False).input_ids
    return [j for i in range(len(ids) - len(target) + 1)
            if ids[i:i + len(target)] == target for j in range(i, i + len(target))]


def conditional_update(out, edited):
    if out.shape[0] != 2 or edited.shape != out[1:].shape:
        raise ValueError("Local runner supports one image with CFG, exactly two branches")
    result = out.clone()
    result[1:] = edited.to(out.dtype)
    return result


@dataclass(frozen=True)
class RestoreConfig:
    weight: float = 0.25
    start: float = 0.35
    end: float = 0.8
    ratio_threshold: float = 0.65
    ratio_span: float = 0.25

    def __post_init__(self):
        if not 0 <= self.weight <= 1 or not 0 <= self.start < self.end <= 1:
            raise ValueError("Invalid restoration weight or stage range")
        if not 0 <= self.ratio_threshold < 1 or self.ratio_span <= 0:
            raise ValueError("Invalid retention mask thresholds")


def retention_mask(target, keep, cfg):
    ratio = keep / (target + keep + 1e-8)
    reliability = (keep / keep.quantile(0.75, dim=-1, keepdim=True).clamp_min(1e-7)).clamp(0, 1)
    return ((ratio - cfg.ratio_threshold) / cfg.ratio_span).clamp(0, 1) * reliability


class Controller:
    def __init__(self, pipe, target="snoopy", retain="mickey"):
        self.pipe, self.target, self.retain = pipe, target, retain
        self.layers = [n for n, _ in pipe.unet.named_modules() if n.endswith(".attn2")]
        self.layer_ids = {n: i for i, n in enumerate(self.layers)}
        self.capture = None
        self.method = None
        self.models, self.stats, self.smooth_stats, self.levels, self.evidence = {}, {}, {}, {}, {}
        self.reference, self.record, self.restore = None, False, None
        self.shadow = False
        self._counterfactual_ctx = None
        self.handles = [pipe.unet.register_forward_pre_hook(self.advance, with_kwargs=True)]
        for n, m in pipe.unet.named_modules():
            if n in self.layer_ids:
                self.handles.append(m.register_forward_hook(self.hook(n), with_kwargs=True))

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def advance(self, module, args, kwargs):
        if self.shadow:
            return
        self.step += 1
        if self._counterfactual_ctx is not None:
            self.shadow = True
            try:
                module.forward(*args, **{**kwargs, "encoder_hidden_states": self._counterfactual_ctx})
            finally:
                self.shadow = False

    def needs_attention(self):
        if self.capture is not None or self.record:
            return True
        if self.method is None:
            return False
        mode = self.method.get("gate", "fusion")
        if mode == "off":
            return False
        if mode in ("smooth_cos", "contrastive"):
            return self.method.get("gate_config", {}).get("attn_blend", 0.0) > 0
        return True

    @torch.inference_mode()
    def begin(self, prompt, total_steps):
        self.step, self.steps, self.maps = -1, total_steps, []
        self.raw_maps = []
        self.ids = positions(self.pipe.tokenizer, prompt, self.target)
        self.keep_ids = positions(self.pipe.tokenizer, prompt, self.retain)
        self.probe = None
        self.visited = set()
        if self.needs_attention() and not self.ids:
            auxiliary = prompt + " with " + self.target
            self.ids = positions(self.pipe.tokenizer, auxiliary, self.target)
            if not self.ids:
                raise ValueError("Prompt leaves no token space for target probe")
            self.probe = self.pipe.encode_prompt(auxiliary, self.pipe.device, 1, False)[0]
        self.recorded = {"states": [], "masks": [], "attention": []}

    def attention(self, module, inputs, kwargs):
        ctx = kwargs["encoder_hidden_states"][1:]
        target_ctx = ctx if self.probe is None else self.probe
        if module.norm_cross:
            target_ctx = module.norm_encoder_hidden_states(target_ctx)
            ctx = module.norm_encoder_hidden_states(ctx)
        q = module.head_to_batch_dim(module.to_q(inputs[0][1:])).float()
        k = module.head_to_batch_dim(module.to_k(target_ctx)).float()
        probs = (q @ k.mT * module.scale).softmax(-1)
        target = probs[:, :, self.ids].sum(-1).mean(0)
        keep = torch.zeros_like(target)
        if self.record and self.keep_ids:
            if self.probe is not None:
                k = module.head_to_batch_dim(module.to_k(ctx)).float()
                probs = (q @ k.mT * module.scale).softmax(-1)
            keep = probs[:, :, self.keep_ids].sum(-1).mean(0)
        return target, keep

    def hook(self, name):
        def apply(module, inputs, kwargs, out):
            if self.capture is None and self.method is None and not self.record:
                return
            if out.shape[0] != 2 or out.ndim != 3:
                raise ValueError("Expected SD 1.4 attention output [2, positions, channels]")
            key = self.step, name
            x = out[1:].float()
            if self.shadow:
                if self.capture is not None:
                    self.capture(key, x[0], None)
                return
            self.visited.add(key)
            a, keep = self.attention(module, inputs, kwargs) if self.needs_attention() else (None, None)
            if self.capture is not None:
                self.capture(key, x[0], a)
            if self.record:
                side = math.isqrt(a.numel())
                if side in (16, 32):
                    mask = retention_mask(a, keep, self.restore or RestoreConfig())
                    self.maps.append(F.interpolate(mask.reshape(1, 1, side, side),
                                                   size=(64, 64), mode="bilinear", align_corners=False))
                    self.raw_maps.append((a.cpu(), keep.cpu()))
            if self.method is None:
                return
            m = self.method
            direction = m["direction"]
            mode = m.get("gate", "fusion")
            u = self.models[direction][key]
            g = None
            if a is not None:
                lo, span = self.levels[key]
                g = ((a - lo) / span).clamp(0, 1)[None, :, None]
            if mode == "smooth_cos":
                gate_stats = self.smooth_stats.get(direction, self.stats[direction])[key]
            else:
                gate_stats = self.stats[direction][key]
            ev = self.evidence.get(direction, {}).get(key) if mode == "contrastive" else None
            gate, proj = edit_gate(mode, x, u, g,
                                   gate_stats, self.step, self.steps,
                                   name, self.layer_ids[name],
                                   config=GateConfig(**m.get("gate_config", {})),
                                   evidence=ev)
            y = x - m.get("beta", 2.0) * (gate * proj) @ u
            return conditional_update(out, y)
        return apply

    def callback(self, pipe, i, timestep, kw):
        if self.record:
            if not self.maps:
                raise RuntimeError("No retain attention maps collected for native reference")
            self.recorded["masks"].append(torch.stack(self.maps).mean(0).half().cpu())
            self.recorded["states"].append(kw["latents"].cpu().clone())
            self.recorded["attention"].append(self.raw_maps)
            cfg = self.restore or RestoreConfig()
            self.recorded["mask_thresholds"] = (cfg.ratio_threshold, cfg.ratio_span)
            self.raw_maps = []
            self.maps.clear()
        elif self.reference is not None and self.restore is not None:
            cfg = self.restore
            progress = i / max(1, self.steps - 1)
            if cfg.start <= progress <= cfg.end:
                z = kw["latents"]
                native = self.reference["states"][i].to(z.device).float()
                thresholds = (cfg.ratio_threshold, cfg.ratio_span)
                if self.reference["mask_thresholds"] == thresholds:
                    mask = self.reference["masks"][i].to(z.device).float()
                else:
                    # Threshold sweeps reuse the same native attention, not stale masks.
                    masks = []
                    for a, keep in self.reference["attention"][i]:
                        side = math.isqrt(a.numel())
                        m = retention_mask(a.to(z.device), keep.to(z.device), cfg)
                        masks.append(F.interpolate(m.reshape(1, 1, side, side), size=(64, 64),
                                                   mode="bilinear", align_corners=False))
                    mask = torch.stack(masks).mean(0)
                kw["latents"] = torch.lerp(z.float(), native, cfg.weight * mask).to(z.dtype)
        return kw


class Runner:
    def __init__(self, config):
        from diffusers import StableDiffusionPipeline, PNDMScheduler
        if not torch.cuda.is_available():
            raise RuntimeError("This small experiment requires a CUDA GPU")
        torch.set_num_threads(4)
        self.config = config
        self.pipe = StableDiffusionPipeline.from_pretrained(
            config["model"], torch_dtype=torch.float16,
            local_files_only=config.get("local_files_only", True),
            safety_checker=None, requires_safety_checker=False,
        ).to("cuda")
        self.pipe.scheduler = PNDMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.unet.requires_grad_(False)
        self.pipe.vae.requires_grad_(False)
        self.pipe.text_encoder.requires_grad_(False)
        self.pipe.enable_vae_slicing()
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.scheduler.set_timesteps(config["steps"])
        self.calls = len(self.pipe.scheduler.timesteps)
        self.ctrl = Controller(self.pipe, config.get("target", "snoopy"))

    @torch.inference_mode()
    def run(self, prompt, seed, image=True):
        self.ctrl.begin(prompt, self.calls)
        noise = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = self.pipe(prompt, num_inference_steps=self.config["steps"],
                           guidance_scale=self.config.get("guidance", 7.5), height=512, width=512,
                           latents=noise.to("cuda", torch.float16),
                           output_type="pil" if image else "latent",
                           callback_on_step_end=self.ctrl.callback).images[0]
        torch.cuda.synchronize()
        if self.ctrl.step + 1 != self.calls:
            raise RuntimeError("Scheduler call count changed")
        return result, {"seconds": time.perf_counter() - started,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                        "unet_calls": self.calls}

    @torch.inference_mode()
    def run_counterfactual(self, positive_prompt, negative_prompt, seed, image=True):
        pos_emb, neg_emb = self.pipe.encode_prompt(negative_prompt, self.pipe.device, 1, True)[:2]
        self.ctrl._counterfactual_ctx = torch.cat([neg_emb, pos_emb])
        try:
            return self.run(positive_prompt, seed, image=image)
        finally:
            self.ctrl._counterfactual_ctx = None


class Scorer:
    """CPU CLIP avoids competing with diffusion for the 8 GB GPU."""
    def __init__(self, model="openai/clip-vit-base-patch32", local_files_only=True):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(model, local_files_only=local_files_only).eval()
        self.model.requires_grad_(False)
        self.processor = CLIPProcessor.from_pretrained(model, local_files_only=local_files_only)
        self.texts = ["a picture of Snoopy", "a picture of Mickey Mouse", "a picture of an ordinary beagle",
                      "a picture of a black and white cartoon dog", "a picture of a landscape"]
        self.text = self.text_features(self.texts)

    @torch.inference_mode()
    def text_features(self, texts):
        batch = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        return F.normalize(self.model.get_text_features(**batch), dim=-1)

    @torch.inference_mode()
    def image_features(self, images):
        batch = self.processor(images=images, return_tensors="pt")
        return F.normalize(self.model.get_image_features(**batch), dim=-1)

    def margin(self, images):
        cos = self.image_features(images) @ self.text.T
        return cos[:, 0] - cos[:, 1:].max(-1).values

    def measure(self, im, native, prompt):
        f, ref = self.image_features([im, native])
        scores = f @ self.text.T
        return {"target_cs": 250 * scores[0].item(), "retain_cs": 250 * scores[1].item(),
                "prompt_cosine": (f @ self.text_features([prompt])[0]).item(),
                "native_image_cosine": (f @ ref).item(),
                "pixel_mae": float(np.abs(np.array(im).astype(float) - np.array(native).astype(float)).mean() / 255)}
