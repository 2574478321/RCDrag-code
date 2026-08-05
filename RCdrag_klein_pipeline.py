from __future__ import annotations

from typing import Any, Callable

import numpy as np
import PIL
import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import (
    Flux2KleinPipeline,
    compute_empirical_mu,
    retrieve_timesteps,
)
from diffusers.pipelines.flux2.pipeline_output import Flux2PipelineOutput
from diffusers.utils import is_torch_xla_available

from rcdrag.geometry import get_image_size, load_mappings, warp_position_ids

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False


class RCDragFlux2KleinPipeline(Flux2KleinPipeline):
    """Official FLUX.2-Klein pipeline with only additive RCDrag controls."""

    @torch.no_grad()
    def __call__(
        self,
        image: list[PIL.Image.Image] | PIL.Image.Image | None = None,
        prompt: str | list[str] = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 50,
        sigmas: list[float] | None = None,
        guidance_scale: float = 4.0,
        num_images_per_prompt: int = 1,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: str | list[str] | None = None,
        output_type: str = "pil",
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
        callback_on_step_end: Callable[[int, int, dict], None] | None = None,
        callback_on_step_end_tensor_inputs: list[str] = ["latents"],
        max_sequence_length: int = 512,
        text_encoder_out_layers: tuple[int] = (9, 18, 27),
        # RCDrag additions. Everything above follows the official signature.
        refer_image: PIL.Image.Image | None = None,
        recover_step: int = 1,
        mappings: list | dict | str | None = None,
        ref_shift: bool = False,
    ):
        height_init, width_init = height, width
        if image is not None and (height_init is None or width_init is None):
            try:
                width_init, height_init = get_image_size(image)
            except (TypeError, ValueError):
                pass

        # 1. Check inputs. Raise error if not correct (official code).
        self.check_inputs(
            prompt=prompt,
            height=height,
            width=width,
            prompt_embeds=prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            guidance_scale=guidance_scale,
        )

        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # 2. Define call parameters (official code).
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        # 3. Prepare text embeddings (official code).
        prompt_embeds, text_ids = self.encode_prompt(
            prompt=prompt,
            prompt_embeds=prompt_embeds,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
            text_encoder_out_layers=text_encoder_out_layers,
        )

        if self.do_classifier_free_guidance:
            negative_prompt = ""
            if prompt is not None and isinstance(prompt, list):
                negative_prompt = [negative_prompt] * len(prompt)
            negative_prompt_embeds, negative_text_ids = self.encode_prompt(
                prompt=negative_prompt,
                prompt_embeds=negative_prompt_embeds,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                text_encoder_out_layers=text_encoder_out_layers,
            )

        # 4. Process images (official code).
        if image is not None and not isinstance(image, list):
            image = [image]

        condition_images = None
        if image is not None:
            for img in image:
                self.image_processor.check_image_input(img)

            condition_images = []
            for img in image:
                image_width, image_height = img.size
                if image_width * image_height > 1024 * 1024:
                    img = self.image_processor._resize_to_target_area(img, 1024 * 1024)
                    image_width, image_height = img.size

                multiple_of = self.vae_scale_factor * 2
                image_width = (image_width // multiple_of) * multiple_of
                image_height = (image_height // multiple_of) * multiple_of
                img = self.image_processor.preprocess(
                    img,
                    height=image_height,
                    width=image_width,
                    resize_mode="crop",
                )
                condition_images.append(img)
                height = height or image_height
                width = width or image_width

        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        # 5. Prepare latent variables (official code).
        num_channels_latents = self.transformer.config.in_channels // 4
        latents, latent_ids = self.prepare_latents(
            batch_size=batch_size * num_images_per_prompt,
            num_latents_channels=num_channels_latents,
            height=height,
            width=width,
            dtype=prompt_embeds.dtype,
            device=device,
            generator=generator,
            latents=latents,
        )
        latent_ids_init = latent_ids.clone()

        image_latents = None
        image_latent_ids = None
        if condition_images is not None:
            image_latents, image_latent_ids = self.prepare_image_latents(
                images=condition_images,
                batch_size=batch_size * num_images_per_prompt,
                generator=generator,
                device=device,
                dtype=self.vae.dtype,
            )

        # RCDrag RRD addition from my_flux_klein_pipeline.
        image_latents_init = image_latents.clone() if image_latents is not None else None
        image_latent_ids_init = image_latent_ids.clone() if image_latent_ids is not None else None
        if refer_image is not None:
            image_width, image_height = refer_image.size
            if image_width * image_height > 1024 * 1024:
                refer_image = self.image_processor._resize_to_target_area(refer_image, 1024 * 1024)
                image_width, image_height = refer_image.size

            multiple_of = self.vae_scale_factor * 2
            image_width = (image_width // multiple_of) * multiple_of
            image_height = (image_height // multiple_of) * multiple_of
            refer_image = self.image_processor.preprocess(
                refer_image,
                height=image_height,
                width=image_width,
                resize_mode="crop",
            )
            refer_image_latents, refer_image_latent_ids = self.prepare_image_latents(
                images=[refer_image],
                batch_size=batch_size * num_images_per_prompt,
                generator=generator,
                device=device,
                dtype=self.vae.dtype,
            )
            if image_latent_ids is not None and refer_image_latent_ids.shape != image_latent_ids.shape:
                raise ValueError(
                    "refer_image must produce the same Klein reference-token grid as the input image."
                )
            image_latents = refer_image_latents

        # RCDrag LIC addition. The target grid is warped exactly where the
        # correct my_flux_klein_pipeline inserted its mapping logic.
        normalized_mappings = load_mappings(mappings)
        if normalized_mappings:
            height1 = int(height) // (self.vae_scale_factor * 2)
            width1 = int(width) // (self.vae_scale_factor * 2)
            if height_init is None or width_init is None:
                raise ValueError(
                    "height and width, or a pixel-space input image, are required when using mappings."
                )

            warped_ids = warp_position_ids(
                latent_ids_init,
                normalized_mappings,
                grid_height=height1,
                grid_width=width1,
                image_height=int(height_init),
                image_width=int(width_init),
                forward=bool(ref_shift),
                spatial_axes=(1, 2),
            )

            if ref_shift:
                if image_latent_ids is None:
                    raise ValueError("ref_shift=True requires a Klein reference image.")
                if image_latent_ids.shape[-2] != warped_ids.shape[-2]:
                    raise ValueError(
                        "ref_shift=True follows the Kontext logic and requires matching "
                        "target/reference position-ID grids."
                    )
                image_latent_ids = image_latent_ids.clone()
                # Klein IDs are (T, H, W, L); only H/W are replaced.
                image_latent_ids[..., 1:3] = warped_ids[..., 1:3].clone()
                latent_ids = latent_ids_init
            else:
                latent_ids = warped_ids

        # 6. Prepare timesteps (official code).
        sigmas = (
            np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
            if sigmas is None
            else sigmas
        )
        if hasattr(self.scheduler.config, "use_flow_sigmas") and self.scheduler.config.use_flow_sigmas:
            sigmas = None
        image_seq_len = latents.shape[1]
        mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_inference_steps)
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # 7. Denoising loop (official code plus two staged-recovery assignments).
        recover_step = max(0, int(recover_step))
        self.scheduler.set_begin_index(0)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t
                timestep = t.expand(latents.shape[0]).to(latents.dtype)

                latent_model_input = latents.to(self.transformer.dtype)
                latent_image_ids = latent_ids

                # RCDrag staged recovery.
                if normalized_mappings and i == recover_step:
                    latent_ids = latent_ids_init
                    if ref_shift and image_latent_ids_init is not None:
                        image_latent_ids = image_latent_ids_init
                elif i == recover_step and refer_image is not None and image_latents_init is not None:
                    image_latents = image_latents_init.clone()

                if image_latents is not None:
                    latent_model_input = torch.cat([latents, image_latents], dim=1).to(
                        self.transformer.dtype
                    )
                    latent_image_ids = torch.cat([latent_ids, image_latent_ids], dim=1)

                with self.transformer.cache_context("cond"):
                    noise_pred = self.transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep / 1000,
                        guidance=None,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        joint_attention_kwargs=self.attention_kwargs,
                        return_dict=False,
                    )[0]

                noise_pred = noise_pred[:, : latents.size(1) :]

                if self.do_classifier_free_guidance:
                    with self.transformer.cache_context("uncond"):
                        neg_noise_pred = self.transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep / 1000,
                            guidance=None,
                            encoder_hidden_states=negative_prompt_embeds,
                            txt_ids=negative_text_ids,
                            img_ids=latent_image_ids,
                            joint_attention_kwargs=self._attention_kwargs,
                            return_dict=False,
                        )[0]
                    neg_noise_pred = neg_noise_pred[:, : latents.size(1) :]
                    noise_pred = neg_noise_pred + guidance_scale * (noise_pred - neg_noise_pred)

                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if latents.dtype != latents_dtype and torch.backends.mps.is_available():
                    latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                if i == len(timesteps) - 1 or (
                    (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()

                if XLA_AVAILABLE:
                    xm.mark_step()

        self._current_timestep = None

        # Keep the exact my_flux_klein_pipeline decode path and original IDs.
        latent_ids = latent_ids_init
        latents = self._unpack_latents_with_ids(latents, latent_ids)

        latents_bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(
            latents.device, latents.dtype
        )
        latents_bn_std = torch.sqrt(
            self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps
        ).to(latents.device, latents.dtype)
        latents = latents * latents_bn_std + latents_bn_mean
        latents = self._unpatchify_latents(latents)

        if output_type == "latent":
            image = latents
        else:
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        return Flux2PipelineOutput(images=image)


MyFluxkleinPipeline = RCDragFlux2KleinPipeline
