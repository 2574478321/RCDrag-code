from __future__ import annotations

from typing import Any

import numpy as np
import PIL
import torch
from diffusers.pipelines.longcat_image.pipeline_longcat_image_edit import (
    LongCatImageEditPipeline,
    LongCatImagePipelineOutput,
    calculate_dimensions,
    calculate_shift,
    retrieve_timesteps,
)
from diffusers.utils import is_torch_xla_available

from rcdrag.geometry import load_mappings, warp_position_ids

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False


class RCDragLongCatImageEditPipeline(LongCatImageEditPipeline):
    """Official LongCat-Image-Edit pipeline with only additive RCDrag controls."""

    @torch.no_grad()
    def __call__(
        self,
        image: PIL.Image.Image | None = None,
        prompt: str | list[str] = None,
        negative_prompt: str | list[str] = None,
        num_inference_steps: int = 50,
        sigmas: list[float] | None = None,
        guidance_scale: float = 4.5,
        num_images_per_prompt: int | None = 1,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.FloatTensor | None = None,
        prompt_embeds: torch.FloatTensor | None = None,
        negative_prompt_embeds: torch.FloatTensor | None = None,
        output_type: str | None = "pil",
        return_dict: bool = True,
        joint_attention_kwargs: dict[str, Any] | None = None,
        # RCDrag additions. Everything above follows the official signature.
        refer_image: PIL.Image.Image | None = None,
        recover_step: int = 1,
        mappings: list | dict | str | None = None,
        ref_shift: bool = False,
    ):
        # Official LongCat requires an image and derives the working resolution
        # from it. Keep that behavior unchanged.
        image_size = image[0].size if isinstance(image, list) else image.size
        width_init, height_init = image_size
        calculated_width, calculated_height = calculate_dimensions(
            1024 * 1024,
            image_size[0] * 1.0 / image_size[1],
        )

        # 1. Check inputs. Raise error if not correct (official code).
        self.check_inputs(
            prompt,
            calculated_height,
            calculated_width,
            negative_prompt=negative_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
        )

        self._guidance_scale = guidance_scale
        self._joint_attention_kwargs = joint_attention_kwargs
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

        # 3. Preprocess image and encode prompt (official code).
        if image is not None and not (
            isinstance(image, torch.Tensor) and image.size(1) == self.latent_channels
        ):
            image = self.image_processor.resize(image, calculated_height, calculated_width)
            prompt_image = self.image_processor.resize(
                image,
                calculated_height // 2,
                calculated_width // 2,
            )
            image = self.image_processor.preprocess(image, calculated_height, calculated_width)

        negative_prompt = "" if negative_prompt is None else negative_prompt
        prompt_embeds, text_ids = self.encode_prompt(
            prompt=prompt,
            image=prompt_image,
            prompt_embeds=prompt_embeds,
            num_images_per_prompt=num_images_per_prompt,
        )
        if self.do_classifier_free_guidance:
            negative_prompt_embeds, negative_text_ids = self.encode_prompt(
                prompt=negative_prompt,
                image=prompt_image,
                prompt_embeds=negative_prompt_embeds,
                num_images_per_prompt=num_images_per_prompt,
            )

        # 4. Prepare latent variables (official code).
        num_channels_latents = 16
        latents, image_latents, latents_ids, image_latents_ids = self.prepare_latents(
            image,
            batch_size * num_images_per_prompt,
            num_channels_latents,
            calculated_height,
            calculated_width,
            prompt_embeds.dtype,
            prompt_embeds.shape[1],
            device,
            generator,
            latents,
        )
        latents_ids_init = latents_ids.clone()
        image_latents_ids_init = (
            image_latents_ids.clone() if image_latents_ids is not None else None
        )
        image_latents_init = image_latents.clone() if image_latents is not None else None

        # RCDrag RRD addition from my_longcat_pipeline.
        if refer_image is not None:
            refer_image = self.image_processor.resize(
                refer_image,
                calculated_height,
                calculated_width,
            )
            refer_image = self.image_processor.preprocess(
                refer_image,
                calculated_height,
                calculated_width,
            )
            refer_image = refer_image.to(device=device, dtype=prompt_embeds.dtype)
            refer_image_latents = self._encode_vae_image(
                image=refer_image,
                generator=generator,
            )
            refer_image_latents = torch.cat([refer_image_latents], dim=0)
            latent_height = 2 * (
                int(calculated_height) // (self.vae_scale_factor * 2)
            )
            latent_width = 2 * (
                int(calculated_width) // (self.vae_scale_factor * 2)
            )
            refer_image_latents = self._pack_latents(
                refer_image_latents,
                batch_size,
                num_channels_latents,
                latent_height,
                latent_width,
            )
            image_latents = refer_image_latents.clone()

        # RCDrag LIC addition at the same point as my_longcat_pipeline.
        normalized_mappings = load_mappings(mappings)
        if normalized_mappings:
            height1 = int(calculated_height) // (self.vae_scale_factor * 2)
            width1 = int(calculated_width) // (self.vae_scale_factor * 2)
            warped_ids = warp_position_ids(
                latents_ids_init,
                normalized_mappings,
                grid_height=height1,
                grid_width=width1,
                image_height=int(height_init),
                image_width=int(width_init),
                forward=bool(ref_shift),
                spatial_axes=(1, 2),
            )

            if ref_shift:
                if image_latents_ids is None:
                    raise ValueError("ref_shift=True requires a LongCat reference image.")
                if image_latents_ids.shape[0] != warped_ids.shape[0]:
                    raise ValueError(
                        "ref_shift=True follows the Kontext logic and requires matching "
                        "target/reference position-ID grids."
                    )
                image_latents_ids = image_latents_ids.clone()
                image_latents_ids[:, 1:] = warped_ids[:, 1:].clone()
                latents_ids = latents_ids_init
            else:
                latents_ids = warped_ids

        # 5. Prepare timesteps (official code).
        sigmas = (
            np.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps)
            if sigmas is None
            else sigmas
        )
        image_seq_len = latents.shape[1]
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        guidance = None
        if self.joint_attention_kwargs is None:
            self._joint_attention_kwargs = {}

        if image is not None:
            latent_image_ids = torch.cat([latents_ids, image_latents_ids], dim=0)
        else:
            latent_image_ids = latents_ids

        # 6. Denoising loop (official code plus staged-recovery assignments).
        recover_step = max(0, int(recover_step))
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t
                latent_model_input = latents

                # RCDrag staged recovery.
                if i == recover_step and refer_image is not None:
                    if image_latents_init is not None:
                        image_latents = image_latents_init.clone()
                elif i == recover_step and normalized_mappings:
                    latents_ids = latents_ids_init
                    if ref_shift and image_latents_ids_init is not None:
                        image_latents_ids = image_latents_ids_init
                    latent_image_ids = torch.cat(
                        [latents_ids, image_latents_ids],
                        dim=0,
                    )

                if image_latents is not None:
                    latent_model_input = torch.cat([latents, image_latents], dim=1)

                timestep = t.expand(latent_model_input.shape[0]).to(latents.dtype)
                with self.transformer.cache_context("cond"):
                    noise_pred_text = self.transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep / 1000,
                        guidance=guidance,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        return_dict=False,
                    )[0]
                    noise_pred_text = noise_pred_text[:, :image_seq_len]

                if self.do_classifier_free_guidance:
                    with self.transformer.cache_context("uncond"):
                        noise_pred_uncond = self.transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep / 1000,
                            encoder_hidden_states=negative_prompt_embeds,
                            txt_ids=negative_text_ids,
                            img_ids=latent_image_ids,
                            return_dict=False,
                        )[0]
                        noise_pred_uncond = noise_pred_uncond[:, :image_seq_len]
                    noise_pred = noise_pred_uncond + self.guidance_scale * (
                        noise_pred_text - noise_pred_uncond
                    )
                else:
                    noise_pred = noise_pred_text

                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if latents.dtype != latents_dtype and torch.backends.mps.is_available():
                    latents = latents.to(latents_dtype)

                if i == len(timesteps) - 1 or (
                    (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()

                if XLA_AVAILABLE:
                    xm.mark_step()

        self._current_timestep = None

        if output_type == "latent":
            image = latents
        else:
            latents = self._unpack_latents(
                latents,
                calculated_height,
                calculated_width,
                self.vae_scale_factor,
            )
            latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
            if latents.dtype != self.vae.dtype:
                latents = latents.to(dtype=self.vae.dtype)
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        return LongCatImagePipelineOutput(images=image)


MyLongCatImageEditPipeline = RCDragLongCatImageEditPipeline
