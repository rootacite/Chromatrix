import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import get_peft_model_state_dict

from trainer.family import CATALOG, FamilyModules
from trainer.family_sdxl import SdxlFamily
from trainer.loop import _scheduled_lr
from trainer.models import build_kohya_metadata, build_te_optimizer, build_unet_optimizer
from trainer.setup import build_optimizers


class DummyTokenizer:
    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.ones((len(text), 77), dtype=torch.long))

    def batch_decode(self, *args, **kwargs):
        return [""]


class DummyTE(torch.nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.text_model = SimpleNamespace(
            embeddings=SimpleNamespace(token_embedding=torch.nn.Embedding(100, hidden_dim))
        )
        self.out_proj = torch.nn.Linear(hidden_dim, hidden_dim)

    def forward(self, input_ids, output_hidden_states=True, return_dict=True):
        embeds = self.text_model.embeddings.token_embedding(input_ids)
        h = self.out_proj(embeds)
        return SimpleNamespace(hidden_states=[h, h], text_embeds=h.mean(dim=1))


class DummyUNet(torch.nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.conv_in = torch.nn.Conv2d(4, dim, kernel_size=3, padding=1)
        self.to_q = torch.nn.Linear(dim, dim)
        self.linear = torch.nn.Linear(dim, 4)

    def forward(self, sample, timestep, encoder_hidden_states, **kwargs):
        h = self.conv_in(sample)
        h_flat = h.permute(0, 2, 3, 1)
        emb = encoder_hidden_states[:, 0, :h_flat.shape[-1]].view(-1, 1, 1, h_flat.shape[-1])
        h_flat = self.to_q(h_flat) + emb
        out = self.linear(h_flat).permute(0, 3, 1, 2)
        return SimpleNamespace(sample=out)


class FrozenTETest(unittest.TestCase):
    def setUp(self):
        self.family = SdxlFamily(CATALOG["sdxl_base_v1-0"])
        self.cfg = SimpleNamespace(
            network_type="standard",
            network_dim=4,
            network_alpha=4,
            network_dropout=0.0,
            gradient_checkpointing_te=True,
            gradient_checkpointing_unet=False,
            te_learning_rate=0.0,
            unet_learning_rate=1e-4,
            unet_weight_decay=0.01,
            unet_betas_1=0.9,
            unet_betas_2=0.99,
            unet_warmup_steps=10,
            te_weight_decay=0.01,
            te_betas_1=0.9,
            te_betas_2=0.99,
            te_warmup_steps=10,
            clip_skip=1,
            max_token_length=77,
        )

    def _create_modules(self):
        pipe = SimpleNamespace(
            vae=torch.nn.Linear(4, 4),
            unet=DummyUNet(64),
            tokenizer=DummyTokenizer(),
            tokenizer_2=DummyTokenizer(),
            text_encoder=DummyTE(64),
            text_encoder_2=DummyTE(64),
        )
        return FamilyModules(
            pipe=pipe,
            vae=pipe.vae,
            denoise=pipe.unet,
            tokenizers=[pipe.tokenizer, pipe.tokenizer_2],
            text_encoders=[pipe.text_encoder, pipe.text_encoder_2],
        )

    def test_apply_lora_with_zero_te_lr_freezes_te(self):
        modules = self._create_modules()
        modules = self.family.apply_lora(self.cfg, modules)

        # UNet has trainable parameters
        unet_trainable = [p for p in modules.denoise.parameters() if p.requires_grad]
        self.assertTrue(len(unet_trainable) > 0)

        # Both text encoders should have NO trainable parameters
        for te in modules.text_encoders:
            te_trainable = [p for p in te.parameters() if p.requires_grad]
            self.assertEqual(len(te_trainable), 0)

        # But TE STILL has LoRA adapters mounted
        for te in modules.text_encoders:
            peft_state = get_peft_model_state_dict(te)
            self.assertTrue(len(peft_state) > 0)

    def test_build_optimizers_with_zero_te_lr(self):
        modules = self._create_modules()
        modules = self.family.apply_lora(self.cfg, modules)

        unet_opt, te_opt = build_optimizers(self.cfg, modules)
        self.assertIsNotNone(unet_opt)
        self.assertIsNone(te_opt)
        self.assertEqual(_scheduled_lr(te_opt), 0.0)

    def test_encode_prompts_under_frozen_te_produces_no_grad(self):
        modules = self._create_modules()
        modules = self.family.apply_lora(self.cfg, modules)

        with unittest.mock.patch("trainer.family_sdxl.encode_prompt_batch") as mock_epb:
            mock_epb.return_value = (
                torch.randn(2, 77, 128),
                torch.randn(2, 64),
                1,
            )
            p1 = list(modules.text_encoders[0].parameters())[0]
            self.assertFalse(p1.requires_grad)

            # When te is frozen, torch.set_grad_enabled(False) will be active
            embeds, pooled = self.family.encode_prompts(
                ["a test prompt"], modules, self.cfg, torch.device("cpu"), torch.float32
            )
            # Embeddings generated under no_grad have requires_grad=False
            self.assertFalse(embeds.requires_grad)
            self.assertFalse(pooled.requires_grad)

            # Backward from a dummy loss
            latents = torch.randn(2, 4, 16, 16)
            loss = (modules.denoise(latents, 0, embeds).sample).sum()
            loss.backward()

            # Verify UNet has grads
            unet_params_with_grad = [p for p in modules.denoise.parameters() if p.grad is not None]
            self.assertTrue(len(unet_params_with_grad) > 0)

            # Verify Text Encoders have ZERO grads
            for te in modules.text_encoders:
                te_grads = [p.grad for p in te.parameters() if p.grad is not None]
                self.assertEqual(len(te_grads), 0)

    def test_active_te_when_lr_greater_than_zero(self):
        cfg = SimpleNamespace(**vars(self.cfg))
        cfg.te_learning_rate = 1e-5
        modules = self._create_modules()
        modules = self.family.apply_lora(cfg, modules)

        # UNet has trainable parameters
        unet_trainable = [p for p in modules.denoise.parameters() if p.requires_grad]
        self.assertTrue(len(unet_trainable) > 0)

        # TE has trainable parameters
        for te in modules.text_encoders:
            te_trainable = [p for p in te.parameters() if p.requires_grad]
            self.assertTrue(len(te_trainable) > 0)

        unet_opt, te_opt = build_optimizers(cfg, modules)
        self.assertIsNotNone(unet_opt)
        self.assertIsNotNone(te_opt)
        self.assertEqual(te_opt.param_groups[0]["lr"], 1e-5)

        # Forward under active TE
        with unittest.mock.patch("trainer.family_sdxl.encode_prompt_batch") as mock_epb:
            # Under active TE, simulated TE embeds track grad
            lora_param = next(p for p in modules.text_encoders[0].parameters() if p.requires_grad)
            mock_epb.side_effect = lambda *args, **kwargs: (
                torch.randn(2, 77, 128) * lora_param.sum(),
                torch.randn(2, 64),
                1,
            )
            embeds, pooled = self.family.encode_prompts(
                ["a test prompt"], modules, cfg, torch.device("cpu"), torch.float32
            )
            self.assertTrue(embeds.requires_grad)

            latents = torch.randn(2, 4, 16, 16)
            loss = (modules.denoise(latents, 0, embeds).sample).sum()
            loss.backward()

            # Now TE has grad!
            te_grads = [p.grad for p in modules.text_encoders[0].parameters() if p.grad is not None]
            self.assertTrue(len(te_grads) > 0)

    def test_resume_with_frozen_te_preserves_weights(self):
        from safetensors.torch import save_file
        from trainer.family_sdxl import _convert_peft_to_kohya_bf16

        cfg = SimpleNamespace(**vars(self.cfg))
        cfg.te_learning_rate = 0.0
        cfg.resume_lora_path = ""
        modules = self._create_modules()
        modules = self.family.apply_lora(cfg, modules)

        # Assign unique values to TE LoRA params to simulate a trained checkpoint
        for name, p in modules.text_encoders[0].named_parameters():
            if "lora_A" in name:
                p.data.fill_(0.42)
            elif "lora_B" in name:
                p.data.fill_(0.24)

        unet_state = _convert_peft_to_kohya_bf16(
            get_peft_model_state_dict(modules.denoise), "unet", cfg.network_alpha
        )
        te1_state = _convert_peft_to_kohya_bf16(
            get_peft_model_state_dict(modules.text_encoders[0]), "te1", cfg.network_alpha
        )
        saved_state = {**unet_state, **te1_state}

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "test_ckpt.safetensors"
            save_file(
                saved_state,
                str(ckpt_path),
                metadata={"ss_network_type": "standard", "ss_network_alpha": "4"},
            )

            cfg.resume_lora_path = str(ckpt_path)
            modules2 = self._create_modules()
            modules2 = self.family.apply_lora(cfg, modules2)
            resume_info = self.family.load_lora(cfg, modules2)
            self.assertTrue(resume_info["loaded"] > 0)

            # TE in modules2 must be frozen
            for te in modules2.text_encoders:
                te_trainable = [p for p in te.parameters() if p.requires_grad]
                self.assertEqual(len(te_trainable), 0)

            # Verify the loaded weights match 0.42 (with bf16 precision)
            found_loaded = False
            for name, p in modules2.text_encoders[0].named_parameters():
                if "lora_A" in name:
                    self.assertTrue(torch.allclose(p, torch.tensor(0.42, dtype=p.dtype), atol=1e-2))
                    found_loaded = True
            self.assertTrue(found_loaded)


if __name__ == "__main__":
    unittest.main()
