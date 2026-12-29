"""L4 unit & mutation tests: model pipelines, helpers, CLI (incl. update-engine), and M5."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import stat
import sys
import types
import warnings
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from conftest import FakeQFLib

from quantfunc import cli
from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel
from quantfunc.native.errors import InvalidArgError
from quantfunc.native.handle import estimate_vram, make_create_params
from quantfunc.pipelines._common import (
    align_size,
    finalize_pipeline_load,
    import_diffusers_class,
)
from quantfunc.pipelines.krea2 import load_krea2_pipeline, make_krea2_two_stage_stages
from quantfunc.pipelines.ltx25 import (
    LTX2NeuralLatentUpscaler,
    ensure_deterministic_scheduler,
    load_ltx25_pipeline,
    make_ltx25_two_stage_stages,
)
from quantfunc.pipelines.minimax_h3 import (
    load_minimax_h3_pipeline,
    make_minimax_h3_two_stage_stages,
    reuse_h3_stage2_conditioning,
)
from quantfunc.pipelines.qwenimage21 import encode_qwen3_vl_pre_norm, load_qwenimage21_pipeline
from quantfunc.sampling.bundle import LatentBundle
from quantfunc.sampling.runner import MultiStageRunner
from quantfunc.sampling.upscalers import LatentUpscaler


class _MiniTransformer:
    _is_quantfunc_transformer = True

    def __init__(self) -> None:
        self.quality_enhance = False
        self.close_calls = 0

    def set_quality_enhance(self, enabled: bool) -> None:
        self.quality_enhance = bool(enabled)

    def end_session_if_open(self) -> tuple[bool, bool]:
        self.close_calls += 1
        return (True, True)


class _DummyScheduler:
    def __init__(self) -> None:
        self.timesteps = [1000.0, 500.0]
        self.sigmas = [1.0, 0.5, 0.0]
        self.step_index: int | None = None

    def set_timesteps(self, n: int) -> None:
        self.timesteps = list(range(n, 0, -1))
        self.sigmas = [i / n for i in range(n, -1, -1)]
        self.step_index = None

    def step(self, *args: Any, **kwargs: Any) -> tuple[Any]:
        del args, kwargs
        self.step_index = (self.step_index or 0) + 1
        return (None,)


class _FrozenConfig(Mapping[str, Any]):
    """Minimal immutable Mapping mimicking diffusers FrozenDict."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = dict(data)
        for k, v in data.items():
            object.__setattr__(self, k, v)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


# ── Test 31: L4 loaders, LTX2NeuralLatentUpscaler & two-stage factories ─────


def test_l4_loaders_upscaler_and_stage_factories(monkeypatch: pytest.MonkeyPatch) -> None:
    # (1) Missing upstream pipeline classes in old diffusers raise clear ImportError mentioning diffusers@main
    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.__version__ = "0.36.0"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    for loader_fn in (
        load_krea2_pipeline,
        load_qwenimage21_pipeline,
        load_ltx25_pipeline,
        load_minimax_h3_pipeline,
    ):
        with pytest.raises(ImportError, match="diffusers@main"):
            loader_fn("org/model", transformer=_MiniTransformer())

    # (2) Loaders succeed with explicit pipeline_cls and wire hooks / deterministic scheduler
    class _FakePipeCls:
        @classmethod
        def from_pretrained(cls, model_id: str, transformer: Any, **kwargs: Any) -> Any:
            del model_id, kwargs
            pipe = SimpleNamespace(
                transformer=transformer,
                scheduler=_DummyScheduler(),
                model_offload_called=False,
            )
            pipe.scheduler.config = _FrozenConfig({"stochastic_sampling": True})
            pipe.enable_model_cpu_offload = lambda: setattr(pipe, "model_offload_called", True)
            return pipe

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ltx_pipe = load_ltx25_pipeline(
            "Lightricks/LTX-2.5",
            transformer=_MiniTransformer(),
            pipeline_cls=_FakePipeCls,
            offload_mode="model",
        )
    assert ltx_pipe.model_offload_called is True
    assert ltx_pipe.scheduler.config["stochastic_sampling"] is False
    assert len(rec) == 1

    # (3) Krea-2 two-stage factory: 3D packed <-> 4D adapter + Stage-2 quality_enhance override
    krea_xfm = _MiniTransformer()
    krea_seen: list[dict[str, Any]] = []

    class _MockKrea2Pipe:
        def __init__(self) -> None:
            self.transformer = krea_xfm
            self.scheduler = _DummyScheduler()

        def __call__(self, **kwargs: Any) -> Any:
            krea_seen.append(
                {
                    "output_type": kwargs.get("output_type"),
                    "latents_shape": tuple(kwargs["latents"].shape) if "latents" in kwargs else None,
                    "quality_enhance": self.transformer.quality_enhance,
                }
            )
            if kwargs.get("output_type") == "latent":
                # Emit 3D packed latent [B=1, 16*16=256, C=8]
                return SimpleNamespace(images=torch.ones(1, 256, 8))
            return SimpleNamespace(images=[kwargs["latents"]])

    krea_pipe = _MockKrea2Pipe()
    krea_stages = make_krea2_two_stage_stages(
        width=256,
        height=256,
        scale_by=1.5,
        stage1_steps=4,
        stage2_steps=4,
        canvas_multiple=16,
    )
    assert len(krea_stages) == 2
    krea_out = MultiStageRunner(krea_stages).run(krea_pipe, prompt="sunrise")
    assert krea_seen[0]["quality_enhance"] is False
    assert krea_seen[1]["quality_enhance"] is True
    # 16x16 grid scaled 1.5x -> 24x24 = 576 tokens packed back to 3D [1, 576, 8]
    assert krea_seen[1]["latents_shape"] == (1, 576, 8)
    assert tuple(krea_out.images[0].shape) == (1, 576, 8)
    assert krea_xfm.quality_enhance is False  # restored!

    # (4) LTX2NeuralLatentUpscaler: Protocol compliance + NEVER double-divides latents_std
    vae_mock = SimpleNamespace(
        latents_mean=torch.full((4,), 10.0),
        latents_std=torch.full((4,), 2.0),
        config=SimpleNamespace(scaling_factor=1.0),
    )

    class _DoubleSpatialNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_inputs: list[torch.Tensor] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.seen_inputs.append(x.clone())
            return x.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)

    net = _DoubleSpatialNet()
    neural_up = LTX2NeuralLatentUpscaler(net, vae=vae_mock, latents_normalized=False)
    assert isinstance(neural_up, LatentUpscaler)

    vid_in = torch.full((1, 4, 2, 4, 4), 3.0)
    aud_in = torch.full((1, 2, 6, 4), 7.0)
    up_bundle = neural_up(LatentBundle(video_or_image=vid_in, audio=aud_in))
    # Input NOT normalized/divided by latents_std (exact 3.0 preserved!)
    assert torch.allclose(net.seen_inputs[-1], vid_in)
    assert tuple(up_bundle.video_or_image.shape) == (1, 4, 2, 8, 8)
    assert torch.allclose(up_bundle.video_or_image, torch.full((1, 4, 2, 8, 8), 3.0))
    assert torch.equal(up_bundle.audio, aud_in)

    # When latents_normalized=True, denormalizes ONCE (3.0 * 2.0 + 10.0 = 16.0) and NEVER divides by std
    neural_up_norm = LTX2NeuralLatentUpscaler(net, vae=vae_mock, latents_normalized=True)
    up_bundle_norm = neural_up_norm(LatentBundle(video_or_image=vid_in, audio=aud_in))
    assert torch.allclose(net.seen_inputs[-1], torch.full_like(vid_in, 16.0))
    assert torch.allclose(up_bundle_norm.video_or_image, torch.full((1, 4, 2, 8, 8), 16.0))

    # (5) make_ltx25_two_stage_stages: Stage-2 runs output_type="latent" -> restore_frozen_audio -> audio_vae.decode -> vocoder
    events: list[str] = []
    stage1_audio = torch.full((1, 2, 6, 4), 5.0)
    stage2_audio_mutated = torch.full((1, 2, 6, 4), -9.0)
    decoded_audio_input: list[torch.Tensor] = []

    class _MockLTXTransformer(_MiniTransformer):
        def restore_frozen_audio(
            self, s2: torch.Tensor, s1: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            events.append("restore_frozen_audio")
            return torch.where(mask == 0, s1, s2)

    class _MockLTXPipe:
        def __init__(self) -> None:
            self.transformer = _MockLTXTransformer()
            self.scheduler = _DummyScheduler()
            self.vae = SimpleNamespace(
                dtype=torch.float32,
                config=SimpleNamespace(timestep_conditioning=False),
                decode=self._vae_decode,
            )
            self.audio_vae = SimpleNamespace(dtype=torch.float32, decode=self._audio_vae_decode)
            self.vocoder = self._vocoder
            self.stage_calls: list[dict[str, Any]] = []

        def _vae_decode(self, x: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            del return_dict
            events.append("vae.decode")
            return (x,)

        def _audio_vae_decode(self, x: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            del return_dict
            events.append("audio_vae.decode")
            decoded_audio_input.append(x.clone())
            return (x * 2.0,)

        def _vocoder(self, mel: torch.Tensor) -> torch.Tensor:
            events.append("vocoder")
            return mel + 1.0

        def __call__(self, **kwargs: Any) -> Any:
            self.stage_calls.append(dict(kwargs))
            assert kwargs.get("output_type") == "latent"
            assert "callback_on_step_end" not in kwargs
            if len(self.stage_calls) == 1:
                events.append("pipe.stage1")
                return SimpleNamespace(frames=vid_in.clone(), audio=stage1_audio.clone())
            events.append("pipe.stage2")
            return SimpleNamespace(frames=kwargs["latents"] * 1.0, audio=stage2_audio_mutated.clone())

    mock_ltx_pipe = _MockLTXPipe()
    ltx_stages = make_ltx25_two_stage_stages(
        upscaler=neural_up,
        width=256,
        height=256,
        num_frames=9,
        stage1_steps=4,
        stage2_steps=3,
        freeze_audio_in_stage2=True,
        output_type="pt",
    )
    ltx_result = MultiStageRunner(ltx_stages).run(mock_ltx_pipe, prompt="waves")
    assert events == [
        "pipe.stage1",
        "pipe.stage2",
        "restore_frozen_audio",
        "vae.decode",
        "audio_vae.decode",
        "vocoder",
    ]
    assert events.index("restore_frozen_audio") < events.index("audio_vae.decode")
    # Stage-1 frozen audio (5.0) was restored before audio_vae.decode!
    assert torch.allclose(decoded_audio_input[0], stage1_audio)
    assert torch.allclose(ltx_result.audio, stage1_audio * 2.0 + 1.0)
    assert mock_ltx_pipe.transformer.quality_enhance is False

    # (6) make_minimax_h3_two_stage_stages: modular adapter avoids decode error on Stage 1
    h3_events: list[str] = []
    h3_stage2_kwargs: dict[str, Any] = {}

    class _MockModularH3Pipe:
        def __init__(self) -> None:
            self.transformer = _MiniTransformer()
            self.scheduler = _DummyScheduler()

        def run_denoise(self, **kwargs: Any) -> dict[str, Any]:
            h3_events.append("run_denoise")
            assert "output_type" not in kwargs
            return {
                "latents": torch.ones(1, 4, 2, 8, 8),
                "audio_latents": torch.full((1, 4, 2, 10), 3.0),
            }

        def __call__(self, **kwargs: Any) -> Any:
            if kwargs.get("output_type") == "latent":
                raise ValueError("VideoDecodeStep does not accept output_type='latent'")
            h3_events.append("full_decode_call")
            h3_stage2_kwargs.update(kwargs)
            return SimpleNamespace(frames=kwargs["latents"], audio=kwargs["audio_latents"])

    h3_pipe = _MockModularH3Pipe()
    h3_stages = make_minimax_h3_two_stage_stages(
        width=256,
        height=256,
        num_frames=17,
        scale_by=1.5,
        total_steps=6,
        split_step=4,
        canvas_multiple=1,
        output_type="pil",
    )
    h3_out = MultiStageRunner(h3_stages).run(
        h3_pipe,
        prompt="rain",
        first_frame="stale_stage1_kf.png",
        prompt_embeds=torch.ones(1, 4, 8),
    )
    assert h3_events == ["run_denoise", "full_decode_call"]
    assert "first_frame" not in h3_stage2_kwargs
    assert "prompt_embeds" in h3_stage2_kwargs
    assert tuple(h3_out.frames.shape) == (1, 4, 2, 12, 12)
    assert torch.allclose(h3_out.audio, torch.full((1, 4, 2, 10), 3.0))


# ── Test 32: encode_qwen3_vl_pre_norm, ensure_deterministic_scheduler, H3 cond


def test_l4_te_scheduler_and_h3_cond_helpers() -> None:
    # (1) encode_qwen3_vl_pre_norm probes model.language_model.norm -> language_model.norm -> model.norm
    class _ScalingNorm(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 100.0 + 5.0

    class _Qwen3VL5x(nn.Module):
        def __init__(self, fail_in_norm: bool = False) -> None:
            super().__init__()
            self.fail_in_norm = fail_in_norm
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.norm = _ScalingNorm()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pre = x + 1.0
            if self.fail_in_norm:
                raise RuntimeError("encoder_boom")
            return self.model.language_model.norm(pre)

    te = _Qwen3VL5x()
    inp = torch.tensor([[[1.0, 2.0, 3.0]]])
    pre_norm = encode_qwen3_vl_pre_norm(te, inp)
    expected_pre = inp + 1.0
    assert torch.allclose(pre_norm, expected_pre)
    assert not torch.allclose(pre_norm, expected_pre * 100.0 + 5.0)
    # Hook MUST be cleaned up
    assert len(te.model.language_model.norm._forward_pre_hooks) == 0

    # Hook MUST be cleaned up even on exception
    te_fail = _Qwen3VL5x(fail_in_norm=True)
    with pytest.raises(RuntimeError, match="encoder_boom"):
        encode_qwen3_vl_pre_norm(te_fail, inp)
    assert len(te_fail.model.language_model.norm._forward_pre_hooks) == 0

    # Fallback paths: language_model.norm and model.norm
    class _AltTE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.norm = _ScalingNorm()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.model.norm(x * 2.0)

    assert torch.allclose(encode_qwen3_vl_pre_norm(_AltTE(), inp), inp * 2.0)

    # Missing norm layer fails closed
    with pytest.raises(AttributeError, match="model.language_model.norm"):
        encode_qwen3_vl_pre_norm(nn.Linear(3, 3), inp)

    # (2) ensure_deterministic_scheduler neutralizes eta, s_churn, config.stochastic_sampling with 1 warning
    class _StochasticSched:
        def __init__(self) -> None:
            self.eta = 0.5
            self.s_churn = 0.25
            self.config = _FrozenConfig({"stochastic_sampling": True, "eta": 0.5})

    pipe = SimpleNamespace(scheduler=_StochasticSched())
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ensure_deterministic_scheduler(pipe)
    assert len(rec) == 1
    assert pipe.scheduler.eta == 0.0
    assert pipe.scheduler.s_churn == 0.0
    assert pipe.scheduler.config["stochastic_sampling"] is False

    # Calling again emits ZERO warnings
    with warnings.catch_warnings(record=True) as rec2:
        warnings.simplefilter("always")
        ensure_deterministic_scheduler(pipe)
    assert len(rec2) == 0

    # (3) reuse_h3_stage2_conditioning keeps text/tags, drops stale spatial keys without mutating input
    stage1_cond = {
        "prompt_embeds": torch.ones(1, 8, 16),
        "text_token_tags": [0, 0, 1, 1],
        "attention_mask": torch.ones(1, 8),
        "keyframes": [{"frame_index": 0}],
        "refs": [{"kind": "image"}],
        "first_frame": "f0.png",
        "last_frame": "f1.png",
        "av_conds": ["stale"],
        "custom_spatial": "drop_me",
    }
    reused = reuse_h3_stage2_conditioning(stage1_cond, drop_spatial_keys=["custom_spatial"])
    assert set(reused.keys()) == {"prompt_embeds", "text_token_tags", "attention_mask"}
    assert "keyframes" in stage1_cond  # original not mutated


# ── Test 33: CLI all subcommands (pos & neg, incl. update-engine) ───────────


def test_cli_all_subcommands_pos_neg(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # (1) doctor (offline default: does NOT call check_engine_update)
    update_called = False

    def _mock_check_update(**kwargs: Any) -> dict[str, Any]:
        nonlocal update_called
        update_called = True
        return {
            "installed_version": "0.0.18",
            "latest_version": "0.0.19",
            "update_available": True,
        }

    monkeypatch.setattr(cli, "check_engine_update", _mock_check_update)
    monkeypatch.setattr(cli, "engine_install_status", lambda: ("ready", "0.0.18"))
    monkeypatch.setattr(cli, "default_engine_dir", lambda: tmp_path / "engine")

    rc = cli.main(["doctor", "--json"])
    assert rc == 0
    assert update_called is False
    doc_payload = json.loads(capsys.readouterr().out)
    assert "sdk_version" in doc_payload
    assert "engine_update" not in doc_payload

    # doctor --check-update
    rc = cli.main(["doctor", "--check-update", "--json"])
    assert rc == 0
    assert update_called is True
    doc_upd = json.loads(capsys.readouterr().out)
    assert doc_upd["engine_update"]["installed_version"] == "0.0.18"
    assert doc_upd["engine_update"]["latest_version"] == "0.0.19"
    assert doc_upd["engine_update"]["update_available"] is True

    # (2) install-engine (pos: marker dict, skipped None, legacy str, & neg)
    sample_marker = {
        "version": "0.0.18",
        "set": "sm89",
        "cuda": 12,
        "sms": [89],
        "host": "libquantfunc.so",
        "kernel": "libquantfunc_kernels.so",
        "sha256": {
            "libquantfunc.so": "0" * 64,
            "libquantfunc_kernels.so": "1" * 64,
        },
    }
    monkeypatch.setattr(cli, "install_engine", lambda **kw: dict(sample_marker))
    assert cli.main(["install-engine"]) == 0
    out_inst_text = capsys.readouterr().out
    assert "Engine ready" in out_inst_text
    assert "0.0.18" in out_inst_text and "sm89" in out_inst_text

    assert cli.main(["install-engine", "--json"]) == 0
    out_inst_json = json.loads(capsys.readouterr().out)
    assert out_inst_json["status"] == "installed"
    assert out_inst_json["version"] == "0.0.18"
    assert out_inst_json["gpu_set"] == "sm89"
    assert out_inst_json["cuda"] == 12
    assert out_inst_json["installed"] == sample_marker
    assert out_inst_json["installed_path"].endswith("0.0.18-sm89-cu12/libquantfunc.so")

    # install-engine returns None when .dev_lib_lock / QF_NATIVE_SO_PATH skips install
    monkeypatch.setattr(cli, "install_engine", lambda **kw: None)
    monkeypatch.setattr(cli, "engine_install_status", lambda: ("local", ".dev_lib_lock keeps the local build"))
    assert cli.main(["install-engine"]) == 0
    out_skip_text = capsys.readouterr().out
    assert "skipped" in out_skip_text
    assert ".dev_lib_lock" in out_skip_text
    assert "Engine ready at: None" not in out_skip_text

    assert cli.main(["install-engine", "--json"]) == 0
    out_skip_json = json.loads(capsys.readouterr().out)
    assert out_skip_json["status"] == "skipped"
    assert out_skip_json["installed"] is None
    assert out_skip_json["version"] is None
    assert ".dev_lib_lock" in out_skip_json["reason"]

    # install-engine also tolerates legacy str/Path gracefully
    monkeypatch.setattr(cli, "install_engine", lambda **kw: str(tmp_path / "libquantfunc.so"))
    assert cli.main(["install-engine"]) == 0
    assert "Engine ready" in capsys.readouterr().out

    monkeypatch.setattr(
        cli, "install_engine", lambda **kw: (_ for _ in ()).throw(RuntimeError("network down"))
    )
    assert cli.main(["install-engine"]) == 1
    assert "network down" in capsys.readouterr().err

    # (3) update-engine --check and update-engine (pos: marker dict & skipped None, & neg)
    assert cli.main(["update-engine", "--check"]) == 0
    out_check = capsys.readouterr().out
    assert "update available" in out_check
    assert "0.0.18" in out_check and "0.0.19" in out_check

    captured_install_kw: dict[str, Any] = {}

    def _capture_install_marker(**kw: Any) -> dict[str, Any]:
        captured_install_kw.update(kw)
        return dict(sample_marker, version="0.0.19")

    monkeypatch.setattr(cli, "install_engine", _capture_install_marker)
    assert cli.main(["update-engine", "--force", "--device", "1"]) == 0
    assert captured_install_kw["device_idx"] == 1
    assert captured_install_kw["force"] is True
    out_upd_text = capsys.readouterr().out
    assert "Engine updated" in out_upd_text and "0.0.19" in out_upd_text

    assert cli.main(["update-engine", "--force", "--device", "1", "--json"]) == 0
    out_upd_json = json.loads(capsys.readouterr().out)
    assert out_upd_json["status"] == "installed"
    assert out_upd_json["version"] == "0.0.19"
    assert out_upd_json["installed"]["version"] == "0.0.19"
    assert out_upd_json["force"] is True

    monkeypatch.setattr(cli, "install_engine", lambda **kw: None)
    monkeypatch.setattr(cli, "engine_install_status", lambda: ("local", ".dev_lib_lock keeps the local build"))
    assert cli.main(["update-engine", "--json"]) == 0
    out_upd_skip = json.loads(capsys.readouterr().out)
    assert out_upd_skip["status"] == "skipped"
    assert out_upd_skip["installed"] is None
    assert ".dev_lib_lock" in out_upd_skip["reason"]

    assert cli.main(["update-engine"]) == 0
    out_upd_skip_text = capsys.readouterr().out
    assert "skipped" in out_upd_skip_text
    assert ".dev_lib_lock" in out_upd_skip_text

    monkeypatch.setattr(
        cli, "check_engine_update", lambda **kw: (_ for _ in ()).throw(RuntimeError("offline"))
    )
    assert cli.main(["update-engine", "--check"]) == 1
    assert "offline" in capsys.readouterr().err

    # (4) convert-lora (pos & neg)
    src_lora = tmp_path / "in.safetensors"
    dst_lora = tmp_path / "out.safetensors"
    src_lora.write_bytes(b"placeholder")
    monkeypatch.setattr(cli, "convert_lora_file", lambda i, o, model_path=None: str(o))
    assert cli.main(["convert-lora", "--in", str(src_lora), "--out", str(dst_lora)]) == 0
    capsys.readouterr()

    assert cli.main(["convert-lora", "--in", str(tmp_path / "missing.safetensors"), "--out", str(dst_lora)]) == 1
    capsys.readouterr()

    monkeypatch.setattr(
        cli,
        "convert_lora_file",
        lambda i, o, model_path=None: (_ for _ in ()).throw(ValueError("DoRA unsupported")),
    )
    assert cli.main(["convert-lora", "--in", str(src_lora), "--out", str(dst_lora)]) == 1
    assert "DoRA unsupported" in capsys.readouterr().err

    # (5) estimate-vram against REAL unmocked make_create_params + estimate_vram + FakeQFLib
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    fake_lib = FakeQFLib()
    monkeypatch.setattr(cli, "load_lib", lambda **kw: fake_lib)

    parsed_vram = cli.build_parser().parse_args(["estimate-vram", str(weights), "--arch", "krea2"])
    assert parsed_vram.offload_mode == "auto"

    assert cli.main(["estimate-vram", str(weights), "--arch", "krea2", "--json"]) == 0
    est_data = json.loads(capsys.readouterr().out)
    assert est_data["bytes"] == fake_lib.estimate_resident_bytes
    assert est_data["min_offload_bytes"] == fake_lib.estimate_min_offload_bytes
    assert est_data["working_set_floor_bytes"] == fake_lib.estimate_working_floor_bytes

    assert cli.main(["estimate-vram", str(weights), "--arch", "krea2"]) == 0
    est_text = capsys.readouterr().out
    assert "MiB" in est_text

    # Invalid offload-mode "none" must be rejected by CLI parser choices
    with pytest.raises(SystemExit) as bad_offload_exc:
        cli.main(["estimate-vram", str(weights), "--offload-mode", "none"])
    assert bad_offload_exc.value.code != 0
    capsys.readouterr()

    assert cli.main(["estimate-vram", str(tmp_path / "nope.safetensors")]) == 1
    capsys.readouterr()

    # (6) auth set-key (rejects positional arg, accepts --stdin, never echoes raw key, POSIX 0o600)
    synthetic_valid_key = "qf_" + ("0123456789abcdef" * 4)
    keyfile = tmp_path / "cfg" / "config.json"

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["auth", "set-key", synthetic_valid_key])
    assert exc_info.value.code != 0
    capsys.readouterr()

    monkeypatch.setattr(sys, "stdin", io.StringIO(synthetic_valid_key + "\n"))
    rc = cli.main(["auth", "set-key", "--stdin", "--keyfile", str(keyfile)])
    assert rc == 0
    out_auth = capsys.readouterr().out
    assert synthetic_valid_key not in out_auth
    assert keyfile.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(keyfile).st_mode) == 0o600

    # auth status never prints raw key
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    rc = cli.main(["auth", "status", "--keyfile", str(keyfile), "--json"])
    assert rc == 0
    status_out = capsys.readouterr().out
    assert synthetic_valid_key not in status_out
    status_json = json.loads(status_out)
    assert status_json["configured"] is True

    # Invalid key rejected and raw input NOT echoed to stderr
    bad_key = "qf_not_a_valid_key_secret_token_xyz"
    monkeypatch.setattr(sys, "stdin", io.StringIO(bad_key + "\n"))
    rc = cli.main(["auth", "set-key", "--stdin", "--keyfile", str(keyfile)])
    assert rc == 1
    err_out = capsys.readouterr().err
    assert bad_key not in err_out


# ── Test 34 / Mutation M5: L4 helper mutations ──────────────────────────────


def test_mutation_l4_helpers() -> None:
    # M5(a): ignoring config.stochastic_sampling=True MUST fail deterministic check
    class _SchedStoch:
        def __init__(self) -> None:
            self.eta = 0.0
            self.s_churn = 0.0
            self.config = _FrozenConfig({"stochastic_sampling": True})

    def _mutated_ensure_det(pipe_or_sched: Any) -> Any:
        sched = getattr(pipe_or_sched, "scheduler", pipe_or_sched)
        if getattr(sched, "eta", 0.0):
            sched.eta = 0.0
        # MUTATION: ignores sched.config.stochastic_sampling!
        return sched

    sched_mut = _SchedStoch()
    _mutated_ensure_det(SimpleNamespace(scheduler=sched_mut))
    with pytest.raises(AssertionError):
        assert sched_mut.config["stochastic_sampling"] is False

    # Control: real ensure_deterministic_scheduler passes
    sched_ok = _SchedStoch()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        ensure_deterministic_scheduler(SimpleNamespace(scheduler=sched_ok))
    assert sched_ok.config["stochastic_sampling"] is False

    # M5(b): returning post-norm output instead of pre-norm input MUST fail pre-norm check
    class _ScalingNorm(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 50.0

    class _TE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.norm = _ScalingNorm()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.model.language_model.norm(x + 2.0)

    te = _TE()
    inp = torch.tensor([[[1.0, 2.0]]])
    expected_pre = inp + 2.0

    def _mutated_post_norm(text_encoder: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        return text_encoder(*args, **kwargs)  # MUTATION: returns post-norm!

    post_out = _mutated_post_norm(te, inp)
    with pytest.raises(AssertionError):
        assert torch.allclose(post_out, expected_pre)

    # Control: real encode_qwen3_vl_pre_norm passes
    assert torch.allclose(encode_qwen3_vl_pre_norm(te, inp), expected_pre)

    # M5(c): invalid offload_mode="none" MUST fail real make_create_params + estimate_vram(FakeQFLib)
    fake_lib = FakeQFLib()
    bad_params = make_create_params(
        weights_path="/tmp/fake_krea2.safetensors",
        device_id=0,
        config_json={"model_arch": "krea2", "offload_mode": "none", "vram_budget_mb": 0},
    )
    with pytest.raises(InvalidArgError, match="offload_mode"):
        estimate_vram(fake_lib, bad_params)

    # Control: default offload_mode="auto" passes real FakeQFLib estimate_vram
    good_params = make_create_params(
        weights_path="/tmp/fake_krea2.safetensors",
        device_id=0,
        config_json={"model_arch": "krea2", "offload_mode": "auto", "vram_budget_mb": 0},
    )
    est = estimate_vram(fake_lib, good_params)
    assert est.bytes == fake_lib.estimate_resident_bytes


# ── Test 35: L4 _common helpers & examples conformance ──────────────────────


def _load_example_module(name: str) -> types.ModuleType:
    examples_dir = Path(__file__).resolve().parent.parent / "examples"
    path = examples_dir / name
    spec = importlib.util.spec_from_file_location(f"_example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_l4_common_helpers_and_loader_auto_install(monkeypatch: pytest.MonkeyPatch) -> None:
    # align_size positive & negative bounds
    assert align_size(1024 * 1.5, 16) == 1536
    assert align_size(5, 16) == 16
    for bad_mult in (0, -8, True):
        with pytest.raises(ValueError, match="multiple"):
            align_size(128, bad_mult)  # type: ignore[arg-type]

    # import_diffusers_class: missing module, fallback resolution, missing symbol
    fake_mod = types.ModuleType("_fake_diffusers_common")
    fake_mod.__version__ = "0.36.0"  # type: ignore[attr-defined]
    fake_mod.FallbackPipe = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_fake_diffusers_common", fake_mod)
    assert (
        import_diffusers_class(
            "_fake_diffusers_common",
            "MissingPrimary",
            fallback_names=("FallbackPipe",),
        )
        is object
    )
    with pytest.raises(ImportError, match="diffusers@main"):
        import_diffusers_class("_fake_diffusers_common", "NopePipe", repo_hint="https://example.invalid")
    with pytest.raises(ImportError, match="nonexistent_diffusers_pkg"):
        import_diffusers_class("nonexistent_diffusers_pkg", "AnyPipe")

    # finalize_pipeline_load wires hooks (with primary_scheduler) & offload cleanly
    alt_sched = _DummyScheduler()
    pipe = SimpleNamespace(
        transformer=_MiniTransformer(),
        scheduler=_DummyScheduler(),
        offloaded=False,
    )
    pipe.enable_model_cpu_offload = lambda: setattr(pipe, "offloaded", True)
    res = finalize_pipeline_load(pipe, attach_hooks=True, offload="model", primary_scheduler=alt_sched)
    assert res is pipe
    assert pipe.offloaded is True
    assert "set_timesteps" in alt_sched.__dict__
    assert "set_timesteps" not in pipe.scheduler.__dict__

    # Verify load_krea2_pipeline does NOT override from_pretrained's auto_install default to False
    seen_from_pretrained_kwargs: dict[str, Any] = {}
    import quantfunc.pipelines.krea2 as krea2_mod

    class _SpyKrea2Xfm:
        @classmethod
        def from_pretrained(cls, path: str, **kw: Any) -> Any:
            seen_from_pretrained_kwargs.update(kw)
            return _MiniTransformer()

    class _SpyPipe:
        @classmethod
        def from_pretrained(cls, model_id: str, transformer: Any, **kw: Any) -> Any:
            del model_id, kw
            return SimpleNamespace(transformer=transformer, scheduler=_DummyScheduler())

    monkeypatch.setattr(krea2_mod, "QuantFuncKrea2Transformer2DModel", _SpyKrea2Xfm)
    load_krea2_pipeline("org/krea2", pipeline_cls=_SpyPipe, attach_hooks=False)
    assert "auto_install" not in seen_from_pretrained_kwargs


def test_examples_qwen_pre_norm_and_minimax_vae_encode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from PIL import Image

    # (1) examples/qwen_image21_t2i.py: under --use-pre-norm passes BOTH prompt_embeds AND prompt_embeds_mask
    qwen_ex = _load_example_module("qwen_image21_t2i.py")

    class _ScalingNorm(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 10.0

    class _FakeQwenTE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.device = torch.device("cpu")
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.norm = _ScalingNorm()

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            del attention_mask
            pre = input_ids.float().unsqueeze(-1).repeat(1, 1, 4) + 1.0
            return self.model.language_model.norm(pre)

    attn_mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)
    captured_pipe_kwargs: dict[str, Any] = {}

    class _FakeQwenPipe:
        def __init__(self) -> None:
            self.text_encoder = _FakeQwenTE()

        def tokenizer(self, prompt: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del prompt, return_tensors
            return {
                "input_ids": torch.tensor([[10, 20, 30, 0]], dtype=torch.long),
                "attention_mask": attn_mask.clone(),
            }

        def __call__(self, **kw: Any) -> Any:
            captured_pipe_kwargs.update(kw)
            return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    out_png = tmp_path / "qwen_out.png"
    monkeypatch.setattr(
        qwen_ex,
        "parse_args",
        lambda: SimpleNamespace(
            model_id="Qwen/Qwen-Image-2.1",
            transformer="fake.safetensors",
            lora=None,
            lora_scale=1.0,
            prompt="lighthouse",
            width=64,
            height=64,
            steps=2,
            seed=7,
            use_pre_norm=True,
            quality_enhance=True,
            offload="none",
            output=str(out_png),
        ),
    )
    monkeypatch.setattr(
        qwen_ex.QuantFuncQwenImage21Transformer2DModel,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: _MiniTransformer()),
    )
    monkeypatch.setattr(qwen_ex, "load_qwenimage21_pipeline", lambda *a, **kw: _FakeQwenPipe())
    qwen_ex.main()

    assert "prompt_embeds" in captured_pipe_kwargs
    assert "prompt_embeds_mask" in captured_pipe_kwargs
    assert torch.equal(captured_pipe_kwargs["prompt_embeds_mask"], attn_mask)
    assert out_png.is_file()

    # (2) examples/minimax_h3_ref2va.py, minimax_h3_ref2va_two_stage.py, minimax_h3_fl2va_two_stage.py
    #     encode RGB images through pipe.vae.encode(...) to C=24 latents (never pass raw 3-channel RGB!)
    img_path = tmp_path / "ref.png"
    Image.new("RGB", (32, 32), color=(128, 64, 32)).save(img_path)

    vae_inputs: list[tuple[int, ...]] = []

    class _FakeH3VAE:
        device = torch.device("cpu")
        dtype = torch.float32
        config = SimpleNamespace(scaling_factor=1.0)

        def encode(self, x: torch.Tensor) -> Any:
            vae_inputs.append(tuple(x.shape))
            b, _c, t, h, w = x.shape
            lat = torch.ones((b, 24, t, max(1, h // 16), max(1, w // 16)), dtype=x.dtype)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: lat))

    fake_h3_pipe = SimpleNamespace(vae=_FakeH3VAE())
    no_vae_pipe = SimpleNamespace(vae=None)

    ref2va_ex = _load_example_module("minimax_h3_ref2va.py")
    lat_ref = ref2va_ex._encode_image_latent(fake_h3_pipe, str(img_path), 32, 32)
    assert tuple(lat_ref.shape) == (1, 24, 1, 2, 2)
    assert vae_inputs[-1] == (1, 3, 1, 32, 32)
    with pytest.raises(RuntimeError, match="VAE"):
        ref2va_ex._encode_image_latent(no_vae_pipe, str(img_path), 32, 32)

    ref2va_2s_ex = _load_example_module("minimax_h3_ref2va_two_stage.py")
    lat_ref_2s = ref2va_2s_ex._encode_ref_for_size(fake_h3_pipe, str(img_path), 32, 32)
    assert tuple(lat_ref_2s.shape) == (1, 24, 1, 2, 2)
    assert vae_inputs[-1] == (1, 3, 1, 32, 32)
    with pytest.raises(RuntimeError, match="VAE"):
        ref2va_2s_ex._encode_ref_for_size(no_vae_pipe, str(img_path), 32, 32)

    fl2va_2s_ex = _load_example_module("minimax_h3_fl2va_two_stage.py")
    kfs = fl2va_2s_ex._build_keyframes(fake_h3_pipe, str(img_path), str(img_path), 32, 32, 81)
    assert len(kfs) == 2
    assert kfs[0]["frame_index"] == 0 and kfs[1]["frame_index"] == 80
    assert tuple(kfs[0]["latent"].shape) == (1, 24, 1, 2, 2)
    assert tuple(kfs[1]["latent"].shape) == (1, 24, 1, 2, 2)
    with pytest.raises(RuntimeError, match="VAE"):
        fl2va_2s_ex._encode_frame_latent(no_vae_pipe, str(img_path), 32, 32)

    # Confirm VAE-encoded latents pass real QuantFuncMiniMaxH3Transformer3DModel.set_av_conditions
    # while raw 3-channel RGB is rejected (mutation/regression proof).
    h3_ckpt = tmp_path / "minimax-h3-quantfunc.safetensors"
    h3_ckpt.write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    h3_xfm = QuantFuncMiniMaxH3Transformer3DModel.from_pretrained(
        h3_ckpt,
        lib=FakeQFLib(),
        torch_dtype=torch.float32,
    )
    try:
        h3_xfm.set_av_conditions(refs=[{"kind": "image", "latent": lat_ref}])
        h3_xfm.set_av_conditions(refs=[{"kind": "image", "latent": lat_ref_2s}])
        h3_xfm.set_av_conditions(keyframes=kfs)
        raw_rgb = torch.zeros(1, 3, 1, 32, 32, dtype=torch.float32)
        with pytest.raises(ValueError, match="C=24"):
            h3_xfm.set_av_conditions(refs=[{"kind": "image", "latent": raw_rgb}])
    finally:
        h3_xfm.close()

    # (3) AST checks: fl2va_two_stage uses set_av_conditions without redundant stage overwrite;
    #     ltx25_t2v_two_stage does not redundantly call ensure_deterministic_scheduler twice.
    examples_dir = Path(__file__).resolve().parent.parent / "examples"

    fl2va_src = (examples_dir / "minimax_h3_fl2va_two_stage.py").read_text(encoding="utf-8")
    assert "set_av_conditions(keyframes=" in fl2va_src
    assert "vae.encode" in fl2va_src
    assert "stages[0].sigmas" not in fl2va_src
    assert "stages[1].sigmas" not in fl2va_src
    assert "stages[1].upscaler" not in fl2va_src

    ltx_src = (examples_dir / "ltx25_t2v_two_stage.py").read_text(encoding="utf-8")
    ltx_tree = ast.parse(ltx_src)
    det_calls = [
        node
        for node in ast.walk(ltx_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "ensure_deterministic_scheduler"
    ]
    assert det_calls == []

    ref2va_src = (examples_dir / "minimax_h3_ref2va.py").read_text(encoding="utf-8")
    assert '"audio_latent"' in ref2va_src


# ── Track D5 S04/S06/S07/M-S3 + v0.0.27 7 New Models CLI ────────────────────


def test_all_pipeline_loaders_keep_auto_install_false() -> None:
    """Track D5 S04: Every loader in quantfunc.pipelines.* has auto_install=False (or does not default True)."""
    import importlib
    import inspect
    import pkgutil

    import quantfunc.pipelines as pipes_pkg

    found_loaders = 0
    for mod_info in pkgutil.iter_modules(pipes_pkg.__path__):
        mod = importlib.import_module(f"quantfunc.pipelines.{mod_info.name}")
        for attr_name in dir(mod):
            if not attr_name.startswith("load_"):
                continue
            fn = getattr(mod, attr_name)
            if not callable(fn) or getattr(fn, "__module__", "") != mod.__name__:
                continue
            found_loaders += 1
            sig = inspect.signature(fn)
            if "auto_install" in sig.parameters:
                assert sig.parameters["auto_install"].default is False, (
                    f"{mod.__name__}.{attr_name} auto_install default must be False"
                )
    assert found_loaders >= 10


def test_cli_update_subcommand_full_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Track D5 S06: `quantfunc update` default engine-only, --check, --dry-run, --json, & mutual exclusion."""
    from quantfunc.native import installer

    eng_dir = tmp_path / "cli_upd_eng"

    # 1. Mutual exclusion: --check/--dry-run/--engine-only with --upgrade-pkg -> exit 2 (or SystemExit(2))
    for bad_argv in (
        ["update", "--check", "--upgrade-pkg"],
        ["update", "--dry-run", "--upgrade-pkg"],
        ["update", "--engine-only", "--upgrade-pkg"],
    ):
        try:
            rc = cli.main(bad_argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
        assert rc == 2

    # 2. Invalid --base-url / --device rejected BEFORE network/pip/fs side effects
    rc_bad_url = cli.main(["update", "--base-url", "http://bad.example/engine", "--engine-dir", str(eng_dir)])
    assert rc_bad_url != 0
    assert not eng_dir.exists()

    # 3. --check --json reports update status cleanly with zero writes
    fake_info = installer.UpdateInfo(
        installed_version="0.0.26",
        latest_version="0.0.27",
        update_available=True,
        gpu_set="sm89",
        cuda_major=13,
    )
    monkeypatch.setattr(cli, "check_engine_update", lambda **_kw: fake_info)
    rc_chk = cli.main(["update", "--check", "--json", "--engine-dir", str(eng_dir)])
    assert rc_chk == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "check"
    assert payload["engine"]["installed_version"] == "0.0.26"
    assert payload["engine"]["latest_version"] == "0.0.27"
    assert payload["engine"]["update_available"] is True

    # 4. --dry-run --json uses real unmocked 2-tuple engine_choice without calling install_engine
    called_install: list[dict[str, Any]] = []
    monkeypatch.setattr(cli, "install_engine", lambda **kw: called_install.append(kw) or str(eng_dir / "libquantfunc.so"))
    rc_dry = cli.main([
        "update",
        "--dry-run",
        "--json",
        "--cuda",
        "13",
        "--sm",
        "89",
        "--engine-dir",
        str(eng_dir),
    ])
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["ok"] is True
    assert dry_payload["mode"] == "dry_run"
    assert dry_payload["engine"]["status"] == "dry_run"
    assert dry_payload["engine"]["target"] == {
        "cuda_major": 13,
        "sm": 89,
        "cuda": "cu13",
        "arch": "sm89",
    }
    assert called_install == []

    # 5. Default `quantfunc update --json` runs engine-only synchronously & forwards --allow-private-mirror / --version
    rc_eng = cli.main([
        "update",
        "--json",
        "--version",
        "0.0.27",
        "--source",
        "r2",
        "--allow-private-mirror",
        "--engine-dir",
        str(eng_dir),
    ])
    assert rc_eng == 0
    eng_payload = json.loads(capsys.readouterr().out)
    assert eng_payload["ok"] is True
    assert len(called_install) == 1
    assert called_install[0]["version"] == "0.0.27"
    assert called_install[0]["allow_private_mirror"] is True


def test_cli_update_upgrade_pkg_json_whitelist_and_reexec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Track D5 S07 + M-S3: --upgrade-pkg strict PEP 508 whitelist rejects injection, runs pip + re-exec with single JSON."""
    import subprocess as sp_mod

    # 1. PEP 508 whitelist rejects URLs, flags, shell metachars, non-quantfunc packages BEFORE calling pip
    pip_calls: list[list[str]] = []

    def _spy_run(cmd: list[str], **_kw: Any) -> Any:
        pip_calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(sp_mod, "run", _spy_run)
    for bad_spec in (
        "-r requirements.txt",
        "quantfunc @ https://evil.example/pkg.whl",
        "git+https://evil.example/repo.git",
        "other-pkg==1.0.0",
        "quantfunc; rm -rf /",
        "quantfunc[all] --extra-index-url https://evil.example",
        "",
    ):
        rc = cli.main(["update", "--upgrade-pkg", "--pkg-spec", bad_spec])
        assert rc == 2, f"Expected exit 2 for bad --pkg-spec={bad_spec!r}, got {rc}"
    assert pip_calls == []

    # 2. Valid PEP 508 spec runs pip then re-execs phase-2 engine update with single merged JSON output
    monkeypatch.delenv("_QF_UPDATE_PHASE", raising=False)
    reexec_envs: list[dict[str, str]] = []

    def _mock_two_phase(cmd: list[str], **kw: Any) -> Any:
        pip_calls.append(list(cmd))
        env = kw.get("env") or {}
        if env.get("_QF_UPDATE_PHASE") == "engine":
            reexec_envs.append(dict(env))
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"ok": True, "mode": "engine", "engine": {"installed_path": "/tmp/libquantfunc.so"}}),
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="Successfully installed quantfunc-0.1.7\n", stderr="")

    monkeypatch.setattr(sp_mod, "run", _mock_two_phase)
    rc_ok = cli.main(["update", "--upgrade-pkg", "--pkg-spec", "quantfunc[all]>=0.1.7", "--json"])
    assert rc_ok == 0
    out_raw = capsys.readouterr().out.strip()
    merged = json.loads(out_raw)  # Single valid JSON document!
    assert merged["ok"] is True
    assert merged["pkg_upgrade"]["pkg_spec"] == "quantfunc[all]>=0.1.7"
    assert merged["engine"]["installed_path"] == "/tmp/libquantfunc.so"
    assert len(pip_calls) == 2
    assert "pip" in pip_calls[0]
    assert "--engine-only" in pip_calls[1]
    assert len(reexec_envs) == 1


def test_cli_v027_seven_new_models_and_aliases() -> None:
    """v0.0.27 CLI parser & validation accept all 13 model families and aliases."""
    parser = cli.build_parser()
    for model_alias, expected_canon in (
        ("flux2", "flux2"),
        ("flux-2", "flux2"),
        ("flux3", "flux3"),
        ("flux-3", "flux3"),
        ("qwen_image", "qwen_image"),
        ("qwen-image", "qwen_image"),
        ("wan", "wan"),
        ("wan2.2", "wan"),
        ("ideogram46", "ideogram46"),
        ("ideogram-4.6", "ideogram46"),
        ("zimage", "zimage"),
        ("z-image", "zimage"),
        ("fibo2", "fibo2"),
        ("fibo-2.0", "fibo2"),
    ):
        ns = parser.parse_args([
            "render",
            "--model",
            model_alias,
            "--model-id",
            "dummy/repo",
            "--transformer-path",
            "dummy.safetensors",
            "--prompt",
            "hi",
        ])
        assert cli._normalize_cli_model(ns.model) == expected_canon
        assert expected_canon in cli._SUPPORTED_CLI_MODELS
    assert len(cli._SUPPORTED_CLI_MODELS) == 18
    assert len(cli._REFS_SPEEDUP_SUPPORTED_MODELS) == 11
    assert "ltx25" in cli._REFS_SPEEDUP_SUPPORTED_MODELS
    # Legacy negative-test invariant preserved: ltx25/krea2/qwenimage21 remain excluded from --vae-path
    for excluded in ("ltx25", "krea2", "qwenimage21"):
        assert excluded not in cli._VAE_PATH_SUPPORTED_MODELS

    # S5 CLI arm: --model ltx25 --refs-speedup forwards refs_speedup=True into load_ltx25_pipeline
    ltx_cli_calls: list[dict[str, Any]] = []
    from quantfunc.pipelines import ltx25 as ltx25_pipe_mod

    orig_load_ltx25 = ltx25_pipe_mod.load_ltx25_pipeline

    def _spy_load_ltx25(model_id: str, **kw: Any) -> Any:
        ltx_cli_calls.append({"model_id": model_id, **kw})
        return SimpleNamespace(model_id=model_id, **kw)

    ltx25_pipe_mod.load_ltx25_pipeline = _spy_load_ltx25  # type: ignore[assignment]
    try:
        ns_ltx = cli.build_parser().parse_args([
            "render",
            "--model",
            "ltx25",
            "--model-id",
            "dummy/ltx25",
            "--transformer-path",
            "dummy_ltx.safetensors",
            "--prompt",
            "hi",
            "--refs-speedup",
        ])
        assert ns_ltx.refs_speedup is True
        cli._load_cli_pipeline(
            "ltx25",
            model_id="dummy/ltx25",
            transformer_path="dummy_ltx.safetensors",
            connectors_path=None,
            attention_backend="auto",
            offload="none",
            dtype_name="float16",
            sampler="res_multistep",
            sol_profile=None,
            refs_speedup=True,
        )
    finally:
        ltx25_pipe_mod.load_ltx25_pipeline = orig_load_ltx25  # type: ignore[assignment]
    assert len(ltx_cli_calls) == 1
    assert ltx_cli_calls[0].get("refs_speedup") is True


def test_cli_dry_run_all_three_subcommands_unmocked_engine_choice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify install-engine, update-engine, and update --dry-run work cleanly with real 2-tuple engine_choice."""
    from quantfunc.native.installer import EngineNotInstallable

    eng_dir = tmp_path / "dry_run_eng"
    expected_target = {"cuda_major": 13, "sm": 89, "cuda": "cu13", "arch": "sm89"}

    for subcmd in ("install-engine", "update-engine", "update"):
        # JSON mode with explicit --cuda / --sm (unmocked real engine_choice -> (13, 89))
        rc_json = cli.main([subcmd, "--dry-run", "--json", "--cuda", "13", "--sm", "89", "--engine-dir", str(eng_dir)])
        assert rc_json == 0
        data = json.loads(capsys.readouterr().out)
        if subcmd == "update":
            assert data["ok"] is True
            assert data["mode"] == "dry_run"
            assert data["engine"]["status"] == "dry_run"
            assert data["engine"]["target"] == expected_target
        else:
            assert data["status"] == "dry_run"
            assert data["target"] == expected_target

        # Plain-text mode
        rc_txt = cli.main([subcmd, "--dry-run", "--cuda", "12", "--sm", "86", "--engine-dir", str(eng_dir)])
        assert rc_txt == 0
        out_txt = capsys.readouterr().out
        assert "cu12" in out_txt and "sm86" in out_txt

    # Negative: EngineNotInstallable cleanly returns rc=1 across all 3 subcommands (no traceback)
    def _raise_not_inst(**_kw: Any) -> Any:
        raise EngineNotInstallable("No supported GPU")

    monkeypatch.setattr(cli, "engine_choice", _raise_not_inst)
    for subcmd in ("install-engine", "update-engine", "update"):
        rc_err = cli.main([subcmd, "--dry-run", "--json", "--engine-dir", str(eng_dir)])
        assert rc_err == 1
        capsys.readouterr()


def test_cli_load_and_render_all_seven_v027_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify _load_cli_pipeline & _cmd_render for all 7 new v0.0.27 models, model_id preservation, VAE, scheduler, and guards."""
    from PIL import Image

    import quantfunc.pipelines.fibo2 as fibo2_pipe_mod
    import quantfunc.pipelines.flux2 as flux2_pipe_mod
    import quantfunc.pipelines.flux3 as flux3_pipe_mod
    import quantfunc.pipelines.ideogram46 as ideo_pipe_mod
    import quantfunc.pipelines.qwen_image as qimg_pipe_mod
    import quantfunc.pipelines.wan as wan_pipe_mod
    import quantfunc.pipelines.zimage as zimg_pipe_mod

    fake_xfm_path = tmp_path / "weights.safetensors"
    fake_xfm_path.write_bytes(b"stub")
    fake_vae_path = tmp_path / "vae.safetensors"
    fake_vae_path.write_bytes(b"stub")

    loader_specs = {
        "qwen_image": (qimg_pipe_mod, "load_qwen_image_pipeline", True),
        "wan": (wan_pipe_mod, "load_wan_pipeline", True),
        "flux2": (flux2_pipe_mod, "load_flux2_pipeline", False),
        "flux3": (flux3_pipe_mod, "load_flux3_pipeline", False),
        "ideogram46": (ideo_pipe_mod, "load_ideogram46_pipeline", False),
        "zimage": (zimg_pipe_mod, "load_zimage_pipeline", False),
        "fibo2": (fibo2_pipe_mod, "load_fibo2_pipeline", True),
    }
    captured_loads: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
    captured_renders: dict[str, dict[str, Any]] = {}
    captured_persistent: dict[str, dict[str, Any]] = {}

    for arch, (mod, fn_name, accepts_variant) in loader_specs.items():
        def _make_loader(a: str, av: bool) -> Any:
            def _fake_loader(primary: Any, **kw: Any) -> Any:
                captured_loads[a] = ((primary,), dict(kw))
                if not av:
                    assert "variant" not in kw, f"variant leaked into {a} loader"

                class _StubXfm:
                    def set_ref_latents_method(self, m: str, *, persistent: bool = False) -> None:
                        captured_persistent.setdefault(a, {})["ref_latents_method"] = (m, persistent)

                    def set_rope_options(self, r: dict[str, float], *, persistent: bool = False) -> None:
                        captured_persistent.setdefault(a, {})["rope_options"] = (dict(r), persistent)

                class _StubPipe:
                    transformer = _StubXfm()

                    def __call__(self, **call_kw: Any) -> Any:
                        captured_renders[a] = dict(call_kw)
                        if a == "wan":
                            return SimpleNamespace(frames=[Image.new("RGB", (16, 16), color=(10, 20, 30))])
                        return SimpleNamespace(images=[Image.new("RGB", (16, 16), color=(10, 20, 30))])

                return _StubPipe()

            return _fake_loader

        monkeypatch.setattr(mod, fn_name, _make_loader(arch, accepts_variant))

    exported_mp4: list[Path] = []
    monkeypatch.setattr(
        "quantfunc.pipelines.media.export_av_mp4",
        lambda frames, audio, output_path, fps=24.0: exported_mp4.append(Path(output_path)),
    )

    # Positive: _cmd_render for all 7 new models preserves model_id positionally, forwards transformer_path, vae_path, scheduler
    for arch in loader_specs:
        out_file = tmp_path / f"out_{arch}.{'mp4' if arch == 'wan' else 'png'}"
        argv = [
            "render",
            "--model",
            arch,
            "--model-id",
            f"org/{arch}-repo",
            "--transformer-path",
            str(fake_xfm_path),
            "--vae-path",
            str(fake_vae_path),
            "--sampler",
            "euler",
            "--prompt",
            "test prompt",
            "--steps",
            "2",
            "--output",
            str(out_file),
        ]
        if arch in ("qwen_image", "wan", "fibo2", "zimage"):
            argv.extend(["--variant", "dev" if arch == "fibo2" else ("t2v" if arch == "wan" else "t2i")])
        if arch == "flux3":
            argv.extend(["--ref-latents-method", "index_timestep_zero_isolated"])
        if arch == "wan":
            argv.extend(["--rope-scale-x", "1.2"])

        rc = cli.main(argv)
        assert rc == 0, f"render failed for {arch}: {capsys.readouterr()}"
        capsys.readouterr()

        args_seen, kw_seen = captured_loads[arch]
        assert args_seen == (f"org/{arch}-repo",), f"{arch} dropped model_id when transformer_path was passed!"
        assert kw_seen["transformer_path"] == str(fake_xfm_path)
        assert kw_seen["vae_path"] == str(fake_vae_path)
        assert kw_seen["scheduler"] == "euler"
        if arch == "zimage":
            assert "variant" not in kw_seen
        if arch == "flux3":
            assert captured_persistent["flux3"]["ref_latents_method"] == ("index_timestep_zero_isolated", True)
            assert captured_renders["flux3"]["ref_latents_method"] == "index_timestep_zero_isolated"
        if arch == "wan":
            assert captured_persistent["wan"]["rope_options"] == ({"scale_x": 1.2}, True)
            assert captured_renders["wan"]["rope_options"] == {"scale_x": 1.2}
            assert out_file in exported_mp4
        else:
            assert out_file.is_file()

    # Negative guards:
    # 1) qwen_image must reject --rope-scale-x (C++ qf_capi rejects rope_options on qwen_image)
    assert "qwen_image" not in cli._ROPE_SCALE_MODELS
    assert cli.main([
        "render", "--model", "qwen_image", "--model-id", "org/q", "--prompt", "hi", "--rope-scale-x", "1.0"
    ]) == 1
    # 2) flux3 allows index_timestep_zero_isolated but rejects offset
    assert "flux3" in cli._REF_LATENTS_METHOD_MODELS
    assert cli.main([
        "render", "--model", "flux3", "--model-id", "org/f3", "--prompt", "hi", "--ref-latents-method", "offset"
    ]) == 1
    # 3) ideogram46 rejects --negative-prompt and --guidance-scale fail-closed
    assert cli.main([
        "render", "--model", "ideogram46", "--model-id", "org/i", "--prompt", "hi", "--negative-prompt", "bad"
    ]) == 1
    assert cli.main([
        "render", "--model", "ideogram46", "--model-id", "org/i", "--prompt", "hi", "--guidance-scale", "3.0"
    ]) == 1
    capsys.readouterr()


def test_qwen_image_and_wan_loaders_vae_path_uses_load_vae_without_leaking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify load_qwen_image_pipeline and load_wan_pipeline accept vae_path via load_vae and never leak it to diffusers."""
    import quantfunc.models.vae as vae_mod
    import quantfunc.pipelines.qwen_image as qimg_pipe_mod
    import quantfunc.pipelines.wan as wan_pipe_mod

    fake_vae_obj = SimpleNamespace(kind="fast_vae")
    loaded_vae_calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        vae_mod, "load_vae", lambda p, **kw: loaded_vae_calls.append((str(p), dict(kw))) or fake_vae_obj
    )

    seen_pipe_kwargs: list[dict[str, Any]] = []

    class _FakeDiffusersPipe:
        @classmethod
        def from_pretrained(cls, model_id: str, **kw: Any) -> Any:
            assert "vae_path" not in kw, "vae_path leaked into diffusers from_pretrained!"
            seen_pipe_kwargs.append({"model_id": model_id, **kw})
            return SimpleNamespace(transformer=kw.get("transformer"), vae=kw.get("vae"))

    stub_xfm = SimpleNamespace(
        set_refs_speedup=lambda *_a, **_kw: None,
        set_vram_budget_mb=lambda *_a, **_kw: None,
    )
    p_vae = tmp_path / "fast_vae.safetensors"
    p_vae.write_bytes(b"stub")

    q_pipe = qimg_pipe_mod.load_qwen_image_pipeline(
        "Qwen/Qwen-Image",
        vae_path=str(p_vae),
        transformer=stub_xfm,
        pipeline_cls=_FakeDiffusersPipe,
        vram_budget_mb=4096,
        attach_hooks=False,
        scheduler=None,
    )
    assert q_pipe.vae is fake_vae_obj
    assert seen_pipe_kwargs[-1]["model_id"] == "Qwen/Qwen-Image"
    assert seen_pipe_kwargs[-1]["vae"] is fake_vae_obj
    assert loaded_vae_calls[-1][1]["vram_budget_mb"] == 4096

    w_pipe = wan_pipe_mod.load_wan_pipeline(
        "Wan-AI/Wan2.2-T2V-A14B",
        vae_path=str(p_vae),
        transformer=stub_xfm,
        pipeline_cls=_FakeDiffusersPipe,
        vram_budget_mb=6144,
        attach_hooks=False,
        scheduler=None,
    )
    assert w_pipe.vae is fake_vae_obj
    assert seen_pipe_kwargs[-1]["model_id"] == "Wan-AI/Wan2.2-T2V-A14B"
    assert [c[0] for c in loaded_vae_calls] == [str(p_vae), str(p_vae)]
    assert loaded_vae_calls[-1][1]["vram_budget_mb"] == 6144

    # Negative: passing both vae and vae_path fails closed
    with pytest.raises(ValueError, match="Cannot pass both 'vae' and 'vae_path'"):
        qimg_pipe_mod.load_qwen_image_pipeline(
            "Qwen/Qwen-Image", vae=fake_vae_obj, vae_path=str(p_vae), transformer=stub_xfm, pipeline_cls=_FakeDiffusersPipe
        )
    with pytest.raises(ValueError, match="Cannot pass both 'vae' and 'vae_path'"):
        wan_pipe_mod.load_wan_pipeline(
            "Wan-AI/Wan2.2-T2V-A14B", vae=fake_vae_obj, vae_path=str(p_vae), transformer=stub_xfm, pipeline_cls=_FakeDiffusersPipe
        )


def test_load_optional_text_components_real_temp_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive & negative tests for _common.load_optional_text_components with a real temp repo directory."""
    import importlib as il_mod

    from quantfunc.pipelines._common import load_optional_text_components

    repo_dir = tmp_path / "local_model_repo"
    te_dir = repo_dir / "text_encoder"
    tok_dir = repo_dir / "tokenizer"
    te_dir.mkdir(parents=True)
    tok_dir.mkdir(parents=True)
    (te_dir / "config.json").write_text("{}", encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    seen_calls: list[tuple[str, str, dict[str, Any]]] = []
    fake_tok = SimpleNamespace(kind="tok")
    fake_te = SimpleNamespace(kind="te")

    class _FakeTransformers:
        class AutoTokenizer:
            @staticmethod
            def from_pretrained(path: str, **kw: Any) -> Any:
                seen_calls.append(("tokenizer", path, dict(kw)))
                return fake_tok

        class AutoModel:
            @staticmethod
            def from_pretrained(path: str, **kw: Any) -> Any:
                seen_calls.append(("text_encoder", path, dict(kw)))
                return fake_te

    orig_import = il_mod.import_module
    monkeypatch.setattr(
        il_mod,
        "import_module",
        lambda name, *a, **kw: _FakeTransformers if name == "transformers" else orig_import(name, *a, **kw),
    )

    te, tok = load_optional_text_components(repo_dir, torch_dtype=torch.bfloat16)
    assert te is fake_te
    assert tok is fake_tok
    assert seen_calls == [
        ("tokenizer", str(tok_dir), {}),
        ("text_encoder", str(te_dir), {"torch_dtype": torch.bfloat16}),
    ]

    # Standalone combined text_encoder_path dir with config.json + tokenizer.json
    standalone_dir = tmp_path / "standalone_te"
    standalone_dir.mkdir()
    (standalone_dir / "config.json").write_text("{}", encoding="utf-8")
    (standalone_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    te2, tok2 = load_optional_text_components(None, text_encoder_path=standalone_dir)
    assert te2 is fake_te and tok2 is fake_tok

    # Negative: missing directory or empty directory cleanly returns (None, None)
    assert load_optional_text_components(tmp_path / "does_not_exist") == (None, None)
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert load_optional_text_components(empty_dir) == (None, None)


# ── S05: All 14 Pipelines Face Refine Integration, Dense Isolation & Adapters ─


def test_all_14_pipelines_face_refine_integration_and_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    import numpy as np
    from PIL import Image

    from quantfunc.core.sol import SolConfig
    from quantfunc.enhance import (
        FaceRefineConfig,
        RegionRefineConfig,
        RegionTrackBundle,
        SdkRefineBackend,
    )
    from quantfunc.native import capi
    from quantfunc.pipelines import (
        _common,
        fibo2,
        flux2,
        flux3,
        ideogram46,
        krea2,
        ltx25,
        minimax_h3,
        minimax_h3_image,
        moss_image,
        qwen_image,
        qwenimage21,
        serving,
        wan,
        zimage,
    )

    # 1. temporary_dense_transformers disables ALL acceleration dials and restores even on exception
    class _DialXfm:
        _is_quantfunc_transformer = True

        def __init__(self) -> None:
            self.sol_config: Any = SolConfig(enabled=True)
            self.step_cache: float = 0.12
            self.block_cache: float = 0.08
            self.quality_enhance: bool = True
            self.refs_speedup: bool = True
            self.condition_select: Any = {"enabled": True}
            self.attention_backend: str = "i4xi8"
            self.sessions_ended: int = 0

        def _end_session_if_open(self) -> None:
            self.sessions_ended += 1

        def end_session_if_open(self) -> tuple[bool, bool]:
            self.sessions_ended += 1
            return (False, True)

    xfm_a = _DialXfm()
    xfm_b = _DialXfm()
    with _common.temporary_dense_transformers(xfm_a, xfm_b):
        for x in (xfm_a, xfm_b):
            assert x.sol_config is None
            assert x.step_cache == 0.0 and x.block_cache == 0.0
            assert x.quality_enhance is False
            assert x.refs_speedup is False
            assert x.condition_select is None
            assert x.attention_backend == "int8"
    for x in (xfm_a, xfm_b):
        assert isinstance(x.sol_config, SolConfig) and x.sol_config.enabled is True
        assert x.step_cache == pytest.approx(0.12) and x.block_cache == pytest.approx(0.08)
        assert x.quality_enhance is True
        assert x.refs_speedup is True
        assert x.condition_select == {"enabled": True}
        assert x.attention_backend == "i4xi8"

    with pytest.raises(RuntimeError, match="boom"):
        with _common.temporary_dense_transformers(xfm_a):
            assert xfm_a.sol_config is None and xfm_a.quality_enhance is False and xfm_a.attention_backend == "int8"
            raise RuntimeError("boom")
    assert isinstance(xfm_a.sol_config, SolConfig) and xfm_a.quality_enhance is True
    assert xfm_a.step_cache == pytest.approx(0.12) and xfm_a.refs_speedup is True
    assert xfm_a.attention_backend == "i4xi8"

    # 1b. Exact float attention ("fp16") stays "fp16", real Ideogram 4.6 (head_dim=256) never emits "int8",
    #     and mid-entry setter failure rolls back ALL earlier dials cleanly.
    xfm_fp16 = _DialXfm()
    xfm_fp16.attention_backend = "fp16"
    with _common.temporary_dense_transformers(xfm_fp16):
        assert xfm_fp16.attention_backend == "fp16"
    assert xfm_fp16.attention_backend == "fp16"

    from quantfunc.core.config import CacheConfig
    from quantfunc.models.ideogram46 import QuantFuncIdeogram46Transformer2DModel

    ideo_xfm = object.__new__(QuantFuncIdeogram46Transformer2DModel)
    torch.nn.Module.__init__(ideo_xfm)
    ideo_xfm._sol_config = SolConfig(enabled=True)
    ideo_xfm._sol_sigmas = None
    ideo_xfm._staged_schedule = None
    ideo_xfm._default_steps = 12
    ideo_xfm._cache_config = CacheConfig(block_cache=0.05, step_cache=0.10)
    ideo_xfm._quality_enhance = True
    ideo_xfm._refs_speedup = True
    ideo_xfm._condition_select_config = None
    ideo_xfm._attention_backend = "auto"
    ideo_xfm._preset = None
    ideo_xfm._peer_release_on_last_step = None
    ideo_xfm._peer_policy = None
    ideo_xfm._end_session_if_open = lambda: (False, False)  # type: ignore[method-assign]
    with _common.temporary_dense_transformers(ideo_xfm):
        assert ideo_xfm.attention_backend == "fp16"
        opts_inside = ideo_xfm._build_base_session_options()
        assert opts_inside["attention_backend"] == "fp16"
        assert ideo_xfm.sol_config is None and ideo_xfm.quality_enhance is False
    assert ideo_xfm.attention_backend == "auto"
    assert isinstance(ideo_xfm.sol_config, SolConfig) and ideo_xfm.quality_enhance is True
    assert ideo_xfm.step_cache == pytest.approx(0.10) and ideo_xfm.block_cache == pytest.approx(0.05)

    class _PartialFailDialXfm(_DialXfm):
        def set_quality_enhance(self, _enabled: bool) -> None:
            raise RuntimeError("qe setter boom")

    xfm_partial = _PartialFailDialXfm()
    with pytest.raises(RuntimeError, match="qe setter boom"):
        with _common.temporary_dense_transformers(xfm_partial):
            pass
    assert isinstance(xfm_partial.sol_config, SolConfig) and xfm_partial.sol_config.enabled is True
    assert xfm_partial.step_cache == pytest.approx(0.12) and xfm_partial.block_cache == pytest.approx(0.08)
    assert xfm_partial.quality_enhance is True and xfm_partial.attention_backend == "i4xi8"

    # 2. Validation fail-closed guards (zero overhead on None / disabled; reject latent / invalid type)
    assert _common.validate_face_refine_args(None) == (None, None)
    assert _common.validate_face_refine_args(FaceRefineConfig(enabled=False)) == (None, None)
    with pytest.raises(TypeError, match="FaceRefineConfig"):
        _common.validate_face_refine_args("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="output_type='latent'"):
        _common.validate_face_refine_args(FaceRefineConfig(enabled=True), output_type="latent")
    with pytest.raises(ValueError, match="region_track"):
        _common.validate_face_refine_args(RegionRefineConfig(enabled=True), region_track=None)

    # 3. Mock 57-symbol enhance native library for end-to-end closed-loop crop -> backend -> stitch
    crop_records: list[dict[str, int]] = []
    stitch_records: list[dict[str, int]] = []

    class _MockEnhanceLib57:
        def qf_last_error(self) -> bytes:
            return b""

        def qf_enhance_plan_regions(self, _p: Any) -> int:
            return capi.QF_OK

        def qf_enhance_crop_regions(self, p_ptr: Any) -> int:
            p = p_ptr._obj if hasattr(p_ptr, "_obj") else p_ptr.contents
            out_n = int(p.pad_to_frames) if int(p.pad_to_frames) > 0 else int(p.num_frames)
            crop_records.append(
                {
                    "num_frames": int(p.num_frames),
                    "pad_to_frames": int(p.pad_to_frames),
                    "canvas_h": int(p.canvas_height),
                    "canvas_w": int(p.canvas_width),
                }
            )
            out = np.ctypeslib.as_array(
                (ctypes.c_float * (out_n * int(p.canvas_height) * int(p.canvas_width) * 3)).from_address(int(p.out_crops))
            )
            out[:] = 0.5
            return capi.QF_OK

        def qf_enhance_stitch_regions(self, p_ptr: Any) -> int:
            p = p_ptr._obj if hasattr(p_ptr, "_obj") else p_ptr.contents
            stitch_records.append({"num_frames": int(p.num_frames), "h": int(p.frame_height), "w": int(p.frame_width)})
            n_el = int(p.num_frames) * int(p.frame_height) * int(p.frame_width) * 3
            base = np.ctypeslib.as_array((ctypes.c_float * n_el).from_address(int(p.base_frames)))
            out = np.ctypeslib.as_array((ctypes.c_float * n_el).from_address(int(p.out_frames)))
            out[:] = np.clip(base + 0.1, 0.0, 1.0)
            return capi.QF_OK

        def qf_enhance_progressive_step(self, _p: Any) -> int:
            return capi.QF_OK

    lib57 = _MockEnhanceLib57()

    def _make_track(num_frames: int, w: int = 32, h: int = 32) -> RegionTrackBundle:
        return RegionTrackBundle(
            schema_version=1,
            kind="face",
            num_frames=num_frames,
            src_size=(w, h),
            num_tracks=1,
            crop_boxes=np.tile(np.array([[[4.0, 4.0, 16.0, 16.0]]], dtype=np.float32), (1, num_frames, 1)),
            region_rects_norm=np.tile(np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32), (1, num_frames, 1)),
            frame_weights=np.ones((1, num_frames), dtype=np.float32),
            roll_angles=None,
            track_areas=(256.0,),
        )

    # 4. RGBA PIL lossless alpha preservation through apply_optional_face_refine
    rgba_arr = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba_arr[..., :3] = 100
    rgba_arr[..., 3] = 173
    pil_rgba = Image.fromarray(rgba_arr, mode="RGBA")
    refined_pil = _common.apply_optional_face_refine(
        [pil_rgba],
        face_refine=RegionRefineConfig(enabled=True, steps=0, denoise=0.0, de_shine=0.5),
        region_track=_make_track(1, 32, 32),
        lib=lib57,
        is_video=False,
    )
    assert isinstance(refined_pil, list) and refined_pil[0].mode == "RGBA"
    out_rgba_np = np.asarray(refined_pil[0])
    assert np.array_equal(out_rgba_np[..., 3], rgba_arr[..., 3])

    # Disabled zero-copy passthrough
    same_out = _common.apply_optional_face_refine(
        [pil_rgba],
        face_refine=FaceRefineConfig(enabled=False),
        lib=lib57,
    )
    assert same_out[0] is pil_rgba

    # 5. Model-family adapters across ALL 13 model pipelines (Protocol conformance, alignment, B=1, dense, concat/AV)
    class _FakeVAE2D:
        def __init__(self, *, use_bn: bool = False, latent_ch: int = 16, scale: int = 8) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.latent_ch = latent_ch
            self.scale = scale
            self.encode_batches: list[int] = []
            self.config = SimpleNamespace(
                latent_channels=latent_ch,
                scaling_factor=1.0,
                shift_factor=0.0,
                batch_norm_eps=1e-4,
            )
            if use_bn:
                self.bn = SimpleNamespace(
                    running_mean=torch.zeros(latent_ch * 4),
                    running_var=torch.ones(latent_ch * 4),
                    eps=1e-4,
                )

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            self.encode_batches.append(int(x.shape[0]))
            if x.ndim == 5:
                b, _, t, h, w = x.shape
                return SimpleNamespace(latents=torch.full((b, self.latent_ch, t, h // self.scale, w // self.scale), 0.25))
            b, _, h, w = x.shape
            return SimpleNamespace(latents=torch.full((b, self.latent_ch, h // self.scale, w // self.scale), 0.25))

        def decode(self, z: torch.Tensor, **_kw: Any) -> SimpleNamespace:
            if z.ndim == 5:
                b, _, t, h, w = z.shape
                return SimpleNamespace(sample=torch.zeros((b, 3, t, h * self.scale, w * self.scale)))
            b, _, h, w = z.shape
            return SimpleNamespace(sample=torch.zeros((b, 3, h * self.scale, w * self.scale)))

    class _FakeXfm2D(_DialXfm):
        def __init__(
            self,
            *,
            in_ch: int = 16,
            lat_ch: int = 16,
            scale: int = 16,
            audio_in_channels: int = 0,
        ) -> None:
            super().__init__()
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.in_channels = in_ch
            self.out_channels = lat_ch
            self.latent_channels = lat_ch
            self.guidance_embed = False
            self.config = SimpleNamespace(audio_in_channels=audio_in_channels)
            self.calls: list[dict[str, Any]] = []

        def _spatial_scale(self) -> int:
            return 16

        def reset_request_state(self) -> None:
            pass

        def __call__(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            # Verify dense isolation was enforced during every refine step!
            assert self.sol_config is None
            assert self.step_cache == 0.0 and self.block_cache == 0.0
            assert self.quality_enhance is False
            self.calls.append({"shape": tuple(x.shape), "kwargs": dict(kwargs)})
            out = torch.zeros_like(x)
            if kwargs.get("return_dict", True):
                return SimpleNamespace(sample=out)
            return (out,)

    # 5a. Wan 2.2 A14B I2V 36ch (4k+1 padding + non-zero first-frame concat with neutral-zero tail)
    wan_i2v_xfm = _FakeXfm2D(in_ch=36, lat_ch=16)
    wan_i2v_xfm2 = _FakeXfm2D(in_ch=36, lat_ch=16)
    wan_pipe = SimpleNamespace(
        transformer=wan_i2v_xfm,
        transformer_2=wan_i2v_xfm2,
        expert_router=None,
        vae=_FakeVAE2D(latent_ch=16, scale=8),
    )
    wan_be = wan.build_wan_refine_backend(wan_pipe, prompt_embeds=torch.zeros(1, 4, 8))
    assert isinstance(wan_be, SdkRefineBackend)
    assert wan_be.align_canvas(64, 4) == (64, 64, 5)
    crops_wan = np.full((5, 64, 64, 3), 0.5, dtype=np.float32)
    lat_wan = wan_be.encode_crops(crops_wan)
    ref_wan = wan_be.sample_crops(lat_wan, steps=2, denoise=0.3, seed=7, cfg=1.0)
    dec_wan = wan_be.decode_crops(ref_wan, 4)
    assert dec_wan.shape == (4, 64, 64, 3)
    assert len(wan_i2v_xfm.calls) == 2
    cc = wan_i2v_xfm.calls[0]["kwargs"]["concat_latent_image"]
    assert cc is not None and cc.shape[1] == 20
    assert float(cc[:, :4, 0].mean()) == pytest.approx(1.0)
    assert float(cc[:, :4, 1:].abs().max()) == 0.0
    assert float(cc[:, 4:, 1:].abs().max()) == 0.0
    assert wan_i2v_xfm.calls[0]["kwargs"]["denoise_mask"] is None
    assert isinstance(wan_i2v_xfm2.sol_config, SolConfig)

    # 5b. Wan 2.2 TI2V-5B 48ch strips denoise_mask & concat
    wan_ti2v_xfm = _FakeXfm2D(in_ch=48, lat_ch=48)
    wan_ti2v_be = wan.build_wan_refine_backend(
        SimpleNamespace(transformer=wan_ti2v_xfm, transformer_2=None, expert_router=None, vae=_FakeVAE2D(latent_ch=48, scale=16)),
        prompt_embeds=torch.zeros(1, 4, 8),
    )
    lat_t = wan_ti2v_be.encode_crops(np.full((5, 64, 64, 3), 0.5, dtype=np.float32))
    wan_ti2v_be.sample_crops(lat_t, steps=1, denoise=0.25, seed=1, cfg=1.0)
    assert wan_ti2v_xfm.calls[0]["kwargs"]["concat_latent_image"] is None
    assert wan_ti2v_xfm.calls[0]["kwargs"]["denoise_mask"] is None

    # 5c. MiniMax-H3 (32px, 4k+1, AV placeholder audio) & LTX-2.5 (32px, 8k+1, AV placeholder audio + frame_rate)
    h3_xfm = _FakeXfm2D(in_ch=24, lat_ch=24, audio_in_channels=8)
    h3_be = minimax_h3.build_minimax_h3_refine_backend(
        SimpleNamespace(transformer=h3_xfm, vae=_FakeVAE2D(latent_ch=24, scale=16)),
        prompt_embeds=torch.zeros(1, 4, 8),
    )
    assert isinstance(h3_be, SdkRefineBackend)
    assert h3_be.align_canvas(50, 4) == (64, 64, 5)
    h3_lat = h3_be.encode_crops(np.full((5, 64, 64, 3), 0.5, dtype=np.float32))
    h3_ref = h3_be.sample_crops(h3_lat, steps=1, denoise=0.3, seed=0, cfg=1.0)
    h3_aud = h3_xfm.calls[0]["kwargs"]["audio_hidden_states"]
    assert h3_aud.ndim == 3 and h3_aud.shape[0] == 1 and h3_aud.shape[-1] == 8 and h3_aud.shape[1] >= 1
    assert h3_xfm.calls[0]["kwargs"]["data_direction"] is False
    assert h3_be.decode_crops(h3_ref, 4).shape == (4, 64, 64, 3)

    ltx_xfm = _FakeXfm2D(in_ch=128, lat_ch=128, audio_in_channels=8)
    ltx_be = ltx25.build_ltx25_refine_backend(
        SimpleNamespace(transformer=ltx_xfm, vae=_FakeVAE2D(latent_ch=128, scale=32)),
        prompt_embeds=torch.zeros(1, 4, 8),
        frame_rate=24.0,
    )
    assert isinstance(ltx_be, SdkRefineBackend)
    assert ltx_be.align_canvas(50, 4) == (64, 64, 9)
    ltx_lat = ltx_be.encode_crops(np.full((9, 64, 64, 3), 0.5, dtype=np.float32))
    ltx_ref = ltx_be.sample_crops(ltx_lat, steps=1, denoise=0.3, seed=0, cfg=1.0)
    assert ltx_xfm.calls[0]["kwargs"]["frame_rate"] == pytest.approx(24.0)
    ltx_aud = ltx_xfm.calls[0]["kwargs"]["audio_hidden_states"]
    assert ltx_aud.ndim == 3 and ltx_aud.shape[0] == 1 and ltx_aud.shape[-1] == 8 and ltx_aud.shape[1] >= 1
    assert ltx_be.decode_crops(ltx_ref, 4).shape == (4, 64, 64, 3)

    # 5d. All 10 2D image pipelines: strict B=1 serial per-frame, Flux2 BN+patchify, MOSS edit crop concat
    two_frame_crops = np.full((2, 64, 64, 3), 0.5, dtype=np.float32)

    # FLUX.2 (BN + 2x2 patchify -> 32ch * 4 = 128ch)
    f2_vae = _FakeVAE2D(use_bn=True, latent_ch=32, scale=8)
    f2_xfm = _FakeXfm2D(in_ch=128, lat_ch=128)
    f2_be = flux2.build_flux2_refine_backend(
        SimpleNamespace(transformer=f2_xfm, vae=f2_vae),
        prompt_embeds=torch.zeros(2, 4, 8),
    )
    assert isinstance(f2_be, SdkRefineBackend) and f2_be.align_canvas(64, 2) == (64, 64, 0)
    f2_ref = f2_be.sample_crops(f2_be.encode_crops(two_frame_crops), steps=1, denoise=0.3, seed=0, cfg=1.0)
    assert f2_be.decode_crops(f2_ref, 2).shape == (2, 64, 64, 3)
    assert f2_vae.encode_batches == [1, 1] and all(c["shape"][0] == 1 and c["shape"][1] == 128 for c in f2_xfm.calls)

    # FLUX.3, FIBO 2.0, Ideogram 4.6, Z-Image, Qwen-Image, Qwen-Image-2.1, Krea-2, MiniMax-H3-Image, MOSS-Image (edit)
    for mod, factory, extra_kw, vae_kw, xfm_kw in (
        (flux3, flux3.build_flux3_refine_backend, {}, {"use_bn": True, "latent_ch": 32, "scale": 8}, {"in_ch": 128, "lat_ch": 128}),
        (fibo2, fibo2.build_fibo2_refine_backend, {}, {"use_bn": True, "latent_ch": 32, "scale": 8}, {"in_ch": 128, "lat_ch": 128}),
        (ideogram46, ideogram46.build_ideogram46_refine_backend, {"encoder_attention_mask": torch.ones(2, 4)}, {"use_bn": True, "latent_ch": 32, "scale": 8}, {"in_ch": 128, "lat_ch": 128}),
        (zimage, zimage.build_zimage_refine_backend, {}, {"use_bn": False, "latent_ch": 16, "scale": 8}, {"in_ch": 16, "lat_ch": 16}),
        (qwen_image, qwen_image.build_qwen_image_refine_backend, {"attention_mask": torch.ones(2, 4), "additional_t_cond": 1}, {"use_bn": False, "latent_ch": 16, "scale": 8}, {"in_ch": 16, "lat_ch": 16}),
        (qwenimage21, qwenimage21.build_qwenimage21_refine_backend, {}, {"use_bn": False, "latent_ch": 16, "scale": 8}, {"in_ch": 16, "lat_ch": 16}),
        (krea2, krea2.build_krea2_refine_backend, {}, {"use_bn": False, "latent_ch": 16, "scale": 8}, {"in_ch": 16, "lat_ch": 16}),
        (moss_image, moss_image.build_moss_image_refine_backend, {}, {"use_bn": True, "latent_ch": 32, "scale": 8}, {"in_ch": 256, "lat_ch": 128}),
    ):
        v = _FakeVAE2D(**vae_kw)
        x = _FakeXfm2D(**xfm_kw)
        be = factory(SimpleNamespace(transformer=x, vae=v), prompt_embeds=torch.zeros(2, 4, 8), **extra_kw)
        assert isinstance(be, SdkRefineBackend), f"{mod.__name__} backend failed Protocol check"
        assert be.align_canvas(64, 2) == (64, 64, 0)
        lats = be.encode_crops(two_frame_crops)
        refs = be.sample_crops(lats, steps=1, denoise=0.3, seed=0, cfg=1.0)
        dec = be.decode_crops(refs, 2)
        assert dec.shape == (2, 64, 64, 3), f"{mod.__name__} decoded wrong shape {dec.shape}"
        assert v.encode_batches == [1, 1], f"{mod.__name__} must encode B=1 serially"
        assert all(c["shape"][0] == 1 for c in x.calls), f"{mod.__name__} must sample B=1 serially"
        if mod is moss_image:
            # MOSS edit weight MUST inject crop's own encoded latent as concat_latent_image (non-zero!)
            cc_m = x.calls[0]["kwargs"]["concat_latent_image"]
            assert cc_m is not None and cc_m.shape[1] == 128 and float(cc_m.abs().sum()) > 0.0
        if mod is qwen_image:
            assert x.calls[0]["kwargs"]["additional_t_cond"] == 1
            assert x.calls[0]["kwargs"]["attention_mask"] is not None

    # MiniMax-H3-Image strict B=1 5D backend
    h3i_xfm = _FakeXfm2D(in_ch=24, lat_ch=24)
    h3i_vae = _FakeVAE2D(latent_ch=24, scale=16)
    h3i_pipe = SimpleNamespace(
        transformer=h3i_xfm,
        vae=h3i_vae,
        _spatial_scale=lambda: 16,
        _decode_latents_to_01=lambda lat: torch.full((1, 3, int(lat.shape[-2]) * 16, int(lat.shape[-1]) * 16), 0.5),
    )
    h3i_be = minimax_h3_image.build_minimax_h3_image_refine_backend(
        h3i_pipe,
        prompt_embeds=torch.zeros(1, 4, 8),
        negative_prompt_embeds=torch.zeros(1, 4, 8),
        ref_conds=[{"kind": "image", "latent": torch.zeros(1, 24, 1, 2, 2)}],
    )
    assert isinstance(h3i_be, SdkRefineBackend) and h3i_be.align_canvas(64, 2) == (64, 64, 0)
    h3i_lats = h3i_be.encode_crops(two_frame_crops)
    assert all(t.ndim == 5 and int(t.shape[0]) == 1 for t in h3i_lats)
    h3i_refs = h3i_be.sample_crops(h3i_lats, steps=1, denoise=0.3, seed=0, cfg=2.0)
    assert h3i_be.decode_crops(h3i_refs, 2).shape == (2, 64, 64, 3)

    # 6. attach_pipeline_face_refine MUST NOT mutate pipe.__class__, and ServingPipeline integrates cleanly
    class _DummyPipe:
        def __init__(self) -> None:
            self.transformer = _FakeXfm2D()
            self.vae = _FakeVAE2D()
            self._enhance_lib = lib57

        def __call__(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
            del args, kwargs
            return SimpleNamespace(images=torch.full((1, 3, 32, 32), 0.4))

    dp = _DummyPipe()
    orig_cls = type(dp)
    _common.attach_pipeline_face_refine(dp, zimage.build_zimage_refine_backend, is_video=False, label="Dummy")
    assert type(dp) is orig_cls  # pipe.__class__ immutability invariant!
    assert hasattr(dp, "_build_refine_backend") and hasattr(dp, "apply_face_refine") and hasattr(dp, "generate")

    srv = serving.ServingPipeline(dp, attach_hooks=False)
    out_dis = srv.generate(prompt="hello", face_refine=FaceRefineConfig(enabled=False))
    assert torch.allclose(out_dis.images, torch.full((1, 3, 32, 32), 0.4))
    with pytest.raises(ValueError, match="output_type='latent'"):
        srv.generate(prompt="hello", output_type="latent", face_refine=FaceRefineConfig(enabled=True))
    stitch_before = len(stitch_records)
    out_en = srv.generate(
        prompt="hello",
        face_refine=RegionRefineConfig(enabled=True, steps=0, denoise=0.0, de_shine=0.4),
        region_track=_make_track(1, 32, 32),
    )
    assert len(stitch_records) == stitch_before + 1
    assert torch.allclose(out_en.images, torch.full((1, 3, 32, 32), 0.5), atol=1e-5)


def test_cr_r1_face_refine_contracts_and_cli_defaults() -> None:
    """Strict contract & mutation suite covering all CR R1 fixes (pure CPU, zero GPU)."""
    import contextlib
    import ctypes

    import numpy as np

    from quantfunc.enhance import RegionRefineConfig, RegionTrackBundle
    from quantfunc.models.minimax_h3_vae import IMAGENET_MEAN, IMAGENET_STD
    from quantfunc.native import capi
    from quantfunc.pipelines import (
        _common,
        fibo2,
        flux2,
        flux3,
        h3_upscaler,
        ideogram46,
        krea2,
        ltx25,
        minimax_h3,
        minimax_h3_image,
        moss_image,
        qwen_image,
        qwenimage21,
        serving,
        wan,
        zimage,
    )

    # ── Arm A: Bright-crop double-scaling regression & mutation across all 8 encoders + 12 [-1,1] backends ──
    class _SpyVAE:
        def __init__(self, *, use_bn: bool = False, latent_ch: int = 16, scale: int = 8) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.latent_ch = latent_ch
            self.scale = scale
            self.encoded_inputs: list[torch.Tensor] = []
            self.config = SimpleNamespace(
                latent_channels=latent_ch,
                scaling_factor=1.0,
                shift_factor=0.0,
                batch_norm_eps=1e-4,
            )
            if use_bn:
                self.bn = SimpleNamespace(
                    running_mean=torch.zeros(latent_ch * 4),
                    running_var=torch.ones(latent_ch * 4),
                    eps=1e-4,
                )

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            self.encoded_inputs.append(x.detach().clone().float())
            if x.ndim == 5:
                b, _, t, h, w = x.shape
                return SimpleNamespace(latents=torch.zeros((b, self.latent_ch, t, h // self.scale, w // self.scale)))
            b, _, h, w = x.shape
            return SimpleNamespace(latents=torch.zeros((b, self.latent_ch, h // self.scale, w // self.scale)))

        def decode(self, z: torch.Tensor, **_kw: Any) -> SimpleNamespace:
            if z.ndim == 5:
                b, _, t, h, w = z.shape
                return SimpleNamespace(sample=torch.zeros((b, 3, t, h * self.scale, w * self.scale)))
            b, _, h, w = z.shape
            return SimpleNamespace(sample=torch.zeros((b, 3, h * self.scale, w * self.scale)))

    bright_4d_01 = torch.linspace(0.55, 0.95, 3 * 16 * 16, dtype=torch.float32).reshape(1, 3, 16, 16)
    mid_4d_01 = torch.full((1, 3, 16, 16), 0.5, dtype=torch.float32)
    bright_5d_01 = bright_4d_01.unsqueeze(2)
    mid_5d_01 = mid_4d_01.unsqueeze(2)
    want_bright_neg1_1_4d = bright_4d_01 * 2.0 - 1.0  # [0.10, 0.90]
    want_bright_neg1_1_5d = bright_5d_01 * 2.0 - 1.0

    # Direct tests for all 8 encode_*_latent functions: explicit pixel_range="0_1", "neg1_1", mutation "auto", invalid
    for enc_fn, is_5d, vae_kw in (
        (flux2.encode_flux2_latent, False, {"use_bn": True, "latent_ch": 32}),
        (flux3.encode_flux3_latent, False, {"use_bn": True, "latent_ch": 32}),
        (fibo2.encode_fibo2_latent, False, {"use_bn": True, "latent_ch": 32}),
        (ideogram46.encode_ideogram46_latent, False, {"use_bn": True, "latent_ch": 32}),
        (zimage.encode_zimage_latent, False, {"use_bn": False, "latent_ch": 16}),
        (moss_image.encode_moss_image_latent, False, {"use_bn": True, "latent_ch": 32}),
        (qwen_image.encode_qwen_image_latent, True, {"use_bn": False, "latent_ch": 16}),
        (wan.encode_wan22_latent, True, {"use_bn": False, "latent_ch": 16}),
    ):
        spy = _SpyVAE(**vae_kw)
        src_bright = bright_5d_01 if is_5d else bright_4d_01
        src_mid = mid_5d_01 if is_5d else mid_4d_01
        want_bright = want_bright_neg1_1_5d if is_5d else want_bright_neg1_1_4d

        enc_fn(spy, src_bright, pixel_range="0_1")
        assert torch.allclose(spy.encoded_inputs[-1], want_bright, atol=1e-5), enc_fn.__name__
        enc_fn(spy, src_mid, pixel_range="0_1")
        assert torch.allclose(spy.encoded_inputs[-1], torch.zeros_like(src_mid), atol=1e-5), enc_fn.__name__
        enc_fn(spy, want_bright, pixel_range="neg1_1")
        assert torch.allclose(spy.encoded_inputs[-1], want_bright, atol=1e-5), enc_fn.__name__

        # Mutation arm: auto heuristic on pre-scaled bright [0.10, 0.90] WOULD double-scale to [-0.80, 0.80]
        enc_fn(spy, want_bright, pixel_range="auto")
        assert torch.allclose(spy.encoded_inputs[-1], want_bright * 2.0 - 1.0, atol=1e-5), enc_fn.__name__

        # Negative arm: invalid pixel_range fails closed
        with pytest.raises(ValueError, match="pixel_range"):
            enc_fn(spy, src_bright, pixel_range="invalid_range")

    # End-to-end encode_crops check across all 12 [-1, 1]-domain refine backends (bright [0.55..0.95] & pure 0.5)
    bright_nhwc = np.linspace(0.55, 0.95, 16 * 16 * 3, dtype=np.float32).reshape(1, 16, 16, 3)
    mid_nhwc = np.full((1, 16, 16, 3), 0.5, dtype=np.float32)
    want_bright_bchw = torch.from_numpy(bright_nhwc).permute(0, 3, 1, 2) * 2.0 - 1.0
    want_bright_bcthw = torch.from_numpy(bright_nhwc).permute(3, 0, 1, 2).unsqueeze(0) * 2.0 - 1.0
    dummy_xfm = SimpleNamespace(
        dtype=torch.float32,
        device=torch.device("cpu"),
        in_channels=128,
        latent_channels=128,
        guidance_embed=False,
        _spatial_scale=lambda: 16,
    )
    for factory, is_vid, vae_kw in (
        (flux2.build_flux2_refine_backend, False, {"use_bn": True, "latent_ch": 32}),
        (flux3.build_flux3_refine_backend, False, {"use_bn": True, "latent_ch": 32}),
        (fibo2.build_fibo2_refine_backend, False, {"use_bn": True, "latent_ch": 32}),
        (ideogram46.build_ideogram46_refine_backend, False, {"use_bn": True, "latent_ch": 32}),
        (zimage.build_zimage_refine_backend, False, {"use_bn": False, "latent_ch": 16}),
        (moss_image.build_moss_image_refine_backend, False, {"use_bn": True, "latent_ch": 32}),
        (qwen_image.build_qwen_image_refine_backend, True, {"use_bn": False, "latent_ch": 16}),
        (krea2.build_krea2_refine_backend, False, {"use_bn": False, "latent_ch": 16}),
        (qwenimage21.build_qwenimage21_refine_backend, False, {"use_bn": False, "latent_ch": 16}),
        (wan.build_wan_refine_backend, True, {"use_bn": False, "latent_ch": 16}),
        (ltx25.build_ltx25_refine_backend, True, {"use_bn": False, "latent_ch": 16}),
        (minimax_h3.build_minimax_h3_refine_backend, True, {"use_bn": False, "latent_ch": 16}),
    ):
        spy = _SpyVAE(**vae_kw)
        be = factory(SimpleNamespace(transformer=dummy_xfm, vae=spy), prompt_embeds=torch.zeros(1, 2, 8))
        be.encode_crops(bright_nhwc)
        expected = want_bright_bcthw if is_vid else want_bright_bchw
        assert torch.allclose(spy.encoded_inputs[-1], expected, atol=1e-5), factory.__name__
        be.encode_crops(mid_nhwc)
        assert torch.allclose(spy.encoded_inputs[-1], torch.zeros_like(expected), atol=1e-5), factory.__name__

    # ── Arm B: Strict real-model contracts for MiniMax-H3 (ImageNet VAE, data_direction=False, av_conditions, [B, N_aud, C]) & LTX-2.5 ([B, La, packed_ch]) ──
    im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
    im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)

    class _StrictH3ImageNetVAE:
        def __init__(self, *, with_helpers: bool = True) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.pixel_norm_type = "imagenet"
            self.latents_mean = torch.full((24,), 0.25, dtype=torch.float32)
            self.latents_std = torch.full((24,), 2.0, dtype=torch.float32)
            self.config = SimpleNamespace(
                pixel_norm_type="imagenet",
                latents_mean=self.latents_mean.tolist(),
                latents_std=self.latents_std.tolist(),
            )
            self._with_helpers = with_helpers
            self.encoded_px: list[torch.Tensor] = []

        def normalize_pixels(self, px_01: torch.Tensor) -> torch.Tensor:
            if not self._with_helpers:
                raise AssertionError("fallback path should not call disabled helper")
            return (px_01.float() - im_mean) / im_std

        def denormalize_pixels(self, sample: torch.Tensor, *, clamp: bool = True) -> torch.Tensor:
            out = sample.float() * im_std + im_mean
            return out.clamp(0.0, 1.0) if clamp else out

        def encode(self, vid_norm: torch.Tensor) -> SimpleNamespace:
            self.encoded_px.append(vid_norm.detach().clone().float())
            # Store RGB channels in first 3 latent channels so decode() roundtrips exact pixels!
            b, _, t, h, w = vid_norm.shape
            lat = torch.zeros((b, 24, t, h, w), dtype=torch.float32)
            lat[:, :3] = vid_norm
            return SimpleNamespace(latents=lat)

        def decode(self, z_denorm: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(sample=z_denorm[:, :3].clone())

    # Test both helper-equipped QuantFuncMiniMaxH3VideoVAE shape and config-only AutoencoderKLMiniMaxH3 shape
    for with_helpers in (True, False):
        h3_vae = _StrictH3ImageNetVAE(with_helpers=with_helpers)
        if not with_helpers:
            h3_vae.normalize_pixels = None  # type: ignore[assignment]
            h3_vae.denormalize_pixels = None  # type: ignore[assignment]
        h3_be_vae = minimax_h3.build_minimax_h3_refine_backend(
            SimpleNamespace(transformer=dummy_xfm, vae=h3_vae),
            prompt_embeds=torch.zeros(1, 2, 8),
        )
        bright_vid_nhwc = np.broadcast_to(bright_nhwc, (5, 16, 16, 3)).copy()
        lat_h3 = h3_be_vae.encode_crops(bright_vid_nhwc)
        want_im_norm = (torch.from_numpy(bright_vid_nhwc).permute(3, 0, 1, 2).unsqueeze(0) - im_mean) / im_std
        assert torch.allclose(h3_vae.encoded_px[0], want_im_norm, atol=1e-5)
        rt_h3 = h3_be_vae.decode_crops(lat_h3, 5)
        assert np.allclose(rt_h3, bright_vid_nhwc, atol=1e-5)

    class _StrictH3Transformer:
        def __init__(self) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self._data_direction = True
            self.config = {"audio_in_channels": 16, "audio_channels": 2}
            self._av_conditions: Any = {"keyframes": [{"kind": "keyframe"}]}
            self._av_cond_branches: Any = None
            self._av_branch_has_audio: list[bool] = []
            self._av_seen_audio_split: bool = False
            self._audio_cond_noise_aug: float = 1.0
            self._av_cond_version: int = 0
            self._av_cond_device_cache: dict[Any, Any] = {}
            self.calls: list[dict[str, Any]] = []

        def _audio_in_channels(self) -> int:
            return 16

        def _audio_stereo_channels(self) -> int:
            return 2

        def clear_av_conditions(self) -> None:
            self._av_conditions = None

        def forward(
            self,
            hidden_states: torch.Tensor,
            audio_hidden_states: torch.Tensor | None = None,
            encoder_hidden_states: torch.Tensor | None = None,
            timestep: Any = None,
            data_direction: bool | None = None,
            av_conditions: Any = None,
            return_dict: bool = True,
            **kwargs: Any,
        ) -> Any:
            if "minimax_refs" in kwargs:
                raise AssertionError("minimax_refs must NOT be passed to QuantFuncMiniMaxH3Transformer3DModel")
            if encoder_hidden_states is None:
                raise ValueError("MiniMax-H3 requires encoder_hidden_states")
            eff_dir = self._data_direction if data_direction is None else bool(data_direction)
            if eff_dir is not False:
                raise ValueError(f"Expected data_direction=False for crop Euler loop, got {eff_dir!r}")
            if audio_hidden_states is not None:
                if audio_hidden_states.ndim != 3:
                    raise ValueError(f"Expected 3D audio_hidden_states, got {audio_hidden_states.ndim}D")
                ab, n_aud, ca = (int(d) for d in audio_hidden_states.shape)
                if ab != int(hidden_states.shape[0]) or ca != 16 or n_aud <= 0 or (n_aud % 2) != 0:
                    raise ValueError(
                        f"Invalid H3 3D audio shape {tuple(audio_hidden_states.shape)}; expected [B, 2k>0, 16]"
                    )
            if av_conditions is not None:
                assert isinstance(av_conditions, Mapping)
                assert "keyframes" not in av_conditions
                refs = av_conditions.get("refs", ())
                assert len(refs) == 1 and refs[0]["kind"] == "image"
            elif self._av_conditions is not None:
                raise AssertionError("Stale full-frame keyframes leaked into face crop!")
            self.calls.append(
                {
                    "data_direction": data_direction,
                    "audio_shape": tuple(audio_hidden_states.shape) if audio_hidden_states is not None else None,
                    "av_conditions": av_conditions,
                }
            )
            out_v = torch.zeros_like(hidden_states)
            if audio_hidden_states is not None:
                return (out_v, torch.zeros_like(audio_hidden_states))
            return SimpleNamespace(sample=out_v) if return_dict else (out_v,)

        __call__ = forward

    strict_h3_xfm = _StrictH3Transformer()
    img_ref_entry = {"kind": "image", "latent": torch.zeros(1, 24, 1, 2, 2)}
    strict_h3_be = minimax_h3.build_minimax_h3_refine_backend(
        SimpleNamespace(transformer=strict_h3_xfm, vae=_StrictH3ImageNetVAE()),
        prompt_embeds=torch.ones(1, 4, 8),
        negative_prompt_embeds=torch.zeros(1, 4, 8),
        av_conditions={
            "keyframes": [{"kind": "keyframe", "frame_index": 0}],
            "refs": [img_ref_entry, {"kind": "audio", "audio_latent": torch.zeros(1, 16, 2, 4)}],
        },
    )
    h3_sample_lat = torch.zeros((1, 24, 3, 2, 2), dtype=torch.float32)
    strict_h3_be.sample_crops(h3_sample_lat, steps=2, denoise=0.3, seed=1, cfg=2.0)
    assert len(strict_h3_xfm.calls) == 4  # 2 steps * 2 CFG branches
    assert all(c["data_direction"] is False for c in strict_h3_xfm.calls)
    assert all(c["audio_shape"] == (1, 6, 16) for c in strict_h3_xfm.calls)
    assert all(c["av_conditions"] == {"refs": [img_ref_entry]} for c in strict_h3_xfm.calls)

    # Empty image_refs isolates stale bound keyframes and restores them in finally
    strict_h3_xfm.calls.clear()
    strict_h3_be_empty = minimax_h3.build_minimax_h3_refine_backend(
        SimpleNamespace(transformer=strict_h3_xfm, vae=_StrictH3ImageNetVAE()),
        prompt_embeds=torch.ones(1, 4, 8),
    )
    strict_h3_be_empty.sample_crops(h3_sample_lat, steps=1, denoise=0.3, seed=1, cfg=1.0)
    assert strict_h3_xfm._av_conditions == {"keyframes": [{"kind": "keyframe"}]}

    # Strict LTX-2.5 contract: [B, La, packed_ch] and fps
    class _StrictLTX25Transformer:
        def __init__(self) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.config = {"audio_latent_channels": 8, "audio_mel_bins": 16}
            self.calls: list[dict[str, Any]] = []

        def _audio_packed_channels(self) -> int:
            return 128

        def forward(
            self,
            hidden_states: torch.Tensor,
            audio_hidden_states: torch.Tensor | None = None,
            encoder_hidden_states: torch.Tensor | None = None,
            timestep: Any = None,
            fps: float | None = None,
            return_dict: bool = True,
            **kwargs: Any,
        ) -> Any:
            if encoder_hidden_states is None:
                raise ValueError("LTX-2.5 requires encoder_hidden_states")
            if audio_hidden_states is None or audio_hidden_states.ndim != 3:
                raise ValueError("LTX-2.5 expects 3D audio_hidden_states")
            ab, la, ch = (int(d) for d in audio_hidden_states.shape)
            if ab != int(hidden_states.shape[0]) or la <= 0 or ch != 128:
                raise ValueError(
                    f"LTX-2.5 3D audio_hidden_states shape {tuple(audio_hidden_states.shape)} must be [B, La>0, 128]"
                )
            self.calls.append({"audio_shape": (ab, la, ch), "fps": fps, "frame_rate": kwargs.get("frame_rate")})
            return (torch.zeros_like(hidden_states), torch.zeros_like(audio_hidden_states))

        __call__ = forward

    strict_ltx_xfm = _StrictLTX25Transformer()
    strict_ltx_be = ltx25.build_ltx25_refine_backend(
        SimpleNamespace(transformer=strict_ltx_xfm, vae=_SpyVAE(latent_ch=128, scale=32)),
        prompt_embeds=torch.ones(1, 4, 8),
        frame_rate=24.0,
    )
    strict_ltx_be.sample_crops(torch.zeros((1, 128, 2, 2, 2)), steps=2, denoise=0.3, seed=2, cfg=1.0)
    assert len(strict_ltx_xfm.calls) == 2
    assert all(c["audio_shape"] == (1, 2, 128) and c["fps"] == pytest.approx(24.0) for c in strict_ltx_xfm.calls)

    # ── Arm C: minimax_h3_image (pdd_steps > 1) & flux3 (flow_map=True) mandatory sample_sigmas ──
    class _MockLib57:
        def qf_last_error(self) -> bytes:
            return b""

        def qf_enhance_plan_regions(self, _p: Any) -> int:
            return capi.QF_OK

        def qf_enhance_crop_regions(self, p_ptr: Any) -> int:
            p = p_ptr._obj if hasattr(p_ptr, "_obj") else p_ptr.contents
            out_n = int(p.pad_to_frames) if int(p.pad_to_frames) > 0 else int(p.num_frames)
            out = np.ctypeslib.as_array(
                (ctypes.c_float * (out_n * int(p.canvas_height) * int(p.canvas_width) * 3)).from_address(int(p.out_crops))
            )
            out[:] = 0.7
            return capi.QF_OK

        def qf_enhance_stitch_regions(self, p_ptr: Any) -> int:
            p = p_ptr._obj if hasattr(p_ptr, "_obj") else p_ptr.contents
            n_el = int(p.num_frames) * int(p.frame_height) * int(p.frame_width) * 3
            base = np.ctypeslib.as_array((ctypes.c_float * n_el).from_address(int(p.base_frames)))
            out = np.ctypeslib.as_array((ctypes.c_float * n_el).from_address(int(p.out_frames)))
            out[:] = base
            return capi.QF_OK

        def qf_enhance_progressive_step(self, _p: Any) -> int:
            return capi.QF_OK

    lib57 = _MockLib57()
    track_1f = RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=1,
        src_size=(32, 32),
        num_tracks=1,
        crop_boxes=np.array([[[4.0, 4.0, 16.0, 16.0]]], dtype=np.float32),
        region_rects_norm=np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32),
        frame_weights=np.ones((1, 1), dtype=np.float32),
        roll_angles=None,
        track_areas=(256.0,),
    )

    class _StrictPDDH3ImageXfm:
        def __init__(self) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.pdd_steps = 4
            self.pdd_sigmas = (1.0, 0.75, 0.5, 0.25, 0.0)
            self._preset = SimpleNamespace(spatial_compression=16)
            self._active_sample_sigmas: list[float] | None = None
            self.reset_count: int = 0
            self.seen_sigmas: list[list[float]] = []

        def _video_in_channels(self) -> int:
            return 24

        def _text_dim(self) -> int:
            return 8

        def _patch_sizes(self) -> tuple[int, int, int]:
            return (1, 1, 1)

        def set_sample_sigmas(self, sigmas: Any) -> None:
            self._active_sample_sigmas = [float(s) for s in sigmas]

        def set_image_conditions(self, **_kw: Any) -> None:
            pass

        def end_session_if_open(self) -> None:
            pass

        def reset_request_state(self) -> None:
            self._active_sample_sigmas = None
            self.reset_count += 1

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            timestep: Any = None,
            *,
            sample_sigmas: Any = None,
            data_direction: bool | None = None,
            return_dict: bool = True,
        ) -> Any:
            if encoder_hidden_states is None:
                raise ValueError("MiniMax-H3-Image requires encoder_hidden_states")
            eff = sample_sigmas if sample_sigmas is not None else self._active_sample_sigmas
            if eff is None or len(eff) < 2:
                raise ValueError("MiniMax-H3-Image PDD checkpoint (pdd_steps=4) requires sample_sigmas")
            vals = [float(v) for v in eff]
            assert vals[-1] == 0.0 and all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
            if data_direction is not None:
                assert data_direction is False
            self.seen_sigmas.append(vals)
            out = torch.zeros_like(hidden_states)
            return SimpleNamespace(sample=out) if return_dict else (out,)

        __call__ = forward

    pdd_xfm = _StrictPDDH3ImageXfm()
    with pytest.raises(ValueError, match="requires sample_sigmas"):
        pdd_xfm(torch.zeros(1, 24, 1, 2, 2), encoder_hidden_states=torch.ones(1, 3, 8), timestep=0.5)

    pdd_vae = _SpyVAE(latent_ch=24, scale=16)
    pdd_pipe = minimax_h3_image.QuantFuncMiniMaxH3ImagePipeline(transformer=pdd_xfm, vae=pdd_vae)
    pdd_pipe._enhance_lib = lib57  # type: ignore[attr-defined]
    pdd_out = pdd_pipe(
        prompt_embeds=torch.ones(1, 3, 8),
        width=32,
        height=32,
        num_inference_steps=2,
        output_type="pt",
        face_refine=RegionRefineConfig(enabled=True, steps=2, denoise=0.3, canvas_size=64),
        region_track=track_1f,
    )
    assert pdd_out.images.shape == (1, 3, 32, 32)
    assert pdd_xfm.reset_count == 1
    assert pdd_xfm._active_sample_sigmas is None
    assert pdd_xfm.seen_sigmas[-2:] == [pytest.approx([0.3, 0.15, 0.0]), pytest.approx([0.3, 0.15, 0.0])]

    # Standalone apply_face_refine after reset_request_state cleared _active_sample_sigmas ALSO passes sample_sigmas
    pdd_xfm.seen_sigmas.clear()
    pdd_pipe.apply_face_refine(
        pdd_out.images,
        face_refine=RegionRefineConfig(enabled=True, steps=2, denoise=0.3, canvas_size=64),
        region_track=track_1f,
        prompt_embeds=torch.ones(1, 3, 8),
    )
    assert len(pdd_xfm.seen_sigmas) == 2 and pdd_xfm.seen_sigmas[0] == pytest.approx([0.3, 0.15, 0.0])

    # Strict FLUX.3 flow_map=True
    class _StrictFlowMapFlux3Xfm:
        def __init__(self) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.flow_map = True
            self.seen_sigmas: list[list[float]] = []

        def _spatial_scale(self) -> int:
            return 16

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            timestep: Any = None,
            *,
            sample_sigmas: Any = None,
            encoder_attention_mask: Any = None,
            return_dict: bool = True,
        ) -> Any:
            if encoder_hidden_states is None:
                raise ValueError("FLUX.3 requires encoder_hidden_states")
            if self.flow_map and not sample_sigmas:
                raise ValueError("F3_SSIG_REQ: FLUX.3 Distilled (flow_map=True) requires non-empty sample_sigmas")
            self.seen_sigmas.append([float(v) for v in sample_sigmas])
            out = torch.zeros_like(hidden_states)
            return SimpleNamespace(sample=out) if return_dict else (out,)

        __call__ = forward

    f3_xfm = _StrictFlowMapFlux3Xfm()
    with pytest.raises(ValueError, match="F3_SSIG_REQ"):
        f3_xfm(torch.zeros(1, 128, 2, 2), encoder_hidden_states=torch.ones(1, 3, 8), timestep=0.3)

    f3_be = flux3.build_flux3_refine_backend(
        SimpleNamespace(transformer=f3_xfm, vae=_SpyVAE(use_bn=True, latent_ch=32, scale=8)),
        prompt_embeds=torch.ones(1, 3, 8),
    )
    f3_lats = f3_be.encode_crops(bright_nhwc)
    f3_be.sample_crops(f3_lats, steps=2, denoise=0.3, seed=3, cfg=1.0)
    assert len(f3_xfm.seen_sigmas) == 2 and f3_xfm.seen_sigmas[0] == pytest.approx([0.3, 0.15, 0.0])

    # ── Arm D: ServingPipeline.generate(prompt="...", steps>0) + all 7 image loaders + 9 QuantFunc*Pipeline.apply_face_refine ──
    class _StrictPromptXfm:
        _is_quantfunc_transformer = True

        def __init__(self, *, latent_ch: int = 16, in_ch: int | None = None) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.latent_channels = latent_ch
            self.in_channels = in_ch if in_ch is not None else latent_ch
            self.guidance_embed = False
            self.sol_config: Any = None
            self.step_cache: float = 0.0
            self.block_cache: float = 0.0
            self.quality_enhance: bool = False
            self.refs_speedup: bool = False
            self.condition_select: Any = None
            self.calls: list[dict[str, Any]] = []

        def _end_session_if_open(self) -> None:
            pass

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

        def _spatial_scale(self) -> int:
            return 16

        def reset_request_state(self) -> None:
            pass

        def cache_context(self, _name: str) -> Any:
            return contextlib.nullcontext()

        def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            ctx = args[0] if args else kwargs.get("encoder_hidden_states")
            if ctx is None or not torch.is_tensor(ctx):
                raise ValueError("encoder_hidden_states must be a non-None tensor")
            self.calls.append({"shape": tuple(hidden_states.shape), "ctx_shape": tuple(ctx.shape)})
            out = torch.zeros_like(hidden_states)
            return SimpleNamespace(sample=out) if kwargs.get("return_dict", True) else (out,)

        __call__ = forward

    # D1: Custom QuantFuncZImagePipeline inside ServingPipeline with prompt="..." and steps=2 > 0 (single text encode!)
    te_calls = 0

    def _dummy_tok(texts: Any, **_kw: Any) -> dict[str, torch.Tensor]:
        n = 1 if isinstance(texts, str) else len(texts)
        return {"input_ids": torch.ones((n, 4), dtype=torch.long)}

    def _dummy_te(**_kw: Any) -> SimpleNamespace:
        nonlocal te_calls
        te_calls += 1
        return SimpleNamespace(last_hidden_state=torch.ones((1, 4, 8), dtype=torch.float32))

    zi_xfm = _StrictPromptXfm(latent_ch=16)
    zi_pipe = zimage.QuantFuncZImagePipeline(
        transformer=zi_xfm,  # type: ignore[arg-type]
        vae=_SpyVAE(latent_ch=16, scale=16),
        text_encoder=_dummy_te,
        tokenizer=_dummy_tok,
    )
    zi_pipe._enhance_lib = lib57  # type: ignore[attr-defined]
    zi_srv = serving.ServingPipeline(zi_pipe, attach_hooks=False)
    zi_res = zi_srv.generate(
        prompt="a portrait",
        width=32,
        height=32,
        num_inference_steps=1,
        output_type="pt",
        face_refine=RegionRefineConfig(enabled=True, steps=2, denoise=0.35, canvas_size=64),
        region_track=track_1f,
    )
    assert zi_res.images.shape == (1, 3, 32, 32)
    assert te_calls == 1  # single prompt encoding shared between main pass & face_refine
    assert len(zi_xfm.calls) == 3  # 1 base step + 2 refine steps, ALL with non-None encoder_hidden_states

    # D2: All 7 image loaders attach face_refine onto external pipeline_cls without mutating pipe.__class__,
    #     and both pipe.generate("a portrait", ...) & ServingPipeline.generate(prompt="a portrait", ...) run steps=2 > 0!
    def _make_external_pipe_cls(default_vae: Any) -> type[Any]:
        class _ExternalImgPipe:
            def __init__(self, *, transformer: Any, vae: Any = None, **_kw: Any) -> None:
                self.transformer = transformer
                self.vae = vae if vae is not None else default_vae
                self._enhance_lib = lib57
                self.encode_prompt_calls: int = 0

            @classmethod
            def from_pretrained(cls, _path: Any, *, transformer: Any, vae: Any = None, **kw: Any) -> Any:
                return cls(transformer=transformer, vae=vae, **kw)

            def encode_prompt(self, prompt: Any, **_kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
                assert prompt == "a portrait"
                self.encode_prompt_calls += 1
                return torch.ones((1, 4, 8), dtype=torch.float32), torch.zeros((1, 4, 8), dtype=torch.float32)

            def __call__(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
                del args, kwargs
                return SimpleNamespace(images=torch.full((1, 3, 32, 32), 0.6, dtype=torch.float32))

        return _ExternalImgPipe

    loader_specs = (
        ("fibo2", fibo2.load_fibo2_pipeline, {"use_bn": True, "latent_ch": 32}, 128),
        ("flux2", flux2.load_flux2_pipeline, {"use_bn": True, "latent_ch": 32}, 128),
        ("flux3", flux3.load_flux3_pipeline, {"use_bn": True, "latent_ch": 32}, 128),
        ("ideogram46", ideogram46.load_ideogram46_pipeline, {"use_bn": True, "latent_ch": 32}, 128),
        ("moss_image", moss_image.load_moss_image_pipeline, {"use_bn": True, "latent_ch": 32}, 128),
        ("zimage", zimage.load_zimage_pipeline, {"use_bn": False, "latent_ch": 16}, 16),
        ("minimax_h3_image", minimax_h3_image.load_minimax_h3_image_pipeline, {"use_bn": False, "latent_ch": 24, "scale": 16}, 24),
    )
    for name, loader_fn, vae_kw, lat_ch in loader_specs:
        ext_vae = _SpyVAE(**vae_kw)
        ext_xfm = _StrictPromptXfm(latent_ch=lat_ch)
        ext_cls = _make_external_pipe_cls(ext_vae)
        pipe = loader_fn(
            "dummy/repo",
            transformer=ext_xfm,
            vae=ext_vae,
            pipeline_cls=ext_cls,
            attach_hooks=False,
            scheduler="keep",
        )
        assert type(pipe) is ext_cls, f"{name} loader mutated pipe.__class__"
        assert callable(getattr(pipe, "apply_face_refine", None)), name
        assert callable(getattr(pipe, "generate", None)), name
        assert callable(getattr(pipe, "_build_refine_backend", None)), name

        # Positional prompt via attached pipe.generate(..., steps=2 > 0)
        ext_xfm.calls.clear()
        out_gen = pipe.generate(
            "a portrait",
            face_refine=RegionRefineConfig(enabled=True, steps=2, denoise=0.35, canvas_size=64),
            region_track=track_1f,
        )
        assert out_gen.images.shape == (1, 3, 32, 32), name
        assert len(ext_xfm.calls) == 2 and pipe.encode_prompt_calls == 1, name

        # Keyword prompt via ServingPipeline.generate(..., steps=2 > 0)
        ext_xfm.calls.clear()
        srv_ext = serving.ServingPipeline(pipe, attach_hooks=False)
        out_srv = srv_ext.generate(
            prompt="a portrait",
            face_refine=RegionRefineConfig(enabled=True, steps=2, denoise=0.35, canvas_size=64),
            region_track=track_1f,
        )
        assert out_srv.images.shape == (1, 3, 32, 32), name
        assert len(ext_xfm.calls) == 2 and pipe.encode_prompt_calls == 2, name

    # D3: All 9 custom QuantFunc*Pipeline classes expose apply_face_refine consistently
    for pipe_cls in (
        fibo2.QuantFuncFibo2Pipeline,
        flux2.QuantFuncFlux2Pipeline,
        flux3.QuantFuncFlux3Pipeline,
        ideogram46.QuantFuncIdeogram46Pipeline,
        moss_image.QuantFuncMOSSImagePipeline,
        zimage.QuantFuncZImagePipeline,
        minimax_h3_image.QuantFuncMiniMaxH3ImagePipeline,
        qwen_image.QuantFuncQwenImagePipeline,
        wan.QuantFuncWanPipeline,
    ):
        assert callable(getattr(pipe_cls, "apply_face_refine", None)), pipe_cls.__name__

    # D4 (Negative arm): External pipe without any text encoder fails closed when steps > 0
    class _NoEncoderPipe:
        def __init__(self) -> None:
            self.transformer = _StrictPromptXfm(latent_ch=16)
            self.vae = _SpyVAE(latent_ch=16, scale=8)
            self._enhance_lib = lib57

        def __call__(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
            del args, kwargs
            return SimpleNamespace(images=torch.full((1, 3, 32, 32), 0.5))

    no_enc = _common.attach_pipeline_face_refine(_NoEncoderPipe(), zimage.build_zimage_refine_backend)
    with pytest.raises(ValueError, match="encoder_hidden_states"):
        serving.ServingPipeline(no_enc, attach_hooks=False).generate(
            prompt="a portrait",
            face_refine=RegionRefineConfig(enabled=True, steps=2, denoise=0.35, canvas_size=64),
            region_track=track_1f,
        )

    # ── Arm E: CLI --upscaler-sharpness default matches h3_upscaler.SHARPNESS_DEFAULT == 1 ──
    cli_args = cli.build_parser().parse_args(
        ["render", "--model", "minimax_h3", "--model-id", "m", "--prompt", "p"]
    )
    assert cli_args.upscaler_sharpness == 1
    assert cli_args.upscaler_sharpness == h3_upscaler.SHARPNESS_DEFAULT


# ── S03 + M-S2 (Rev 1.2): All 13 L4 Factories Temporal Spec, Anchor Injection, Cross-Track Clear & ref_images ─


def test_all_13_l4_factories_temporal_spec_anchor_clear_and_skips() -> None:
    import ctypes

    import numpy as np

    from quantfunc.enhance import RegionRefineConfig, RegionTrackBundle, SdkRefineBackend
    from quantfunc.native.capi import QF_OK
    from quantfunc.pipelines import (
        _common,
        fibo2,
        flux2,
        flux3,
        ideogram46,
        krea2,
        ltx25,
        minimax_h3,
        minimax_h3_image,
        moss_image,
        qwen_image,
        qwenimage21,
        wan,
        zimage,
    )

    # ── Arm 1: run_dense_euler_crop_loop latent_frame_offset 5D bit-for-bit overlap noise + M-S2 #3 ──
    seen_x0: list[torch.Tensor] = []

    def _capture_vel(x_cur: torch.Tensor, _s: float, _i: int, _n: int) -> torch.Tensor:
        seen_x0.append(x_cur.detach().clone())
        return torch.zeros_like(x_cur)

    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 4, 17, 2, 2), dtype=torch.float32),
        predict_velocity=_capture_vel,
        steps=1,
        denoise=0.5,
        seed=42,
        latent_frame_offset=0,
    )
    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 4, 12, 2, 2), dtype=torch.float32),
        predict_velocity=_capture_vel,
        steps=1,
        denoise=0.5,
        seed=42,
        latent_frame_offset=15,
    )
    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 4, 12, 2, 2), dtype=torch.float32),
        predict_velocity=_capture_vel,
        steps=1,
        denoise=0.5,
        seed=42,
        latent_frame_offset=0,  # M-S2 mutation: ignoring offset
    )
    assert torch.equal(seen_x0[0][:, :, 15:17], seen_x0[1][:, :, 0:2])
    assert not torch.allclose(seen_x0[0][:, :, 15:17], seen_x0[2][:, :, 0:2])

    # Shared lightweight VAE & crop fixtures
    class _StubVAE:
        def __init__(self, *, latent_ch: int = 16, scale: int = 8, use_bn: bool = False, emit_5d: bool = False) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.latent_ch = latent_ch
            self.scale = scale
            self.emit_5d = emit_5d
            self.config = SimpleNamespace(scaling_factor=1.0, shift_factor=0.0, batch_norm_eps=1e-4)
            if use_bn:
                c4 = latent_ch * 4
                self.bn = SimpleNamespace(
                    running_mean=torch.zeros(c4),
                    running_var=torch.ones(c4),
                    eps=1e-4,
                )

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            if x.ndim == 5:
                b, _, t, h, w = x.shape
                z = (
                    x.mean(dim=(1, 3, 4), keepdim=True)
                    .expand(b, self.latent_ch, t, max(1, h // self.scale), max(1, w // self.scale))
                    .clone()
                )
            else:
                b, _, h, w = x.shape
                z = (
                    x.mean(dim=(1, 2, 3), keepdim=True)
                    .expand(b, self.latent_ch, max(1, h // self.scale), max(1, w // self.scale))
                    .clone()
                )
                if self.emit_5d:
                    z = z.unsqueeze(2)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda _z=z: _z, sample=lambda _z=z: _z))

        def decode(self, z: torch.Tensor, **_kw: Any) -> SimpleNamespace:
            if z.ndim == 5:
                b, _, t, h, w = z.shape
                px = z[:, :1].mean(dim=(1, 3, 4), keepdim=True).expand(b, 3, t, h * self.scale, w * self.scale).clone()
            else:
                b, _, h, w = z.shape
                px = z[:, :1].mean(dim=(1, 2, 3), keepdim=True).expand(b, 3, h * self.scale, w * self.scale).clone()
            return SimpleNamespace(sample=px)

    anchor_crop_a = np.full((1, 64, 64, 3), 0.75, dtype=np.float32)

    # ── Arm 2: All 3 Video L4 Factories (minimax_h3 17k+5 & 5D anchor, wan 4k+1, ltx25 8k+1) ──
    class _VideoSpyXfm:
        def __init__(self, *, in_ch: int, audio_ch: int = 0) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.in_channels = in_ch
            self._in_channels_val = in_ch
            self.config = {"audio_in_channels": audio_ch, "audio_channels": 2} if audio_ch else {}
            self._av_conditions: Any = {"keyframes": [{"kind": "keyframe"}]}
            self._av_cond_branches: Any = None
            self._av_branch_has_audio: list[bool] = []
            self._av_seen_audio_split: bool = False
            self._audio_cond_noise_aug: float = 1.0
            self._av_cond_version: int = 0
            self._av_cond_device_cache: dict[Any, Any] = {}
            self.calls: list[dict[str, Any]] = []

        def clear_av_conditions(self) -> None:
            self._av_conditions = None

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            *,
            timestep: Any = None,
            data_direction: bool | None = None,
            av_conditions: Any = None,
            audio_hidden_states: torch.Tensor | None = None,
            return_dict: bool = True,
            **kwargs: Any,
        ) -> Any:
            _ = encoder_hidden_states, timestep, audio_hidden_states
            assert "ref_latents" not in kwargs, "Video models must not receive 2D ref_latents"
            if av_conditions is None:
                assert self._av_conditions is None, "Stale bound _av_conditions leaked into crop!"
            self.calls.append(
                {
                    "x0": hidden_states.detach().clone(),
                    "data_direction": data_direction,
                    "av_conditions": av_conditions,
                }
            )
            out = torch.zeros_like(hidden_states)
            return SimpleNamespace(sample=out) if return_dict else (out,)

        __call__ = forward

    # 2a. MiniMax-H3: (17, 5, 5), 17k+5 alignment (+ M-S2 #4), 5D anchor_crop & cross-track clear + offset
    h3_xfm = _VideoSpyXfm(in_ch=24, audio_ch=8)
    h3_be = minimax_h3.build_minimax_h3_refine_backend(
        SimpleNamespace(transformer=h3_xfm, vae=_StubVAE(latent_ch=24, scale=16)),
        prompt_embeds=torch.ones(1, 4, 8),
        negative_prompt_embeds=torch.zeros(1, 4, 8),
    )
    assert isinstance(h3_be, SdkRefineBackend)
    assert h3_be.temporal_chunk_spec() == (17, 5, 5)
    assert h3_be.spatial_compression() == 16
    assert h3_be.align_canvas(512, 20) == (512, 512, 22)
    assert h3_be.align_canvas(512, 20)[2] != ((20 - 1 + 3) // 4) * 4 + 1  # M-S2 #4: NOT legacy 4k+1 (21)
    assert h3_be.align_canvas(512, 5) == (512, 512, 5)
    assert h3_be.align_canvas(512, 24) == (512, 512, 39)
    assert h3_be.align_canvas(512, 56) == (512, 512, 56)
    h3_z0 = torch.zeros((1, 24, 17, 2, 2), dtype=torch.float32)
    h3_z1 = torch.zeros((1, 24, 5, 2, 2), dtype=torch.float32)
    h3_be.sample_crops(h3_z0, steps=1, denoise=0.4, seed=7, cfg=2.0, anchor_crop=anchor_crop_a, latent_frame_offset=0)
    assert len(h3_xfm.calls) == 2  # CFG pos + neg both receive 5D anchor ref
    for c in h3_xfm.calls:
        assert c["data_direction"] is False
        refs_c = c["av_conditions"]["refs"]
        assert len(refs_c) == 1 and refs_c[0]["kind"] == "image"
        assert refs_c[0]["latent"].ndim == 5 and refs_c[0]["latent"].shape[2] == 1
    assert h3_xfm._av_conditions == {"keyframes": [{"kind": "keyframe"}]}  # Restored in finally
    h3_chunk0_x0 = h3_xfm.calls[0]["x0"]

    h3_xfm.calls.clear()
    h3_be.sample_crops(h3_z1, steps=1, denoise=0.4, seed=7, cfg=1.0, anchor_crop=None, latent_frame_offset=15)
    assert len(h3_xfm.calls) == 1 and h3_xfm.calls[0]["av_conditions"] is None  # Track 1 zero bleed!
    assert torch.equal(h3_chunk0_x0[:, :, 15:17], h3_xfm.calls[0]["x0"][:, :, 0:2])

    # 2b. Wan 2.2: (4, 1, 1), ignores anchor_crop safely, propagates latent_frame_offset
    wan_xfm = _VideoSpyXfm(in_ch=16)
    wan_xfm._av_conditions = None
    wan_be = wan.build_wan_refine_backend(
        SimpleNamespace(transformer=wan_xfm, transformer_2=None, expert_router=None, vae=_StubVAE(latent_ch=16, scale=8)),
        prompt_embeds=torch.ones(1, 4, 8),
    )
    assert wan_be.temporal_chunk_spec() == (4, 1, 1)
    assert wan_be.spatial_compression() == 8
    wan5b_xfm = _VideoSpyXfm(in_ch=48)
    wan5b_xfm._spatial_scale = lambda: 16  # type: ignore[attr-defined]
    wan5b_be = wan.build_wan_refine_backend(
        SimpleNamespace(transformer=wan5b_xfm, transformer_2=None, expert_router=None, vae=_StubVAE(latent_ch=48, scale=16)),
        prompt_embeds=torch.ones(1, 4, 8),
    )
    assert wan5b_be.spatial_compression() == 16
    assert wan_be.align_canvas(512, 20) == (512, 512, 21)
    wan_be.sample_crops(torch.zeros((1, 16, 17, 2, 2)), steps=1, denoise=0.4, seed=9, cfg=1.0, anchor_crop=anchor_crop_a, latent_frame_offset=0)
    wan_be.sample_crops(torch.zeros((1, 16, 5, 2, 2)), steps=1, denoise=0.4, seed=9, cfg=1.0, anchor_crop=None, latent_frame_offset=14)
    assert torch.equal(wan_xfm.calls[0]["x0"][:, :, 14:17], wan_xfm.calls[1]["x0"][:, :, 0:3])

    # 2c. LTX-2.5: (8, 1, 1), ignores anchor_crop safely, propagates latent_frame_offset
    ltx_xfm = _VideoSpyXfm(in_ch=128, audio_ch=8)
    ltx_xfm._av_conditions = None
    ltx_be = ltx25.build_ltx25_refine_backend(
        SimpleNamespace(transformer=ltx_xfm, vae=_StubVAE(latent_ch=128, scale=32)),
        prompt_embeds=torch.ones(1, 4, 8),
        frame_rate=24.0,
    )
    assert ltx_be.temporal_chunk_spec() == (8, 1, 1)
    assert ltx_be.spatial_compression() == 32
    assert ltx_be.align_canvas(512, 20) == (512, 512, 25)
    ltx_be.sample_crops(torch.zeros((1, 128, 9, 2, 2)), steps=1, denoise=0.4, seed=11, cfg=1.0, anchor_crop=anchor_crop_a, latent_frame_offset=0)
    ltx_be.sample_crops(torch.zeros((1, 128, 4, 2, 2)), steps=1, denoise=0.4, seed=11, cfg=1.0, anchor_crop=None, latent_frame_offset=7)
    assert torch.equal(ltx_xfm.calls[0]["x0"][:, :, 7:9], ltx_xfm.calls[1]["x0"][:, :, 0:2])

    # ── Arm 3: All 8 Anchored 2D L4 Factories (Anchor Injection + Cross-Track Clear + M-S2 #1 & #2) ──
    # 3a. minimax_h3_image: 5D anchor + unconditional clear with eff_tags_for_step=None (zero dangling vision_ranges!)
    class _StrictH3ImgCondXfm:
        def __init__(self) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self._active_image_refs: list[dict[str, Any]] = []
            self._active_text_token_tags: Any = None
            self.set_cond_log: list[tuple[list[dict[str, Any]], Any]] = []
            self.opts_log: list[dict[str, Any]] = []

        def set_image_conditions(self, refs: Any = None, text_token_tags: Any = None) -> None:
            self._active_image_refs = list(refs or ())
            self._active_text_token_tags = text_token_tags
            self.set_cond_log.append((list(self._active_image_refs), text_token_tags))

        def _build_step_opts(self) -> dict[str, Any]:
            # Mirrors models/minimax_h3_image.py:636-638 & 1028-1031!
            opts: dict[str, Any] = {}
            if self._active_image_refs:
                opts["av_conds"] = list(self._active_image_refs)
            if self._active_text_token_tags is not None:
                opts["text_vision_row_ranges"] = [[0, 4]]
            return opts

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            *,
            timestep: Any = None,
            sample_sigmas: Any = None,
            data_direction: bool | None = None,
            return_dict: bool = True,
        ) -> SimpleNamespace:
            _ = encoder_hidden_states, timestep, sample_sigmas, return_dict
            assert data_direction is False
            self.opts_log.append(self._build_step_opts())
            return SimpleNamespace(sample=torch.zeros_like(hidden_states))

        __call__ = forward

    h3i_xfm = _StrictH3ImgCondXfm()
    stale_tags = [("text", 4), ("vision", 4)]
    h3i_be = minimax_h3_image.build_minimax_h3_image_refine_backend(
        SimpleNamespace(transformer=h3i_xfm, vae=_StubVAE(latent_ch=24, scale=16)),
        prompt_embeds=torch.ones(1, 8, 16),
        negative_prompt_embeds=torch.zeros(1, 8, 16),
        ref_conds=[],
        text_token_tags=stale_tags,
    )
    assert h3i_be.temporal_chunk_spec() == (1, 1, 1)
    assert h3i_be.spatial_compression() == 16
    h3i_crops = h3i_be.encode_crops(np.full((1, 64, 64, 3), 0.4, dtype=np.float32))
    # Track 0 with anchor_crop (CFG=2.0) -> 5D ref injected, text_token_tags=None (no dangling vision ranges)
    h3i_be.sample_crops(h3i_crops, steps=1, denoise=0.3, seed=0, cfg=2.0, anchor_crop=anchor_crop_a)
    assert len(h3i_xfm.opts_log) == 2
    for step_opts in h3i_xfm.opts_log:
        assert len(step_opts["av_conds"]) == 1 and step_opts["av_conds"][0]["latent"].ndim == 5
        assert "text_vision_row_ranges" not in step_opts
    # Track 1 with anchor_crop=None -> unconditional clear: refs=[] AND text_token_tags=None!
    h3i_xfm.set_cond_log.clear()
    h3i_xfm.opts_log.clear()
    h3i_be.sample_crops(h3i_crops, steps=1, denoise=0.3, seed=1, cfg=1.0, anchor_crop=None)
    assert h3i_xfm.set_cond_log == [([], None)]
    assert h3i_xfm.opts_log == [{}]  # Neither stale av_conds nor dangling text_vision_row_ranges!
    # M-S2 #1 mutation proof: passing non-None stale_tags with refs=[] WOULD leak dangling text_vision_row_ranges!
    h3i_xfm.set_image_conditions(refs=[], text_token_tags=stale_tags)
    mut_opts = h3i_xfm._build_step_opts()
    assert "av_conds" not in mut_opts and "text_vision_row_ranges" in mut_opts

    # 3b. All 7 4D-ref_latents 2D L4 factories (fibo2, moss_image, flux2, flux3, qwen_image, qwenimage21, zimage)
    class _Strict2DRefXfm:
        def __init__(self, *, in_ch: int, stale_ref: torch.Tensor | None = None) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.in_channels = in_ch
            self._in_channels_val = in_ch
            self.latent_channels = in_ch
            self._latent_channels_val = in_ch
            self._active_ref_latents: list[torch.Tensor] | None = [stale_ref] if stale_ref is not None else None
            self.calls: list[dict[str, Any]] = []

        def _spatial_scale(self) -> int:
            return 16

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            *,
            timestep: Any = None,
            ref_latents: Any = None,
            return_dict: bool = True,
            **kwargs: Any,
        ) -> Any:
            _ = encoder_hidden_states, timestep, kwargs
            # Exact models/fibo2.py:746 & models/moss_image.py:865 fallback semantics!
            eff_refs = ref_latents if ref_latents is not None else self._active_ref_latents
            self.calls.append({"raw_ref_latents": ref_latents, "eff_refs": list(eff_refs or ())})
            out = torch.zeros_like(hidden_states)
            return SimpleNamespace(sample=out) if return_dict else (out,)

        __call__ = forward

    anchored_2d_specs = (
        ("fibo2", fibo2.build_fibo2_refine_backend, True, 32, 128, False, True, 16),
        ("moss_image", moss_image.build_moss_image_refine_backend, True, 32, 128, False, True, 16),
        ("flux2", flux2.build_flux2_refine_backend, True, 32, 128, False, False, 16),
        ("flux3", flux3.build_flux3_refine_backend, True, 32, 128, False, False, 16),
        ("qwen_image", qwen_image.build_qwen_image_refine_backend, False, 16, 16, False, False, 8),
        ("qwenimage21", qwenimage21.build_qwenimage21_refine_backend, False, 16, 16, True, False, 16),
        ("zimage", zimage.build_zimage_refine_backend, False, 16, 16, False, False, 8),
    )
    for fam, builder, use_bn, vae_ch, xfm_ch, emit_5d, has_stale, exp_sc in anchored_2d_specs:
        stale_t = torch.full((1, xfm_ch, 4, 4), 9.0, dtype=torch.float32) if has_stale else None
        xfm_2d = _Strict2DRefXfm(in_ch=xfm_ch, stale_ref=stale_t)
        vae_2d = _StubVAE(latent_ch=vae_ch, scale=8, use_bn=use_bn, emit_5d=emit_5d)
        be_2d = builder(
            SimpleNamespace(transformer=xfm_2d, vae=vae_2d),
            prompt_embeds=torch.ones(1, 4, 8),
            negative_prompt_embeds=torch.zeros(1, 4, 8),
        )
        assert isinstance(be_2d, SdkRefineBackend), fam
        assert be_2d.temporal_chunk_spec() == (1, 1, 1), fam
        assert be_2d.spatial_compression() == exp_sc, fam
        lats_2d = be_2d.encode_crops(np.full((1, 64, 64, 3), 0.4, dtype=np.float32))

        # Track 0: anchor_crop -> strict 4D [1, C, H, W] ref_latents injected!
        be_2d.sample_crops(lats_2d, steps=1, denoise=0.3, seed=0, cfg=2.0, anchor_crop=anchor_crop_a)
        assert len(xfm_2d.calls) == 2, fam
        for c in xfm_2d.calls:
            assert len(c["eff_refs"]) == 1, fam
            assert c["eff_refs"][0].ndim == 4 and c["eff_refs"][0].shape[0] == 1, fam
            if stale_t is not None:
                assert not torch.equal(c["eff_refs"][0], stale_t), fam

        # Track 1: anchor_crop=None -> explicit ref_latents=[] overrides _active_ref_latents (0 bleed!)
        xfm_2d.calls.clear()
        be_2d.sample_crops(lats_2d, steps=1, denoise=0.3, seed=1, cfg=1.0, anchor_crop=None)
        assert len(xfm_2d.calls) == 1, fam
        assert xfm_2d.calls[0]["raw_ref_latents"] == [], fam
        assert xfm_2d.calls[0]["eff_refs"] == [], fam

        # M-S2 #2 mutation proof on fibo2 & moss_image: passing ref_latents=None WOULD fall back to stale_ref!
        if has_stale:
            xfm_2d.calls.clear()
            xfm_2d(torch.zeros((1, xfm_ch, 4, 4)), encoder_hidden_states=torch.ones(1, 4, 8), timestep=torch.tensor([0.3]), ref_latents=None)
            assert len(xfm_2d.calls[0]["eff_refs"]) == 1 and torch.equal(xfm_2d.calls[0]["eff_refs"][0], stale_t), fam

    # ── Arm 4: Safe Skips (ideogram46 short-prompt guard & krea2) ──
    class _StrictNoRefXfm:
        def __init__(self, *, in_ch: int) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.in_channels = in_ch
            self.calls = 0

        def _spatial_scale(self) -> int:
            return 16

        def forward(
            self,
            hidden_states: torch.Tensor,
            *,
            encoder_hidden_states: torch.Tensor | None = None,
            encoder_attention_mask: torch.Tensor | None = None,
            pooled_projections: torch.Tensor | None = None,
            timestep: Any = None,
            return_dict: bool = False,
        ) -> tuple[torch.Tensor]:
            _ = encoder_hidden_states, encoder_attention_mask, pooled_projections, timestep, return_dict
            self.calls += 1
            return (torch.zeros_like(hidden_states),)

        __call__ = forward

    id46_xfm = _StrictNoRefXfm(in_ch=128)
    id46_be = ideogram46.build_ideogram46_refine_backend(
        SimpleNamespace(transformer=id46_xfm, vae=_StubVAE(latent_ch=32, scale=8, use_bn=True)),
        prompt_embeds=torch.ones(1, 2, 8),  # short prompt — would fail ID46_TXT_SHORT if ref_latents injected!
    )
    assert id46_be.temporal_chunk_spec() == (1, 1, 1)
    assert id46_be.spatial_compression() == 16
    id46_lats = id46_be.encode_crops(np.full((1, 64, 64, 3), 0.4, dtype=np.float32))
    id46_be.sample_crops(id46_lats, steps=1, denoise=0.3, seed=0, cfg=1.0, anchor_crop=anchor_crop_a)
    assert id46_xfm.calls == 1

    krea_xfm = _StrictNoRefXfm(in_ch=16)
    krea_be = krea2.build_krea2_refine_backend(
        SimpleNamespace(transformer=krea_xfm, vae=_StubVAE(latent_ch=16, scale=8)),
        prompt_embeds=torch.ones(1, 4, 8),
    )
    assert krea_be.temporal_chunk_spec() == (1, 1, 1)
    assert krea_be.spatial_compression() == 8
    krea_lats = krea_be.encode_crops(np.full((1, 64, 64, 3), 0.4, dtype=np.float32))
    krea_be.sample_crops(krea_lats, steps=1, denoise=0.3, seed=0, cfg=1.0, anchor_crop=anchor_crop_a)
    assert krea_xfm.calls == 1

    # ── Arm 5: attach_pipeline_face_refine._generate(..., ref_images=...) zero TypeError on plain pipe ──
    class _MinimalLib57:
        def qf_last_error(self) -> bytes:
            return b""

        def qf_enhance_plan_regions(self, _p: Any) -> int:
            return QF_OK

        def qf_enhance_crop_regions(self, params_ptr: Any) -> int:
            p = params_ptr._obj if hasattr(params_ptr, "_obj") else params_ptr.contents
            n = int(p.pad_to_frames) if int(p.pad_to_frames) > 0 else int(p.num_frames)
            total = n * int(p.canvas_height) * int(p.canvas_width) * 3
            addr = int(p.out_crops) if isinstance(p.out_crops, int) else int(p.out_crops.value or 0)
            arr = np.ctypeslib.as_array((ctypes.c_float * total).from_address(addr))
            arr[:] = 0.5
            return QF_OK

        def qf_enhance_stitch_regions(self, _p: Any) -> int:
            return QF_OK

        def qf_enhance_progressive_step(self, _p: Any) -> int:
            return QF_OK

    class _PlainDiffusersPipe:
        """Accepts ONLY (prompt, *, output_type='pt') — no ref_images, no **kwargs!"""

        def __init__(self) -> None:
            self.transformer = _Strict2DRefXfm(in_ch=16)
            self.vae = _StubVAE(latent_ch=16, scale=8)
            self._enhance_lib = _MinimalLib57()
            self.prompts_seen: list[Any] = []

        def encode_prompt(self, prompt: Any, **_kw: Any) -> torch.Tensor:
            _ = prompt
            return torch.ones(1, 4, 8)

        def __call__(self, prompt: Any, *, output_type: str = "pt") -> SimpleNamespace:
            _ = output_type
            self.prompts_seen.append(prompt)
            return SimpleNamespace(images=torch.full((1, 3, 64, 64), 0.5))

    plain_pipe = _common.attach_pipeline_face_refine(
        _PlainDiffusersPipe(), zimage.build_zimage_refine_backend, is_video=False, label="PlainDiffusers"
    )
    track_1f = RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=1,
        src_size=(64, 64),
        num_tracks=1,
        crop_boxes=np.array([[[8.0, 8.0, 32.0, 32.0]]], dtype=np.float32),
        region_rects_norm=np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32),
        frame_weights=np.ones((1, 1), dtype=np.float32),
        roll_angles=None,
        track_areas=(256.0,),
    )
    valid_ref = torch.full((1, 32, 32, 3), 0.6, dtype=torch.float32)
    out_plain = plain_pipe.generate(
        "a portrait",
        output_type="pt",
        face_refine=RegionRefineConfig(steps=1, denoise=0.3, canvas_size=64),
        region_track=track_1f,
        ref_images=valid_ref,
    )
    assert out_plain.images.shape == (1, 3, 64, 64)
    assert plain_pipe.prompts_seen == ["a portrait"]
    # Invalid ref_images (C=1) reaches refine_regions and fails closed with ValueError (NOT TypeError on pipe!)
    with pytest.raises(ValueError, match="channels"):
        plain_pipe.generate(
            "a portrait",
            output_type="pt",
            face_refine=RegionRefineConfig(steps=1, denoise=0.3, canvas_size=64),
            region_track=track_1f,
            ref_images=torch.zeros((1, 32, 32, 1), dtype=torch.float32),
        )

    # Pipe explicitly declaring ref_images still receives it during generation!
    class _NativeRefPipe(_PlainDiffusersPipe):
        def __init__(self) -> None:
            super().__init__()
            self.seen_refs: list[Any] = []

        def __call__(self, prompt: Any, *, ref_images: Any = None, output_type: str = "pt") -> SimpleNamespace:
            self.seen_refs.append(ref_images)
            return super().__call__(prompt, output_type=output_type)

    native_ref_pipe = _common.attach_pipeline_face_refine(
        _NativeRefPipe(), zimage.build_zimage_refine_backend, is_video=False, label="NativeRef"
    )
    native_ref_pipe.generate("a portrait", ref_images=valid_ref)
    assert native_ref_pipe.seen_refs == [valid_ref]


def test_r4_serving_ideogram46_ref_images_and_anchor_encode_cache() -> None:
    """R4 CR regression: ServingPipeline & Ideogram 4.6 ref_images routing + 1-entry anchor VAE encode cache."""
    import asyncio
    import ctypes

    import numpy as np

    from quantfunc.enhance import RegionRefineConfig, RegionTrackBundle
    from quantfunc.native.capi import QF_OK
    from quantfunc.pipelines import _common, ideogram46, minimax_h3, serving, zimage
    from quantfunc.sampling.runner import StageSpec

    assert "ref_images" in _common._REFINE_CONTEXT_KEYS

    class _SpyStubVAE:
        def __init__(self, *, latent_ch: int, scale: int, use_bn: bool = False) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.latent_ch = latent_ch
            self.scale = scale
            self.encode_calls = 0
            self.config = SimpleNamespace(scaling_factor=1.0, shift_factor=0.0, batch_norm_eps=1e-4)
            if use_bn:
                c4 = latent_ch * 4
                self.bn = SimpleNamespace(
                    running_mean=torch.zeros(c4),
                    running_var=torch.ones(c4),
                    eps=1e-4,
                )

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            self.encode_calls += 1
            if x.ndim == 5:
                b, _, t, h, w = x.shape
                z = (
                    x.mean(dim=(1, 3, 4), keepdim=True)
                    .expand(b, self.latent_ch, t, max(1, h // self.scale), max(1, w // self.scale))
                    .clone()
                )
            else:
                b, _, h, w = x.shape
                z = (
                    x.mean(dim=(1, 2, 3), keepdim=True)
                    .expand(b, self.latent_ch, max(1, h // self.scale), max(1, w // self.scale))
                    .clone()
                )
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda _z=z: _z, sample=lambda _z=z: _z))

        def decode(self, z: torch.Tensor, **_kw: Any) -> SimpleNamespace:
            if z.ndim == 5:
                b, _, t, h, w = z.shape
                px = z[:, :1].mean(dim=(1, 3, 4), keepdim=True).expand(b, 3, t, h * self.scale, w * self.scale).clone()
            else:
                b, _, h, w = z.shape
                px = z[:, :1].mean(dim=(1, 2, 3), keepdim=True).expand(b, 3, h * self.scale, w * self.scale).clone()
            return SimpleNamespace(sample=px)

    class _MinimalLib57:
        def qf_last_error(self) -> bytes:
            return b""

        def qf_enhance_plan_regions(self, _p: Any) -> int:
            return QF_OK

        def qf_enhance_crop_regions(self, params_ptr: Any) -> int:
            p = params_ptr._obj if hasattr(params_ptr, "_obj") else params_ptr.contents
            n = int(p.pad_to_frames) if int(p.pad_to_frames) > 0 else int(p.num_frames)
            total = n * int(p.canvas_height) * int(p.canvas_width) * 3
            addr = int(p.out_crops) if isinstance(p.out_crops, int) else int(p.out_crops.value or 0)
            arr = np.ctypeslib.as_array((ctypes.c_float * total).from_address(addr))
            arr[:] = 0.5
            return QF_OK

        def qf_enhance_stitch_regions(self, _p: Any) -> int:
            return QF_OK

        def qf_enhance_progressive_step(self, _p: Any) -> int:
            return QF_OK

    class _Simple2DXfm:
        _is_quantfunc_transformer = True

        def __init__(self, *, in_ch: int = 16) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.in_channels = in_ch
            self.latent_channels = in_ch
            self.sol_config: Any = None
            self.step_cache: float = 0.0
            self.block_cache: float = 0.0
            self.quality_enhance: bool = False
            self.refs_speedup: bool = False
            self.condition_select: Any = None

        def _spatial_scale(self) -> int:
            return 16

        def _end_session_if_open(self) -> None:
            return None

        def end_session_if_open(self) -> tuple[bool, bool]:
            return (False, True)

        def reset_request_state(self) -> None:
            return None

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            *,
            timestep: Any = None,
            encoder_attention_mask: Any = None,
            ref_latents: Any = None,
            return_dict: bool = False,
        ) -> Any:
            _ = encoder_hidden_states, timestep, encoder_attention_mask, ref_latents
            out = torch.zeros_like(hidden_states)
            return SimpleNamespace(sample=out) if return_dict else (out,)

        __call__ = forward

    track_1f = RegionTrackBundle(
        schema_version=1,
        kind="face",
        num_frames=1,
        src_size=(64, 64),
        num_tracks=1,
        crop_boxes=np.array([[[8.0, 8.0, 32.0, 32.0]]], dtype=np.float32),
        region_rects_norm=np.array([[[0.25, 0.25, 0.5, 0.5]]], dtype=np.float32),
        frame_weights=np.ones((1, 1), dtype=np.float32),
        roll_angles=None,
        track_areas=(256.0,),
    )
    valid_ref = torch.full((1, 32, 32, 3), 0.6, dtype=torch.float32)
    invalid_ref_c1 = torch.zeros((1, 32, 32, 1), dtype=torch.float32)
    refine_cfg = RegionRefineConfig(steps=1, denoise=0.3, canvas_size=64)

    # ── Arm 1: ServingPipeline single-stage (generate & agenerate) with plain & ref-accepting pipes ──
    class _PlainDiffusersPipe:
        """Accepts ONLY (prompt, *, output_type='pt') — no ref_images, no **kwargs."""

        def __init__(self) -> None:
            self.transformer = _Simple2DXfm(in_ch=16)
            self.vae = _SpyStubVAE(latent_ch=16, scale=8)
            self._enhance_lib = _MinimalLib57()
            self.prompts_seen: list[Any] = []

        def encode_prompt(self, prompt: Any, **_kw: Any) -> torch.Tensor:
            _ = prompt
            return torch.ones(1, 4, 8)

        def __call__(self, prompt: Any, *, output_type: str = "pt") -> SimpleNamespace:
            _ = output_type
            self.prompts_seen.append(prompt)
            return SimpleNamespace(images=torch.full((1, 3, 64, 64), 0.5))

    plain_attached = _common.attach_pipeline_face_refine(
        _PlainDiffusersPipe(), zimage.build_zimage_refine_backend, is_video=False, label="ServingPlain"
    )
    srv_plain = serving.ServingPipeline(plain_attached, attach_hooks=False)
    out_srv = srv_plain.generate(
        prompt="x",
        output_type="pt",
        face_refine=refine_cfg,
        region_track=track_1f,
        ref_images=valid_ref,
    )
    assert out_srv.images.shape == (1, 3, 64, 64)
    assert plain_attached.prompts_seen == ["x"]
    # Prove ref_images actually reached post-refine (fails closed with ValueError, NOT TypeError on pipe!)
    with pytest.raises(ValueError, match="channels"):
        srv_plain.generate(
            prompt="x",
            output_type="pt",
            face_refine=refine_cfg,
            region_track=track_1f,
            ref_images=invalid_ref_c1,
        )
    # agenerate forwards ref_images identically
    out_async = asyncio.run(
        srv_plain.agenerate(
            prompt="async_x",
            output_type="pt",
            face_refine=refine_cfg,
            region_track=track_1f,
            ref_images=valid_ref,
        )
    )
    assert out_async.images.shape == (1, 3, 64, 64)
    with pytest.raises(ValueError, match="channels"):
        asyncio.run(
            srv_plain.agenerate(
                prompt="async_x",
                output_type="pt",
                face_refine=refine_cfg,
                region_track=track_1f,
                ref_images=invalid_ref_c1,
            )
        )

    # Also test ServingPipeline._apply_on_out fallback branch (only _build_refine_backend, no apply_face_refine)
    plain_build_only = _PlainDiffusersPipe()
    plain_build_only._build_refine_backend = lambda **kw: zimage.build_zimage_refine_backend(plain_build_only, **kw)
    srv_build_only = serving.ServingPipeline(plain_build_only, attach_hooks=False)
    out_bo = srv_build_only.generate(
        prompt="bo",
        output_type="pt",
        face_refine=refine_cfg,
        region_track=track_1f,
        ref_images=valid_ref,
    )
    assert out_bo.images.shape == (1, 3, 64, 64)
    with pytest.raises(ValueError, match="channels"):
        srv_build_only.generate(
            prompt="bo",
            output_type="pt",
            face_refine=refine_cfg,
            region_track=track_1f,
            ref_images=invalid_ref_c1,
        )

    # Pipe declaring ref_images receives it directly through ServingPipeline.generate
    class _RefAcceptingPipe(_PlainDiffusersPipe):
        def __init__(self) -> None:
            super().__init__()
            self.seen_refs: list[Any] = []

        def __call__(self, prompt: Any, *, ref_images: Any = None, output_type: str = "pt") -> SimpleNamespace:
            self.seen_refs.append(ref_images)
            return super().__call__(prompt, output_type=output_type)

    acc_pipe = _RefAcceptingPipe()
    serving.ServingPipeline(acc_pipe, attach_hooks=False).generate(
        prompt="x",
        output_type="pt",
        ref_images=valid_ref,
    )
    assert acc_pipe.seen_refs == [valid_ref]

    # ── Arm 2: ServingPipeline multi-stage (stages=) + face_refine + ref_images (zero TypeError) ──
    class _MultiStagePlainPipe:
        """Accepts ONLY stage args — no ref_images, no **kwargs."""

        def __init__(self) -> None:
            self.transformer = _Simple2DXfm(in_ch=16)
            self.vae = _SpyStubVAE(latent_ch=16, scale=8)
            self._enhance_lib = _MinimalLib57()
            self.stage_calls = 0

        def encode_prompt(self, prompt: Any, **_kw: Any) -> torch.Tensor:
            _ = prompt
            return torch.ones(1, 4, 8)

        def __call__(
            self,
            prompt: Any,
            *,
            width: int = 64,
            height: int = 64,
            num_inference_steps: int = 1,
            latents: torch.Tensor | None = None,
            output_type: str = "pt",
        ) -> Any:
            _ = prompt, width, height, num_inference_steps, latents
            self.stage_calls += 1
            if output_type == "latent":
                return torch.zeros((1, 16, 8, 8))
            return SimpleNamespace(images=torch.full((1, 3, 64, 64), 0.5))

    ms_pipe = _common.attach_pipeline_face_refine(
        _MultiStagePlainPipe(), zimage.build_zimage_refine_backend, is_video=False, label="MultiStagePlain"
    )
    stages = [
        StageSpec(name="draft", width=64, height=64, num_inference_steps=1, output_type="latent"),
        StageSpec(name="refine", width=64, height=64, num_inference_steps=1, output_type="pt"),
    ]
    srv_ms = serving.ServingPipeline(ms_pipe, attach_hooks=False)
    out_ms = srv_ms.generate(
        prompt="multi",
        stages=stages,
        face_refine=refine_cfg,
        region_track=track_1f,
        ref_images=valid_ref,
    )
    assert ms_pipe.stage_calls == 2
    assert out_ms.images.shape == (1, 3, 64, 64)
    with pytest.raises(ValueError, match="channels"):
        srv_ms.generate(
            prompt="multi",
            stages=stages,
            face_refine=refine_cfg,
            region_track=track_1f,
            ref_images=invalid_ref_c1,
        )

    # ── Arm 3: QuantFuncIdeogram46Pipeline.__call__ & apply_face_refine accept & forward ref_images ──
    id46_pipe = ideogram46.QuantFuncIdeogram46Pipeline(
        transformer=_Simple2DXfm(in_ch=128),  # type: ignore[arg-type]
        vae=_SpyStubVAE(latent_ch=32, scale=8, use_bn=True),
    )
    id46_pipe._enhance_lib = _MinimalLib57()
    out_id46 = id46_pipe(
        prompt_embeds=torch.ones(1, 4, 8),
        width=64,
        height=64,
        sigmas=[0.5, 0.0],
        output_type="pt",
        face_refine=refine_cfg,
        region_track=track_1f,
        ref_images=valid_ref,
    )
    assert out_id46.images.shape == (1, 3, 64, 64)
    with pytest.raises(ValueError, match="channels"):
        id46_pipe(
            prompt_embeds=torch.ones(1, 4, 8),
            width=64,
            height=64,
            sigmas=[0.5, 0.0],
            output_type="pt",
            face_refine=refine_cfg,
            region_track=track_1f,
            ref_images=invalid_ref_c1,
        )
    out_id46_ref = id46_pipe.apply_face_refine(
        out_id46,
        face_refine=refine_cfg,
        region_track=track_1f,
        ref_images=valid_ref,
        prompt_embeds=torch.ones(1, 4, 8),
    )
    assert out_id46_ref.images.shape == (1, 3, 64, 64)

    # ── Arm 4: 1-Entry Anchor VAE Encode Cache (H3 Video + 2D Serial) ──
    anchor_a = np.full((1, 64, 64, 3), 0.75, dtype=np.float32)
    anchor_b = np.full((1, 64, 64, 3), 0.25, dtype=np.float32)

    class _H3CacheSpyXfm:
        def __init__(self) -> None:
            self.dtype = torch.float32
            self.device = torch.device("cpu")
            self.in_channels = 24
            self.config = {"audio_in_channels": 8, "audio_channels": 2}
            self._av_conditions: Any = None

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            *,
            timestep: Any = None,
            data_direction: bool | None = None,
            av_conditions: Any = None,
            audio_hidden_states: torch.Tensor | None = None,
            return_dict: bool = True,
        ) -> SimpleNamespace:
            _ = encoder_hidden_states, timestep, data_direction, av_conditions, audio_hidden_states, return_dict
            return SimpleNamespace(sample=torch.zeros_like(hidden_states))

        __call__ = forward

    h3_vae = _SpyStubVAE(latent_ch=24, scale=16)
    h3_be = minimax_h3.build_minimax_h3_refine_backend(
        SimpleNamespace(transformer=_H3CacheSpyXfm(), vae=h3_vae),
        prompt_embeds=torch.ones(1, 4, 8),
    )
    h3_z = torch.zeros((1, 24, 5, 2, 2), dtype=torch.float32)
    h3_be.sample_crops(h3_z, steps=1, denoise=0.4, seed=0, cfg=1.0, anchor_crop=anchor_a, latent_frame_offset=0)
    assert h3_vae.encode_calls == 1
    h3_be.sample_crops(h3_z, steps=1, denoise=0.4, seed=0, cfg=1.0, anchor_crop=anchor_a.copy(), latent_frame_offset=5)
    assert h3_vae.encode_calls == 1  # Same anchor -> cache hit (0 redundant VAE encodes!)
    h3_be.sample_crops(h3_z, steps=1, denoise=0.4, seed=0, cfg=1.0, anchor_crop=anchor_b, latent_frame_offset=10)
    assert h3_vae.encode_calls == 2  # Different anchor -> re-encodes
    h3_be.sample_crops(h3_z, steps=1, denoise=0.4, seed=1, cfg=1.0, anchor_crop=None, latent_frame_offset=0)
    assert h3_vae.encode_calls == 2  # anchor_crop=None clears cache
    h3_be.sample_crops(h3_z, steps=1, denoise=0.4, seed=2, cfg=1.0, anchor_crop=anchor_a, latent_frame_offset=0)
    assert h3_vae.encode_calls == 3  # Subsequent call with anchor_a re-encodes after clear

    z_vae = _SpyStubVAE(latent_ch=16, scale=8)
    z_be = zimage.build_zimage_refine_backend(
        SimpleNamespace(transformer=_Simple2DXfm(in_ch=16), vae=z_vae),
        prompt_embeds=torch.ones(1, 4, 8),
    )
    z_lats = [torch.zeros((1, 16, 8, 8), dtype=torch.float32)]
    z_be.sample_crops(z_lats, steps=1, denoise=0.3, seed=0, cfg=1.0, anchor_crop=anchor_a)
    assert z_vae.encode_calls == 1
    z_be.sample_crops(z_lats, steps=1, denoise=0.3, seed=0, cfg=1.0, anchor_crop=anchor_a.copy())
    assert z_vae.encode_calls == 1  # Same anchor -> cache hit (0 redundant VAE encodes!)
    z_be.sample_crops(z_lats, steps=1, denoise=0.3, seed=0, cfg=1.0, anchor_crop=anchor_b)
    assert z_vae.encode_calls == 2  # Different anchor -> re-encodes
    z_be.sample_crops(z_lats, steps=1, denoise=0.3, seed=1, cfg=1.0, anchor_crop=None)
    assert z_vae.encode_calls == 2  # anchor_crop=None clears cache
    z_be.sample_crops(z_lats, steps=1, denoise=0.3, seed=2, cfg=1.0, anchor_crop=anchor_a)
    assert z_vae.encode_calls == 3  # Subsequent call with anchor_a re-encodes after clear

    # ── Arm 5: High-Shift Low-Denoise Sigma-Space Schedule (Zero Shift Inflation!) ──
    seen_h3_t: list[float] = []
    seen_h3_sigmas: list[list[float]] = []

    def _spy_vel(
        x_cur: torch.Tensor,
        sigma: float,
        _step_i: int,
        _total_s: int,
        *,
        sample_sigmas: Any,
    ) -> torch.Tensor:
        seen_h3_t.append(float(sigma))
        seen_h3_sigmas.append([float(v) for v in sample_sigmas])
        return torch.zeros_like(x_cur)

    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 24, 5, 2, 2), dtype=torch.float32),
        predict_velocity=_spy_vel,
        steps=2,
        denoise=0.35,
        seed=0,
        shift=12.0,
    )
    assert seen_h3_t == pytest.approx([0.60, 0.288])
    assert seen_h3_sigmas[0] == pytest.approx([0.60, 0.288, 0.0])

    seen_h3_t.clear()
    seen_h3_sigmas.clear()
    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 24, 5, 2, 2), dtype=torch.float32),
        predict_velocity=_spy_vel,
        steps=2,
        denoise=0.30,
        seed=0,
        shift=12.0,
    )
    s0_h3 = min(0.60, (3.0 * 0.30) / (1.0 + 2.0 * 0.30))
    assert seen_h3_t == pytest.approx([s0_h3, s0_h3 * 0.48])
    assert seen_h3_sigmas[0] == pytest.approx([s0_h3, s0_h3 * 0.48, 0.0])
    assert seen_h3_t[0] <= 0.60 + 1e-6

    # General steps=4 on shift=12.0 uses power-1.25 monotone true-flow sigma decay [s0, ..., 0.0]
    seen_h3_t.clear()
    seen_h3_sigmas.clear()
    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 24, 5, 2, 2), dtype=torch.float32),
        predict_velocity=_spy_vel,
        steps=4,
        denoise=0.30,
        seed=0,
        shift=12.0,
    )
    expected_4 = [s0_h3 * (((4 - i) / 4.0) ** 1.25) for i in range(4)] + [0.0]
    assert seen_h3_sigmas[0] == pytest.approx(expected_4)
    assert seen_h3_t[0] == pytest.approx(s0_h3) and max(seen_h3_t) <= 0.60 + 1e-6

    # Low shift=1.0 preserves linear [0.30, 0.15, 0.0]
    seen_h3_sigmas.clear()
    _common.run_dense_euler_crop_loop(
        torch.zeros((1, 16, 4, 4), dtype=torch.float32),
        predict_velocity=_spy_vel,
        steps=2,
        denoise=0.30,
        seed=0,
        shift=1.0,
    )
    assert seen_h3_sigmas[0] == pytest.approx([0.30, 0.15, 0.0])

    # End-to-end MiniMax-H3 refine backend (default shift=12.0, spatial_compression=16) passes [0.60, 0.288] at denoise=0.35
    h3_sig_log: list[float] = []

    class _H3TimestepSpyXfm(_H3CacheSpyXfm):
        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor | None = None,
            *,
            timestep: Any = None,
            data_direction: bool | None = None,
            av_conditions: Any = None,
            audio_hidden_states: torch.Tensor | None = None,
            return_dict: bool = True,
        ) -> SimpleNamespace:
            h3_sig_log.append(float(timestep.item() if torch.is_tensor(timestep) else timestep))
            return super().forward(
                hidden_states,
                encoder_hidden_states,
                timestep=timestep,
                data_direction=data_direction,
                av_conditions=av_conditions,
                audio_hidden_states=audio_hidden_states,
                return_dict=return_dict,
            )

        __call__ = forward

    h3_ts_be = minimax_h3.build_minimax_h3_refine_backend(
        SimpleNamespace(transformer=_H3TimestepSpyXfm(), vae=_SpyStubVAE(latent_ch=24, scale=16)),
        prompt_embeds=torch.ones(1, 4, 8),
    )
    assert h3_ts_be.spatial_compression() == 16
    assert z_be.spatial_compression() == 8
    h3_ts_be.sample_crops(h3_z, steps=2, denoise=0.35, seed=0, cfg=1.0)
    assert h3_sig_log == pytest.approx([0.60, 0.288])


def test_cli_v028_upscalers_multigpu_and_refine_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """Verify v0.0.28 CLI parser & validation accept 18 models, multi-GPU, refine dials, and reject bad flags."""
    parser = cli.build_parser()
    for alias, canon in (
        ("pssr", "pssr"),
        ("openh3_regenerate", "openh3_regenerate"),
        ("openh3-regen", "openh3_regenerate"),
        ("seedvr2", "seedvr2"),
        ("relayvsr", "relayvsr"),
        ("flashvsr+", "flashvsr"),
    ):
        ns = parser.parse_args(
            [
                "render",
                "--model",
                alias,
                "--model-id",
                "dummy/model",
                "--devices",
                "0,1",
                "--parallel-strategy",
                "ulysses_sp",
                "--refine-step-pct",
                "25.0",
                "--refine-step-anchor",
                "first",
                "--license-path",
                str(tmp_path / ".qf_license"),
            ]
        )
        assert cli._normalize_cli_model(ns.model) == canon
        assert cli._parse_cli_devices(ns.devices) == [0, 1]
        assert ns.refine_step_pct == pytest.approx(25.0)
        assert ns.refine_step_anchor == "first"
        assert not hasattr(ns, "refine_algo")

    # --refine-algo is NOT exposed on CLI render or serve (fail-closed SystemExit)
    for subcmd in ("render", "serve"):
        for bad_algo in ("int8convrot", "2xq4"):
            with pytest.raises(SystemExit):
                parser.parse_args(
                    [
                        subcmd,
                        "--model",
                        "moss_image",
                        "--model-id",
                        "dummy/model",
                        "--refine-algo",
                        bad_algo,
                    ]
                )

    # Forwarding check via _load_cli_pipeline for PSSR
    pssr_calls: list[dict[str, Any]] = []
    import quantfunc.pipelines.pssr as pssr_mod

    monkeypatch.setattr(
        pssr_mod,
        "load_pssr_pipeline",
        lambda path, **kw: pssr_calls.append({"path": path, **kw}) or SimpleNamespace(transformer=None),
    )
    cli._load_cli_pipeline(
        "pssr",
        model_id="org/pssr",
        transformer_path="/tmp/pssr.safetensors",
        connectors_path=None,
        attention_backend="auto",
        offload="auto",
        dtype_name="bfloat16",
        sampler="euler",
        sol_profile=None,
        devices=[0, 1],
        parallel_strategy="ulysses_sp",
        license_path="/tmp/user.qf_license",
    )
    assert pssr_calls[-1]["devices"] == [0, 1]
    assert pssr_calls[-1]["parallel"]["strategy"] == "ulysses_sp"
    assert pssr_calls[-1]["license_path"] == "/tmp/user.qf_license"

    # CR #5: license_path reaches openh3_regenerate + seedvr2 + relayvsr + flashvsr too
    import quantfunc.pipelines.openh3_regenerate as ohr_mod
    import quantfunc.pipelines.vsr as vsr_mod

    regen_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        ohr_mod,
        "load_openh3_regenerate_pipeline",
        lambda **kw: regen_calls.append(dict(kw)) or SimpleNamespace(transformer=None),
    )
    cli._load_cli_pipeline(
        "openh3_regenerate",
        model_id="org/h3regen",
        transformer_path=None,
        connectors_path=None,
        attention_backend="auto",
        offload="auto",
        dtype_name="bfloat16",
        sampler="euler",
        sol_profile=None,
        license_path="/tmp/user.qf_license",
    )
    assert regen_calls[-1]["license_path"] == "/tmp/user.qf_license"

    # Auto-loading MiniMax-H3 transformer + vae when upscaler_path is omitted
    import quantfunc.pipelines.minimax_h3 as h3_mod

    h3_sentinel_xfm = object()
    h3_sentinel_vae = object()
    h3_load_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        h3_mod,
        "load_minimax_h3_pipeline",
        lambda m_id, **kw: (
            h3_load_calls.append({"model_id": m_id, **kw})
            or SimpleNamespace(transformer=h3_sentinel_xfm, vae=h3_sentinel_vae)
        ),
    )
    cli._load_cli_pipeline(
        "openh3_regenerate",
        model_id="MiniMaxAI/MiniMax-H3",
        transformer_path="/tmp/h3.safetensors",
        vae_path="/tmp/h3_vae.safetensors",
        upscaler_path=None,
        connectors_path=None,
        attention_backend="auto",
        offload="auto",
        dtype_name="bfloat16",
        sampler="euler",
        sol_profile=None,
        license_path="/tmp/user.qf_license",
    )
    assert len(h3_load_calls) == 1
    assert regen_calls[-1]["transformer"] is h3_sentinel_xfm
    assert regen_calls[-1]["vae"] is h3_sentinel_vae
    assert regen_calls[-1]["upscale_model_path"] == "MiniMaxAI/MiniMax-H3"

    for vsr_arch, cls_name in (
        ("seedvr2", "QuantFuncSeedVR2Pipeline"),
        ("relayvsr", "QuantFuncRelayVSRPipeline"),
        ("flashvsr", "QuantFuncFlashVSRPipeline"),
    ):
        vsr_calls: list[dict[str, Any]] = []
        vsr_cls = getattr(vsr_mod, cls_name)
        monkeypatch.setattr(
            vsr_cls,
            "from_pretrained",
            classmethod(
                lambda _cls, d_p, v_p, _vc=vsr_calls, **kw: (
                    _vc.append({"d": d_p, "v": v_p, **kw}) or SimpleNamespace(transformer=None)
                )
            ),
        )
        cli._load_cli_pipeline(
            vsr_arch,
            model_id=f"org/{vsr_arch}",
            transformer_path=None,
            connectors_path=None,
            attention_backend="auto",
            offload="auto",
            dtype_name="bfloat16",
            sampler="euler",
            sol_profile=None,
            license_path="/tmp/user.qf_license",
        )
        assert vsr_calls[-1]["license_path"] == "/tmp/user.qf_license", vsr_arch

    # CR #3: CLI render --model openh3_regenerate encodes via vae.encode(), exports MP4, and fails closed on frames=None
    import quantfunc.pipelines.media as media_mod

    in_vid = tmp_path / "in.mp4"
    in_vid.write_bytes(b"stub")
    out_vid = tmp_path / "regen_out.mp4"
    encoded_calls: list[tuple[int, ...]] = []
    exported_calls: list[dict[str, Any]] = []
    aud_stub = torch.zeros((2, 160), dtype=torch.float32)

    monkeypatch.setattr(
        vsr_mod,
        "_read_video_with_audio",
        lambda _p, torch_mod: (torch_mod.rand((4, 32, 32, 3), dtype=torch_mod.float32), 24.0, aud_stub, 32000),
    )
    monkeypatch.setattr(
        media_mod,
        "export_av_mp4",
        lambda frames, audio=None, output_path="out.mp4", **kw: exported_calls.append(
            {"frames": frames, "audio": audio, "output_path": str(output_path), **kw}
        ),
    )

    class _FakeRegenVae:
        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            encoded_calls.append(tuple(int(d) for d in x.shape))
            return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: torch.ones((1, 24, 2, 4, 4))))

    class _FakeRegenPipe:
        transformer = None
        vae = _FakeRegenVae()

        def __init__(self, *, return_frames: bool) -> None:
            self.return_frames = return_frames

        def __call__(self, *, latents: torch.Tensor, seed: int = 42) -> SimpleNamespace:
            assert tuple(latents.shape) == (1, 24, 2, 4, 4)
            frames = torch.ones((1, 3, 4, 32, 32)) if self.return_frames else None
            return SimpleNamespace(latents=latents, frames=frames)

    monkeypatch.setattr(cli, "_load_cli_pipeline", lambda *_a, **_kw: _FakeRegenPipe(return_frames=True))
    rc_ok = cli.main(["render", "--model", "openh3_regenerate", "--model-id", "m", "--input", str(in_vid), "--output", str(out_vid)])
    assert rc_ok == 0
    assert encoded_calls == [(1, 3, 4, 32, 32)]
    assert len(exported_calls) == 1 and exported_calls[0]["output_path"] == str(out_vid)
    assert exported_calls[0]["audio"] is aud_stub and exported_calls[0]["audio_sample_rate"] == 32000

    # Must fail closed (return 1, never silently skip export_av_mp4 returning 0) when frames is None!
    monkeypatch.setattr(cli, "_load_cli_pipeline", lambda *_a, **_kw: _FakeRegenPipe(return_frames=False))
    rc_none = cli.main(["render", "--model", "openh3_regenerate", "--model-id", "m", "--input", str(in_vid), "--output", str(out_vid)])
    assert rc_none == 1
    assert len(exported_calls) == 1

    # Negative guards
    assert cli.main(["render", "--model", "pssr", "--model-id", "m", "--devices", "0,0", "--input", "x.mp4"]) == 1
    assert cli.main(["render", "--model", "relayvsr", "--model-id", "m", "--upscale-factor", "3", "--input", "x.mp4"]) == 1
    assert cli.main(["render", "--model", "krea2", "--model-id", "m", "--prompt", "hi", "--refine-step-pct", "105"]) == 1
    capsys.readouterr()


def test_cli_format_engine_check_text_all_statuses() -> None:
    """Verify _format_engine_check_text renders unavailable/local/sdk_update_required without falling into up-to-date."""
    txt_unavail = cli._format_engine_check_text(
        {
            "status": "unavailable",
            "detail": "remote mirror timeout",
            "installed_version": "0.0.28",
            "latest_version": None,
            "update_available": False,
        }
    )
    assert "Engine version check: unavailable (remote mirror timeout)" in txt_unavail
    assert "up to date" not in txt_unavail.lower()

    txt_unavail_empty = cli._format_engine_check_text({"status": "unavailable", "detail": ""})
    assert "Engine version check: unavailable (check unavailable)" in txt_unavail_empty
    assert "up to date" not in txt_unavail_empty.lower()

    txt_local = cli._format_engine_check_text(
        {"status": "local", "detail": "QF_NATIVE_SO_PATH override", "update_available": False}
    )
    assert "Engine version check: local override (QF_NATIVE_SO_PATH override)" in txt_local
    assert "up to date" not in txt_local.lower()

    txt_sdk_req = cli._format_engine_check_text(
        {
            "status": "sdk_update_required",
            "installed_version": "0.0.28",
            "latest_version": "0.0.35",
            "required_sdk_version": "0.2.0",
            "release_notes_url": "https://releases.quantfunc.com/engine/0.0.35/RELEASE_NOTES.md",
            "update_available": False,
        }
    )
    assert "SDK update required" in txt_sdk_req
    assert "0.2.0" in txt_sdk_req
    assert "quantfunc update --upgrade-pkg" in txt_sdk_req
    assert "RELEASE_NOTES.md" in txt_sdk_req
    assert "up to date" not in txt_sdk_req.lower()

    txt_avail = cli._format_engine_check_text(
        {
            "status": "update_available",
            "installed_version": "0.0.28",
            "latest_version": "0.0.29",
            "update_available": True,
        }
    )
    assert "update available" in txt_avail
    assert "quantfunc update --engine-only" in txt_avail

    txt_ok = cli._format_engine_check_text(
        {
            "status": "up_to_date",
            "installed_version": "0.0.28",
            "latest_version": "0.0.28",
            "update_available": False,
        }
    )
    assert "up to date" in txt_ok


def test_h3_video_te_mutual_excl_cleanup_and_pipe_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify H3 video loader text_encoder_path mounting, validation, cleanup, close ownership, and M13 mutation."""
    import inspect
    import textwrap

    import quantfunc.models.clip as clip_mod
    import quantfunc.models.minimax_h3_vae as vae_mod
    import quantfunc.pipelines.minimax_h3 as h3_pipe_mod

    close_events: list[str] = []
    created_encoders: list[Any] = []
    created_vaes: list[Any] = []
    created_xfms: list[Any] = []

    class _SpyFastClip:
        def __init__(self, weights_path: Any, **kw: Any) -> None:
            self.weights_path = str(weights_path)
            self.init_kwargs = dict(kw)
            self.device_id = int(kw.get("device_id", 0))
            self.info = SimpleNamespace(hidden_size=5120, num_layers=50, vocab_size=151936, act_dtype_id=2)
            self.encode_calls: list[dict[str, Any]] = []
            self.close_calls = 0
            self._closed = False
            created_encoders.append(self)

        @property
        def is_closed(self) -> bool:
            return self._closed

        def _resolve_output_device(self, _torch_mod: Any) -> torch.device:
            return torch.device("cpu")

        def encode(self, input_ids: Any = None, **kw: Any) -> torch.Tensor:
            self.encode_calls.append({"input_ids": input_ids, **kw})
            seq = int(input_ids.shape[1]) if torch.is_tensor(input_ids) else 4
            return torch.ones((1, seq, 5120), dtype=torch.float32) * 0.25

        def close(self) -> None:
            self.close_calls += 1
            self._closed = True
            close_events.append("te")

    class _SpyVae:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            close_events.append("vae")

    class _SpyXfm:
        _is_quantfunc_transformer = True

        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            close_events.append("xfm")

    class _ExtPipeWithClose:
        def __init__(self, *, transformer: Any, vae: Any = None, text_encoder: Any = None, **_kw: Any) -> None:
            self.transformer = transformer
            self.vae = vae
            self.text_encoder = text_encoder
            self.ext_close_calls = 0

        @classmethod
        def from_pretrained(cls, *_a: Any, **kw: Any) -> Any:
            return cls(**kw)

        def close(self) -> None:
            self.ext_close_calls += 1
            close_events.append("ext_pipe")

    class _ExtPipeNoClose:
        def __init__(self, *, transformer: Any, vae: Any = None, text_encoder: Any = None, **_kw: Any) -> None:
            self.transformer = transformer
            self.vae = vae
            self.text_encoder = text_encoder

        @classmethod
        def from_pretrained(cls, *_a: Any, **kw: Any) -> Any:
            return cls(**kw)

    class _BoomPipe:
        @classmethod
        def from_pretrained(cls, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("boom h3")

    monkeypatch.setattr(clip_mod, "FastClipEncoder", _SpyFastClip)
    monkeypatch.setattr(
        vae_mod.QuantFuncMiniMaxH3VideoVAE,
        "from_pretrained",
        classmethod(lambda cls, *_a, **_kw: (created_vaes.append(_SpyVae()) or created_vaes[-1])),
    )
    monkeypatch.setattr(
        QuantFuncMiniMaxH3Transformer3DModel,
        "from_pretrained",
        classmethod(lambda cls, *_a, **_kw: (created_xfms.append(_SpyXfm()) or created_xfms[-1])),
    )

    # 1. Positive: text_encoder_path mounts _DiffusersFastClipAdapter and chains external close() idempotently
    ext_xfm = _SpyXfm()
    ext_vae = _SpyVae()
    pipe = load_minimax_h3_pipeline(
        "dummy/h3",
        transformer=ext_xfm,
        vae=ext_vae,
        text_encoder_path="clip_nvfp4.safetensors",
        text_encoder_attention_backend="int8",
        text_encoder_sparse_attn="balanced",
        text_encoder_offload_mode="resident",
        text_encoder_vram_budget_mb=8192,
        text_encoder_unload_after_encode=True,
        text_encoder_nvfp4_exec_mode="w4a16",
        devices=[1],
        pipeline_cls=_ExtPipeWithClose,
        attach_hooks=False,
        scheduler=None,
    )
    assert isinstance(pipe.text_encoder, h3_pipe_mod._DiffusersFastClipAdapter)
    assert isinstance(pipe, _ExtPipeWithClose)
    te_spy = created_encoders[-1]
    assert te_spy.init_kwargs == {
        "device_id": 1,
        "attention_backend": "int8",
        "sparse_attn": "balanced",
        "offload_mode": "resident",
        "vram_budget_mb": 8192,
        "unload_after_encode": True,
        "nvfp4_exec_mode": "w4a16",
        "config_json": None,
        "vision_config": None,
        "allow_minimax_vision_fallback": True,
    }
    assert pipe.text_encoder.eval() is pipe.text_encoder
    assert pipe.text_encoder.to("cpu") is pipe.text_encoder
    assert pipe.text_encoder.config.hidden_size == 5120
    ids = torch.ones((1, 5), dtype=torch.int32)
    mask = torch.ones((1, 5), dtype=torch.int32)
    out = pipe.text_encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    assert out.last_hidden_state.shape == (1, 5, 5120)
    assert len(out.hidden_states) == 1
    out_tuple = pipe.text_encoder.forward(input_ids=ids, return_dict=False, output_hidden_states=True)
    assert isinstance(out_tuple, tuple) and out_tuple[0].shape == (1, 5, 5120)

    close_events.clear()
    assert pipe._owned_components == (pipe.text_encoder,)
    pipe.close()
    pipe.close()
    assert pipe.ext_close_calls == 1
    assert te_spy.close_calls == 1
    assert pipe.text_encoder.is_closed is True
    assert ext_xfm.close_calls == 0
    assert ext_vae.close_calls == 0
    assert close_events == ["ext_pipe", "te"]

    # Context manager works on external pipeline_cls without __enter__/__exit__ when owning components
    ext_xfm2 = _SpyXfm()
    with load_minimax_h3_pipeline(
        "dummy/h3",
        transformer=ext_xfm2,
        text_encoder_path="clip_ctx.safetensors",
        pipeline_cls=_ExtPipeNoClose,
        attach_hooks=False,
        scheduler=None,
    ) as pipe_ctx:
        assert isinstance(pipe_ctx, _ExtPipeNoClose)
        te_ctx = created_encoders[-1]
    assert te_ctx.close_calls == 1
    assert ext_xfm2.close_calls == 0

    # External-only components: type(pipe) unchanged and close() touches zero external objects
    ext_te_only = _SpyXfm()
    ext_xfm_only = _SpyXfm()
    pipe_ext = load_minimax_h3_pipeline(
        "dummy/h3",
        transformer=ext_xfm_only,
        text_encoder=ext_te_only,
        pipeline_cls=_ExtPipeNoClose,
        attach_hooks=False,
        scheduler=None,
    )
    assert type(pipe_ext) is _ExtPipeNoClose
    assert pipe_ext._owned_components == ()
    pipe_ext.close()
    assert ext_te_only.close_calls == 0 and ext_xfm_only.close_calls == 0

    # External close() raising still closes owned components and propagates first error
    class _ExtPipeBoomClose(_ExtPipeWithClose):
        def close(self) -> None:
            self.ext_close_calls += 1
            raise RuntimeError("ext close boom")

    pipe_boom_close = load_minimax_h3_pipeline(
        "dummy/h3",
        transformer=_SpyXfm(),
        text_encoder_path="clip_boom_close.safetensors",
        pipeline_cls=_ExtPipeBoomClose,
        attach_hooks=False,
        scheduler=None,
    )
    te_boom_close = created_encoders[-1]
    with pytest.raises(RuntimeError, match="ext close boom"):
        pipe_boom_close.close()
    assert te_boom_close.close_calls == 1
    assert pipe_boom_close.transformer.close_calls == 0

    # 2. Negative: mutual exclusion & invalid text_encoder_* args fail before creating any component
    enc_before = len(created_encoders)
    with pytest.raises(ValueError, match="text_encoder.*text_encoder_path"):
        load_minimax_h3_pipeline(
            "dummy/h3",
            transformer=ext_xfm,
            text_encoder=object(),
            text_encoder_path="clip.safetensors",
            pipeline_cls=_ExtPipeNoClose,
            attach_hooks=False,
            scheduler=None,
        )
    for bad_kw in (
        {"text_encoder_nvfp4_exec_mode": "bogus"},
        {"text_encoder_attention_backend": "fp8"},
        {"text_encoder_sparse_attn": "ultra"},
        {"text_encoder_offload_mode": "disk"},
        {"text_encoder_vram_budget_mb": -1},
        {"text_encoder_vram_budget_mb": True},
        {"text_encoder_unload_after_encode": "yes"},
        {"text_encoder_path": ""},
        {"text_encoder_path": "bad\x00.safetensors"},
    ):
        with pytest.raises(ValueError):
            load_minimax_h3_pipeline(
                "dummy/h3",
                transformer=ext_xfm,
                pipeline_cls=_ExtPipeNoClose,
                attach_hooks=False,
                scheduler=None,
                **bad_kw,  # type: ignore[arg-type]
            )
    assert len(created_encoders) == enc_before

    # 3. Negative: failure mid-construction closes owned components in reverse order (te, vae, xfm)
    close_events.clear()
    with pytest.raises(RuntimeError, match="boom h3"):
        load_minimax_h3_pipeline(
            "dummy/h3",
            vae_path="vae.safetensors",
            text_encoder_path="clip_fail.safetensors",
            pipeline_cls=_BoomPipe,
            attach_hooks=False,
            scheduler=None,
        )
    assert close_events == ["te", "vae", "xfm"]
    assert created_encoders[-1].close_calls == 1
    assert created_vaes[-1].close_calls == 1
    assert created_xfms[-1].close_calls == 1

    # 4. Mutation M13 (video): dropping created_text_encoder from except cleanup turns leak assertion RED
    src = textwrap.dedent(inspect.getsource(h3_pipe_mod.load_minimax_h3_pipeline))
    mut_src = src.replace("for obj in (created_text_encoder, created_vae, created_transformer):", "for obj in (created_vae, created_transformer):", 1)
    assert mut_src != src
    ns_mut: dict[str, Any] = {}
    exec(mut_src, h3_pipe_mod.__dict__, ns_mut)
    with pytest.raises(RuntimeError, match="boom h3"):
        ns_mut["load_minimax_h3_pipeline"](
            "dummy/h3",
            vae_path="vae.safetensors",
            text_encoder_path="clip_mut.safetensors",
            pipeline_cls=_BoomPipe,
            attach_hooks=False,
            scheduler=None,
        )
    with pytest.raises(AssertionError):
        assert created_encoders[-1].close_calls == 1

    # Mutation M13 (video close ownership): dropping owned closing turns ownership assertion RED
    own_src = textwrap.dedent(inspect.getsource(h3_pipe_mod._attach_pipeline_close_ownership))
    mut_own_src = own_src.replace("close_pipeline_components(*owned)", "pass", 1)
    assert mut_own_src != own_src
    ns_own: dict[str, Any] = {}
    exec(mut_own_src, h3_pipe_mod.__dict__, ns_own)
    with monkeypatch.context() as mp:
        mp.setattr(h3_pipe_mod, "_attach_pipeline_close_ownership", ns_own["_attach_pipeline_close_ownership"])
        p_mut = load_minimax_h3_pipeline(
            "dummy/h3",
            transformer=_SpyXfm(),
            text_encoder_path="clip_mut2.safetensors",
            pipeline_cls=_ExtPipeNoClose,
            attach_hooks=False,
            scheduler=None,
        )
        p_mut.close()
        with pytest.raises(AssertionError):
            assert created_encoders[-1].close_calls == 1


def test_h3_adapter_contracts_device_resolution_and_close_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _DiffusersFastClipAdapter contracts, multi-GPU te_device_id priority, and leak/cycle-free ownership."""
    import gc
    import weakref
    from collections import namedtuple

    import quantfunc.models.clip as clip_mod
    import quantfunc.pipelines.minimax_h3 as h3_pipe_mod
    from quantfunc.core.config import ParallelConfig
    from quantfunc.native import capi

    # 1. _DiffusersFastClipAdapter contracts (.dtype, __enter__/__exit__, tuple raw_out, return_dict=False, device)
    close_count = 0

    class _ContractEncoder:
        def __init__(self, *, act_dtype_id: int = capi.QF_DTYPE_FP16, raw_tuple: bool = False, dev_err: Exception | None = None) -> None:
            self.info = SimpleNamespace(hidden_size=16, num_layers=2, vocab_size=100, act_dtype_id=act_dtype_id)
            self._raw_tuple = raw_tuple
            self._dev_err = dev_err
            self._closed = False

        @property
        def is_closed(self) -> bool:
            return self._closed

        def _resolve_output_device(self, _torch_mod: Any) -> torch.device:
            if self._dev_err is not None:
                raise self._dev_err
            return torch.device("cpu")

        def encode(self, input_ids: Any = None, **_kw: Any) -> Any:
            h = torch.ones((1, int(input_ids.shape[1]), 16), dtype=torch.float32)
            return (h, {"extra": True}) if self._raw_tuple else h

        def close(self) -> None:
            nonlocal close_count
            close_count += 1
            self._closed = True

    enc_fp16 = _ContractEncoder(act_dtype_id=capi.QF_DTYPE_FP16, raw_tuple=True)
    with h3_pipe_mod._DiffusersFastClipAdapter(enc_fp16) as adapter:
        assert adapter._accepts_host_tokens is True
        assert adapter.dtype == torch.float16
        ids = torch.ones((1, 3), dtype=torch.int32)
        out_dict = adapter(input_ids=ids, return_dict=True, output_hidden_states=False)
        assert out_dict.last_hidden_state.shape == (1, 3, 16)
        assert out_dict.hidden_states is None
        out_t1 = adapter(input_ids=ids, return_dict=False, output_hidden_states=False)
        assert isinstance(out_t1, tuple) and len(out_t1) == 1 and out_t1[0].shape == (1, 3, 16)
        out_t2 = adapter(input_ids=ids, return_dict=False, output_hidden_states=True)
        assert isinstance(out_t2, tuple) and len(out_t2) == 2
        assert out_t2[1] == (out_t2[0],)
    assert close_count == 1
    assert enc_fp16.is_closed is True

    adapter_no_info = h3_pipe_mod._DiffusersFastClipAdapter(SimpleNamespace())
    assert adapter_no_info.dtype == torch.bfloat16
    assert adapter_no_info.device == torch.device("cpu")

    adapter_rt_err = h3_pipe_mod._DiffusersFastClipAdapter(
        _ContractEncoder(dev_err=RuntimeError("device_id=9 unavailable"))
    )
    with pytest.raises(RuntimeError, match="device_id=9 unavailable"):
        _ = adapter_rt_err.device

    adapter_attr_err = h3_pipe_mod._DiffusersFastClipAdapter(
        _ContractEncoder(dev_err=AttributeError("no cuda attr"))
    )
    assert adapter_attr_err.device == torch.device("cpu")

    # 2. Multi-GPU te_device_id resolution & loader passthrough
    created_tes: list[Any] = []

    class _DevSpyClip:
        def __init__(self, _w: Any, **kw: Any) -> None:
            self.init_kwargs = dict(kw)
            self.info = SimpleNamespace(hidden_size=16, num_layers=2, vocab_size=100, act_dtype_id=capi.QF_DTYPE_BF16)
            created_tes.append(self)

        def close(self) -> None:
            pass

    class _MinimalExtPipe:
        def __init__(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)

        @classmethod
        def from_pretrained(cls, *_a: Any, **kw: Any) -> Any:
            return cls(**kw)

    monkeypatch.setattr(clip_mod, "FastClipEncoder", _DevSpyClip)
    for kw, expected_dev in (
        ({"parallel": ParallelConfig(devices=(1, 2)), "devices": [3]}, 3),
        ({"parallel": {"devices": [2, 3]}, "devices": [4]}, 4),
        ({"device_id": 1, "devices": [3], "parallel": {"devices": [2, 3]}}, 1),
        ({"parallel": ParallelConfig(devices=()), "devices": [3]}, 3),
        ({"devices": "1"}, 1),
        ({"devices": "1,2"}, 1),
        ({"transformer": SimpleNamespace(device=torch.device("cuda:1"))}, 1),
        ({"transformer": SimpleNamespace(_device_id=2)}, 2),
    ):
        p_dev = load_minimax_h3_pipeline(
            "dummy/h3",
            transformer=kw.pop("transformer", _MiniTransformer()),
            text_encoder_path="clip.safetensors",
            pipeline_cls=_MinimalExtPipe,
            attach_hooks=False,
            scheduler=None,
            **kw,
        )
        assert created_tes[-1].init_kwargs["device_id"] == expected_dev
        p_dev.close()

    te_before = len(created_tes)
    for bad_kw in (
        {"device_id": True},
        {"device_id": -1},
        {"devices": [True]},
        {"devices": ""},
        {"devices": "bogus"},
        {"devices": "1\n"},
        {"devices": "01"},
        {"devices": "0,0"},
        {"parallel": {"devices": [False]}},
        {"parallel": SimpleNamespace(primary_device=True)},
    ):
        with pytest.raises(ValueError):
            load_minimax_h3_pipeline(
                "dummy/h3",
                transformer=_MiniTransformer(),
                text_encoder_path="clip.safetensors",
                pipeline_cls=_MinimalExtPipe,
                attach_hooks=False,
                scheduler=None,
                **bad_kw,  # type: ignore[arg-type]
            )
    assert len(created_tes) == te_before

    # 3. _attach_pipeline_close_ownership lifecycle: zero class leak, zero ref cycle, fragile class safety
    class _Comp:
        def __init__(self) -> None:
            self.calls = 0

        def close(self) -> None:
            self.calls += 1

    # (a) DynamicPipe class is GC'd after del p, DynamicPipe; gc.collect() (no permanent cache leak)
    def _make_and_drop_dynamic() -> weakref.ReferenceType[type[Any]]:
        class _DynamicPipe:
            pass

        ref_cls = weakref.ref(_DynamicPipe)
        c1 = _Comp()
        c2 = _Comp()
        p1 = h3_pipe_mod._attach_pipeline_close_ownership(_DynamicPipe(), (c1,))
        p2 = h3_pipe_mod._attach_pipeline_close_ownership(_DynamicPipe(), (c2,))
        assert isinstance(p1, _DynamicPipe) and type(p1) is type(p2)
        assert _DynamicPipe in h3_pipe_mod._MANAGED_CTX_SUBCLASSES
        del p1, p2, _DynamicPipe
        return ref_cls

    dyn_cls_ref = _make_and_drop_dynamic()
    gc.collect()
    assert dyn_cls_ref() is None

    # (b) Zero strong reference cycle: del p drops refcount to 0 immediately BEFORE gc.collect()
    class _CycleCheckPipe:
        def __init__(self) -> None:
            self.ext_calls = 0

        def close(self) -> None:
            self.ext_calls += 1

    comp_cyc = _Comp()
    p_cyc = h3_pipe_mod._attach_pipeline_close_ownership(_CycleCheckPipe(), (comp_cyc,))
    p_cyc_ref = weakref.ref(p_cyc)
    del p_cyc
    assert p_cyc_ref() is None
    assert comp_cyc.calls == 0

    # Also verify bound method stored directly in instance __dict__ creates zero cycle
    class _InstBoundPipe:
        def _do_close(self) -> None:
            pass

    inst_bound = _InstBoundPipe()
    inst_bound.close = inst_bound._do_close  # type: ignore[attr-defined]
    p_bound = h3_pipe_mod._attach_pipeline_close_ownership(inst_bound, (_Comp(),))
    p_bound_ref = weakref.ref(p_bound)
    del inst_bound, p_bound
    assert p_bound_ref() is None

    # (c) SimpleNamespace wraps safely, provides context manager, and chains instance close()
    sn_events: list[str] = []
    sn_comp = _Comp()
    sn = SimpleNamespace(close=lambda: sn_events.append("sn"))
    p_sn = h3_pipe_mod._attach_pipeline_close_ownership(sn, (sn_comp,))
    assert isinstance(p_sn, h3_pipe_mod._OwnedPipelineWrapper)
    with p_sn:
        pass
    assert sn_events == ["sn"] and sn_comp.calls == 1

    # (d) EmptySlotsPipe, namedtuple, and DictNoWeak safely fall back to wrapper and close owned
    class _EmptySlotsPipe:
        __slots__ = ()

    slots_comp = _Comp()
    with h3_pipe_mod._attach_pipeline_close_ownership(_EmptySlotsPipe(), (slots_comp,)) as p_slots:
        assert p_slots._owned_components == (slots_comp,)
    assert slots_comp.calls == 1

    # (d2) Read-only @property close (both with and without ctx) rolls back pipe.__class__ and closes external once
    class _PropClosePipeCtx:
        def __init__(self, log: list[str]) -> None:
            self._log = log

        def __enter__(self) -> _PropClosePipeCtx:
            return self

        def __exit__(self, *_a: Any) -> None:
            self._log.append("orig_exit")

        @property
        def close(self) -> Any:
            return lambda: self._log.append("prop_close")

    class _PropClosePipeNoCtx:
        def __init__(self, log: list[str]) -> None:
            self._log = log

        @property
        def close(self) -> Any:
            return lambda: self._log.append("prop_close")

    for has_ctx_ro, prop_cls in ((False, _PropClosePipeNoCtx), (True, _PropClosePipeCtx)):
        ro_log: list[str] = []
        ro_orig = prop_cls(ro_log)
        ro_comp = _Comp()
        wrapped_ro = h3_pipe_mod._attach_pipeline_close_ownership(ro_orig, (ro_comp,))
        assert type(ro_orig) is prop_cls
        with wrapped_ro:
            pass
        expected_log = ["orig_exit", "prop_close"] if has_ctx_ro else ["prop_close"]
        assert ro_log == expected_log and ro_comp.calls == 1

    _TuplePipe = namedtuple("_TuplePipe", ["tag"])
    tup_comp = _Comp()
    p_tup = h3_pipe_mod._attach_pipeline_close_ownership(_TuplePipe("x"), (tup_comp,))
    assert p_tup.tag == "x"
    p_tup.close()
    assert tup_comp.calls == 1

    class _DictNoWeakPipe:
        __slots__ = ("__dict__",)

        def __init__(self) -> None:
            self.ext_calls = 0

        def close(self) -> None:
            self.ext_calls += 1

    dnw_comp = _Comp()
    p_dnw = h3_pipe_mod._attach_pipeline_close_ownership(_DictNoWeakPipe(), (dnw_comp,))
    p_dnw.close()
    assert p_dnw.ext_calls == 1 and dnw_comp.calls == 1

    # (e) __init_subclass__ raising & FinalLike metaclass wrap safely and provide context manager + close()
    class _InitSubBase:
        def __init_subclass__(cls, **_kw: Any) -> None:
            if cls.__name__.endswith("OwnedCtx"):
                raise RuntimeError("forbid owned subclass")

    class _InitSubChild(_InitSubBase):
        pass

    init_comp = _Comp()
    p_init = h3_pipe_mod._attach_pipeline_close_ownership(_InitSubChild(), (init_comp,))
    assert isinstance(p_init, h3_pipe_mod._OwnedPipelineWrapper)
    with p_init:
        pass
    assert init_comp.calls == 1

    class _FinalMeta(type):
        def __new__(mcls, name: str, bases: tuple[type[Any], ...], ns: dict[str, Any]) -> type[Any]:
            if bases:
                raise TypeError("final class")
            return super().__new__(mcls, name, bases, ns)

    class _FinalLike(metaclass=_FinalMeta):
        pass

    final_comp = _Comp()
    p_final = h3_pipe_mod._attach_pipeline_close_ownership(_FinalLike(), (final_comp,))
    assert isinstance(p_final, h3_pipe_mod._OwnedPipelineWrapper)
    with p_final:
        pass
    assert final_comp.calls == 1

    # (f) NoCloseCtxPipe: __exit__ chains original __exit__ and closes owned components in finally
    class _NoCloseCtxPipe:
        def __init__(self) -> None:
            self.exited = False

        def __enter__(self) -> Any:
            return self

        def __exit__(self, _et: Any, _e: Any, _tb: Any) -> bool:
            self.exited = True
            return False

    ctx_comp = _Comp()
    with h3_pipe_mod._attach_pipeline_close_ownership(_NoCloseCtxPipe(), (ctx_comp,)) as p_ctx:
        assert isinstance(p_ctx, _NoCloseCtxPipe)
    assert p_ctx.exited is True and ctx_comp.calls == 1

    class _NoCloseCtxSuppress(_NoCloseCtxPipe):
        def __exit__(self, _et: Any, _e: Any, _tb: Any) -> bool:
            self.exited = True
            return True

    sup_comp = _Comp()
    with h3_pipe_mod._attach_pipeline_close_ownership(_NoCloseCtxSuppress(), (sup_comp,)) as p_sup:
        raise ValueError("suppressed")
    assert p_sup.exited is True and sup_comp.calls == 1

    class _NoCloseCtxBoom(_NoCloseCtxPipe):
        def __exit__(self, _et: Any, _e: Any, _tb: Any) -> bool:
            self.exited = True
            raise RuntimeError("exit boom")

    boom_comp = _Comp()
    with pytest.raises(RuntimeError, match="exit boom"):
        with h3_pipe_mod._attach_pipeline_close_ownership(_NoCloseCtxBoom(), (boom_comp,)):
            pass
    assert boom_comp.calls == 1

    class _NoCloseCtxFinal(metaclass=_FinalMeta):
        def __init__(self) -> None:
            self.exited = False

        def __enter__(self) -> Any:
            return self

        def __exit__(self, _et: Any, _e: Any, _tb: Any) -> bool:
            self.exited = True
            return False

    ctx_final_comp = _Comp()
    with h3_pipe_mod._attach_pipeline_close_ownership(_NoCloseCtxFinal(), (ctx_final_comp,)) as p_cf:
        pass
    assert p_cf.exited is True and ctx_final_comp.calls == 1


def test_minimax_h3_pipelines_vae_orthogonal_sparse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T32 + T34 (O4-M5): load_minimax_h3_pipeline & load_minimax_h3_image_pipeline forward vae_sparse_attention + mutation."""
    import inspect
    import textwrap

    import quantfunc.models.minimax_h3_vae as h3_vae_mod
    import quantfunc.pipelines.minimax_h3 as h3_pipe_mod
    import quantfunc.pipelines.minimax_h3_image as h3_img_pipe_mod

    seen_vae_kw: list[dict[str, Any]] = []

    class _FakeVaeObj:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw
            self.closed = False

        def close(self) -> None:
            self.closed = True

    def _fake_vae_from_pretrained(cls: Any, path: Any, **kw: Any) -> _FakeVaeObj:
        del cls
        seen_vae_kw.append({"path": str(path), **kw})
        return _FakeVaeObj(**kw)

    monkeypatch.setattr(
        h3_vae_mod.QuantFuncMiniMaxH3VideoVAE,
        "from_pretrained",
        classmethod(_fake_vae_from_pretrained),
    )

    class _FakeClassicPipe:
        @classmethod
        def from_pretrained(cls, model_id: str, **kw: Any) -> Any:
            return SimpleNamespace(model_id=model_id, **kw)

    stub_xfm = SimpleNamespace(_is_quantfunc_transformer=True)
    fake_vae_file = tmp_path / "h3_vae.safetensors"
    fake_vae_file.write_bytes(b"placeholder")

    # 1. Positive matrix: both pipelines forward vae_attention_mode and normalized vae_sparse_attention
    cases = [
        ("int4_pv8", True, "on"),
        ("bf16", False, "off"),
        ("int8", "on", "on"),
        ("auto", "auto", "auto"),
    ]
    for attn_mode, sp_in, sp_norm in cases:
        seen_vae_kw.clear()
        p_vid = h3_pipe_mod.load_minimax_h3_pipeline(
            "MiniMaxAI/MiniMax-H3",
            vae_path=fake_vae_file,
            vae_attention_mode=attn_mode,
            vae_sparse_attention=sp_in,
            transformer=stub_xfm,
            pipeline_cls=_FakeClassicPipe,
            attach_hooks=False,
            scheduler=None,
        )
        try:
            assert len(seen_vae_kw) == 1
            assert seen_vae_kw[0]["attention_mode"] == attn_mode
            assert seen_vae_kw[0]["sparse_attention"] == sp_norm
        finally:
            p_vid.close()

        seen_vae_kw.clear()
        p_img = h3_img_pipe_mod.load_minimax_h3_image_pipeline(
            "MiniMaxAI/MiniMax-H3-Image",
            vae_path=fake_vae_file,
            vae_attention_mode=attn_mode,
            vae_sparse_attention=sp_in,
            transformer=stub_xfm,
            pipeline_cls=_FakeClassicPipe,
            attach_hooks=False,
            scheduler=None,
        )
        try:
            assert len(seen_vae_kw) == 1
            assert seen_vae_kw[0]["attention_mode"] == attn_mode
            assert seen_vae_kw[0]["sparse_attention"] == sp_norm
        finally:
            p_img.close()

    # 2. Negative: conflicting ("sparse", False) & bad sparse value fail closed BEFORE calling VAE from_pretrained
    seen_vae_kw.clear()
    for bad_pair in (("sparse", False), ("sparse", "off"), ("auto", 1), ("auto", "maybe")):
        for loader_fn in (h3_pipe_mod.load_minimax_h3_pipeline, h3_img_pipe_mod.load_minimax_h3_image_pipeline):
            with pytest.raises(ValueError):
                loader_fn(
                    "MiniMaxAI/MiniMax-H3",
                    vae_path=fake_vae_file,
                    vae_attention_mode=bad_pair[0],
                    vae_sparse_attention=bad_pair[1],  # type: ignore[arg-type]
                    transformer=stub_xfm,
                    pipeline_cls=_FakeClassicPipe,
                    attach_hooks=False,
                    scheduler=None,
                )
    assert seen_vae_kw == []

    # 3. T34 (O4-M5) mutation: dropping sparse_attention forwarding in load_minimax_h3_pipeline turns test RED
    src = textwrap.dedent(inspect.getsource(h3_pipe_mod.load_minimax_h3_pipeline))
    mut_src = src.replace("sparse_attention=vae_sparse_attention,", "", 1)
    assert mut_src != src
    ns_mut: dict[str, Any] = {}
    exec(mut_src, h3_pipe_mod.__dict__, ns_mut)
    seen_vae_kw.clear()
    p_mut = ns_mut["load_minimax_h3_pipeline"](
        "MiniMaxAI/MiniMax-H3",
        vae_path=fake_vae_file,
        vae_attention_mode="bf16",
        vae_sparse_attention="on",
        transformer=stub_xfm,
        pipeline_cls=_FakeClassicPipe,
        attach_hooks=False,
        scheduler=None,
    )
    try:
        with pytest.raises(AssertionError):
            assert seen_vae_kw[0].get("sparse_attention") == "on"
    finally:
        p_mut.close()


def test_load_minimax_h3_pipeline_modular_diffusers_043_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Package 4: diffusers >= 0.43 ModularPipeline init/load_components/update_components, no transformer_ref, cleanup & mutations."""
    import inspect
    import textwrap

    import torch

    import quantfunc.models.minimax_h3_vae as h3_vae_mod
    import quantfunc.pipelines.minimax_h3 as h3_pipe_mod
    from quantfunc.models.minimax_h3 import QuantFuncMiniMaxH3Transformer3DModel

    # 1. Positive (classic DiffusionPipeline mock): exact legacy from_pretrained(model_id, transformer=..., **pipe_kwargs) path unchanged
    classic_calls: list[dict[str, Any]] = []

    class _ClassicDiffusionPipe:
        @classmethod
        def from_pretrained(cls, model_id: str, **kw: Any) -> Any:
            classic_calls.append({"model_id": model_id, **kw})
            return SimpleNamespace(model_id=model_id, **kw)

    stub_xfm = SimpleNamespace(_is_quantfunc_transformer=True)
    p_classic = h3_pipe_mod.load_minimax_h3_pipeline(
        "MiniMaxAI/MiniMax-H3",
        transformer=stub_xfm,
        torch_dtype=torch.bfloat16,
        pipeline_cls=_ClassicDiffusionPipe,
        attach_hooks=False,
        scheduler=None,
        trust_remote_code=True,
    )
    assert len(classic_calls) == 1
    assert classic_calls[0]["transformer"] is stub_xfm
    assert classic_calls[0]["torch_dtype"] == torch.bfloat16
    assert classic_calls[0]["trust_remote_code"] is True
    assert p_classic.transformer is stub_xfm

    # 2. Positive (diffusers 0.43 ModularPipeline mock): strict init_kwargs whitelist, excludes transformer_ref & supplied components
    def _make_modular_cls(*, fail_component: str | None = None) -> tuple[type[Any], dict[str, Any]]:
        records: dict[str, Any] = {
            "init_kwargs": None,
            "load_calls": [],
            "update_calls": [],
        }

        class _Spec:
            def __init__(self, creation: str = "from_pretrained", repo: str | None = "MiniMaxAI/MiniMax-H3") -> None:
                self.default_creation_method = creation
                self.pretrained_model_name_or_path = repo

        class _FakeModularPipe:
            def __init__(self) -> None:
                self._component_specs = {
                    "transformer": _Spec(),
                    "transformer_ref": _Spec(),
                    "vae": _Spec(),
                    "text_encoder": _Spec(),
                    "audio_vae": _Spec(),
                    "tokenizer": _Spec(),
                    "scheduler": _Spec(),
                    "audio_scheduler": _Spec(),
                    "guider": _Spec(creation="from_config", repo=None),
                }
                for name in self._component_specs:
                    setattr(self, name, None)
                self.guider = SimpleNamespace(name="guider")

            @classmethod
            def from_pretrained(cls, model_id: str, **kw: Any) -> _FakeModularPipe:
                # Real diffusers 0.43 ModularPipeline.from_pretrained rejects unknown component/dtype kwargs
                allowed = {
                    "trust_remote_code",
                    "components_manager",
                    "collection",
                    "workflow",
                    "cache_dir",
                    "force_download",
                    "proxies",
                    "token",
                    "local_files_only",
                    "revision",
                }
                bad = set(kw.keys()) - allowed
                if bad:
                    raise TypeError(f"ModularPipeline.from_pretrained got unexpected kwargs: {sorted(bad)}")
                records["model_id"] = model_id
                records["init_kwargs"] = dict(kw)
                return cls()

            def load_components(self, *, names: list[str] | None = None, **kw: Any) -> None:
                # Real diffusers 0.43 ModularPipeline.load_components raises ValueError if both names & workflow passed
                if names is not None and "workflow" in kw:
                    raise ValueError("Cannot pass both 'names' and 'workflow' to load_components")
                records["load_calls"].append({"names": list(names or ()), "kwargs": dict(kw)})
                for name in names or ():
                    if name == fail_component:
                        # Real diffusers swallows exceptions and leaves the component as None
                        setattr(self, name, None)
                    else:
                        comp = SimpleNamespace(loaded_name=name)
                        comp.close = lambda _n=name: records.setdefault("closed_pipe_comps", []).append(_n)
                        setattr(self, name, comp)
                records["pipe_instance"] = self

            @property
            def components(self) -> dict[str, Any]:
                return {name: getattr(self, name, None) for name in self._component_specs}

            def update_components(self, **kw: Any) -> None:
                records["update_calls"].append(dict(kw))
                for k, v in kw.items():
                    setattr(self, k, v)

        return _FakeModularPipe, records

    mod_cls, rec = _make_modular_cls()
    stub_vae = SimpleNamespace(tag="supplied_vae")
    stub_te = SimpleNamespace(tag="supplied_te")
    p_mod = h3_pipe_mod.load_minimax_h3_pipeline(
        "MiniMaxAI/MiniMax-H3",
        transformer=stub_xfm,
        vae=stub_vae,
        text_encoder=stub_te,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        workflow="t2v",
        local_files_only=True,
        revision="main",
        token="tok_placeholder",
        device_id=0,
        pipeline_cls=mod_cls,
        attach_hooks=False,
        scheduler=None,
    )
    assert rec["init_kwargs"] == {
        "trust_remote_code": True,
        "workflow": "t2v",
        "local_files_only": True,
        "revision": "main",
        "token": "tok_placeholder",
    }
    assert len(rec["load_calls"]) == 1
    loaded_names = rec["load_calls"][0]["names"]
    loaded_kw = rec["load_calls"][0]["kwargs"]
    # NEVER download 61.7 GB BF16 transformer_ref, nor supplied transformer/vae/text_encoder, nor non-pretrained guider
    assert "transformer" not in loaded_names
    assert "transformer_ref" not in loaded_names
    assert "vae" not in loaded_names
    assert "text_encoder" not in loaded_names
    assert "guider" not in loaded_names
    assert set(loaded_names) == {"audio_vae", "tokenizer", "scheduler", "audio_scheduler"}
    assert "workflow" not in loaded_kw
    assert "device_id" not in loaded_kw
    assert loaded_kw["dtype"] == torch.bfloat16
    assert loaded_kw["local_files_only"] is True
    assert loaded_kw["revision"] == "main"
    assert loaded_kw["token"] == "tok_placeholder"
    assert len(rec["update_calls"]) == 1
    assert rec["update_calls"][0] == {
        "transformer": stub_xfm,
        "vae": stub_vae,
        "text_encoder": stub_te,
    }
    assert p_mod.transformer is stub_xfm and p_mod.vae is stub_vae and p_mod.text_encoder is stub_te
    assert p_mod.audio_vae.loaded_name == "audio_vae"

    # 3. Positive: supplying transformer_ref without transformer excludes transformer and does NOT auto-load QuantFunc transformer
    mod_ref_cls, rec_ref = _make_modular_cls()
    stub_ref_xfm = SimpleNamespace(_is_quantfunc_transformer=True, tag="ref")
    with monkeypatch.context() as mp:
        mp.setattr(
            QuantFuncMiniMaxH3Transformer3DModel,
            "from_pretrained",
            classmethod(lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not auto-create transformer"))),
        )
        p_ref = h3_pipe_mod.load_minimax_h3_pipeline(
            "MiniMaxAI/MiniMax-H3",
            transformer_ref=stub_ref_xfm,
            pipeline_cls=mod_ref_cls,
            attach_hooks=False,
            scheduler=None,
        )
    assert "transformer" not in rec_ref["load_calls"][0]["names"]
    assert "transformer_ref" not in rec_ref["load_calls"][0]["names"]
    assert rec_ref["update_calls"][0] == {"transformer_ref": stub_ref_xfm}
    assert p_ref.transformer_ref is stub_ref_xfm

    # 4. Negative + Cleanup: load_components silently leaving a required component None raises RuntimeError AND closes created components
    closed_tags: list[str] = []

    class _ClosableComp:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self._is_quantfunc_transformer = tag == "xfm"

        def close(self) -> None:
            closed_tags.append(self.tag)

    mod_fail_cls, _rec_fail = _make_modular_cls(fail_component="audio_vae")
    fake_vae = tmp_path / "m_vae.safetensors"
    fake_te = tmp_path / "m_te.safetensors"
    fake_vae.write_bytes(b"v")
    fake_te.write_bytes(b"t")
    with monkeypatch.context() as mp:
        mp.setattr(
            h3_vae_mod.QuantFuncMiniMaxH3VideoVAE,
            "from_pretrained",
            classmethod(lambda *_a, **_kw: _ClosableComp("vae")),
        )
        mp.setattr(
            QuantFuncMiniMaxH3Transformer3DModel,
            "from_pretrained",
            classmethod(lambda *_a, **_kw: _ClosableComp("xfm")),
        )
        mp.setattr(
            h3_pipe_mod,
            "_load_h3_fast_clip_adapter",
            lambda *_a, **_kw: _ClosableComp("te"),
        )
        with pytest.raises(RuntimeError, match="audio_vae"):
            h3_pipe_mod.load_minimax_h3_pipeline(
                "MiniMaxAI/MiniMax-H3",
                vae_path=fake_vae,
                text_encoder_path=fake_te,
                pipeline_cls=mod_fail_cls,
                attach_hooks=False,
                scheduler=None,
            )
    assert set(closed_tags) == {"vae", "xfm", "te"}
    # Dim 4 GAP 1: partially instantiated pipe components before silent-None error are ALSO closed & detached
    failed_pipe = _rec_fail["pipe_instance"]
    assert set(_rec_fail.get("closed_pipe_comps", [])) >= {"tokenizer", "scheduler", "audio_scheduler"}
    assert failed_pipe.tokenizer is None and failed_pipe.scheduler is None and failed_pipe.audio_scheduler is None

    # 4b. Dim 2 DEFECT 7: pretrained_component_names fallback branch (when _component_specs is missing/empty)
    fb_records: dict[str, Any] = {"load_calls": [], "update_calls": []}

    class _FallbackModularPipe:
        pretrained_component_names = ("transformer", "transformer_ref", "vae", "audio_vae", "tokenizer", "scheduler")

        def __init__(self) -> None:
            self._component_specs: dict[str, Any] = {}
            for cname in self.pretrained_component_names:
                setattr(self, cname, None)
            self.tokenizer = SimpleNamespace(preloaded=True)

        @classmethod
        def from_pretrained(cls, _model_id: str, **_kw: Any) -> _FallbackModularPipe:
            return cls()

        def load_components(self, *, names: list[str] | None = None, **kw: Any) -> None:
            fb_records["load_calls"].append({"names": list(names or ()), "kwargs": dict(kw)})
            for cname in names or ():
                setattr(self, cname, SimpleNamespace(loaded_name=cname))

        def update_components(self, **kw: Any) -> None:
            fb_records["update_calls"].append(dict(kw))
            for k, v in kw.items():
                setattr(self, k, v)

    p_fb = h3_pipe_mod.load_minimax_h3_pipeline(
        "MiniMaxAI/MiniMax-H3",
        transformer=stub_xfm,
        vae=stub_vae,
        pipeline_cls=_FallbackModularPipe,
        attach_hooks=False,
        scheduler=None,
    )
    assert set(fb_records["load_calls"][0]["names"]) == {"audio_vae", "scheduler"}
    assert "transformer_ref" not in fb_records["load_calls"][0]["names"]
    assert "tokenizer" not in fb_records["load_calls"][0]["names"]
    assert p_fb.transformer is stub_xfm and p_fb.vae is stub_vae and p_fb.audio_vae.loaded_name == "audio_vae"

    # 4c. Dim 3 GAP 1: attach_hooks=True binds session hooks cleanly on modular pipe (both transformer and transformer_ref)
    from quantfunc.accelerate.hooks import discover_transformers

    class _HookableSched:
        def __init__(self) -> None:
            self.timesteps = None
            self.sigmas = None

        def set_timesteps(self, num_inference_steps: int, **_kw: Any) -> None:
            self.timesteps = list(range(num_inference_steps))
            self.sigmas = [1.0 - (i / max(1, num_inference_steps)) for i in range(num_inference_steps)] + [0.0]

    for role_kw in ({"transformer": stub_xfm}, {"transformer_ref": stub_ref_xfm}):
        hook_cls, _hook_rec = _make_modular_cls()
        orig_load = hook_cls.load_components

        def _load_with_sched(self: Any, *, names: list[str] | None = None, _orig: Any = orig_load, **kw: Any) -> None:
            _orig(self, names=names, **kw)
            if "scheduler" in (names or ()):
                self.scheduler = _HookableSched()

        hook_cls.load_components = _load_with_sched  # type: ignore[method-assign]
        with monkeypatch.context() as mp:
            if "transformer_ref" in role_kw:
                mp.setattr(
                    QuantFuncMiniMaxH3Transformer3DModel,
                    "from_pretrained",
                    classmethod(lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not auto-create"))),
                )
            p_hooked = h3_pipe_mod.load_minimax_h3_pipeline(
                "MiniMaxAI/MiniMax-H3",
                pipeline_cls=hook_cls,
                attach_hooks=True,
                scheduler=None,
                **role_kw,
            )
        discovered = discover_transformers(p_hooked)
        expected_xfm = next(iter(role_kw.values()))
        assert discovered == [expected_xfm]
        p_hooked.scheduler.set_timesteps(6)
        assert getattr(p_hooked, "_qf_hook_state", None) is not None

    # 5. Mutations: (a) dropping transformer_ref exclusion loads transformer_ref -> RED; (b) dropping silent-None check swallows audio_vae=None -> RED
    mod_src = textwrap.dedent(inspect.getsource(h3_pipe_mod._load_modular_minimax_h3_pipeline))
    mut_ref_src = mod_src.replace('excluded.add("transformer_ref")', "pass", 1)
    assert mut_ref_src != mod_src
    ns_ref: dict[str, Any] = {}
    exec(mut_ref_src, h3_pipe_mod.__dict__, ns_ref)
    mod_mut_cls, rec_mut = _make_modular_cls()
    ns_ref["_load_modular_minimax_h3_pipeline"](
        mod_mut_cls,
        "MiniMaxAI/MiniMax-H3",
        transformer=stub_xfm,
        torch_dtype=torch.bfloat16,
        pipe_kwargs={},
    )
    with pytest.raises(AssertionError):
        assert "transformer_ref" not in rec_mut["load_calls"][0]["names"]

    mut_none_src = mod_src.replace("if missing:", "if False:", 1)
    assert mut_none_src != mod_src
    ns_none: dict[str, Any] = {}
    exec(mut_none_src, h3_pipe_mod.__dict__, ns_none)
    mod_fail2_cls, _ = _make_modular_cls(fail_component="audio_vae")
    p_silent = ns_none["_load_modular_minimax_h3_pipeline"](
        mod_fail2_cls,
        "MiniMaxAI/MiniMax-H3",
        transformer=stub_xfm,
        torch_dtype=torch.bfloat16,
        pipe_kwargs={},
    )
    assert p_silent.audio_vae is None






