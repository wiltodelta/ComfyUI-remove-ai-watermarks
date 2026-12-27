"""Compatibility tests for the remove-ai-watermarks library boundary."""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import numpy as np

import nodes


def test_root_init_loads_without_package_context() -> None:
    root_init = Path(__file__).parents[1] / "__init__.py"
    spec = importlib.util.spec_from_file_location("_comfy_root", root_init)

    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = ""
    spec.loader.exec_module(module)
    assert all(
        module.NODE_CLASS_MAPPINGS[key] is value
        for key, value in nodes.NODE_CLASS_MAPPINGS.items()
    )


def _stub_tensor_boundary(monkeypatch: Any) -> None:
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    monkeypatch.setattr(nodes, "_tensor_to_bgr_list", lambda image: [frame])
    monkeypatch.setattr(nodes, "_bgr_list_to_tensor", lambda frames: "tensor")


def test_visible_auto_uses_current_registry_api(monkeypatch: Any) -> None:
    from remove_ai_watermarks import watermark_registry

    _stub_tensor_boundary(monkeypatch)
    calls: list[tuple[str, str]] = []

    def remove_auto_marks(
        image: np.ndarray[Any, Any],
        *,
        backend: str,
        sensitivity: str,
    ) -> tuple[np.ndarray[Any, Any], list[str]]:
        calls.append((backend, sensitivity))
        return image, ["Google Gemini sparkle"]

    monkeypatch.setattr(watermark_registry, "remove_auto_marks", remove_auto_marks)

    output, info = nodes.RAIWRemoveVisibleWatermark().remove(
        object(),
        "auto",
        backend="cv2",
        sensitivity="strict",
    )

    assert output == "tensor"
    assert info == "Google Gemini sparkle"
    assert calls == [("cv2", "strict")]


def test_detect_reports_every_batch_frame_and_best_fired_mark(monkeypatch: Any) -> None:
    from remove_ai_watermarks import watermark_registry

    frames = [np.zeros((8, 8, 3), dtype=np.uint8)] * 2
    monkeypatch.setattr(nodes, "_tensor_to_bgr_list", lambda image: frames)
    detections = iter(
        [
            [
                SimpleNamespace(
                    label="fired", detected=True, confidence=0.6, key="fired"
                ),
                SimpleNamespace(
                    label="near miss", detected=False, confidence=0.9, key="near"
                ),
            ],
            [
                SimpleNamespace(
                    label="second", detected=True, confidence=0.7, key="second"
                )
            ],
        ]
    )
    monkeypatch.setattr(
        watermark_registry, "detect_marks", lambda image: next(detections)
    )

    report, detected, confidence, mark = nodes.RAIWDetectVisibleWatermark().detect(
        object()
    )

    assert "frame 0: fired: YES (0.60)" in report
    assert "frame 1: second: YES (0.70)" in report
    assert detected is True
    assert confidence == 0.7
    assert mark == "second"


def test_input_choices_follow_library_types() -> None:
    from remove_ai_watermarks import region_eraser, watermark_registry

    visible = nodes.RAIWRemoveVisibleWatermark.INPUT_TYPES()["optional"]
    erase = nodes.RAIWEraseRegion.INPUT_TYPES()["optional"]

    assert visible["backend"][0] == list(get_args(watermark_registry.Backend))
    assert visible["sensitivity"][0] == list(get_args(watermark_registry.Sensitivity))
    assert erase["backend"][0] == list(get_args(region_eraser.Backend))


def test_invisible_node_offers_no_knob_the_profiles_cannot_honor() -> None:
    """Model id, step count, CFG and device are fixed by the profile.

    The library deleted every one of them; a widget for any of them can only produce
    an error several frames below the queue prompt. (Which list of pipelines the
    widget offers is asserted against the library in
    ``test_the_pipeline_widget_offers_exactly_the_library_profiles``.)
    """
    types = nodes.RAIWRemoveInvisibleWatermark.INPUT_TYPES()
    widgets = set(types["required"]) | set(types["optional"])

    assert not widgets & {
        "steps",
        "guidance_scale",
        "device",
        "model",
        "min_resolution",
        "upscaler",
    }


def test_package_installs_cpu_extras() -> None:
    root = Path(__file__).parents[1]
    project = (root / "pyproject.toml").read_text()
    requirements = (root / "requirements.txt").read_text().splitlines()
    test_script = (root / "scripts" / "test.sh").read_text()

    match = re.search(r'dependencies = \["([^"]+)"\]', project)
    assert match is not None
    dependency = match.group(1)
    assert dependency.startswith("remove-ai-watermarks[source-classify,visible]>=")
    assert requirements == [dependency]
    assert '"remove-ai-watermarks[source-classify,visible]==$LIBRARY_VERSION"' in test_script


def test_core_file_nodes_are_registered() -> None:
    assert {
        "RAIWIdentifyProvenance",
        "RAIWStripMetadata",
        "RAIWRemoveAllWatermarks",
    } <= nodes.NODE_CLASS_MAPPINGS.keys()


def test_identify_node_returns_versioned_report(
    monkeypatch: Any, tmp_path: Path
) -> None:
    from remove_ai_watermarks import identify as identify_module

    source = tmp_path / "source.png"
    source.write_bytes(b"fixture")
    report = SimpleNamespace(
        is_ai_generated=True,
        platform="Example AI",
        confidence="high",
        to_dict=lambda: {"schema_version": 1, "is_ai_generated": True},
    )
    monkeypatch.setattr(identify_module, "identify", lambda *args, **kwargs: report)

    payload, verdict, platform, confidence = nodes.RAIWIdentifyProvenance().identify(
        str(source)
    )

    assert json.loads(payload) == {"schema_version": 1, "is_ai_generated": True}
    assert (verdict, platform, confidence) == ("AI-generated", "Example AI", "high")


def test_identify_node_preserves_negative_verdict(
    monkeypatch: Any, tmp_path: Path
) -> None:
    from remove_ai_watermarks import identify as identify_module

    source = tmp_path / "source.png"
    source.write_bytes(b"fixture")
    report = SimpleNamespace(
        is_ai_generated=False,
        platform=None,
        confidence="medium",
        to_dict=lambda: {"schema_version": 1, "is_ai_generated": False},
    )
    monkeypatch.setattr(identify_module, "identify", lambda *args, **kwargs: report)

    _, verdict, platform, confidence = nodes.RAIWIdentifyProvenance().identify(
        str(source)
    )

    assert (verdict, platform, confidence) == ("not AI", "", "medium")


def test_strip_metadata_node_verifies_and_returns_file(
    monkeypatch: Any, tmp_path: Path
) -> None:
    from remove_ai_watermarks import metadata

    source = tmp_path / "source.png"
    output = tmp_path / "nested" / "clean.png"
    source.write_bytes(b"fixture")

    def strip_and_verify(
        src: Path, dst: Path, *, keep_standard: bool
    ) -> tuple[Path, dict[str, str]]:
        assert src == source
        assert keep_standard is False
        dst.write_bytes(b"clean")
        return dst, {}

    monkeypatch.setattr(metadata, "strip_and_verify", strip_and_verify)
    monkeypatch.setattr(nodes, "_path_to_tensor", lambda path: "tensor")

    image, path, info = nodes.RAIWStripMetadata().strip(
        str(source), str(output), keep_standard=False
    )

    assert (image, path, info) == (
        "tensor",
        str(output),
        "AI metadata stripped and verified",
    )


def test_remove_all_node_forwards_current_library_options(
    monkeypatch: Any, tmp_path: Path
) -> None:
    import remove_ai_watermarks as raiw

    source = tmp_path / "source.png"
    output = tmp_path / "clean.png"
    source.write_bytes(b"fixture")
    calls: list[dict[str, Any]] = []

    def remove_all(src: Path, dst: Path, **kwargs: Any) -> Any:
        calls.append({"source": src, "output": dst, **kwargs})
        kwargs["progress"]("visible", "Google Gemini sparkle")
        kwargs["progress"]("invisible", "removed")
        kwargs["progress"]("metadata", "stripped")
        dst.write_bytes(b"clean")
        return SimpleNamespace(output=dst, invisible="removed")

    monkeypatch.setattr(raiw, "remove_all", remove_all)
    monkeypatch.setattr(nodes, "_path_to_tensor", lambda path: "tensor")

    image, path, info = nodes.RAIWRemoveAllWatermarks().remove(
        str(source),
        pipeline="sdxl-zimage",
        output_path=str(output),
        force_invisible=True,
        backend="cv2",
        sensitivity="strict",
        strength=0.4,
        tile=True,
    )

    assert (image, path) == ("tensor", str(output))
    assert info == (
        "visible: Google Gemini sparkle; invisible: removed; metadata: stripped"
    )
    call = calls[0]
    assert call["force"] is True
    assert call["backend"] == "cv2"
    assert call["sensitivity"] == "strict"
    assert call["invisible"].pipeline == "sdxl-zimage"
    assert call["invisible"].strength == 0.4
    assert call["invisible"].tile is True


def test_the_node_defers_every_fixed_setting_to_the_library(monkeypatch: Any) -> None:
    from remove_ai_watermarks import image_io, invisible_engine

    _stub_tensor_boundary(monkeypatch)
    constructor_calls: list[dict[str, Any]] = []
    removal_calls: list[dict[str, Any]] = []

    class StubEngine:
        def __init__(self, **kwargs: Any) -> None:
            constructor_calls.append(kwargs)

        def remove_watermark(self, **kwargs: Any) -> Path:
            removal_calls.append(kwargs)
            return kwargs["output_path"]

    monkeypatch.setattr(invisible_engine, "InvisibleEngine", StubEngine)
    monkeypatch.setattr(invisible_engine, "is_available", lambda: True)
    monkeypatch.setattr(image_io, "imwrite", lambda path, image: True)
    monkeypatch.setattr(
        image_io,
        "imread",
        lambda path: np.zeros((8, 8, 3), dtype=np.uint8),
    )

    node = nodes.RAIWRemoveInvisibleWatermark()
    outputs = [
        node.remove(
            object(),
            pipeline="qwen-zimage",
            strength=0.0,
            seed=0,
            adaptive_polish="profile default",
            cpu_offload=True,
            tile=True,
            tile_size=768,
            tile_overlap=96,
        )
        for _ in range(2)
    ]

    assert outputs == [("tensor",), ("tensor",)]
    # Built once for two prompts, and with no device: the engine detects CUDA itself.
    assert constructor_calls == [
        {
            "pipeline": "qwen-zimage",
            "controlnet_conditioning_scale": 1.0,
            "cpu_offload": True,
            "progress_callback": constructor_calls[0]["progress_callback"],
        }
    ]
    assert len(removal_calls) == 2
    for call in removal_calls:
        assert {
            key: value
            for key, value in call.items()
            if key not in {"image_path", "output_path"}
        } == {
            "strength": None,
            "seed": 0,
            "humanize": 0.0,
            "unsharp": 0.0,
            "max_resolution": 0,
            # None, not False: the library picks the profile's answer. Sending False
            # here would pin qwen-zimage's default and silently override sdxl-zimage's.
            "adaptive_polish": None,
            "tile": True,
            "tile_size": 768,
            "tile_overlap": 96,
        }


def test_visible_forced_mark_uses_backend_api(monkeypatch: Any) -> None:
    from remove_ai_watermarks import watermark_registry

    _stub_tensor_boundary(monkeypatch)
    calls: list[tuple[str, bool]] = []

    class StubMark:
        def remove(
            self,
            image: np.ndarray[Any, Any],
            *,
            backend: str,
            force: bool,
        ) -> tuple[np.ndarray[Any, Any], tuple[int, int, int, int]]:
            calls.append((backend, force))
            return image, (0, 0, 1, 1)

    monkeypatch.setattr(watermark_registry, "get_mark", lambda key: StubMark())

    output, info = nodes.RAIWRemoveVisibleWatermark().remove(
        object(),
        "yuanbao",
        backend="migan",
    )

    assert output == "tensor"
    assert info == "removed yuanbao (forced)"
    assert calls == [("migan", True)]


def test_library_contract_contains_every_node_parameter() -> None:
    from remove_ai_watermarks import region_eraser, watermark_registry
    from remove_ai_watermarks.invisible_engine import InvisibleEngine

    contracts = [
        (
            watermark_registry.remove_auto_marks,
            {"image", "sensitivity", "backend"},
        ),
        (
            watermark_registry.KnownMark.remove,
            {"self", "image", "backend", "force"},
        ),
        (
            region_eraser.erase,
            {"image_bgr", "mask", "backend", "dilate", "cv2_method", "cv2_radius"},
        ),
        (
            InvisibleEngine.__init__,
            {
                "self",
                "pipeline",
                "progress_callback",
                "controlnet_conditioning_scale",
                "cpu_offload",
            },
        ),
        (
            InvisibleEngine.remove_watermark,
            {
                "self",
                "image_path",
                "output_path",
                "strength",
                "seed",
                "humanize",
                "max_resolution",
                "unsharp",
                "adaptive_polish",
                "tile",
                "tile_size",
                "tile_overlap",
            },
        ),
    ]

    for target, required in contracts:
        assert required <= set(inspect.signature(target).parameters)


def test_the_node_never_passes_a_parameter_the_library_dropped() -> None:
    """A subset check cannot catch a parameter the node sends and the library removed.

    ``num_inference_steps``, ``guidance_scale``, ``min_resolution`` and ``upscaler``
    were all still being passed here after the library deleted them, and the contract
    above stayed green because it only asserts the library HAS what the node needs --
    never that the node sends nothing the library refuses.
    """
    from remove_ai_watermarks.invisible_engine import InvisibleEngine

    accepted = set(inspect.signature(InvisibleEngine.remove_watermark).parameters)
    source = (Path(__file__).parents[1] / "nodes.py").read_text()
    call = source[source.index("result_path = engine.remove_watermark(") :]
    call = call[: call.index("\n                )")]
    sent = set(re.findall(r"^\s+(\w+)=", call, re.MULTILINE))

    assert sent, "could not parse the remove_watermark call site"
    assert sent <= accepted, (
        f"node sends parameters the library does not accept: {sorted(sent - accepted)}"
    )


def test_the_pipeline_widget_offers_exactly_the_library_profiles() -> None:
    """The widget list and its offline fallback must both track the library.

    The node shipped `controlnet`/`sdxl` with `controlnet` as the DEFAULT long after
    the library deleted those profiles, so every default-configured run raised
    "Unsupported pipeline" -- against the node's own pinned library floor.
    """
    from remove_ai_watermarks._internal.watermark_profiles import (
        DEFAULT_PROFILE,
        PROFILE_CHOICES,
    )

    widget = nodes.RAIWRemoveInvisibleWatermark.INPUT_TYPES()["required"]["pipeline"]
    assert tuple(widget[0]) == tuple(PROFILE_CHOICES)
    assert widget[1]["default"] == DEFAULT_PROFILE
    assert nodes._FALLBACK_PROFILE_CHOICES == tuple(PROFILE_CHOICES)
    assert nodes.DEFAULT_PROFILE == DEFAULT_PROFILE


def test_the_polish_widget_maps_to_the_library_tri_state() -> None:
    assert nodes._resolve_polish_widget("profile default") is None
    assert nodes._resolve_polish_widget("on") is True
    assert nodes._resolve_polish_widget("off") is False
    # A graph saved before the widget became three-way carries a raw bool.
    assert nodes._resolve_polish_widget(True) is True
    assert nodes._resolve_polish_widget(False) is False


def test_clean_audio_tensor_node_roundtrip_and_vendor_routing(monkeypatch: Any) -> None:
    import torch
    from remove_ai_watermarks import audio as audio_mod

    t = torch.linspace(0.0, 0.25, 11025, dtype=torch.float32)
    waveform = (0.2 * torch.sin(2.0 * 3.14159265 * 440.0 * t)).unsqueeze(0).unsqueeze(0)
    comfy_audio = {"waveform": waveform, "sample_rate": 44100}

    seen_kwargs: list[dict[str, Any]] = []

    def fake_remove_audio(source: Path, output: Path, **kwargs: Any) -> Any:
        import shutil

        seen_kwargs.append(kwargs)
        shutil.copy2(source, output)
        return SimpleNamespace(
            skipped=False,
            output=output,
            method="dac",
            verified_removed=None,
            quality_passed=True,
        )

    monkeypatch.setattr(audio_mod, "remove_audio_invisible", fake_remove_audio)
    out_audio, info = nodes.RAIWCleanAudio().clean(
        comfy_audio, method="auto", scheme="auto", vendor="suno"
    )
    assert out_audio["sample_rate"] == 44100
    assert tuple(out_audio["waveform"].shape) == (1, 1, 11025)
    assert "cleaned via dac" in info
    assert seen_kwargs


def test_clean_video_tensor_node_roundtrip_with_audio(monkeypatch: Any) -> None:
    import torch
    from remove_ai_watermarks import video as video_mod

    frames = torch.full((6, 64, 96, 3), 0.25, dtype=torch.float32)
    t = torch.linspace(0.0, 0.5, 22050, dtype=torch.float32)
    comfy_audio = {
        "waveform": (0.15 * torch.sin(2.0 * 3.14159265 * 440.0 * t))
        .unsqueeze(0)
        .unsqueeze(0),
        "sample_rate": 44100,
    }

    real_video_all_params = set(
        inspect.signature(video_mod.remove_video_all).parameters
    )
    seen_video_kwargs: list[dict[str, Any]] = []

    def fake_remove_video_all(source: Path, output: Path, **kwargs: Any) -> Any:
        import shutil

        seen_video_kwargs.append(kwargs)
        shutil.copy2(source, output)
        return SimpleNamespace(
            output=output,
            visible_mark="veo",
            visible_removed_frames=6,
            total_frames=6,
            invisible_removed=False,
            audio_status="skipped",
        )

    monkeypatch.setattr(video_mod, "remove_video_all", fake_remove_video_all)
    out_images, out_audio, out_fps, info = nodes.RAIWCleanVideo().clean(
        frames,
        fps=12.0,
        mark="auto",
        profile="seedance-experimental",
        audio=comfy_audio,
    )
    assert tuple(out_images.shape) == (6, 64, 96, 3)
    assert out_audio["sample_rate"] == 44100
    assert out_audio["waveform"].shape[0] == 1
    assert abs(out_fps - 12.0) < 0.5
    assert "visible_mark=veo" in info
    assert seen_video_kwargs[0]["invisible_profile"] == "seedance"
    assert set(seen_video_kwargs[0]) <= real_video_all_params


def test_clean_video_invisible_synthid_cleans_audio_by_default_while_seedance_passes_through(
    monkeypatch: Any,
) -> None:
    import shutil

    import torch
    from remove_ai_watermarks import audio as audio_mod
    from remove_ai_watermarks import video as video_mod

    frames = torch.full((4, 64, 96, 3), 0.25, dtype=torch.float32)
    t = torch.linspace(0.0, 0.25, 11025, dtype=torch.float32)
    comfy_audio = {
        "waveform": (0.15 * torch.sin(2.0 * 3.14159265 * 440.0 * t))
        .unsqueeze(0)
        .unsqueeze(0),
        "sample_rate": 44100,
    }
    audio_calls: list[dict[str, Any]] = []

    def fake_remove_video_all(source: Path, output: Path, **kwargs: Any) -> Any:
        shutil.copy2(source, output)
        mark_arg = kwargs.get("mark")
        return SimpleNamespace(
            output=output,
            visible_mark=None if mark_arg == "auto" else mark_arg,
            visible_removed_frames=0,
            total_frames=4,
            invisible_removed=bool(kwargs.get("include_invisible")),
        )

    def fake_remove_audio(
        source: Path, output: Path, *, vendor: str = "auto", **kwargs: Any
    ) -> Any:
        audio_calls.append({"vendor": vendor, **kwargs})
        shutil.copy2(source, output)
        return SimpleNamespace(
            skipped=False,
            output=output,
            method="dac",
            verified_removed=None,
            quality_passed=True,
        )

    monkeypatch.setattr(video_mod, "remove_video_all", fake_remove_video_all)
    monkeypatch.setattr(audio_mod, "remove_audio_invisible", fake_remove_audio)

    _, _, _, synthid_info = nodes.RAIWCleanVideo().clean(
        frames,
        fps=12.0,
        mark="auto",
        invisible=True,
        profile="synthid",
        audio=comfy_audio,
    )
    assert len(audio_calls) == 1
    assert audio_calls[0].get("vendor") == "google"
    assert "cleaned via dac" in synthid_info

    _, _, _, optout_info = nodes.RAIWCleanVideo().clean(
        frames,
        fps=12.0,
        mark="auto",
        invisible=True,
        profile="synthid",
        audio=comfy_audio,
        audio_invisible="off",
    )
    assert len(audio_calls) == 1
    assert "audio=passthrough" in optout_info

    _, _, _, seedance_info = nodes.RAIWCleanVideo().clean(
        frames,
        fps=12.0,
        mark="auto",
        invisible=True,
        profile="seedance",
        audio=comfy_audio,
    )
    assert len(audio_calls) == 1
    assert "audio=passthrough" in seedance_info

    _, _, _, auto_seedance_info = nodes.RAIWCleanVideo().clean(
        frames,
        fps=12.0,
        mark="seedance",
        invisible=True,
        profile="auto",
        audio=comfy_audio,
    )
    assert len(audio_calls) == 1
    assert "audio=passthrough" in auto_seedance_info


def test_audio_and_video_choices_and_extensions_match_v073_library() -> None:
    from remove_ai_watermarks._internal.constants import (
        AUDIO_EXTENSIONS,
        AUDIO_METHODS,
        AUDIO_SCHEMES,
        AUDIO_VENDORS,
        AUDIO_VOCODER_DEVICES,
        VIDEO_EXTENSIONS,
        VIDEO_INVISIBLE_PROFILES,
    )

    retired = {"silentcipher16", "bigvgan", "mimi", "focalcodec"}
    audio_inputs = nodes.RAIWCleanAudio.INPUT_TYPES()
    video_inputs = nodes.RAIWCleanVideo.INPUT_TYPES()

    schemes = audio_inputs["required"]["scheme"][0]
    methods = audio_inputs["required"]["method"][0]
    devices = audio_inputs["optional"]["vocoder_device"][0]
    profiles = video_inputs["optional"]["profile"][0]
    video_audio_methods = video_inputs["optional"]["audio_method"][0]

    assert not (set(schemes) & retired)
    assert not (set(methods) & retired)
    assert not (set(video_audio_methods) & retired)
    assert not (set(nodes._FALLBACK_AUDIO_SCHEMES) & retired)
    assert not (set(nodes._FALLBACK_AUDIO_METHODS) & retired)

    assert set(schemes) == set(AUDIO_SCHEMES)
    assert tuple(nodes._FALLBACK_AUDIO_SCHEMES) == tuple(schemes)
    assert tuple(methods) == tuple(AUDIO_METHODS)
    assert tuple(nodes._FALLBACK_AUDIO_METHODS) == tuple(AUDIO_METHODS)
    assert tuple(devices) == tuple(AUDIO_VOCODER_DEVICES)
    assert tuple(nodes._FALLBACK_AUDIO_VENDORS) == tuple(AUDIO_VENDORS)

    from remove_ai_watermarks.video_visible import VIDEO_VISIBLE_MARKS

    assert tuple(nodes._FALLBACK_VIDEO_MARKS) == tuple(VIDEO_VISIBLE_MARKS)

    assert profiles == [
        "auto",
        "synthid",
        "seedance",
        "wan21-synthid",
        "wan21-seedance",
    ]
    assert set(profiles) == {
        nodes._normalize_video_profile(p) for p in VIDEO_INVISIBLE_PROFILES
    }
    assert set(nodes._legacy_video_profile_map().values()) <= set(profiles)
    assert tuple(nodes._FALLBACK_VIDEO_PROFILES) == tuple(profiles)
    assert nodes.RAIWCleanVideo.VALIDATE_INPUTS(profile="seedance") is True
    assert nodes.RAIWCleanVideo.VALIDATE_INPUTS(profile="seedance-experimental") is True
    assert isinstance(
        nodes.RAIWCleanVideo.VALIDATE_INPUTS(profile="unknown-profile"), str
    )

    expected_video_exts = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".flv"}
    expected_audio_exts = {
        ".wav",
        ".flac",
        ".mp3",
        ".m4a",
        ".ogg",
        ".oga",
        ".opus",
        ".aac",
        ".mka",
    }
    assert nodes._video_extensions() == expected_video_exts == set(VIDEO_EXTENSIONS)
    assert nodes._audio_extensions() == expected_audio_exts == set(AUDIO_EXTENSIONS)
    assert set(nodes._FALLBACK_VIDEO_EXTENSIONS) == expected_video_exts
    assert set(nodes._FALLBACK_AUDIO_EXTENSIONS) == expected_audio_exts


def test_file_nodes_accept_all_video_and_audio_extensions(
    monkeypatch: Any, tmp_path: Path
) -> None:
    from remove_ai_watermarks import audio as audio_mod
    from remove_ai_watermarks import metadata as metadata_mod
    from remove_ai_watermarks import video as video_mod

    monkeypatch.setattr(
        video_mod,
        "identify_video",
        lambda src, **_kw: SimpleNamespace(
            is_ai_generated=True,
            platform="Google Veo",
            confidence="high",
            source=src,
            visible_mark="veo",
        ),
    )
    monkeypatch.setattr(
        audio_mod,
        "identify_audio",
        lambda src, **_kw: SimpleNamespace(
            source=src,
            metadata_markers={
                "c2pa_manifest": "Google LLC",
                "issuer": "Google LLC",
                "digital_source_type": "trainedAlgorithmicMedia",
            },
            watermark_status="detected",
        ),
    )
    monkeypatch.setattr(
        video_mod, "_video_markers_claim_ai", lambda markers: bool(markers)
    )
    monkeypatch.setattr(
        video_mod, "_platform_from_video_metadata", lambda _markers: "Google"
    )

    def _strip_stub(
        src: Path, dst: Path, *, keep_standard: bool
    ) -> tuple[Path, dict[str, str]]:
        del src, keep_standard
        dst.write_bytes(b"clean")
        return dst, {}

    def _video_all_stub(src: Path, dst: Path, **_kw: Any) -> Any:
        del src
        dst.write_bytes(b"clean")
        return SimpleNamespace(
            output=dst,
            visible_mark="veo",
            invisible_removed=False,
            remaining_metadata={},
        )

    def _audio_all_stub(src: Path, dst: Path, **_kw: Any) -> Any:
        del src
        dst.write_bytes(b"clean")
        return SimpleNamespace(
            output=dst,
            invisible_applied=True,
            invisible_result=SimpleNamespace(method="dac"),
            remaining_metadata={},
        )

    monkeypatch.setattr(metadata_mod, "strip_and_verify", _strip_stub)
    monkeypatch.setattr(video_mod, "remove_video_all", _video_all_stub)
    monkeypatch.setattr(audio_mod, "remove_audio_all", _audio_all_stub)
    monkeypatch.setattr(
        nodes,
        "_path_to_tensor",
        lambda path: f"tensor:{path.suffix.lower()}",
    )

    identify_node = nodes.RAIWIdentifyProvenance()
    strip_node = nodes.RAIWStripMetadata()
    all_node = nodes.RAIWRemoveAllWatermarks()

    cases = (
        (nodes._FALLBACK_VIDEO_EXTENSIONS, "clip", "Google Veo", "visible: veo"),
        (nodes._FALLBACK_AUDIO_EXTENSIONS, "track", "Google", "invisible: dac"),
    )
    for extensions, stem, expected_platform, expected_info in cases:
        for ext in extensions:
            src = tmp_path / f"{stem}{ext}"
            src.write_bytes(b"media")
            _, verdict, platform, conf = identify_node.identify(str(src))
            assert (verdict, platform, conf) == (
                "AI-generated",
                expected_platform,
                "high",
            )
            tensor_tok, out_path, _ = strip_node.strip(str(src))
            assert tensor_tok == f"tensor:{ext}"
            assert Path(out_path).suffix.lower() == ext
            all_out = tmp_path / f"all_{stem}{ext}"
            tensor_tok2, out_path2, info2 = all_node.remove(
                str(src), output_path=str(all_out)
            )
            assert tensor_tok2 == f"tensor:{ext}"
            assert Path(out_path2).suffix.lower() == ext
            assert expected_info in info2


def test_classify_image_source_node_converts_tensor_and_returns_fields(
    monkeypatch: Any,
) -> None:
    import json

    import remove_ai_watermarks.source_classify as sc_mod
    import torch

    seen: dict[str, Any] = {}

    def _stub_classify(img: Any, *, return_heatmap: bool = False) -> Any:
        seen["size"] = img.size
        seen["mode"] = img.mode
        seen["return_heatmap"] = return_heatmap
        return SimpleNamespace(
            synthetic_detected=True,
            synthetic_probability=0.94,
            label="google_gemini",
            version_subfamily="gemini_nano_banana",
            to_dict=lambda: {
                "synthetic_detected": True,
                "synthetic_probability": 0.94,
                "label": "google_gemini",
                "version_subfamily": "gemini_nano_banana",
                "watermark_truth": "unknown",
            },
        )

    monkeypatch.setattr(sc_mod, "classify_source", _stub_classify)
    assert "RAIWClassifyImageSource" in nodes.NODE_CLASS_MAPPINGS
    assert "RAIWClassifyImageSource" in nodes.NODE_DISPLAY_NAME_MAPPINGS

    tensor = torch.full((1, 16, 20, 3), 0.5, dtype=torch.float32)
    report_json, detected, prob, provider, version = (
        nodes.RAIWClassifyImageSource().classify(tensor, return_heatmap=True)
    )
    assert seen == {"size": (20, 16), "mode": "RGB", "return_heatmap": True}
    assert detected is True
    assert abs(prob - 0.94) < 1e-6
    assert provider == "google_gemini"
    assert version == "gemini_nano_banana"
    assert json.loads(report_json)["watermark_truth"] == "unknown"


def test_paid_api_requires_consent_key_and_single_image(monkeypatch):
    import pytest
    import torch

    node = nodes.RAIWAPIImage()
    image = torch.zeros(1, 32, 32, 3)
    monkeypatch.delenv("RAIW_API_KEY", raising=False)
    with pytest.raises(ValueError, match="upload"):
        node.clean(image, "visible", False)
    with pytest.raises(ValueError, match="RAIW_API_KEY"):
        node.clean(image, "visible", True)
    monkeypatch.setenv("RAIW_API_KEY", "dummy")
    with pytest.raises(ValueError, match="one"):
        node.clean(image.repeat(2, 1, 1, 1), "visible", True)


def test_api_polls_without_resubmitting(monkeypatch):
    import io

    import requests
    import torch
    from PIL import Image

    calls = []
    png = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(png, format="PNG")

    def request(self, method, url, **kwargs):
        calls.append((method, url))
        response = requests.Response()
        response.status_code = 202 if method == "POST" else 200
        response._content = [
            b'{"job_id":"demo","status":"processing"}',
            b'{"status":"completed"}',
            png.getvalue(),
        ][len(calls) - 1]
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setenv("RAIW_API_KEY", "dummy")
    monkeypatch.setattr("time.sleep", lambda _: None)
    (result,) = nodes.RAIWAPIImage().clean(torch.zeros(1, 32, 32, 3), "all", True)
    base = "https://raiw.cc/api/v1/jobs"
    assert calls == [("POST", base), ("GET", base + "/demo"), ("GET", base + "/demo/result")]
    assert result[0, 0, 0].tolist() == [1, 0, 0]


def test_api_payment_error_stops_after_one_request(monkeypatch):
    import pytest
    import requests
    import torch

    calls = []

    def reject(self, method, url, **kwargs):
        calls.append(method)
        response = requests.Response()
        response.status_code = 402
        return response

    monkeypatch.setattr(requests.Session, "request", reject)
    monkeypatch.setenv("RAIW_API_KEY", "dummy")
    with pytest.raises(RuntimeError, match="402"):
        nodes.RAIWAPIImage().clean(torch.zeros(1, 8, 8, 3), "visible", True)
    assert calls == ["POST"]
