"""ComfyUI nodes wrapping the remove-ai-watermarks library.

ComfyUI passes images as torch tensors shaped ``(B, H, W, C)``, float32 in
``[0, 1]``, RGB. The remove-ai-watermarks library works on per-image BGR uint8
numpy arrays (OpenCV convention), so each node converts at the boundary and
processes the batch frame by frame.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

import numpy as np

if TYPE_CHECKING:
    import torch

log = logging.getLogger(__name__)

CATEGORY = "remove-ai-watermarks"

# The library's profiles. Duplicated as a literal rather than imported
# at module scope on purpose: INPUT_TYPES runs when ComfyUI loads the node pack, and a
# hard library import there would take the visible-mark nodes down with it whenever the
# diffusion dependencies are absent. _profile_choices() prefers the library's own list
# when it can be read cheaply, and tests/test_nodes.py asserts this fallback still
# matches it -- so a future profile change surfaces here rather than in a user's queue.
_FALLBACK_PROFILE_CHOICES = (
    "qwen-zimage",
    "qwen21-zimage",
    "sdxl-zimage",
    "chroma-zimage",
    "auto",
)
DEFAULT_PROFILE = "qwen-zimage"

# The library resolves an unset adaptive polish per profile (off for qwen-zimage, whose
# output already matches the input's detail level; on for sdxl-zimage). A ComfyUI
# BOOLEAN cannot express "unset", so this is a three-way widget instead of a checkbox
# that would silently override the profile.
_POLISH_PROFILE_DEFAULT = "profile default"
_POLISH_CHOICES = [_POLISH_PROFILE_DEFAULT, "on", "off"]


def _profile_choices() -> tuple[str, ...]:
    """Pipeline names for the widget, from the library when it is importable."""
    try:
        from remove_ai_watermarks._internal.watermark_profiles import PROFILE_CHOICES
    except Exception:  # noqa: BLE001 - optional dependency failures must not hide other nodes
        return _FALLBACK_PROFILE_CHOICES
    return tuple(PROFILE_CHOICES)


def _resolve_polish_widget(value: str | bool) -> bool | None:
    """Map the widget to the library's tri-state ``adaptive_polish``.

    Saved workflows from before this widget existed carry a raw bool, so accept one
    and treat it as an explicit choice rather than raising on an old graph.
    """
    if isinstance(value, bool):
        return value
    if value == _POLISH_PROFILE_DEFAULT:
        return None
    return value == "on"


# --- tensor <-> numpy boundary helpers -------------------------------------


def _tensor_to_bgr_list(image: torch.Tensor) -> list[np.ndarray[Any, Any]]:
    """ComfyUI IMAGE (B, H, W, C) float RGB [0, 1] -> list of BGR uint8 frames."""
    arr = image.detach().cpu().numpy()
    frames: list[np.ndarray[Any, Any]] = []
    for i in range(arr.shape[0]):
        rgb = np.clip(arr[i] * 255.0, 0, 255).astype(np.uint8)
        if rgb.ndim == 2:  # grayscale safety
            rgb = np.stack([rgb] * 3, axis=-1)
        rgb = rgb[..., :3]  # drop alpha if present
        frames.append(rgb[..., ::-1].copy())  # RGB -> BGR
    return frames


def _bgr_list_to_tensor(frames: list[np.ndarray[Any, Any]]) -> torch.Tensor:
    """List of BGR uint8 frames -> ComfyUI IMAGE (B, H, W, C) float RGB [0, 1]."""
    import torch

    tensors = []
    for bgr in frames:
        rgb = bgr[..., :3][..., ::-1].copy()  # BGR -> RGB
        tensors.append(torch.from_numpy(rgb.astype(np.float32) / 255.0))
    return torch.stack(tensors, dim=0)


def _mask_to_uint8_list(mask: torch.Tensor, count: int) -> list[np.ndarray[Any, Any]]:
    """ComfyUI MASK (B, H, W) or (H, W) float [0, 1] -> list of uint8 masks (255 = erase).

    A single mask is broadcast across the whole image batch.
    """
    arr = mask.detach().cpu().numpy()
    if arr.ndim == 2:
        arr = arr[None, ...]
    out: list[np.ndarray[Any, Any]] = []
    for i in range(count):
        m = arr[i] if i < arr.shape[0] else arr[-1]
        out.append((m > 0.5).astype(np.uint8) * 255)
    return out


def _source_path(value: str) -> Path:
    """Resolve and validate a user-selected source file."""
    path = Path(value).expanduser()
    if not value.strip() or not path.is_file():
        raise ValueError(f"Source file does not exist: {value or '<empty>'}")
    return path


def _output_path(source: Path, value: str) -> Path:
    """Resolve an optional output path without overwriting the source by default."""
    if value.strip():
        output = Path(value).expanduser()
    else:
        output = source.with_name(f"{source.stem}_clean{source.suffix}")
    if output.resolve() == source.resolve():
        raise ValueError("Output path must differ from the source path")
    return output


def _path_to_tensor(path: Path) -> Any:
    """Read a file result back into a single-frame ComfyUI IMAGE preview tensor."""
    suffix = path.suffix.lower()
    if suffix in _audio_extensions():
        import torch

        return torch.zeros((1, 1, 1, 3), dtype=torch.float32)
    if suffix in _video_extensions():
        from remove_ai_watermarks.video_decode import open_video_capture

        cap = open_video_capture(path)
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok or frame is None:
            raise ValueError(f"Could not read output video frames: {path}")
        return _bgr_list_to_tensor([frame])

    from remove_ai_watermarks import image_io

    bgr = image_io.imread(path)
    if bgr is None:
        raise ValueError(f"Could not read output image: {path}")
    return _bgr_list_to_tensor([bgr])


# --- nodes -----------------------------------------------------------------


class RAIWRemoveVisibleWatermark:
    """Remove a registered visible AI-provenance mark."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        from remove_ai_watermarks import watermark_registry

        marks = ["auto", *watermark_registry.mark_keys()]
        backends = list(get_args(watermark_registry.Backend))
        sensitivities = list(get_args(watermark_registry.Sensitivity))
        return {
            "required": {
                "image": ("IMAGE",),
                "mark": (marks, {"default": "auto"}),
            },
            "optional": {
                # Retained so existing workflows keep their widget layout. Since
                # library 0.16 every visible mark uses localize -> fill, so this
                # legacy switch no longer changes the removal path.
                "inpaint": ("BOOLEAN", {"default": True}),
                "backend": (backends, {"default": "auto"}),
                "sensitivity": (sensitivities, {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "remove"
    CATEGORY = CATEGORY

    def remove(
        self,
        image: torch.Tensor,
        mark: str,
        inpaint: bool = True,
        backend: str = "auto",
        sensitivity: str = "auto",
    ) -> tuple[Any, str]:
        from remove_ai_watermarks import watermark_registry

        del inpaint
        frames = _tensor_to_bgr_list(image)
        out: list[np.ndarray[Any, Any]] = []
        infos: list[str] = []
        for bgr in frames:
            if mark == "auto":
                result, labels = watermark_registry.remove_auto_marks(
                    bgr,
                    backend=backend,
                    sensitivity=sensitivity,
                )
                infos.append(
                    ", ".join(labels) if labels else "no visible mark detected"
                )
            else:
                # An explicit mark bypasses the detector, so `sensitivity` -- which only
                # decides how hard a BORDERLINE detection is trusted -- has nothing left
                # to decide. Say so instead of accepting the widget and dropping it: a
                # user who set `strict` here got no effect and no warning.
                known = watermark_registry.get_mark(mark)
                result, _ = known.remove(bgr, backend=backend, force=True)
                note = f"removed {mark} (forced)"
                if sensitivity != "auto":
                    note += f"; sensitivity={sensitivity} ignored (detection is skipped for an explicit mark)"
                infos.append(note)
            out.append(result)
        return (_bgr_list_to_tensor(out), " | ".join(infos))


class RAIWDetectVisibleWatermark:
    """Detect known visible AI watermarks and report per-mark confidence."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {"image": ("IMAGE",)}}

    RETURN_TYPES = ("STRING", "BOOLEAN", "FLOAT", "STRING")
    RETURN_NAMES = ("report", "detected", "confidence", "mark")
    FUNCTION = "detect"
    CATEGORY = CATEGORY

    def detect(self, image: torch.Tensor) -> tuple[str, bool, float, str]:
        from remove_ai_watermarks import watermark_registry

        frames = _tensor_to_bgr_list(image)
        detections_by_frame = [watermark_registry.detect_marks(bgr) for bgr in frames]
        lines: list[str] = []
        for index, detections in enumerate(detections_by_frame):
            prefix = f"frame {index}: " if len(frames) > 1 else ""
            lines.extend(
                f"{prefix}{d.label}: {'YES' if d.detected else 'no'} ({d.confidence:.2f})"
                for d in detections
            )
        fired = [
            d for detections in detections_by_frame for d in detections if d.detected
        ]
        best = max(fired, key=lambda d: d.confidence) if fired else None
        any_detected = bool(fired)
        confidence = best.confidence if best else 0.0
        mark_key = best.key if best else ""
        return ("\n".join(lines), any_detected, confidence, mark_key)


class RAIWEraseRegion:
    """Erase an arbitrary region through a cv2, MI-GAN, or LaMa fill."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        from remove_ai_watermarks import region_eraser

        backends = list(get_args(region_eraser.Backend))
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
            },
            "optional": {
                "backend": (backends, {"default": "cv2"}),
                "dilate": ("INT", {"default": 3, "min": 0, "max": 64}),
                "cv2_method": (["telea", "ns"], {"default": "telea"}),
                "cv2_radius": ("INT", {"default": 6, "min": 1, "max": 64}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "erase"
    CATEGORY = CATEGORY

    def erase(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        backend: str = "cv2",
        dilate: int = 3,
        cv2_method: str = "telea",
        cv2_radius: int = 6,
    ) -> tuple[Any]:
        from remove_ai_watermarks.region_eraser import erase as erase_region

        frames = _tensor_to_bgr_list(image)
        masks = _mask_to_uint8_list(mask, len(frames))
        out = [
            erase_region(
                bgr,
                mask=m,
                backend=backend,
                dilate=dilate,
                cv2_method=cv2_method,  # type: ignore[arg-type]
                cv2_radius=cv2_radius,
            )
            for bgr, m in zip(frames, masks)
        ]
        return (_bgr_list_to_tensor(out),)


class RAIWRemoveInvisibleWatermark:
    """Remove invisible AI watermarks (SynthID) via diffusion regeneration.

    Install the optional qwen-zimage dependencies on a CUDA host.

    ComfyUI tensors carry no file metadata, so the vendor-adaptive strength
    default falls back to the unknown-vendor value. Set ``strength`` > 0 to
    override it explicitly.
    """

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "pipeline": (list(_profile_choices()), {"default": DEFAULT_PROFILE}),
                "strength": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
            },
            "optional": {
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "controlnet_scale": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "humanize": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1},
                ),
                "unsharp": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 3.0, "step": 0.1},
                ),
                "max_resolution": ("INT", {"default": 0, "min": 0, "max": 8192}),
                "adaptive_polish": (
                    _POLISH_CHOICES,
                    {"default": _POLISH_PROFILE_DEFAULT},
                ),
                "cpu_offload": ("BOOLEAN", {"default": False}),
                "tile": ("BOOLEAN", {"default": False}),
                "tile_size": (
                    "INT",
                    {"default": 1024, "min": 256, "max": 4096, "step": 16},
                ),
                "tile_overlap": (
                    "INT",
                    {"default": 128, "min": 0, "max": 1024, "step": 16},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "remove"
    CATEGORY = CATEGORY

    def __init__(self) -> None:
        self._engine: Any = None
        self._engine_config: tuple[str, float, bool] | None = None

    def remove(
        self,
        image: torch.Tensor,
        pipeline: str = DEFAULT_PROFILE,
        strength: float = 0.0,
        seed: int = 0,
        controlnet_scale: float = 1.0,
        humanize: float = 0.0,
        unsharp: float = 0.0,
        max_resolution: int = 0,
        adaptive_polish: str | bool = _POLISH_PROFILE_DEFAULT,
        cpu_offload: bool = False,
        tile: bool = False,
        tile_size: int = 1024,
        tile_overlap: int = 128,
    ) -> tuple[Any]:
        try:
            from remove_ai_watermarks.invisible_engine import (
                InvisibleEngine,
                is_available,
            )
        except Exception as exc:  # diffusers/torch not installed
            raise RuntimeError(
                "The invisible-watermark node needs its diffusion dependencies. "
                "Run: pip install 'remove-ai-watermarks[qwen-zimage]'"
            ) from exc
        if not is_available():
            raise RuntimeError(
                "Diffusion dependencies are unavailable. Run: "
                "pip install 'remove-ai-watermarks[qwen-zimage]'"
            )

        # No device widget: both profiles are CUDA-only, so the only value a user
        # could usefully pick is the one detection already returns.
        engine_config = (pipeline, controlnet_scale, cpu_offload)
        if self._engine_config != engine_config:
            self._engine = InvisibleEngine(
                pipeline=pipeline,
                controlnet_conditioning_scale=controlnet_scale,
                cpu_offload=cpu_offload,
                progress_callback=lambda msg: log.info("invisible: %s", msg),
            )
            self._engine_config = engine_config
        engine = self._engine

        profile_adaptive_polish = _resolve_polish_widget(adaptive_polish)

        frames = _tensor_to_bgr_list(image)
        out: list[np.ndarray[Any, Any]] = []
        with tempfile.TemporaryDirectory(prefix="raiw_comfy_") as tmp:
            tmp_dir = Path(tmp)
            for idx, bgr in enumerate(frames):
                from remove_ai_watermarks import image_io

                src = tmp_dir / f"in_{idx}.png"
                dst = tmp_dir / f"out_{idx}.png"
                image_io.imwrite(str(src), bgr)
                result_path = engine.remove_watermark(
                    image_path=src,
                    output_path=dst,
                    strength=strength if strength > 0 else None,
                    seed=seed,
                    humanize=humanize,
                    unsharp=unsharp,
                    max_resolution=max_resolution,
                    adaptive_polish=profile_adaptive_polish,
                    tile=tile,
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                )
                cleaned = image_io.imread(str(result_path))
                out.append(cleaned)
        return (_bgr_list_to_tensor(out),)


class RAIWIdentifyProvenance:
    """Return the library's versioned provenance report for an original file."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {"source_path": ("STRING", {"default": ""})},
            "optional": {
                "check_visible": ("BOOLEAN", {"default": True}),
                "check_invisible": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("report_json", "verdict", "platform", "confidence")
    FUNCTION = "identify"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def identify(
        self,
        source_path: str,
        check_visible: bool = True,
        check_invisible: bool = True,
    ) -> tuple[str, str, str, str]:
        from dataclasses import asdict, is_dataclass

        source = _source_path(source_path)
        suffix = source.suffix.lower()
        verdict_labels = {True: "AI-generated", False: "not AI", None: "unknown"}

        if suffix in _video_extensions():
            from remove_ai_watermarks.video import identify_video

            vid_report = identify_video(
                source,
                check_visible=check_visible,
                check_audio=check_invisible,
            )
            payload = (
                asdict(vid_report)
                if is_dataclass(vid_report) and not isinstance(vid_report, type)
                else dict(vars(vid_report))
            )
            is_ai, platform, confidence = (
                vid_report.is_ai_generated,
                vid_report.platform,
                vid_report.confidence,
            )
        elif suffix in _audio_extensions():
            from remove_ai_watermarks.audio import identify_audio
            from remove_ai_watermarks.video import (
                _platform_from_video_metadata,
                _video_markers_claim_ai,
            )

            aud_report = identify_audio(
                source,
                check_invisible=check_invisible,
                scheme="auto",
            )
            payload = (
                asdict(aud_report)
                if is_dataclass(aud_report) and not isinstance(aud_report, type)
                else dict(vars(aud_report))
            )
            claims_ai = _video_markers_claim_ai(aud_report.metadata_markers)
            has_signal = claims_ai or aud_report.watermark_status == "detected"
            is_ai = True if has_signal else None
            platform = (
                _platform_from_video_metadata(aud_report.metadata_markers)
                if claims_ai
                else None
            )
            confidence = "high" if has_signal else "unknown"
        else:
            from remove_ai_watermarks.identify import identify

            report = identify(
                source,
                check_visible=check_visible,
                check_invisible=check_invisible,
            )
            payload = report.to_dict()
            is_ai, platform, confidence = (
                report.is_ai_generated,
                report.platform,
                report.confidence,
            )

        return (
            json.dumps(payload, default=str, ensure_ascii=False, indent=2),
            verdict_labels[is_ai],
            platform or "",
            confidence,
        )


class RAIWStripMetadata:
    """Losslessly strip AI provenance metadata from an original file."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {"source_path": ("STRING", {"default": ""})},
            "optional": {
                "output_path": ("STRING", {"default": ""}),
                "keep_standard": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "output_path", "info")
    FUNCTION = "strip"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def strip(
        self,
        source_path: str,
        output_path: str = "",
        keep_standard: bool = True,
    ) -> tuple[Any, str, str]:
        from remove_ai_watermarks.metadata import strip_and_verify

        source = _source_path(source_path)
        output = _output_path(source, output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        cleaned, remaining = strip_and_verify(
            source, output, keep_standard=keep_standard
        )
        if remaining:
            fields = ", ".join(sorted(remaining))
            raise RuntimeError(f"AI metadata survived stripping: {fields}")
        return (
            _path_to_tensor(cleaned),
            str(cleaned),
            "AI metadata stripped and verified",
        )


class RAIWRemoveAllWatermarks:
    """Run visible, invisible, and metadata removal against an original file."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        from remove_ai_watermarks import watermark_registry

        return {
            "required": {
                "source_path": ("STRING", {"default": ""}),
                "pipeline": (list(_profile_choices()), {"default": DEFAULT_PROFILE}),
            },
            "optional": {
                "output_path": ("STRING", {"default": ""}),
                "force_invisible": ("BOOLEAN", {"default": False}),
                "backend": (
                    list(get_args(watermark_registry.Backend)),
                    {"default": "auto"},
                ),
                "sensitivity": (
                    list(get_args(watermark_registry.Sensitivity)),
                    {"default": "auto"},
                ),
                "strength": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "controlnet_scale": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "humanize": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1},
                ),
                "unsharp": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 3.0, "step": 0.1},
                ),
                "max_resolution": ("INT", {"default": 0, "min": 0, "max": 8192}),
                "adaptive_polish": (
                    _POLISH_CHOICES,
                    {"default": _POLISH_PROFILE_DEFAULT},
                ),
                "cpu_offload": ("BOOLEAN", {"default": False}),
                "tile": ("BOOLEAN", {"default": False}),
                "tile_size": (
                    "INT",
                    {"default": 1024, "min": 256, "max": 4096, "step": 16},
                ),
                "tile_overlap": (
                    "INT",
                    {"default": 128, "min": 0, "max": 1024, "step": 16},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "output_path", "info")
    FUNCTION = "remove"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def remove(
        self,
        source_path: str,
        pipeline: str = DEFAULT_PROFILE,
        output_path: str = "",
        force_invisible: bool = False,
        backend: str = "auto",
        sensitivity: str = "auto",
        strength: float = 0.0,
        seed: int = 0,
        controlnet_scale: float = 1.0,
        humanize: float = 0.0,
        unsharp: float = 0.0,
        max_resolution: int = 0,
        adaptive_polish: str | bool = _POLISH_PROFILE_DEFAULT,
        cpu_offload: bool = False,
        tile: bool = False,
        tile_size: int = 1024,
        tile_overlap: int = 128,
    ) -> tuple[Any, str, str]:
        from remove_ai_watermarks import InvisibleOptions, remove_all

        source = _source_path(source_path)
        output = _output_path(source, output_path)
        # RAIWStripMetadata does this for the same `_output_path` result; without it
        # the two sibling nodes disagree on whether a not-yet-existing output
        # directory is the user's mistake or ours.
        output.parent.mkdir(parents=True, exist_ok=True)
        suffix = source.suffix.lower()
        if suffix in _video_extensions():
            from remove_ai_watermarks.video import remove_video_all

            vid_res = remove_video_all(
                source,
                output,
                backend=backend,
                include_invisible=True if force_invisible else "auto",
                seed=seed,
                include_audio_invisible=True,
                audio_force=force_invisible,
            )
            vid_info = (
                f"visible: {vid_res.visible_mark or 'none'}; "
                f"invisible: {'removed' if vid_res.invisible_removed else 'skipped'}; "
                f"metadata: {'stripped' if not vid_res.remaining_metadata else 'partial'}"
            )
            return (
                _path_to_tensor(Path(vid_res.output)),
                str(vid_res.output),
                vid_info,
            )
        if suffix in _audio_extensions():
            from remove_ai_watermarks.audio import remove_audio_all

            aud_res = remove_audio_all(
                source,
                output,
                include_invisible=True,
                force=force_invisible,
                scheme="auto",
            )
            aud_method = (
                aud_res.invisible_result.method
                if aud_res.invisible_applied and aud_res.invisible_result is not None
                else "skipped"
            )
            aud_info = (
                f"invisible: {aud_method}; "
                f"metadata: {'stripped' if not aud_res.remaining_metadata else 'partial'}"
            )
            return (
                _path_to_tensor(Path(aud_res.output)),
                str(aud_res.output),
                aud_info,
            )

        progress: list[str] = []
        options = InvisibleOptions(
            strength=strength if strength > 0 else None,
            pipeline=pipeline,
            seed=seed,
            humanize=humanize,
            unsharp=unsharp,
            adaptive_polish=_resolve_polish_widget(adaptive_polish),
            max_resolution=max_resolution,
            controlnet_conditioning_scale=controlnet_scale,
            cpu_offload=cpu_offload,
            tile=tile,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
        )
        result = remove_all(
            source,
            output,
            backend=backend,
            sensitivity=sensitivity,
            invisible=options,
            force=force_invisible,
            progress=lambda stage, detail: progress.append(
                f"{stage}: {detail or 'none'}"
            ),
        )
        info = "; ".join(progress)
        if result.invisible == "unavailable":
            info += "; warning: invisible removal unavailable"
        return (_path_to_tensor(result.output), str(result.output), info)


_FALLBACK_VIDEO_EXTENSIONS = (
    ".mp4",
    ".mov",
    ".m4v",
    ".mkv",
    ".webm",
    ".avi",
    ".flv",
)
_FALLBACK_AUDIO_EXTENSIONS = (
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".ogg",
    ".oga",
    ".opus",
    ".aac",
    ".mka",
)
_FALLBACK_AUDIO_SCHEMES = (
    "auto",
    "audioseal",
    "wavmark",
    "perth",
    "silentcipher",
    "all",
)
_FALLBACK_AUDIO_METHODS = (
    "auto",
    "spectral",
    "encodec",
    "combined",
    "dac",
    "snac",
)
_FALLBACK_AUDIO_DEVICES = (
    "auto",
    "cpu",
    "mps",
    "cuda",
)
_FALLBACK_AUDIO_VENDORS = (
    "auto",
    "google",
    "producer",
    "elevenlabs",
    "suno",
    "udio",
    "openai",
    "cartesia",
    "meta",
    "resemble",
    "microsoft",
    "mirelo",
    "inworld",
    "bytedance",
    "amazon",
    "xai",
    "alibaba",
    "minimax",
)
_FALLBACK_VIDEO_MARKS = (
    "sora",
    "veo",
    "dreamina",
    "jimeng",
    "jimeng_pill",
    "seedance",
    "doubao",
    "dola",
    "hailuo",
    "vidu",
    "wan",
    "qwen",
    "yuanbao",
    "baidu",
    "runninghub",
    "microsoft",
    "pixverse",
    "luma",
    "heygen",
    "sync_labs",
    "tiktok_ai",
    "runway",
    "higgsfield",
    "generic_ai_label",
    "kling",
)
_FALLBACK_VIDEO_PROFILES = (
    "auto",
    "synthid",
    "seedance",
    "wan21-synthid",
    "wan21-seedance",
)
_FALLBACK_LEGACY_VIDEO_PROFILES = {
    "seedance-experimental": "seedance",
    "wan21-synthid-experimental": "wan21-synthid",
    "wan21-seedance-experimental": "wan21-seedance",
}


def _video_extensions() -> frozenset[str]:
    try:
        from remove_ai_watermarks._internal.constants import VIDEO_EXTENSIONS
    except Exception:  # noqa: BLE001
        return frozenset(_FALLBACK_VIDEO_EXTENSIONS)
    return frozenset(VIDEO_EXTENSIONS)


def _audio_extensions() -> frozenset[str]:
    try:
        from remove_ai_watermarks._internal.constants import AUDIO_EXTENSIONS
    except Exception:  # noqa: BLE001
        return frozenset(_FALLBACK_AUDIO_EXTENSIONS)
    return frozenset(AUDIO_EXTENSIONS)


def _audio_scheme_choices() -> list[str]:
    try:
        from remove_ai_watermarks._internal.constants import AUDIO_SCHEMES
    except Exception:  # noqa: BLE001
        return list(_FALLBACK_AUDIO_SCHEMES)
    ordered = ["auto", *(s for s in AUDIO_SCHEMES if s != "auto")]
    return ordered


def _audio_method_choices() -> list[str]:
    try:
        from remove_ai_watermarks._internal.constants import AudioMethod
    except Exception:  # noqa: BLE001
        return list(_FALLBACK_AUDIO_METHODS)
    return list(get_args(AudioMethod))


def _audio_device_choices() -> list[str]:
    try:
        from remove_ai_watermarks._internal.constants import AUDIO_VOCODER_DEVICES
    except Exception:  # noqa: BLE001
        return list(_FALLBACK_AUDIO_DEVICES)
    return list(AUDIO_VOCODER_DEVICES)


def _audio_vendor_choices() -> list[str]:
    try:
        from remove_ai_watermarks._internal.constants import AUDIO_VENDORS
    except Exception:  # noqa: BLE001
        return list(_FALLBACK_AUDIO_VENDORS)
    return list(AUDIO_VENDORS)


def _video_mark_choices() -> list[str]:
    try:
        from remove_ai_watermarks._internal.constants import VIDEO_VISIBLE_MARKS
    except Exception:  # noqa: BLE001
        return list(_FALLBACK_VIDEO_MARKS)
    return list(VIDEO_VISIBLE_MARKS)


def _legacy_video_profile_map() -> dict[str, str]:
    try:
        from remove_ai_watermarks._internal.constants import VIDEO_PROFILE_ALIASES
    except Exception:  # noqa: BLE001
        return dict(_FALLBACK_LEGACY_VIDEO_PROFILES)
    return {
        (k if k.endswith("-experimental") else v): (
            v if k.endswith("-experimental") else k
        )
        for k, v in VIDEO_PROFILE_ALIASES.items()
    }


def _video_profile_choices() -> list[str]:
    try:
        from remove_ai_watermarks._internal.constants import VIDEO_INVISIBLE_PROFILES
    except Exception:  # noqa: BLE001
        return list(_FALLBACK_VIDEO_PROFILES)
    return list(
        dict.fromkeys(
            [
                "auto",
                *(
                    _normalize_video_profile(p)
                    for p in VIDEO_INVISIBLE_PROFILES
                    if p != "auto"
                ),
            ]
        )
    )


def _normalize_video_profile(profile: str) -> str:
    """Map legacy ``*-experimental`` profile names to clean primary names."""
    return _legacy_video_profile_map().get(profile, profile)


def _write_tensor_wav(waveform_cn: Any, sample_rate: int, dest: Path) -> None:
    """Write one (C, N) float32 tensor item to a 32-bit float WAV via audio_io.write_audio."""
    from remove_ai_watermarks._internal.audio_io import AudioStreamInfo, write_audio

    arr = np.ascontiguousarray(waveform_cn.detach().cpu().numpy(), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    channels, frames = arr.shape
    interleaved = np.ascontiguousarray(arr.T, dtype=np.float32)
    info = AudioStreamInfo(
        index=0,
        sample_rate=int(sample_rate),
        channels=int(channels),
        codec="pcm_f32le",
        start_time=None,
        duration=None,
    )
    write_audio(info, dest, [interleaved], expected_frames=int(frames), bitexact=True)


def _read_wav_to_tensor(source: Path) -> tuple[Any, int]:
    """Decode an audio file into a (C, N) float32 torch.Tensor and sample_rate."""
    import torch
    from remove_ai_watermarks._internal.audio_io import probe_audio, read_audio

    info = probe_audio(source)
    chunks = list(read_audio(source, info))
    if chunks:
        interleaved = np.concatenate(chunks, axis=0)
        cn = np.ascontiguousarray(interleaved.T, dtype=np.float32)
    else:
        cn = np.zeros((info.channels, 0), dtype=np.float32)
    return torch.from_numpy(cn), int(info.sample_rate)


class RAIWCleanAudio:
    """In-memory ComfyUI AUDIO node for invisible AI audio watermark inspection and removal."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "audio": ("AUDIO",),
                "method": (_audio_method_choices(), {"default": "auto"}),
                "scheme": (_audio_scheme_choices(), {"default": "auto"}),
            },
            "optional": {
                "vendor": (_audio_vendor_choices(), {"default": "auto"}),
                "allow_unverified": ("BOOLEAN", {"default": False}),
                "force": ("BOOLEAN", {"default": False}),
                "vocoder_device": (_audio_device_choices(), {"default": "cpu"}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "info")
    FUNCTION = "clean"
    CATEGORY = CATEGORY

    def clean(
        self,
        audio: dict[str, Any],
        method: str = "auto",
        scheme: str = "auto",
        vendor: str = "auto",
        allow_unverified: bool = False,
        force: bool = False,
        vocoder_device: str = "cpu",
    ) -> tuple[dict[str, Any], str]:
        import inspect

        import torch
        from remove_ai_watermarks.audio import remove_audio_invisible

        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(0)
        batch = int(waveform.shape[0])
        accepted = set(inspect.signature(remove_audio_invisible).parameters)
        cleaned_items: list[Any] = []
        notes: list[str] = []
        out_sr = sample_rate

        with tempfile.TemporaryDirectory(prefix="raiw-comfy-audio-") as tmp:
            tmp_dir = Path(tmp)
            for idx in range(batch):
                src_wav = tmp_dir / f"in_{idx}.wav"
                out_wav = tmp_dir / f"out_{idx}.wav"
                _write_tensor_wav(waveform[idx], sample_rate, src_wav)

                eff_method = method
                call_kwargs: dict[str, Any] = {
                    "scheme": scheme,
                    "allow_unverified": allow_unverified,
                    "force": force,
                    "vocoder_device": vocoder_device,
                }
                if "vendor" in accepted:
                    call_kwargs["vendor"] = vendor
                elif vendor not in ("", "auto"):
                    if eff_method == "auto":
                        eff_method = "spectral" if vendor in {"meta", "xai"} else "dac"
                    call_kwargs["allow_unverified"] = True
                call_kwargs["method"] = eff_method

                res = remove_audio_invisible(src_wav, out_wav, **call_kwargs)
                if res.skipped or res.output is None or not Path(res.output).is_file():
                    cleaned_items.append(waveform[idx].detach().cpu().to(torch.float32))
                    notes.append(
                        f"item {idx}: skipped (no positive local watermark signal)"
                    )
                else:
                    item_tensor, out_sr = _read_wav_to_tensor(Path(res.output))
                    cleaned_items.append(item_tensor)
                    notes.append(
                        f"item {idx}: cleaned via {res.method} (verified={res.verified_removed}, quality={res.quality_passed})"
                    )

        return (
            {"waveform": torch.stack(cleaned_items, dim=0), "sample_rate": out_sr},
            "; ".join(notes),
        )


class RAIWCleanVideo:
    """In-memory ComfyUI VIDEO frame-batch + optional AUDIO watermark cleaner."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        from remove_ai_watermarks import watermark_registry

        return {
            "required": {
                "images": ("IMAGE",),
                "fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.1},
                ),
                "mark": (["auto", *_video_mark_choices()], {"default": "auto"}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "backend": (
                    list(get_args(watermark_registry.Backend)),
                    {"default": "auto"},
                ),
                "temporal_consistency": ("BOOLEAN", {"default": True}),
                "trim_bumper": ("BOOLEAN", {"default": False}),
                "invisible": ("BOOLEAN", {"default": False}),
                "profile": (_video_profile_choices(), {"default": "auto"}),
                "audio_invisible": (
                    _POLISH_CHOICES,
                    {"default": _POLISH_PROFILE_DEFAULT},
                ),
                "audio_method": (_audio_method_choices(), {"default": "auto"}),
                "audio_vendor": (_audio_vendor_choices(), {"default": "auto"}),
                "device": (["auto", "cuda", "mps", "cpu"], {"default": "auto"}),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": False,
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "info")
    FUNCTION = "clean"
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(cls, profile: str = "auto") -> bool | str:
        allowed = set(_video_profile_choices()) | set(_legacy_video_profile_map())
        if profile not in allowed:
            return f"Invalid video profile: {profile}"
        return True

    def clean(
        self,
        images: Any,
        fps: float = 24.0,
        mark: str = "auto",
        audio: dict[str, Any] | None = None,
        backend: str = "auto",
        temporal_consistency: bool = True,
        trim_bumper: bool = False,
        invisible: bool = False,
        profile: str = "auto",
        audio_invisible: str | bool = _POLISH_PROFILE_DEFAULT,
        audio_method: str = "auto",
        audio_vendor: str = "auto",
        device: str = "auto",
        seed: int = 0,
    ) -> tuple[Any, dict[str, Any], float, str]:
        import inspect

        import cv2
        import torch
        from remove_ai_watermarks.video import remove_video_all
        from remove_ai_watermarks.video_decode import open_video_capture
        from remove_ai_watermarks.video_encoding import (
            VideoEncodeProfile,
            abort_raw_video_encoder,
            finish_raw_video_encoder,
            raw_video_command,
            start_raw_video_encoder,
            write_raw_frame_bytes,
        )

        arr = images.detach().cpu().numpy()
        if arr.ndim != 4 or arr.shape[0] == 0:
            raise ValueError(
                "images batch must be (F, H, W, C) with at least one video frame"
            )
        num_frames, height, width = (
            int(arr.shape[0]),
            int(arr.shape[1]),
            int(arr.shape[2]),
        )
        normalized_profile = _normalize_video_profile(profile)
        audio_pref = _resolve_polish_widget(audio_invisible)
        explicit_vendor = audio_vendor not in ("", "auto")

        with tempfile.TemporaryDirectory(prefix="raiw-comfy-video-") as tmp:
            tmp_dir = Path(tmp)
            src_mp4 = tmp_dir / "input.mp4"
            out_mp4 = tmp_dir / "clean.mp4"

            enc_cmd = raw_video_command(
                src_mp4,
                width=width,
                height=height,
                fps=fps,
                crf=12,
                profile=VideoEncodeProfile(),
                input_pix_fmt="rgb24",
            )
            encoder = start_raw_video_encoder(enc_cmd)
            try:
                for i in range(num_frames):
                    rgb = np.clip(arr[i, ..., :3] * 255.0, 0, 255).astype(np.uint8)
                    write_raw_frame_bytes(encoder.stdin, rgb)
                finish_raw_video_encoder(encoder, src_mp4, operation="comfyui staging")
            except Exception:
                abort_raw_video_encoder(encoder)
                raise

            video_kwargs: dict[str, Any] = {
                "mark": mark,
                "backend": backend,
                "temporal_consistency": temporal_consistency,
                "include_invisible": invisible,
                "invisible_profile": normalized_profile,
                "seed": seed,
                "device": device,
            }
            if "trim_bumper" in inspect.signature(remove_video_all).parameters:
                video_kwargs["trim_bumper"] = trim_bumper
            res = remove_video_all(src_mp4, out_mp4, **video_kwargs)

            cap = open_video_capture(Path(res.output))
            out_frames: list[np.ndarray[Any, Any]] = []
            out_fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(fps)
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    out_frames.append(frame)
            finally:
                cap.release()
            if not out_frames:
                raise RuntimeError("Cleaned video contained no readable frames")

            synthid_video_ran = (
                bool(getattr(res, "invisible_removed", False))
                and audio_method == "auto"
                and (
                    normalized_profile in {"synthid", "wan21-synthid"}
                    or (
                        normalized_profile == "auto"
                        and getattr(res, "visible_mark", None) in {None, "veo"}
                    )
                )
            )
            eff_audio_invisible = (
                (synthid_video_ran or explicit_vendor)
                if audio_pref is None
                else audio_pref
            )
            eff_audio_vendor = (
                "google"
                if (eff_audio_invisible and synthid_video_ran and not explicit_vendor)
                else audio_vendor
            )
            audio_note = ""
            if audio is None:
                out_audio = {
                    "waveform": torch.zeros((1, 1, 1), dtype=torch.float32),
                    "sample_rate": 44100,
                }
            elif eff_audio_invisible:
                out_audio, audio_info = RAIWCleanAudio().clean(
                    audio, method=audio_method, scheme="auto", vendor=eff_audio_vendor
                )
                audio_note = f"; audio=({audio_info})"
            else:
                out_audio = audio
                audio_note = "; audio=passthrough"

            info = (
                f"visible_mark={res.visible_mark or 'none'} ({res.visible_removed_frames}/{res.total_frames} frames); "
                f"invisible_removed={res.invisible_removed}{audio_note}"
            )
            return (_bgr_list_to_tensor(out_frames), out_audio, out_fps, info)


class RAIWClassifyImageSource:
    """Detect synthetic images and attribute likely AI generator/version on CPU."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {
                "return_heatmap": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING", "BOOLEAN", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = (
        "report_json",
        "synthetic_detected",
        "synthetic_probability",
        "provider",
        "version_subfamily",
    )
    FUNCTION = "classify"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def classify(
        self,
        image: torch.Tensor,
        return_heatmap: bool = False,
    ) -> tuple[str, bool, float, str, str]:
        from PIL import Image
        from remove_ai_watermarks.source_classify import classify_source

        frames = _tensor_to_bgr_list(image)
        if not frames:
            raise ValueError("Input IMAGE batch is empty")
        rgb = frames[0][:, :, ::-1]
        pil_img = Image.fromarray(np.ascontiguousarray(rgb), mode="RGB")
        result = classify_source(pil_img, return_heatmap=bool(return_heatmap))
        payload = result.to_dict()
        return (
            json.dumps(payload, indent=2),
            bool(result.synthetic_detected),
            float(result.synthetic_probability),
            str(result.label),
            str(result.version_subfamily or ""),
        )


class RAIWAPIImage:
    """Upload one RGB image to the paid RAIW API. Each new job can incur a charge."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "mode": (["visible", "all"],),
                "allow_paid_upload": ("BOOLEAN", {"default": False}),
            }
        }

    CATEGORY = CATEGORY
    FUNCTION = "clean"
    RETURN_TYPES = ("IMAGE",)

    def clean(self, image: torch.Tensor, mode: str, allow_paid_upload: bool) -> tuple[torch.Tensor]:
        import os
        import time
        from io import BytesIO
        from urllib.parse import quote

        import requests
        from PIL import Image

        if allow_paid_upload is not True:
            raise ValueError("Enable allow_paid_upload to send an image to raiw.cc and spend API credit.")
        key = os.environ.get("RAIW_API_KEY", "").strip()
        if not key:
            raise ValueError("Set RAIW_API_KEY on the ComfyUI server and restart it.")
        if len(image) != 1 or image.shape[-1] != 3:
            raise ValueError("Select one RGB image per paid job.")
        if mode not in ("visible", "all"):
            raise ValueError("Choose visible or all.")
        png = BytesIO()
        Image.fromarray(_tensor_to_bgr_list(image)[0][:, :, ::-1]).save(png, format="PNG")
        base = "https://raiw.cc/api/v1/jobs"

        def request(method: str, path: str, **kwargs: Any) -> requests.Response:
            # Log request and response metadata only. Job IDs, images and keys are private.
            log.info("RAIW %s mode=%s upload_bytes=%d", method, mode, png.tell() if method == "POST" else 0)
            try:
                response = session.request(
                    method,
                    base + path,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=90,
                    allow_redirects=False,
                    **kwargs,
                )
            except (requests.RequestException, ValueError):
                log.warning("RAIW %s failed in %s mode", method, mode)
                raise RuntimeError("RAIW connection failed. Check job status before paying again.") from None
            if response.status_code not in (200, 202):
                log.warning("RAIW %s %s returned HTTP %s", method, mode, response.status_code)
                raise RuntimeError(
                    f"RAIW HTTP {response.status_code}. Check your key, balance and jobs before retrying."
                )
            log.info("RAIW HTTP %s response_bytes=%d", response.status_code, len(response.content))
            return response

        with requests.Session() as session:
            result = request(
                "POST", "", files={"file": ("image.png", png.getvalue(), "image/png")}, data={"mode": mode}
            ).json()
            png.close()
            job = quote(result["job_id"], safe="")
            for _ in range(60):
                if result["status"] != "processing":
                    break
                time.sleep(5)
                result = request("GET", f"/{job}").json()
            if result["status"] != "completed":
                raise RuntimeError("RAIW job did not complete in time or failed. Check its status before paying again.")
            with Image.open(BytesIO(request("GET", f"/{job}/result").content)) as output:
                return (_bgr_list_to_tensor([np.asarray(output.convert("RGB"))[:, :, ::-1]]),)


NODE_CLASS_MAPPINGS = {
    "RAIWAPIImage": RAIWAPIImage,
    "RAIWRemoveVisibleWatermark": RAIWRemoveVisibleWatermark,
    "RAIWDetectVisibleWatermark": RAIWDetectVisibleWatermark,
    "RAIWClassifyImageSource": RAIWClassifyImageSource,
    "RAIWEraseRegion": RAIWEraseRegion,
    "RAIWRemoveInvisibleWatermark": RAIWRemoveInvisibleWatermark,
    "RAIWIdentifyProvenance": RAIWIdentifyProvenance,
    "RAIWStripMetadata": RAIWStripMetadata,
    "RAIWRemoveAllWatermarks": RAIWRemoveAllWatermarks,
    "RAIWCleanAudio": RAIWCleanAudio,
    "RAIWCleanVideo": RAIWCleanVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RAIWAPIImage": "Clean Image via RAIW API (Paid)",
    "RAIWRemoveVisibleWatermark": "Remove Visible Watermark (RAIW)",
    "RAIWDetectVisibleWatermark": "Detect Visible Watermark (RAIW)",
    "RAIWClassifyImageSource": "AI Image Detector & 10-Provider Classifier (RAIW)",
    "RAIWEraseRegion": "Erase Region (RAIW)",
    "RAIWRemoveInvisibleWatermark": "Remove Invisible Watermark / SynthID (RAIW)",
    "RAIWIdentifyProvenance": "Identify Provenance (RAIW)",
    "RAIWStripMetadata": "Strip AI Metadata (RAIW)",
    "RAIWRemoveAllWatermarks": "Remove All Watermarks (RAIW)",
    "RAIWCleanAudio": "Clean Audio Watermark (RAIW)",
    "RAIWCleanVideo": "Clean Video Frames (RAIW)",
}
