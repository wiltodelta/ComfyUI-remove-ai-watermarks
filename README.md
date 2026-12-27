# ComfyUI-remove-ai-watermarks

Detect AI-generated images and estimate the likely generator on CPU.
These [remove-ai-watermarks](https://github.com/wiltodelta/remove-ai-watermarks)
nodes also check file provenance, remove visible and invisible watermarks,
strip AI metadata, and erase selected regions.

## Try the image classifier

[Install the nodes](#install), then download
[Detect AI images.json](https://raw.githubusercontent.com/wiltodelta/ComfyUI-remove-ai-watermarks/main/example_workflows/Detect%20AI%20images.json)
and drag it into ComfyUI. Choose a file in **Load Image** and
click **Run**. The first run downloads the classifier weights.

```mermaid
flowchart LR
    A[Load Image] -->|IMAGE| B["AI Image Detector & 10-Provider Classifier (RAIW)"]
    B -->|report_json| C["Detection report (PreviewAny)"]
```

For example, a solid black test image produced these fields in **Detection report**.

```json
{
  "synthetic_detected": false,
  "synthetic_probability": 0.11571118397351131,
  "label": "unknown",
  "version_subfamily": null
}
```

The score estimates how likely the image is to be AI-generated. The
`provider` output carries the report's `label`. An `unknown` label means the
classifier couldn't identify a generator. A negative result doesn't prove
the image came from a camera. To check embedded provenance, pass the
original file to **Identify Provenance (RAIW)**.

## Clean an image

Open one of the [example workflows](example_workflows) in ComfyUI. Choose a
single image you own in **Load Image**. **Save Image** writes a new PNG to
`output/RAIW`. Compare it with the original before sharing.

* [Clean on CPU](example_workflows/Clean%20on%20CPU.json) runs locally. Click
  **Run** to remove supported visible labels and see which ones were found.
  Try the [Gemini sample](https://github.com/wiltodelta/remove-ai-watermarks/raw/main/demo_banana_before.png)
  and check the bottom right corner. You need no account or GPU.
* [Clean with RAIW API](example_workflows/Clean%20with%20RAIW%20API.json)
  sends RGB pixels as a PNG to raiw.cc. Each new job can spend prepaid credit.
  Set `RAIW_API_KEY` in the ComfyUI server environment and restart the server.
  Never paste a key into a graph. Anyone who can queue workflows on that server
  could use its credit. Use a trusted instance and review imported graphs.

For the [paid API](https://raiw.cc/api), choose `visible` for visible labels
or `all` for regeneration of known AI images. Regeneration may change details.
Turn on **allow_paid_upload** only when ready to send the image, then click
**Run**. The node submits once and polls pending jobs every five seconds up
to 60 times. A timeout does not cancel the job. Check its status before
retrying. Local nodes never switch to the API.

Both examples process pixels. For original file metadata, use **Strip AI
Metadata** with a path accessible to the ComfyUI server. ComfyUI can add
its own workflow metadata to saved PNGs.

## Nodes

| Node | What it does |
| --- | --- |
| **Remove Visible Watermark (RAIW)** | Removes every detected registered AI-provenance mark when `mark = auto`, or forces one selected mark. Choose the fill backend and, for `mark = auto`, the detection sensitivity. No GPU is required for detection or the default cv2 fill. |
| **Clean Image via RAIW API (Paid)** | Sends one RGB image to raiw.cc and returns an IMAGE. Requires server credentials and explicit upload permission. |
| **Detect Visible Watermark (RAIW)** | Reports per-mark detection confidence on the input image. Outputs a text report, a `detected` boolean, the best confidence, and the detected mark key. |
| **AI Image Detector & 10-Provider Classifier (RAIW)** | CPU-only (`61.4 MB`, Apache-2.0) synthetic-image detector and 10-provider generator/version classifier ([`wiltodelta/ai-image-detector`](https://huggingface.co/wiltodelta/ai-image-detector) · [20-detector leaderboard](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard)). Accepts an `IMAGE` tensor directly and returns JSON report, `synthetic_detected`, `synthetic_probability`, `provider`, and `version_subfamily`. |
| **Erase Region (RAIW)** | Inpaints whatever a `MASK` covers. Choose cv2 for the dependency-free path or LaMa for a heavier learned fill. |
| **Remove Invisible Watermark / SynthID (RAIW)** | Diffusion regeneration through the CUDA-only `qwen-zimage`, `qwen21-zimage`, `sdxl-zimage`, `chroma-zimage`, or `auto` profile. |
| **Identify Provenance (RAIW)** | Reads an original image, video (`.mp4`, `.mov`, `.m4v`, `.mkv`, `.webm`, `.avi`, `.flv`), or audio file (`.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, `.oga`, `.opus`, `.aac`, `.mka`) and returns the versioned provenance report, verdict, platform, and confidence. |
| **Strip AI Metadata (RAIW)** | Losslessly strips and verifies AI metadata from an original image, video, or audio file, then returns the cleaned preview tensor and output path. |
| **Remove All Watermarks (RAIW)** | Runs visible removal, conditional invisible removal, and verified metadata stripping against one original image, video, or audio file. |
| **Clean Audio Watermark (RAIW)** | Cleans ComfyUI `AUDIO` tensors (`{"waveform": [B, C, N], "sample_rate": sr}`) through the library's neural (`dac`, `snac`, `encodec`, `combined`) and spectral audio profiles with optional `--vendor` cohort selection. |
| **Clean Video Frames (RAIW)** | Cleans ComfyUI video frame batches (`IMAGE` `[F, H, W, C]` + `fps` + optional `AUDIO`) for visible AI generator marks, optional invisible video profiles (`synthid`, `seedance`, `wan21-synthid`, `wan21-seedance`), and audio watermarks. |

The image, audio, and video tensor nodes operate directly on ComfyUI tensors. The three
provenance-aware nodes accept a file path because ComfyUI `IMAGE` tensors do not
carry the original C2PA, EXIF, XMP, IPTC, or container data. Their source and
output paths must be accessible to the ComfyUI server. A blank output path writes
`<source>_clean.<ext>` beside the source without overwriting it.

## Install

### Via ComfyUI Manager

Search for "Remove AI Watermarks" in ComfyUI Manager and install.

### Manual

```sh
cd ComfyUI/custom_nodes
git clone https://github.com/wiltodelta/ComfyUI-remove-ai-watermarks
python -m pip install -r ComfyUI-remove-ai-watermarks/requirements.txt
```

Use the Python interpreter that runs ComfyUI for all install commands.
The default install includes `source-classify,visible`. ComfyUI supplies
PyTorch and Requests. Model weights download on first use.

If pip cannot find an ONNX Runtime wheel, as on Apple silicon with macOS 13,
you can still use local visible cleanup and the paid API. For a manual install,
replace the requirements step with `python -m pip install "remove-ai-watermarks[visible]"`.
The classifier requires ONNX Runtime.

### Optional local tools

For existing workflows that use diffusion, video, audio, HEIF, learned
inpainting or OCR, install the full set in the same environment and restart
ComfyUI. Updating the node pack leaves previously installed extras in place.

```sh
python -m pip install "remove-ai-watermarks[all,text-draft]"
```

For local image regeneration alone, install
`python -m pip install "remove-ai-watermarks[qwen-zimage]"` on a CUDA host.

## Notes

- ComfyUI image tensors carry no file metadata. The in-memory invisible node
  therefore uses resolution-adaptive strength for `qwen-zimage` and the
  unknown-vendor strength for `sdxl-zimage`. `Remove All Watermarks` reads the
  original file and can use its vendor provenance. Set `strength` above 0 to
  override either default.
- All five profiles are CUDA-only: `qwen-zimage` (the default), `qwen21-zimage`
  (Qwen Research License, non-commercial research and personal use only),
  `sdxl-zimage`, `chroma-zimage`, and `auto` (`sdxl-zimage` for Google,
  `chroma-zimage` for Microsoft, `qwen-zimage` for OpenAI, Meta, and unknown
  provenance). There is no CPU or MPS path, so the node has no device widget.
- The invisible node exposes no `steps`, `guidance_scale`, `model` or `device`
  input. Each profile pins its model stack, its per-stage distilled schedule and
  CFG 1.0, so a widget for any of them could only produce an error inside the
  run. Seed 0 is the certified default.
- `sensitivity` applies only to `mark = auto`. An explicit mark skips detection
  entirely, so there is no borderline decision left to relax or tighten; the node
  says so in its `info` output rather than dropping the setting silently.
- The `inpaint` toggle does nothing. Since library 0.16 every visible mark uses
  localize -> fill, so the switch has no path left to choose. It stays on the node
  because removing a widget breaks every saved workflow that carries it.
- `adaptive_polish` is three-way. `profile default` lets the library decide (off
  for `qwen-zimage`, whose output already matches the input's detail level; on
  for `sdxl-zimage`); `on`/`off` override it. A workflow saved when this input
  was a checkbox still loads, and its stored true/false counts as an override.
- Use `tile` for large inputs and `cpu_offload` to stream both stacks instead of
  pinning them in VRAM.
- Proprietary invisible-watermark verification is vendor-specific. Use the
  matching provider oracle. Higher `strength` removes more but drifts further
  from the original.
- The selected extras install `opencv-python-headless`. If your ComfyUI install
  already ships `opencv-python`, both provide `cv2` and coexist; if you hit a
  cv2 conflict, keep a single OpenCV distribution in the environment.

## Release synchronization

The registry package has its own version. Each `remove-ai-watermarks` release
dispatches the synchronization workflow with its exact version. The workflow
updates the dependency floor, runs compatibility tests, bumps the node patch
version, and publishes only after those tests pass. A daily scheduled run is
the recovery path for an interrupted release dispatch. A failed compatibility
test blocks publication instead of exposing an incompatible node update.

### The package name is the registry id

`name` in `pyproject.toml` is the ComfyUI Registry node id, not a local label.
Publishing under a different one creates a second listing and orphans every
existing install, so it is not something to change casually.

It deliberately matches the PyPI library this node depends on. uv reads that as
a self-dependency and refuses to resolve the project, which looks like a naming
mistake and is not one: this repository is installed with pip, through
`requirements.txt` and `scripts/test.sh` in CI, and pip resolves the dependency
from PyPI without complaint. There is no `uv.lock` here and `uv run` is not part
of the workflow.

Editing `pyproject.toml` on `main` triggers the publish workflow, so treat any
change to this file as a release action rather than an edit.

## License

Apache-2.0, matching the upstream library.

## Complete operation nodes

The `remove-ai-watermarks/operations` category exposes every installed library
CLI operation with typed controls, plus OCR draft proposals. This includes video
processing and Seedance, text provenance and regeneration, the 10-provider
source-pipeline classifier, batch operations, regions, profiles, and
quality parameters. Existing image tensor nodes remain available. Operation nodes
accept paths on the ComfyUI server and return an output path, report, and exit code.
File operations run on each queue, so changed files and deleted outputs are not
hidden by workflow caching. They preserve the input; connect output paths to the appropriate image/video/text
loader for the next workflow stage. Empty optional controls retain library defaults.

Use Python 3.12 for the
complete backend selection. Image regeneration requires NVIDIA CUDA. Video VAE
profiles can use CPU, MPS, or CUDA. Model weights download on first use. OCR results
are proposals requiring operator verification, not verified manifest text.
