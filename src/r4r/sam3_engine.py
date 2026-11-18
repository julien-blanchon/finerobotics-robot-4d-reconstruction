"""One SAM 3 batch-inference engine for every r4r stage that segments frames by a text prompt:
the setup stages `hand_rotation` (instance centroids) and `silhouette` (robot masks), the mask
QA (`r4r.checks.masks`), and the experiments built on them.

Runs in the SAM 3 environment (`$R4R_SAM3_PYTHON`: `transformers` ≥ 5 is not an r4r
dependency), on a GPU (bf16; fp16 on GPUs without bf16; fp32 on the CPU). One engine is loaded
once per process and fed frames of many episodes:

    engine = Sam3Engine(["hand"], size=336)
    found = engine(frames)                  # uint8 [N, H, W, 3] (array, tensor or list)
    found["hand"].instances[i]              # [{c: [u, v], area, score, bbox}, ...] frame px
    Sam3Engine(["robot arm"], want="masks")(frames)["robot arm"].masks   # per frame bool [H, W]

    for key, found in stream(engine, keys, decode, workers=4):   # decode(key) -> frames
        ...

What it does that the `transformers` pipeline (`Sam3Processor` + `Sam3Model`) does not:

- each prompt's text is embedded once, and the image backbone runs once for all prompts;
- frames are resized and normalised on the GPU (the processor's own uint8 bilinear resize),
  from pinned memory, many episodes per batch at a fixed batch size (the last batch padded,
  so `torch.compile` sees one shape and can use CUDA graphs);
- `size`: the backbone's input side, a multiple of 336 (its attention windows are 24 patches
  of 14 px; another size pads its windows and costs as much as the next multiple). r4r's
  frames are mostly ≤ 512 px, upscaled to SAM 3's native 1008: see `docs/production.md`
  ('SAM 3 engine') for the size each use keeps its quality at;
- `want` (one or several of "boxes", "instances", "masks", "soft"): `"boxes"` alone skips the
  mask decoder (scores and boxes only); `instances` and `masks` reduce
  the kept instances' masks on the GPU (centroid, area, mask box; or the union, bit-packed), so
  only compact results reach the CPU. Instances and masks are thresholded as
  `post_process_instance_segmentation` does (score `SCORE`, pixel `PIXEL`, masks upsampled
  bilinearly to the frame), so the results match the processor's.
- `compile`: `torch.compile` of the whole forward (`"max-autotune"`: autotuned kernels and
  CUDA graphs); `fp8`: the backbone's linear layers in fp8 (e4m3, per-row activation and
  per-channel weight scales) on GPUs that have it (Ada, Hopper, Blackwell).

Ref: SAM 3 (Meta, 2025), `facebook/sam3` on the Hugging Face hub
"""

from __future__ import annotations

import itertools
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence

    import torch

MODEL = "facebook/sam3"
# Instances above this score are kept; pixels above this probability belong to them
SCORE, PIXEL = 0.4, 0.5
MIN_AREA = 15  # px; smaller instances are not reported in `instances`
# Pixel thresholds whose passing share is a soft mask's value (`want="soft"`)
SOFT = (0.1, 0.3, 0.5, 0.7, 0.9)
WINDOW = 336  # backbone attention window, px: `size` is a multiple of it
type Want = Literal["boxes", "instances", "masks", "soft"]


@dataclass
class Found:
    """One prompt's results for a batch of frames (CPU, frame pixels). `scores`/`boxes`: kept
    instances (score > `SCORE`) per frame, [K, 4] boxes x0 y0 x1 y1 from the detector;
    `instances` (`want="instances"`): per frame, each kept instance's mask centroid `c` (u, v),
    `area` (px), `score` and mask `bbox` (instances under `MIN_AREA` px left out);
    `masks` (`"masks"`): per frame, the union of the kept instances [H, W] bool; `soft`
    (`"soft"`): per frame, the share of `SOFT` thresholds the union passes [H, W] float32."""

    scores: list[np.ndarray] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)
    instances: list[list[dict]] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)
    soft: list[np.ndarray] = field(default_factory=list)


def defaults(device: str = "") -> dict[str, object]:
    """The engine options production uses unless told otherwise (environment):
    `R4R_SAM3_COMPILE` (`0`, `1` or a `torch.compile` mode; default on a GPU when a C compiler is
    there for Triton, else off), `R4R_SAM3_FP8` (`1`: fp8 backbone where the GPU has fp8, compute
    capability ≥ 8.9; default off)."""

    import shutil

    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu = device.startswith("cuda")
    has_cc = any(shutil.which(c) for c in ("cc", "gcc", "clang"))
    raw = os.environ.get("R4R_SAM3_COMPILE", "1" if gpu and has_cc else "0")
    compile: bool | str = {"0": False, "1": True}.get(raw, raw)
    fp8 = os.environ.get("R4R_SAM3_FP8", "0") == "1" and gpu
    fp8 = fp8 and torch.cuda.get_device_capability() >= (8, 9)
    return {"device": device, "compile": compile if gpu else False, "fp8": fp8}


def best_dtype(device: str) -> torch.dtype:
    import torch

    if not device.startswith("cuda"):
        return torch.float32
    return (
        torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    )


class Sam3Engine:
    """SAM 3 on frames for fixed text prompts (module doc). `batch` frames per forward pass
    (default `$R4R_SAM3_BATCH`, else 32); `compile`: False, True (`torch.compile` default
    mode) or a mode name; `fp8`: the backbone's linear layers in fp8."""

    def __init__(
        self,
        prompts: Sequence[str],
        *,
        size: int = 1008,
        want: Want | Sequence[Want] = "instances",
        batch: int = 0,
        device: str = "",
        dtype: torch.dtype | None = None,
        compile: bool | str = False,
        fp8: bool = False,
        fuse: bool = True,
        model: str = MODEL,
    ) -> None:
        import torch
        from transformers import Sam3Config, Sam3Model, Sam3Processor  # type: ignore[pyrefly:missing-import]

        if size % WINDOW:
            raise ValueError(f"size {size}: a multiple of {WINDOW}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or best_dtype(self.device)
        self.size, self.prompts = size, list(prompts)
        self.want = {want} if isinstance(want, str) else set(want)
        self.batch = batch or int(os.environ.get("R4R_SAM3_BATCH", "32"))
        config = Sam3Config.from_pretrained(model)
        config.image_size = size  # the global attention layers' rotary grid
        self.model = Sam3Model.from_pretrained(
            model, config=config, torch_dtype=self.dtype, attn_implementation="sdpa"
        )
        self.model = self.model.to(self.device).eval()  # type: ignore[assignment]
        processor = Sam3Processor.from_pretrained(model)
        with torch.inference_mode():
            self.text = {}
            for prompt in self.prompts:
                tokens = processor(text=[prompt], return_tensors="pt").to(self.device)
                embedded = self.model.get_text_features(
                    input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"]
                ).pooler_output
                self.text[prompt] = (embedded, tokens["attention_mask"].bool())
        # The text encoder is not needed again
        self.model.text_encoder = None  # type: ignore[assignment]
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        if fuse:
            fused_vit(self.model.vision_encoder.backbone)
        if fp8:
            fp8_linears(self.model.vision_encoder.backbone)
        if self.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        # The FPN levels' sine position encodings depend on shapes only: computed once here
        side, width = size // 14, config.vision_config.fpn_hidden_size
        encode = self.model.vision_encoder.neck.position_encoding
        self.positions: dict[tuple, torch.Tensor] = {}
        with torch.inference_mode():
            for scale in (4, 2, 1):
                shape = (width, scale * side, scale * side)
                self.positions[shape] = encode((1, *shape), self.device, self.dtype)
        self.forward = self._forward
        self.compiled = bool(compile)
        if compile:
            _compilable(self.model, size // 14)
            mode = None if compile is True else str(compile)
            self.forward = torch.compile(self._forward, mode=mode, dynamic=False)
        self.clock = dict.fromkeys(("pre", "forward", "post"), 0.0)
        self.frames = 0

    # -- the model ----------------------------------------------------------------------------

    def _forward(
        self, pixels: torch.Tensor, texts: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    ) -> list[tuple[torch.Tensor, ...]]:
        """Per prompt (its text embedding and mask, as inputs: one compiled graph serves every
        prompt): scores [B, Q], boxes [B, Q, 4] (xyxy, 0-1) and, unless `want` is "boxes",
        mask logits [B, Q, h, w]."""

        from transformers.models.sam3.modeling_sam3 import (  # type: ignore[pyrefly:missing-import]
            box_cxcywh_to_xyxy,
            inverse_sigmoid,
        )

        model = self.model
        vision = model.vision_encoder
        tokens = vision.backbone(pixels).last_hidden_state
        b, side = pixels.shape[0], self.size // 14
        spatial = tokens.view(b, side, side, -1).permute(0, 3, 1, 2)
        masks = self.want != {"boxes"}
        # FPN levels 4x, 2x, 1x (the 0.5x level is unused); only 1x without masks
        levels = vision.neck.fpn_layers[:3] if masks else vision.neck.fpn_layers[2:3]
        fpn = [layer(spatial) for layer in levels]
        position = [self._position(f) for f in fpn]
        out = []
        for text, text_mask in texts:
            text, text_mask = text.expand(b, -1, -1), text_mask.expand(b, -1)
            encoded = model.detr_encoder(
                vision_features=[fpn[-1]],
                text_features=text,
                vision_pos_embeds=[position[-1]],
                text_mask=text_mask,
            )
            decoded = model.detr_decoder(
                vision_features=encoded.last_hidden_state,
                text_features=encoded.text_features,
                vision_pos_encoding=encoded.pos_embeds_flattened,
                text_mask=text_mask,
                spatial_shapes=encoded.spatial_shapes,
            )
            last = decoded.intermediate_hidden_states[-1]
            offsets = model.detr_decoder.box_head(last)
            reference = inverse_sigmoid(decoded.reference_boxes[-1])
            boxes = box_cxcywh_to_xyxy((reference + offsets).sigmoid())
            logits = model.dot_product_scoring(
                decoder_hidden_states=last[None],
                text_features=encoded.text_features,
                text_mask=text_mask,
            )[0, ..., 0]
            scores = logits.float().sigmoid() * decoded.presence_logits[-1].float().sigmoid()
            if not masks:
                out.append((scores, boxes.float()))
                continue
            found = model.mask_decoder(
                decoder_queries=last,
                backbone_features=fpn,
                encoder_hidden_states=encoded.last_hidden_state,
                prompt_features=text,
                prompt_mask=text_mask,
            )
            out.append((scores, boxes.float(), found.pred_masks))
        return out

    def _position(self, level: torch.Tensor) -> torch.Tensor:
        """An FPN level's sine position encoding (precomputed: a constant in the graph)."""

        return self.positions[tuple(level.shape[1:])].expand(level.shape[0], -1, -1, -1)

    # -- frames in, results out -----------------------------------------------------------------

    def _pixels(self, frames: list[torch.Tensor]) -> torch.Tensor:
        """uint8 [H, W, 3] frames (CPU or GPU) -> normalised [batch, 3, size, size]."""

        import torch
        import torchvision.transforms.v2.functional as tvf

        # A compiled forward takes one shape: the last batch padded to the full size
        rows = self.batch if self.compiled else len(frames)
        out = torch.zeros(rows, 3, self.size, self.size, device=self.device, dtype=self.dtype)
        start = 0
        for group in _runs(frames):
            x = torch.stack(group).to(self.device, non_blocking=True).permute(0, 3, 1, 2)
            # As the processor: uint8 bilinear (antialiased) resize, then rescale, normalise
            x = tvf.resize(x, [self.size, self.size], antialias=True)
            out[start : start + len(group)] = (x.float() / 127.5 - 1.0).to(self.dtype)
            start += len(group)
        return out

    def __call__(
        self, frames: Iterable[np.ndarray | torch.Tensor], prompts: Sequence[str] = ()
    ) -> dict[str, Found]:
        """Results per prompt (`prompts`: some of the engine's, default all) for uint8 RGB
        frames [H, W, 3] (any number; sizes may differ)."""

        import torch

        images = [_tensor(f) for f in frames]
        use = list(prompts) or self.prompts
        texts = tuple(self.text[p] for p in use)
        found = {p: Found() for p in use}
        parts: dict[str, dict[str, list]] = {p: {"masks": [], "soft": []} for p in use}
        for start in range(0, len(images), self.batch):
            chunk = images[start : start + self.batch]
            t = time.perf_counter()
            with torch.inference_mode():
                pixels = self._pixels(chunk)
                self._sync()
                self.clock["pre"] += time.perf_counter() - t
                t = time.perf_counter()
                # Cloned: CUDA graphs reuse their output memory on the next replay
                raw = [tuple(x.clone() for x in v) for v in self.forward(pixels, texts)]
                self._sync()
                self.clock["forward"] += time.perf_counter() - t
                t = time.perf_counter()
                sizes = [(int(i.shape[0]), int(i.shape[1])) for i in chunk]
                for prompt, outputs in zip(use, raw, strict=True):
                    self._post(outputs, sizes, start, found[prompt], parts[prompt])
                self.clock["post"] += time.perf_counter() - t
            self.frames += len(chunk)
        for prompt, out in found.items():
            for name in ("masks", "soft"):
                if parts[prompt][name]:
                    setattr(out, name, _in_order(parts[prompt][name], len(images)))
        return found

    def _post(
        self,
        outputs: tuple[torch.Tensor, ...],
        sizes: list[tuple[int, int]],
        offset: int,
        found: Found,
        parts: dict[str, list],
    ) -> None:
        import torch

        n = len(sizes)
        scores, boxes = outputs[0][:n], outputs[1][:n]
        keep = scores > SCORE
        scale = torch.tensor([[w, h, w, h] for h, w in sizes], device=boxes.device)
        boxes = boxes * scale[:, None]
        keep_cpu = keep.cpu().numpy()
        scores_cpu, boxes_cpu = scores.cpu().numpy(), boxes.cpu().numpy()
        for i in range(n):
            found.scores.append(scores_cpu[i][keep_cpu[i]])
            found.boxes.append(boxes_cpu[i][keep_cpu[i]])
        if self.want == {"boxes"}:
            return
        logits = outputs[2][:n]
        if "instances" in self.want:
            found.instances += _instances(logits, keep, scores, sizes)
        if not self.want & {"masks", "soft"}:
            return
        for group, idx in _groups(sizes):
            best = _union_probability(logits[idx], keep[idx], group)  # [n, H, W]
            frames = [offset + i for i in idx]
            if "soft" in self.want:
                share = sum((best > level).float() for level in SOFT) / len(SOFT)
                parts["soft"].append((frames, share.cpu().numpy()))
            if "masks" in self.want:
                parts["masks"].append((frames, _packbits(best > PIXEL).cpu().numpy(), group[1]))

    def _sync(self) -> None:
        if self.device.startswith("cuda"):
            import torch

            torch.cuda.synchronize()

    def warmup(self, height: int = 480, width: int = 640, prompts: Sequence[str] = ()) -> float:
        """One full batch on blank frames (compiles); returns its seconds."""

        t = time.perf_counter()
        self([np.zeros((height, width, 3), np.uint8)] * self.batch, prompts)
        self.clock = dict.fromkeys(self.clock, 0.0)
        self.frames = 0
        return time.perf_counter() - t


def _compilable(model: torch.nn.Module, side: int) -> None:
    """Patch what `torch.compile` cannot take whole in `transformers`' SAM 3, with the same
    values: the decoder's box sine encoding floor-divides a bf16 `arange` (Triton has no bf16
    `isinf`), and its relative-position grid is an `arange` of tensor sizes (a graph break):
    here an integer floor division and the static feature side."""

    import types

    import torch
    from transformers.models.sam3 import modeling_sam3  # type: ignore[pyrefly:missing-import]

    def coords(
        self: torch.nn.Module, height: object, width: object, dtype: torch.dtype, device: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grid = torch.arange(0, side, device=device, dtype=dtype) / side  # type: ignore[arg-type]
        return grid, grid

    decoder = model.detr_decoder  # type: ignore[attr-defined]
    decoder._get_coords = types.MethodType(coords, decoder)

    def encode_boxes(self: torch.nn.Module, boxes: torch.Tensor) -> torch.Tensor:
        n = self.num_position_features
        half = torch.arange(n, dtype=torch.int64, device=boxes.device) // 2
        dim_t = self.temperature ** (2 * half.to(boxes.dtype) / n)
        parts = []
        for k in (1, 0, 2, 3):  # y, x, w, h
            pos = boxes[:, :, k, None] * self.scale / dim_t
            parts.append(torch.stack((pos[..., 0::2].sin(), pos[..., 1::2].cos()), 3).flatten(2))
        return torch.cat(parts, dim=2)

    modeling_sam3.Sam3SinePositionEmbedding.encode_boxes = encode_boxes


# -- GPU reductions -------------------------------------------------------------------------


def _upsampled(logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Mask logits [K, h, w] -> probabilities [K, H, W], as the processor upsamples them."""

    import torch.nn.functional as fn

    probs = logits.float().sigmoid()[None]
    return fn.interpolate(probs, size=size, mode="bilinear", align_corners=False)[0]


def _instances(
    logits: torch.Tensor, keep: torch.Tensor, scores: torch.Tensor, sizes: list[tuple[int, int]]
) -> list[list[dict]]:
    """Per frame, each kept instance's centroid, area, score and mask box (frame px)."""

    import torch

    out: list[list[dict]] = [[] for _ in sizes]
    for group, idx in _groups(sizes):
        sub = keep[idx]
        frame, query = torch.nonzero(sub, as_tuple=True)
        if not len(frame):
            continue
        h, w = group
        stats = []
        for start in range(0, len(frame), 64):  # bounded memory: 64 masks at a time
            f, q = frame[start : start + 64], query[start : start + 64]
            masks = _upsampled(logits[idx][f, q], group) > PIXEL  # [k, H, W]
            rows, cols = masks.any(2), masks.any(1)  # [k, H], [k, W]
            area = masks.sum((1, 2)).float()
            us = torch.arange(w, device=masks.device, dtype=torch.float32)
            vs = torch.arange(h, device=masks.device, dtype=torch.float32)
            cu = (masks.sum(1).float() * us).sum(1) / area.clamp(min=1)
            cv = (masks.sum(2).float() * vs).sum(1) / area.clamp(min=1)
            big = torch.tensor(1 << 30, device=masks.device)
            x0 = torch.where(cols, us.long(), big).amin(1)
            x1 = torch.where(cols, us.long(), -1).amax(1)
            y0 = torch.where(rows, vs.long(), big).amin(1)
            y1 = torch.where(rows, vs.long(), -1).amax(1)
            columns = [f.float(), cu, cv, area, scores[idx][f, q].float()]
            columns += [x0.float(), y0.float(), x1.float(), y1.float()]
            stats.append(torch.stack(columns, 1))
        table = torch.cat(stats).cpu().numpy()
        for f, cu, cv, area, score, x0, y0, x1, y1 in table:
            if area < MIN_AREA:
                continue
            out[idx[int(f)]].append(
                {
                    "c": [round(float(cu), 2), round(float(cv), 2)],
                    "area": int(area),
                    "score": round(float(score), 3),
                    "bbox": [int(x0), int(y0), int(x1), int(y1)],
                }
            )
    return out


def _union_probability(
    logits: torch.Tensor, keep: torch.Tensor, size: tuple[int, int]
) -> torch.Tensor:
    """Per frame, the largest upsampled probability of its kept instances [n, H, W] (0 where
    none): a pixel is in the union at threshold t when this exceeds t."""

    import torch

    n = logits.shape[0]
    out = torch.zeros(n, *size, device=logits.device)
    frame, query = torch.nonzero(keep, as_tuple=True)
    for start in range(0, len(frame), 64):
        f, q = frame[start : start + 64], query[start : start + 64]
        probs = _upsampled(logits[f, q], size).flatten(1)
        flat = out.view(n, -1)
        flat.scatter_reduce_(0, f[:, None].expand_as(probs), probs, "amax")
    return out


def _packbits(masks: torch.Tensor) -> torch.Tensor:
    """bool [..., W] -> uint8 [..., ⌈W/8⌉], as `np.packbits(axis=-1)` (big-endian bits)."""

    import torch
    import torch.nn.functional as fn

    w = masks.shape[-1]
    padded = fn.pad(masks.to(torch.uint8), (0, (-w) % 8))
    weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=masks.device, dtype=torch.uint8)
    return (padded.view(*padded.shape[:-1], -1, 8) * weights).sum(-1, dtype=torch.uint8)


# -- helpers --------------------------------------------------------------------------------


def _tensor(frame: np.ndarray | torch.Tensor) -> torch.Tensor:
    import torch

    x = torch.from_numpy(np.ascontiguousarray(frame)) if isinstance(frame, np.ndarray) else frame
    if x.dtype != torch.uint8 or x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError(f"a frame is uint8 [H, W, 3], not {x.dtype} {list(x.shape)}")
    return x


def _runs(frames: list[torch.Tensor]) -> Iterator[list[torch.Tensor]]:
    """Consecutive frames of one size."""

    group: list = []
    for f in frames:
        if group and f.shape != group[0].shape:
            yield group
            group = []
        group.append(f)
    if group:
        yield group


def _groups(sizes: list[tuple[int, int]]) -> list[tuple[tuple[int, int], list[int]]]:
    """Frame indices per frame size."""

    out: dict[tuple[int, int], list[int]] = {}
    for i, s in enumerate(sizes):
        out.setdefault(s, []).append(i)
    return list(out.items())


def _in_order(parts: list, total: int) -> list[np.ndarray]:
    """Pieces (frame indices, values[, width]) -> per frame values in frame order (bit-packed
    masks unpacked)."""

    out: list = [None] * total
    for part in parts:
        idx, values = part[0], part[1]
        if len(part) == 3:
            values = np.unpackbits(values, axis=-1)[..., : part[2]].astype(bool)
        for i, value in zip(idx, values, strict=True):
            out[i] = value
    return out


# -- a leaner backbone ---------------------------------------------------------------------------


def fused_vit(backbone: torch.nn.Module) -> None:
    """The same backbone with fewer kernels: each layer's q, k, v projections fused into one
    linear layer, its rotary cos/sin computed once (they depend on the layer's grid only) and
    `scaled_dot_product_attention` called directly. Same arithmetic (RoPE in fp32, as
    `transformers`)."""

    import types

    import torch
    import torch.nn.functional as fn
    from transformers.models.sam3.modeling_sam3 import (  # type: ignore[pyrefly:missing-import]
        rotate_pairwise,
        window_partition,
        window_unpartition,
    )

    def forward(self: torch.nn.Module, x: torch.Tensor, **_: object) -> torch.Tensor:
        residual = x
        h = self.layer_norm1(x)
        if self.window_size > 0:
            size = (h.shape[1], h.shape[2])
            h, padded = window_partition(h, self.window_size)
        b, rows, cols, width = h.shape
        heads = self.attention.num_attention_heads
        qkv = self.attention.qkv(h).view(b, rows * cols, 3, heads, width // heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each [b, heads, n, head width]
        cos, sin = self.rope_cos, self.rope_sin
        qf, kf = q.float(), k.float()
        q = (qf * cos + rotate_pairwise(qf) * sin).to(v.dtype)
        k = (kf * cos + rotate_pairwise(kf) * sin).to(v.dtype)
        o = fn.scaled_dot_product_attention(q, k, v, scale=self.attention.scaling)
        o = self.attention.o_proj(o.transpose(1, 2).reshape(b, rows, cols, width))
        if self.window_size > 0:
            o = window_unpartition(o, self.window_size, padded, size)
        x = residual + o
        return x + self.mlp(self.layer_norm2(x))

    for layer in backbone.layers:  # type: ignore[union-attr]
        attention = layer.attention
        q, k, v = attention.q_proj, attention.k_proj, attention.v_proj
        qkv = torch.nn.Linear(q.in_features, 3 * q.out_features, device=q.weight.device)
        qkv = qkv.to(q.weight.dtype)
        with torch.no_grad():
            qkv.weight.copy_(torch.cat([q.weight, k.weight, v.weight]))
            qkv.bias.copy_(torch.cat([q.bias, k.bias, v.bias]))
            cos, sin = layer.rotary_emb(q.weight, layer.position_ids)
        attention.qkv = qkv
        del attention.q_proj, attention.k_proj, attention.v_proj
        layer.register_buffer("rope_cos", cos, persistent=False)
        layer.register_buffer("rope_sin", sin, persistent=False)
        layer.forward = types.MethodType(forward, layer)


# -- fp8 --------------------------------------------------------------------------------------


def fp8_linears(module: torch.nn.Module) -> int:
    """Swap every `nn.Linear` under `module` for an fp8 one: e4m3 weights with per-output-
    channel scales, activations quantised per row on the fly, `torch._scaled_mm` with the
    layer's dtype out. Returns how many were swapped."""

    import torch

    class Fp8Linear(torch.nn.Module):
        def __init__(self, linear: torch.nn.Linear) -> None:
            super().__init__()
            w = linear.weight.detach().float()
            scale = w.abs().amax(1, keepdim=True).clamp(min=1e-12) / 448.0  # [out, 1]
            # [in, out] column-major, as `_scaled_mm` takes its second operand
            self.register_buffer("weight", (w / scale).to(torch.float8_e4m3fn).t())
            self.register_buffer("scale", scale.t().contiguous())  # [1, out]
            self.bias = linear.bias
            self.out_dtype = linear.weight.dtype

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            shape = x.shape
            x = x.reshape(-1, shape[-1])
            xs = x.abs().amax(1, keepdim=True).float().clamp(min=1e-12) / 448.0  # [M, 1]
            xq = (x.float() / xs).to(torch.float8_e4m3fn)
            out = torch._scaled_mm(
                xq, self.weight, scale_a=xs, scale_b=self.scale, bias=self.bias,
                out_dtype=self.out_dtype,
            )  # fmt: skip
            return out.reshape(*shape[:-1], -1)

    count = 0
    for _, parent in list(module.named_modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, Fp8Linear(child))
                count += 1
    return count


# -- a stream of episodes ---------------------------------------------------------------------


def stream[K: Hashable](
    engine: Sam3Engine,
    keys: Sequence[K],
    decode: Callable[[K], np.ndarray | torch.Tensor],
    workers: int = 32,
    chunk: int = 4,
    ahead: int = 2,
) -> Iterator[tuple[K, dict[str, Found]]]:
    """Results per key (an episode, a camera of an episode, ...) of `decode(key)` -> uint8
    frames [n, H, W, 3], in the keys' order. `workers` threads decode ahead of the GPU, each
    `chunk` consecutive keys at a time (so a thread's open video files serve the next episodes,
    `r4r.data.lerobot.keep_open`), at most `ahead` chunks per thread in flight; frames of
    consecutive keys share full batches. Threads, not processes: seek-decoding is mostly
    waiting on reads (PyAV releases the GIL), and threads cost no worker start-up (HF Jobs,
    8 vCPU: 274 decoded frames/s with 32 threads against 86 with 16 processes)."""

    import torch

    def task(start: int) -> list[torch.Tensor]:
        out = []
        for key in keys[start : start + chunk]:
            frames = decode(key)
            out.append(frames if isinstance(frames, torch.Tensor) else torch.from_numpy(frames))
        return out

    # Frames waiting for a full batch: (key position, frame); results gathered per key
    waiting: deque[tuple[int, torch.Tensor]] = deque()
    results: dict[int, list[dict[str, Found]]] = {}
    sizes: dict[int, int] = {}
    done = 0

    def run(count: int) -> Iterator[tuple[K, dict[str, Found]]]:
        nonlocal done
        taken = [waiting.popleft() for _ in range(count)]
        found = engine([f for _, f in taken])
        for j, (i, _) in enumerate(taken):
            results.setdefault(i, []).append({p: _slice(v, j, j + 1) for p, v in found.items()})
        while done in sizes and len(results.get(done, [])) == sizes[done]:
            parts = results.pop(done, [])
            yield keys[done], {p: _join([r[p] for r in parts]) for p in engine.prompts}
            done += 1

    from concurrent.futures import ThreadPoolExecutor

    starts = iter(range(0, len(keys), chunk))
    workers = max(1, workers)
    with ThreadPoolExecutor(workers) as pool:
        pending = deque(pool.submit(task, s) for s in itertools.islice(starts, workers * ahead))
        position = 0
        while pending:
            decoded = pending.popleft().result()
            for s in itertools.islice(starts, 1):
                pending.append(pool.submit(task, s))
            for frames in decoded:
                sizes[position] = len(frames)
                waiting.extend((position, f) for f in frames)
                position += 1
                while len(waiting) >= engine.batch:
                    yield from run(engine.batch)
        while waiting:
            yield from run(min(len(waiting), engine.batch))
    while done < len(keys):  # keys without frames
        yield keys[done], {p: Found() for p in engine.prompts}
        done += 1


def _join(parts: list[Found]) -> Found:
    out = Found()
    for part in parts:
        out.scores += part.scores
        out.boxes += part.boxes
        out.instances += part.instances
        out.masks += part.masks
        out.soft += part.soft
    return out


def _slice(found: Found, start: int, stop: int) -> Found:
    return Found(
        scores=found.scores[start:stop],
        boxes=found.boxes[start:stop],
        instances=found.instances[start:stop],
        masks=found.masks[start:stop],
        soft=found.soft[start:stop],
    )
