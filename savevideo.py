"""Save Video (ffmpeg): SaveVideo's mp4 written through an ffmpeg subprocess.

Stock SaveVideo converts, colour-converts and encodes frame by frame in the ComfyUI process (PyAV, x264 preset medium).
Here the frames go to ffmpeg's stdin as rgb24 in chunks, so the float->uint8 conversion overlaps the encode and
ffmpeg's threaded swscale/x264 does the rest. Same file layout as SaveVideo: H.264
yuv420p BT.709 limited range tagged sRGB, AAC audio, the prompt/workflow JSON as mp4 tags, faststart. Videos that are
not 8-bit sRGB tensors without alpha (loaded files, HDR, 10-bit, alpha), or a box without ffmpeg, use stock save_to.
"""
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import time

import torch

import folder_paths
from comfy.cli_args import args
from comfy_api.latest._input_impl.video_types import VideoFromComponents

ENCODERS = {
    "x264 fast": ["-c:v", "libx264", "-preset", "fast"],
    "x264 medium": ["-c:v", "libx264", "-preset", "medium"],
    "x264 veryfast": ["-c:v", "libx264", "-preset", "veryfast"],
}
# h264_vaapi was tried: 1.4 s for 241 frames alone, but 25-28 s inside ComfyUI with the models in VRAM
CHUNK = 16  # frames per stdin write
COLOR = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-color_range", "tv"]
TO_YUV = "scale=out_color_matrix=bt709:out_range=tv"   # stock reformat: BT.709 matrix, limited range


def _ffmetadata(metadata):
    def esc(s):
        for c in "\\=;#\n":
            s = s.replace(c, "\\" + c)
        return s
    lines = [";FFMETADATA1"]
    for k, v in metadata.items():
        lines.append(f"{esc(k)}={esc(v if isinstance(v, str) else json.dumps(v))}")
    return "\n".join(lines) + "\n"


def _write_ffmpeg(video, path, encoder, crf, metadata):
    c = video.get_components()
    images = c.images
    T, H, W = images.shape[0], images.shape[1], images.shape[2]
    fps = c.frame_rate
    t_cpu = time.time()
    images = images.cpu()
    t_cpu = time.time() - t_cpu
    # VAE decodes arrive as [T,H,W,C] views over channels-first memory ([C,T,H,W]). Reading that in [T,H,W,C] order
    # (rgb24) is slow, so such tensors go to ffmpeg as planar gbrp, which reads whole planes.
    planar = images.stride(3) > images.stride(2)
    with tempfile.TemporaryDirectory(prefix="h3sv-") as tmp:
        inputs, maps = ["-f", "rawvideo", "-pix_fmt", "gbrp" if planar else "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"], ["-map", "0:v"]
        n_in = 1
        if c.audio:
            sr = int(c.audio["sample_rate"])
            wave = c.audio["waveform"][0, :, :math.ceil(sr / float(fps) * T)]   # trimmed to the video, as stock
            wave.float().t().contiguous().cpu().numpy().tofile(os.path.join(tmp, "a.f32"))
            inputs += ["-f", "f32le", "-ar", str(sr), "-ac", str(wave.shape[0]), "-i", os.path.join(tmp, "a.f32")]
            maps += ["-map", f"{n_in}:a"]
            n_in += 1
        if metadata:
            with open(os.path.join(tmp, "meta.txt"), "w", encoding="utf-8") as f:
                f.write(_ffmetadata(metadata))
            inputs += ["-i", os.path.join(tmp, "meta.txt")]
            maps += ["-map_metadata", str(n_in)]
        cmd = ["ffmpeg", "-y", "-v", "error", *inputs, *maps, "-vf", f"{TO_YUV},format=yuv420p", *ENCODERS[encoder],
               "-crf", f"{crf:g}", *COLOR,
               "-c:a", "aac", "-b:a", "128k", "-movflags", "use_metadata_tags+faststart", path]
        t0 = time.time()
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        t_conv = t_write = 0.0
        try:
            # preallocated buffers: fresh multi-100 MB temporaries per chunk cost more in page faults than the math
            shape = (CHUNK, 3, H, W) if planar else (CHUNK, H, W, 3)
            fbuf, ubuf = torch.empty(shape), torch.empty(shape, dtype=torch.uint8)
            for i in range(0, T, CHUNK):
                t1 = time.time()
                n = min(CHUNK, T - i)
                # stock: (frame * 255).clamp(0, 255).byte(), i.e. truncation (copy_ to uint8 truncates as well)
                if planar:
                    for k, ch in enumerate((1, 2, 0)):   # gbrp plane order; each source plane is contiguous
                        torch.mul(images[i:i + n, :, :, ch], 255, out=fbuf[:n, k])
                else:
                    torch.mul(images[i:i + n], 255, out=fbuf[:n])
                ubuf[:n].copy_(fbuf[:n].clamp_(0, 255))
                buf = memoryview(ubuf[:n].numpy()).cast("B")
                t2 = time.time()
                p.stdin.write(buf)
                t_conv, t_write = t_conv + t2 - t1, t_write + time.time() - t2
            p.stdin.close()
        except BrokenPipeError:
            pass
        err = p.stderr.read().decode(errors="replace")
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err.strip()[-2000:]}")
        logging.info("[h3accel] Save Video (ffmpeg): %d frames %s, %.2f s (convert %.2f, pipe wait %.2f, finish %.2f), "
                     "to cpu %.2f, strides %s", T, encoder, time.time() - t0, t_conv, t_write,
                     time.time() - t0 - t_conv - t_write, t_cpu, images.stride())


class SaveVideoFFmpeg:
    DESCRIPTION = ("Save Video with the encode in an ffmpeg subprocess: about 2x faster than Save Video at the same "
                   "quality with x264 fast, faster still with veryfast (~0.6 dB lower). Same mp4 layout and embedded "
                   "workflow. Videos that are not 8-bit sRGB images (loaded files, HDR, 10-bit, alpha) are saved by "
                   "the stock path.")
    CATEGORY = "h3accel"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "save"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",),
                             "filename_prefix": ("STRING", {"default": "video/ComfyUI"}),
                             "encoder": (list(ENCODERS), {"default": "x264 fast",
                                                          "tooltip": "x264 fast: same quality as Save Video. "
                                                                     "veryfast: faster, slightly softer."}),
                             "crf": ("FLOAT", {"default": 18.0, "min": 0.0, "max": 51.0, "step": 1.0,
                                               "tooltip": "Lower = higher quality, larger file."})},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    def save(self, video, filename_prefix, encoder, crf, prompt=None, extra_pnginfo=None):
        t_start = time.time()
        width, height = video.get_dimensions()
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), width, height)
        metadata = None
        if not args.disable_metadata:
            metadata = dict(extra_pnginfo or {})
            if prompt is not None:
                metadata["prompt"] = prompt
            metadata = metadata or None
        file = f"{filename}_{counter:05}_.mp4"
        path = os.path.join(folder, file)
        fast = (isinstance(video, VideoFromComponents) and shutil.which("ffmpeg") and video.get_bit_depth() == 8
                and video.get_color_space() == "sRGB" and video.get_components().alpha is None
                and video.get_components().images.shape[-1] == 3 and width % 2 == 0 and height % 2 == 0)
        if fast:
            t_pre = time.time() - t_start
            _write_ffmpeg(video, path, encoder, crf, metadata)
            logging.info("[h3accel] Save Video (ffmpeg): node %.2f s (before encode %.2f s)", time.time() - t_start, t_pre)
        else:
            logging.info("[h3accel] Save Video (ffmpeg): stock save path for this video")
            video.save_to(path, metadata=metadata)   # as SaveVideo's auto encoding
        return {"ui": {"images": [{"filename": file, "subfolder": subfolder, "type": "output"}], "animated": (True,)},
                "result": (video,)}
