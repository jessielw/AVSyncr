"""Side-by-side frame comparison of a reference and donor video for spot checks.

Set the two paths, then open this script in vsview:

    $env:AVSYNCR_REFERENCE = "D:\\path\\to\\remux.mkv"
    $env:AVSYNCR_DONOR = "D:\\path\\to\\web.mkv"
    uv run --extra compare vsview tools/compare.vpy

With vspipe, pass them as arguments instead: -a reference=... -a donor=...
"""
import os

import vapoursynth as vs
from vsview import set_output

core = vs.core


def source_path(name: str) -> str:
    path = globals().get(name) or os.environ.get(f"AVSYNCR_{name.upper()}")
    if not path:
        raise ValueError(f"Set AVSYNCR_{name.upper()} or pass -a {name}=PATH")
    return path


def labeled(path: str, label: str) -> vs.VideoNode:
    clip = core.bs.VideoSource(path).std.SetFrameProps(_Matrix=1, _Transfer=1, _Primaries=1)
    set_output(clip, label)
    return clip.text.FrameNum(alignment=7).text.Text(label, alignment=9)


reference = labeled(source_path("reference"), "Reference")
donor = labeled(source_path("donor"), "Donor")

# Limit the comparison views to the common length.
length = min(reference.num_frames, donor.num_frames)
set_output(core.std.Interleave([reference[:length], donor[:length]]), "Interleaved")
set_output(core.std.StackHorizontal([reference[:length], donor[:length]]), "Side-by-side")
