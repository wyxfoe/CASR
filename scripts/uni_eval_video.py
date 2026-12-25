"""Decode all four observations at each state, then verify the delivered H.264 frame by frame."""
from __future__ import annotations

from zipfile import ZipFile

import numpy as np

from casr_movie import AQUA, GREEN, AMBER, Movie, lines, tile, verify, write
from report_univtac import observation
from tacmind_rollout import checksum, require
from univtac_data import CAMERAS, TACTILE


def render(job, folder, dest, info, dist):
    dest.mkdir(parents=True, exist_ok=True)
    n = info["steps"]
    title = f'UniVTAC    /    {job["mode"].title()} {job["schema"]}    /    {job["variant"]}    /    Scene {info["scene"]}'
    output = dest / f'{job["job_id"]}_{info["scene"]}_{job["mode"]}.mp4'
    views = CAMERAS + TACTILE
    with ZipFile(folder / "rgb.zip") as source, Movie(output, fps=60) as movie:
        expected = {f"{i:04d}/{k}.jpg" for i in range(n+1) for k in views}
        require(len(source.infolist()) == len(expected) and set(source.namelist()) == expected, "video gaps")
        unique = {k: len({source.getinfo(f"{i:04d}/{k}.jpg").CRC for i in range(n+1)}) for k in views}
        require(all(unique[k] > 1 for k in CAMERAS), "static image sequence")
        for t in range(n+1):
            label = "Running" if t < n else "Success" if info["success"] else "Step limit"
            color = AQUA if t < n else GREEN if info["success"] else AMBER
            frames = [observation(source, t, k) for k in views]
            subtitle = (f'State {t:03d}    /    {t/60:.3f} s    /    {info["choice"]} → {info["goal"]}'
                        f'    /    {dist[t]*1000:.1f} mm to goal    /    {label}')
            header = lines(960, 68, [title, (subtitle, color)], 20)
            upper = np.hstack([tile(a, 480, 302, b) for a, b in zip(frames[:2], ("Head", "Wrist"))])
            lower = np.hstack([tile(a, 480, 272, b) for a, b in zip(frames[2:], ("Left tactile", "Right tactile"))])
            movie.frame(np.vstack([header, upper, lower]))
    receipt = dict(job=job, scene=info["scene"], source=checksum(folder / "rgb.zip"),
                   result=info["result_sha256"], unique_crc=unique, path="videos/" + output.name,
                   video=verify(output, n+1, 60, 100))
    write(output.with_suffix(".json"), receipt)
    return receipt
