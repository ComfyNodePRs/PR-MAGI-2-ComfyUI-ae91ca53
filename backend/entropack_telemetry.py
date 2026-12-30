"""Zero-overhead optional telemetry & what-if speedup simulator for EntroPack.

When ``show_simulations=False`` (default), no timers or reports run. When enabled,
records lightweight per-layer/per-step splits from the REAL current inference run
and projects concrete speedups (ping-pong H2D||decode, full RAM cache, compressed
VRAM cache, INT8+ConvRot-256 v2, lower bpp tier, REAP 50% pruning) as both an
ASCII console chart and a dependency-free SVG line chart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StepSnapshot:
    step_idx: int
    total_ms: float
    ssd_ms: float = 0.0
    h2d_ms: float = 0.0
    decode_ms: float = 0.0
    gemm_ms: float = 0.0
    other_ms: float = 0.0
    vram_hits: int = 0
    ram_hits: int = 0
    ssd_reads: int = 0
    ssd_bytes: int = 0
    h2d_bytes: int = 0


@dataclass
class SimulationPoint:
    name: str
    step_s: float
    total_steps_min: float
    speedup_vs_current: float
    note: str = ""


@dataclass
class EntroPackTelemetry:
    """Collects per-step timing splits when ``enabled=True``."""

    enabled: bool = False
    target_bpp: float = 2.3
    total_steps: int = 8
    moe_total_bytes: int = 0
    ram_available_bytes: int = 0
    vram_free_bytes: int = 0
    supports_int8_tc: bool = False
    ping_pong_enabled: bool = True
    steps: list[StepSnapshot] = field(default_factory=list)
    _cur: StepSnapshot | None = None

    def begin_step(self, step_idx: int) -> None:
        if not self.enabled:
            return
        self._cur = StepSnapshot(step_idx=step_idx, total_ms=0.0)

    def add(
        self,
        *,
        ssd_ms: float = 0.0,
        h2d_ms: float = 0.0,
        decode_ms: float = 0.0,
        gemm_ms: float = 0.0,
        ssd_bytes: int = 0,
        h2d_bytes: int = 0,
        vram_hits: int = 0,
        ram_hits: int = 0,
        ssd_reads: int = 0,
    ) -> None:
        if not self.enabled or self._cur is None:
            return
        c = self._cur
        c.ssd_ms += ssd_ms
        c.h2d_ms += h2d_ms
        c.decode_ms += decode_ms
        c.gemm_ms += gemm_ms
        c.ssd_bytes += ssd_bytes
        c.h2d_bytes += h2d_bytes
        c.vram_hits += vram_hits
        c.ram_hits += ram_hits
        c.ssd_reads += ssd_reads

    def end_step(self, total_ms: float) -> StepSnapshot | None:
        if not self.enabled or self._cur is None:
            return None
        c = self._cur
        c.total_ms = max(0.01, float(total_ms))
        known = c.ssd_ms + c.h2d_ms + c.decode_ms + c.gemm_ms
        c.other_ms = max(0.0, c.total_ms - known)
        self.steps.append(c)
        self._cur = None
        return c

    def latest(self) -> StepSnapshot | None:
        return self.steps[-1] if self.steps else None

    def simulate(self) -> list[SimulationPoint]:
        snap = self.latest()
        if snap is None:
            return []
        return simulate_speedups(
            snap,
            target_bpp=self.target_bpp,
            total_steps=self.total_steps,
            moe_total_bytes=self.moe_total_bytes,
            ram_available_bytes=self.ram_available_bytes,
            vram_free_bytes=self.vram_free_bytes,
            supports_int8_tc=self.supports_int8_tc,
            ping_pong_enabled=self.ping_pong_enabled,
        )

    def format_report(self, save_svg_path: str | Path | None = None) -> str:
        pts = self.simulate()
        if not pts:
            return "[MAGI2-EntroPack Sim] No steps recorded yet."
        txt = render_ascii_report(self.steps, pts, total_steps=self.total_steps)
        if save_svg_path is not None:
            p = Path(save_svg_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(render_svg_chart(self.steps, pts), encoding="utf-8")
            txt += f"\n[MAGI2-EntroPack Sim] SVG chart saved -> {p}"
        return txt


def simulate_speedups(
    snap: StepSnapshot,
    *,
    target_bpp: float = 2.3,
    total_steps: int = 8,
    moe_total_bytes: int = 0,
    ram_available_bytes: int = 0,
    vram_free_bytes: int = 0,
    supports_int8_tc: bool = False,
    ping_pong_enabled: bool = True,
) -> list[SimulationPoint]:
    """Project step time under realistic hardware/kernel upgrades using real timers."""
    cur_s = max(0.001, snap.total_ms / 1000.0)
    ssd_s = snap.ssd_ms / 1000.0
    h2d_s = snap.h2d_ms / 1000.0
    dec_s = snap.decode_ms / 1000.0
    gemm_s = snap.gemm_ms / 1000.0
    other_s = snap.other_ms / 1000.0

    def _pt(name: str, s: float, note: str = "") -> SimulationPoint:
        s = max(0.001, s)
        return SimulationPoint(
            name=name,
            step_s=round(s, 2),
            total_steps_min=round(s * total_steps / 60.0, 2),
            speedup_vs_current=round(cur_s / s, 2),
            note=note,
        )

    pts: list[SimulationPoint] = [_pt("Current (measured)", cur_s, f"SSD={ssd_s:.1f}s H2D={h2d_s:.1f}s dec={dec_s:.1f}s")]

    # 1. Ping-pong overlap (H2D || decode)
    if not ping_pong_enabled and (h2d_s > 0.0 and dec_s > 0.0):
        pp_io = max(h2d_s, dec_s)
        pts.append(_pt("+ Ping-Pong H2D||dec", ssd_s + pp_io + gemm_s + other_s, "copy_stream overlap"))
        base_io = pp_io
    else:
        base_io = max(h2d_s, dec_s) if ping_pong_enabled else (h2d_s + dec_s)

    # 2. Faster parallel SSD / NVMe (if currently < 3.5 GB/s)
    if ssd_s > 0.2 and snap.ssd_bytes > 0:
        cur_mb_s = (snap.ssd_bytes / 1e6) / max(1e-6, ssd_s)
        if cur_mb_s < 3500.0:
            ssd_fast = ssd_s * (cur_mb_s / 4600.0)
            pts.append(_pt("+ Parallel SSD (~4.6GB/s)", ssd_fast + base_io + gemm_s + other_s, f"from {cur_mb_s:.0f} MB/s"))

    # 3. Compressed VRAM cache (free VRAM minus 6 GiB activation headroom)
    if moe_total_bytes > 0 and vram_free_bytes > 8 * 1024**3:
        usable_v = max(0, vram_free_bytes - 6 * 1024**3)
        frac_v = min(0.95, usable_v / float(moe_total_bytes))
        pts.append(
            _pt(
                f"+ VRAM cache ({usable_v/1024**3:.0f}G)",
                ssd_s * (1.0 - frac_v) + base_io * (1.0 - frac_v * 0.85) + gemm_s + other_s,
                f"~{frac_v*100:.0f}% slabs on GPU",
            )
        )

    # 4. Full RAM cache (zero SSD reads)
    if ssd_s > 0.2:
        need_gb = moe_total_bytes / (1024**3) if moe_total_bytes > 0 else 0.0
        note = f"needs ~{need_gb:.0f}G RAM" if need_gb > 0 else "0ms SSD"
        pts.append(_pt("+ 100% RAM cache", base_io + gemm_s + other_s, note))

    # 5. INT8+ConvRot-256 v2 (measured ~2.39x on decode+GEMM on sm_80+)
    if supports_int8_tc and (dec_s + gemm_s) > 0.1:
        i8_dg = (dec_s + gemm_s) / 2.2
        pts.append(_pt("+ INT8+ConvRot v2", ssd_s + max(h2d_s, i8_dg) + other_s, "sm_80+ Tensor Cores"))
        if ssd_s > 0.2:
            pts.append(_pt("+ RAM + INT8 v2", max(h2d_s, i8_dg) + other_s, "best non-pruned"))

    # 6. Lower bpp tier (e.g. -> 2.3b or -> 2.0b)
    if target_bpp > 2.4:
        ratio = 2.3 / target_bpp
        pts.append(_pt("Tier -> 2.3b", (ssd_s + base_io) * ratio + gemm_s + other_s, f"size x{ratio:.2f}"))
    elif target_bpp > 2.05:
        ratio = 2.0 / target_bpp
        pts.append(_pt("Tier -> 2.0b", (ssd_s + base_io) * ratio + gemm_s + other_s, f"size x{ratio:.2f}"))

    # 7. REAP 50% pruning (halves MoE bytes + routed work)
    reap_s = (ssd_s + base_io + gemm_s) * 0.5 + other_s
    pts.append(_pt("+ REAP 50% prune", reap_s, "fits smaller RAM"))

    return pts


def render_ascii_report(
    steps: list[StepSnapshot],
    sims: list[SimulationPoint],
    *,
    total_steps: int = 8,
    bar_width: int = 28,
) -> str:
    lines = ["=== MAGI-2 EntroPack Live Speedup Simulations ==="]
    if len(steps) >= 1:
        seq = " -> ".join(f"S{s.step_idx}:{s.total_ms/1000:.1f}s" for s in steps[-8:])
        lines.append(f"Observed steps: {seq}")
    max_s = max(p.step_s for p in sims)
    for p in sims:
        n = max(1, int(round((p.step_s / max_s) * bar_width)))
        bar = "#" * n + "." * (bar_width - n)
        lines.append(
            f"  {p.name:<26s} |{bar}| {p.step_s:6.2f}s/step ({p.total_steps_min:5.2f}m/{total_steps}st) "
            f"{p.speedup_vs_current:4.2f}x  {p.note}"
        )
    return "\n".join(lines)


def render_svg_chart(steps: list[StepSnapshot], sims: list[SimulationPoint]) -> str:
    """Pure stdlib SVG line + projection chart (zero external deps)."""
    w, h = 860, 360
    pad_l, pad_r, pad_t, pad_b = 70, 30, 42, 84
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    max_y = max([p.step_s for p in sims] + [s.total_ms / 1000.0 for s in steps] + [1.0]) * 1.12

    def _x(i: int, n: int) -> float:
        return pad_l + (pw * i / max(1, n - 1))

    def _y(val: float) -> float:
        return pad_t + ph * (1.0 - max(0.0, val) / max_y)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'style="background:#0f172a;font-family:monospace">',
        '<text x="70" y="26" fill="#e2e8f0" font-size="15" font-weight="bold">'
        'MAGI-2 EntroPack — Measured vs Simulated Step Time (s/step, lower is faster)</text>',
    ]
    for g in range(5):
        gy = pad_t + ph * g / 4
        gv = max_y * (1 - g / 4)
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w-pad_r}" y2="{gy:.1f}" stroke="#334155" stroke-dasharray="4,4"/>')
        parts.append(f'<text x="{pad_l-8}" y="{gy+4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{gv:.1f}s</text>')

    if sims:
        coords = " ".join(f"{_x(i, len(sims)):.1f},{_y(p.step_s):.1f}" for i, p in enumerate(sims))
        parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="3" points="{coords}"/>')
        for i, p in enumerate(sims):
            cx, cy = _x(i, len(sims)), _y(p.step_s)
            color = "#f97316" if i == 0 else "#22c55e"
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{color}"/>')
            parts.append(f'<text x="{cx:.1f}" y="{cy-10:.1f}" fill="#f8fafc" font-size="11" text-anchor="middle">{p.step_s:.1f}s ({p.speedup_vs_current:.1f}x)</text>')
            short = p.name[:18]
            parts.append(
                f'<text x="{cx:.1f}" y="{h-pad_b+18}" fill="#cbd5e1" font-size="10" '
                f'text-anchor="end" transform="rotate(-24 {cx:.1f},{h-pad_b+18})">{short}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)
