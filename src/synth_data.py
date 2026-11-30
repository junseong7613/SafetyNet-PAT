"""Physics-grounded synthetic microscopy clip generator for Route A+B+C training (Cycle 2)."""

from __future__ import annotations

from typing import Dict, List, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.features import WORK_SIZE, extract_route_abc_features


CLASS_NAMES = ["clean", "debris", "bacteria", "yeast", "fungi"]


def _make_background(
    h: int, w: int, rng: np.random.Generator
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Generate realistic phenol-red brightfield, phase-contrast, and oblique illumination bases."""
    mode_p = rng.random()
    if mode_p < 0.42:
        # Phenol-red DMEM/RPMI culture media (pinkish / dusty-rose / salmon-beige in BGR)
        base_r = rng.uniform(180.0, 225.0)
        base_g = base_r - rng.uniform(25.0, 60.0)
        base_b = base_r - rng.uniform(10.0, 45.0)
        bg = np.empty((h, w, 3), dtype=np.float32)
        bg[..., 0] = base_b
        bg[..., 1] = base_g
        bg[..., 2] = base_r
        polarity = 1.0
        tint = np.array([base_b, base_g, base_r], dtype=np.float32)
    elif mode_p < 0.78:
        # Neutral phase-contrast gray / cool-gray
        base_val = rng.uniform(115.0, 190.0)
        tint = np.array(
            [rng.uniform(-10, 10), rng.uniform(-8, 10), rng.uniform(-8, 14)],
            dtype=np.float32,
        )
        bg = np.full((h, w, 3), base_val, dtype=np.float32) + tint[None, None, :]
        polarity = 1.0 if rng.random() < 0.8 else -1.0
    elif mode_p < 0.93:
        # Warm yellow/ivory brightfield
        base_val = rng.uniform(165.0, 225.0)
        tint = np.array(
            [rng.uniform(-22, 4), rng.uniform(-8, 12), rng.uniform(0, 20)],
            dtype=np.float32,
        )
        bg = np.full((h, w, 3), base_val, dtype=np.float32) + tint[None, None, :]
        polarity = -1.0 if rng.random() < 0.5 else 1.0
    else:
        # Darker oblique / low-light phase contrast
        base_val = rng.uniform(65.0, 115.0)
        tint = np.array(
            [rng.uniform(-8, 8), rng.uniform(-8, 8), rng.uniform(-8, 8)],
            dtype=np.float32,
        )
        bg = np.full((h, w, 3), base_val, dtype=np.float32) + tint[None, None, :]
        polarity = 1.0

    # Subtle low-frequency optical background unevenness
    small = rng.normal(0.0, rng.uniform(1.5, 6.0), size=(h // 8, w // 8)).astype(np.float32)
    tex = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    bg += tex[..., None]
    return bg, polarity, tint


def _make_sensor_vignette(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Fixed-in-camera uneven illumination (vignetting + linear illumination tilt)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = rng.uniform(0.35, 0.65) * w
    cy = rng.uniform(0.35, 0.65) * h
    dist2 = ((xx - cx) / (0.65 * w)) ** 2 + ((yy - cy) / (0.65 * h)) ** 2
    vig_strength = rng.uniform(0.03, 0.20)
    tilt_x = rng.uniform(-0.07, 0.07) * ((xx / w) - 0.5)
    tilt_y = rng.uniform(-0.07, 0.07) * ((yy / h) - 0.5)
    illum = 1.0 - vig_strength * dist2 + tilt_x + tilt_y
    return np.clip(illum, 0.68, 1.18).astype(np.float32)


def _draw_mammalian_cells(
    canvas: np.ndarray,
    polarity: float,
    rng: np.random.Generator,
) -> None:
    """Draw diverse adherent (crisp phase-ring ovals, epithelial, fibroblast) or round host cells."""
    h, w = canvas.shape[:2]
    style = rng.choice(["crisp_oval", "epithelial", "fibroblast", "round", "mixed"], p=[0.38, 0.22, 0.18, 0.10, 0.12])
    confluency = rng.uniform(0.12, 0.80)
    area = h * w
    mean_cell_r = rng.uniform(13.0, 26.0)

    if style == "crisp_oval":
        # Inverted phase-contrast adherent cells: crisp bright white oval outline + subtly darker body
        n_cells = int(rng.integers(8, 32))
        body_layer = np.zeros((h, w), dtype=np.float32)
        rim_layer = np.zeros((h, w), dtype=np.float32)
        for _ in range(n_cells):
            cx = int(rng.uniform(8, w - 8))
            cy = int(rng.uniform(8, h - 8))
            ax1 = int(rng.uniform(10.0, 26.0))
            ax2 = int(ax1 * rng.uniform(0.42, 0.92))
            ang = rng.uniform(0, 180)
            body_delta = rng.uniform(-16.0, -4.0)
            rim_val = rng.uniform(35.0, 75.0)
            cv2.ellipse(body_layer, (cx, cy), (ax1, ax2), ang, 0, 360, float(body_delta), -1, cv2.LINE_AA)
            cv2.ellipse(rim_layer, (cx, cy), (ax1, ax2), ang, 0, 360, float(rim_val), int(rng.choice([1, 2, 2])), cv2.LINE_AA)
            # Subtle nucleus occasionally
            if rng.random() < 0.45:
                nr = max(3, int(min(ax1, ax2) * 0.38))
                cv2.circle(body_layer, (cx, cy), nr, float(body_delta * 1.2), -1, cv2.LINE_AA)
        body_layer = cv2.GaussianBlur(body_layer, (0, 0), rng.uniform(0.6, 1.4))
        rim_layer = cv2.GaussianBlur(rim_layer, (0, 0), rng.uniform(0.4, 0.9))
        canvas += (body_layer + rim_layer)[..., None]
        return

    n_cells = int(np.clip(confluency * area / (np.pi * mean_cell_r * mean_cell_r), 8, 110))
    layer = np.zeros((h, w), dtype=np.float32)
    halo_layer = np.zeros((h, w), dtype=np.float32)

    for _ in range(n_cells):
        cx = rng.uniform(0, w)
        cy = rng.uniform(0, h)
        r = rng.uniform(0.7, 1.35) * mean_cell_r
        cell_type = style
        if style == "mixed":
            cell_type = rng.choice(["epithelial", "fibroblast", "round"])

        if cell_type == "fibroblast":
            ax1 = int(max(8, r * rng.uniform(1.2, 2.3)))
            ax2 = int(max(4, r * rng.uniform(0.32, 0.60)))
            ang = rng.uniform(0, 180)
            body_delta = rng.uniform(-16.0, -5.0)
            cv2.ellipse(layer, (int(cx), int(cy)), (ax1, ax2), ang, 0, 360, float(body_delta), -1)
            cv2.ellipse(
                halo_layer,
                (int(cx), int(cy)),
                (ax1 + 1, ax2 + 1),
                ang,
                0,
                360,
                float(polarity * rng.uniform(10.0, 28.0)),
                int(rng.integers(1, 3)),
            )
            nr = max(3, int(ax2 * 0.65))
            cv2.circle(layer, (int(cx), int(cy)), nr, float(body_delta * 1.35), -1)
        elif cell_type == "epithelial":
            n_verts = int(rng.integers(5, 9))
            angles = np.sort(rng.uniform(0, 2 * np.pi, size=n_verts))
            radii = r * rng.uniform(0.7, 1.15, size=n_verts)
            pts = np.stack(
                [cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=-1
            ).astype(np.int32)
            body_delta = rng.uniform(-15.0, -4.0)
            cv2.fillPoly(layer, [pts], float(body_delta))
            cv2.polylines(
                halo_layer,
                [pts],
                True,
                float(polarity * rng.uniform(10.0, 26.0)),
                int(rng.integers(1, 3)),
            )
            nr = max(4, int(r * rng.uniform(0.28, 0.42)))
            nx = int(cx + rng.uniform(-r * 0.15, r * 0.15))
            ny = int(cy + rng.uniform(-r * 0.15, r * 0.15))
            cv2.circle(layer, (nx, ny), nr, float(body_delta * 1.4), -1)
            cv2.circle(layer, (nx, ny), max(1, nr // 3), float(body_delta * 1.8), -1)
        else:
            rr = int(max(7, r * rng.uniform(0.55, 0.95)))
            cv2.circle(layer, (int(cx), int(cy)), rr, float(rng.uniform(-18.0, -6.0)), -1)
            cv2.circle(
                halo_layer,
                (int(cx), int(cy)),
                rr + 1,
                float(polarity * rng.uniform(20.0, 46.0)),
                int(rng.integers(2, 4)),
            )

    layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(1.2, 2.6))
    halo_layer = cv2.GaussianBlur(halo_layer, (0, 0), rng.uniform(0.8, 1.8))

    # Occasional mitotic rounded cells (bright phase-contrast ring, normal biology)
    n_mitotic = int(rng.integers(0, 5))
    for _ in range(n_mitotic):
        mx = int(rng.uniform(12, w - 12))
        my = int(rng.uniform(12, h - 12))
        mr = int(rng.integers(7, 14))
        cv2.circle(layer, (mx, my), mr, float(rng.uniform(-22.0, -8.0)), -1)
        cv2.circle(halo_layer, (mx, my), mr + 2, float(polarity * rng.uniform(25.0, 50.0)), 2)

    canvas += (layer + halo_layer)[..., None]


def _draw_stationary_debris(
    canvas: np.ndarray,
    polarity: float,
    rng: np.random.Generator,
    intensity_level: str = "hard",
) -> List[Dict]:
    """
    Draw realistic stationary cell debris:
    - Solitary jagged/polygonal dead cell fragments (amorphous, NOT clean figure-8 budding pairs)
    - Scattered stationary tiny specks/precipitates (moving ONLY with stage drift, NOT Brownian)
    - Irregular amorphous smudges & occasional large air bubbles
    - Optional 1-3 slow coherently drifting dead floaters
    """
    h, w = canvas.shape[:2]
    layer = np.zeros((h, w), dtype=np.float32)

    if intensity_level == "hard":
        n_fragments = int(rng.integers(4, 20))
        n_specks = int(rng.integers(18, 130))
    else:
        n_fragments = int(rng.integers(0, 5))
        n_specks = int(rng.integers(0, 20))

    # 1) Irregular jagged/angular polygonal dead-cell debris fragments (single amorphous pieces)
    for _ in range(n_fragments):
        cx = rng.uniform(12, w - 12)
        cy = rng.uniform(12, h - 12)
        n_verts = int(rng.integers(5, 11))
        angles = np.sort(rng.uniform(0, 2 * np.pi, size=n_verts))
        base_r = rng.uniform(3.5, 11.0)
        # Highly irregular spiky/jagged radii distinguish amorphous debris from smooth round budding yeast
        radii = base_r * rng.uniform(0.35, 1.35, size=n_verts)
        pts = np.stack(
            [cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=-1
        ).astype(np.int32)
        dark_val = rng.uniform(-75.0, -24.0)
        cv2.fillPoly(layer, [pts], float(dark_val))
        if rng.random() < 0.45:
            bright_val = rng.uniform(14.0, 38.0) * (1.0 if polarity > 0 else 0.5)
            cv2.polylines(layer, [pts], True, float(bright_val), 1)

    # 2) Tiny solitary stationary specks / precipitates / dust (CRITICAL hard neg for Route B vs C!)
    # Enforce minimum spacing so random specks don't accidentally form smooth tangent budding doublets
    placed_specks: List[Tuple[int, int]] = []
    for _ in range(n_specks):
        sx = int(rng.uniform(6, w - 6))
        sy = int(rng.uniform(6, h - 6))
        # Avoid placing two tiny dots right next to each other like a figure-8 yeast bud
        too_close = False
        for px, py in placed_specks[-25:]:
            if (sx - px) ** 2 + (sy - py) ** 2 < 49:  # < 7 px
                too_close = True
                break
        if too_close:
            continue
        placed_specks.append((sx, sy))
        sr = int(rng.choice([1, 1, 1, 2, 2]))
        if rng.random() < 0.72:
            val = rng.uniform(-85.0, -28.0)
            cv2.circle(layer, (sx, sy), sr, float(val), -1)
            if rng.random() < 0.40:
                cv2.circle(layer, (sx, sy), sr + 1, float(rng.uniform(15.0, 38.0)), 1)
        else:
            val = rng.uniform(30.0, 75.0)
            cv2.circle(layer, (sx, sy), sr, float(val), -1)

    # 3) Occasional large smooth air bubble (distinctive large ring)
    if intensity_level == "hard" and rng.random() < 0.25:
        bx = int(rng.uniform(25, w - 25))
        by = int(rng.uniform(25, h - 25))
        br = int(rng.integers(14, 34))
        cv2.circle(layer, (bx, by), br, float(rng.uniform(-70.0, -38.0)), 2, cv2.LINE_AA)
        cv2.circle(layer, (bx, by), max(2, br - 3), float(rng.uniform(25.0, 50.0)), 2, cv2.LINE_AA)

    layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.45, 1.05))
    canvas += layer[..., None]

    # 4) Optional slow coherent bulk-drifting dead floaters (rigid slow drift, NOT Brownian!)
    floaters: List[Dict] = []
    if intensity_level == "hard" and rng.random() < 0.35:
        n_float = int(rng.integers(1, 4))
        drift_ang = rng.uniform(0, 2 * np.pi)
        drift_spd = rng.uniform(0.15, 0.50)
        vx, vy = drift_spd * np.cos(drift_ang), drift_spd * np.sin(drift_ang)
        for _ in range(n_float):
            floaters.append(
                {
                    "x": rng.uniform(20, w - 20),
                    "y": rng.uniform(20, h - 20),
                    "vx": vx,
                    "vy": vy,
                    "r": int(rng.integers(5, 11)),
                    "dark": float(rng.uniform(-65.0, -30.0)),
                    "halo": float(rng.uniform(15.0, 35.0)),
                }
            )
    return floaters


def _simulate_bacteria(
    h: int, w: int, t_len: int, rng: np.random.Generator
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Generate T frames of motile bacteria (cocci / rods / chains) undergoing
    independent Brownian jiggling or active run-and-tumble swimming,
    including ultra-early sparse 1px diffuse bacterial contamination.
    """
    regime = rng.choice(
        ["ultra_sparse_1px", "sparse_local", "sparse_diffuse", "medium", "heavy"],
        p=[0.35, 0.18, 0.20, 0.17, 0.10],
    )
    morph = "cocci" if regime == "ultra_sparse_1px" else rng.choice(["cocci", "bacilli", "mixed"])

    if regime == "ultra_sparse_1px":
        n_bact = int(rng.integers(8, 26))
        patch_cx = patch_cy = patch_rad = -1.0
    elif regime == "sparse_local":
        n_bact = int(rng.integers(10, 35))
        patch_cx = rng.uniform(w * 0.2, w * 0.8)
        patch_cy = rng.uniform(h * 0.2, h * 0.8)
        patch_rad = rng.uniform(25.0, 65.0)
    elif regime == "sparse_diffuse":
        n_bact = int(rng.integers(18, 55))
        patch_cx = patch_cy = patch_rad = -1.0
    elif regime == "medium":
        n_bact = int(rng.integers(60, 200))
        patch_cx = patch_cy = patch_rad = -1.0
    else:
        n_bact = int(rng.integers(220, 650))
        patch_cx = patch_cy = patch_rad = -1.0

    motility = rng.choice(["brownian", "swimming", "mixed"])
    if regime == "ultra_sparse_1px":
        step_scale = rng.uniform(1.2, 4.2)
    else:
        step_scale = rng.uniform(1.3, 4.8) if motility != "swimming" else rng.uniform(2.0, 6.5)

    if patch_rad > 0:
        ang = rng.uniform(0, 2 * np.pi, size=n_bact)
        rad = patch_rad * np.sqrt(rng.uniform(0, 1, size=n_bact))
        xs = np.clip(patch_cx + rad * np.cos(ang), 8, w - 8)
        ys = np.clip(patch_cy + rad * np.sin(ang), 8, h - 8)
    else:
        xs = rng.uniform(8, w - 8, size=n_bact)
        ys = rng.uniform(8, h - 8, size=n_bact)

    headings = rng.uniform(0, 2 * np.pi, size=n_bact)
    speeds = rng.uniform(0.6, 1.4, size=n_bact) * step_scale
    is_dark = True if (regime == "ultra_sparse_1px" and rng.random() < 0.88) else (rng.random() < 0.72)
    contrast = rng.uniform(-90.0, -35.0) if is_dark else rng.uniform(35.0, 85.0)
    has_halo = (rng.random() < 0.25) if regime == "ultra_sparse_1px" else (rng.random() < 0.50)
    halo_val = -contrast * rng.uniform(0.25, 0.55)
    rod_len = rng.uniform(2.5, 6.5)

    overlays = []
    mask = np.zeros((h, w), dtype=np.float32)
    blur_sig = rng.uniform(0.25, 0.60) if regime == "ultra_sparse_1px" else rng.uniform(0.35, 0.85)

    for _ in range(t_len):
        ov = np.zeros((h, w), dtype=np.float32)
        for i in range(n_bact):
            x, y = int(round(xs[i])), int(round(ys[i]))
            if not (2 <= x < w - 2 and 2 <= y < h - 2):
                continue

            b_type = morph
            if morph == "mixed":
                b_type = "cocci" if (i % 2 == 0) else "bacilli"

            if b_type == "cocci":
                if regime == "ultra_sparse_1px":
                    r = 1
                else:
                    r = 1 if rng.random() < 0.65 else 2
                if has_halo:
                    cv2.circle(ov, (x, y), r + 1, float(halo_val), 1)
                cv2.circle(ov, (x, y), r, float(contrast), -1)
                cv2.circle(mask, (x, y), max(5, r + 4), 1.0, -1)
            else:
                ang_i = headings[i]
                dx = 0.5 * rod_len * np.cos(ang_i)
                dy = 0.5 * rod_len * np.sin(ang_i)
                p1 = (int(round(x - dx)), int(round(y - dy)))
                p2 = (int(round(x + dx)), int(round(y + dy)))
                if has_halo:
                    cv2.line(ov, p1, p2, float(halo_val), 3, cv2.LINE_AA)
                cv2.line(ov, p1, p2, float(contrast), 1, cv2.LINE_AA)
                cv2.line(mask, p1, p2, 1.0, 6)

        ov = cv2.GaussianBlur(ov, (0, 0), blur_sig)
        overlays.append(ov)

        if motility == "brownian":
            rand_ang = rng.uniform(0, 2 * np.pi, size=n_bact)
            step = rng.normal(loc=speeds, scale=0.35 * speeds)
            xs = np.clip(xs + step * np.cos(rand_ang), 4, w - 4)
            ys = np.clip(ys + step * np.sin(rand_ang), 4, h - 4)
            headings = rng.uniform(0, 2 * np.pi, size=n_bact)
        elif motility == "swimming":
            tumble = rng.random(size=n_bact) < 0.25
            headings = np.where(
                tumble,
                rng.uniform(0, 2 * np.pi, size=n_bact),
                headings + rng.normal(0, 0.45, size=n_bact),
            )
            xs = np.clip(xs + speeds * np.cos(headings), 4, w - 4)
            ys = np.clip(ys + speeds * np.sin(headings), 4, h - 4)
        else:
            half = n_bact // 2
            rand_ang = rng.uniform(0, 2 * np.pi, size=half)
            xs[:half] = np.clip(xs[:half] + speeds[:half] * np.cos(rand_ang), 4, w - 4)
            ys[:half] = np.clip(ys[:half] + speeds[:half] * np.sin(rand_ang), 4, h - 4)
            headings[half:] += rng.normal(0, 0.5, size=n_bact - half)
            xs[half:] = np.clip(xs[half:] + speeds[half:] * np.cos(headings[half:]), 4, w - 4)
            ys[half:] = np.clip(ys[half:] + speeds[half:] * np.sin(headings[half:]), 4, h - 4)

    mask = np.clip(cv2.GaussianBlur(mask, (0, 0), 2.5), 0.0, 1.0)
    return overlays, mask


def _simulate_yeast(
    h: int, w: int, t_len: int, polarity: float, rng: np.random.Generator
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Generate budding yeast across BOTH brightfield (dark crisp figure-8 doublets without bright halo)
    and phase-contrast (bright haloed budding pairs/clusters/chains).
    """
    # 65% dark un-haloed brightfield/phenol-red budding yeast; 35% bright-haloed phase-contrast yeast
    use_halo = rng.random() < 0.35
    wobble_amp = rng.uniform(0.0, 0.65) if rng.random() < 0.45 else 0.0

    if not use_halo:
        core_val = rng.uniform(-85.0, -35.0)
        halo_val = 0.0
        style = rng.choice(["scattered_buds", "scattered_buds", "small_clusters", "chain"])
    else:
        halo_sign = 1.0 if (polarity > 0 or rng.random() < 0.7) else -1.0
        core_val = rng.uniform(-65.0, -25.0) if halo_sign > 0 else rng.uniform(25.0, 55.0)
        halo_val = halo_sign * rng.uniform(28.0, 62.0)
        style = rng.choice(["scattered_buds", "budding_pairs", "cluster", "chain"])

    cells = []
    if style == "scattered_buds":
        # Scattered dark budding pairs (mother circle + attached smaller daughter bud = figure-8)
        # Include sparse early-stage (3-8 pairs) as well as denser (8-20 pairs)
        n_pairs = int(rng.integers(3, 18))
        for _ in range(n_pairs):
            px = rng.uniform(16, w - 16)
            py = rng.uniform(16, h - 16)
            rx = rng.uniform(2.4, 5.2)
            ry = rx * rng.uniform(0.80, 1.0)
            ang = rng.uniform(0, 2 * np.pi)
            cells.append((px, py, rx, ry, np.degrees(ang)))
            # Daughter bud attached at neck (figure-8 / snowman geometry)
            br = rx * rng.uniform(0.48, 0.78)
            dist = rx + br * rng.uniform(0.65, 0.92)
            bx = np.clip(px + dist * np.cos(ang), 8, w - 8)
            by = np.clip(py + dist * np.sin(ang), 8, h - 8)
            cells.append((bx, by, br, br * rng.uniform(0.85, 1.0), np.degrees(ang)))
            # Occasional 3rd bud (triple chain / mini-cluster)
            if rng.random() < 0.25:
                ang2 = ang + rng.uniform(-1.3, 1.3)
                br2 = br * rng.uniform(0.65, 0.95)
                bx2 = np.clip(bx + (br + br2 * 0.75) * np.cos(ang2), 8, w - 8)
                by2 = np.clip(by + (br + br2 * 0.75) * np.sin(ang2), 8, h - 8)
                cells.append((bx2, by2, br2, br2 * 0.9, np.degrees(ang2)))
    elif style == "small_clusters":
        n_colonies = int(rng.integers(2, 7))
        for _ in range(n_colonies):
            cx = rng.uniform(22, w - 22)
            cy = rng.uniform(22, h - 22)
            n_units = int(rng.integers(2, 6))
            for _ in range(n_units):
                px = np.clip(cx + rng.normal(0, 10), 10, w - 10)
                py = np.clip(cy + rng.normal(0, 10), 10, h - 10)
                rx = rng.uniform(2.8, 5.2)
                ry = rx * rng.uniform(0.82, 1.0)
                ang = rng.uniform(0, 2 * np.pi)
                cells.append((px, py, rx, ry, np.degrees(ang)))
                br = rx * rng.uniform(0.50, 0.75)
                bx = np.clip(px + (rx + br * 0.75) * np.cos(ang), 8, w - 8)
                by = np.clip(py + (rx + br * 0.75) * np.sin(ang), 8, h - 8)
                cells.append((bx, by, br, br * 0.9, np.degrees(ang)))
    elif style == "chain":
        n_chains = int(rng.integers(2, 5))
        for _ in range(n_chains):
            px = rng.uniform(24, w - 24)
            py = rng.uniform(24, h - 24)
            ang = rng.uniform(0, 2 * np.pi)
            n_units = int(rng.integers(3, 9))
            for _ in range(n_units):
                rx = rng.uniform(2.8, 5.4)
                ry = rx * rng.uniform(0.70, 0.95)
                cells.append((px, py, rx, ry, np.degrees(ang)))
                ang += rng.normal(0, 0.45)
                step = rx * rng.uniform(1.5, 1.9)
                px = np.clip(px + step * np.cos(ang), 8, w - 8)
                py = np.clip(py + step * np.sin(ang), 8, h - 8)
    else:
        n_colonies = int(rng.integers(1, 5))
        for _ in range(n_colonies):
            cx = rng.uniform(24, w - 24)
            cy = rng.uniform(24, h - 24)
            n_units = int(rng.integers(5, 14))
            for _ in range(n_units):
                px = np.clip(cx + rng.normal(0, 12), 10, w - 10)
                py = np.clip(cy + rng.normal(0, 12), 10, h - 10)
                rx = rng.uniform(3.0, 5.6)
                ry = rx * rng.uniform(0.78, 0.95)
                cells.append((px, py, rx, ry, rng.uniform(0, 180)))

    mask = np.zeros((h, w), dtype=np.float32)
    for (px, py, rx, ry, ang) in cells:
        cv2.circle(mask, (int(round(px)), int(round(py))), int(round(rx + 4)), 1.0, -1)
    mask = np.clip(cv2.GaussianBlur(mask, (0, 0), 2.0), 0.0, 1.0)

    overlays = []
    blur_sig = rng.uniform(0.35, 0.80)
    for _ in range(t_len):
        ov = np.zeros((h, w), dtype=np.float32)
        for (px, py, rx, ry, ang) in cells:
            wx = px + (rng.normal(0, wobble_amp) if wobble_amp > 0 else 0.0)
            wy = py + (rng.normal(0, wobble_amp) if wobble_amp > 0 else 0.0)
            center = (int(round(wx)), int(round(wy)))
            axes_c = (max(2, int(round(rx))), max(2, int(round(ry))))
            if use_halo:
                axes_h = (max(2, int(round(rx + 1.5))), max(2, int(round(ry + 1.5))))
                cv2.ellipse(ov, center, axes_h, ang, 0, 360, float(halo_val), 2, cv2.LINE_AA)
            cv2.ellipse(ov, center, axes_c, ang, 0, 360, float(core_val), -1, cv2.LINE_AA)
            if use_halo:
                cv2.circle(ov, center, max(1, int(round(ry * 0.35))), float(halo_val * 0.50), -1)
        ov = cv2.GaussianBlur(ov, (0, 0), blur_sig)
        overlays.append(ov)

    return overlays, mask


def _draw_hypha_branch(
    ov: np.ndarray,
    halo_ov: np.ndarray,
    mask: np.ndarray,
    x: float,
    y: float,
    angle: float,
    length: float,
    thickness: int,
    core_val: float,
    halo_val: float,
    depth: int,
    segmented: bool,
    rng: np.random.Generator,
) -> None:
    """Recursively draw branching filamentous fungal hyphae (both smooth-curved and segmented-angled)."""
    h, w = ov.shape
    step_len = rng.uniform(12.0, 26.0) if segmented else 6.0
    n_steps = max(3, int(length / step_len))
    pts = [(int(round(x)), int(round(y)))]
    cur_x, cur_y, cur_ang = x, y, angle
    curvature = rng.uniform(-0.12, 0.12)

    for s in range(n_steps):
        if segmented:
            cur_ang += rng.normal(0, 0.25)
        else:
            curvature = 0.72 * curvature + rng.normal(0, 0.11)
            cur_ang += curvature
        cur_x += step_len * np.cos(cur_ang)
        cur_y += step_len * np.sin(cur_ang)
        if not (4 <= cur_x < w - 4 and 4 <= cur_y < h - 4):
            break
        pts.append((int(round(cur_x)), int(round(cur_y))))

        # Lateral / dichotomous Y-branching
        branch_p = 0.42 if segmented else 0.16
        if depth > 0 and s >= 1 and s < n_steps - 1 and rng.random() < branch_p:
            branch_sign = 1.0 if rng.random() < 0.5 else -1.0
            branch_ang = cur_ang + branch_sign * rng.uniform(0.35, 1.20)
            branch_len = length * rng.uniform(0.35, 0.80)
            _draw_hypha_branch(
                ov,
                halo_ov,
                mask,
                cur_x,
                cur_y,
                branch_ang,
                branch_len,
                max(1, thickness - (1 if thickness > 2 else 0)),
                core_val,
                halo_val,
                depth - 1,
                segmented,
                rng,
            )

    if len(pts) >= 2:
        pts_arr = np.array(pts, dtype=np.int32)
        if abs(halo_val) > 1.0:
            cv2.polylines(halo_ov, [pts_arr], False, float(halo_val), thickness + 2, cv2.LINE_AA)
        cv2.polylines(ov, [pts_arr], False, float(core_val), thickness, cv2.LINE_AA)
        cv2.polylines(mask, [pts_arr], False, 1.0, max(8, thickness + 6), cv2.LINE_AA)

        # Occasional terminal spore / conidium
        if rng.random() < 0.25:
            tx, ty = pts[-1]
            sr = int(rng.integers(2, 4))
            if abs(halo_val) > 1.0:
                cv2.circle(halo_ov, (tx, ty), sr + 1, float(halo_val), 1, cv2.LINE_AA)
            cv2.circle(ov, (tx, ty), sr, float(core_val * 1.05), -1, cv2.LINE_AA)
            cv2.circle(mask, (tx, ty), sr + 4, 1.0, -1)


def _simulate_fungi(
    h: int, w: int, t_len: int, polarity: float, rng: np.random.Generator
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Generate branching fungal hyphae across BOTH dark un-haloed brightfield/phenol-red
    and bright-haloed phase-contrast appearances, including compact single-tree early hyphae.
    """
    ov = np.zeros((h, w), dtype=np.float32)
    halo_ov = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.float32)

    use_halo = rng.random() < 0.30
    segmented = rng.random() < 0.50
    n_hubs = int(rng.choice([1, 1, 1, 2, 3]))
    core_val = rng.uniform(-85.0, -35.0)
    halo_val = ((1.0 if polarity > 0 else 0.6) * rng.uniform(18.0, 42.0)) if use_halo else 0.0
    thickness = int(rng.choice([1, 2, 2, 3]))

    for _ in range(n_hubs):
        hx = rng.uniform(22, w - 22)
        hy = rng.uniform(22, h - 22)
        # Ensure at least a clear Y-fork (2+ primary stems or depth >= 1)
        n_primary = int(rng.integers(2, 5))
        base_ang = rng.uniform(0, 2 * np.pi)
        for p_idx in range(n_primary):
            if p_idx == 0:
                ang = base_ang
            else:
                ang = base_ang + rng.uniform(-1.3, 1.3)
            length = rng.uniform(45.0, 165.0)
            depth = int(rng.integers(1, 3))
            _draw_hypha_branch(
                ov,
                halo_ov,
                mask,
                hx,
                hy,
                ang,
                length,
                thickness,
                core_val,
                halo_val,
                depth,
                segmented,
                rng,
            )

    static_ov = cv2.GaussianBlur(ov + halo_ov, (0, 0), rng.uniform(0.35, 0.80))
    mask = np.clip(cv2.GaussianBlur(mask, (0, 0), 2.0), 0.0, 1.0)

    overlays = []
    for _ in range(t_len):
        if rng.random() < 0.25:
            dx = rng.normal(0, 0.18)
            dy = rng.normal(0, 0.18)
            m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            warped = cv2.warpAffine(static_ov, m, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            overlays.append(warped)
        else:
            overlays.append(static_ov)

    return overlays, mask


def generate_synthetic_clip(
    class_id: int,
    rng: np.random.Generator,
    t_len: int = 6,
) -> Tuple[List[np.ndarray], np.ndarray, int, float]:
    """
    Generate one realistic 6-frame microscopy clip with global stage drift,
    fixed-sensor vignetting, illumination flicker, and read/shot noise.
    """
    native_size = int(rng.choice([256, 256, 320, 384]))
    h = w = native_size
    pad = 16
    ch, cw = h + 2 * pad, w + 2 * pad

    base_canvas, polarity, _ = _make_background(ch, cw, rng)
    _draw_mammalian_cells(base_canvas, polarity, rng)

    floaters: List[Dict] = []
    if class_id == 1:
        floaters = _draw_stationary_debris(base_canvas, polarity, rng, intensity_level="hard")
    elif rng.random() < 0.30:
        floaters = _draw_stationary_debris(base_canvas, polarity, rng, intensity_level="light")

    mask_pad = np.zeros((ch, cw), dtype=np.float32)
    contam_overlays = [np.zeros((ch, cw), dtype=np.float32) for _ in range(t_len)]

    if class_id == 2:
        ovs, m = _simulate_bacteria(ch, cw, t_len, rng)
        for t in range(t_len):
            contam_overlays[t] += ovs[t]
        mask_pad = np.maximum(mask_pad, m)
    elif class_id == 3:
        ovs, m = _simulate_yeast(ch, cw, t_len, polarity, rng)
        for t in range(t_len):
            contam_overlays[t] += ovs[t]
        mask_pad = np.maximum(mask_pad, m)
    elif class_id == 4:
        ovs, m = _simulate_fungi(ch, cw, t_len, polarity, rng)
        for t in range(t_len):
            contam_overlays[t] += ovs[t]
        mask_pad = np.maximum(mask_pad, m)

    # Occasional co-contamination
    if class_id in (2, 3, 4) and rng.random() < 0.10:
        aux_cls = int(rng.choice([c for c in (2, 3, 4) if c != class_id]))
        if aux_cls == 2:
            ovs, m = _simulate_bacteria(ch, cw, t_len, rng)
        elif aux_cls == 3:
            ovs, m = _simulate_yeast(ch, cw, t_len, polarity, rng)
        else:
            ovs, m = _simulate_fungi(ch, cw, t_len, polarity, rng)
        for t in range(t_len):
            contam_overlays[t] += ovs[t]
        mask_pad = np.maximum(mask_pad, m)

    # Global stage drift trajectory (present across ALL classes!)
    drift_mode = rng.choice(["none", "linear", "jitter", "linear_jitter"], p=[0.12, 0.38, 0.25, 0.25])
    dx_list = np.zeros(t_len, dtype=np.float32)
    dy_list = np.zeros(t_len, dtype=np.float32)
    if drift_mode in ("linear", "linear_jitter"):
        vx = rng.uniform(-1.8, 1.8)
        vy = rng.uniform(-1.8, 1.8)
        for t in range(t_len):
            dx_list[t] += vx * (t - t_len // 2)
            dy_list[t] += vy * (t - t_len // 2)
    if drift_mode in ("jitter", "linear_jitter"):
        amp = rng.uniform(0.5, 3.2)
        dx_list += rng.uniform(-amp, amp, size=t_len).astype(np.float32)
        dy_list += rng.uniform(-amp, amp, size=t_len).astype(np.float32)
    ref_idx = t_len // 2
    dx_list -= dx_list[ref_idx]
    dy_list -= dy_list[ref_idx]
    dx_list = np.clip(dx_list, -pad + 3, pad - 3)
    dy_list = np.clip(dy_list, -pad + 3, pad - 3)

    vignette = _make_sensor_vignette(h, w, rng)[..., None]
    noise_sigma = rng.uniform(1.2, 6.0)
    base_blur = rng.uniform(0.0, 0.7)
    focus_breath = rng.uniform(0.0, 0.16) if rng.random() < 0.30 else 0.0

    frames: List[np.ndarray] = []
    for t in range(t_len):
        scene = base_canvas + contam_overlays[t][..., None]

        if floaters:
            fl_layer = np.zeros((ch, cw), dtype=np.float32)
            for fl in floaters:
                fx = int(round(fl["x"] + fl["vx"] * (t - ref_idx)))
                fy = int(round(fl["y"] + fl["vy"] * (t - ref_idx)))
                cv2.circle(fl_layer, (fx, fy), fl["r"] + 1, fl["halo"], 1, cv2.LINE_AA)
                cv2.circle(fl_layer, (fx, fy), fl["r"], fl["dark"], -1, cv2.LINE_AA)
            fl_layer = cv2.GaussianBlur(fl_layer, (0, 0), 0.7)
            scene = scene + fl_layer[..., None]

        sx = pad - float(dx_list[t])
        sy = pad - float(dy_list[t])
        m_crop = np.array([[1.0, 0.0, -sx], [0.0, 1.0, -sy]], dtype=np.float32)
        frame = cv2.warpAffine(
            scene,
            m_crop,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        sig_t = base_blur + focus_breath * abs(t - ref_idx) / max(1, ref_idx)
        if sig_t > 0.25:
            frame = cv2.GaussianBlur(frame, (0, 0), sig_t)

        flicker = rng.normal(0.0, 1.6)
        frame = frame * vignette + flicker
        frame += rng.normal(0.0, noise_sigma, size=frame.shape).astype(np.float32)
        frames.append(np.clip(frame, 0.0, 255.0).astype(np.uint8))

    mask_ref = mask_pad[pad : pad + h, pad : pad + w]
    is_contam = 1.0 if class_id >= 2 else 0.0
    return frames, mask_ref, class_id, is_contam


class SyntheticMicroscopyDataset(Dataset):
    """On-the-fly physics-grounded synthetic microscopy dataset (num_workers=0 safe)."""

    def __init__(
        self,
        num_samples: int,
        seed: int = 42,
        work_size: int = WORK_SIZE,
        class_probs: Tuple[float, ...] = (0.16, 0.24, 0.20, 0.20, 0.20),
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.base_seed = seed
        self.epoch = 0
        self.work_size = work_size
        self.class_probs = np.array(class_probs, dtype=np.float64)
        self.class_probs /= self.class_probs.sum()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + self.epoch * 100000 + idx)
        class_id = int(rng.choice(5, p=self.class_probs))

        frames, mask, cls_id, is_contam = generate_synthetic_clip(class_id, rng)
        ra, rb, rc = extract_route_abc_features(frames, work_size=self.work_size)

        hm_size = self.work_size // 4
        mask_small = cv2.resize(mask, (hm_size, hm_size), interpolation=cv2.INTER_AREA)
        mask_small = np.clip(mask_small, 0.0, 1.0).astype(np.float32)

        # Random spatial flip / 90-deg rotation augmentation
        if rng.random() < 0.5:
            ra = np.ascontiguousarray(ra[:, :, ::-1])
            rb = np.ascontiguousarray(rb[:, :, ::-1])
            rc = np.ascontiguousarray(rc[:, :, ::-1])
            mask_small = np.ascontiguousarray(mask_small[:, ::-1])
        if rng.random() < 0.5:
            ra = np.ascontiguousarray(ra[:, ::-1, :])
            rb = np.ascontiguousarray(rb[:, ::-1, :])
            rc = np.ascontiguousarray(rc[:, ::-1, :])
            mask_small = np.ascontiguousarray(mask_small[::-1, :])
        k_rot = int(rng.integers(0, 4))
        if k_rot > 0:
            ra = np.ascontiguousarray(np.rot90(ra, k_rot, axes=(1, 2)))
            rb = np.ascontiguousarray(np.rot90(rb, k_rot, axes=(1, 2)))
            rc = np.ascontiguousarray(np.rot90(rc, k_rot, axes=(1, 2)))
            mask_small = np.ascontiguousarray(np.rot90(mask_small, k_rot, axes=(0, 1)))

        return {
            "route_a": torch.from_numpy(ra),
            "route_b": torch.from_numpy(rb),
            "route_c": torch.from_numpy(rc),
            "mask": torch.from_numpy(mask_small[None, ...]),
            "binary_label": torch.tensor(is_contam, dtype=torch.float32),
            "class_label": torch.tensor(cls_id, dtype=torch.long),
        }
