"""
物理現象ベース 最高レベル物理接地AI (physics_grounded_ai.py)

ゼロ外部依存（Python標準ライブラリのみ）。
統計的ブラックボックスの暗記ではなく、古典力学・衝突/破壊力学・熱力学の
数値シミュレーション（RK4 4次ルンゲ＝クッタ法）を推論の核に据えたAIエンジン。

搭載機能:
1. 高精度2D力学エンジン (RK4積分):
   - 重力・空気抵抗・床反発係数・衝突衝撃エネルギー・破壊/塑性変形判定
2. 熱力学・相転移モデル:
   - 比熱・熱伝達（ニュートンの冷却則）・融点による融解判定
3. 保存則による自己監査 (Physics Invariant Auditor):
   - 弾性・無抵抗条件下で力学的エネルギー保存誤差を自動検証し、数値発散/矛盾を検知
4. 反実仮想推論 (Counterfactual What-If):
   - 「もし床材や高さ・材質を変えたら？」を瞬時に比較して根拠数値付きで回答
5. 逆問題プランニング (Inverse Physics Solver):
   - 「割れずに落とせる最大高さ」「目標地点 (target_x) へ正確に届かせる初速度・角度」を探索
6. SVG軌道グラフ付き HTML レポート出力 (--html) & ベンチマーク (--bench)
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple


# =====================================================================
# 1. 物理定数・材質/環境データベース
# =====================================================================

GRAVITY = 9.80665      # 標準重力加速度 [m/s^2]
AIR_DENSITY = 1.225    # 空気密度 [kg/m^3]


@dataclasses.dataclass(frozen=True)
class Material:
    name: str
    mass_kg: float
    radius_m: float
    drag_coeff: float
    restitution: float          # 反発係数 (0〜1)
    break_energy_j: float       # 破損閾値 [J]
    dent_energy_j: float        # 塑性変形閾値 [J]
    specific_heat: float        # 比熱 [J/(kg*K)]
    melting_point_c: float      # 融点 [℃]


MATERIALS: Dict[str, Material] = {
    "ガラス": Material("ガラス", 0.25, 0.045, 0.47, 0.45, 1.2, 9999.0, 840.0, 1400.0),
    "陶器": Material("陶器", 0.30, 0.050, 0.47, 0.35, 1.5, 9999.0, 800.0, 1500.0),
    "鉄": Material("鉄", 0.50, 0.040, 0.47, 0.55, 120.0, 5.0, 450.0, 1538.0),
    "アルミ": Material("アルミ", 0.20, 0.040, 0.47, 0.60, 80.0, 3.0, 900.0, 660.0),
    "プラスチック": Material("プラスチック", 0.12, 0.045, 0.47, 0.50, 8.0, 4.0, 1400.0, 160.0),
    "ゴムボール": Material("ゴムボール", 0.18, 0.050, 0.47, 0.85, 200.0, 150.0, 2000.0, 180.0),
}

# 床材の剛性係数（衝撃吸収：1.0=完全剛体、小さいほど柔らかい）と反発補正
SURFACES: Dict[str, Tuple[float, float]] = {
    "コンクリート": (1.00, 1.00),
    "鉄板": (1.00, 1.05),
    "フローリング": (0.65, 0.88),
    "カーペット": (0.25, 0.60),
    "芝生": (0.15, 0.45),
    "クッション": (0.05, 0.20),
}


@dataclasses.dataclass
class SimResult:
    material: str
    surface: str
    start_height_m: float
    v0_m_s: float
    angle_deg: float
    air_drag: bool
    landing_x_m: float
    flight_time_s: float
    max_height_m: float
    max_impact_energy_j: float
    bounces: int
    final_state: str            # 正常 / 変形 / 破損
    energy_drift_pct: float     # 真空モード時の保存則誤差 [%]
    invariant_ok: bool
    trajectory: List[Tuple[float, float, float]]  # (t, x, y)
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "material": self.material,
            "surface": self.surface,
            "start_height_m": self.start_height_m,
            "v0_m_s": round(self.v0_m_s, 3),
            "angle_deg": round(self.angle_deg, 2),
            "landing_x_m": round(self.landing_x_m, 3),
            "flight_time_s": round(self.flight_time_s, 3),
            "max_height_m": round(self.max_height_m, 3),
            "max_impact_energy_j": round(self.max_impact_energy_j, 3),
            "bounces": self.bounces,
            "final_state": self.final_state,
            "energy_drift_pct": round(self.energy_drift_pct, 5),
            "invariant_ok": self.invariant_ok,
            "explanation": self.explanation,
        }


# =====================================================================
# 2. 物理AIエンジン本体（RK4数値積分 + 保存則監査 + 逆問題ソルバー）
# =====================================================================

class PhysicsGroundedAI:
    def __init__(self, dt: float = 0.002) -> None:
        self.dt = dt

    def _accel(
        self, vx: float, vy: float, mat: Material, air_drag: bool
    ) -> Tuple[float, float]:
        if not air_drag:
            return 0.0, -GRAVITY
        speed = math.hypot(vx, vy)
        if speed == 0.0:
            return 0.0, -GRAVITY
        area = math.pi * mat.radius_m * mat.radius_m
        k = 0.5 * AIR_DENSITY * mat.drag_coeff * area / mat.mass_kg
        return -k * speed * vx, -GRAVITY - k * speed * vy

    def simulate_motion(
        self,
        material_name: str,
        surface_name: str = "コンクリート",
        start_height_m: float = 1.5,
        v0_m_s: float = 0.0,
        angle_deg: float = 0.0,
        air_drag: bool = True,
        max_time_s: float = 8.0,
        record_every: int = 10,
        allow_bounce: bool = True,
    ) -> SimResult:
        mat = MATERIALS[material_name]
        rigidity, surf_e_mult = SURFACES[surface_name]
        eff_e = min(0.99, mat.restitution * surf_e_mult)

        rad = math.radians(angle_deg)
        x, y = 0.0, max(0.0, start_height_m)
        vx, vy = v0_m_s * math.cos(rad), v0_m_s * math.sin(rad)
        t = 0.0
        dt = self.dt

        e0 = mat.mass_kg * GRAVITY * y + 0.5 * mat.mass_kg * (vx * vx + vy * vy)
        max_h = y
        max_impact = 0.0
        bounces = 0
        first_landing_x: Optional[float] = None
        first_landing_t: Optional[float] = None
        max_energy_drift_pct = 0.0
        trajectory: List[Tuple[float, float, float]] = [(0.0, x, y)]
        step_idx = 0

        while t < max_time_s:
            # RK4 4次ルンゲ＝クッタ積分
            ax1, ay1 = self._accel(vx, vy, mat, air_drag)
            k1_x, k1_y, k1_vx, k1_vy = vx, vy, ax1, ay1

            vx2, vy2 = vx + 0.5 * dt * k1_vx, vy + 0.5 * dt * k1_vy
            ax2, ay2 = self._accel(vx2, vy2, mat, air_drag)
            k2_x, k2_y, k2_vx, k2_vy = vx2, vy2, ax2, ay2

            vx3, vy3 = vx + 0.5 * dt * k2_vx, vy + 0.5 * dt * k2_vy
            ax3, ay3 = self._accel(vx3, vy3, mat, air_drag)
            k3_x, k3_y, k3_vx, k3_vy = vx3, vy3, ax3, ay3

            vx4, vy4 = vx + dt * k3_vx, vy + dt * k3_vy
            ax4, ay4 = self._accel(vx4, vy4, mat, air_drag)
            k4_x, k4_y, k4_vx, k4_vy = vx4, vy4, ax4, ay4

            x_next = x + (dt / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
            y_next = y + (dt / 6.0) * (k1_y + 2 * k2_y + 2 * k3_y + k4_y)
            vx_next = vx + (dt / 6.0) * (k1_vx + 2 * k2_vx + 2 * k3_vx + k4_vx)
            vy_next = vy + (dt / 6.0) * (k1_vy + 2 * k2_vy + 2 * k3_vy + k4_vy)
            t_next = t + dt

            if y_next > max_h:
                max_h = y_next

            # 真空かつバウンド前ならエネルギー保存則の誤差をリアルタイム監査
            if (not air_drag) and bounces == 0 and y_next >= 0.0 and e0 > 1e-9:
                e_cur = mat.mass_kg * GRAVITY * y_next + 0.5 * mat.mass_kg * (vx_next * vx_next + vy_next * vy_next)
                drift = abs(e_cur - e0) / e0 * 100.0
                if drift > max_energy_drift_pct:
                    max_energy_drift_pct = drift

            # 床面衝突判定（線形補間で精密な着地時点を算出）
            if y_next <= 0.0 and vy_next < 0.0:
                frac = y / (y - y_next) if (y - y_next) > 1e-12 else 0.0
                t_hit = t + frac * dt
                x_hit = x + frac * (x_next - x)
                vy_hit = vy + frac * (vy_next - vy)
                impact_ke = 0.5 * mat.mass_kg * (vy_hit * vy_hit) * rigidity

                if impact_ke > max_impact:
                    max_impact = impact_ke
                if first_landing_x is None:
                    first_landing_x = x_hit
                    first_landing_t = t_hit

                if not allow_bounce:
                    x, y, t = x_hit, 0.0, t_hit
                    trajectory.append((t, x, y))
                    break

                # 反発または静止
                vy_after = -vy_hit * eff_e
                vx_after = vx_next * 0.85  # 床摩擦による減衰
                if abs(vy_after) < 0.15:
                    x, y, t = x_hit, 0.0, t_hit
                    trajectory.append((t, x, y))
                    break
                x, y, vx, vy, t = x_hit, 0.0, vx_after, vy_after, t_hit
                bounces += 1
                trajectory.append((t, x, y))
            else:
                x, y, vx, vy, t = x_next, y_next, vx_next, vy_next, t_next

            step_idx += 1
            if step_idx % record_every == 0:
                trajectory.append((t, x, y))

        if max_impact >= mat.break_energy_j:
            final_state = "破損"
        elif max_impact >= mat.dent_energy_j:
            final_state = "変形"
        else:
            final_state = "正常"

        invariant_ok = True if air_drag else (max_energy_drift_pct < 0.1)
        land_x = first_landing_x if first_landing_x is not None else x
        flight_t = first_landing_t if first_landing_t is not None else t

        explanation = (
            f"材質={mat.name}(m={mat.mass_kg}kg) / 床={surface_name}(剛性{rigidity}) / "
            f"初期高さ={start_height_m:.2f}m, v0={v0_m_s:.2f}m/s, 角度={angle_deg:.1f}° -> "
            f"着地距離={land_x:.2f}m, 最大衝撃={max_impact:.2f}J (破損閾値={mat.break_energy_j}J), "
            f"バウンド={bounces}回, 結果=『{final_state}』"
        )

        return SimResult(
            material=mat.name,
            surface=surface_name,
            start_height_m=start_height_m,
            v0_m_s=v0_m_s,
            angle_deg=angle_deg,
            air_drag=air_drag,
            landing_x_m=land_x,
            flight_time_s=flight_t,
            max_height_m=max_h,
            max_impact_energy_j=max_impact,
            bounces=bounces,
            final_state=final_state,
            energy_drift_pct=max_energy_drift_pct,
            invariant_ok=invariant_ok,
            trajectory=trajectory,
            explanation=explanation,
        )

    # -----------------------------------------------------------------
    # 物理AI機能A: 熱力学・融解シミュレーション（ニュートンの冷却則）
    # -----------------------------------------------------------------
    def simulate_thermal(
        self,
        material_name: str,
        initial_temp_c: float,
        ambient_temp_c: float,
        duration_s: float,
        cooling_k: float = 0.015,
    ) -> Dict[str, Any]:
        mat = MATERIALS[material_name]
        final_temp = ambient_temp_c + (initial_temp_c - ambient_temp_c) * math.exp(-cooling_k * duration_s)
        heat_delta_j = mat.mass_kg * mat.specific_heat * (final_temp - initial_temp_c)
        melted = max(initial_temp_c, ambient_temp_c) >= mat.melting_point_c
        return {
            "material": mat.name,
            "initial_temp_c": initial_temp_c,
            "ambient_temp_c": ambient_temp_c,
            "duration_s": duration_s,
            "final_temp_c": round(final_temp, 2),
            "heat_transfer_j": round(heat_delta_j, 1),
            "melting_point_c": mat.melting_point_c,
            "phase_status": "融解リスクあり" if melted else "固体維持",
        }

    # -----------------------------------------------------------------
    # 物理AI機能B: 逆問題ソルバー1 — 割れずに落とせる最大高さ（二分探索）
    # -----------------------------------------------------------------
    def solve_max_safe_height(
        self, material_name: str, surface_name: str, hi_bound_m: float = 100.0
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        lo, hi = 0.0, hi_bound_m
        for _ in range(30):
            mid = (lo + hi) * 0.5
            res = self.simulate_motion(
                material_name, surface_name, start_height_m=mid, allow_bounce=False
            )
            if res.final_state == "正常":
                lo = mid
            else:
                hi = mid
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "material": material_name,
            "surface": surface_name,
            "max_safe_height_m": round(lo, 3),
            "break_threshold_j": MATERIALS[material_name].break_energy_j,
            "solve_ms": round(elapsed_ms, 2),
        }

    # -----------------------------------------------------------------
    # 物理AI機能C: 逆問題ソルバー2 — 目標距離に正確に届く発射条件を探索
    # -----------------------------------------------------------------
    def solve_throw_for_target(
        self,
        material_name: str,
        target_x_m: float,
        start_height_m: float = 1.5,
        angle_deg: float = 42.0,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        lo, hi = 0.5, 40.0
        best_res: Optional[SimResult] = None
        for _ in range(24):
            mid = (lo + hi) * 0.5
            res = self.simulate_motion(
                material_name, "芝生", start_height_m=start_height_m,
                v0_m_s=mid, angle_deg=angle_deg, air_drag=True, allow_bounce=False,
            )
            best_res = res
            if res.landing_x_m < target_x_m:
                lo = mid
            else:
                hi = mid
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert best_res is not None
        return {
            "material": material_name,
            "target_x_m": target_x_m,
            "solved_v0_m_s": round(best_res.v0_m_s, 3),
            "angle_deg": angle_deg,
            "achieved_x_m": round(best_res.landing_x_m, 4),
            "error_m": round(abs(best_res.landing_x_m - target_x_m), 4),
            "flight_time_s": round(best_res.flight_time_s, 3),
            "solve_ms": round(elapsed_ms, 2),
            "trajectory": best_res.trajectory,
        }

    # -----------------------------------------------------------------
    # 物理AI機能D: 反実仮想比較（What-If）
    # -----------------------------------------------------------------
    def compare_surfaces(self, material_name: str, start_height_m: float) -> List[Dict[str, Any]]:
        out = []
        for s_name in SURFACES:
            res = self.simulate_motion(material_name, s_name, start_height_m=start_height_m)
            out.append(res.to_dict())
        return out


# =====================================================================
# 3. SVG軌道付き HTML レポート出力
# =====================================================================

def _svg_trajectory(points: List[Tuple[float, float, float]], title: str, width: int = 760, height: int = 240) -> str:
    if not points:
        return ""
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    max_x = max(xs) or 1.0
    max_y = max(ys) or 1.0
    pad = 28
    def sx(x: float) -> float:
        return pad + (x / max_x) * (width - 2 * pad)
    def sy(y: float) -> float:
        return (height - pad) - (y / max_y) * (height - 2 * pad)

    poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for _, x, y in points)
    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-width:{width}px;background:#0f172a;border-radius:8px;">'
        f'<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#475569" stroke-width="2"/>'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="3" points="{poly}"/>'
        f'<text x="{pad}" y="18" fill="#e2e8f0" font-size="13" font-family="sans-serif">{html.escape(title)} (maxX={max_x:.2f}m, maxY={max_y:.2f}m)</text>'
        f'</svg>'
    )


def render_html(
    vacuum_check: SimResult,
    surface_comp: List[Dict[str, Any]],
    safe_heights: List[Dict[str, Any]],
    throw_sol: Dict[str, Any],
    thermal: Dict[str, Any],
) -> str:
    s_rows = "".join(
        f"<tr><td>{html.escape(r['surface'])}</td><td>{r['max_impact_energy_j']:.2f} J</td>"
        f"<td>{r['bounces']}</td><td><strong>{html.escape(r['final_state'])}</strong></td></tr>"
        for r in surface_comp
    )
    h_rows = "".join(
        f"<tr><td>{html.escape(r['material'])}</td><td>{html.escape(r['surface'])}</td>"
        f"<td><strong>{r['max_safe_height_m']:.3f} m</strong></td><td>{r['break_threshold_j']} J</td></tr>"
        for r in safe_heights
    )
    svg = _svg_trajectory(throw_sol["trajectory"], f"逆問題解: 目標{throw_sol['target_x_m']}m -> v0={throw_sol['solved_v0_m_s']}m/s")
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8"><title>Physics-Grounded AI Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }}
  .wrap {{ max-width:960px; margin:0 auto; background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:24px; }}
  table {{ width:100%; border-collapse:collapse; margin:12px 0 20px; font-size:14px; }}
  th, td {{ border-bottom:1px solid #e2e8f0; padding:8px 10px; text-align:left; }}
  th {{ background:#f1f5f9; }}
  .kpi {{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:14px 0 20px; }}
  .card {{ background:#f1f5f9; padding:12px 14px; border-radius:8px; }}
  .val {{ font-size:20px; font-weight:800; color:#0284c7; }}
</style>
</head>
<body>
<div class="wrap">
  <h1 style="margin-top:0;">物理現象ベース 物理接地AI レポート (RK4 + 保存則監査)</h1>
  <div class="kpi">
    <div class="card"><div>エネルギー保存則誤差（真空）</div><div class="val">{vacuum_check.energy_drift_pct:.5f}%</div></div>
    <div class="card"><div>逆問題 目標12m着地誤差</div><div class="val">{throw_sol['error_m']:.4f} m</div></div>
    <div class="card"><div>保存則チェック</div><div class="val">{'PASS' if vacuum_check.invariant_ok else 'FAIL'}</div></div>
  </div>
  <h2>1. 逆問題プランニング（目標距離 12.0m への最適発射軌道）</h2>
  <p>空気抵抗ありで目標 <strong>{throw_sol['target_x_m']} m</strong> に届かせるための物理計算解：初速度 <strong>{throw_sol['solved_v0_m_s']} m/s</strong>（角度 {throw_sol['angle_deg']}°、飛行時間 {throw_sol['flight_time_s']}s、着地誤差 {throw_sol['error_m']}m、探索時間 {throw_sol['solve_ms']}ms）</p>
  {svg}
  <h2>2. 反実仮想比較（ガラスを 1.5m から落としたときの床材別結果）</h2>
  <table><thead><tr><th>床材</th><th>最大衝撃</th><th>バウンド回数</th><th>状態</th></tr></thead><tbody>{s_rows}</tbody></table>
  <h2>3. 割れずに落とせる最大高さ（二分探索ソルバー）</h2>
  <table><thead><tr><th>材質</th><th>床材</th><th>最大安全高さ</th><th>破損閾値</th></tr></thead><tbody>{h_rows}</tbody></table>
  <h2>4. 熱力学・冷却シミュレーション</h2>
  <p>{html.escape(thermal['material'])}: {thermal['initial_temp_c']}℃ → 環境 {thermal['ambient_temp_c']}℃ で {thermal['duration_s']}秒後 = <strong>{thermal['final_temp_c']}℃</strong>（移動熱量 {thermal['heat_transfer_j']}J / {html.escape(thermal['phase_status'])}）</p>
</div>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Physics-Grounded AI (RK4 + 保存則監査 + 逆問題)")
    parser.add_argument("--html", help="SVG軌道グラフ付きHTMLレポート出力先")
    parser.add_argument("--bench", action="store_true", help="ベンチマーク実行")
    args = parser.parse_args()

    ai = PhysicsGroundedAI(dt=0.002)

    if args.bench:
        n = 200
        t0 = time.perf_counter()
        for _ in range(n):
            ai.simulate_motion("ガラス", "コンクリート", start_height_m=1.5, v0_m_s=10.0, angle_deg=45.0)
        dt = time.perf_counter() - t0
        print(f"Benchmark: {n} RK4 sims = {dt:.3f}s ({n/dt:,.1f} sims/sec, 平均 {dt/n*1000:.3f} ms/sim)")
        return

    print("【1】保存則の自己監査（真空・無抵抗でのエネルギー保存則誤差）")
    vac = ai.simulate_motion("ゴムボール", "コンクリート", start_height_m=2.0, v0_m_s=8.0, angle_deg=45.0, air_drag=False, allow_bounce=False)
    print(f"  誤差: {vac.energy_drift_pct:.6f}% | invariant_ok={vac.invariant_ok} | 着地={vac.landing_x_m:.3f}m")

    print("\n【2】反実仮想比較（ガラスを 1.5m から落としたときの床材別シミュレーション）")
    comp = ai.compare_surfaces("ガラス", 1.5)
    for r in comp:
        print(f"  床={r['surface']:<8} | 衝撃={r['max_impact_energy_j']:>5.2f}J | バウンド={r['bounces']}回 | 結果={r['final_state']}")

    print("\n【3】逆問題ソルバー1（割れず・変形せずに落とせる最大高さ）")
    safe_list = [
        ai.solve_max_safe_height("ガラス", "コンクリート"),
        ai.solve_max_safe_height("ガラス", "カーペット"),
        ai.solve_max_safe_height("ガラス", "クッション"),
        ai.solve_max_safe_height("鉄", "コンクリート"),
    ]
    for s in safe_list:
        print(f"  {s['material']:<5} × {s['surface']:<7} -> 最大安全高さ {s['max_safe_height_m']:>6.3f} m ({s['solve_ms']} ms)")

    print("\n【4】逆問題ソルバー2（空気抵抗ありで目標距離 12.0m に着地させる初速度）")
    throw_sol = ai.solve_throw_for_target("ゴムボール", target_x_m=12.0, start_height_m=1.5, angle_deg=42.0)
    print(f"  解: v0={throw_sol['solved_v0_m_s']} m/s | 着地={throw_sol['achieved_x_m']} m (誤差 {throw_sol['error_m']} m, 探索 {throw_sol['solve_ms']} ms)")

    print("\n【5】熱力学シミュレーション（180℃のプラスチックを25℃室温で60秒放置）")
    th = ai.simulate_thermal("プラスチック", 180.0, 25.0, 60.0)
    print(f"  最終温度={th['final_temp_c']}℃ | 移動熱量={th['heat_transfer_j']}J | 判定={th['phase_status']}")

    if args.html:
        with open(args.html, "w", encoding="utf-8") as f:
            f.write(render_html(vac, comp, safe_list, throw_sol, th))
        print(f"\nHTMLレポート出力: {args.html}")


if __name__ == "__main__":
    main()
