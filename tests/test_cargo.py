import math
import mujoco
import pytest
from amr_model import make_amr_model

def run_cargo_test(slope_deg: float, cargo_friction: float, steps: int = 1000):
    model = make_amr_model(slope_deg=slope_deg, with_cargo=True, cargo_friction=cargo_friction)
    data = mujoco.MjData(model)
    data.ctrl[:] = [5.0, 5.0]

    for _ in range(steps):
        mujoco.mj_step(model, data)

    amr_pos = data.body("amr").xpos
    cargo_pos = data.body("cargo").xpos
    # 로봇 중심과 화물 중심 사이의 수평/직선 거리(m)
    gap = math.dist(amr_pos[:2], cargo_pos[:2])
    dropped = cargo_pos[2] < amr_pos[2]
    return gap, dropped, float(cargo_pos[2]), float(amr_pos[2])

def test_cargo_stays_on_flat():
    gap, dropped, cz, az = run_cargo_test(slope_deg=0.0, cargo_friction=0.8)
    print(f"[평지·마찰0.8] 로봇-화물 거리={gap:.3f}m, 떨어짐={dropped} (cargo_z={cz:.2f}, amr_z={az:.2f})")
    assert not dropped
    assert gap < 0.15

@pytest.mark.parametrize("cargo_friction", [0.8, 0.1])
def test_cargo_on_steep_slope(cargo_friction):
    gap, dropped, cz, az = run_cargo_test(slope_deg=15.0, cargo_friction=cargo_friction)
    print(f"[15°경사·마찰{cargo_friction}] 로봇-화물 거리={gap:.3f}m, 떨어짐={dropped} (cargo_z={cz:.2f}, amr_z={az:.2f})")
    assert not dropped, f"화물 낙하! 거리={gap:.3f}m"
    assert gap < 0.20, f"화물 미끄러짐 과다! 거리={gap:.3f}m"