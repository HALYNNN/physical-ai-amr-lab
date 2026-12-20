import pytest
from amr_model import run_drive

@pytest.mark.parametrize("friction", [1.0, 0.5, 0.05])
def test_flat_drive_by_friction(friction):
    x, z = run_drive(friction=friction)
    print(f"[마찰 {friction}] 이동={x:.2f}m, 높이={z:.2f}m")
    assert z > 0.05          # 바닥 뚫고 안 떨어졌는가
    if friction >= 0.5:
        assert x > 0.3       # 정상 바닥에선 충분히 전진해야 함

@pytest.mark.parametrize("payload_kg", [5.0, 15.0, 30.0])
def test_payload_limit(payload_kg):
    x, z = run_drive(payload_kg=payload_kg)
    print(f"[적재 {payload_kg}kg] 이동={x:.2f}m, 높이={z:.2f}m")
    assert z > 0.05

@pytest.mark.parametrize("slope_deg", [0.0, 5.0, 10.0])
def test_slope_climb(slope_deg):
    x, z = run_drive(slope_deg=slope_deg)
    print(f"[경사 {slope_deg}°] 이동={x:.2f}m, 높이={z:.2f}m")
    assert z > 0.05