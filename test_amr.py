import mujoco
import pytest

def make_model(friction: float):
    xml = f"""
    <mujoco>
      <option timestep="0.002" integrator="implicitfast"/>
      <worldbody>
        <geom type="plane" size="10 10 0.1" friction="{friction} 0.005 0.0001"/>
        <body name="amr" pos="0 0 0.15">
          <freejoint/>
          <geom type="box" size="0.2 0.15 0.05" mass="5" rgba="0.2 0.6 1 1"/>
          <geom type="sphere" pos="0.16 0 -0.10" size="0.05" mass="0.2" priority="1" friction="0.001 0.0001 0.0001"/>
	  <geom type="sphere" pos="-0.16 0 -0.10" size="0.05" mass="0.2" priority="1" friction="0.001 0.0001 0.0001"/>
          <body name="left_wheel" pos="0 0.18 -0.05">
            <joint name="left_j" type="hinge" axis="0 1 0" damping="0.05"/>
            <geom type="cylinder" size="0.1 0.03" euler="90 0 0" mass="0.5" friction="{friction} 0.005 0.0001"/>
          </body>
          <body name="right_wheel" pos="0 -0.18 -0.05">
            <joint name="right_j" type="hinge" axis="0 1 0" damping="0.05"/>
            <geom type="cylinder" size="0.1 0.03" euler="90 0 0" mass="0.5" friction="{friction} 0.005 0.0001"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <velocity name="left_m" joint="left_j" kv="0.5" forcerange="-2 2"/>
        <velocity name="right_m" joint="right_j" kv="0.5" forcerange="-2 2"/>
      </actuator>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)

@pytest.mark.parametrize("friction", [1.0, 0.05])  # 일반 바닥 vs 빙판
def test_amr_moves_forward(friction):
    model = make_model(friction)
    data = mujoco.MjData(model)
    data.ctrl[:] = [5.0, 5.0]

    for _ in range(1000):  # 2초 주행
        mujoco.mj_step(model, data)

    moved_x = data.qpos[0]
    print(f"마찰력 {friction} -> 이동 거리: {moved_x:.2f}m")
    assert moved_x > 0.3