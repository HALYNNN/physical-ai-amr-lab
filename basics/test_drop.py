import mujoco

# 1m(z=1.0) 공중에 반지름 0.1m 상자를 두고 바닥(z=0)으로 떨어뜨리는 모델
XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="box" pos="0 0 1.0">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

def test_box_drop_and_floor_collision():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    heights = []
    for _ in range(500):          # 약 1초 동안 물리 시뮬레이션 진행
        mujoco.mj_step(model, data)
        heights.append(float(data.qpos[2]))  # qpos[2] = 상자 중심 높이(z)

    final_z = heights[-1]
    print(f"시작 높이: {heights[0]:.3f}m -> 최종 높이: {final_z:.3f}m")

    assert final_z < 1.0          # 1) 중력을 받아 실제로 아래로 떨어졌는가?
    assert final_z >= 0.09        # 2) 바닥(0.0)을 뚫지 않고 상자 높이(0.1)에 멈췄는가?