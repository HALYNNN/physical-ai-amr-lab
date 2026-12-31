import mujoco

def make_amr_model(
    friction: float = 1.0,
    slope_deg: float = 0.0,
    payload_kg: float = 5.0,
    with_cargo: bool = False,
    cargo_friction: float = 0.6,
):
    cargo_xml = ""
    if with_cargo:
        cargo_xml = f"""
        <body name="cargo" pos="0 0 0.285">
          <freejoint/>
          <geom name="cargo_box" type="box" size="0.08 0.08 0.05" mass="2"
                priority="1" friction="{cargo_friction} 0.005 0.0001"
                rgba="1 0.5 0 1"/>
        </body>
        """

    xml = f"""
    <mujoco>
      <option timestep="0.002" integrator="implicitfast"/>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 0.1"
              euler="0 {-slope_deg} 0" friction="{friction} 0.005 0.0001"/>
        <body name="amr" pos="0 0 0.18">
          <freejoint/>
          <geom type="box" size="0.2 0.15 0.05" mass="{payload_kg}" rgba="0.2 0.6 1 1"/>
          <geom type="sphere" pos="0.16 0 -0.10" size="0.05" mass="0.2"
                priority="1" friction="0.001 0.0001 0.0001"/>
          <geom type="sphere" pos="-0.16 0 -0.10" size="0.05" mass="0.2"
                priority="1" friction="0.001 0.0001 0.0001"/>
          <body name="left_wheel" pos="0 0.18 -0.05">
            <joint name="left_j" type="hinge" axis="0 1 0" damping="0.05"/>
            <geom type="cylinder" size="0.1 0.03" euler="90 0 0" mass="0.5"
                  friction="{friction} 0.005 0.0001"/>
          </body>
          <body name="right_wheel" pos="0 -0.18 -0.05">
            <joint name="right_j" type="hinge" axis="0 1 0" damping="0.05"/>
            <geom type="cylinder" size="0.1 0.03" euler="90 0 0" mass="0.5"
                  friction="{friction} 0.005 0.0001"/>
          </body>
        </body>
        {cargo_xml}
      </worldbody>
      <actuator>
        <velocity name="left_m" joint="left_j" kv="0.5" forcerange="-2 2"/>
        <velocity name="right_m" joint="right_j" kv="0.5" forcerange="-2 2"/>
      </actuator>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)

def run_drive(friction: float = 1.0, slope_deg: float = 0.0, payload_kg: float = 5.0, steps: int = 1000):
    model = make_amr_model(friction, slope_deg, payload_kg)
    data = mujoco.MjData(model)
    data.ctrl[:] = [5.0, 5.0]
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return float(data.qpos[0]), float(data.qpos[2])