"""Generate a Gazebo Harmonic world: 4 self-contained quadrotors (X3-like params, no Fuel download),
MulticopterMotorModel + MulticopterVelocityControl, downward cameras on 3 scouts, orthophoto-textured ground.
Usage: python gz_make_world.py <texture.png> <img_out_dir> <world.sdf> [img_w img_h cam_hz rtf]
"""
import sys
tex, img_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
IW, IH, HZ = (int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (640, 480, 1.0)
RTF = sys.argv[7] if len(sys.argv) > 7 else "0"

ROTORS = [  # (x, y, dir_str, dir_int)
    (0.13, -0.22, "ccw", 1), (-0.13, 0.20, "ccw", 1), (0.13, 0.22, "cw", -1), (-0.13, -0.20, "cw", -1)]


def drone(name, x, y, camera):
    links, joints, plugins, rotorcfg = [], [], [], []
    for i, (rx, ry, d, di) in enumerate(ROTORS):
        links.append(f"""
      <link name="rotor_{i}"><pose>{rx} {ry} 0.023 0 0 0</pose>
        <inertial><mass>0.005</mass><inertia><ixx>9.75e-07</ixx><iyy>4.17e-05</iyy><izz>4.26e-05</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <visual name="v"><geometry><cylinder><radius>0.1</radius><length>0.005</length></cylinder></geometry>
          <material><diffuse>0.1 0.1 0.1 1</diffuse></material></visual>
      </link>""")
        joints.append(f"""
      <joint name="rotor_{i}_joint" type="revolute"><parent>base_link</parent><child>rotor_{i}</child>
        <axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>""")
        plugins.append(f"""
      <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
        <robotNamespace>{name}</robotNamespace><jointName>rotor_{i}_joint</jointName><linkName>rotor_{i}</linkName>
        <turningDirection>{d}</turningDirection><timeConstantUp>0.0125</timeConstantUp><timeConstantDown>0.025</timeConstantDown>
        <maxRotVelocity>800.0</maxRotVelocity><motorConstant>8.54858e-06</motorConstant><momentConstant>0.016</momentConstant>
        <commandSubTopic>command/motor_speed</commandSubTopic><actuator_number>{i}</actuator_number>
        <rotorDragCoefficient>8.06428e-05</rotorDragCoefficient><rollingMomentCoefficient>1e-06</rollingMomentCoefficient>
        <motorSpeedPubTopic>motor_speed/{i}</motorSpeedPubTopic><rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>
        <motorType>velocity</motorType></plugin>""")
        rotorcfg.append(f"""<rotor><jointName>rotor_{i}_joint</jointName><forceConstant>8.54858e-06</forceConstant>
            <momentConstant>0.016</momentConstant><direction>{di}</direction></rotor>""")
    cam = ""
    if camera:
        cam = f"""
        <sensor name="down_cam" type="camera"><pose>0 0 -0.08 0 1.5708 0</pose><always_on>1</always_on>
          <update_rate>{HZ}</update_rate><topic>{name}/down_cam</topic>
          <camera><horizontal_fov>1.22</horizontal_fov><image><width>{IW}</width><height>{IH}</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>300</far></clip>
            <save enabled="true"><path>{img_dir}/{name}</path></save></camera></sensor>"""
    return f"""
    <model name="{name}"><pose>{x} {y} 0.06 0 0 0</pose>
      <link name="base_link">
        <inertial><mass>1.5</mass><inertia><ixx>0.0347563</ixx><iyy>0.07</iyy><izz>0.0977</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="c"><geometry><box><size>0.47 0.47 0.11</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>0.47 0.47 0.11</size></box></geometry><material><diffuse>0.9 0.4 0.0 1</diffuse></material></visual>{cam}
      </link>{''.join(links)}{''.join(joints)}{''.join(plugins)}
      <plugin filename="gz-sim-multicopter-control-system" name="gz::sim::systems::MulticopterVelocityControl">
        <robotNamespace>{name}</robotNamespace><commandSubTopic>cmd_vel</commandSubTopic><enableSubTopic>enable</enableSubTopic>
        <comLinkName>base_link</comLinkName><velocityGain>2.7 2.7 2.7</velocityGain><attitudeGain>2 3 0.15</attitudeGain>
        <angularRateGain>0.4 0.52 0.18</angularRateGain><maximumLinearAcceleration>2 2 2</maximumLinearAcceleration>
        <rotorConfiguration>{''.join(rotorcfg)}</rotorConfiguration></plugin>
      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher"><dimensions>3</dimensions></plugin>
    </model>"""


world = f"""<?xml version="1.0"?>
<sdf version="1.9"><world name="sar">
  <physics name="4ms" type="ignored"><max_step_size>0.004</max_step_size><real_time_factor>{RTF}</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <light type="directional" name="sun"><cast_shadows>false</cast_shadows><pose>0 0 100 0 0 0</pose>
    <diffuse>1 1 1 1</diffuse><direction>-0.3 0.1 -0.9</direction></light>
  <scene><ambient>0.8 0.8 0.8 1</ambient><background>0.7 0.8 1 1</background></scene>
  <model name="ground"><static>true</static><pose>0 50 0 0 0 0</pose>
    <link name="l"><collision name="c"><geometry><plane><normal>0 0 1</normal><size>96 144</size></plane></geometry></collision>
      <visual name="v"><geometry><plane><normal>0 0 1</normal><size>96 144</size></plane></geometry>
        <material><diffuse>1 1 1 1</diffuse><pbr><metal><albedo_map>{tex}</albedo_map><roughness>1</roughness><metalness>0</metalness></metal></pbr></material>
      </visual></link></model>
  {drone('scout0', -3, 0, True)}{drone('scout1', -1, 0, True)}{drone('scout2', 1, 0, True)}{drone('coord', 3, 0, False)}
</world></sdf>"""
open(out, "w").write(world)
print("wrote", out)
