import os
import numpy as np
import genesis as gs
import sys
from collections import deque     # dequeはリングバッファ
import matplotlib.pyplot as plt

if len(sys.argv) == 1:
    print(f"Usage: {os.path.basename(__file__)} pattern_name.csv")
    sys.exit(0)

fname = f"patterns/{sys.argv[1]}"
print("Pattern file: ",fname)
q_pattern = np.loadtxt(fname, delimiter=',')

# 時刻配列
Dtime = 0.01  # [s]  = 100Hz
N = len(q_pattern)
time = np.array(range(N+1),float)*Dtime

#-------------------- Genesisの初期化 ----------------
gs.init(backend=gs.cpu, logging_level="warning")


CameraPos = (0.7, -0.7, 0.7)
CameraLookAt = (0.0, 0.0, 0.25)

# シーンの作成
scene = gs.Scene(
    show_viewer=True,

    sim_options=gs.options.SimOptions(
        dt=Dtime,
    ),

    viewer_options=gs.options.ViewerOptions(
        camera_pos= CameraPos,
        camera_lookat= CameraLookAt,
    ),
)

# 床の追加
scene.add_entity(gs.morphs.Plane())

# KHR-3HV
base_pos  = [0.0, 0.0, 0.256]     #本体の初期高さ
base_quat = [1.0, 0.0, 0.0, 0.0] #本体の初期姿勢
robot = scene.add_entity(
    gs.morphs.URDF(
        file="../assets/khr3hv/urdf/khr3hv_d.urdf", 
        pos =base_pos,
        quat=base_quat,
    ),
)

# シーンの構築
scene.build()
#robot.set_dofs_armature([0]*6+[0.01]*22)

base_link = robot.get_link("base_link")
r_foot = robot.get_link("r_foot")
l_foot = robot.get_link("l_foot")

print("r_foot:",r_foot.get_pos().cpu().numpy())

joint_names = [
    "c_chest_yaw",
    "c_head_yaw",

    "l_shoulder_pitch",
    "l_shoulder_roll",
    "l_elbow_yaw",
    "l_elbow_pitch",

    "r_shoulder_pitch",
    "r_shoulder_roll",
    "r_elbow_yaw",
    "r_elbow_pitch",
   
    "l_hip_yaw",
    "l_hip_roll",
    "l_hip_pitch",
    "l_knee_pitch",
    "l_ankle_pitch",
    "l_ankle_roll",

    "r_hip_yaw",
    "r_hip_roll",
    "r_hip_pitch",
    "r_knee_pitch",
    "r_ankle_pitch",
    "r_ankle_roll",
]

leg_dofs = [
    robot.get_joint(name).dofs_idx_local[0]
    for name in joint_names
]

joint2robot = np.argsort(leg_dofs)

# --------------------------------------------------
# 5. 左右足部の目標姿勢
# --------------------------------------------------

left_pos_ini = np.array([0.0168, 0.0177, 0.024])
right_pos_ini = np.array([0.0168, -0.0177, 0.024])

left_quat = np.array([1.0, 0.0, 0.0, 0.0])
right_quat = np.array([1.0, 0.0, 0.0, 0.0])

q_init = robot.get_qpos().clone()

############ 制御ゲインの設定 ############
kp = 20.0
kd = 0.8
armature = 0.02

# 位置ゲインの設定
robot.set_dofs_kp( kp, leg_dofs)
# 速度ゲインの設定
robot.set_dofs_kv( kd, leg_dofs)
# armatureの設定
robot.set_dofs_armature(armature, leg_dofs)

#------------------- 動力学シミュレーション ---------------------
print("Dynamic simulation")

MAX_LOG_SIZE = 1000
simT = deque([],maxlen=MAX_LOG_SIZE)
dofs_log = deque([],maxlen=MAX_LOG_SIZE)

#camera.start_recording()
base_q = np.array([0.,0.,0., 0.,0.,0.])

for i,qref in enumerate(q_pattern):
    simT.append(i*Dtime)
    dofs_log.append(robot.get_dofs_position(leg_dofs).tolist())

    full_q = np.concatenate([base_q,qref[joint2robot]])
    robot.control_dofs_position(full_q)
    scene.step()
    # 動画のフレームを記録
    #if i % 3 == 0:
    #    camera.render()


for n in range(50):
    scene.step()
    # 動画のフレームを記録
    #if n % 3 == 0:
    #    camera.render()

#input("Press Enter to exit...")


plt_idx = [1]
plt_names = [joint_names[n] for n in plt_idx]
dofs_data = np.array(dofs_log)
pattern_data = np.array(q_pattern)

#================ show graph =======================
plt.figure()
#plt.subplot(211)
plt.plot(simT,np.rad2deg(dofs_data[:,plt_idx]))
plt.plot(simT,np.rad2deg(pattern_data[:-1,plt_idx]),'--')
plt.ylabel('[deg]')
plt.xlabel('time [s]')
plt.title(f"{os.path.basename(__file__)}  kp={kp},kd={kd},armature={armature}")
plt.legend(plt_names)

#================ finish =======================
plt.show(block=False)
input('Hit enter to close figs')
plt.close("all")

