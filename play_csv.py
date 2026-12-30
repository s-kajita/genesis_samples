import os
import csv
from datetime import datetime
import numpy as np
import genesis as gs
from genesis.utils.geom import quat_to_xyz, inv_transform_by_quat
import sys
from collections import deque     # dequeはリングバッファ
import matplotlib.pyplot as plt

if len(sys.argv) == 1:
    print(f"Usage: {os.path.basename(__file__)} pattern_name.csv")
    sys.exit(0)

#fname = f"patterns/{sys.argv[1]}"
fname = f"../Meridian_consoleS/patterns/{sys.argv[1]}"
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

# ログファイルの関節順 (Meridian_consoleS.pyのKHR3HV_JOINT_NAMESと同じ)
KHR3HV_JOINT_NAMES = [
    'c_head_yaw',  'l_shoulder_pitch', 'l_shoulder_roll', 'l_elbow_yaw', 'l_elbow_pitch',
    'l_hip_yaw', 'l_hip_roll', 'l_hip_pitch', 'l_knee_pitch', 'l_ankle_pitch', 'l_ankle_roll',
    'c_chest_yaw', 'r_shoulder_pitch', 'r_shoulder_roll', 'r_elbow_yaw', 'r_elbow_pitch',
    'r_hip_yaw', 'r_hip_roll', 'r_hip_pitch', 'r_knee_pitch', 'r_ankle_pitch', 'r_ankle_roll',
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

# 現在姿勢からパターン初期姿勢までの補間 (Meridian_consoleS.pyのplay_csvと同じ3次補間)
Ttrans = 1.0  # [s] 補間時間
N_trans = int(round(Ttrans/Dtime))

def calcS(t, T):
    """s(0)=0, s(T)=1, 両端で速度0となる3次多項式"""
    u = np.clip(t/T, 0.0, 1.0)
    return 3.0*u**2 - 2.0*u**3

pos_start = robot.get_dofs_position(leg_dofs).cpu().numpy()
pos_goal = q_pattern[0]
s = calcS(np.arange(N_trans)*Dtime, Ttrans)[:,None]
q_trans = (1-s)*pos_start + s*pos_goal
q_play = np.vstack([q_trans, q_pattern])   # 補間 + パターン

MAX_LOG_SIZE = 1000 + N_trans
simT = deque([],maxlen=MAX_LOG_SIZE)
dofs_log = deque([],maxlen=MAX_LOG_SIZE)
qref_log = deque([],maxlen=MAX_LOG_SIZE)
frame_log = deque([],maxlen=MAX_LOG_SIZE)
acc_log = deque([],maxlen=MAX_LOG_SIZE)
gyro_log = deque([],maxlen=MAX_LOG_SIZE)
rpy_log = deque([],maxlen=MAX_LOG_SIZE)

GRAVITY = np.array([0.0, 0.0, 9.81])

def get_imu():
    """base_linkの加速度[m/s^2](静止時z=+g), 角速度[deg/s], roll/pitch/yaw[deg] (機体座標系)"""
    quat = base_link.get_quat().cpu().numpy().reshape(4)
    acc_w = robot.get_links_acc([base_link.idx_local]).cpu().numpy().reshape(3)
    ang_w = base_link.get_ang().cpu().numpy().reshape(3)
    acc = inv_transform_by_quat(acc_w + GRAVITY, quat)
    gyro = np.rad2deg(inv_transform_by_quat(ang_w, quat))
    rpy = quat_to_xyz(quat, rpy=True, degrees=True)
    return acc.tolist(), gyro.tolist(), rpy.tolist()

def save_log_file():
    """Meridian_consoleS.pyのsave_log_file()と同じ列構成で保存。実機固有の列(通信・ESP32)は空欄"""
    os.makedirs('logs', exist_ok=True)   # logsディレクトリがなければ作成
    logfile_name = datetime.now().strftime('logs/log_%Y%m%d_%H%M%S.csv')   # 日時でユニークなファイル名
    print(f"Save {logfile_name}")
    order = [joint_names.index(name) for name in KHR3HV_JOINT_NAMES]
    qd_deg = np.rad2deg(np.array(qref_log))[:,order].tolist()   # 指令値 [deg]
    q_deg = np.rad2deg(np.array(dofs_log))[:,order].tolist()    # 計測値 [deg]

    labels = ['Tcycle','board_frame','pc_frame']+[name+'_d' for name in KHR3HV_JOINT_NAMES]+KHR3HV_JOINT_NAMES
    labels += ['tau_udp']+['esp32_time'+str(i) for i in [0,1,2,3]]+['tau_avg']
    labels += ['acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z','roll','pitch','yaw']
    with open(logfile_name, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(labels)
        for i in range(len(simT)):
            logdata = [simT[i]-simT[0], '', frame_log[i]] + qd_deg[i] + q_deg[i]
            logdata += ['']*6   # tau_udp, esp32_time0-3, tau_avg
            logdata += acc_log[i] + gyro_log[i] + rpy_log[i]
            writer.writerow(logdata)

#camera.start_recording()
base_q = np.array([0.,0.,0., 0.,0.,0.])

for i,qref in enumerate(q_play):
    simT.append(i*Dtime)
    dofs_log.append(robot.get_dofs_position(leg_dofs).tolist())
    qref_log.append(qref)
    frame_log.append(i)
    acc, gyro, rpy = get_imu()
    acc_log.append(acc)
    gyro_log.append(gyro)
    rpy_log.append(rpy)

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

save_log_file()


plt_idx = [1]
plt_names = [joint_names[n] for n in plt_idx]
dofs_data = np.array(dofs_log)
qref_data = np.array(qref_log)

#================ show graph =======================
plt.figure()
#plt.subplot(211)
plt.plot(simT,np.rad2deg(dofs_data[:,plt_idx]))
plt.plot(simT,np.rad2deg(qref_data[:,plt_idx]),'--')
plt.ylabel('[deg]')
plt.xlabel('time [s]')
plt.title(f"{os.path.basename(__file__)}  kp={kp},kd={kd},armature={armature}")
plt.legend(plt_names)

#================ finish =======================
plt.show(block=False)
input('Hit enter to close figs')
plt.close("all")

