import numpy as np
import pickle

from pathlib import Path
from functools import reduce
from typing import List

from tqdm import tqdm
from pyquaternion import Quaternion

try:
    from nuscenes import NuScenes
    from nuscenes.utils import splits
    from nuscenes.utils.data_classes import Box
    from nuscenes.utils.geometry_utils import transform_matrix
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import NuScenesEval
except:
    print("nuScenes devkit not Found!")

general_to_detection = {
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.wheelchair": "ignore",
    "human.pedestrian.stroller": "ignore",
    "human.pedestrian.personal_mobility": "ignore",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "animal": "ignore",
    "vehicle.car": "car",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.truck": "truck",
    "vehicle.construction": "construction_vehicle",
    "vehicle.emergency.ambulance": "ignore",
    "vehicle.emergency.police": "ignore",
    "vehicle.trailer": "trailer",
    "movable_object.barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone",
    "movable_object.pushable_pullable": "ignore",
    "movable_object.debris": "ignore",
    "static_object.bicycle_rack": "ignore",
}

cls_attr_dist = {
    "barrier": {
        "cycle.with_rider": 0,
        "cycle.without_rider": 0,
        "pedestrian.moving": 0,
        "pedestrian.sitting_lying_down": 0,
        "pedestrian.standing": 0,
        "vehicle.moving": 0,
        "vehicle.parked": 0,
        "vehicle.stopped": 0,
    },
    "bicycle": {
        "cycle.with_rider": 2791,
        "cycle.without_rider": 8946,
        "pedestrian.moving": 0,
        "pedestrian.sitting_lying_down": 0,
        "pedestrian.standing": 0,
        "vehicle.moving": 0,
        "vehicle.parked": 0,
        "vehicle.stopped": 0,
    },
    "bus": {
        "cycle.with_rider": 0,
        "cycle.without_rider": 0,
        "pedestrian.moving": 0,
        "pedestrian.sitting_lying_down": 0,
        "pedestrian.standing": 0,
        "vehicle.moving": 9092,
        "vehicle.parked": 3294,
        "vehicle.stopped": 3881,
    },
    "car": {
        "cycle.with_rider": 0,
        "cycle.without_rider": 0,
        "pedestrian.moving": 0,
        "pedestrian.sitting_lying_down": 0,
        "pedestrian.standing": 0,
        "vehicle.moving": 114304,
        "vehicle.parked": 330133,
        "vehicle.stopped": 46898,
    },
    "construction_vehicle": {
        "cycle.with_rider": 0,
        "cycle.without_rider": 0,
        "pedestrian.moving": 0,
        "pedestrian.sitting_lying_down": 0,
        "pedestrian.standing": 0,
        "vehicle.moving": 882,
        "vehicle.parked": 11549,
        "vehicle.stopped": 2102,
    },
    "ignore": {
        "cycle.with_rider": 307,
        "cycle.without_rider": 73,
        "pedestrian.moving": 0,
        "pedestrian.sitting_lying_down": 0,
        "pedestrian.standing": 0,
        "vehicle.moving": 165,
        "vehicle.parked": 400,
        "vehicle.stopped": 102,
    },
    "motorcycle": {
        "cycle.with_rider": 4233,
        "cycle.without_rider": 8326,
        "pedestrian.moving": 0,
        "pedestrian.sitting_lying_down": 0,
        "pedestrian.standing": 0,
        "vehicle.moving": 0,
        "vehicle.parked": 0,
        "vehicle.stopped": 0,
    },
    "pedestrian": {
        "cycle.with_rider": 0,
        "cycle.without_rider": 0,
        "pedestrian.moving": 157444,
        "pedestrian.sitting_lying_down": 13939,
        "pedestrian.standing": 46530,
        "vehicle.moving": 0,
        "vehicle.parked": 0,
        "vehicle.stopped": 0,
    },
    "traffic_cone": {
        "cycle.with_rider": 0,
        "cycle.without_rider": 0,
        "pedestrian.moving": 0,
        "pedestrian.sitting_lying_down": 0,
        "pedestrian.standing": 0,
        "vehicle.moving": 0,
        "vehicle.parked": 0,
        "vehicle.stopped": 0,
    },
    "trailer": {
        "cycle.with_rider": 0,
        "cycle.without_rider": 0,
        "pedestrian.moving": 0,
        "pedestrian.sitting_lying_down": 0,
        "pedestrian.standing": 0,
        "vehicle.moving": 3421,
        "vehicle.parked": 19224,
        "vehicle.stopped": 1895,
    },
    "truck": {
        "cycle.with_rider": 0,
        "cycle.without_rider": 0,
        "pedestrian.moving": 0,
        "pedestrian.sitting_lying_down": 0,
        "pedestrian.standing": 0,
        "vehicle.moving": 21339,
        "vehicle.parked": 55626,
        "vehicle.stopped": 11097,
    },
}

def _second_det_to_nusc_box(detection):
    box3d = detection["box3d_lidar"].detach().cpu().numpy()
    scores = detection["scores"].detach().cpu().numpy()
    labels = detection["label_preds"].detach().cpu().numpy()
    box3d[:, -1] = -box3d[:, -1] - np.pi / 2
    box_list = []
    for i in range(box3d.shape[0]):
        quat = Quaternion(axis=[0, 0, 1], radians=box3d[i, -1])
        velocity = (*box3d[i, 6:8], 0.0)
        box = Box(
            box3d[i, :3],
            box3d[i, 3:6],
            quat,
            label=labels[i],
            score=scores[i],
            velocity=velocity,
        )
        box_list.append(box)
    return box_list


def _lidar_nusc_box_to_global(nusc, boxes, sample_token):
    try:
        s_record = nusc.get("sample", sample_token)
        sample_data_token = s_record["data"]["LIDAR_TOP"]
    except:
        sample_data_token = sample_token

    sd_record = nusc.get("sample_data", sample_data_token)
    cs_record = nusc.get("calibrated_sensor", sd_record["calibrated_sensor_token"])
    pose_record = nusc.get("ego_pose", sd_record["ego_pose_token"])

    box_list = []
    for box in boxes:
        # 将检测框转换到自车坐标系
        box.rotate(Quaternion(cs_record["rotation"]))
        box.translate(np.array(cs_record["translation"]))
        # 将检测框转换到全局坐标系
        box.rotate(Quaternion(pose_record["rotation"]))
        box.translate(np.array(pose_record["translation"]))
        box_list.append(box)
    return box_list


def _get_available_scenes(nusc):
    available_scenes = []
    print("total scene num:", len(nusc.scene))
    for scene in nusc.scene:
        sample = nusc.get("sample", scene["first_sample_token"])
        sample_data = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])

        # nuScenes 数据按场景发布，因此检查首个 LiDAR 关键帧
        # 即可判断该场景的数据是否可用。
        lidar_path = nusc.get_sample_data_path(sample_data["token"])
        if not Path(lidar_path).exists():
            continue

        available_scenes.append(scene)
    print("exist scene num:", len(available_scenes))
    return available_scenes


def get_sample_data(
    nusc, sample_data_token: str, selected_anntokens: List[str] = None
):
    """
    返回数据路径以及与该 sample_data 相关的全部标注。
    注意，返回的检测框已经转换到当前传感器坐标系。
    :param sample_data_token: sample_data 的令牌。
    :param selected_anntokens: 如果提供，则仅返回指定的标注。
    :return: （数据路径、检测框列表、相机内参矩阵 <np.array: 3, 3>）
    """

    # 获取传感器记录和自车位姿记录
    sd_record = nusc.get("sample_data", sample_data_token)
    cs_record = nusc.get("calibrated_sensor", sd_record["calibrated_sensor_token"])
    sensor_record = nusc.get("sensor", cs_record["sensor_token"])
    pose_record = nusc.get("ego_pose", sd_record["ego_pose_token"])

    data_path = nusc.get_sample_data_path(sample_data_token)

    if sensor_record["modality"] == "camera":
        cam_intrinsic = np.array(cs_record["camera_intrinsic"])
    else:
        cam_intrinsic = None

    # 获取当前样本的全部标注，并将其转换到传感器坐标系
    if selected_anntokens is not None:
        boxes = list(map(nusc.get_box, selected_anntokens))
    else:
        boxes = nusc.get_boxes(sample_data_token)

    # 对检测框执行坐标系变换，并构建检测框列表
    box_list = []
    for box in boxes:
        box.velocity = nusc.box_velocity(box.token)
        # 检测框原本位于全局坐标系，此处将其转换到自车坐标系
        box.translate(-np.array(pose_record["translation"]))
        box.rotate(Quaternion(pose_record["rotation"]).inverse)

        # 将检测框从自车坐标系转换到传感器坐标系
        box.translate(-np.array(cs_record["translation"]))
        box.rotate(Quaternion(cs_record["rotation"]).inverse)

        box_list.append(box)

    return data_path, box_list, cam_intrinsic

CAM_CHANS = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT']


def get_lidar_to_image_transform(nusc, pointsensor,  camera_sensor):
    tms = []
    intrinsics = []  
    cam_paths = [] 
    for chan in CAM_CHANS:
        cam = camera_sensor[chan]

        # 点位于点云传感器坐标系，需要经过全局坐标系变换后再投影到图像平面。
        # 第一步：计算lidar到自车坐标系的转换矩阵(lidar time)
        calibrated_sensor_record_at_lidar_time = nusc.get('calibrated_sensor', pointsensor['calibrated_sensor_token'])
        car_from_lidar_at_lidar_time = transform_matrix(
            calibrated_sensor_record_at_lidar_time["translation"], Quaternion(calibrated_sensor_record_at_lidar_time["rotation"]), inverse=False
        )

        # 第二步：计算自车到世界坐标系的转换矩阵(lidar time)
        ego_pose_record_at_lidar_time = nusc.get('ego_pose', pointsensor['ego_pose_token'])
        global_from_car_at_lidar_time = transform_matrix(
            ego_pose_record_at_lidar_time["translation"],  Quaternion(ego_pose_record_at_lidar_time["rotation"]), inverse=False,
        )

        # 第三步：计算世界坐标系到自车的转换矩阵(cam time)
        ego_pose_record_at_cam_time = nusc.get('ego_pose', cam['ego_pose_token'])
        car_from_global_at_cam_time = transform_matrix(
            ego_pose_record_at_cam_time["translation"],
            Quaternion(ego_pose_record_at_cam_time["rotation"]),
            inverse=True,
        )

        # 第四步：计算自车坐标系到相机坐标系的转换矩阵(cam time)
        calibrated_sensor_record_at_cam_time = nusc.get('calibrated_sensor', cam['calibrated_sensor_token'])
        cam_from_car_at_cam_time = transform_matrix(
            calibrated_sensor_record_at_cam_time["translation"], Quaternion(calibrated_sensor_record_at_cam_time["rotation"]), inverse=True
        )

        # 因为cam下的自车坐标(在世界坐标系中的位置)和lidar下的自车坐标(在世界坐标系中的位置)不一定一样(因为传感器采集时间不同), 所以需要通过世界坐标系进行转换
        tm = reduce(
            np.dot,
            [cam_from_car_at_cam_time, car_from_global_at_cam_time, global_from_car_at_lidar_time, car_from_lidar_at_lidar_time],
        )

        cam_path, _, intrinsic = nusc.get_sample_data(cam['token'])

        tms.append(tm)
        intrinsics.append(intrinsic)
        cam_paths.append(cam_path )

    return tms, intrinsics, cam_paths  

def find_closet_camera_tokens(nusc, pointsensor, ref_sample):
    lidar_timestamp = pointsensor["timestamp"]

    min_cams = {} 

    for chan in CAM_CHANS:
        camera_token = ref_sample['data'][chan]

        cam = nusc.get('sample_data', camera_token)
        min_diff = abs(lidar_timestamp - cam['timestamp'])
        min_cam = cam

        for i in range(6):  # nuScenes 最多向前查找 6 个相机帧
            if cam['prev'] == "":
                break 

            cam = nusc.get('sample_data', cam['prev'])
            cam_timestamp = cam['timestamp']

            diff = abs(lidar_timestamp-cam_timestamp)

            if (diff < min_diff):
                min_diff = diff 
                min_cam = cam 
            
        min_cams[chan] = min_cam 

    return min_cams     


def _fill_trainval_infos(nusc, train_scenes, val_scenes, test=False, nsweeps=10, filter_zero=True):
    """
    为 nuScenes 中的每个标注关键时刻生成一条训练或验证信息。

    nuScenes 的数据层级如下：
    1. 一个 scene 是约 20 秒的连续驾驶场景，通常包含约 40 个 sample。
    2. 一个 sample 表示约 2 Hz 标注频率下的一个关键时刻，而不是整个 scene。
    3. sample_data 是单帧传感器数据的统一记录类型，既包含关键帧，也包含
       非关键帧。sample 的 data 字典只直接关联各传感器在该关键时刻对应的
       关键帧 sample_data，并通过 anns 关联该时刻的 3D 标注。
    4. LiDAR 约以 20 Hz 采集，其中与约 2 Hz sample 关键时刻对应的
       sample_data 满足 is_key_frame=True；两个关键时刻之间的非关键帧
       sample_data 满足 is_key_frame=False，通常称为 sweep。所有 LiDAR
       sample_data 通过 prev 和 next 串联。

    本函数遍历 nusc.sample，因此一个包含 39 个 sample 的 scene 通常会生成
    39 条 info。每条 info 以当前 sample 的 LIDAR_TOP 关键帧为当前帧，并沿
    prev 收集最多 nsweeps - 1 个历史 LiDAR sweep；不会读取未来帧。
    """
    from nuscenes.utils.geometry_utils import transform_matrix

    train_nusc_infos = []
    val_nusc_infos = []

    ref_lidar_channel = "LIDAR_TOP"  # 从参考 LiDAR 通道向前追溯多个 sweep，以聚合点云。

    for sample in tqdm(nusc.sample):
        """手动保存 info["sweeps"]。"""
        # 获取当前 LiDAR 关键帧的位姿和时间戳
        # 获取当前 sample 的 LiDAR 令牌
        ref_lidar_sample_data_token = sample["data"][ref_lidar_channel]
        # 获取当前 sample 的 LiDAR 记录
        ref_lidar_sample_data_record = nusc.get(
            "sample_data", ref_lidar_sample_data_token
        )
        # 获取当前 LiDAR 的传感器标定记录，其中保存 LiDAR 到自车的变换
        ref_lidar_calibrated_sensor_record = nusc.get(
            "calibrated_sensor",
            ref_lidar_sample_data_record["calibrated_sensor_token"],
        )
        # 获取当前 LiDAR 采集时刻的自车位姿记录
        ref_lidar_ego_pose_record = nusc.get(
            "ego_pose", ref_lidar_sample_data_record["ego_pose_token"]
        )
        ref_lidar_timestamp = 1e-6 * ref_lidar_sample_data_record["timestamp"]

        # 此时 ref_lidar_boxes 已转换到参考 LiDAR 坐标系；这里使用自定义方法，
        # 是因为它会为检测框补充速度信息。
        ref_lidar_path, ref_lidar_boxes, _ = get_sample_data(
            nusc, ref_lidar_sample_data_token
        )

        ref_front_camera_token = sample["data"]["CAM_FRONT"]
        ref_front_camera_path, _, ref_front_camera_intrinsic = nusc.get_sample_data(
            ref_front_camera_token
        )

        # 构建从自车坐标系到当前 LiDAR 坐标系的齐次变换矩阵
        ref_lidar_from_car = transform_matrix(
            ref_lidar_calibrated_sensor_record["translation"],
            Quaternion(ref_lidar_calibrated_sensor_record["rotation"]),
            inverse=True,
        )

        # 构建从全局坐标系到当前自车坐标系的齐次变换矩阵
        ref_car_from_global = transform_matrix(
            ref_lidar_ego_pose_record["translation"],
            Quaternion(ref_lidar_ego_pose_record["rotation"]),
            inverse=True,
        )

        ref_camera_records = {}
        # 获取所有相机传感器的数据记录
        for cam_chan in CAM_CHANS:
            camera_token = sample['data'][cam_chan]
            cam = nusc.get('sample_data', camera_token)

            ref_camera_records[cam_chan] = cam 

        # 获取点云着色所需的相机信息
        ref_cams_from_lidar, ref_cams_intrinsic, ref_cams_path = get_lidar_to_image_transform(
            nusc,
            pointsensor=ref_lidar_sample_data_record,
            camera_sensor=ref_camera_records,
        )

        info = {
            "lidar_path": ref_lidar_path,                   # 关键帧的lidar数据路径
            "cam_front_path": ref_front_camera_path,        # 关键帧对应的前摄像头图片路径
            "cam_intrinsic": ref_front_camera_intrinsic,    # 关键帧对应的前摄像头相机内参
            "token": sample["token"],                       # 当前关键帧的token
            "sweeps": [],                                   # 当前关键帧的sweep信息
            "ref_from_car": ref_lidar_from_car,             # 当前关键帧的car到lidar的变换矩阵
            "car_from_global": ref_car_from_global,         # 当前关键帧的global到car的变换矩阵
            "timestamp": ref_lidar_timestamp,               # 当前关键帧的lidar的timestamp
            "all_cams_from_lidar": ref_cams_from_lidar,     # 当前关键帧的lidar到所有相机到的变换矩阵
            "all_cams_intrinsic": ref_cams_intrinsic,       # 当前关键帧的所有相机的相机内参
            "all_cams_path": ref_cams_path                  # 当前关键帧的所有相机图片路径
        }
        sweep_sample_data_record = ref_lidar_sample_data_record
        sweeps = []
        # 当前 LiDAR 关键帧已通过 info["lidar_path"] 单独保存，下面只沿 prev
        # 回溯过去的 LiDAR 帧，不会读取当前帧之后的未来数据。需要收集
        # nsweeps - 1 个历史 sweep，具体分为三种情况：
        # 1. 历史帧充足：按时间从近到远收集最近的 nsweeps - 1 帧，收满即止。
        #    例如 nsweeps=10、当前帧为第 12 帧时，当前帧单独保存，sweeps
        #    为 [11, 10, 9, 8, 7, 6, 5, 4, 3]，不会继续读取第 2、1、0 帧。
        # 2. 历史帧不足：先收集所有可用历史帧，再重复最早的一帧直到补足数量。
        #    例如 nsweeps=10、当前帧为第 4 帧时，sweeps 为
        #    [3, 2, 1, 0, 0, 0, 0, 0, 0]。
        # 3. 当前帧是场景首帧：没有真实历史帧，使用当前帧重复填满 sweep 列表。
        #    例如 nsweeps=10、当前帧为第 0 帧时，sweeps 为
        #    [0, 0, 0, 0, 0, 0, 0, 0, 0]。
        while len(sweeps) < nsweeps - 1:
            if sweep_sample_data_record["prev"] == "":
                if len(sweeps) == 0:
                    sweep = {
                        "lidar_path": ref_lidar_path,
                        "sample_data_token": sweep_sample_data_record["token"],
                        "transform_matrix": None,
                        "time_lag": sweep_sample_data_record["timestamp"] * 0,
                        "all_cams_from_lidar": ref_cams_from_lidar,
                        "all_cams_intrinsic": ref_cams_intrinsic,
                        "all_cams_path": ref_cams_path
                    }
                    sweeps.append(sweep)
                else:
                    sweeps.append(sweeps[-1])
            else:
                sweep_sample_data_record = nusc.get(
                    "sample_data", sweep_sample_data_record["prev"]
                )

                # 获取时间上最接近当前点云的相机帧
                sweep_camera_records = find_closet_camera_tokens(
                    nusc, sweep_sample_data_record, ref_sample=sample
                )
                sweep_cams_from_lidar, sweep_cams_intrinsic, sweep_cams_path = get_lidar_to_image_transform(
                    nusc,
                    pointsensor=sweep_sample_data_record,
                    camera_sensor=sweep_camera_records,
                )

                # 获取历史 sweep 采集时刻的自车位姿
                sweep_ego_pose_record = nusc.get(
                    "ego_pose", sweep_sample_data_record["ego_pose_token"]
                )
                global_from_sweep_car = transform_matrix(
                    sweep_ego_pose_record["translation"],
                    Quaternion(sweep_ego_pose_record["rotation"]),
                    inverse=False,
                )

                # 构建从历史传感器坐标系到历史自车坐标系的齐次变换矩阵
                sweep_calibrated_sensor_record = nusc.get(
                    "calibrated_sensor",
                    sweep_sample_data_record["calibrated_sensor_token"],
                )
                sweep_car_from_lidar = transform_matrix(
                    sweep_calibrated_sensor_record["translation"],
                    Quaternion(sweep_calibrated_sensor_record["rotation"]),
                    inverse=False,
                )

                tm = reduce(
                    np.dot,
                    [
                        ref_lidar_from_car,
                        ref_car_from_global,
                        global_from_sweep_car,
                        sweep_car_from_lidar,
                    ],
                )

                sweep_lidar_path = nusc.get_sample_data_path(
                    sweep_sample_data_record["token"]
                )

                time_lag = (
                    ref_lidar_timestamp
                    - 1e-6 * sweep_sample_data_record["timestamp"]
                )

                sweep = {
                    "lidar_path": sweep_lidar_path,                             # sweep帧的lidar数据路径
                    "sample_data_token": sweep_sample_data_record["token"],     # sweep帧的lidar数据token
                    "transform_matrix": tm,                                     # sweep帧的sweep-lidar到ref-lidar的变换矩阵
                    "global_from_car": global_from_sweep_car,                   # sweep帧的car到global的变换矩阵
                    "car_from_current": sweep_car_from_lidar,                   # sweep帧的lidar到car的变换矩阵
                    "time_lag": time_lag,                                       # 时间戳差值, ref-sweep
                    "all_cams_from_lidar": sweep_cams_from_lidar,               # sweep帧的lidar到所有相机的变换矩阵
                    "all_cams_intrinsic": sweep_cams_intrinsic,                 # sweep帧的所有相机内参
                    "all_cams_path": sweep_cams_path                            # sweep帧的所有相机图像路径
                }
                sweeps.append(sweep)

        info["sweeps"] = sweeps

        assert (
            len(info["sweeps"]) == nsweeps - 1
        )
        
        if not test:
            annotations = [
                nusc.get("sample_annotation", token) for token in sample["anns"]
            ]

            mask = np.array([(anno['num_lidar_pts'] + anno['num_radar_pts'])>0 for anno in annotations], dtype=bool).reshape(-1)

            locs = np.array([b.center for b in ref_lidar_boxes]).reshape(-1, 3)
            dims = np.array([b.wlh for b in ref_lidar_boxes]).reshape(-1, 3)
            # 旧实现曾直接读取检测框四元数中的偏航角
            velocity = np.array([b.velocity for b in ref_lidar_boxes]).reshape(-1, 3)
            rots = np.array(
                [quaternion_yaw(b.orientation) for b in ref_lidar_boxes]
            ).reshape(-1, 1)
            names = np.array([b.name for b in ref_lidar_boxes])
            tokens = np.array([b.token for b in ref_lidar_boxes])
            gt_boxes = np.concatenate(
                [locs, dims, velocity[:, :2], -rots - np.pi / 2], axis=1
            )
            # 旧实现仅将位置、尺寸和旋转角拼接为真值框

            assert len(annotations) == len(gt_boxes) == len(velocity)

            if not filter_zero:
                info["gt_boxes"] = gt_boxes
                info["gt_boxes_velocity"] = velocity
                info["gt_names"] = np.array([general_to_detection[name] for name in names])
                info["gt_boxes_token"] = tokens
            else:
                info["gt_boxes"] = gt_boxes[mask, :]
                info["gt_boxes_velocity"] = velocity[mask, :]
                info["gt_names"] = np.array([general_to_detection[name] for name in names])[mask]
                info["gt_boxes_token"] = tokens[mask]

        if sample["scene_token"] in train_scenes:
            train_nusc_infos.append(info)
        else:
            val_nusc_infos.append(info)

    return train_nusc_infos, val_nusc_infos


def quaternion_yaw(q: Quaternion) -> float:
    """
    从四元数中计算偏航角。
    注意，该方法只适用于表示 LiDAR 坐标系或全局坐标系中检测框的四元数，
    不适用于相机坐标系中的检测框。
    :param q: 待处理的四元数。
    :return: 以弧度表示的偏航角。
    """

    # 将检测框朝向投影到 xy 平面
    v = np.dot(q.rotation_matrix, np.array([1, 0, 0]))

    # 使用反正切函数计算偏航角
    yaw = np.arctan2(v[1], v[0])

    return yaw


def create_nuscenes_infos(root_path, version="v1.0-trainval", nsweeps=10, filter_zero=True):
    available_vers = ["v1.0-trainval", "v1.0-test", "v1.0-mini"]
    assert version in available_vers
    nusc = NuScenes(version=version, dataroot=root_path, verbose=True)
    if version == "v1.0-trainval":
        train_scenes = splits.train
        # 调试时可先随机打乱训练场景，再抽取其中一部分
        val_scenes = splits.val
    elif version == "v1.0-test":
        train_scenes = splits.test
        val_scenes = []
    elif version == "v1.0-mini":
        train_scenes = splits.mini_train
        val_scenes = splits.mini_val
    else:
        raise ValueError("unknown")
    test = "test" in version
    root_path = Path(root_path)
    # 过滤出数据文件实际存在的场景，以兼容只下载了部分数据集的情况
    available_scenes = _get_available_scenes(nusc)
    available_scene_names = [s["name"] for s in available_scenes]
    train_scenes = list(filter(lambda x: x in available_scene_names, train_scenes))
    val_scenes = list(filter(lambda x: x in available_scene_names, val_scenes))
    train_scenes = set(
        [
            available_scenes[available_scene_names.index(s)]["token"]
            for s in train_scenes
        ]
    )
    val_scenes = set(
        [available_scenes[available_scene_names.index(s)]["token"] for s in val_scenes]
    )
    if test:
        print(f"test scene: {len(train_scenes)}")
    else:
        print(f"train scene: {len(train_scenes)}, val scene: {len(val_scenes)}")

    train_nusc_infos, val_nusc_infos = _fill_trainval_infos(
        nusc, train_scenes, val_scenes, test, nsweeps=nsweeps, filter_zero=filter_zero
    )

    if test:
        print(f"test sample: {len(train_nusc_infos)}")
        with open(
            root_path / "infos_test_{:02d}sweeps_withvelo.pkl".format(nsweeps), "wb"
        ) as f:
            pickle.dump(train_nusc_infos, f)
    else:
        print(
            f"train sample: {len(train_nusc_infos)}, val sample: {len(val_nusc_infos)}"
        )
        with open(
            root_path / "infos_train_{:02d}sweeps_withvelo_filter_{}.pkl".format(nsweeps, filter_zero), "wb"
        ) as f:
            pickle.dump(train_nusc_infos, f)
        with open(
            root_path / "infos_val_{:02d}sweeps_withvelo_filter_{}.pkl".format(nsweeps, filter_zero), "wb"
        ) as f:
            pickle.dump(val_nusc_infos, f)


def eval_main(nusc, eval_version, res_path, eval_set, output_dir):
    # 如需在此处重新创建数据集对象，可根据版本和根目录实例化 NuScenes
    cfg = config_factory(eval_version)

    nusc_eval = NuScenesEval(
        nusc,
        config=cfg,
        result_path=res_path,
        eval_set=eval_set,
        output_dir=output_dir,
        verbose=True,
    )
    metrics_summary = nusc_eval.main(plot_examples=10,)
