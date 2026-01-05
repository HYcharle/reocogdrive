from typing import Any, Dict, List, Union, Tuple
from pathlib import Path
from dataclasses import asdict
from datetime import datetime
import traceback
import logging
import lzma
import pickle
import os
import uuid
import glob
import torch
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
import pickle
import io
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
import pandas as pd
import cv2
import numpy as np
from PIL import Image
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Arrow
import json
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.utils.multithreading.worker_utils import worker_map

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataloader import SceneLoader, SceneFilter, MetricCacheLoader
from navsim.common.dataclasses import SensorConfig
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.metric_caching.metric_cache import MetricCache

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"

class InferenceSampler(torch.utils.data.sampler.Sampler):
    def __init__(self, size):
        self._size = int(size)
        assert size > 0
        self._rank = dist.get_rank()
        self._world_size = dist.get_world_size()
        self._local_indices = self._get_local_indices(size, self._world_size, self._rank)

    @staticmethod
    def _get_local_indices(total_size, world_size, rank):
        shard_size = total_size // world_size
        left = total_size % world_size
        shard_sizes = [shard_size + int(r < left) for r in range(world_size)]

        begin = sum(shard_sizes[:rank])
        end = min(sum(shard_sizes[:rank + 1]), total_size)
        return range(begin, end)

    def __iter__(self):
        yield from self._local_indices

    def __len__(self):
        return len(self._local_indices)


# def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Dict[str, Any]]:
#     """
#     Helper function to run PDMS evaluation in.
#     :param args: input arguments
#     """
#     node_id = int(os.environ.get("NODE_RANK", 0))
#     thread_id = str(uuid.uuid4())
#     logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

#     log_names = [a["log_file"] for a in args]
#     tokens = [t for a in args for t in a["tokens"]]
#     cfg: DictConfig = args[0]["cfg"]

#     simulator: PDMSimulator = instantiate(cfg.simulator)
#     scorer: PDMScorer = instantiate(cfg.scorer)
#     assert (
#         simulator.proposal_sampling == scorer.proposal_sampling
#     ), "Simulator and scorer proposal sampling has to be identical"
#     agent: AbstractAgent = instantiate(cfg.agent)
#     agent.initialize()

#     metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
#     scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
#     scene_filter.log_names = log_names
#     scene_filter.tokens = tokens
#     scene_loader = SceneLoader(
#         sensor_blobs_path=Path(cfg.sensor_blobs_path),
#         data_path=Path(cfg.navsim_log_path),
#         scene_filter=scene_filter,
#         sensor_config=agent.get_sensor_config(),
#         load_image_path=True
#     )


#     tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
#     tokens_to_evaluate = sorted(tokens_to_evaluate) 
    
#     pdm_results: List[Dict[str, Any]] = []
#     for idx, (token) in enumerate(tokens_to_evaluate):
#         if dist.get_rank() == 0:
#             logger.info(f"Rank {dist.get_rank()} processing scenario {idx+1} / {len(tokens_to_evaluate)} in thread_id={thread_id}, node_id={node_id}")

#         score_row: Dict[str, Any] = {"token": token, "valid": True}
#         try:
#             metric_cache_path = metric_cache_loader.metric_cache_paths[token]
#             with lzma.open(metric_cache_path, "rb") as f:
#                 metric_cache: MetricCache = pickle.load(f)

#             requires_scene = False
#             agent_input = scene_loader.get_agent_input_from_token(token)
#             if requires_scene:
#                 scene = scene_loader.get_scene_from_token(token)
#                 trajectory = agent.compute_trajectory(agent_input, scene)
#             else:
#                 trajectory = agent.compute_trajectory(agent_input)
#             pdm_result = pdm_score(
#                 metric_cache=metric_cache,
#                 model_trajectory=trajectory,
#                 future_sampling=simulator.proposal_sampling,
#                 simulator=simulator,
#                 scorer=scorer,
#             )
#             score_row.update(asdict(pdm_result))
#             score_row['rank'] = dist.get_rank()
#         except Exception as e:
#             logger.warning(f"----------- Agent failed for token {token}:")
#             traceback.print_exc()
#             score_row["valid"] = False

#         pdm_results.append(score_row)
#     serialized_score_rows = pickle.dumps(pdm_results)
#     return serialized_score_rows
def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Dict[str, Any]]:
    """
    Helper function to run PDMS evaluation in.
    :param args: input arguments
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert (
        simulator.proposal_sampling == scorer.proposal_sampling
    ), "Simulator and scorer proposal sampling has to be identical"
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
        load_image_path=True
    )


    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    tokens_to_evaluate = sorted(tokens_to_evaluate) 
    
    pdm_results: List[Dict[str, Any]] = []
    for idx, (token) in enumerate(tokens_to_evaluate):
        if dist.get_rank() == 0:
            logger.info(f"Rank {dist.get_rank()} processing scenario {idx+1} / {len(tokens_to_evaluate)} in thread_id={thread_id}, node_id={node_id}")

        score_row: Dict[str, Any] = {"token": token, "valid": True}
        
        metric_cache_path = metric_cache_loader.metric_cache_paths[token]
        with lzma.open(metric_cache_path, "rb") as f:
            metric_cache: MetricCache = pickle.load(f)

        requires_scene = False
        agent_input = scene_loader.get_agent_input_from_token(token)

        # 获取data目录下的所有json文件
        data_dir = "/D2/NXT/vlm/dataset/MOGO/test_data/2O-bags/20251210141637/recogdrive"
        json_files = sorted(glob.glob(os.path.join(data_dir, "*.json")))

        # 依次处理每个json文件
        for json_path in json_files:
            # if requires_scene:
            #     scene = scene_loader.get_scene_from_token(token)
            #     trajectory = agent.compute_trajectory(agent_input, scene)
            # else:

            trajectory = agent.compute_trajectory(agent_input, json_path)

            # 可视化轨迹到图片上
            visualize_trajectory_on_image(trajectory, agent_input, json_path)

        # pdm_result = pdm_score(
        #     metric_cache=metric_cache,
        #     model_trajectory=trajectory,
        #     future_sampling=simulator.proposal_sampling,
        #     simulator=simulator,
        #     scorer=scorer,
        # )
        # score_row.update(asdict(pdm_result))
        # score_row['rank'] = dist.get_rank()
    #     except Exception as e:
    #         logger.warning(f"----------- Agent failed for token {token}:")
    #         traceback.print_exc()
    #         score_row["valid"] = False

    #     pdm_results.append(score_row)
    # serialized_score_rows = pickle.dumps(pdm_results)
    return 0

def broadcast_object(obj: Any, device: torch.device, src: int = 0) -> Any:
    """
    Helper function to broadcast an object from the source rank to all other processes.
    :param obj: Object to broadcast.
    :param device: Device to use for tensor operations.
    :param src: Source rank.
    :return: Broadcasted object.
    """
    if dist.get_rank() == src:
        buffer = pickle.dumps(obj)
        tensor = torch.ByteTensor(list(buffer)).to(device)
        size_tensor = torch.tensor(len(tensor)).to(device)
        dist.broadcast(size_tensor, src=src)
        dist.broadcast(tensor, src=src)
    else:
        size_tensor = torch.tensor(0).to(device)
        dist.broadcast(size_tensor, src=src)
        tensor = torch.ByteTensor(size_tensor.item()).to(device)
        dist.broadcast(tensor, src=src)
        buffer = tensor.cpu().numpy().tobytes()
        obj = pickle.loads(buffer)
    return obj


def plot_trajectory_bev_matplotlib(trajectory_points, ground_truth_points=None, figsize=(8, 8)):
    """
    参考Senna的轨迹绘制方式，使用matplotlib绘制BEV轨迹

    Args:
        trajectory_points: (N, 3) 数组，包含预测轨迹点 [x, y, heading]
        ground_truth_points: (N, 3) 数组，包含真值轨迹点 [x, y, heading]，可选
        figsize: 图形尺寸

    Returns:
        numpy数组形式的图像
    """
    if len(trajectory_points) == 0:
        # 返回一个空白图像
        fig, ax = plt.subplots(figsize=figsize)
        plt.close(fig)
        return np.ones((int(figsize[1]*100), int(figsize[0]*100), 3), dtype=np.uint8) * 255

    # 转换轨迹数据为Senna格式
    ego_navi_coords = {}
    for i, point in enumerate(trajectory_points):
        x, y, heading = point
        ego_navi_coords[f"step_{i}"] = {"x": x, "y": y}

    # 实现坐标系的转换显示 (参考Senna代码)
    coords_swapped = {
        step: {"x": -values["y"], "y": values["x"]}
        for step, values in ego_navi_coords.items()
    }

    # 提取 x 和 y 坐标
    steps = sorted(coords_swapped.keys(), key=lambda s: int(s.split('_')[-1]))
    x_vals = [coords_swapped[step]["x"] for step in steps]
    y_vals = [coords_swapped[step]["y"] for step in steps]

    # 创建图形
    fig, ax = plt.subplots(figsize=figsize)

    # 设置白色背景
    ax.set_facecolor('white')

    # 绘制轨迹线
    if len(x_vals) > 1:
        ax.plot(x_vals, y_vals, color='blue', linewidth=3, zorder=1)

    # 绘制轨迹点
    ax.scatter(x_vals, y_vals, color='blue', s=80, zorder=2, marker='o')

    # 将原点与第一个预测点连接起来（若存在），不单独标注起点
    if len(x_vals) > 0:
        first_pt = (x_vals[0], y_vals[0])
        # 画从原点(0,0)到第一个点的连接线，使用与预测轨迹相同的样式
        ax.plot([0, first_pt[0]], [0, first_pt[1]], color='blue', linewidth=3, zorder=1)

    # 标记终点（绿色）
    if len(x_vals) > 1:
        ax.plot(x_vals[-1], y_vals[-1], 'go', markersize=15, label='End', zorder=4)

    # 绘制车辆当前位置（原点），不使用过大的红点以免遮挡
    ax.scatter([0], [0], color='red', s=80, marker='s', label='Vehicle', zorder=5)

    # 绘制真值轨迹（如果提供）——使用更清晰的颜色与样式：仅线与点
    if ground_truth_points is not None and len(ground_truth_points) > 0:
        # 转换真值轨迹数据
        gt_coords = {}
        for i, point in enumerate(ground_truth_points):
            x, y, heading = point
            gt_coords[f"gt_step_{i}"] = {"x": x, "y": y}

        # 坐标系转换
        gt_coords_swapped = {
            step: {"x": -values["y"], "y": values["x"]}
            for step, values in gt_coords.items()
        }

        # 提取坐标
        gt_steps = sorted(gt_coords_swapped.keys(), key=lambda s: int(s.split('_')[-1]))
        gt_x_vals = [gt_coords_swapped[step]["x"] for step in gt_steps]
        gt_y_vals = [gt_coords_swapped[step]["y"] for step in gt_steps]

        # 绘制真值轨迹：使用深紫色（magenta）实线和圆点，去掉杂散标记，突出对比
        if len(gt_x_vals) > 1:
            ax.plot(gt_x_vals, gt_y_vals, color='magenta', linewidth=2, linestyle='-', zorder=2, label='Ground Truth')

        # 绘制真值轨迹点（小圆点）
        ax.scatter(gt_x_vals, gt_y_vals, color='magenta', s=30, zorder=3, marker='o', label='GT Points')

    # 设置坐标轴标签
    ax.set_xlabel('Y (Left positive)', fontsize=12)
    ax.set_ylabel('X (Forward positive)', fontsize=12)
    ax.set_title('BEV Trajectory View', fontsize=14)

    # 设置网格
    ax.grid(True, alpha=0.3)

    # 设置等比例显示
    ax.set_aspect('equal', adjustable='box')

    # 添加图例
    ax.legend(loc='upper right')

    # 设置X轴范围为0-30m
    ax.set_xlim(-15, 15)  # Y轴范围（左右）
    ax.set_ylim(0, 30)    # X轴范围（前后），0-30m

    # 调整布局
    plt.tight_layout()

    # 将图像转换为numpy数组
    fig.canvas.draw()
    try:
        # 新版本matplotlib
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        width, height = fig.canvas.get_width_height()
        buf = buf.reshape((height, width, 4))  # RGBA
        buf = buf[:, :, :3]  # 转换为RGB，去掉alpha通道
    except AttributeError:
        # 旧版本matplotlib，使用tostring_rgb()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close(fig)  # 关闭图形以释放内存

    return buf


def visualize_trajectory_on_image(trajectory, agent_input, json_path):
    """
    将轨迹映射到前置摄像头图片上进行可视化

    Args:
        trajectory: Trajectory对象，包含poses (N, 3) 格式 [x, y, heading]
        agent_input: AgentInput对象，包含cameras信息
        json_path: JSON文件路径，用于生成输出文件名
    """
    try:
        # 从主JSON文件中获取图片路径
        main_json_path = "/D2/NXT/vlm/dataset/MOGO/test_data/2O-bags/20251210141637/20251210141637-1765347397140360221-rosmaster-JLBJA20073D/20251210141637-1765347397140360221-rosmaster-JLBJA20073D.json"

        with open(main_json_path, 'r') as f:
            main_data = json.load(f)

        if 'cameras' not in main_data or 'front' not in main_data['cameras']:
            print(f"[WARN] No front camera data found in main JSON")
            return

        front_camera_data = main_data['cameras']['front']
        if 'image_paths' not in front_camera_data or not front_camera_data['image_paths']:
            print(f"[WARN] No image paths found for front camera")
            return

        # 优先从当前帧 json_path 中读取 cameras->cam_f0->image 作为左侧图片，
        # 若不可用则回退到主 JSON 的 front image_paths[0]
        image_path = None
        try:
            with open(json_path, 'r') as jf:
                sample = json.load(jf)
            # 支持多种字段名：'cameras' 或 'cams'
            cam_entry = None
            if isinstance(sample, dict):
                if 'cameras' in sample and isinstance(sample['cameras'], dict):
                    cam_entry = sample['cameras'].get('cam_f0') or sample['cameras'].get('front')
                if cam_entry is None and 'cams' in sample and isinstance(sample['cams'], dict):
                    cam_entry = sample['cams'].get('cam_f0') or sample['cams'].get('front')

            if cam_entry is not None:
                # cam_entry 可能是路径字符串或字典包含 'image'/'data_path'
                if isinstance(cam_entry, str):
                    image_path = cam_entry
                elif isinstance(cam_entry, dict):
                    if 'image' in cam_entry:
                        image_path = cam_entry['image']
                    elif 'data_path' in cam_entry:
                        image_path = cam_entry['data_path']
        except Exception:
            image_path = None

        # 回退到主JSON的 front 图片
        if not image_path:
            image_path = front_camera_data['image_paths'][0]

        # 检查图片路径是否存在
        if not Path(image_path).exists():
            print(f"[WARN] Image path does not exist: {image_path}")
            return

        # 读取图片
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[WARN] Failed to load image: {image_path}")
            return

        # 从agent_input获取相机参数（如果可用）
        intrinsics = None
        if agent_input.cameras and len(agent_input.cameras) > 0:
            current_cameras = agent_input.cameras[-1]
            if hasattr(current_cameras, 'cam_f0') and current_cameras.cam_f0 is not None:
                cam_f0 = current_cameras.cam_f0
                intrinsics = cam_f0.intrinsics

        # 如果agent_input中没有相机参数，使用默认的相机内参
        if intrinsics is None:
            # 默认的相机内参 (可以根据实际情况调整)
            height, width = image.shape[:2]
            fx = width / 2.0  # 焦距x
            fy = height / 2.0  # 焦距y
            cx = width / 2.0   # 主点x
            cy = height / 2.0  # 主点y
            intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
            print(f"[INFO] Using default camera intrinsics: fx={fx}, fy={fy}, cx={cx}, cy={cy}")

        # 创建可视化目录
        visual_dir = Path("/D2/NXT/vlm/chenhaiying/recogdrive-main/visual")
        visual_dir.mkdir(exist_ok=True)

        # 获取轨迹点
        trajectory_points = trajectory.poses  # (N, 3) [x, y, heading]

        # ==================== 相机视图轨迹可视化 ====================
        # 投影轨迹点到图像平面
        projected_points = []
        for point in trajectory_points:
            x, y, heading = point

            # 将轨迹点从车辆局部坐标系转换到相机坐标系
            # 假设轨迹点在车辆前方，z设置为0（地面平面）
            # 简单的坐标变换：车辆坐标系 -> 相机坐标系
            # 这里使用简化的变换，假设相机安装在车辆前部
            point_3d = np.array([x, y, 0.0, 1.0])  # 齐次坐标 [x, y, z, 1]

            # 使用相机内参进行投影
            fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]

            # 简单的透视投影
            # 假设点在相机前方（z > 0），这里我们将y坐标反转（因为图像坐标系y向下）
            if abs(point_3d[0]) > 0.1:  # 只投影x方向有意义的点
                # 使用简单的pinhole模型，将3D点投影到2D图像平面
                # 这里使用一个简化的距离假设，将轨迹点放置在相机前方固定距离处
                z_distance = 10.0  # 假设轨迹点在10米前方
                u = fx * (point_3d[0] / z_distance) + cx
                v = fy * (-point_3d[1] / z_distance) + cy  # y坐标反转

                # 检查点是否在图像范围内
                height, width = image.shape[:2]
                if 0 <= u < width and 0 <= v < height:
                    projected_points.append((int(u), int(v)))

        # 在图片上绘制轨迹
        camera_view = image.copy()
        if len(projected_points) > 1:
            # 绘制轨迹线
            for i in range(len(projected_points) - 1):
                pt1 = projected_points[i]
                pt2 = projected_points[i + 1]
                cv2.line(camera_view, pt1, pt2, (0, 255, 0), 3)  # 绿色线条

            # 绘制轨迹点
            for point in projected_points:
                cv2.circle(camera_view, point, 5, (255, 0, 0), -1)  # 蓝色圆点

        # ==================== BEV（鸟瞰图）轨迹可视化 ====================
        # 仅绘制预测轨迹，不加载或显示真值轨迹
        ground_truth_points = None

        # 使用matplotlib绘制BEV轨迹（参考Senna的绘制方式）
        bev_image = plot_trajectory_bev_matplotlib(trajectory_points, ground_truth_points, figsize=(8, 8))

        # 将RGB转换为BGR（OpenCV格式）
        bev_image = cv2.cvtColor(bev_image, cv2.COLOR_RGB2BGR)

        # ==================== 组合两个视图 ====================
        # 调整图像尺寸以便组合
        camera_height, camera_width = camera_view.shape[:2]
        bev_resized = cv2.resize(bev_image, (camera_width, camera_height))

        # 创建组合图像（左右排列）
        combined_height = camera_height
        combined_width = camera_width * 2
        combined_image = np.ones((combined_height, combined_width, 3), dtype=np.uint8) * 255  # 白色背景

        # 左半部分：相机视图
        combined_image[:, :camera_width] = camera_view

        # 右半部分：BEV视图
        combined_image[:, camera_width:] = bev_resized

        # 添加标签 (相机视图使用白色文字，BEV视图使用黑色文字)
        cv2.putText(combined_image, "Camera View", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(combined_image, "BEV View", (camera_width + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

        # 生成输出文件名
        json_filename = Path(json_path).stem
        output_path = visual_dir / f"{json_filename}_trajectory_combined.jpg"

        # 保存可视化结果
        cv2.imwrite(str(output_path), combined_image)
        print(f"[INFO] Combined trajectory visualization saved to: {output_path}")

    except Exception as e:
        print(f"[ERROR] Failed to visualize trajectory for {json_path}: {e}")
        import traceback
        traceback.print_exc()


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    :param cfg: omegaconf dictionary
    """
    local_rank = int(os.getenv('LOCAL_RANK', 0))
    world_size = int(os.getenv('WORLD_SIZE', 1))
    rank = int(os.getenv('RANK', 0))

    dist.init_process_group(
        backend='nccl',
        world_size=world_size,
        rank=rank,
    )
    
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')

    build_logger(cfg)
    worker = build_worker(cfg)


    scene_loader = SceneLoader(
            sensor_blobs_path=None,
            data_path=Path(cfg.navsim_log_path),
            scene_filter=instantiate(cfg.train_test_split.scene_filter),
            sensor_config=SensorConfig.build_no_sensors(),
        )
    if rank == 0:
        metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
        tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
        tokens_to_evaluate = sorted(tokens_to_evaluate)  
        num_missing_metric_cache_tokens = len(set(scene_loader.tokens) - set(metric_cache_loader.tokens))
        num_unused_metric_cache_tokens = len(set(metric_cache_loader.tokens) - set(scene_loader.tokens))
        if num_missing_metric_cache_tokens > 0:
            logger.warning(f"Missing metric cache for {num_missing_metric_cache_tokens} tokens. Skipping these tokens.")
        if num_unused_metric_cache_tokens > 0:
            logger.warning(f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens.")
    else:
        tokens_to_evaluate = []

    tokens_to_evaluate = broadcast_object(tokens_to_evaluate, device=device, src=0)


    logger.info("Starting pdm scoring of %s scenarios...", str(len(tokens_to_evaluate)))

    sampler = InferenceSampler(len(tokens_to_evaluate))

    data_points = []
    for idx in sampler:
        token = tokens_to_evaluate[idx]
        log_file = scene_loader.token_to_log_file[token] 
        data_points.append({
            "cfg": cfg,
            "log_file": log_file,
            "tokens": [token],
        })

    serialized_score_rows = run_pdm_score(data_points)


    device = torch.device("cpu" if not torch.cuda.is_available() else "cuda")

    serialized_tensor = torch.ByteTensor(list(serialized_score_rows)).to(device)

    local_size = len(serialized_tensor)
    size_list = [torch.tensor(local_size).to(device) for _ in range(dist.get_world_size())]
    dist.all_gather(size_list, torch.tensor(local_size).to(device))

    max_size = max(size_list).item() 

    if local_size < max_size:
        padded_tensor = torch.cat([serialized_tensor, torch.zeros(max_size - local_size, dtype=torch.uint8).to(device)])
    else:
        padded_tensor = serialized_tensor

    gathered_results = [torch.empty_like(padded_tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered_results, padded_tensor)

    if dist.get_rank() == 0:
        final_results = []
        for gathered_tensor in gathered_results:
            gathered_tensor = gathered_tensor[:local_size]  
            serialized_data = gathered_tensor.cpu().numpy().tobytes()
            final_results.extend(pickle.loads(serialized_data))  # 
    
        pdm_score_df = pd.DataFrame(final_results)

        num_sucessful_scenarios = pdm_score_df["valid"].sum()
        num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
        average_row = pdm_score_df.drop(columns=["token", "valid",'rank']).mean(skipna=True)
        average_row["token"] = "average"
        average_row["valid"] = pdm_score_df["valid"].all()
        average_row["rank"] = "0"
        pdm_score_df.loc[len(pdm_score_df)] = average_row

        save_path = Path(cfg.output_dir)
        timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
        pdm_score_df.to_csv(save_path / f"{timestamp}.csv")

        logger.info(
            f"""
            Finished running evaluation.
                Number of successful scenarios: {num_sucessful_scenarios}.
                Number of failed scenarios: {num_failed_scenarios}.
                Final average score of valid results: {pdm_score_df['score'].mean()}.
                Results are stored in: {save_path / f"{timestamp}.csv"}.
            """
        )


if __name__ == "__main__":
    main()
