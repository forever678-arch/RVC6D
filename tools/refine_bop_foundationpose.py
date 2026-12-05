"""Refine RVC6D-SM or RVC6D-MM BOP predictions with FoundationPose RefineNet."""

import argparse
import csv
import json
import logging
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np


CHECKPOINT_VERSION = '2023-10-28-18-33-37'
STEPS = 5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('lmo', 'tless'), required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--models-dir', type=Path,
                        help='CAD in original BOP coordinates (defaults to models or models_cad)')
    parser.add_argument('--foundationpose-root', type=Path, required=True)
    parser.add_argument('--input-csv', type=Path, required=True)
    parser.add_argument('--input-report', type=Path, required=True,
                        help='timing JSON from the same RVC6D run as --input-csv')
    parser.add_argument('--output-csv', type=Path, required=True)
    parser.add_argument('--report-json', type=Path)
    parser.add_argument('--max-images', type=int, default=0)
    args = parser.parse_args()
    if args.max_images < 0:
        parser.error('--max-images must be non-negative')
    if args.output_csv.resolve() == args.input_csv.resolve():
        parser.error('--output-csv must differ from --input-csv')
    if args.report_json and args.report_json.resolve() == args.input_report.resolve():
        parser.error('--report-json must differ from --input-report')
    return args


def frame_key(row):
    return int(row['scene_id']), int(row['im_id'])


def read_base_run(csv_path, report_path, dataset):
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report['dataset'] != dataset:
        raise ValueError('The timing report is for a different dataset')
    if report.get('bop_translation_unit', 'mm') != 'mm':
        raise ValueError('Input BOP translations must be in millimetres')
    frames = defaultdict(list)
    with csv_path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            frames[frame_key(row)].append(row)
    stages = report['per_image_stage_s']
    timings = {frame_key(row): row for row in stages}
    if not frames or len(timings) != len(stages) or timings.keys() != frames.keys():
        raise ValueError('The prediction and timing files cover different image sets')
    if any(len(rows) != int(timings[key]['proposals']) for key, rows in frames.items()):
        raise ValueError('The prediction and timing files have different per-image proposal counts')
    return frames, timings, report


def center_pose(row, center):
    """Convert a BOP pose in millimetres to a centered mesh pose in metres."""
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = np.fromstring(row['R'], sep=' ').reshape(3, 3)
    translation = np.fromstring(row['t'], sep=' ').reshape(3) * 0.001
    pose[:3, 3] = translation + pose[:3, :3] @ center
    if not np.isfinite(pose).all():
        raise ValueError('Initial pose contains nonfinite values')
    return pose


def restore_pose(row, pose, center):
    """Map the refined centered mesh pose back to the original BOP frame."""
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise RuntimeError('FoundationPose returned an invalid pose')
    rotation = pose[:3, :3]
    translation = (pose[:3, 3] - rotation @ center) * 1000
    return dict(row, R=' '.join(map(str, rotation.ravel())),
                t=' '.join(map(str, translation)))


def main():
    args = parse_args()
    frames, timings, base = read_base_run(args.input_csv, args.input_report, args.dataset)
    split = args.dataset_root / ('test' if args.dataset == 'lmo' else 'test_primesense')
    models_dir = args.models_dir or args.dataset_root / ('models' if args.dataset == 'lmo' else 'models_cad')
    model_info = json.loads((models_dir / 'models_info.json').read_text(encoding='utf-8'))
    upstream = args.foundationpose_root.resolve()
    weights = upstream / 'weights' / CHECKPOINT_VERSION
    for path in (weights / 'model_best.pth', weights / 'config.yml'):
        if not path.is_file():
            raise FileNotFoundError(f'{path} is required. See FoundationPose Data prepare.')

    sys.path.insert(0, str(upstream))
    import cv2
    import nvdiffrast.torch as dr
    import torch
    import trimesh
    from learning.training.predict_pose_refine import PoseRefinePredictor
    from Utils import depth2xyzmap, make_mesh_tensors

    if not torch.cuda.is_available():
        raise RuntimeError('FoundationPose refinement requires an NVIDIA CUDA device')
    logging.getLogger().setLevel(logging.ERROR)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    keys = sorted(frames)
    if args.max_images:
        keys = keys[:args.max_images]
    object_ids = sorted({int(row['obj_id']) for key in keys for row in frames[key]})
    meshes = {}
    for obj_id in object_ids:
        path = models_dir / f'obj_{obj_id:06d}.ply'
        mesh = trimesh.load(str(path), force='mesh', process=False)
        mesh.apply_scale(0.001)
        center = mesh.bounds.mean(axis=0)
        mesh.apply_translation(-center)
        diameter = float(model_info[str(obj_id)]['diameter']) * 0.001
        meshes[obj_id] = mesh, make_mesh_tensors(mesh), center, diameter

    refiner = PoseRefinePredictor()
    context = dr.RasterizeCudaContext()
    cameras = {
        scene: json.loads((split / f'{scene:06d}' / 'scene_camera.json').read_text(encoding='utf-8'))
        for scene in {key[0] for key in keys}
    }

    def refine(row, rgb, depth, xyz, intrinsics):
        mesh, tensors, center, diameter = meshes[int(row['obj_id'])]
        initial = center_pose(row, center)
        predictions, _ = refiner.predict(
            rgb=rgb, depth=depth, K=intrinsics, ob_in_cams=initial[None],
            xyz_map=xyz, mesh=mesh, mesh_tensors=tensors, glctx=context,
            mesh_diameter=diameter, iteration=STEPS)
        return restore_pose(row, predictions[0].detach().cpu().numpy(), center)

    output, stages = [], []
    for index, key in enumerate(keys):
        scene, image = key
        folder = split / f'{scene:06d}'
        rgb = cv2.imread(str(folder / 'rgb' / f'{image:06d}.png'))
        depth = cv2.imread(str(folder / 'depth' / f'{image:06d}.png'), cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None:
            raise FileNotFoundError(f'Missing RGB-D input for scene {scene}, image {image}')
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        camera = cameras[scene][str(image)]
        intrinsics = np.asarray(camera['cam_K'], dtype=np.float32).reshape(3, 3)
        scale = float(camera['depth_scale']) * 0.001
        rows = frames[key]
        if index == 0:
            warm_depth = depth.astype(np.float32) * scale
            warm_xyz = depth2xyzmap(warm_depth, intrinsics)
            for _ in range(3):
                refine(rows[0], rgb, warm_depth, warm_xyz, intrinsics)
        torch.cuda.synchronize()
        start = perf_counter()
        depth_m = depth.astype(np.float32) * scale
        xyz = depth2xyzmap(depth_m, intrinsics)
        refined = [refine(row, rgb, depth_m, xyz, intrinsics) for row in rows]
        torch.cuda.synchronize()
        refinement = perf_counter() - start

        initial_time = float(timings[key]['loaded_rgbd_to_pose_s'])
        detection_time = float(timings[key]['detection_record_s'])
        if not math.isfinite(detection_time) or not math.isfinite(initial_time) or initial_time < 0:
            raise ValueError(f'Invalid timing report values for frame {key}')
        pose_time = initial_time + refinement
        total = pose_time + max(0.0, detection_time)
        csv_time = pose_time if base.get('csv_time_mode') == 'pose_only' else total
        output.extend(dict(row, time=csv_time) for row in refined)
        stages.append(dict(scene_id=scene, im_id=image, proposals=len(rows),
                           base_pose_s=initial_time, refinement_s=refinement,
                           pose_s=pose_time, detection_record_s=detection_time, total_s=total))

    report_path = args.report_json or args.output_csv.with_name(args.output_csv.stem + '_report.json')
    if report_path.resolve() in {path.resolve() for path in (args.input_csv, args.input_report, args.output_csv)}:
        raise ValueError('Timing report path conflicts with an input or the output CSV')
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['scene_id', 'im_id', 'obj_id', 'score', 'R', 't', 'time'])
        writer.writeheader()
        writer.writerows(output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        dataset=args.dataset, model='RVC6D-MM' if base.get('specialist_dir') else 'RVC6D-SM',
        refiner='FoundationPose RefineNet', refiner_checkpoint=CHECKPOINT_VERSION,
        steps=STEPS, scorer=False, bop_translation_unit='mm', images=len(stages),
        predictions=len(output), refiner_parameters=sum(p.numel() for p in refiner.model.parameters()),
        device=torch.cuda.get_device_name(), per_image_stage_s=stages,
        **{f'mean_{field}': statistics.fmean(row[field] for row in stages)
           for field in ('base_pose_s', 'refinement_s', 'pose_s', 'total_s')},
    )
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'{report["model"]} + FoundationPose: {len(output)} poses in {len(stages)} images')
    print(f'CSV: {args.output_csv}\nTiming: {report_path}')


if __name__ == '__main__':
    main()
