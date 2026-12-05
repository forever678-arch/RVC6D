#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Benchmark and export RVC6D on the LM-O and T-LESS BOP19 targets."""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import default_collate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_DEFAULT_ROOT = {
    'tless': os.environ.get('TLESS_ROOT', str(PROJECT_ROOT / 'data' / 'tless')),
    'lmo': os.environ.get('LMO_ROOT', str(PROJECT_ROOT / 'data' / 'lmo')),
}
DATASET_TEST_FOLDER = {'tless': 'test_primesense', 'lmo': 'test'}

MODEL_INPUT_KEYS = (
    'rgb', 'xyz_all', 'depth_valid_mask', 'class_id', 'model_xyz',
    'point_weight')
FAST_OUTPUT_KEYS = MODEL_INPUT_KEYS + ('mean_xyz',)


def split_argv():
    """Separate evaluator flags from train.py flags."""
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument('--checkpoint', type=Path,
                        help='RVC6D checkpoint (defaults to the bundled dataset weights)')
    parser.add_argument('--detections', required=True,
                        help='BOP-format detection JSON (DefaultDetections or '
                             'an image-keyed detector export)')
    parser.add_argument('--dataset', default='tless',
                        choices=('tless', 'lmo'))
    parser.add_argument('--dataset_root', default='',
                        help='dataset root; defaults to ./data/<dataset> or '
                             'the TLESS_ROOT / LMO_ROOT environment variable')
    parser.add_argument('--targets', default='',
                        help='localization targets JSON; defaults to '
                             '<dataset_root>/test_targets_bop19.json')
    parser.add_argument('--method', default='rvc6d',
                        help='submission method id (no underscores)')
    parser.add_argument('--object_id', type=int, help='evaluate one BOP object ID')
    parser.add_argument('--specialist-dir', type=Path,
                        help='directory with one XX.pt checkpoint per BOP object ID')
    parser.add_argument('--object-cache', type=Path,
                        help='checkpoint-specific token/anchor table; defaults to the bundled cache')
    parser.add_argument('--preprocess', choices=('cuda-u16', 'reference'), default='cuda-u16')
    parser.add_argument('--no-object-cache', action='store_true',
                        help='load CAD meshes and sample templates using the reference pipeline')
    parser.add_argument('--output_csv', default='')
    parser.add_argument('--report_json', default='')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max_images', type=int, default=0)
    parser.add_argument('--proposal_factor', type=int, default=1)
    parser.add_argument('--warmup_images', type=int, default=10)
    parser.add_argument('--score_mode', default='det_x_pose',
                        choices=('det_x_pose', 'pose', 'det'))
    parser.add_argument('--csv-time-mode', default='det_plus_pose',
                        choices=('det_plus_pose', 'pose_only'))
    parser.add_argument('--verify', type=int, default=0,
                        help='bitwise-compare fast preprocessing against the '
                             'dataset reference on the first N images')
    mine = parser.parse_args()
    if not mine.dataset_root:
        mine.dataset_root = DATASET_DEFAULT_ROOT[mine.dataset]
    if mine.specialist_dir is not None and (mine.checkpoint or mine.object_cache):
        parser.error('--specialist-dir cannot be combined with --checkpoint or --object-cache')
    if mine.checkpoint is None and mine.specialist_dir is None:
        mine.checkpoint = PROJECT_ROOT / 'checkpoints' / f'rvc6d_{mine.dataset}.pt'
    if mine.checkpoint is not None:
        mine.checkpoint = str(mine.checkpoint)
    return mine


if __name__ == '__main__' and any(arg in ('-h', '--help') for arg in sys.argv[1:]):
    split_argv()

from datasets.tless.dataset_all import PoseDataset  # noqa: E402
from lib import sarr  # noqa: E402
from models import RVC6D  # noqa: E402
from optimized_preprocess import make_integer_preprocessor  # noqa: E402
from lib.tless_pose_evaluator import TLessPoseEvaluator  # noqa: E402
from lib.utils import _get_bbox_vote_mask  # noqa: E402


def _read_json(path):
    with open(path, 'r') as stream:
        return json.load(stream)


def load_detections(path, targets, proposal_factor=1):
    """Flatten the detection JSON and keep the top proposals per BOP target."""
    payload = _read_json(path)
    flat = []
    if isinstance(payload, dict):
        if all(isinstance(value, list) for value in payload.values()):
            entries = []
            for key, dets in payload.items():
                scene_text, _, im_text = key.replace('\\', '/').partition('/')
                for det in dets:
                    entries.append((int(scene_text), int(im_text), det))
            entries.sort(key=lambda item: (item[0], item[1]))
            detection_id = 0
            for scene_id, im_id, det in entries:
                bbox = det.get('bbox_est', det.get('bbox'))
                if not bbox or len(bbox) != 4:
                    continue
                flat.append({
                    'scene_id': scene_id,
                    'im_id': im_id,
                    'obj_id': int(det['obj_id']),
                    'bbox': [float(v) for v in bbox],
                    'score': float(det.get('score', 0.0)),
                    'detector_time': float(det.get('time', -1.0)),
                    'detection_id': detection_id,
                })
                detection_id += 1
        else:
            raise ValueError('unsupported detection JSON layout')
    elif isinstance(payload, list):
        detection_id = 0
        for det in payload:
            flat.append({
                'scene_id': int(det['scene_id']),
                'im_id': int(det.get('im_id', det.get('image_id'))),
                'obj_id': int(det.get('obj_id', det.get('category_id'))),
                'bbox': [float(v) for v in det.get('bbox_est', det.get('bbox'))],
                'score': float(det.get('score', 0.0)),
                'detector_time': float(
                    det.get('time', det.get('detector_time', -1.0))),
                'detection_id': detection_id,
            })
            detection_id += 1
    else:
        raise ValueError('unsupported detection JSON layout')

    proposal_factor = max(1, int(proposal_factor))
    grouped = defaultdict(list)
    target_map = {
        (int(t['scene_id']), int(t['im_id']), int(t['obj_id'])):
            int(t['inst_count'])
        for t in targets}
    for det in flat:
        key = (det['scene_id'], det['im_id'], det['obj_id'])
        if key in target_map:
            grouped[key].append(det)

    selected = []
    missing = []
    for key, inst_count in target_map.items():
        proposals = sorted(
            grouped.get(key, ()),
            key=lambda item: (-item['score'], item['detection_id']))
        if len(proposals) < inst_count:
            missing.append({
                'scene_id': key[0], 'im_id': key[1], 'obj_id': key[2],
                'required_instances': inst_count,
                'detected_proposals': len(proposals)})
            if not proposals:
                continue
        for rank, det in enumerate(proposals[:inst_count * proposal_factor]):
            item = dict(det)
            item['target_inst_count'] = inst_count
            item['proposal_rank'] = rank
            selected.append(item)

    required = sum(target_map.values())
    covered = sum(min(target_map[k], len(v))
                  for k, v in grouped.items() if k in target_map)
    coverage = {
        'target_tuples': len(target_map),
        'target_instances': required,
        'covered_instances': covered,
        'missing_instances': required - covered,
        'missing_target_tuples': len(missing),
        'missing_preview': missing[:20],
    }
    return selected, coverage


class DetectionBopDataset(PoseDataset):
    """PoseDataset samples built from external detector boxes."""

    def __init__(self, num_pt, root, proposals, dataset='tless',
                 point_filter='mad_soft', load_cad_templates=True):
        self.proposals = proposals
        self.load_cad_templates = load_cad_templates
        super().__init__(
            'test', num_pt, root, add_noise=False, noise_trans=0.0,
            augmentation=False, point_filter=point_filter, dataset=dataset,
            load_cad_templates=load_cad_templates)

    def _build_data_list(self):
        scene_folder = DATASET_TEST_FOLDER[self.dataset]
        bop_to_cls = getattr(self, 'LMO_BOP_TO_CLS', {})
        data_package = []
        camera_cache = {}
        for proposal in self.proposals:
            scene_id = proposal['scene_id']
            im_id = proposal['im_id']
            obj_id = proposal['obj_id']
            scene_path = os.path.join(
                self.root, scene_folder, '{:06d}'.format(scene_id))
            if scene_id not in camera_cache:
                camera_cache[scene_id] = _read_json(
                    os.path.join(scene_path, 'scene_camera.json'))
            camera_info = camera_cache[scene_id]
            image_key = str(im_id)
            if image_key not in camera_info:
                raise KeyError(
                    'Camera entry missing for scene {} image {}'.format(
                        scene_id, im_id))
            rgb_path = os.path.join(
                scene_path, 'rgb', '{:06d}.png'.format(im_id))
            if not os.path.isfile(rgb_path):
                raise FileNotFoundError(rgb_path)
            if self.dataset == 'lmo':
                if obj_id not in bop_to_cls:
                    continue
                gt_obj_id = bop_to_cls[obj_id]
            else:
                gt_obj_id = obj_id
            data_package.append({
                'rgb_path': rgb_path,
                'depth_path': os.path.join(
                    scene_path, 'depth', '{:06d}.png'.format(im_id)),
                'mask_path': '',
                'gt_info': {
                    'obj_id': gt_obj_id,
                    'cam_R_m2c': [1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                                  0.0, 0.0, 1.0],
                    'cam_t_m2c': [0.0, 0.0, 0.0],
                },
                'gt_bbox_info': {},
                'bbox': proposal['bbox'],
                'cam_info': camera_info[image_key],
                'instance_name': '{:06d}_{:06d}_{:06d}'.format(
                    scene_id, im_id, obj_id),
                'img_id': im_id,
                'scene_id': scene_id,
                'detector_score': proposal['score'],
                'detector_time': proposal['detector_time'],
                'detection_id': proposal['detection_id'],
            })
        return data_package

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        data_info = self.data_list[index]
        sample.update({
            'detector_score': torch.tensor(
                data_info['detector_score'], dtype=torch.float32),
            'detector_time': torch.tensor(
                data_info['detector_time'], dtype=torch.float32),
            'detection_id': torch.tensor(
                data_info['detection_id'], dtype=torch.int64),
        })
        return sample


# ---------------------------------------------------------------- fast path
def decode_batch(preds):
    """Fused batched decode: vote top-k, translation, SARR matrix, quality."""
    if 'surface_pose' in preds or 'metric_pose' in preds:
        raise ValueError('this evaluator supports the plain RVC6D path only')
    scores = preds['pred_s'].flatten(1)
    batch_size, _, height, width = preds['pred_r'].shape
    mask = _get_bbox_vote_mask(preds, height, width, preds['pred_r'])
    effective = torch.where(
        mask.sum(1, keepdim=True) < 32, torch.ones_like(mask), mask)
    count = min(32, height * width)
    values, indices = scores.masked_fill(
        ~effective, -torch.inf).topk(count, dim=1)
    points = preds['pred_t'].flatten(2).gather(
        2, indices[:, None].expand(-1, 3, -1))
    translation = (points * values[:, None]).sum(2) / values.sum(
        1, keepdim=True).clamp_min(1e-6)
    rotation = sarr.sarr_to_matrix(
        F.normalize(preds['global_sarr'], dim=1, eps=1e-6), preds['cls_id'])
    vote_quality = scores.topk(count, dim=1).values.mean(1)
    quality = (0.7 * preds.get('pose_score', vote_quality)
               + 0.3 * vote_quality).clamp(1e-6, 1)
    return (torch.cat((rotation, translation[:, :, None]), dim=2), quality)


def load_raw_image(dataset, indices):
    """Load exactly one image pair; meter conversion stays algorithm time."""
    infos = [dataset.data_list[index] for index in indices]
    first = infos[0]
    rgb_path = first['rgb_path']
    depth_path = first['depth_path']
    depth_scale = first['cam_info']['depth_scale']
    for info in infos[1:]:
        if (info['rgb_path'] != rgb_path
                or info['depth_path'] != depth_path
                or info['cam_info']['depth_scale'] != depth_scale):
            raise ValueError(
                'A one-image batch must share image paths and depth scale')
    raw = {}
    for path in sorted((rgb_path, depth_path)):
        with Image.open(path) as image:
            raw[os.fspath(path)] = np.array(image)
    return raw[os.fspath(rgb_path)], raw[os.fspath(depth_path)], depth_scale


def resize_required(rgb, xyz, width, height):
    """The rgb/xyz branches of dataset_all.resize(), byte-for-byte ordered."""
    rgb = torch.from_numpy(
        rgb.astype(np.float32)).unsqueeze(0).permute(0, 3, 1, 2).contiguous()
    xyz = torch.from_numpy(
        xyz.astype(np.float32)).unsqueeze(0).permute(0, 3, 1, 2).contiguous()
    rgb = F.interpolate(
        rgb, size=(height, width), mode='bilinear').squeeze(0).permute(
        1, 2, 0).contiguous()
    xyz = F.interpolate(
        xyz, size=(height, width), mode='nearest').squeeze(0).permute(
        1, 2, 0).contiguous()
    return rgb.cpu().numpy(), xyz.cpu().numpy()


def model_xyz_for_class(dataset, class_id, cache):
    cached = cache.get(class_id)
    if cached is not None:
        return cached
    diameter = (dataset.diameters[class_id]
                if len(dataset.diameters) > class_id
                and dataset.diameters[class_id] > 0 else 0.20)
    norm_radius = diameter / 2.0
    if len(dataset.cld) >= class_id:
        model_points = dataset.cld[class_id - 1].T
    else:
        model_points = np.zeros((3, dataset.num_pt), dtype=np.float32)
    cached = np.nan_to_num(model_points / norm_radius, nan=0.0)
    cache[class_id] = cached
    return cached


def build_fast_batch(dataset, indices, raw_rgb, raw_depth, depth_scale,
                     model_cache):
    """Inference-only counterpart of PoseDataset.__getitem__ for one image."""
    depth = raw_depth.astype(np.float32) * depth_scale * 0.001
    samples = defaultdict(list)
    for index in indices:
        info = dataset.data_list[index]
        image_height, image_width = depth.shape
        cam_cx = info['cam_info']['cam_K'][2]
        cam_cy = info['cam_info']['cam_K'][5]
        cam_fx = info['cam_info']['cam_K'][0]
        cam_fy = info['cam_info']['cam_K'][4]
        class_id = int(info['gt_info']['obj_id'])
        rmin, rmax, cmin, cmax = dataset._bbox_to_crop(
            info['bbox'], image_height, image_width)

        img_crop = raw_rgb[rmin:rmax, cmin:cmax, :3]
        depth_crop = depth[rmin:rmax, cmin:cmax, np.newaxis].astype(np.float32)
        depth_crop = dataset._augment_depth_crop(depth_crop)
        mask_crop = np.ones((rmax - rmin, cmax - cmin), dtype=np.float32)

        x_indices, y_indices = np.meshgrid(
            np.arange(cmin, cmax), np.arange(rmin, rmax))
        point_z = depth_crop
        point_x = (x_indices[:, :, np.newaxis].astype(np.float32)
                   - cam_cx) * point_z / cam_fx
        point_y = (y_indices[:, :, np.newaxis].astype(np.float32)
                   - cam_cy) * point_z / cam_fy
        depth_xyz = np.concatenate((point_x, point_y, point_z), axis=2)
        valid_points = depth_xyz[depth_xyz[:, :, 2] > 0].reshape(-1, 3)

        diameter = (dataset.diameters[class_id]
                    if len(dataset.diameters) > class_id
                    and dataset.diameters[class_id] > 0 else 0.20)
        dynamic_threshold = diameter * 0.75
        if valid_points.shape[0] < 10:
            pixel_size = max(cmax - cmin, rmax - rmin)
            if pixel_size < 10.0:
                pixel_size = 50.0
            focal_length = (cam_fx + cam_fy) / 2.0
            estimated_z = (diameter * focal_length) / pixel_size
            center_u = (cmin + cmax) / 2.0
            center_v = (rmin + rmax) / 2.0
            estimated_x = (center_u - cam_cx) * estimated_z / cam_fx
            estimated_y = (center_v - cam_cy) * estimated_z / cam_fy
            mean_xyz = np.array(
                [[[estimated_x, estimated_y, estimated_z]]], dtype=np.float32)
        else:
            median_z = np.median(valid_points[:, 2])
            core_mask = np.abs(
                valid_points[:, 2] - median_z) < dynamic_threshold
            core_points = valid_points[core_mask]
            if core_points.shape[0] < 5:
                mean_xyz = valid_points.mean(axis=0).reshape((1, 1, 3))
            else:
                mean_xyz = core_points.mean(axis=0).reshape((1, 1, 3))

        depth_xyz = (depth_xyz - mean_xyz) * mask_crop[:, :, np.newaxis]
        rgb = np.nan_to_num(
            img_crop.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
        xyz = np.nan_to_num(depth_xyz.astype(np.float32), nan=0.0)
        rgb, xyz = resize_required(
            rgb, xyz, dataset.resize_img_width, dataset.resize_img_width)

        depth_resized = F.interpolate(
            torch.from_numpy(np.nan_to_num(depth_crop, nan=0.0)).permute(
                2, 0, 1).unsqueeze(0),
            size=(dataset.resize_img_width, dataset.resize_img_width),
            mode='bilinear', align_corners=False,
        ).squeeze(0).squeeze(0).numpy()
        depth_valid_mask = F.interpolate(
            torch.from_numpy(
                (depth_crop[..., 0] > 0.0).astype(np.float32))[None, None],
            size=(dataset.resize_img_width, dataset.resize_img_width),
            mode='nearest',
        ).squeeze(0).squeeze(0).numpy()

        from lib.point_filter import compute_point_filter
        point_weight, _ = compute_point_filter(
            depth_resized, xyz, diameter, mode=dataset.point_filter,
            minimum_support=32)
        xyz_all = xyz.copy() * depth_valid_mask[:, :, np.newaxis]
        norm_radius = diameter / 2.0
        xyz_all = np.nan_to_num(xyz_all / norm_radius, nan=0.0)

        rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        xyz_all_tensor = torch.from_numpy(xyz_all).permute(2, 0, 1).contiguous()
        rgb_tensor = dataset.norm(rgb_tensor)
        samples['rgb'].append(rgb_tensor)
        samples['xyz_all'].append(xyz_all_tensor)
        samples['depth_valid_mask'].append(
            torch.from_numpy(depth_valid_mask).unsqueeze(0))
        samples['class_id'].append(torch.LongTensor([class_id - 1]))
        if dataset.load_cad_templates:
            samples['model_xyz'].append(torch.from_numpy(
                model_xyz_for_class(dataset, class_id, model_cache)))
        samples['point_weight'].append(torch.from_numpy(
            point_weight.astype(np.float32)).unsqueeze(0))
        samples['mean_xyz'].append(torch.from_numpy(
            mean_xyz.astype(np.float32).flatten()))
    return {key: torch.stack(values, dim=0) for key, values in samples.items()}


def verify_against_reference(dataset, indices, fast, output_keys):
    """Bitwise-compare the fast batch against the dataset reference path."""
    opened = {}
    paths = sorted({dataset.data_list[i][k] for i in indices
                    for k in ('rgb_path', 'depth_path')})
    original_open = Image.open

    def load(path):
        with original_open(path) as image:
            return os.fspath(path), np.array(image)

    for path, array in map(load, paths):
        opened[path] = array

    def cached_open(path, *args, **kwargs):
        array = opened.get(os.fspath(path))
        if array is None:
            raise KeyError('unexpected image path in reference collation')
        return array

    Image.open = cached_open
    try:
        reference = default_collate([dataset[i] for i in indices])
    finally:
        Image.open = original_open

    mismatches = []
    for name in output_keys:
        old_value = reference[name]
        new_value = fast[name].cpu()
        if (old_value.dtype != new_value.dtype
                or old_value.shape != new_value.shape
                or not torch.equal(old_value, new_value)):
            mismatches.append({
                'key': name,
                'reference_shape': list(old_value.shape),
                'fast_shape': list(new_value.shape),
                'max_abs_diff': float((old_value - new_value).abs().max())
                if old_value.shape == new_value.shape else None,
            })
    return mismatches


def _unwrap_state(checkpoint):
    state = checkpoint.get(
        'ema_state_dict', checkpoint.get(
            'train_state_dict', checkpoint.get('state_dict')))
    if isinstance(state, dict) and isinstance(state.get('state_dict'), dict):
        state = state['state_dict']
    return state


def load_object_cache(model, path, checkpoint_path, dataset_name, object_ids, device):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    with Path(checkpoint_path).open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    expected = {'dataset': dataset_name, 'bop_object_ids': list(object_ids),
                'anchor_count': 14, 'checkpoint_sha256': digest}
    if payload['metadata'] != expected:
        raise ValueError(f'Object cache does not match checkpoint or dataset: {path}')
    for name, shape in (
        ('object_token', (len(object_ids), model.channels)),
        ('anchor_xyz', (len(object_ids), 14, 3)),
    ):
        tensor = payload[name]
        if tensor.shape != shape or tensor.dtype != torch.float32 or not tensor.isfinite().all():
            raise ValueError(f'Invalid cached tensor: {name}')
        model.register_buffer(f'cached_{name}', tensor.to(device), persistent=False)


def main():
    args = split_argv()
    if args.verify and args.specialist_dir is None and not args.no_object_cache:
        raise ValueError('--verify requires --no-object-cache to compare CAD-sampled batches')
    torch.set_num_threads(1)
    import cv2
    cv2.setNumThreads(1)
    torch.manual_seed(2026)
    np.random.seed(2026)


    if args.dataset == 'lmo':
        sarr.set_sarr_kappa_table(sarr.LMO_SARR_KAPPA)
        print('SARR kappa table: LMO_SARR_KAPPA')

    device = torch.device(args.device)
    cuda = device.type == 'cuda'
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. For a CPU dry run use --device cpu --preprocess reference.')
        torch.cuda.set_device(device)
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.benchmark_limit = 10
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    elif device.type != 'cpu' or args.preprocess != 'reference':
        raise ValueError('The cuda-u16 path requires CUDA. For CPU use --preprocess reference.')

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    num_objects = 30 if args.dataset == 'tless' else 8
    num_points = 1024

    targets_path = args.targets or os.path.join(
        args.dataset_root, 'test_targets_bop19.json')
    targets = _read_json(targets_path)
    if args.object_id is not None:
        targets = [target for target in targets if int(target['obj_id']) == args.object_id]
        if not targets:
            raise ValueError(f'No BOP19 targets for object {args.object_id}')


    proposals, coverage = load_detections(
        args.detections, targets, proposal_factor=args.proposal_factor)
    print('detections -> proposals={} | coverage {}/{} ({:.3f}%), '
          'missing_instances={}'.format(
              len(proposals), coverage['covered_instances'],
              coverage['target_instances'],
              100.0 * coverage['covered_instances']
              / max(1, coverage['target_instances']),
              coverage['missing_instances']))
    if not proposals:
        raise RuntimeError('no detector proposals overlap BOP targets')

    specialist = args.specialist_dir is not None
    offline_points = args.specialist_dir / 'cad_points.npy' if specialist else None
    has_offline_points = offline_points is not None and offline_points.is_file()
    cached = not specialist and not args.no_object_cache
    dataset = DetectionBopDataset(
        num_points, args.dataset_root, proposals, dataset=args.dataset,
        load_cad_templates=not cached and not has_offline_points)
    if has_offline_points:
        points = np.load(offline_points, allow_pickle=False)
        if (points.shape != (num_objects, num_points, 3)
                or points.dtype != np.float32 or not np.isfinite(points).all()):
            raise ValueError(f'Invalid CAD point table: {offline_points}')
        dataset.cld = list(points)
        dataset.load_cad_templates = True
    if not (Path(dataset.root) / dataset.model_dir / 'models_info.json').is_file():
        raise FileNotFoundError('BOP models_info.json is required for metric translation restoration')
    if not cached and len(dataset.cld) != num_objects:
        raise ValueError('CAD templates are missing. Set classes.txt to the BOP object order and add the matching meshes.')
    def load_model(path, obj_id=None):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if obj_id is not None and (
            checkpoint.get('object_id', obj_id) != obj_id
            or checkpoint.get('dataset', args.dataset) != args.dataset
        ):
            raise ValueError(f'Specialist metadata does not match {args.dataset} object {obj_id}: {path}')
        model = RVC6D(num_class=num_objects).eval()
        model.load_state_dict(_unwrap_state(checkpoint), strict=True)
        return model.to(device)

    if specialist:
        networks = {
            slot: load_model(args.specialist_dir / f'{obj_id:02d}.pt', obj_id)
            for slot, obj_id in enumerate(dataset.cls_to_bop[1:])
            if args.object_id is None or obj_id == args.object_id
        }
        estimator = next(iter(networks.values()))
    else:
        estimator = load_model(args.checkpoint)
        networks = {-1: estimator}

    from lib.complexity import measure_model_complexity
    complexity = measure_model_complexity(
        estimator, num_points=num_points, input_size=128, device=device)
    object_cache = None
    if cached:
        object_cache = args.object_cache or (
            PROJECT_ROOT / 'checkpoints' / f'rvc6d_{args.dataset}_object_cache.pt')
        load_object_cache(estimator, object_cache, args.checkpoint, args.dataset,
                          dataset.cls_to_bop[1:], device)
    input_keys = tuple(key for key in MODEL_INPUT_KEYS if not cached or key != 'model_xyz')
    output_keys = input_keys + ('mean_xyz',)
    preprocess_target = args.preprocess
    preprocess = build_fast_batch
    if preprocess_target != 'reference':
        native = Path(__file__).with_name('crop_center_u16.so')
        if not native.is_file():
            raise FileNotFoundError(f'{native} is missing. Run bash tools/build_preprocess.sh')
        preprocess = make_integer_preprocessor(
            build_fast_batch, model_xyz_for_class, output_keys, preprocess_target)
    cls_to_bop = dataset.cls_to_bop

    groups = defaultdict(list)
    for index, info in enumerate(dataset.data_list):
        groups[(int(info['scene_id']), int(info['img_id']))].append(index)
    image_groups = sorted(groups.items())
    print('images={} proposals={} batch_sizes={}'.format(
        len(image_groups), len(dataset),
        sorted({len(v) for _, v in image_groups})))

    model_cache = {}

    def dispatch_plan(indices):
        by_slot = defaultdict(list)
        for position, index in enumerate(indices):
            slot = int(dataset.data_list[index]['gt_info']['obj_id']) - 1 if specialist else -1
            by_slot[slot].append(position)
        plan = []
        for slot, positions in by_slot.items():
            selection = slice(positions[0], positions[-1] + 1)
            if positions[-1] - positions[0] + 1 != len(positions):
                selection = positions
            plan.append(((slot, len(positions)), selection))
        order = [pos for positions in by_slot.values() for pos in positions]
        restore_order = None
        if order != list(range(len(indices))):
            restore_order = torch.tensor(np.argsort(order), device=device)
        return plan, restore_order

    plans = {key: dispatch_plan(indices) for key, indices in image_groups}
    shapes = {}
    if cuda:
        for key, indices in image_groups:
            for graph_key, selection in plans[key][0]:
                subset = indices[selection] if isinstance(selection, slice) else [indices[i] for i in selection]
                shapes.setdefault(graph_key, subset)

    verify_count = max(0, int(args.verify))
    if verify_count:
        print('verifying fast preprocessing against the dataset reference '
              'on {} image(s)'.format(verify_count))
        for key, indices in image_groups[:verify_count]:
            raw_rgb, raw_depth, depth_scale = load_raw_image(dataset, indices)
            fast = preprocess(
                dataset, indices, raw_rgb, raw_depth, depth_scale, model_cache)
            mismatches = verify_against_reference(dataset, indices, fast, output_keys)
            if mismatches:
                raise RuntimeError(
                    'fast preprocessing mismatch on {}/{}: {}'.format(
                        key[0], key[1], json.dumps(mismatches)))
        print('verification passed on {} image(s)'.format(verify_count))

    # Device-side SARR symmetry table: removes the host-sync bounds check
    # from inside the captured graph.
    table = sarr.SARR_KAPPA_TABLE.to(device)

    def device_kappa(class_ids, dtype=None, device=None):
        return table.to(dtype=dtype or torch.float32)[class_ids.long()]

    sarr.tless_sarr_kappa = device_kappa

    def forward(slot, data):
        return networks[slot](
            data['rgb'], data['xyz_all'], data['depth_valid_mask'],
            data['class_id'], model_xyz=data.get('model_xyz'),
            point_weight=data['point_weight'])

    graphs = {}
    graph_errors = {}
    print('capturing CUDA graphs for {} batch size(s)'.format(len(shapes)))
    with torch.inference_mode():
        for graph_key, indices in sorted(shapes.items()):
            slot, count = graph_key
            raw_rgb, raw_depth, depth_scale = load_raw_image(dataset, indices)
            data = preprocess(
                dataset, indices, raw_rgb, raw_depth, depth_scale, model_cache)
            static = {key: data[key].to(device) for key in input_keys}
            for _ in range(10):
                decode_batch(forward(slot, static))
            sync()
            try:
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        decode_batch(forward(slot, static))
                torch.cuda.current_stream().wait_stream(stream)
                with torch.cuda.graph(graph):
                    output = decode_batch(forward(slot, static))
                graph.replay()
                sync()
                graphs[graph_key] = (static, graph, output)
                print('graph ready: batch size {}'.format(count))
            except Exception as error:  # noqa: BLE001 - fall back to eager
                graph_errors[graph_key] = str(error)
                print('graph capture failed for batch size {} '
                      '({}); using eager for this size'.format(
                          count, str(error)[:120]))

    def run_image(key, data):
        plan, restore_order = plans[key]
        outputs = []
        for graph_key, selection in plan:
            slot, _ = graph_key
            if isinstance(selection, slice):
                batch = {name: data[name][selection] for name in input_keys}
            else:
                ids = torch.tensor(selection, dtype=torch.long)
                gpu_ids = ids.to(device)
                batch = {
                    name: data[name].index_select(0, gpu_ids if data[name].is_cuda else ids)
                    for name in input_keys
                }
            if graph_key in graphs:
                static, graph, output = graphs[graph_key]
                for name in input_keys:
                    static[name].copy_(batch[name])
                graph.replay()
            else:
                eager_inputs = {name: batch[name].to(device) for name in input_keys}
                output = decode_batch(forward(slot, eager_inputs))
            outputs.append(output)
        if len(outputs) == 1:
            return outputs[0]
        pose = torch.cat([output[0] for output in outputs])
        quality = torch.cat([output[1] for output in outputs])
        if restore_order is not None:
            pose = pose.index_select(0, restore_order)
            quality = quality.index_select(0, restore_order)
        return pose, quality

    with torch.inference_mode():
        for key, indices in image_groups[:max(0, args.warmup_images)]:
            raw_rgb, raw_depth, depth_scale = load_raw_image(dataset, indices)
            data = preprocess(dataset, indices, raw_rgb, raw_depth, depth_scale, model_cache)
            run_image(key, data)
            sync()

    method = args.method
    if specialist and method == 'rvc6d':
        method = 'rvc6d-mm'
    if args.object_id is not None:
        method += f'-obj{args.object_id:02d}'
    default_csv = os.path.join(
        str(PROJECT_ROOT), 'evaluation',
        '{}_{}-test.csv'.format(method, args.dataset))
    Path(args.output_csv or default_csv).parent.mkdir(parents=True, exist_ok=True)
    evaluator = TLessPoseEvaluator(
        csv_output_path=args.output_csv or default_csv,
        diameters=dataset.diameters)

    timed_keys = [key for key, _ in image_groups]
    if args.max_images > 0:
        timed_keys = timed_keys[:args.max_images]

    per_image = []
    network_seconds = []
    pose_seconds = []
    total_seconds = []
    done_images = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for key in timed_keys:
            indices = groups[key]
            raw_rgb, raw_depth, depth_scale = load_raw_image(dataset, indices)
            sync()
            preprocess_start = time.perf_counter()
            data = preprocess(
                dataset, indices, raw_rgb, raw_depth, depth_scale, model_cache)
            if preprocess_target.startswith('cuda'):
                sync()
            t0 = time.perf_counter()
            count = len(indices)
            pose, quality = run_image(key, data)
            pose_np = pose.cpu().numpy().copy()
            quality_np = quality.cpu().numpy().copy()
            classes_np = data['class_id'].numpy().reshape(-1)
            radii = np.asarray([
                dataset.obj_radius[int(class_id)] for class_id in classes_np])
            restored = pose_np.copy()
            restored[:, :, 3] = (
                restored[:, :, 3] * radii[:, None]
                + data['mean_xyz'].numpy())
            sync()
            pose_end = time.perf_counter()
            pose_time = pose_end - t0

            detector_times = np.asarray([
                dataset.data_list[i]['detector_time'] for i in indices],
                dtype=np.float64).reshape(-1)
            detector_value = float(detector_times[0])
            image_time = pose_time + (detector_value if detector_value >= 0
                                      else 0.0)
            preprocess_time = t0 - preprocess_start
            image_time += preprocess_time
            per_image.append({'scene_id':key[0],'im_id':key[1],'proposals':count,
                              'preprocess_s':preprocess_time,'network_and_decode_s':pose_time,
                              'loaded_rgbd_to_pose_s':preprocess_time+pose_time,
                              'detection_record_s':detector_value})
            network_seconds.append(pose_time)
            pose_seconds.append(pose_end - preprocess_start)
            total_seconds.append(image_time)

            det_scores = np.asarray([
                dataset.data_list[i]['detector_score'] for i in indices],
                dtype=np.float64).reshape(-1)
            if args.score_mode == 'det_x_pose':
                scores = [max(float(d) * float(q), 1e-6)
                          for d, q in zip(det_scores, quality_np)]
            elif args.score_mode == 'pose':
                scores = [max(float(q), 1e-6) for q in quality_np]
            else:
                scores = [max(float(d), 1e-6) for d in det_scores]
            bop_ids = [cls_to_bop[int(c) + 1] for c in classes_np]
            csv_time = (image_time if args.csv_time_mode == 'det_plus_pose'
                        else preprocess_time + pose_time)
            # generate_bop_csv sums per-proposal times within an image, so
            # pass the per-instance share of the image time.
            per_proposal_time = csv_time / max(1, count)
            evaluator.add_bop_results(
                restored, bop_ids, [key[0]] * count, [key[1]] * count,
                scores, [per_proposal_time] * count)
            done_images += 1
            if done_images % 50 == 0 or done_images == len(timed_keys):
                print('images={}/{} elapsed={:.1f}s mean_pose={:.1f}ms'.format(
                    done_images, len(timed_keys),
                    time.perf_counter() - started,
                    1000.0 * sum(pose_seconds) / len(pose_seconds)))

    evaluator.generate_bop_csv()
    wall = time.perf_counter() - started

    def _summary(values):
        array = np.asarray(values, dtype=np.float64)
        return {
            'count': int(array.size),
            'mean_s': float(array.mean()),
            'median_s': float(np.median(array)),
            'p95_s': float(np.percentile(array, 95)),
        }

    csv_path = args.output_csv or default_csv
    summary = {
        'dataset': args.dataset,
        'dataset_root': args.dataset_root,
        'checkpoint': args.checkpoint,
        'specialist_dir': str(args.specialist_dir) if specialist else None,
        'object_id': args.object_id,
        'loaded_models': len(networks),
        'detections': args.detections,
        'targets': targets_path,
        'images': done_images,
        'rows': len(getattr(evaluator, 'bop_results', []) or []),
        'csv': csv_path,
        'coverage': coverage,
        'pose_time_s': _summary(pose_seconds),
        'loaded_rgbd_to_pose_s': _summary([r['loaded_rgbd_to_pose_s'] for r in per_image]),
        'network_and_decode_s': _summary(network_seconds),
        'preprocess_s': _summary([r['preprocess_s'] for r in per_image]),
        'preprocess_target': preprocess_target,
        'native_center': preprocess_target == 'cuda-u16',
        'object_cache': str(object_cache) if object_cache else None,
        'device': torch.cuda.get_device_name(device) if cuda else 'cpu',
        'per_image_stage_s': per_image,
        'image_time_s': _summary(total_seconds),
        'wall_time_s': wall,
        'csv_time_mode': args.csv_time_mode,
        'cuda_graph_sizes': sorted({count for _, count in graphs}),
        'cuda_graph_count': len(graphs),
        'complexity': {
            'parameters_M': round(complexity['parameters_M'], 3),
            'gflops': round(complexity['gflops'], 4),
            'input_size': complexity['input_size'],
            'num_points': complexity['num_points'],
        } if complexity else None,
        'graph_capture_fallbacks': sorted({count for _, count in graph_errors}),
        'verified_images': verify_count,
        'timing_note': (
            'Pose latency starts after RGB-D decoding and includes preprocessing, '
            'device transfers, inference, decoding and translation restoration. '
            'Detection-inclusive latency adds the time recorded in the detector file.'),
    }
    report_path = args.report_json or (csv_path[:-4] + '_report.json')
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2)
    print('EVAL_SUMMARY ' + json.dumps(summary))


if __name__ == '__main__':
    main()
