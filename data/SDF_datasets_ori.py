#!/usr/bin/env python3
# Copyright 2004-present Facebook. All Rights Reserved.

import glob
import json
import logging
import numpy as np
import os
import random
import torch
import torch.utils.data
import h5py
import open3d as o3d
from scipy.interpolate import interp1d
from tqdm import tqdm
import pdb


DATA_DIR = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data'
SDF_DATA_DIR = '/mnt/d/sdfusion/luo_data/samples'
class Sketch_SDFSamples(torch.utils.data.Dataset):
    def __init__(
        self,
        split,
        subsample,
        sample_extra=0,
        load_ram=False,
        remove_per_sketches=None,
        debug=False
    ):
        super(Sketch_SDFSamples, self).__init__()
        self.split = split
        self.subsample = subsample
        self.sample_extra = sample_extra
        self.remove_per_sketches = remove_per_sketches

        name_list_path = os.path.join(DATA_DIR, f'datasets/split/sdf_{split}.txt')
        self.sdf_name_list = [line.rstrip() for line in open(name_list_path)]

        self.npyfiles = get_instance_filenames(self.sdf_name_list)
        name_list_path_all = os.path.join(DATA_DIR, 'datasets/split/all.txt')
        self.all_pc_names = [line.rstrip() for line in open(name_list_path_all)]
        self.shape_pc = np.load(os.path.join(DATA_DIR, 'datasets/pc/shape_pc_4096.npy')).astype('float32')
        self.sketch_pc = np.load(os.path.join(DATA_DIR, f'datasets/pc/sketch_pc_4096_real.npy')).astype('float32')

        # tianyi's sketch
        sketch_path_real = '/mnt/d/sdfusion/sketch3D_final/data/HolmeSketcher/03001627'
        self.sketch_path = os.path.join(sketch_path_real, split)
        self.sample_list = os.listdir(self.sketch_path)
        self.sketch_index = []
        self.sketch_list = []
        ignore_list = ['1006be65e7bc937e9141f9b58470d646', '535289ef7d9bdba8a69bcaf4198ba9da']
        for sample_num in self.sample_list:
            if split == 'train' and sample_num == '204-303':
                continue
            idl = sample_num.split('_')[0]
            for idx in os.listdir(os.path.join(self.sketch_path, idl)):
                if (idx not in self.sdf_name_list) or (idx in ignore_list):
                    continue
                strokes = glob.glob(os.path.join(self.sketch_path, sample_num, idx, 'Detail_*', 'Strokes.curves'))[0]
                self.sketch_list.append(strokes)
                self.sketch_index.append(idx)
        print('found {} {} real sketch samples'.format(len(self.sketch_list), split))

        self.load_ram = load_ram

    def __len__(self):
        return len(self.sketch_list)

    def __getitem__(self, idx):
        instance_name = self.sketch_index[idx]
        sketch_pc_file = self.sketch_list[idx]
        sketch_pc = read_real_lines(sketch_pc_file, remove_per_sketches=self.remove_per_sketches)
        sketch_pc = sketch_pc[:, [2, 1, 0]]

        shape_index = self.all_pc_names.index(instance_name)
        shape_pc = self.shape_pc[shape_index]

        sketch_pc, _, _, _ = align_to_bounding_box(sketch_pc, shape_pc, uniform=True)
        sdfs = unpack_sdf_samples(os.path.join(SDF_DATA_DIR, instance_name + ".npz"), self.subsample).unsqueeze(0)

        # pred_pc_o3d = o3d.geometry.PointCloud()
        # pred_pc_o3d.points = o3d.utility.Vector3dVector(sketch_pc)
        # pred_pc_o3d.paint_uniform_color([1, 0, 0])  # 红色
        # gt_pc_o3d = o3d.geometry.PointCloud()
        # gt_pc_o3d.points = o3d.utility.Vector3dVector(shape_pc)
        # gt_pc_o3d.paint_uniform_color([0, 1, 0])  # 绿色

        # o3d.visualization.draw_geometries([pred_pc_o3d, gt_pc_o3d])

        # get convex hull SDF points
        # pc_data = np.concatenate((np.expand_dims(sketch_pc, axis=0), shape_pc), axis=0)
        pc_data = np.stack((sketch_pc, shape_pc), axis=0).astype('float32')

        # return pc_data, torch.stack(sdfs, 0), idx, np.array(self.sdf_name_list.index(instance_name)) #, hull_point
        return pc_data, sdfs, idx, np.array(self.sdf_name_list.index(instance_name))  # , hull_point

def remove_nans(tensor):
    tensor_nan = torch.isnan(tensor[:, 3])
    return tensor[~tensor_nan, :]

def unpack_sdf_samples(filename, subsample=None):
    npz = np.load(filename)
    if subsample is None:
        return npz
    pos_tensor = remove_nans(torch.from_numpy(npz["pos"].astype(float)))
    neg_tensor = remove_nans(torch.from_numpy(npz["neg"].astype(float)))

    # split the sample into half
    half = int(subsample / 2)

    random_pos = (torch.rand(half) * pos_tensor.shape[0]).long()
    random_neg = (torch.rand(half) * neg_tensor.shape[0]).long()

    sample_pos = torch.index_select(pos_tensor, 0, random_pos)
    sample_neg = torch.index_select(neg_tensor, 0, random_neg)

    samples = torch.cat([sample_pos, sample_neg], 0).float()

    return samples

def get_instance_filenames(name_list):
    npzfiles = []
    for instance_name in name_list:
        instance_filename = os.path.join(
            SDF_DATA_DIR, instance_name + ".npz"
        )
        npzfiles += [instance_filename]
    return npzfiles

def interpolate_line(line, num_points):
    """对一条线段插值为 num_points 个点"""
    line = np.array(line)
    if len(line) < 2:
        return np.repeat(line, num_points, axis=0)  # 单点重复
    deltas = np.diff(line, axis=0)
    dists = np.sqrt((deltas ** 2).sum(axis=1))
    cumulative = np.insert(np.cumsum(dists), 0, 0)
    total_length = cumulative[-1]
    new_dists = np.linspace(0, total_length, num_points)

    interp = interp1d(cumulative, line, axis=0)
    return interp(new_dists)


def read_real_lines(lerp_strokes, remove_per_sketches=None, num_points=4096):
    lines = []
    line_seg = []
    with open(lerp_strokes, 'r') as file:
        for line in file:
            if 'v' in line:
                lines.append(np.array(line_seg))
                line_seg = []
            else:
                x, z, y = line.split(' ')
                x, y, z = -float(x), float(y), float(z)
                line_seg.append([x, y, z])
    lines.append(np.array(line_seg))  # Append the last segment
    lines = lines[1:]  # Remove first empty line

    # remove sketches
    if remove_per_sketches is not None:
        num_remove = int(len(lines) * remove_per_sketches)
        print('keeping {} strokes from sketch {}'.format(num_remove, lerp_strokes))
        lines = lines[:num_remove]
    else:
        print('keeping all {} strokes from sketch {}'.format(len(lines), lerp_strokes))

    # 计算每条线的长度
    lengths = []
    for line in lines:
        if len(line) < 2:
            lengths.append(0)
        else:
            deltas = np.diff(line, axis=0)
            length = np.sqrt((deltas ** 2).sum(axis=1)).sum()
            lengths.append(length)

    lengths = np.array(lengths)
    total_length = lengths.sum()

    if total_length == 0:
        # 所有线段都为单点，均匀重复填充
        result = np.concatenate([
            np.repeat(line, num_points // len(lines), axis=0) for line in lines
        ], axis=0)
        return result[:num_points]

    # 按长度排序（长的优先）
    sorted_indices = np.argsort(-lengths)
    sorted_lines = [lines[i] for i in sorted_indices]
    sorted_lengths = lengths[sorted_indices]

    # 为每条线分配插值点数（按长度比例）
    raw_counts = sorted_lengths / sorted_lengths.sum() * num_points
    int_counts = np.floor(raw_counts).astype(int)

    # 分配剩余点
    remainder = num_points - int_counts.sum()
    for i in range(remainder):
        int_counts[i % len(int_counts)] += 1

    # 插值每条线
    resampled_lines = []
    for line, count in zip(sorted_lines, int_counts):
        if count < 2:
            count = 2  # 至少两个点
        interpolated = interpolate_line(line, count)
        resampled_lines.append(interpolated)

    # 合并所有点
    all_points = np.concatenate(resampled_lines, axis=0)

    # 截断（稳妥）
    if all_points.shape[0] > num_points:
        all_points = all_points[:num_points]

    return all_points  # shape: (num_points, 3)

def normalize_to_box(input):
    """
    normalize point cloud to unit bounding box
    center = (max - min)/2
    scale = max(abs(x))
    input: pc [N, P, dim] or [P, dim]
    output: pc, centroid, furthest_distance

    From https://github.com/yifita/pytorch_points
    """
    if len(input.shape) == 2:
        axis = 0
        P = input.shape[0]
        D = input.shape[1]
    elif len(input.shape) == 3:
        axis = 1
        P = input.shape[1]
        D = input.shape[2]
    else:
        raise ValueError()
    
    if isinstance(input, np.ndarray):
        maxP = np.amax(input, axis=axis, keepdims=True)
        minP = np.amin(input, axis=axis, keepdims=True)
        centroid = (maxP+minP)/2
        input = input - centroid
        furthest_distance = np.amax(np.abs(input), axis=(axis, -1), keepdims=True)
        input = input / furthest_distance
    elif isinstance(input, torch.Tensor):
        maxP = torch.max(input, dim=axis, keepdim=True)[0]
        minP = torch.min(input, dim=axis, keepdim=True)[0]
        centroid = (maxP+minP)/2
        input = input - centroid
        in_shape = list(input.shape[:axis])+[P*D]
        furthest_distance = torch.max(torch.abs(input).reshape(in_shape), dim=axis, keepdim=True)[0]
        furthest_distance = furthest_distance.unsqueeze(-1)
        input = input / furthest_distance
    else:
        raise ValueError()

    return input, centroid, furthest_distance

def align_to_bounding_box(source_pc, target_pc, uniform=True):
    src_min = np.min(source_pc, axis=0)
    src_max = np.max(source_pc, axis=0)
    src_center = (src_min + src_max) / 2
    src_size = src_max - src_min

    tgt_min = np.min(target_pc, axis=0)
    tgt_max = np.max(target_pc, axis=0)
    tgt_center = (tgt_min + tgt_max) / 2
    tgt_size = tgt_max - tgt_min

    # scale
    if uniform:
        scale = np.min(tgt_size / src_size)
    else:
        scale = tgt_size / src_size

    # transform
    src_centered = source_pc - src_center
    src_scaled = src_centered * scale
    aligned_pc = src_scaled + tgt_center

    return aligned_pc, scale, src_center, tgt_center