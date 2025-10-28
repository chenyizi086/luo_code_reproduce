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


SDF_DATA_DIR = '/mnt/d/sdfusion/luo_data/samples'
DATA_DIR = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data'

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

class SDFSamples(torch.utils.data.Dataset):
    def __init__(
        self,
        split,
        subsample,
        load_ram=False,
        list_file='sdf_{}.txt',
        debug=False
    ):
        super(SDFSamples, self).__init__()

        self.subsample = subsample

        name_list_path = os.path.join(DATA_DIR, 'datasets/split', list_file.format(split))
        self.name_list = [line.rstrip() for line in open(name_list_path)]
        if debug:
            self.name_list = self.name_list[:200]

        # PC data
        name_list_path = os.path.join(DATA_DIR, 'datasets/split/all.txt')
        self.all_pc_names = [line.rstrip() for line in open(name_list_path)]

        self.shape_pcs = np.load(os.path.join(DATA_DIR, 'datasets/pc/shape_pc_4096.npy'))

        print(
            "using "
            + str(len(self.name_list))
            + " shapes "
        )

    def __len__(self):
        return len(self.name_list)

    def __getitem__(self, idx):
        filename = self.name_list[idx]
        shape_index = self.all_pc_names.index(filename)
        shape_pc = self.shape_pcs[shape_index].astype('float32')
        return shape_pc, idx

# class SDFSamples(torch.utils.data.Dataset):
#     def __init__(
#         self,
#         mode,
#         subsample,
#     ):
#         super(SDFSamples, self).__init__()    
#         idx = '03001627'

#         self.mode = mode
#         self.trunc_thres = 0.2
#         self.subsample = subsample

#         self.sketch_path = '/mnt/d/sdfusion/sketch3D_release/syn_sketch/jupyter/large/train_ordered_lerp_strokes_all/{}'.format(idx)
#         # self.sdf_path = '/mnt/d/sdfusion/SDF_fusion_simple_v2/create_data/sdf/{}'.format(idx)
#         self.sdf_path = '/mnt/d/sdfusion/luo_code_refactor/generate_sdf/sdf_file'
#         self.sdf_mesh_dir = '/mnt/d/sdfusion/SDF_fusion_simple_v2/create_data/final_data/{}/sdf_mesh'.format(idx)

#         # 0 sdf value
#         ignore_list_train = ['e19214cabca496a3f7b54e04c7238d7', '67017c046fee2900d09b414c3d8c49bc', \
#                             'ca1cfcf4d5060ead8610f0b48b38e644', 'e8e586ccf4dcac74cad9a65dbad13fea', \
#                             '8748c7f2041761401fc5750ce9890422', '88e514e71b48738bb022c94235bc8601']
#         ignore_list_test = ['108b9cb292fd811cf51f77a6d7299806']

#         test_shape_file_luo = '/mnt/d/sdfusion/luo_data/3DV_VRSketches/list/test.txt'
#         with open(test_shape_file_luo, 'r') as f:
#             lines = f.readlines()
#         self.avoid_shapes = [line.strip() for line in lines]
#         self.avoid_shapes = [item for item in self.avoid_shapes if item not in ignore_list_train and item not in ignore_list_test]

#         self.sample_list = os.listdir(self.sketch_path)[:2000]

#         self.sdf_name_list = []
#         self.sketch_list = []
#         training_ratio = 0.9
#         for sample_num in self.sample_list:
#             idl = sample_num.split('_')[0]

#             if idl in self.avoid_shapes:
#                 continue

#             idl = sample_num.split('_')[0]
#             npz_file = os.path.join(self.sdf_path, idl+'.npz')
#             strokes = os.path.join(self.sketch_path, sample_num)

#             if os.path.exists(npz_file) and os.path.exists(strokes):
#                 self.sdf_name_list.append(npz_file)
#                 self.sketch_list.append(strokes)

#         total = len(self.sdf_name_list)
#         split_idx = int(total * training_ratio)

#         train_sdf = self.sdf_name_list[:split_idx]
#         val_sdf = self.sdf_name_list[split_idx:]

#         if self.mode == 'train':
#             self.sdf_name_list = train_sdf
#             self.sketch_list = self.sketch_list[:split_idx]
#         elif self.mode == 'val':
#             self.sdf_name_list = val_sdf
#             self.sketch_list = self.sketch_list[split_idx:]

#         print(f'found {self.mode}: {len(self.sdf_name_list)} samples')

#     def __len__(self):
#         return len(self.sketch_list)

#     def read_lines(self, lerp_strokes, num_points_target=1024):
#         with open(lerp_strokes, 'r') as f:
#             ori_lines = json.load(f)
        
#         lines = [np.array(line) for line in ori_lines]

#         point = np.concatenate(lines, axis=0)

#         # --- Start of new code to resample points ---
#         num_points_original = point.shape[0]

#         # Handle the edge case of empty input
#         if num_points_original < 2:
#             # Cannot interpolate with less than 2 points.
#             # Here, we return an empty array or you could pad a single point.
#             num_dimensions = point.shape[1] if num_points_original > 0 else 2 # Assume 2D if completely empty
#             return np.zeros((num_points_target, num_dimensions))

#         # If the number of points is already the target, just return it
#         if num_points_original == num_points_target:
#             return point

#         # 1. Create an "index" for the original points, normalized from 0.0 to 1.0
#         original_indices = np.linspace(0, 1, num=num_points_original)

#         # 2. Create the interpolation function for each dimension of your data
#         # 'axis=0' means we treat rows as points and columns as dimensions (e.g., x, y)
#         interp_func = interp1d(original_indices, point, axis=0, kind='linear')

#         # 3. Create the new "index" for the target number of points (4096)
#         target_indices = np.linspace(0, 1, num=num_points_target)

#         # 4. Apply the interpolation function to the new indices to get the resampled points
#         resampled_points = interp_func(target_indices)

#         return resampled_points

#     def unpack_sdf_samples(filename, subsample=None):
#         npz = np.load(filename)
#         if subsample is None:
#             return npz
#         pos_tensor = remove_nans(torch.from_numpy(npz["pos"].astype(float)))
#         neg_tensor = remove_nans(torch.from_numpy(npz["neg"].astype(float)))

#         # split the sample into half
#         half = int(subsample / 2)

#         random_pos = (torch.rand(half) * pos_tensor.shape[0]).long()
#         random_neg = (torch.rand(half) * neg_tensor.shape[0]).long()

#         sample_pos = torch.index_select(pos_tensor, 0, random_pos)
#         sample_neg = torch.index_select(neg_tensor, 0, random_neg)

#         samples = torch.cat([sample_pos, sample_neg], 0).float()

#         return samples

#     def norm_pc(self, pc):
#         pc_min = pc.min(axis=0)
#         pc_max = pc.max(axis=0)

#         center = (pc_max + pc_min) / 2.0
#         pc_centered = pc - center

#         scale = np.max(np.abs(pc_centered)) * 2.0
#         pc_norm = pc_centered / scale
#         return pc_norm

#     def sample_point_cloud(self, sdf_mesh_path, num_points=4096):
#         mesh = o3d.io.read_triangle_mesh(sdf_mesh_path)
#         shape_pc = mesh.sample_points_uniformly(number_of_points=num_points)
#         shape_pc = np.array(shape_pc.points).astype('float32')
#         shape_pc = self.norm_pc(shape_pc)
#         return shape_pc

#     def __getitem__(self, idx):
#         # sketch
#         sketch = self.sketch_list[idx]
#         sketch_pc = self.read_lines(sketch)
#         sketch_pc = self.norm_pc(sketch_pc)
#         sketch_pc = torch.from_numpy(sketch_pc).float()
        
#         # sdf
#         shape_list = [self.sdf_name_list[idx]]

#         sdf_list = shape_list
#         filenames = [instance_name for instance_name in sdf_list]
#         sdfs = [unpack_sdf_samples(filename, self.subsample) for filename in filenames]
#         sdf_data = torch.stack(sdfs, 0)

#         return sketch_pc, idx


class Sketch_SDFSamples(torch.utils.data.Dataset):
    def __init__(
        self,
        mode,
        subsample,
    ):
        super(Sketch_SDFSamples, self).__init__()
        idx = '03001627'

        self.mode = mode
        self.trunc_thres = 0.2
        self.subsample = subsample

        self.sketch_path = '/mnt/d/sdfusion/sketch3D_release/syn_sketch/jupyter/large/train_ordered_lerp_strokes_all/{}'.format(idx)
        # self.sdf_path = '/mnt/d/sdfusion/SDF_fusion_simple_v2/create_data/sdf/{}'.format(idx)
        self.sdf_path = '/mnt/d/sdfusion/luo_code_refactor/generate_sdf/sdf_file'
        self.sdf_mesh_dir = '/mnt/d/sdfusion/SDF_fusion_simple_v2/create_data/final_data/{}/sdf_mesh'.format(idx)

        # # 0 sdf value
        # ignore_list_train = ['e19214cabca496a3f7b54e04c7238d7', '67017c046fee2900d09b414c3d8c49bc', \
        #                     'ca1cfcf4d5060ead8610f0b48b38e644', 'e8e586ccf4dcac74cad9a65dbad13fea', \
        #                     '8748c7f2041761401fc5750ce9890422', '88e514e71b48738bb022c94235bc8601']
        # ignore_list_test = ['108b9cb292fd811cf51f77a6d7299806']

        test_shape_file_luo = '/mnt/d/sdfusion/luo_data/3DV_VRSketches/list/test.txt'
        with open(test_shape_file_luo, 'r') as f:
            lines = f.readlines()
        self.avoid_shapes = [line.strip() for line in lines]
        # self.avoid_shapes = [item for item in self.avoid_shapes if item not in ignore_list_train and item not in ignore_list_test]

        self.sample_list = os.listdir(self.sketch_path)[:2000]

        self.sdf_name_list = []
        self.sketch_list = []
        self.all_sdf_mesh = []
        training_ratio = 0.9
        for sample_num in self.sample_list:
            idl = sample_num.split('_')[0]

            if idl in self.avoid_shapes:
                continue

            idl = sample_num.split('_')[0]
            npz_file = os.path.join(self.sdf_path, idl+'.npz')
            strokes = os.path.join(self.sketch_path, sample_num)
            sdf_mesh = os.path.join(self.sdf_mesh_dir, f"{idl}.obj")

            if os.path.exists(npz_file) and os.path.exists(strokes) and os.path.exists(sdf_mesh):
                self.sdf_name_list.append(npz_file)
                self.sketch_list.append(strokes)
                self.all_sdf_mesh.append(sdf_mesh)

        total = len(self.sdf_name_list)
        split_idx = int(total * training_ratio)

        train_sdf = self.sdf_name_list[:split_idx]
        val_sdf = self.sdf_name_list[split_idx:]

        if self.mode == 'train':
            self.sdf_name_list = train_sdf
            self.sketch_list = self.sketch_list[:split_idx]
        elif self.mode == 'val':
            self.sdf_name_list = val_sdf
            self.sketch_list = self.sketch_list[split_idx:]

        print(f'found {self.mode}: {len(self.sdf_name_list)} samples')

    def __len__(self):
        return len(self.sketch_list)

    def read_lines(self, lerp_strokes, num_points_target=1024):
        with open(lerp_strokes, 'r') as f:
            ori_lines = json.load(f)
        
        lines = [np.array(line) for line in ori_lines]

        point = np.concatenate(lines, axis=0)

        # --- Start of new code to resample points ---
        num_points_original = point.shape[0]

        # Handle the edge case of empty input
        if num_points_original < 2:
            # Cannot interpolate with less than 2 points.
            # Here, we return an empty array or you could pad a single point.
            num_dimensions = point.shape[1] if num_points_original > 0 else 2 # Assume 2D if completely empty
            return np.zeros((num_points_target, num_dimensions))

        # If the number of points is already the target, just return it
        if num_points_original == num_points_target:
            return point

        # 1. Create an "index" for the original points, normalized from 0.0 to 1.0
        original_indices = np.linspace(0, 1, num=num_points_original)

        # 2. Create the interpolation function for each dimension of your data
        # 'axis=0' means we treat rows as points and columns as dimensions (e.g., x, y)
        interp_func = interp1d(original_indices, point, axis=0, kind='linear')

        # 3. Create the new "index" for the target number of points (4096)
        target_indices = np.linspace(0, 1, num=num_points_target)

        # 4. Apply the interpolation function to the new indices to get the resampled points
        resampled_points = interp_func(target_indices)

        return resampled_points

    def norm_pc(self, pc):
        pc_min = pc.min(axis=0)
        pc_max = pc.max(axis=0)

        center = (pc_max + pc_min) / 2.0
        pc_centered = pc - center

        scale = np.max(np.abs(pc_centered)) * 2.0
        pc_norm = pc_centered / scale
        return pc_norm

    def sample_point_cloud(self, sdf_mesh_path, num_points=1024):
        mesh = o3d.io.read_triangle_mesh(sdf_mesh_path)
        shape_pc = mesh.sample_points_uniformly(number_of_points=num_points)
        shape_pc = np.array(shape_pc.points).astype('float32')
        shape_pc = self.norm_pc(shape_pc)
        return shape_pc

    def __getitem__(self, idx):
        # sketch
        sketch = self.sketch_list[idx]
        sketch_pc = self.read_lines(sketch)
        sketch_pc = self.norm_pc(sketch_pc)
        # sketch_pc = normalize_to_box(sketch_pc)[0]

        # sdf
        shape_list = [self.sdf_name_list[idx]]

        sdf_list = shape_list
        filenames = [instance_name for instance_name in sdf_list]
        sdfs = [unpack_sdf_samples(filename, self.subsample) for filename in filenames]
        sdfs = torch.stack(sdfs, 0)

        # mesh
        shape_pc = [self.sample_point_cloud(self.all_sdf_mesh[idx])]
        shape_pc = np.stack(shape_pc, 0)

        pc_data = np.concatenate((np.expand_dims(sketch_pc, 0), shape_pc), axis=0).astype(np.float32)

        return pc_data, sdfs, idx, np.array([self.sdf_name_list.index(instance_name) for instance_name in shape_list]) #, hull_point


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