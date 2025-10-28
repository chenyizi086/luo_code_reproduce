
import os
import glob
import numpy as np
from scipy.interpolate import interp1d
import open3d as o3d

import pdb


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


def read_real_lines(lerp_strokes, num_points=4096):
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

def gen_sketch_pc():
    split = 'test'
    # read txt files
    train_txt_path = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data/datasets/split/all.txt'
    # read lines
    with open(train_txt_path, 'r') as f:
        lines = f.readlines()
        # remove newline character
    lines = [line.strip() for line in lines]
    print('Total number of training data:', len(lines))
    
    # read npy files
    shape_pc_train_file = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data/datasets/pc/shape_pc_4096.npy'
    shape_pc_train = np.load(shape_pc_train_file)

    sketch_path_real = '/mnt/d/sdfusion/sketch3D_final/data/HolmeSketcher/03001627'
    sketch_path = os.path.join(sketch_path_real, split)
    sample_list = os.listdir(sketch_path)
    sketch_index = []
    sketch_list = []
    for sample_num in sample_list:
        if split == 'train' and sample_num == '204-303':
            continue
        idl = sample_num.split('_')[0]
        for idx in os.listdir(os.path.join(sketch_path, idl)):
            strokes = glob.glob(os.path.join(sketch_path, sample_num, idx, 'Detail_*', 'Strokes.curves'))[0]
            sketch_list.append(strokes)
            sketch_index.append(idx)
    name_list = sketch_index
    print('found {} real sketch samples'.format(len(sketch_list)))
    # save sketch_index to txt
    with open('/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data/datasets/split/sketch_{}.txt'.format(split), 'w') as f:
        for item in sketch_index:
            f.write("%s\n" % item)

    sketch_pc_all = []
    for item, index in zip(sketch_list, sketch_index):
        # get shape pc by index
        lines_index = lines.index(index)
        shape_pc = shape_pc_train[lines_index] # shape: (6778, 4096, 3)
        # shape_pc = normalize_to_box(shape_pc)[0]

        sketch_points = read_real_lines(item)
        # sketch_points = normalize_to_box(sketch_points)[0]
        sketch_points = sketch_points[:, [2, 1, 0]]
        sketch_points, _, _, _ = align_to_bounding_box(sketch_points, shape_pc, uniform=True)

        if index == '117930a8f2e37f9b707cdefe012d0353':
            # visualize the shape_pc and sketch_pc together
            shape_pc_o3d = o3d.geometry.PointCloud()
            shape_pc_o3d.points = o3d.utility.Vector3dVector(shape_pc)
            sketch_pc_o3d = o3d.geometry.PointCloud()
            sketch_pc_o3d.points = o3d.utility.Vector3dVector(sketch_points)
            o3d.visualization.draw_geometries([shape_pc_o3d, sketch_pc_o3d])

            sketch_pc_all.append(sketch_points)
            pdb.set_trace()

    sketch_pc_all = np.concatenate([pc[np.newaxis, ...] for pc in sketch_pc_all], axis=0)
    print('sketch_pc_all shape:', sketch_pc_all.shape)  # (N, 4096, 3)
    np.save('/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data/datasets/pc/sketch_pc_4096_{}.npy'.format(split), sketch_pc_all)

    pdb.set_trace()

if __name__ == "__main__":
    gen_sketch_pc()

