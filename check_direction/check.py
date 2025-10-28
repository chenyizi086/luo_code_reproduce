
import os
import pdb
import numpy as np
import open3d as o3d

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

if __name__ == "__main__":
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

    sketch_pc_train_file = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data/datasets/pc/sketch_pc_4096_train.npy'
    sketch_pc_train = np.load(sketch_pc_train_file)

    # read our sketches 
    index = '10a1783f635b3fc181dff5c2e57ad46e'
    # find the number of element in lines that contains index
    lines_index = lines.index(index)

    obj_file = '/mnt/d/sdfusion/sketch3D_final/data/HolmeSketcher/03001627/train/1-50/10a1783f635b3fc181dff5c2e57ad46e/Detail_0604134220/Strokes.obj'
    
    # --- 可视化 shape_pc_train ---
    shape_pc = o3d.geometry.PointCloud()
    shape_points = np.asarray(shape_pc_train[lines_index])
    shape_points = normalize_to_box(shape_points)[0]  # 假设返回 (normalized_points, box)
    shape_points = shape_points[:, [2, 1, 0]]
    shape_pc.points = o3d.utility.Vector3dVector(shape_points)
    shape_pc.paint_uniform_color([1, 0, 0])  # 红色

    # --- 从 obj 文件读取 mesh 并转换为点云 ---
    sketch_mesh = o3d.io.read_triangle_mesh(obj_file)

    # 从 mesh 转点云
    sketch_points = np.asarray(sketch_mesh.vertices)
    sketch_points = normalize_to_box(sketch_points)[0]
    sketch_pc = o3d.geometry.PointCloud()
    sketch_pc.points = o3d.utility.Vector3dVector(sketch_points)
    sketch_pc.paint_uniform_color([0, 1, 0])  # 绿色

    # sketch_pc = o3d.geometry.PointCloud()
    # sketch_pc.points = o3d.utility.Vector3dVector(sketch_pc_train[idx])
    # sketch_pc.paint_uniform_color([0, 1, 0])  # green

    o3d.visualization.draw_geometries([shape_pc, sketch_pc])

    pdb.set_trace()