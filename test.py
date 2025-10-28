import torch
import os
import numpy as np
import random
from utils.sdf_utils import create_mesh

import pytorch3d.loss
import torch
import os
from pytorch3d.io import load_ply
from pytorch3d.structures import Meshes, join_meshes_as_batch
from pytorch3d.ops import sample_points_from_meshes
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from models.encoder.pointnet2_cls_msg import PointNetEncoder
from pytorch3d.structures import Pointclouds
from pytorch3d.loss import chamfer_distance
import open3d as o3d

import pdb

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

SDF_DATA_DIR = '/mnt/d/sdfusion/luo_data/samples'
DATA_DIR = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data'
def get_instance_filenames(name_list):
    npzfiles = []
    for instance_name in name_list:
        instance_filename = os.path.join(
            SDF_DATA_DIR, instance_name + ".npz"
        )
        npzfiles += [instance_filename]
    return npzfiles

def remove_nans(tensor):
    tensor_nan = torch.isnan(tensor[:, 3])
    return tensor[~tensor_nan, :]

def unpack_sdf_samples_from_ram(data, subsample=None):
    if subsample is None:
        return data
    pos_tensor = data[0]
    neg_tensor = data[1]

    # split the sample into half
    half = int(subsample / 2)

    pos_size = pos_tensor.shape[0]
    neg_size = neg_tensor.shape[0]

    pos_start_ind = random.randint(0, pos_size - half)
    sample_pos = pos_tensor[pos_start_ind : (pos_start_ind + half)]

    if neg_size <= half:
        random_neg = (torch.rand(half) * neg_tensor.shape[0]).long()
        sample_neg = torch.index_select(neg_tensor, 0, random_neg)
    else:
        neg_start_ind = random.randint(0, neg_size - half)
        sample_neg = neg_tensor[neg_start_ind : (neg_start_ind + half)]

    samples = torch.cat([sample_pos, sample_neg], 0).float()

    return samples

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

class Sketch_SDFSamples(torch.utils.data.Dataset):
    def __init__(
        self,
        split,
        subsample,
        sample_extra=0,
        load_ram=False,
        debug=False
    ):
        super(Sketch_SDFSamples, self).__init__()
        self.split = split
        self.subsample = subsample
        self.sample_extra = sample_extra
        DATA_DIR = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data'
        name_list_path = os.path.join(DATA_DIR, f'datasets/split/sdf_{split}_sketch.txt')
        self.name_list = [line.rstrip() for line in open(name_list_path)]
        if debug:
            self.name_list = self.name_list[:202]

        name_list_path = os.path.join(DATA_DIR, f'datasets/split/sdf_{split}.txt')
        self.sdf_name_list = [line.rstrip() for line in open(name_list_path)]

        self.npyfiles = get_instance_filenames(self.sdf_name_list)
        name_list_path = os.path.join(DATA_DIR, 'datasets/split/all.txt')
        self.all_pc_names = [line.rstrip() for line in open(name_list_path)]
        self.shape_pc = np.load(os.path.join(DATA_DIR, 'datasets/pc/shape_pc_4096.npy')).astype('float32')
        self.sketch_pc = np.load(os.path.join(DATA_DIR, f'datasets/pc/sketch_pc_4096_{split}.npy')).astype('float32')

        self.extra_shape_list = [item for item in self.sdf_name_list if item not in self.name_list]
        print(
            "using "
            + str(len(self.name_list))
            + " shapes "
        )

        self.load_ram = load_ram

        if load_ram:
            self.loaded_data = []
            for f in self.npyfiles:
                filename = os.path.join(SDF_DATA_DIR, f)
                npz = np.load(filename)
                pos_tensor = remove_nans(torch.from_numpy(npz["pos"]))
                neg_tensor = remove_nans(torch.from_numpy(npz["neg"]))
                self.loaded_data.append(
                    [
                        pos_tensor[torch.randperm(pos_tensor.shape[0])],
                        neg_tensor[torch.randperm(neg_tensor.shape[0])],
                    ]
                )

    def __len__(self):
        return len(self.name_list)

    def __getitem__(self, idx):
        # filename = self.npyfiles[idx]
        instance_name = self.name_list[idx]
        sketch_pc = self.sketch_pc[idx]

        # Sample extra shape from extra shape list
        shape_list = [instance_name]
        if len(self.extra_shape_list) > self.sample_extra:
            extra_shape = random.sample(self.extra_shape_list, self.sample_extra)
            shape_list.extend(extra_shape)
        shape_index = [self.all_pc_names.index(instance_name) for instance_name in shape_list]
        shape_pc = self.shape_pc[shape_index]
        sdf_list = shape_list
        filenames = [os.path.join(SDF_DATA_DIR, instance_name + ".npz") for instance_name in sdf_list]

        # get convex hull SDF points
        # hull_point = np.load(os.path.join(DATA_DIR, 'datasets/sketch_SDF', instance_name +'.npy')).astype('float32')
        pc_data = np.concatenate((np.expand_dims(sketch_pc, axis=0), shape_pc), axis=0)
        if self.load_ram:
            return (
                pc_data, unpack_sdf_samples_from_ram(self.loaded_data[idx], self.subsample),
                idx
            )
        else:
            sdfs = [unpack_sdf_samples(filename, self.subsample) for filename in filenames]
            return pc_data, torch.stack(sdfs, 0), idx, np.array([self.sdf_name_list.index(instance_name) for instance_name in shape_list]) #, hull_point

def sample_ply(obj_paths):
    mesh_list = []
    for obj_path in obj_paths:
        if not os.path.exists(obj_path):
            obj_path = os.path.join(os.path.dirname(__file__), 'template.ply')
        verts, faces = load_ply(obj_path)
        mesh = Meshes(verts=[verts], faces=[faces])
        mesh_list.append(mesh)
    meshes = join_meshes_as_batch(mesh_list)
    pcs = sample_points_from_meshes(
                meshes, num_samples=4096)
    return pcs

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

def calculate_fscore(gt: o3d.geometry.PointCloud, pr: o3d.geometry.PointCloud, th: float=0.01):
    '''Calculates the F-score between two point clouds with the corresponding threshold value.'''
    d1 = gt.compute_point_cloud_distance(pr)
    d2 = pr.compute_point_cloud_distance(gt)
    
    if len(d1) and len(d2):
        recall = float(sum(d < th for d in d2)) / float(len(d2))
        precision = float(sum(d < th for d in d1)) / float(len(d1))

        if recall+precision > 0:
            fscore = 2 * recall * precision / (recall + precision)
        else:
            fscore = 0
    else:
        fscore = 0
        precision = 0
        recall = 0

    return fscore, precision, recall

def normalized(points, old_min_max):
    """
    points: [B,N,3] or [N,3]
    old_min_max: [B,3,2] or [3,2] (目标 AABB)
    """
    if points.dim() == 3:  # batch
        new_min = points.min(dim=1, keepdim=True)[0]  # [B,1,3]
        new_max = points.max(dim=1, keepdim=True)[0]  # [B,1,3]

        old_min = old_min_max[..., 0].unsqueeze(1)  # [B,1,3]
        old_max = old_min_max[..., 1].unsqueeze(1)  # [B,1,3]
    elif points.dim() == 2:  # single
        new_min = points.min(dim=0, keepdim=True)   # [1,3]
        new_max = points.max(dim=0, keepdim=True)
        old_min = old_min_max[:,0].unsqueeze(0)     # [1,3]
        old_max = old_min_max[:,1].unsqueeze(0)     # [1,3]
    else:
        raise ValueError("points must be [B,N,3] or [N,3]")

    normalized_points = old_min + (points - new_min) * (old_max - old_min) / (new_max - new_min)
    return normalized_points

def compute_CD(selected, samples, encoder, decoder, split, vis=False):
    """
    selected: index list of shape samples for evaluation
    epoch: the epoch of ckpt to be evaluated
    samples: dataset class
    encoder: loaded PointNet++ encoder
    decoder: loaded DeepSDF decoder
    split: 'train' or 'test'
    vis: whether to visualize
    """
    testing_folder = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data/exp'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cd_list = []
    F_score_list = []
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        for id, index in enumerate(selected):
            pc_data, voxel_data, sdf_data, indices = samples[index]
            pc_data = pc_data[1:]
            points = torch.tensor(pc_data).to(device)
            embs = encoder(points.transpose(2, 1))

            predicted_shape_emb = embs[0]
            
            predict_filename = os.path.join(testing_folder, f'{split}_{index}_predict')
            if not os.path.exists(predict_filename + '.ply'):
                success = create_mesh(
                    decoder, predicted_shape_emb, predict_filename, N=64, max_batch=int(2 ** 18)
                )

            ply_paths = [predict_filename + '.ply']

            gen_pcs = sample_ply(ply_paths).cuda()
            gt_shape = points
            gen_pcs = normalize_to_box(gen_pcs)[0].cuda()
            gt_shape = normalize_to_box(points)[0].cuda()

            # mins = gt_shape.min(dim=1, keepdim=True)[0]  # [B,1,3]
            # maxs = gt_shape.max(dim=1, keepdim=True)[0]  # [B,1,3]
            # old_min_max_arr = torch.stack([mins.squeeze(1), maxs.squeeze(1)], dim=-1).cuda()
            # gen_pcs = normalized(gen_pcs, old_min_max_arr)

            # gen_pcs = Pointclouds(points=gen_pcs)
            # gt_shape = Pointclouds(points=gt_shape)

            import open3d as o3d
            pred_pc_o3d = o3d.geometry.PointCloud()
            pred_pc_o3d.points = o3d.utility.Vector3dVector(gen_pcs.cpu().numpy()[0])
            pred_pc_o3d.paint_uniform_color([1, 0, 0])  # 红色
            gt_pc_o3d = o3d.geometry.PointCloud()
            gt_pc_o3d.points = o3d.utility.Vector3dVector(gt_shape.cpu().numpy()[0])
            gt_pc_o3d.paint_uniform_color([0, 1, 0])  # 绿色

            # pred_bbox = pred_pc_o3d.get_axis_aligned_bounding_box()
            # pred_bbox.color = (1, 0, 0)
            # gt_bbox = gt_pc_o3d.get_axis_aligned_bounding_box()
            # gt_bbox.color = (0, 1, 0)
            # o3d.visualization.draw_geometries([pred_pc_o3d, gt_pc_o3d])

            cd_dist = pytorch3d.loss.chamfer_distance(gen_pcs, gt_shape, batch_reduction=None)[0]
            print(cd_dist.item())
            # pdb.set_trace()
            cd_list.append(cd_dist)

            # pred_pc_o3d = Pointclouds(points=gen_pcs)
            # gt_pc_o3d = Pointclouds(points=gt_shape[1:2])

            fscore, precision, recall = calculate_fscore(gt_pc_o3d, pred_pc_o3d, th=2*0.02)
            print('Index: {}, F-score: {}, Precision: {}, Recall: {}'.format(index, fscore, precision, recall))
            F_score_list.append(fscore)

        print('mean CD:', torch.mean(torch.stack(cd_list)))
        print('mean F-score:', np.mean(F_score_list))
        pdb.set_trace()

class SDFDecoder(nn.Module):
    def __init__(
        self,
    ):
        super(SDFDecoder, self).__init__()
        self.config = {
            "NetworkSpecs": {
                "dims": [512, 512, 512, 512, 512],
                "dropout": [0, 1, 2, 3],
                "dropout_prob": 0.0,
                "norm_layers": [0, 1, 2, 3],
                "latent_in": [],
                "xyz_in_all": False,
                "use_tanh": False,
                "latent_dropout": False,
                "weight_norm": True,
            }
        }

        latent_size = 256
        dims = self.config["NetworkSpecs"]["dims"]
        dropout = self.config["NetworkSpecs"]["dropout"]
        dropout_prob = self.config["NetworkSpecs"]["dropout_prob"]
        norm_layers = self.config["NetworkSpecs"]["norm_layers"]
        latent_in = self.config["NetworkSpecs"]["latent_in"]
        weight_norm = self.config["NetworkSpecs"]["weight_norm"]
        xyz_in_all = self.config["NetworkSpecs"]["xyz_in_all"]
        use_tanh = self.config["NetworkSpecs"]["use_tanh"]
        latent_dropout = self.config["NetworkSpecs"]["latent_dropout"]

        def make_sequence():
            return []

        dims = [latent_size + 3] + dims + [1]

        self.num_layers = len(dims)
        self.norm_layers = norm_layers
        self.latent_in = latent_in
        self.latent_dropout = latent_dropout
        if self.latent_dropout:
            self.lat_dp = nn.Dropout(0.2)

        self.xyz_in_all = xyz_in_all
        self.weight_norm = weight_norm

        for layer in range(0, self.num_layers - 1):
            if layer + 1 in latent_in:
                out_dim = dims[layer + 1] - dims[0]
            else:
                out_dim = dims[layer + 1]
                if self.xyz_in_all and layer != self.num_layers - 2:
                    out_dim -= 3

            if weight_norm and layer in self.norm_layers:
                setattr(
                    self,
                    "lin" + str(layer),
                    nn.utils.weight_norm(nn.Linear(dims[layer], out_dim)),
                )
            else:
                setattr(self, "lin" + str(layer), nn.Linear(dims[layer], out_dim))

            if (
                (not weight_norm)
                and self.norm_layers is not None
                and layer in self.norm_layers
            ):
                setattr(self, "bn" + str(layer), nn.LayerNorm(out_dim))

        self.use_tanh = use_tanh
        if use_tanh:
            self.tanh = nn.Tanh()
        self.relu = nn.ReLU()

        self.dropout_prob = dropout_prob
        self.dropout = dropout
        self.th = nn.Tanh()
    
        # input: N x (L+3)
    def forward(self, latent, xyz):
        input = torch.cat([latent, xyz], dim=1)

        # xyz = input[:, -3:]

        if input.shape[1] > 3 and self.latent_dropout:
            latent_vecs = input[:, :-3]
            latent_vecs = F.dropout(latent_vecs, p=0.2, training=self.training)
            x = torch.cat([latent_vecs, xyz], 1)
        else:
            x = input

        for layer in range(0, self.num_layers - 1):
            lin = getattr(self, "lin" + str(layer))
            if layer in self.latent_in:
                x = torch.cat([x, input], 1)
            elif layer != 0 and self.xyz_in_all:
                x = torch.cat([x, xyz], 1)
            x = lin(x)
            # last layer Tanh
            if layer == self.num_layers - 2 and self.use_tanh:
                x = self.tanh(x)
            if layer < self.num_layers - 2:
                if (
                    self.norm_layers is not None
                    and layer in self.norm_layers
                    and not self.weight_norm
                ):
                    bn = getattr(self, "bn" + str(layer))
                    x = bn(x)
                x = self.relu(x)
                if self.dropout is not None and layer in self.dropout:
                    x = F.dropout(x, p=self.dropout_prob, training=self.training)

        if hasattr(self, "th"):
            x = self.th(x)

        return x

def remove_module_prefix(state_dict):
    new_state_dict = {}
    for key in state_dict.keys():  # key 比如 'vqvae', 'sketch_encoder', ...
        if key.startswith('module.'):
            new_state_dict[key[7:]] = state_dict[key]  # 去掉 'module.'
        else:
            new_state_dict[key] = state_dict[key]
    return new_state_dict

def load_model(self, last_resume_ckpt, load_optimizer=True, load_NF=True):
    checkpoint = torch.load(last_resume_ckpt, map_location=device)
    self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
    self.decoder.load_state_dict(checkpoint['decoder_state_dict'])
    if hasattr(self, "sigma_layer") and load_optimizer:
        self.sigma_layer.load_state_dict(checkpoint['sigma_layer_state_dict'])
    if hasattr(self, "latent_flow_network") and load_NF:
        self.latent_flow_network.load_state_dict(checkpoint['latent_flow_state_dict'])


if __name__ == '__main__':
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    selected = list(range(202))
    test_samples = Sketch_SDFSamples('test', 8192, sample_extra=0, load_ram=False, debug=False)
    encoder = PointNetEncoder(k=256).to(device)
    decoder = SDFDecoder().to(device)

    DATA_DIR = '/mnt/d/sdfusion/luo_data/3DV_VRSketches'
    last_resume_ckpt = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data/models/stage2_GenNF/model_epoch_300_.pth'
    checkpoint = torch.load(last_resume_ckpt, map_location=device)

    encoder_checkpoint = remove_module_prefix(checkpoint['encoder_state_dict'])
    encoder.load_state_dict(encoder_checkpoint)
    decoder_checkpoint = remove_module_prefix(checkpoint['decoder_state_dict'])
    decoder.load_state_dict(decoder_checkpoint)

    compute_CD(selected, test_samples, encoder, decoder, 'test', vis=False)
    pdb.set_trace()
