from statistics import mode
import torch
import torch.nn as nn
import math
import importlib
import os
import numpy as np
from einops import rearrange
from utils.model_utils import dict_from_module, get_spec_with_default, loss_NCE, loss_NCE_adapted
import torch.nn.functional as F
from utils.pc_utils import sample_farthest_points
from tqdm import tqdm
import open3d as o3d

import pdb

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

EXP_DIR = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data/models'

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

class Trainer(object):
    def __init__(self, exp_name, config, debug, batch_size = 4, sample_extra = 1, remove_per_sketches=None):
        self.config = config
        self.debug = debug
        self.remove_per_sketches = remove_per_sketches
    
        self.batch_size = batch_size
        self.sample_extra =  sample_extra
        self.exp_dir = os.path.join(EXP_DIR, exp_name)
        if not os.path.exists(self.exp_dir):
            os.mkdir(self.exp_dir)

        self.init_network()

    def init_network(self):
        # Prepare encoder and decoder
        ## import config here
        self.SamplesPerScene = get_spec_with_default(self.config, "SamplesPerScene", 8192)
        self.ClampingDistance = get_spec_with_default(self.config, "ClampingDistance", 0.1)

        from models.encoder.pointnet2_cls_msg import PointNetEncoder
        from models.decoder.sdf import SDFDecoder
        from torch.utils.data import DataLoader

        encoder = PointNetEncoder(k=self.config.CodeLength).to(device)
        self.encoder = nn.DataParallel(encoder)
        decoder = SDFDecoder(config=self.config).to(device)
        self.decoder = nn.DataParallel(decoder)
        DATA_DIR = '/mnt/d/sdfusion/luo_data/3DV_VRSketches'
        # if not hasattr(self.config, 'encoder_from_scratch'):
        #     encoder_path = os.path.join(DATA_DIR, 'models/stage1_decoder/encoder_latest.pth')
        #     checkpoint = torch.load(encoder_path, map_location=device)
        #     self.encoder.load_state_dict(checkpoint['model_state_dict'])

        encoder_path = os.path.join(DATA_DIR, 'models/stage1_decoder/encoder_latest_pretrain.pth')
        checkpoint = torch.load(encoder_path, map_location=device)
        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])

        sdf_decoder_path = os.path.join(DATA_DIR, 'models/stage1_decoder/decoder_latest.pth')
        checkpoint = torch.load(sdf_decoder_path, map_location=device)
        self.decoder.load_state_dict(checkpoint['model_state_dict'])
        latent_code_path = os.path.join(DATA_DIR, 'models/stage1_decoder/latent_code.pth')
        self.gt_emb = torch.load(latent_code_path, map_location=device)['latent_codes']['weight']
        from data.SDF_datasets import SDFSamples
        self.train_shape_samples = SDFSamples('train', self.SamplesPerScene)
        self.train_shape_data_loader = DataLoader(
                                                dataset=self.train_shape_samples, 
                                                batch_size=self.batch_size * 2,
                                                shuffle=True,
                                                num_workers=0,
                                                drop_last=True
                                                )
        self.decoder.eval()
        self.sigma_layer = nn.Linear(self.config.CodeLength, self.config.CodeLength).to(device)

        # Prepare normalzing flow
        from models.decoder import latent_flows
        if hasattr(self.config, 'conditional_NF') and self.config.conditional_NF:
            self.latent_flow_network = latent_flows.get_generator(num_inputs=self.config.CodeLength, num_cond_inputs=self.config.CodeLength, device=device, flow_type='realnvp_half', num_blocks=5, num_hidden=1024)
        else:
            self.latent_flow_network = latent_flows.get_generator(num_inputs=self.config.CodeLength, num_cond_inputs=None, device=device, flow_type='realnvp_half', num_blocks=5, num_hidden=1024)

        from data.SDF_datasets_ori import Sketch_SDFSamples
        # add extra shapes and define index
        self.train_samples = Sketch_SDFSamples('train', 8192, sample_extra=self.sample_extra, load_ram=False, debug=self.debug, remove_per_sketches=self.remove_per_sketches)
        # Prepare test dataloader
        self.test_samples = Sketch_SDFSamples('test', 8192, sample_extra=0, load_ram=False, debug=self.debug, remove_per_sketches=self.remove_per_sketches)

        self.train_data_loader = DataLoader(
                                                dataset=self.train_samples,
                                                batch_size=self.batch_size,
                                                shuffle=True,
                                                num_workers=0,
                                                drop_last=True
                                                )
        self.test_data_loader = DataLoader(
                                                dataset=self.test_samples,
                                                batch_size=self.batch_size,
                                                shuffle=False,
                                                num_workers=0,
                                                drop_last=True
                                            )
        self.sketch_index = [i*2 for i in range(self.batch_size)]
        self.shape_gt_index = [i+1 for i in self.sketch_index]
        self.shape_index = self.shape_gt_index
        sdf_gt_index = [i for i in range(self.batch_size)]
        self.sdf_index = sdf_gt_index

        self.test_sketch_index = [i*2 for i in range(self.batch_size)]
        self.test_shape_index = [i+1 for i in self.test_sketch_index]
        self.test_sdf_index = [i for i in range(self.batch_size)]

    def load_model(self, last_resume_ckpt, load_optimizer=True, load_NF=True):
        checkpoint = torch.load(last_resume_ckpt, map_location=device)
        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self.decoder.load_state_dict(checkpoint['decoder_state_dict'])
        if hasattr(self, "sigma_layer") and load_optimizer:
            self.sigma_layer.load_state_dict(checkpoint['sigma_layer_state_dict'])
        if hasattr(self, "latent_flow_network") and load_NF:
            self.latent_flow_network.load_state_dict(checkpoint['latent_flow_state_dict'])

        if hasattr(self, "optimizer") and load_optimizer:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict']) 
        if hasattr(self, "flow_optimizer") and 'flow_optimizer_state_dict' in checkpoint.keys() and load_optimizer:
            self.flow_optimizer.load_state_dict(checkpoint['flow_optimizer_state_dict']) 

    def eval_encoder_epoch(self, epoch, data_loader):
        emb_loss_fun = nn.MSELoss()
        loss_emb_array = []
        self.encoder.train()

        for pc_data, indices in tqdm(data_loader):
            shape_points = pc_data.transpose(2, 1).to(device)
            shape_gt_emb = self.gt_emb[indices]

            shape_feat = self.encoder(shape_points)
            loss = emb_loss_fun(shape_feat, shape_gt_emb)
            loss_emb_array.append(loss.item())

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        print("[{}] Epoch {} | Emb loss: {:.4f}".format('Train', epoch, np.mean(loss_emb_array)) )

        return {
                "train_emb_loss": np.mean(np.array(loss_emb_array))
                }
    
    def train_network(self, epochs, saving_intervals, resume=False, use_testing=False):
        self.eval_epoch_fun = get_spec_with_default(self.config, "eval_epoch_fun", "eval_one_epoch")
        self.starting_epoch = 0
        # Prepare optimizer
        self.flow_optimizer = torch.optim.Adam(self.latent_flow_network.parameters(), lr=0.00003)
        self.optimizer = torch.optim.Adam(
            [
            {"params": self.sigma_layer.parameters(), "lr": 0.0001},
            {"params": self.encoder.parameters(), "lr": 0.0001},
            ]
            )

        if hasattr(self.config, "resume_ckpt"):
            if hasattr(self.config, 'conditional_NF') and self.config.conditional_NF:
                self.load_model(os.path.join(EXP_DIR, self.config.resume_ckpt), load_optimizer=False, load_NF=False)
            else:
                self.load_model(os.path.join(EXP_DIR, self.config.resume_ckpt), load_optimizer=False)
        if resume:
            # Resume training
            self.resume()
        # Feed point cloud into encoder and get feat vectors
        self.EPS = 1e-6
        self.loss_l1_sum = torch.nn.L1Loss(reduction="sum")
        self.loss_l1 = torch.nn.L1Loss(reduction="mean")
        from pytorch_metric_learning import losses
        self.contrastive_loss = losses.ContrastiveLoss()
        # triplet loss
        from utils.triplet_loss import OnlineTripletLoss, AllNegativeTripletSelector
        self.triplet_loss = OnlineTripletLoss(self.config.margin, AllNegativeTripletSelector())

        # latent loss
        if hasattr(self.config, 'latent_loss') and self.config.latent_loss == 'contrastive':
            self.loss_latent_fn = losses.ContrastiveLoss()
        else:
            self.loss_latent_fn = torch.nn.MSELoss()

        eval_one_epoch = getattr(self, self.eval_epoch_fun)
        for epoch in range(self.starting_epoch+1, epochs+1):
            print('epoch:', epoch)
            if epoch == 1:
                self.save_model(0, name='initial')

            if self.config.load_AE_model and self.config.train_shape_encoder and epoch <= self.config.encoder_epoch :
                # train pointcloud, no need to train
                # stage1: train Autoencoder: align embedding space
                print('Start training encoder with shape SDF loss...')
                loss_dict = self.eval_encoder_epoch(epoch, self.train_shape_data_loader)
                loss_dict.update({"epoch": epoch})
                if epoch % saving_intervals == 0:
                    self.save_model(epoch, name='pretrain_encoder')
            else:
                print('Start training AE model...')
                # stage2: train Flow model
                loss_dict = eval_one_epoch(epoch, self.train_data_loader, is_training=True)
                new_dict = {f'train_{key}': loss_dict[key] for key in loss_dict.keys()}
                new_dict.update({"epoch": epoch})

                # Save model
                if epoch % saving_intervals == 0:
                    self.save_model(epoch, name='sketch_fine_tune')
                    if use_testing:
                        # validation function
                        loss_dict = eval_one_epoch(epoch, self.test_data_loader, is_training=False)
                        new_dict = {f'test_{key}': loss_dict[key] for key in loss_dict.keys()}
                        new_dict.update({"epoch": epoch})

    def save_model(self, epoch, name):
        save_model_path = os.path.join(self.exp_dir, name, f'model_epoch_{epoch}.pth')
        if not os.path.exists(os.path.dirname(save_model_path)):
            os.mkdir(os.path.dirname(save_model_path))
        # save_model_path = os.path.join(self.exp_dir, f'model_latest.pth')
        torch.save({
            'encoder_state_dict': self.encoder.state_dict(),
            'decoder_state_dict': self.decoder.state_dict(),
            'sigma_layer_state_dict': self.sigma_layer.state_dict(),
            'latent_flow_state_dict': self.latent_flow_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'flow_optimizer_state_dict': self.flow_optimizer.state_dict(),
        }, save_model_path)
        print(f"Epoch {epoch} model saved at {save_model_path}")

    def eval_one_epoch_AE(self, epoch, data_loader, is_training=True):
        if is_training:
            self.sigma_layer.train()
            self.latent_flow_network.train()
            # train encoder with shape SDF loss
            if hasattr(self.config, "freeze_encoder") and self.config.freeze_encoder:
                self.encoder.eval()
                for param in self.encoder.module.parameters():
                    param.requires_grad = False
            else:
                self.encoder.train()
            sketch_index = self.sketch_index
            shape_index = self.shape_index
            sdf_index = self.sdf_index
        else:
            self.sigma_layer.eval()
            self.latent_flow_network.eval()
            self.encoder.eval()
            sketch_index = self.test_sketch_index
            shape_index = self.test_shape_index
            sdf_index = self.test_sdf_index

        loss_list = ["L1_loss", "NCE_loss", "Triplet_loss", "Contrastive_loss", "prob_loss","sketch_sdf_loss","shape_sdf_loss","latent_loss","sample_sketch_sdf_loss","sigma_loss", "sketch2shape_sdf_loss"]
        loss_dict = {name: [] for name in loss_list}

        for pc_data, sdf_data, indices, all_shape_index in tqdm(data_loader):
            pc_data = rearrange(pc_data, 'b h w c -> (b h) w c')
            if pc_data.shape[1] != self.config.num_points:
                points = sample_farthest_points(pc_data.transpose(1, 2), self.config.num_points).to(device)
            else:
                points = pc_data.transpose(2, 1).to(device)

            sdf_data = rearrange(sdf_data, 'b h w c -> (b h) w c')[sdf_index]
            all_shape_index = all_shape_index.reshape(-1)
            
            #################################### AE+NF stage ###################################

            loss = 0.0

            if self.config.train_shape_encoder or not is_training:
                train_feat = self.encoder(points)
                sketch_emb = train_feat[sketch_index]
                shape_emb = train_feat[shape_index]
            else:
                train_feat = torch.zeros([points.shape[0], self.config.CodeLength]).to(device)
                sketch_emb = self.encoder(points[sketch_index])
                # If don't train encoder for shape, then use latent code from DeepSDF decoder instead
                shape_emb = self.gt_emb[all_shape_index][sdf_index]
                train_feat[sketch_index] = sketch_emb
                train_feat[shape_index] = shape_emb

            if self.config.train_with_emb_loss is not None:
                gt_batch_vecs = self.gt_emb[all_shape_index][sdf_index]
                sketch_labels = torch.arange(0, sketch_emb.shape[0]).to(device)
                shape_labels = torch.arange(0, shape_emb.shape[0]).to(device)
                if 'L1' in self.config.train_with_emb_loss:
                    l1_reg_loss = self.loss_l1_sum(sketch_emb, gt_batch_vecs[:sketch_emb.shape[0]])
                    if self.config.train_shape_encoder:
                        l1_reg_loss += self.loss_l1_sum(shape_emb, gt_batch_vecs)
                        l1_reg_loss = l1_reg_loss/2
                    loss += l1_reg_loss * (self.config.lambda_l1_loss if hasattr(self.config, 'lambda_l1_loss') else 1.0)
                    loss_dict['L1_loss'].append(l1_reg_loss.item())
                if 'NCE' in self.config.train_with_emb_loss:
                    # L(e_f, e_g')
                    nce_reg_loss = loss_NCE(sketch_emb, sketch_labels, gt_batch_vecs, 'sum')
                    if self.config.train_shape_encoder:
                        nce_reg_loss += loss_NCE(shape_emb, shape_labels, gt_batch_vecs, 'sum')
                        nce_reg_loss = nce_reg_loss/2
                    loss += nce_reg_loss * (self.config.lambda_NCE_loss if hasattr(self.config, 'lambda_NCE_loss') else 1.0)
                    loss_dict['NCE_loss'].append(nce_reg_loss.item())
                if 'sketch_sdf' in self.config.train_with_emb_loss:
                    sketch_points = points[sketch_index].transpose(2, 1)
                    loss_sketch_sdf = self.get_sketch_SDF_loss(sketch_points, sketch_emb)
                    loss += loss_sketch_sdf
                    loss_dict["sketch_sdf_loss"].append(loss_sketch_sdf.item())
                if 'shape_sdf' in self.config.train_with_emb_loss:
                    # 3. SDF loss for shape reconstruction for finetuning encoder
                    xyz = sdf_data[:, :, 0:3].reshape(-1, 3).to(device)
                    shape_batch_vecs = torch.repeat_interleave(shape_emb, self.SamplesPerScene, dim = 0)
                    pred_sdf = self.decoder(shape_batch_vecs, xyz)
                    pred_sdf = torch.clamp(pred_sdf, - self.ClampingDistance, self.ClampingDistance)
                    sdf_gt = sdf_data[:, :, 3].reshape(-1, 1).to(device)
                    sdf_gt = torch.clamp(sdf_gt, - self.ClampingDistance, self.ClampingDistance)
                    loss_shape_sdf = self.loss_l1(pred_sdf, sdf_gt) # / sdf_gt.shape[0]
                    if self.config.train_shape_encoder:
                        loss += loss_shape_sdf * self.config.lambda_shape_sdf_loss
                    loss_dict["shape_sdf_loss"].append(loss_shape_sdf.item())
                if 'shape_sdf_sketch' in self.config.train_with_emb_loss:
                    B = sketch_emb.shape[0]
                    # 3. SDF loss for shape reconstruction for finetuning encoder
                    xyz = sdf_data[:B, :, 0:3].reshape(-1, 3).to(device)
                    sketch_batch_vecs = torch.repeat_interleave(sketch_emb, self.SamplesPerScene, dim = 0)
                    pred_sdf = self.decoder(sketch_batch_vecs, xyz)
                    pred_sdf = torch.clamp(pred_sdf, - self.ClampingDistance, self.ClampingDistance)
                    sdf_gt = sdf_data[:B, :, 3].reshape(-1, 1).to(device)
                    sdf_gt = torch.clamp(sdf_gt, - self.ClampingDistance, self.ClampingDistance)
                    loss_shape_sdf = self.loss_l1(pred_sdf, sdf_gt) # / sdf_gt.shape[0]
                    loss += loss_shape_sdf
                    loss_dict["sketch2shape_sdf_loss"].append(loss_shape_sdf.item())
            
            if is_training and loss > 0:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        loss_mean = {name: np.mean(np.asarray(loss_dict[name])) for name in loss_dict.keys() if len(loss_dict[name])>0}
        
        print("[{}] Epoch {} ".format('train' if is_training else 'test', epoch) + ' | '.join(['{}: {:.4f}'.format(name, loss_mean[name]) for name in loss_mean.keys()])) 
        return loss_mean

    def eval_one_epoch_Flow(self, epoch, data_loader, is_training=True):
        # conditional NF
        if is_training:
            self.sigma_layer.train()
            self.latent_flow_network.train()
            # train encoder with shape SDF loss
            if hasattr(self.config, "freeze_encoder") and self.config.freeze_encoder:
                self.encoder.eval()
                for param in self.encoder.module.parameters():
                    param.requires_grad = False
            else:
                self.encoder.train()
            sketch_index = self.sketch_index
            shape_index = self.shape_index
            sdf_index = self.sdf_index
        else:
            self.sigma_layer.eval()
            self.latent_flow_network.eval()
            self.encoder.eval()
            sketch_index = self.test_sketch_index
            shape_index = self.test_shape_index
            sdf_index = self.test_sdf_index

        loss_list = ["L1_loss", "NCE_loss", "Triplet_loss", "Contrastive_loss", "prob_loss","sketch_sdf_loss","shape_sdf_loss","latent_loss","sample_sketch_sdf_loss","sample_emb_div", "sample_emb_rec"]
        loss_dict = {name: [] for name in loss_list}

        for pc_data, sdf_data, indices, all_shape_index in tqdm(data_loader):
            pc_data = rearrange(pc_data, 'b h w c -> (b h) w c')
            if pc_data.shape[1] != self.config.num_points:
                points = sample_farthest_points(pc_data.transpose(1, 2), self.config.num_points).to(device)
            else:
                points = pc_data.transpose(2, 1).to(device)

            sdf_data = rearrange(sdf_data, 'b h w c -> (b h) w c')[sdf_index]
            all_shape_index = all_shape_index.reshape(-1)
            # hull_point = hull_point.to(device)

            #################################### AE+NF stage ###################################

            loss = 0.0

            if self.config.train_shape_encoder or not is_training:
                train_feat = self.encoder(points)
                sketch_emb = train_feat[sketch_index]
                shape_emb = train_feat[shape_index]
            else:
                train_feat = torch.zeros([points.shape[0], self.config.CodeLength]).to(device)
                sketch_emb = self.encoder(points[sketch_index])
                # If don't train encoder for shape, then use latent code from DeepSDF decoder instead
                shape_emb = self.gt_emb[all_shape_index][sdf_index]
                train_feat[sketch_index] = sketch_emb
                train_feat[shape_index] = shape_emb

            if self.config.train_with_emb_loss is not None:
                gt_batch_vecs = self.gt_emb[all_shape_index][sdf_index]
                sketch_labels = torch.arange(0, sketch_emb.shape[0]).to(device)
                shape_labels = torch.arange(0, shape_emb.shape[0]).to(device)
                if 'L1' in self.config.train_with_emb_loss:
                    # L1(e_f, e_g')
                    l1_reg_loss = self.loss_l1(sketch_emb, gt_batch_vecs[:sketch_emb.shape[0]])
                    if self.config.train_shape_encoder:
                    # L1(e_f, e_f')
                        l1_reg_loss += self.loss_l1(shape_emb, gt_batch_vecs)
                        l1_reg_loss = l1_reg_loss/2
                    loss += l1_reg_loss
                    loss_dict['L1_loss'].append(l1_reg_loss.item())
                if 'NCE' in self.config.train_with_emb_loss:
                    # L(e_f, e_g')
                    nce_reg_loss = loss_NCE(sketch_emb, sketch_labels, gt_batch_vecs)
                    if self.config.train_shape_encoder:
                        nce_reg_loss += loss_NCE(shape_emb, shape_labels, gt_batch_vecs)
                        nce_reg_loss = nce_reg_loss/2
                    loss += nce_reg_loss
                    loss_dict['NCE_loss'].append(nce_reg_loss.item())
                if 'shape_sdf' in self.config.train_with_emb_loss:
                    # 3. SDF loss for shape reconstruction for finetuning encoder
                    xyz = sdf_data[:, :, 0:3].reshape(-1, 3).to(device)
                    shape_batch_vecs = torch.repeat_interleave(shape_emb, self.SamplesPerScene, dim = 0)
                    pred_sdf = self.decoder(shape_batch_vecs, xyz)
                    pred_sdf = torch.clamp(pred_sdf, - self.ClampingDistance, self.ClampingDistance)
                    sdf_gt = sdf_data[:, :, 3].reshape(-1, 1).to(device)
                    sdf_gt = torch.clamp(sdf_gt, - self.ClampingDistance, self.ClampingDistance)
                    loss_shape_sdf = self.loss_l1(pred_sdf, sdf_gt)# / sdf_gt.shape[0]
                    if self.config.train_shape_encoder:
                        loss += loss_shape_sdf * self.config.lambda_shape_sdf_loss
                    loss_dict["shape_sdf_loss"].append(loss_shape_sdf.item())

            if self.config.train_with_nf_loss:
                # Feed feat vectors to normalzing flow and get latent code and loss
                # TODO: why choose 0.1?
                # train_embs = shape_emb + 0.1 * torch.randn(shape_emb.size(0), self.config.CodeLength).to(device)
                u, log_jacob = self.latent_flow_network(shape_emb[:sketch_emb.shape[0]], sketch_emb)
                log_probs = (-0.5 * u.pow(2) - 0.5 * math.log(2 * math.pi + self.EPS)).sum(-1, keepdim=True)
                loss_log_prob = - (log_probs + log_jacob).sum(-1, keepdim=True).mean() 
                if is_training:
                    self.flow_optimizer.zero_grad()
                    loss_log_prob.backward(retain_graph=True)
                    self.flow_optimizer.step()
                loss_dict["prob_loss"].append(loss_log_prob.item())

            if is_training and loss > 0:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            #################################### Sampling stage ###################################
            # 1. inverse flow: latent code -> feat, sampled from sketch latent code's neighborhood(decided by std sigma) N(sketch_emb, sigma)
            new_train_feat = self.encoder(points)
            new_shape_emb = new_train_feat[shape_index]
            new_sketch_emb = new_train_feat[sketch_index]
            B = new_sketch_emb.shape[0]
            if not self.config.train_shape_encoder:
                # use GT latent code of decoder instead
                new_train_feat[shape_index] = self.gt_emb[all_shape_index][sdf_index]

            # log_var = self.sigma_layer(new_sketch_emb)
            new_u, log_jacob = self.latent_flow_network(new_shape_emb[:new_sketch_emb.shape[0]], new_sketch_emb)

            loss = 0.0
            # 2. sampled feat -> SDF
            noise = torch.Tensor(self.config.num_samples * B, self.config.CodeLength).normal_().to(device) 
            sampled_shape_embs = self.latent_flow_network.sample(noise=noise, cond_inputs=new_sketch_emb.repeat(self.config.num_samples,1))
            # sample N (self.config.num_samples) samples for each sketch cond
            if hasattr(self.config, "train_with_sketch_sdf_loss") and self.config.train_with_sketch_sdf_loss:
                ##################################### Losses ###########################################
                # 1.SDF Loss for sampled shapes
                # a.sample points from sketch. then normalize sketch_points to align with shape SDF points scale
                sketch_points = points[sketch_index].transpose(2, 1)
                loss_sketch_sdf = self.get_sketch_SDF_loss(sketch_points.repeat(self.config.num_samples, 1, 1), sampled_shape_embs)
                loss += loss_sketch_sdf * (self.config.lambda_sketch_sdf_loss if hasattr(self.config, 'lambda_sketch_sdf_loss') else 1.0)
                loss_dict["sample_sketch_sdf_loss"].append(loss_sketch_sdf.item())

            if is_training and loss > 0:
                # Optimize NF by sketch sdf loss
                self.flow_optimizer.zero_grad()
                if hasattr(self.config, 'optimize_encoder') and self.config.optimize_encoder:
                    self.optimizer.zero_grad()
                loss.backward()
                if not hasattr(self.config, 'not_optimize_NF'):
                    self.flow_optimizer.step()
                if hasattr(self.config, 'optimize_encoder') and self.config.optimize_encoder:
                    self.optimizer.step()

        loss_mean = {name: np.mean(np.asarray(loss_dict[name])) for name in loss_dict.keys() if len(loss_dict[name])>0}
        
        print("[{}] Epoch {} ".format('train' if is_training else 'test', epoch) + ' | '.join(['{}: {:.4f}'.format(name, loss_mean[name]) for name in loss_mean.keys()])) 
        return loss_mean

    def get_sketch_SDF_loss(self, sketch_points, sketch_emb):
        # b.feed points to decoder 
        point_num = sketch_points.shape[1]
        batch_vecs = torch.repeat_interleave(sketch_emb, point_num, dim=0)
        sketch_sdf_values = self.decoder(batch_vecs, sketch_points.reshape(-1, 3))
        # c.compute SDF L1 loss at sketch points
        loss_sketch_sdf = self.loss_l1(sketch_sdf_values, torch.zeros_like(sketch_sdf_values)) 
        return loss_sketch_sdf

    def evaluation(self, epoch, selected, samples,  split='test', num_samples = 2, vis=False, save=False, dataset='original'):
        import pytorch3d.loss
        from utils.ply_utils import sample_ply, compute_SDF_loss

        testing_folder = os.path.join(self.exp_dir, f'test_epoch{epoch}_{dataset}')
        if not os.path.exists(testing_folder):
            os.mkdir(testing_folder)
        
        ply_paths = [os.path.join(testing_folder, f'{split}_{sketch_index}_sample_{index}.ply') for sketch_index in selected for index in range(num_samples)]
        meshes, gen_pcs_all = sample_ply(ply_paths)

        cd_list = []
        div_cd_list = []
        sketch_SDF_list = []
        # hull_SDF_list = []
        sample_num = num_samples - 2
        F_score_list = []

        from data.SDF_datasets import normalize_to_box
        for id, index in enumerate(selected):
            # inference for single sketch: [sketch, GT, shape_emb, sketch_emb, sampled]
            data = samples[index]
            pc_data = data[0] # 
            points = torch.tensor(pc_data[:2])
            gen_pcs = gen_pcs_all[id * num_samples: (id + 1) * num_samples]
            gen_pcs = normalize_to_box(gen_pcs)[0]

            gt_points = points[1:2]
            gt_points = normalize_to_box(gt_points)[0]

            cd_dist = pytorch3d.loss.chamfer_distance(gen_pcs, gt_points, batch_reduction=None)[0]
            cd_list.append(cd_dist)

            pred_pc_o3d = o3d.geometry.PointCloud()
            pred_pc_o3d.points = o3d.utility.Vector3dVector(gen_pcs.cpu().numpy()[0])
            pred_pc_o3d.paint_uniform_color([1, 0, 0])  # 红色
            gt_pc_o3d = o3d.geometry.PointCloud()
            gt_pc_o3d.points = o3d.utility.Vector3dVector(gt_points.cpu().numpy()[0])
            # gt_pc_o3d.paint_uniform_color([0, 1, 0])  # 绿色

            # o3d.visualization.draw_geometries([pred_pc_o3d, gt_pc_o3d])

            fscore, precision, recall = calculate_fscore(gt_pc_o3d, pred_pc_o3d, th=2*0.02)
            print('Index: {}, F-score: {}, Precision: {}, Recall: {}'.format(id, fscore, precision, recall))
            F_score_list.append(fscore)

            # # diversity of sampled shapes
            # target = torch.repeat_interleave(gen_pcs[2:], sample_num, dim = 0)
            # div_cd_dist = pytorch3d.loss.chamfer_distance(gen_pcs[2:].repeat(sample_num, 1, 1), target, batch_reduction=None)[0]
            # div_cd_list.append(div_cd_dist.sum()/(div_cd_dist.shape[0] - sample_num))
            # # SDF loss towards sketch and hull
            # # index_list = [*range(id * num_samples+2, (id + 1) * num_samples)]
            # index_list = [*range(id * num_samples+1, (id + 1) * num_samples)]

            # sketch_SDF = compute_SDF_loss(points[0], meshes, index_list)
            # sketch_SDF_list.append(sketch_SDF)
            # # hull_SDF_list.append(hull_SDF)
        # cd_list = torch.cat(cd_list).reshape(-1, num_samples)
        # if save:
        #     np.save(os.path.join(testing_folder, 'cd.npy'), np.array(cd_list.cpu().data))
        #     print(f'Save shape embed array for {split}')

        #     np.save(os.path.join(testing_folder, 'sketch_SDF.npy'), np.array(sketch_SDF_list))
        #     print(f'Save shape embed array for {split}')

        # print({f"{split}_sketch_CD":cd_list[:, 1].mean() * 100,f"{split}_shape_CD":cd_list[:, 0].mean() * 100, f"{split}_samples_CD":cd_list[:, 2:].mean() * 100, 
        #             f"{split}_samples_div":torch.tensor(div_cd_list).mean() * 100, 
        #             f"{split}_samples_sketch_SDF_mean":torch.tensor(sketch_SDF_list).mean(), 
        #             f"{split}_samples_sketch_SDF_std":torch.tensor(sketch_SDF_list).std(),          
        #             "epoch": epoch})
        # print(cd_list[:, 0])
        print({f"{split}_shape_CD":torch.cat(cd_list).mean().item() * 1000, 
                    "epoch": epoch,
                    f"{split}_F_score": np.mean(F_score_list) * 100})

    def inference(self, epoch, samples, selected, split, num_samples = 2, overwrite=False, eval=False, to_mesh=True, save_embed=False, dataset='original'):
        from utils.sdf_utils import create_mesh
        resume_ckpt = os.path.join(self.exp_dir, f'model_epoch_{epoch}.pth')
        if os.path.exists(resume_ckpt):
            self.load_model(resume_ckpt, load_optimizer=False)
        else:
            epoch = 0

        testing_folder = os.path.join(self.exp_dir, f'test_epoch{epoch}_{dataset}')

        if not os.path.exists(testing_folder):
            os.mkdir(testing_folder)

        self.sigma_layer.eval()
        self.latent_flow_network.eval()
        self.encoder.eval()
        
        torch.manual_seed(0)
        all_embeds = []
        with torch.no_grad():
            for index in selected:
                ply_paths = [os.path.join(testing_folder, f'{split}_{index}_sample_{s_index}.ply') for s_index in range(num_samples)]
                exist = 0 
                for item in ply_paths:
                    if os.path.exists(item):
                        exist += 1
                if exist == num_samples and not overwrite:
                    continue
                # inference for single sketch: [sketch, GT, shape_emb, sketch_emb, sampled]
                pc_data = samples[index][0]
                points = torch.tensor(pc_data[:2]).transpose(2, 1).to(device)
                embs = self.encoder(points)
                sketch_emb, shape_emb = embs[0:1], embs[1:2]
                # dist_array.append(torch.dist(sketch_emb, shape_emb, p=2).cpu())

                if hasattr(self.config, 'conditional_NF') and self.config.conditional_NF:
                    noise = torch.Tensor(num_samples - 2, self.config.CodeLength).normal_().to(device) 
                    sampled_shape_embs = self.latent_flow_network.sample(noise=noise, cond_inputs=sketch_emb.repeat(num_samples - 2, 1))
                    sketch_emb = self.latent_flow_network.sample(noise=torch.zeros(1, self.config.CodeLength).to(device), cond_inputs=sketch_emb)
                else:
                    # latent, log_jacob = self.latent_flow_network(embs, None)
                    # log_var = self.sigma_layer(sketch_emb) # sketch_emb
                    # std = torch.exp(0.5 * log_var)
                    # # std_array.append(torch.norm(std).cpu())

                    # std_repeat = std.repeat(num_samples - 2, 1) 
                    # sketch_latent = latent[0:1]
                    # sampled_shape_latent = sketch_latent + torch.randn_like(std_repeat).to(device) * std_repeat
                    # # feed latent to NF and get feature emb
                    # sampled_shape_embs = self.latent_flow_network.sample(noise=sampled_shape_latent, cond_inputs=None)
                    pass

                # decode from shape GT_emb and sketch_emb
                # sampled_all_embs = torch.cat([shape_emb, sketch_emb])
                sampled_all_embs = torch.cat([sketch_emb])
                all_embeds.append(sampled_all_embs)
                if to_mesh:
                    for id, sampled_shape_emb in enumerate(sampled_all_embs):
                        # feed feature emb to decoder to obtain final shape SDF 
                        mesh_filename = os.path.join(testing_folder, f'{split}_{index}_sample_{id}')
                        success = create_mesh(
                            self.decoder, sampled_shape_emb, mesh_filename, N=256, max_batch=int(2 ** 18)
                            # self.decoder, sampled_shape_emb, mesh_filename, N=64, max_batch=int(2 ** 18)
                        )
        if eval:
            self.evaluation(epoch=epoch,  selected=selected, samples=samples,  split=split, num_samples=num_samples, vis=False)

        if save_embed:
            np.save(os.path.join(testing_folder, 'generation_embed.npy'), np.array(torch.cat(all_embeds, 0).cpu().data))
            print(f'Save shape embed array for {split}')

def inference():
    print("Inference...")
    # if not hasattr(config, 'conditional_NF'):
    #     trainer.inference_shape(epoch=args.resume_epoch, num_samples=30)
    selected = [4] # np.random.choice(len(trainer.test_samples), args.num_samples, replace=False)
    trainer.inference(epoch=args.resume_epoch, samples=trainer.test_samples, selected=selected, split='test', num_samples=args.num_gen, overwrite=True)

def evaluation():
    print("Evaluation...")
    if args.debug:
        # selected = [134, 196, 34, 163, 187]# np.random.choice(len(trainer.train_samples), args.num_samples, replace=False)
        selected = [0, 1]
    else:
        selected = [*range(len(trainer.test_samples))]
    trainer.inference(epoch=args.resume_epoch, samples=trainer.test_samples, selected=selected, split='test', num_samples=args.num_gen, overwrite=args.overwrite, eval=True)


if __name__ == '__main__':
       ## additional args for parsing
    import argparse
    optional_args = [("mode", str, "eval"),
                    # ("run_id", int, 0), 
                    ("resume_path", str, 'configs/stage2_GenNF.py'), 
                    ("batch_size", int, 6),
                    ("sample_extra", int, 2),
                    ("saving_intervals", int, 20),
                    ("epoch", int, 200),
                    ("resume_epoch", int, 5), 
                    ("num_samples", int, 5),
                    ("num_gen", int, 1),
                    ("margin", float, 0.3),
                    ('lambda_latent_loss', float, 1.0), 
                    ('lambda_shape_sdf_loss', float, 1.),
                    ('sigma_min', float, 0.),
                    ('encoder_epoch', int, 0)
                    ]
    parser = argparse.ArgumentParser()
    for optional_arg, arg_type, default in optional_args:
        parser.add_argument(f"--{optional_arg}", help=f"{optional_arg}", type=arg_type, default=default)
    parser.add_argument('--resume_training', default=False, action='store_true', help='whether to resume')
    parser.add_argument('--use_testing', default=True, action='store_true', help='whether to test on test set')
    parser.add_argument('--debug', default=False, action='store_true', help='whether to resume')
    parser.add_argument('--overwrite', default=False, action='store_true', help='whether to resume')
    parser.add_argument('--train_shape_encoder',choices=('True','False'), default='False')
    parser.add_argument('--unseen', default=False, action='store_true', help='whether to resume')
    parser.add_argument('--seen', default=False, action='store_true', help='whether to resume')
    parser.add_argument('--remove_per_sketches', default=None, type=float, help='percentage of sketches to remove')

    args = parser.parse_args()

    np.random.seed(10)
    torch.manual_seed(10)

    ## import config here
    spec = importlib.util.spec_from_file_location('*', args.resume_path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)

    config.margin = args.margin
    config.lambda_latent_loss = args.lambda_latent_loss
    config.lambda_shape_sdf_loss = args.lambda_shape_sdf_loss
    if not hasattr(config, 'sigma_min'):
        config.sigma_min = args.sigma_min
    config.encoder_epoch = args.encoder_epoch
    if not hasattr(config, 'load_AE_model'):
        config.load_AE_model = False
    if not hasattr(config, 'train_shape_encoder') :
        config.train_shape_encoder = eval(args.train_shape_encoder)

    if not hasattr(config, 'num_points'):
        config.num_points = 4096

    exp_name = os.path.basename(args.resume_path).split('.')[0]

    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        args.batch_size = torch.cuda.device_count() * args.batch_size

    trainer = Trainer(exp_name, config, debug=args.debug, batch_size=args.batch_size,  sample_extra=args.sample_extra, remove_per_sketches=args.remove_per_sketches)
    mode = 'eval'
    if mode == 'train':
        trainer.train_network(epochs=args.epoch, saving_intervals=args.saving_intervals, resume=args.resume_training, use_testing=args.use_testing)
        evaluation()
    elif mode == 'eval':
        model_path = '/mnt/d/sdfusion/luo_code/3Dsketch2shape/3DSketch2Shape_data/models/stage1_AE/model_epoch_100_sketch_fine_tune.pth'
        # model_path = '/mnt/d/sdfusion/luo_code_refactor/save_checkpoint/pre_train_all_chair/encoder_latest_pretrain.pth'
        trainer.load_model(model_path, load_optimizer=False)
        selected = [*range(len(trainer.test_samples))]
        trainer.inference(epoch=args.resume_epoch, samples=trainer.test_samples, selected=selected, split='test', num_samples=args.num_gen, overwrite=args.overwrite, eval=True)
