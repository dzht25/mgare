import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import GraphAttentionLayer
import pdb

import math
import torchvision.transforms as transforms
import torchvision.transforms.functional as ttf

import PIL
from PIL import ImageOps
from typing import Any, List, Optional, Union
import os
import timm
import timm.data
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.swin_transformer import SwinTransformer
from torchvision.transforms.functional import resize, rotate
import numpy as np

import random

# from ..tinyswin.layers import SwinTransformer

class SwinEncoder(nn.Module):
    r"""
    Donut encoder based on SwinTransformer
    Set the initial weights and configuration with a pretrained SwinTransformer and then
    modify the detailed configurations as a Donut Encoder

    Args:
        input_size: Input image size (width, height)
        align_long_axis: Whether to rotate image if height is greater than width
        window_size: Window size(=patch size) of SwinTransformer
        encoder_layer: Number of layers of SwinTransformer encoder
        name_or_path: Name of a pretrained model name either registered in huggingface.co. or saved in local.
                      otherwise, `swin_base_patch4_window12_384` will be set (using `timm`).
    """

    def __init__(self,):
        super().__init__()
        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
            ]
        )

        self.model = timm.create_model(
            # "swin_tiny_patch4_window7_224",
            # pretrained_cfg_overlay={"file": "/home/jhon/model_repository/swin_tiny/pytorch_model.bin"},

            "swin_tiny_patch4_window7_224.ms_in1k",
            pretrained_cfg_overlay={"file": "/home/jhon/model_repository/swin_tiny_patch4_window7_224/pytorch_model.bin"},

            num_classes=0

            # pretrained=True,
            # cache_dir="",
            # features_only=True
            )
        self.ffn = nn.Sequential(
            nn.Linear(768, 192),
            nn.ReLU(),
            nn.Dropout(0.1),
            # nn.Linear(384, 192),
            # nn.ReLU(),
            # nn.Dropout(0.1),
        )
        
        self._init()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, num_channels, height, width)
        """
        # x = self.model.patch_embed(x)
        # x = self.model.pos_drop(x)
        # x = self.model.layers(x)
        # return x
        x = self.transfroms(x)#.unsqueeze(0)
        x = self.model(x) #需要num_classes=0
        x = self.ffn(x)
        x = x.squeeze()
        # x = self.model.forward_features(x)
        # x = self.model.forward_head(x, pre_logits=True)
        return x
    
    def _init(self):
        data_config = timm.data.resolve_model_data_config(self.model)
        transforms = timm.data.create_transform(**data_config)
        self.transfroms = transforms


class MGAT(nn.Module):
    #nfeat=768, 1feat=32, ifeat=192, batch_size= 2, graph_size=256, nhid=768, dropout=0.6, alpha=0.2, nheads=8
    def __init__(self, nfeat, lfeat, ifeat, batch_size, graph_size, nhid, dropout, alpha, nheads):
        """Dense version of GAT."""
        super(MGAT, self).__init__()
        self.dropout = dropout
        self.graph_size = graph_size
        self.nfeat = nfeat
        self.batch_size = batch_size

        self.attentions1 = [GraphAttentionLayer(nfeat, lfeat, ifeat, nhid, batch_size, dropout=dropout, alpha=alpha, concat=True, residual=True) for _ in range(nheads)]
        self.attentions2 = [GraphAttentionLayer(nhid, nhid // 4, nhid // 4, nhid, batch_size, dropout=dropout, alpha=alpha, concat=True, residual=True) for _ in range(nheads)]
        for i, attention in enumerate(self.attentions1):
            self.add_module('attention1_{}'.format(i), attention)
        for i, attention in enumerate(self.attentions2):
            self.add_module('attention2_{}'.format(i), attention)

        self.img_feature = nn.Sequential( #input:32,32
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),  # 输出: 64x112x112
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),      # 输出: 64x56x56
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),  # 128x56x56
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),                             # 128x28x28
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1), # 256x28x28
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),                             # 256x14x14
            
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1), # 512x14x14
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),                             # 512x7x7
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 192)
        )
        # self.img_feature = SwinEncoder()
    
    def find_bbox(self, lst, start_element):
        for i in range(len(lst)):
            try:
                if lst[i][0] == start_element:
                    return lst[i][1:]
            except:
                print("AAAAAA")
                return [0]*4 
        return [0]*4 
    
    def norm_ang(self, y, x):
        atan = math.atan2(y, x) #计算0-360之间的角度
        ang = math.degrees(atan)
        ang = ang + 360 if ang < 0 else ang
        return ang / 360
    
    def create_layout_feature(self, box_i, box_j, i_id, j_id, region_ids):
        d_x, d_y = box_i[2]-box_i[0], box_i[3]-box_i[1]
        # dt = d_x / (d_y + 1.0e-12)
        ang = self.norm_ang(d_y, d_x)
        cent = (box_i[0]+box_i[2])/2, (box_i[1]+box_i[3])/2

        d_x1, d_y1 = box_j[2]-box_j[0], box_j[3]-box_j[1]
        # dt = d_x / (d_y + 1.0e-12)
        ang1 = self.norm_ang(d_y1, d_x1)
        cent1 = (box_j[0]+box_j[2])/2, (box_j[1]+box_j[3])/2

        #计算bbox中心到region的连线的长度，角度
        dist = math.sqrt((cent1[0]-cent[0]) ** 2 + (cent1[1]-cent[1]) ** 2)
        ang_d = self.norm_ang((cent1[1]-cent[1]), (cent1[0]-cent[0]))

        #计算原框与目标框的所在外框，积角度距离
        sreg = self.find_bbox(region_ids, i_id)
        sreg_cent = (sreg[0]+sreg[2])/2, (sreg[1]+sreg[3])/2
        sreg_dy, sreg_dx = (sreg_cent[1]-cent[1]), (sreg_cent[0]-cent[0])
        sregang = self.norm_ang(sreg_dy, sreg_dx)
        ds = math.sqrt((sreg_cent[0]-cent[0]) ** 2 + (sreg_cent[1]-cent[1]) ** 2)

        dreg = self.find_bbox(region_ids, j_id)
        dreg_cent = (dreg[0]+dreg[2])/2, (dreg[1]+dreg[3])/2
        dreg_dy, dreg_dx = (dreg_cent[1]-cent1[1]), (dreg_cent[0]-cent1[0])
        dregang = self.norm_ang(dreg_dy, dreg_dx)
        dd = math.sqrt((dreg_cent[0]-cent1[0]) ** 2 + (dreg_cent[1]-cent1[1]) ** 2)


        #确定布局信息
        layoutinfo = [box_i[0]/1000,box_i[1]/1000,box_i[2]/1000,box_i[3]/1000,d_x/1000, d_y/1000, ang,
                    sreg[0]/1000,sreg[0]/1000,sreg[0]/1000,sreg[0]/1000,sreg_dx/1000, sreg_dy/1000, sregang,ds/(1000*math.sqrt(2)),
                    box_j[0]/1000,box_j[1]/1000,box_j[2]/1000,box_j[3]/1000,d_x1/1000, d_y1/1000, ang1,
                    dreg[0]/1000,dreg[0]/1000,dreg[0]/1000,dreg[0]/1000,dreg_dx/1000, dreg_dy/1000, dregang,dd/(1000*math.sqrt(2)),
                    dist/(1000*math.sqrt(2)), ang_d]
        # abs_layoutinfo = [box_i[0]/1000,box_i[1]/1000,box_i[2]/1000,box_i[3]/1000,d_x/1000, d_y/1000, ang,
        #             sreg[0]/1000,sreg[0]/1000,sreg[0]/1000,sreg[0]/1000,sreg_dx/1000, sreg_dy/1000, sregang,ds/(1000*math.sqrt(2)),
        #             box_j[0]/1000,box_j[1]/1000,box_j[2]/1000,box_j[3]/1000,d_x1/1000, d_y1/1000, ang1,
        #             dreg[0]/1000,dreg[0]/1000,dreg[0]/1000,dreg[0]/1000,dreg_dx/1000, dreg_dy/1000, dregang,dd/(1000*math.sqrt(2))]
        # rel_layoutinfo = [dist/(1000*math.sqrt(2)), ang_d]
        # layoutinfo = [box_i[0]/1000,box_i[1]/1000,box_i[2]/1000,box_i[3]/1000,
        #             sreg[0]/1000,sreg[0]/1000,sreg[0]/1000,sreg[0]/1000,
        #             box_j[0]/1000,box_j[1]/1000,box_j[2]/1000,box_j[3]/1000,
        #             dreg[0]/1000,dreg[0]/1000,dreg[0]/1000,dreg[0]/1000,
        #             dist/(1000*math.sqrt(2)), ang_d]
        return layoutinfo

    def create_vis_feature(self, img, box_i, box_j):
        x0, y0, x1, y1 = box_i
        x2, y2, x3, y3 = box_j
        # newbox = [int(min(x0,x1,x2,x3)*224/1000), int(min(y0,y1,y2,y3)*224/1000), int(max(x0,x1,x2,x3)*224/1000), int(max(y0,y1,y2,y3)*224/1000)]

        newbox = [int(min(x0,x1,x2,x3)), int(min(y0,y1,y2,y3)), int(max(x0,x1,x2,x3)), int(max(y0,y1,y2,y3))]

        img1 = img.clone().to(torch.uint8)
        newimg = ttf.to_pil_image(img1)
        newimg = ttf.crop(img=newimg, top=newbox[1], left=newbox[0], height=newbox[3]-newbox[1], width=newbox[2]-newbox[0])
        # newimg = ttf.resize(newimg, [32,32])
        newimg = ttf.resize(newimg, [224,224])
        img_new = ttf.to_tensor(newimg).to(img.device).unsqueeze(0)
        vis_feat = self.img_feature(img_new)
        vis_feat = vis_feat.squeeze()
        return vis_feat
    
    def create_rel_img(self, img, box_i, box_j):
        x0, y0, x1, y1 = box_i
        x2, y2, x3, y3 = box_j
        # newbox = [int(min(x0,x1,x2,x3)*224/1000), int(min(y0,y1,y2,y3)*224/1000), int(max(x0,x1,x2,x3)*224/1000), int(max(y0,y1,y2,y3)*224/1000)]

        newbox = [int(min(x0,x1,x2,x3)), int(min(y0,y1,y2,y3)), int(max(x0,x1,x2,x3)), int(max(y0,y1,y2,y3))]

        img1 = img.clone().to(torch.uint8)
        newimg = ttf.to_pil_image(img1)
        newimg = ttf.crop(img=newimg, top=newbox[1], left=newbox[0], height=newbox[3]-newbox[1], width=newbox[2]-newbox[0])
        # newimg = ttf.resize(newimg, [32,32])
        newimg = ttf.resize(newimg, [224,224])
        img_new = ttf.to_tensor(newimg).to(img.device)#.unsqueeze(0)
        # vis_feat = self.img_feature(img_new)
        # vis_feat = vis_feat.squeeze()
        return img_new

    def create_graph(self, batch_sequence_output, batch_region_ids, batch_entities, batch_img):
        graph_size = self.graph_size
        device = batch_sequence_output.device
        batch_node = []
        batch_edge = []
        batch_adj = []
        batch_imgfeat = []
        batch_cimgs = []
        batch_ijs = []
        for entities, embeddings, region_ids, img in zip(batch_entities, batch_sequence_output, batch_region_ids, batch_img):
            #######################################################################
            edge_features_matrix = torch.zeros(graph_size,graph_size,32, device=device)
            img_feat_matrix = torch.zeros(graph_size,graph_size,192, device=device)  #cnn特征
            #######################################################################
            
            entity_spans = list(zip(entities['start'], entities['end'], entities['bbox'], entities['region_id'], entities['label']))
            node_features = []
            node_metadata = []
            for start, end, bbox, id, label in entity_spans:
                # average = sum(embeddings[start:end])/len(embeddings[start:end])
                # node_features.append(average)
                node_features.append(embeddings[start])
                node_metadata.append((bbox, id, label))
            num_nodes = len(node_features)
            for i in range(num_nodes, graph_size):
                node_features.append(torch.zeros(768, device=device))

            # # adj = torch.ones(graph_size, graph_size, device=device)  # 全连接
            # adj_neig = self.getAdj_neig(entities['bbox'], graph_size, device=device)  #邻域连接
            # #头尾相连
            # adj = torch.zeros(graph_size, graph_size, device=device)
            # questions_index = []
            # answers_index = []
            # for index, ent in enumerate(node_metadata):
            #     if(ent[2] == 1):
            #         questions_index.append(index)
            #     else:
            #         answers_index.append(index)
            # for i in questions_index:
            #     for j in answers_index:
            #         # if adj_neig[i][j]==1:
            #         adj[i][j] = torch.tensor(1, device=device, dtype=torch.float32)
            #         adj[j][i] = torch.tensor(1, device=device, dtype=torch.float32)

            adj1 = self.build_graph(node_metadata, graph_size, device=device)

            ijs = []


            #构建布局关系矩阵
            for i, node_i in enumerate(node_metadata):
                for j in range(i+1, num_nodes):
                    if adj1[i][j]==1:
                        node_j = node_metadata[j]
                        ############################################################################33
                        layout_info = self.create_layout_feature(node_i[0],node_j[0],node_i[1],node_j[1],region_ids)

                        if (adj1[i][j]==1): # and random.random()<0.4): #or (adj1[i][j]!=1 and random.random()<0.005): #以0.6的概率dropout
                            # img_info = self.create_vis_feature(img, node_i[0],node_j[0])
                            # img_feat_matrix[i][j] = img_feat_matrix[j,i] = img_info
                            cimg = self.create_rel_img(img, node_i[0],node_j[0])
                            ijs.append([i,j])
                            batch_cimgs.append(cimg)
                        ##################################################################################
                        edge_features_matrix[i][j] = torch.tensor(layout_info, device=device, dtype=torch.float16)
                        edge_features_matrix[j][i] = torch.tensor(layout_info, device=device, dtype=torch.float16)

            batch_ijs.append(ijs)


            
            #构建图块矩阵
            node_features = torch.stack(node_features)
            batch_node.append(node_features)
            batch_adj.append(adj1)
            batch_edge.append(edge_features_matrix)
            batch_imgfeat.append(img_feat_matrix)

        if len(batch_cimgs)>0:
            bat = len(batch_ijs)
            cimgs = torch.stack(batch_cimgs)
            cimgs = self.img_feature(cimgs)
            c=0
            for b in range(bat):
                if len(batch_ijs[b])>0:    # [[[1,2],[3,4]],[[1,2],[3,4]]]
                    for d in batch_ijs[b]:
                        batch_imgfeat[b][d[0]][d[1]] = batch_imgfeat[b][d[1]][d[0]] = cimgs[c]
                        c+=1

        batch_node = torch.stack(batch_node)
        batch_adj = torch.stack(batch_adj)
        batch_edge = torch.stack(batch_edge)
        batch_imgfeat = torch.stack(batch_imgfeat)
        return batch_node, batch_adj, batch_edge, batch_imgfeat
    
    def build_graph(self, node_metadata, graph_size, device):
        adj = torch.zeros(graph_size, graph_size, device=device)
        questions_index = []
        answers_index = []
        header_index =[]
        for index, ent in enumerate(node_metadata):
            if(ent[2] == 1):
                questions_index.append(index)
            elif ent[2] == 2:
                answers_index.append(index)
            else:
                header_index.append(index)
        for ind in questions_index:
            nbox = self.getneig(ind, node_metadata, questions_index)
            for i in answers_index:
                if self.rel_IoU(nbox, node_metadata[i][0]) > 0:
                    adj[ind][i]=1
                    adj[i][ind]=1
        return adj




    def getneig(self, ind, node_metadata, questions_index):  #获取node水平关系邻域  #(bbox, id, label)
        dl = dt = dr = dd = 1000
        ind_l = ind_t = ind_r = ind_d = -1
        for qi in questions_index:
            if self.rel_IoU(node_metadata[ind][0], node_metadata[qi][0]) > 0:
                continue

            # 如果不相交，看是否在左右：在左右表示上下坐标有重合
            loc, dist = self.location(node_metadata[ind][0], node_metadata[qi][0])
            if loc == "left": 
                if dist < dl:
                    dl = dist
                    ind_l = node_metadata[qi][0][2]
            elif loc == "right":
                if dist < dr:
                    dr = dist
                    ind_r = node_metadata[qi][0][0]
            elif loc == "up":
                if dist < dt:
                    dt = dist
                    ind_t = node_metadata[qi][0][3]
            elif loc == "down":
                if dist < dd:
                    dd = dist
                    ind_d = node_metadata[qi][0][1]
            elif loc == "none":
                continue
        if ind_l==-1:
            ind_l=0
        if ind_t==-1:
            ind_t=0
        if ind_r==-1:
            ind_r=999
        if ind_d==-1:
            ind_d=999
        return [ind_l, ind_t, ind_r, ind_d]
    
    def getAdj_neig(self, boxes, size, device):  #连接最近的上下左右的矩形
        # size = len(boxes)
        # adjacency = torch.zeros(size, size, device=device)
        adjacency=[[0 for _ in range(size)] for _ in range(size)]
        for i, box in enumerate(boxes):
            dl = dt = dr = dd = 1000
            ind_l = ind_t = ind_r = ind_d = -1
            for j, qbox in enumerate(boxes):
                if qbox[0]==box[0] and qbox[1]==box[1] and qbox[2]==box[2] and qbox[3]==box[3]:
                    continue

                # 如果是相交，直接互相连接
                if self.rel_IoU(box, qbox) > 0:
                    adjacency[i][j] = 1
                    adjacency[j][i] = 1
                    continue

                # 如果不相交，看是否在左右：在左右表示上下坐标有重合
                loc, dist = self.location(box, qbox)
                if loc == "left": 
                    if dist < dl:
                        dl = dist
                        ind_l = j
                elif loc == "right":
                    if dist < dr:
                        dr = dist
                        ind_r = j
                elif loc == "up":
                    if dist < dt:
                        dt = dist
                        ind_t = j
                elif loc == "down":
                    if dist < dd:
                        dd = dist
                        ind_d = j
                elif loc == "none":
                    continue

            if ind_l != -1:
                adjacency[i][ind_l] = 1
                adjacency[ind_l][i] = 1
            if ind_t != -1:
                adjacency[i][ind_t] = 1
                adjacency[ind_t][i] = 1
            if ind_r != -1:
                adjacency[i][ind_r] = 1
                adjacency[ind_r][i] = 1
            if ind_d != -1:
                adjacency[i][ind_d] = 1
                adjacency[ind_d][i] = 1

        return adjacency

    def location(self, box1, box2):
        x1, y1, x2, y2 = box1
        x3, y3, x4, y4 = box2
        if (y1 > y3 and y1 < y4) or (y2 > y3 and y2 < y4) or (y3 > y1 and y3 < y2) or (y4 > y1 and y4 < y2):
            #在左边
            if x1 > x4:
                return "left", x1-x4
            elif x2 < x3: # 在右边
                return "right", x3-x2
            else:
                return "none", -1
            
        if (x1 > x3 and x1 < x4) or (x2 > x3 and x2 < x4) or (x3 > x1 and x3 < x2) or (x4 > x1 and x4 < x2):
            #在上边
            if y1 > y4:
                return "up", y1-y4
            elif y2 < y3: #在下边
                return "down", y3-y2
            else:
                return "none", -2
            
        return "none", -3

    def rel_IoU(self, box1, box2):
        x1, y1, x2, y2 = box1
        x3, y3, x4, y4 = box2

        if (x1 < x3 and x2 < x3) or (x3 < x1 and x4 < x1):
            return 0
        
        if (y1 < y3 and y2 < y3) or (y3 < y1 and y4 < y1):
            return 0
        
        if (y2 < y3) or (y1 > y4):
            return 0
        
        if (x2 < x3) or (x1 > x4):
            return 0
        
        if (x1 > x3 and x2 < x4) and (y1 > y3 and y2 < y4):
            return 0.5
        
        if (x1 < x3 and x2 > x4) and (y1 < y3 and y2 > y4):
            return 0.5

        
        x_inter1 = max(x1, x3)
        x_inter2 = min(x2, x4)
        y_inter1 = max(y1, y3)
        y_inter2 = min(y2, y4)

        width_inter = abs(x_inter1 - x_inter2)
        height_inter = abs(y_inter1 - y_inter2)
        area_inter = width_inter*height_inter

        area_1 = (x2-x1)*(y2-y1)
        area_2 = (x4-x3)*(y4-y3)

        area_union = area_1 + area_2 - area_inter
        if area_union == 0:
            return 0.0001
        iou = area_inter/area_union
        return iou


    def forward(self, sequence_output, region_ids, entities, image):            
        x, adj, e, imgfeat = self.create_graph(sequence_output, region_ids, entities, image)
        #x -> no_nodes * features [2,64,768]
        #adj -> no_nodes*no_nodes [2,64, 64]
        #e -> link vector [2,64,64,7]
        x = F.dropout(x, 0.1, training=self.training)

        outputs = [att(x, adj, e, x, imgfeat) for att in self.attentions1]

        x_prime = torch.stack([output[0] for output in outputs], dim=1)  # shape: (batch_size, num_heads, output_size)
        l_prime = torch.stack([output[1] for output in outputs], dim=1)  # shape: (batch_size, num_heads, output_size)
        i_prime = torch.stack([output[2] for output in outputs], dim=1)

        x_prime = torch.mean(x_prime, dim=1)
        l_prime = torch.mean(l_prime, dim=1)
        i_prime = torch.mean(i_prime, dim=1)

        outputs = [att(x_prime, adj, l_prime, x, i_prime) for att in self.attentions2]

        x_prime = torch.stack([output[0] for output in outputs], dim=1)  # shape: (batch_size, num_heads, output_size)
        l_prime = torch.stack([output[1] for output in outputs], dim=1)  # shape: (batch_size, num_heads, output_size)
        i_prime = torch.stack([output[2] for output in outputs], dim=1)

        x_prime = torch.mean(x_prime, dim=1)
        l_prime = torch.mean(l_prime, dim=1)
        i_prime = torch.mean(i_prime, dim=1)

        return x_prime, l_prime, i_prime, adj
