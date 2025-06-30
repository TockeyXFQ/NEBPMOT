# ------------------------------------------------------------------------
# Neural Enhanced Belief Propagation for Multiobject Tracking
# Copyright (c) 2025 MIngchao Liang. All Rights Reserved.
# Licensed under the MIT License [see LICENSE for details]
# ------------------------------------------------------------------------


import os
import sys
sys.path.append(os.path.dirname(__file__))

import torch
import torch.nn as nn
import torch.nn.functional as func

from collections import OrderedDict

from location_transform import get_local_pos

TRACKING_NAMES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']


class MLP(nn.Module):

    def __init__(self, dim_in, dim_hidden, dim_out,
                 activation = 'leaky_relu',
                 is_norm = False):
        super(MLP, self).__init__()

        self.fc1 = nn.Linear(dim_in, dim_hidden)
        self.fc2 = nn.Linear(dim_hidden, dim_out)
        self.activation = activation
        self.ln = nn.LayerNorm(normalized_shape = dim_hidden)
        self.is_norm = is_norm

    def forward(self, x):

        x = self.fc1(x)
        x = func.leaky_relu(x)
        if self.is_norm:
            x = self.ln(x)
        x = self.fc2(x)
        if self.activation == 'leaky_relu':
            x = func.leaky_relu(x)
        elif self.activation == 'sigmoid':
            x = torch.sigmoid(x)
        elif self.activation == 'relu':
            x = func.relu(x)
        elif self.activation == 'abs':
            x = torch.abs(x)
        elif self.activation == 'selu':
            x = func.selu(x)
        return x


class DA_GNN(nn.Module):

    def __init__(self,
                 dim_node = 64,
                 dim_edge = 64,
                 num_max_prior = 128):
        super().__init__()

        self.dim_node = dim_node
        self.dim_edge = dim_edge
        self.num_max_prior = num_max_prior


        self.init_motion = MLP(dim_in = 4 + 2 + 1 + 0 + 16,
                                 dim_hidden = dim_node // 2,
                                 dim_out = dim_node // 2,
                                 activation = 'leaky_relu',
                                 is_norm = False)


        # self.init_motion_a = nn.GRU(input_size = 5,
        #                              hidden_size = dim_node // 2,
        #                              batch_first = True)
        

        self.init_app = nn.Sequential(
            nn.Conv2d(in_channels = 512, 
                      out_channels = 128, 
                      kernel_size = 1,
                      stride = 1),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels = 128, 
                      out_channels = 32, 
                      kernel_size = 1,
                      stride = 1),
            nn.LeakyReLU(),
            nn.Flatten(start_dim = -3, end_dim = -1),
            MLP(dim_in = 32 * 9, 
                dim_hidden = dim_edge, 
                dim_out = dim_edge // 2,
                activation = 'leaky_relu',
                is_norm = False)
        )


        # self.edge_ab_mlp = MLP(dim_in = dim_node * 2 + 2,
        #                        dim_hidden = dim_edge,
        #                        dim_out = dim_edge,
        #                        is_norm = False,
        #                        activation = 'leaky_relu')
        # self.edge_ba_mlp = MLP(dim_in = dim_node * 2 + 2,
        #                        dim_hidden = dim_edge,
        #                        dim_out = dim_edge,
        #                        is_norm = False,
        #                        activation = 'leaky_relu')

        self.edge_mlp = MLP(dim_in = dim_node * 2 + 2,
                            dim_hidden = dim_edge,
                            dim_out = dim_edge,
                            is_norm = False,
                            activation = 'leaky_relu')


        self.node_mlp = MLP(dim_in = dim_edge + 1,
                            dim_hidden = dim_node,
                            dim_out = dim_node,
                            is_norm = False,
                            activation = 'leaky_relu')
        self.node_gru = nn.GRUCell(dim_node, dim_node)

        self.node_s = MLP(self.dim_node + 1, self.dim_node, 1,
                          is_norm = True, activation = 'sigmoid')
        self.edge_v = MLP(self.dim_edge + 1, self.dim_edge, 1,
                          is_norm = True, activation = 'no')
        # self.node_s.fc2.bias.data.fill_(5)
        # self.edge_v.fc2.bias.data.fill_(-5)
        self.node_v = MLP(self.dim_node + 1, self.dim_node, 1,
                          is_norm = True, activation = 'no')
        # self.node_prob = MLP(self.dim_node + 1, self.dim_node, 1,
        #                      is_norm = True, activation = 'no')   

        self.bn = nn.BatchNorm1d(self.dim_node)

        # self.new_mlp2 = MLP(self.dim_node, self.dim_node, 1,
        #                     is_norm = True, activation = 'sigmoid')
        self.new_mlp = nn.Sequential(OrderedDict([ ('Linear_1', nn.Linear(self.dim_node // 2 + 1, self.dim_node // 2)),
                                     ('LeakyReLU', nn.LeakyReLU()),
                                     ('LayerNorm', nn.LayerNorm(self.dim_node // 2)),
                                     ('Linear_2', nn.Linear(self.dim_node // 2, 1)),
                                     ('Sigmoid', nn.Sigmoid())]))

    def forward(self, h_a, h_b, mu_ab, mu_ba, mu_a, mu_b, mask, dist_mask):
        '''
        h_a of shape [batch_size, num_max_targets, dim_node]
        h_b of shape [batch_size, num_max_meas, dim_node]
        mu_ab, mu_ba of shape [batch_size, num_max_targets, num_max_meas]
        mu_a of shape [batch_size, num_max_targets, num_max_meas + 1]
        mu_b of shape [batch_size, num_max_meas]
        '''


        batch_size, num_max_targets, _ = h_a.shape
        _, num_max_meas, _ = h_b.shape

        asso_prob_a = torch.ones_like(mu_a)
        asso_prob_a[:, :, 0] = mu_a[:, :, 0].clone()
        asso_prob_a[:, :, 1:] = mu_a[:, :, 1:].clone() * mu_ba
        asso_prob_a = asso_prob_a / (torch.sum(asso_prob_a, dim = -1, keepdim = True) + 1e-6)
        asso_prob_b = mu_b / (torch.sum(mu_ab, dim = -2) + mu_b)
        mu_a_norm = mu_a / torch.sum(mu_a, dim = -1, keepdim = True)
        mu_b_norm = mu_b / (mu_b + torch.sum(mask, dim = -2))
        mu_ab_norm = mu_ab / (torch.sum(mu_ab, dim = -2, keepdim = True) + 1)
        mu_ba_norm = mu_ba / (torch.sum(mu_ba, dim = -1, keepdim = True) + 1)

        edge_ab_input = torch.cat([h_a[:, :, None, :].expand(-1, -1, num_max_meas, -1),
                                   h_a[:, :, None, :].expand(-1, -1, num_max_meas, -1) - h_b[:, None, :, :].expand(-1, num_max_targets, -1, -1),
                                   mu_a[:, :, 1 : num_max_meas + 1, None],
                                   mu_ab[:, :, :, None]], dim = -1)

        edge_ba_input = torch.cat([h_b[:, None, :, :].expand(-1, num_max_targets, -1, -1),
                                   h_b[:, None, :, :].expand(-1, num_max_targets, -1, -1) - h_a[:, :, None, :].expand(-1, -1, num_max_meas, -1),
                                   mu_a[:, :, 1 : num_max_meas + 1, None],
                                   mu_ba[:, :, :, None]], dim = -1)

        # edge_ab_input = torch.cat([h_a[:, :, None, :].expand(-1, -1, num_max_meas, -1),
        #                            h_a[:, :, None, :].expand(-1, -1, num_max_meas, -1) - h_b[:, None, :, :].expand(-1, num_max_targets, -1, -1),
        #                            mu_a_norm[:, :, 1 : num_max_meas + 1, None],
        #                            mu_ab_norm[:, :, :, None],
        #                            asso_prob_a[:, :, 1 :, None]], dim = -1)

        # edge_ba_input = torch.cat([h_b[:, None, :, :].expand(-1, num_max_targets, -1, -1),
        #                            h_b[:, None, :, :].expand(-1, num_max_targets, -1, -1) - h_a[:, :, None, :].expand(-1, -1, num_max_meas, -1),
        #                            mu_a_norm[:, :, 1 : num_max_meas + 1, None],
        #                            mu_ba_norm[:, :, :, None],
        #                            asso_prob_a[:, :, 1 :, None]], dim = -1)

        # edge_ab_output = self.edge_ab_mlp(edge_ab_input)
        # edge_ba_output = self.edge_ba_mlp(edge_ba_input)
        edge_ab_output = self.edge_mlp(edge_ab_input)
        edge_ba_output = self.edge_mlp(edge_ba_input)

        mu_ba_ = mu_ba
        mu_ba_[~mask] = 0

        mu_ab_ = mu_ab
        mu_ab_[~mask] = 0

        # edge_a_v = self.edge_v(torch.cat([edge_ba_output, mu_a[:, :, 1 : num_max_meas + 1, None]], dim = -1)) 
        # edge_b_v = self.edge_v(torch.cat([edge_ab_output, mu_a[:, :, 1 : num_max_meas + 1, None]], dim = -1))
        # edge_v_ = edge_a_v + edge_b_v
        
        node_b_s = self.node_s(torch.cat([h_b, asso_prob_b[:, :, None]], dim = -1))

 
        edge_v_ = self.edge_v(torch.cat([edge_ba_output + edge_ab_output, 
                                         mu_a[:, :, 1 : num_max_meas + 1, None]], dim = -1))
        # edge_v_ = self.edge_v(torch.cat([edge_ba_output + edge_ab_output, 
        #                                  mu_a_norm[:, :, 1 : num_max_meas + 1, None],
        #                                  asso_prob_a[:, :, 1 :, None]], dim = -1))

        

        edge_v = torch.cat([torch.zeros(batch_size, num_max_targets, 1, 1, device = h_a.device),
                            edge_v_ ], dim = -2)

        # edge_ab_output_sum = torch.sum(edge_ab_output * mask[..., None].float() * dist_mask[..., None].float(), dim = -3)
        # edge_ba_output_sum = torch.sum(edge_ba_output * mask[..., None].float() * dist_mask[..., None].float(), dim = -2)
        # edge_ab_output_sum = torch.sum(edge_ab_output * mask[..., None].float() * edge_ab_softmax[..., None], dim = -3)
        # edge_ba_output_sum = torch.sum(edge_ba_output * mask[..., None].float() * edge_ba_softmax[..., None], dim = -2)
        edge_ab_output_sum = torch.sum(edge_ab_output * mask[..., None].float(), dim = -3)
        edge_ba_output_sum = torch.sum(edge_ba_output * mask[..., None].float(), dim = -2)

        u_a = self.node_mlp(torch.cat([edge_ba_output_sum,
                                       mu_a[:, :, [0]]], dim = -1))
        u_b = self.node_mlp(torch.cat([edge_ab_output_sum,
                                       mu_b[:, :, None]], dim = -1))
        # u_a = self.node_mlp(torch.cat([edge_ba_output_sum,
        #                                mu_a_norm[:, :, [0]],
        #                                asso_prob_a[:, :, [0]]], dim = -1))
        # u_b = self.node_mlp(torch.cat([edge_ab_output_sum,
        #                                mu_b_norm[:, :, None],
        #                                asso_prob_b[:, :, None]], dim = -1))

        h_a_ = self.node_gru(u_a.reshape(-1, self.dim_node), h_a.reshape(-1, self.dim_node)).reshape(batch_size, num_max_targets, self.dim_node)
        h_b_ = self.node_gru(u_b.reshape(-1, self.dim_node), h_b.reshape(-1, self.dim_node)).reshape(batch_size, num_max_meas, self.dim_node)


        return h_a_, h_b_, mu_ab, mu_ba, mu_a, mu_b, edge_v.squeeze(-1), node_b_s.squeeze(-1)
