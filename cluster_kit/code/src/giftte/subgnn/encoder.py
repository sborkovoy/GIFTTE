"""
src/giftte/subgnn/encoder.py
============================
SubGNN — энкодер подграфов для GIF-TTE.
"""

# General
import os
import numpy as np
from pathlib import Path
import typing
import time
import json
import copy
from typing import Dict, List
import multiprocessing
from multiprocessing import Pool
from itertools import accumulate
from collections import OrderedDict
import pickle
from functools import partial

# Pytorch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence, pack_sequence, pad_packed_sequence
import torch.nn.functional as F
from torch.nn.functional import one_hot
from torch.nn.parameter import Parameter

# Pytorch lightning
import lightning.pytorch as pl

# Networkx
import networkx as nx

# Our Methods
from . import config
from . import subgraph_utils
from .subgraph_mpn import SG_MPN
from . import anchor_patch_samplers
from .anchor_patch_samplers import *
from . import gamma
from . import attention


class LSTM(nn.Module):
    '''
    bidirectional LSTM with linear head
    '''
    def __init__(self, n_features, h, dropout=0.0, num_layers=1, batch_first=True, aggregator='last'):
        super().__init__()
        self.num_layers = num_layers
        self.aggregator = aggregator
        self.lstm = nn.LSTM(n_features, h, num_layers=num_layers, batch_first=batch_first, dropout=dropout, bidirectional=True)
        self.linear = nn.Linear(h * 2, n_features)
    
    def forward(self, input):
        lstm_out, last_hidden = self.lstm(input)
        batch, seq_len, _ = lstm_out.shape
        if self.aggregator == 'last':
            lstm_agg = lstm_out[:,-1,:]
        elif self.aggregator == 'sum':
            lstm_agg = torch.sum(lstm_out, dim=1)
        else:
            raise NotImplementedError
        return self.linear(lstm_agg)


class SubGNN(pl.LightningModule):
    '''
        Pytorch lightning class for SubGNN (regression version)
    '''
    def __init__(self, hparams: Dict, graph_path: str, subgraph_path: str, 
        embedding_path: str, similarities_path: str, shortest_paths_path:str,
        degree_dict_path: str, ego_graph_path: str):
        super(SubGNN, self).__init__()

        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._hparams = hparams  
        
        self.graph_path = graph_path
        self.subgraph_path = subgraph_path
        self.embedding_path = embedding_path
        self.similarities_path = Path(similarities_path)
        self.shortest_paths_path = shortest_paths_path
        self.degree_dict_path = degree_dict_path
        self.ego_graph_path = ego_graph_path

        if not any(self._hparams[key] for key in
                   ('use_neighborhood', 'use_position', 'use_structure')):
            # Без каналов SubGNN вырождается в сумму узловых эмбеддингов компоненты:
            # обучение проходит, голова получает node_embed_size признаков, и в логе
            # это ничем не отличается от рабочей конфигурации. Падаем сразу.
            raise ValueError(
                "SubGNN: выключены все каналы (use_neighborhood, use_position, "
                "use_structure). Остаётся только сумма узловых эмбеддингов компоненты "
                "— это уже не SubGNN, и прогон молча посчитал бы метрики для другой "
                "модели. Включите хотя бы один канал."
            )

        self.read_data()

        # Distances for the neighborhood and position channels.
        from ..distances import build_oracle          # ленивый импорт: цикл

        self.shortest_paths = build_oracle(
            self._hparams.get('shortest_paths_mode', 'matrix'),
            config.PROJECT_ROOT / self.shortest_paths_path,
            graph=self.networkx_graph,
            n_nodes=self.networkx_graph.number_of_nodes(),
            cache_size=int(self._hparams.get('shortest_paths_cache', 0)),
        )
        print(f"[subgnn] расстояния: {self.shortest_paths.describe()}", flush=True)
        
        hid_dim = self._hparams['node_embed_size']
        self.neighborhood_mpns = nn.ModuleList()
        if self._hparams['use_neighborhood']:
            hid_dim += self._hparams['n_layers'] * 2 * self._hparams['node_embed_size']
            for l in range(self._hparams['n_layers']):
                curr_layer = nn.ModuleDict() 
                curr_layer['internal'] = SG_MPN(self._hparams)
                curr_layer['border'] = SG_MPN(self._hparams)
                if 'batch_norm' in self._hparams and self._hparams['batch_norm']:
                    curr_layer['batch_norm'] = nn.BatchNorm1d(self._hparams['node_embed_size']).to(self._device)
                    curr_layer['batch_norm_out'] = nn.BatchNorm1d(self._hparams['node_embed_size']).to(self._device)
                self.neighborhood_mpns.append(curr_layer)

        self.position_mpns = nn.ModuleList()
        if self._hparams['use_position']:
            hid_dim = hid_dim + (self._hparams['n_anchor_patches_pos_in'] + self._hparams['n_anchor_patches_pos_out']) * self._hparams['n_layers']
            for l in range(self._hparams['n_layers']):
                curr_layer = nn.ModuleDict() 
                curr_layer['internal'] = SG_MPN(self._hparams)
                curr_layer['border'] = SG_MPN(self._hparams)
                if 'batch_norm' in self._hparams and self._hparams['batch_norm']:
                    curr_layer['batch_norm'] = nn.BatchNorm1d(self._hparams['node_embed_size']).to(self._device)
                    curr_layer['batch_norm_out'] = nn.BatchNorm1d(self._hparams['node_embed_size']).to(self._device)
                self.position_mpns.append(curr_layer)

        self.structure_mpns = nn.ModuleList()
        if self._hparams['use_structure']:
            hid_dim += 2 * self._hparams['n_anchor_patches_structure'] * self._hparams['n_layers']
            for l in range(self._hparams['n_layers']):
                curr_layer = nn.ModuleDict() 
                curr_layer['internal'] = SG_MPN(self._hparams)
                curr_layer['border'] = SG_MPN(self._hparams)
                if 'batch_norm' in self._hparams and self._hparams['batch_norm']:
                    curr_layer['batch_norm'] = nn.BatchNorm1d(self._hparams['node_embed_size']).to(self._device)
                    curr_layer['batch_norm_out'] = nn.BatchNorm1d(self._hparams['node_embed_size']).to(self._device)
                self.structure_mpns.append(curr_layer)
        self.out_dim = hid_dim


        # Выходной слой регрессии – один нейрон
        linear_hidden_dim_1 = int(self._hparams.get('linear_hidden_dim_1', 64))
        linear_hidden_dim_2 = int(self._hparams.get('linear_hidden_dim_2', 32))
        lin_dropout = float(self._hparams.get('lin_dropout', 0.0))
        self.lin =  nn.Linear(hid_dim, linear_hidden_dim_1)
        self.lin2 =  nn.Linear(linear_hidden_dim_1, linear_hidden_dim_2)
        self.lin3 =  nn.Linear(linear_hidden_dim_2, 1)

        self.lin_dropout = nn.Dropout(p=lin_dropout)
        self.lin_dropout2 = nn.Dropout(p=lin_dropout)

        # Функция потерь: MSE
        self.loss = nn.MSELoss()

        # LSTM для структурного канала
        # LSTM реально используется только структурным каналом
        # (anchor_patch_samplers.aggregate_structure_anchor_patch). Строим его всегда,
        # как в ноутбуке, чтобы состав параметров модуля не изменился.
        self.lstm = LSTM(self._hparams['node_embed_size'], self._hparams['node_embed_size'],
                         dropout=float(self._hparams.get('lstm_dropout', 0.0)),
                         num_layers=int(self._hparams.get('lstm_n_layers', 1)),
                         aggregator=self._hparams.get('lstm_aggregator', 'last'))

        if self._hparams.get('ff_attn'):
            # В attention.py из репозитория SubGNN в masked-ветке вызывается
            # несуществующее min_value_of_dtype -> NameError уже во время forward.
            # Падаем сразу и понятно, а не посреди обучения.
            raise NotImplementedError(
                "ff_attn: true не поддерживается: в attention.py не определён "
                "min_value_of_dtype (NameError в masked_softmax). Оставьте ff_attn: false — "
                "агрегация по компонентам идёт через masked_sum."
            )

        if 'ff_attn' in self._hparams and self._hparams['ff_attn']:
            self.attn_vector = torch.nn.Parameter(torch.zeros((hid_dim,1), dtype=torch.float).to(self._device), requires_grad=True)   
            nn.init.xavier_uniform_(self.attn_vector)
            self.attention = attention.AdditiveAttention(hid_dim, hid_dim)
     
        if 'structure_similarity_fn' not in self._hparams:
            self._hparams['structure_similarity_fn'] = 'dtw'

        self.metric_scores = []
        self.validation_step_outputs = []
        self.test_step_outputs = []
        self.train_step_outputs = []

    # ---------------------------------------------------------------
    # Вспомогательные функции (forward, run_mpn_layer и т.д.) – без изменений,
    # за исключением того, что num_classes больше не используется в модели.
    # ---------------------------------------------------------------
    def run_mpn_layer(self, dataset_type, mpn_fn, subgraph_ids, subgraph_idx, cc_ids, \
            cc_embeds, cc_embed_mask, sims, layer_num, channel, inside=True):
        anchor_patches, anchor_mask, anchor_embeds = get_anchor_patches(dataset_type, self._hparams, \
            self.networkx_graph, self.node_embeddings, subgraph_idx, cc_ids, cc_embed_mask, self.lstm, 
            self.anchors_neigh_int, self.anchors_neigh_border, self.anchors_pos_int, \
            self.anchors_pos_ext, self.anchors_structure, layer_num, channel, inside, self._device)

        if channel == 'structure': anchors_sim_index = self.anchors_structure[layer_num][1] 
        else: anchors_sim_index = None
        
        cc_embed_matrix, position_struc_out = mpn_fn(self.networkx_graph, sims, cc_ids, 
            cc_embeds, cc_embed_mask, anchor_patches, anchor_embeds, 
            anchor_mask, anchors_sim_index)

        return cc_embed_matrix, position_struc_out
    
    def encode_subgraph(self, dataset_type, N_I_cc_embed, N_B_cc_embed,
                        S_I_cc_embed, S_B_cc_embed, P_I_cc_embed, P_B_cc_embed,
                        subgraph_ids, cc_ids, subgraph_idx, NP_sim,
                        I_S_sim, B_S_sim):
        # копипаст из forward, но без lin3
        init_cc_embeds = self.initialize_cc_embeddings(cc_ids, self._hparams['cc_aggregator'])
        if not self._hparams['trainable_cc']:
            N_in_cc_embeds = init_cc_embeds.clone()
            N_out_cc_embeds = init_cc_embeds.clone()
            P_in_cc_embeds = init_cc_embeds.clone()
            P_out_cc_embeds = init_cc_embeds.clone()
            S_in_cc_embeds = init_cc_embeds.clone()
            S_out_cc_embeds = init_cc_embeds.clone()
        else:
            N_in_cc_embeds = torch.index_select(N_I_cc_embed, 0, subgraph_idx.squeeze(-1))
            N_out_cc_embeds = torch.index_select(N_B_cc_embed, 0, subgraph_idx.squeeze(-1))
            P_in_cc_embeds = torch.index_select(P_I_cc_embed, 0, subgraph_idx.squeeze(-1))
            P_out_cc_embeds = torch.index_select(P_B_cc_embed, 0, subgraph_idx.squeeze(-1))
            S_in_cc_embeds = torch.index_select(S_I_cc_embed, 0, subgraph_idx.squeeze(-1))
            S_out_cc_embeds = torch.index_select(S_B_cc_embed, 0, subgraph_idx.squeeze(-1))

        batch_sz, max_n_cc, _ = init_cc_embeds.shape
        cc_embed_mask = (cc_ids != config.PAD_VALUE)[:,:,0]
        
        outputs = []
        for l in range(self._hparams['n_layers']):
            if self._hparams['use_neighborhood']:
                N_in_cc_embeds, _ = self.run_mpn_layer(dataset_type, self.neighborhood_mpns[l]['internal'], subgraph_ids, subgraph_idx, cc_ids, N_in_cc_embeds, cc_embed_mask, NP_sim, layer_num=l, channel='neighborhood', inside=True)
                N_out_cc_embeds, _ = self.run_mpn_layer(dataset_type, self.neighborhood_mpns[l]['border'], subgraph_ids, subgraph_idx, cc_ids, N_out_cc_embeds, cc_embed_mask, NP_sim, layer_num=l, channel='neighborhood', inside=False)
                if 'batch_norm' in self._hparams and self._hparams['batch_norm']:
                    N_in_cc_embeds = self.neighborhood_mpns[l]['batch_norm'](N_in_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                    N_out_cc_embeds = self.neighborhood_mpns[l]['batch_norm_out'](N_out_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                outputs.extend([N_in_cc_embeds, N_out_cc_embeds])
            
            if self._hparams['use_position']:
                P_in_cc_embeds, P_in_position_embed = self.run_mpn_layer(dataset_type, self.position_mpns[l]['internal'], subgraph_ids, subgraph_idx,  cc_ids, P_in_cc_embeds, cc_embed_mask, NP_sim, layer_num=l, channel='position', inside=True)
                P_out_cc_embeds, P_out_position_embed = self.run_mpn_layer(dataset_type, self.position_mpns[l]['border'], subgraph_ids, subgraph_idx, cc_ids, P_out_cc_embeds, cc_embed_mask, NP_sim, layer_num=l, channel='position', inside=False)
                if 'batch_norm' in self._hparams and self._hparams['batch_norm']:
                    P_in_cc_embeds = self.position_mpns[l]['batch_norm'](P_in_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                    P_out_cc_embeds = self.position_mpns[l]['batch_norm_out'](P_out_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                outputs.extend([P_in_position_embed, P_out_position_embed])
            
            if self._hparams['use_structure']:
                S_in_cc_embeds, S_in_struc_embed = self.run_mpn_layer(dataset_type, self.structure_mpns[l]['internal'], subgraph_ids, subgraph_idx, cc_ids, S_in_cc_embeds, cc_embed_mask, I_S_sim, layer_num=l, channel='structure', inside=True)
                S_out_cc_embeds, S_out_struc_embed = self.run_mpn_layer(dataset_type, self.structure_mpns[l]['border'], subgraph_ids, subgraph_idx, cc_ids, S_out_cc_embeds, cc_embed_mask, B_S_sim, layer_num=l, channel='structure', inside=False)
                if 'batch_norm' in self._hparams and self._hparams['batch_norm']:
                    S_in_cc_embeds = self.structure_mpns[l]['batch_norm'](S_in_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                    S_out_cc_embeds = self.structure_mpns[l]['batch_norm_out'](S_out_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                outputs.extend([S_in_struc_embed, S_out_struc_embed])

        all_cc_embeds = torch.cat([init_cc_embeds] + outputs, dim=-1)
        
        if 'ff_attn' in self._hparams and self._hparams['ff_attn']:
            batched_attn = self.attn_vector.squeeze().unsqueeze(0).repeat(all_cc_embeds.shape[0],1)
            attn_weights = self.attention(batched_attn, all_cc_embeds, cc_embed_mask)
            subgraph_embedding = subgraph_utils.weighted_sum(all_cc_embeds, attn_weights)
        else:
            subgraph_embedding = subgraph_utils.masked_sum(all_cc_embeds, cc_embed_mask.unsqueeze(-1), dim=1, keepdim=False)
        return subgraph_embedding   # размер (batch, hid_dim)

    def forward(self, dataset_type, N_I_cc_embed, N_B_cc_embed, \
        S_I_cc_embed, S_B_cc_embed, P_I_cc_embed, P_B_cc_embed, \
        subgraph_ids, cc_ids, subgraph_idx, NP_sim, \
        I_S_sim, B_S_sim):

        init_cc_embeds = self.initialize_cc_embeddings(cc_ids, self._hparams['cc_aggregator'])
        if not self._hparams['trainable_cc']:
            N_in_cc_embeds = init_cc_embeds.clone()
            N_out_cc_embeds = init_cc_embeds.clone()
            P_in_cc_embeds = init_cc_embeds.clone()
            P_out_cc_embeds = init_cc_embeds.clone()
            S_in_cc_embeds = init_cc_embeds.clone()
            S_out_cc_embeds = init_cc_embeds.clone()
        else:
            N_in_cc_embeds = torch.index_select(N_I_cc_embed, 0, subgraph_idx.squeeze(-1))
            N_out_cc_embeds = torch.index_select(N_B_cc_embed, 0, subgraph_idx.squeeze(-1))
            P_in_cc_embeds = torch.index_select(P_I_cc_embed, 0, subgraph_idx.squeeze(-1))
            P_out_cc_embeds = torch.index_select(P_B_cc_embed, 0, subgraph_idx.squeeze(-1))
            S_in_cc_embeds = torch.index_select(S_I_cc_embed, 0, subgraph_idx.squeeze(-1))
            S_out_cc_embeds = torch.index_select(S_B_cc_embed, 0, subgraph_idx.squeeze(-1))

        batch_sz, max_n_cc, _ = init_cc_embeds.shape
        cc_embed_mask = (cc_ids != config.PAD_VALUE)[:,:,0]
        
        outputs = []
        for l in range(self._hparams['n_layers']):
            if self._hparams['use_neighborhood']:
                N_in_cc_embeds, _ = self.run_mpn_layer(dataset_type, self.neighborhood_mpns[l]['internal'], subgraph_ids, subgraph_idx, cc_ids, N_in_cc_embeds, cc_embed_mask, NP_sim, layer_num=l, channel='neighborhood', inside=True)
                N_out_cc_embeds, _ = self.run_mpn_layer(dataset_type, self.neighborhood_mpns[l]['border'], subgraph_ids, subgraph_idx, cc_ids, N_out_cc_embeds, cc_embed_mask, NP_sim, layer_num=l, channel='neighborhood', inside=False)
                if 'batch_norm' in self._hparams and self._hparams['batch_norm']:
                    N_in_cc_embeds = self.neighborhood_mpns[l]['batch_norm'](N_in_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                    N_out_cc_embeds = self.neighborhood_mpns[l]['batch_norm_out'](N_out_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                outputs.extend([N_in_cc_embeds, N_out_cc_embeds])
            
            if self._hparams['use_position']:
                P_in_cc_embeds, P_in_position_embed = self.run_mpn_layer(dataset_type, self.position_mpns[l]['internal'], subgraph_ids, subgraph_idx,  cc_ids, P_in_cc_embeds, cc_embed_mask, NP_sim, layer_num=l, channel='position', inside=True)
                P_out_cc_embeds, P_out_position_embed = self.run_mpn_layer(dataset_type, self.position_mpns[l]['border'], subgraph_ids, subgraph_idx, cc_ids, P_out_cc_embeds, cc_embed_mask, NP_sim, layer_num=l, channel='position', inside=False)
                if 'batch_norm' in self._hparams and self._hparams['batch_norm']:
                    P_in_cc_embeds = self.position_mpns[l]['batch_norm'](P_in_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                    P_out_cc_embeds = self.position_mpns[l]['batch_norm_out'](P_out_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                outputs.extend([P_in_position_embed, P_out_position_embed])
            
            if self._hparams['use_structure']:
                S_in_cc_embeds, S_in_struc_embed = self.run_mpn_layer(dataset_type, self.structure_mpns[l]['internal'], subgraph_ids, subgraph_idx, cc_ids, S_in_cc_embeds, cc_embed_mask, I_S_sim, layer_num=l, channel='structure', inside=True)
                S_out_cc_embeds, S_out_struc_embed = self.run_mpn_layer(dataset_type, self.structure_mpns[l]['border'], subgraph_ids, subgraph_idx, cc_ids, S_out_cc_embeds, cc_embed_mask, B_S_sim, layer_num=l, channel='structure', inside=False)
                if 'batch_norm' in self._hparams and self._hparams['batch_norm']:
                    S_in_cc_embeds = self.structure_mpns[l]['batch_norm'](S_in_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                    S_out_cc_embeds = self.structure_mpns[l]['batch_norm_out'](S_out_cc_embeds.view(batch_sz*max_n_cc,-1)).view(batch_sz,max_n_cc, -1 )
                outputs.extend([S_in_struc_embed, S_out_struc_embed])

        all_cc_embeds = torch.cat([init_cc_embeds] + outputs, dim=-1)
        
        if 'ff_attn' in self._hparams and self._hparams['ff_attn']:
            batched_attn = self.attn_vector.squeeze().unsqueeze(0).repeat(all_cc_embeds.shape[0],1)
            attn_weights = self.attention(batched_attn, all_cc_embeds, cc_embed_mask)
            subgraph_embedding = subgraph_utils.weighted_sum(all_cc_embeds, attn_weights)
        else:
            subgraph_embedding = subgraph_utils.masked_sum(all_cc_embeds, cc_embed_mask.unsqueeze(-1), dim=1, keepdim=False)
        
        subgraph_embedding_out = F.relu(self.lin(subgraph_embedding))
        subgraph_embedding_out = self.lin_dropout(subgraph_embedding_out) 
        subgraph_embedding_out = F.relu(self.lin2(subgraph_embedding_out))
        subgraph_embedding_out = self.lin_dropout2(subgraph_embedding_out) 
        out = self.lin3(subgraph_embedding_out)          # (batch, 1)

        return out

    # ---------------------------------------------------------------
    # Шаги обучения, валидации, теста – переписаны под регрессию
    # ---------------------------------------------------------------
    def training_step(self, train_batch, batch_idx):
        subgraph_ids = train_batch['subgraph_ids']
        cc_ids = train_batch['cc_ids']
        subgraph_idx = train_batch['subgraph_idx']
        labels = train_batch['label'].squeeze(-1)

        NP_sim = train_batch['NP_sim']
        I_S_sim = train_batch['I_S_sim']
        B_S_sim = train_batch['B_S_sim']

        logits = self.forward('train', self.train_N_I_cc_embed, self.train_N_B_cc_embed,
          self.train_S_I_cc_embed, self.train_S_B_cc_embed, self.train_P_I_cc_embed, self.train_P_B_cc_embed,
          subgraph_ids, cc_ids, subgraph_idx, NP_sim, I_S_sim, B_S_sim)

        pred = logits.squeeze(-1)
        labels = labels.float()
        loss = self.loss(pred, labels)

        # Логируем метрики тренировки (опционально)
        mae = torch.mean(torch.abs(pred - labels))
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('train_mae', mae, on_step=False, on_epoch=True)
        
        self.train_step_outputs.append({'pred': pred.detach().cpu(), 'labels': labels.detach().cpu()})

        
#         with open('all_metrics.txt', 'a') as f:
#             f.write('\n\n\n' + str({'train_loss': loss, 'train_mae': mae}))
            
        return loss

    def validation_step(self, val_batch, batch_idx):
        subgraph_ids = val_batch['subgraph_ids']
        cc_ids = val_batch['cc_ids']
        subgraph_idx = val_batch['subgraph_idx']
        labels = val_batch['label'].squeeze(-1)

        NP_sim = val_batch['NP_sim']
        I_S_sim = val_batch['I_S_sim']
        B_S_sim = val_batch['B_S_sim']

        logits = self.forward('val', self.val_N_I_cc_embed, self.val_N_B_cc_embed,
            self.val_S_I_cc_embed, self.val_S_B_cc_embed, self.val_P_I_cc_embed, self.val_P_B_cc_embed,
            subgraph_ids, cc_ids, subgraph_idx, NP_sim, I_S_sim, B_S_sim)

        pred = logits.squeeze(-1)
        labels = labels.float()
        loss = self.loss(pred, labels)

        # Сохраняем для обработки в on_validation_epoch_end
        self.validation_step_outputs.append({'val_loss': loss, 'pred': pred, 'labels': labels})
        return loss

    def test_step(self, test_batch, batch_idx):
        subgraph_ids = test_batch['subgraph_ids']
        cc_ids = test_batch['cc_ids']
        subgraph_idx = test_batch['subgraph_idx']
        labels = test_batch['label'].squeeze(-1)

        NP_sim = test_batch['NP_sim']
        I_S_sim = test_batch['I_S_sim']
        B_S_sim = test_batch['B_S_sim']

        logits = self.forward('test', self.test_N_I_cc_embed, self.test_N_B_cc_embed,
            self.test_S_I_cc_embed, self.test_S_B_cc_embed, self.test_P_I_cc_embed, self.test_P_B_cc_embed,
            subgraph_ids, cc_ids, subgraph_idx, NP_sim, I_S_sim, B_S_sim)

        pred = logits.squeeze(-1)
        labels = labels.float()
        loss = self.loss(pred, labels)

        self.test_step_outputs.append({'test_loss': loss, 'pred': pred, 'labels': labels})
        return loss

    # ---------------------------------------------------------------
    # Конец эпохи: агрегация и расчёт регрессионных метрик
    # ---------------------------------------------------------------
    def on_validation_epoch_end(self):
        outputs = self.validation_step_outputs
        if len(outputs) == 0:
            return

        preds = torch.cat([x['pred'] for x in outputs])
        labels = torch.cat([x['labels'] for x in outputs])
        avg_loss = torch.stack([x['val_loss'] for x in outputs]).mean()

        mae = torch.mean(torch.abs(preds - labels))
        mse = torch.mean((preds - labels) ** 2)
        rmse = torch.sqrt(mse)
        ss_res = torch.sum((labels - preds) ** 2)
        ss_tot = torch.sum((labels - labels.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        
        # -- Новые метрики --
        medae = torch.median(torch.abs(preds - labels))
        # MAPE: |(y - pred)/y| * 100, избегаем деления на 0 (игнорируем нулевые метки)
        mask = labels != 0
        mape = 100.0 * torch.mean(torch.abs((labels[mask] - preds[mask]) / labels[mask]))
        # ------------------

        self.log('val_loss', avg_loss, prog_bar=True)
        self.log('val_mae', mae, prog_bar=True)
        self.log('val_rmse', rmse)
        self.log('val_r2', r2)
        self.log('val_medae', medae)
        self.log('val_mape', mape)

        self.validation_step_outputs.clear()
        self.metric_scores.append({'val_loss': avg_loss, 'val_mae': mae, 'val_rmse': rmse, 'val_r2': r2,
                                   'val_medae': medae, 'val_mape': mape})

        with open('all_metrics.txt', 'a') as f:
            f.write('\n\n\n' + str(self.metric_scores))


    def on_test_epoch_end(self):
        outputs = self.test_step_outputs
        if len(outputs) == 0:
            return

        preds = torch.cat([x['pred'] for x in outputs])
        labels = torch.cat([x['labels'] for x in outputs])
        avg_loss = torch.stack([x['test_loss'] for x in outputs]).mean()

        mae = torch.mean(torch.abs(preds - labels))
        mse = torch.mean((preds - labels) ** 2)
        rmse = torch.sqrt(mse)
        ss_res = torch.sum((labels - preds) ** 2)
        ss_tot = torch.sum((labels - labels.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)

        # -- Новые метрики --
        medae = torch.median(torch.abs(preds - labels))
        mask = labels != 0
        mape = 100.0 * torch.mean(torch.abs((labels[mask] - preds[mask]) / labels[mask]))
        # ------------------

        self.log('test_loss', avg_loss, prog_bar=True)
        self.log('test_mae', mae, prog_bar=True)
        self.log('test_rmse', rmse)
        self.log('test_r2', r2)
        self.log('test_medae', medae)
        self.log('test_mape', mape)

        self.test_results = {'test_loss': avg_loss, 'test_mae': mae, 'test_rmse': rmse,
                             'test_r2': r2, 'test_medae': medae, 'test_mape': mape}
        self.test_step_outputs.clear()
        
        
        with open('all_metrics.txt', 'a') as f:
            f.write('\n\n\n' + str(self.test_results))
            
            
    def on_train_epoch_end(self):
        if len(self.train_step_outputs) == 0:
            return

        preds = torch.cat([x['pred'] for x in self.train_step_outputs])
        labels = torch.cat([x['labels'] for x in self.train_step_outputs])

        mae = torch.mean(torch.abs(preds - labels))
        mse = torch.mean((preds - labels) ** 2)
        rmse = torch.sqrt(mse)

        # MedAE (медиана абсолютной ошибки)
        medae = torch.median(torch.abs(preds - labels))

        # MAPE (средняя абсолютная процентная ошибка), избегаем деления на ноль
        mask = labels != 0
        if mask.sum() > 0:
            mape = 100.0 * torch.mean(torch.abs((labels[mask] - preds[mask]) / labels[mask]))
        else:
            mape = torch.tensor(0.0)

        # R²
        ss_res = torch.sum((labels - preds) ** 2)
        ss_tot = torch.sum((labels - labels.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)

        self.log('train_mae', mae, prog_bar=True)
        self.log('train_rmse', rmse)
        self.log('train_r2', r2)
        self.log('train_medae', medae)
        self.log('train_mape', mape)

        self.train_step_outputs.clear()
        
        with open('all_metrics.txt', 'a') as f:
            f.write('\n\n\n' + str({'train_mae': mae, 'train_rmse': rmse, 'train_r2': r2,
                             'train_medae': medae, 'train_mape': mape}))

    # ---------------------------------------------------------------
    # Чтение данных – убраны multilabel и num_classes
    # ---------------------------------------------------------------
    def reindex_data(self, data):
        new_subg = []
        for subg in data:
            new_subg.append([c + 1 for c in subg])
        return new_subg

    def read_data(self):
        
        self.networkx_graph = nx.read_edgelist(Path(config.PROJECT_ROOT) / self.graph_path)
        
        self.train_sub_G, self.train_sub_G_label, self.val_sub_G, \
            self.val_sub_G_label, self.test_sub_G, self.test_sub_G_label \
            = subgraph_utils.read_subgraphs(config.PROJECT_ROOT / self.subgraph_path)

        # Больше не нужна проверка на multilabel – метки всегда float
        # Оставляем self.is_regression для ясности
        self.is_regression = True
        self.num_classes = 1   # формально, но не используется моделью

        if 'subset_data' in self._hparams and self._hparams['subset_data']:
            print("****WARNING: SUBSETTING DATA*****")
            self.train_sub_G, self.train_sub_G_label, self.val_sub_G, \
                self.val_sub_G_label, self.test_sub_G, self.test_sub_G_label = \
                self.train_sub_G[0:self._hparams['batch_size']], self.train_sub_G_label[0:self._hparams['batch_size']], \
                self.val_sub_G[0:self._hparams['batch_size']], self.val_sub_G_label[0:self._hparams['batch_size']], \
                self.test_sub_G[0:self._hparams['batch_size']], self.test_sub_G_label[0:self._hparams['batch_size']]
            
        # В ноутбуке здесь стояло безусловное «ВРЕМЕННО: берём только 10 000 случайных
        # поездок для теста»: random.sample урезал train до 10 000 И перемешивал его.
        # Именно под этот размер был подогнан random_split(vec_dataset, [10000, 22391, 0]),
        # и вместе они разрывали соответствие «подграф ↔ поездка».
        # Теперь это опциональный гиперпараметр, по умолчанию выключенный:
        # train_subset_size: 10000 воспроизводит поведение ноутбука точь-в-точь.
        subset_size = self._hparams.get('train_subset_size')
        if subset_size:
            import random
            random.seed(self._hparams.get('seed', 12))
            indices = random.sample(range(len(self.train_sub_G)),
                                    min(int(subset_size), len(self.train_sub_G)))
            self.train_sub_G = [self.train_sub_G[i] for i in indices]
            self.train_sub_G_label = self.train_sub_G_label[indices]
            print(f'--- WARNING: train урезан до {len(self.train_sub_G)} подграфов '
                  f'и переупорядочен (train_subset_size) ---')

        # Перенумерация узлов с 1
        mapping = {n:int(n)+1 for n in self.networkx_graph.nodes()}
        self.networkx_graph = nx.relabel_nodes(self.networkx_graph, mapping)
        self.train_sub_G = self.reindex_data(self.train_sub_G)
        self.val_sub_G = self.reindex_data(self.val_sub_G)
        self.test_sub_G = self.reindex_data(self.test_sub_G)

        pretrained_node_embeds = torch.load(config.PROJECT_ROOT / self.embedding_path, torch.device('cpu'))
        self._hparams['node_embed_size'] = pretrained_node_embeds.shape[1]
        zeros = torch.zeros(1, pretrained_node_embeds.shape[1])
        embeds = torch.cat((zeros, pretrained_node_embeds), 0)
        self.node_embeddings = nn.Embedding.from_pretrained(embeds, freeze=self._hparams['freeze_node_embeds'], padding_idx=config.PAD_VALUE).to(self._device)

        print('--- Finished reading in data ---')

    # ---------------------------------------------------------------
    # Инициализация связных компонент и эмбеддингов (без изменений)
    # ---------------------------------------------------------------
    def initialize_cc_ids(self, subgraph_ids, max_components=None):
        # По умолчанию — значение из hparams (в ноутбуке было жёстко 25, а ключ
        # max_components в конфиге не читался вообще).
        if max_components is None:
            max_components = int(self._hparams.get('max_components', 25))
        n_subgraphs = len(subgraph_ids)
        cc_id_list = []
        for curr_subgraph_ids in subgraph_ids:
            subgraph = nx.subgraph(self.networkx_graph, curr_subgraph_ids)
            con_components = list(nx.connected_components(subgraph))
            # Сортируем по размеру и берём max_components крупнейших
            con_components.sort(key=len, reverse=True)
            con_components = con_components[:max_components]
            trimmed = [torch.LongTensor(list(cc)) for cc in con_components]
            cc_id_list.append(trimmed)

        max_n_cc = max([len(cc) for cc in cc_id_list])
        for cc_list in cc_id_list:
            while len(cc_list) < max_n_cc:
                cc_list.append(torch.LongTensor([config.PAD_VALUE]))

        all_pad_cc_ids = [cc for cc_list in cc_id_list for cc in cc_list]
        con_component_ids_pad = pad_sequence(all_pad_cc_ids, batch_first=True, padding_value=config.PAD_VALUE)
        reshaped_cc_ids_pad = con_component_ids_pad.view(n_subgraphs, max_n_cc, -1)
        return reshaped_cc_ids_pad

    def initialize_cc_embeddings(self, cc_id_list, aggregator='sum'):
        if aggregator == 'sum':
            return torch.sum(self.node_embeddings(cc_id_list.to(self._device)), dim=2)
        elif aggregator == 'max':
            return torch.max(self.node_embeddings(cc_id_list.to(self._device)), dim=2)[0]

    def initialize_channel_embeddings(self, cc_embeddings, trainable=False):
        if trainable:
            N_I_cc_embeds = Parameter(cc_embeddings.detach().clone())
            N_B_cc_embeds = Parameter(cc_embeddings.detach().clone())
            S_I_cc_embeds = Parameter(cc_embeddings.detach().clone())
            S_B_cc_embeds = Parameter(cc_embeddings.detach().clone())
            P_I_cc_embeds = Parameter(cc_embeddings.detach().clone())
            P_B_cc_embeds = Parameter(cc_embeddings.detach().clone())
        else:
            N_I_cc_embeds = cc_embeddings
            N_B_cc_embeds = cc_embeddings
            S_I_cc_embeds = cc_embeddings
            S_B_cc_embeds = cc_embeddings
            P_I_cc_embeds = cc_embeddings
            P_B_cc_embeds = cc_embeddings
        return (N_I_cc_embeds, N_B_cc_embeds, S_I_cc_embeds, S_B_cc_embeds, P_I_cc_embeds, P_B_cc_embeds)

    def init_all_embeddings(self, split='all', trainable=False):
        if split in ['all','train_val','train']:
            train_cc_embeddings = self.initialize_cc_embeddings(self.train_cc_ids, self._hparams['cc_aggregator'])
            self.train_N_I_cc_embed, self.train_N_B_cc_embed, self.train_S_I_cc_embed, \
                self.train_S_B_cc_embed, self.train_P_I_cc_embed, self.train_P_B_cc_embed \
                    = self.initialize_channel_embeddings(train_cc_embeddings, trainable)
        if split in ['all','train_val','val']:
            val_cc_embeddings = self.initialize_cc_embeddings(self.val_cc_ids, self._hparams['cc_aggregator'])
            self._register_channel_buffers('val', val_cc_embeddings)
        if split in ['all','test']:
            test_cc_embeddings = self.initialize_cc_embeddings(self.test_cc_ids, self._hparams['cc_aggregator'])
            self._register_channel_buffers('test', test_cc_embeddings)

    def _register_channel_buffers(self, split, cc_embeddings):
        '''Кладёт необучаемые таблицы каналов в буферы модуля.

        В ноутбуке они присваивались обычными тензорами, и .to(device) их не трогал:
        валидация на GPU падала с 'Expected all tensors to be on the same device'.
        Обучаемые train-таблицы остаются Parameter и переносятся сами.

        persistent=False — чтобы state_dict остался таким же, как у версии из
        ноутбука: таблицы пересоздаются из узловых эмбеддингов в prepare_data().
        '''
        embeds = self.initialize_channel_embeddings(cc_embeddings, trainable=False)
        for name, tensor in zip(('N_I', 'N_B', 'S_I', 'S_B', 'P_I', 'P_B'), embeds):
            buffer_name = f'{split}_{name}_cc_embed'
            value = tensor.detach().clone()
            if buffer_name in self._buffers:
                self._buffers[buffer_name] = value
            else:
                self.register_buffer(buffer_name, value, persistent=False)

    # ---------------------------------------------------------------
    # Остальные методы (border sets, similarities, dataloaders) остаются без изменений,
    # за исключением удаления упоминаний multilabel_binarizer, которые уже не нужны.
    # Ниже приведены только сигнатуры, полные тела не дублируются из-за объёма.
    # ---------------------------------------------------------------
    def initialize_border_sets(self, fname, cc_ids, radius, ego_graph_dict=None):
        '''
        Creates and saves to file a matrix containing the node ids in the k-hop border set of each CC for each subgraph
        The shape of the resulting matrix, which is padded to the max border set size, is (n_subgraphs, max_n_cc, max_border_set_sz)
        '''
        n_subgraphs, max_n_cc, _ = cc_ids.shape
        all_border_sets = []

        # for each component in each subgraph, calculate the k-hop node border of the connected component
        for s, subgraph in enumerate(cc_ids):
            border_sets = []
            for c, component in enumerate(subgraph):
                # radius specifies the size of the border set - i.e. the k number of hops away the node can be from any node in the component to be in the border set 
                component_border = subgraph_utils.get_component_border_neighborhood_set(self.networkx_graph, component, radius, ego_graph_dict)
                border_sets.append(component_border)
            all_border_sets.append(border_sets)

        #fill in matrix with padding
        max_border_set_len = max([len(s) for l in all_border_sets for s in l])
        border_set_matrix = torch.zeros((n_subgraphs, max_n_cc, max_border_set_len), dtype=torch.long).fill_(config.PAD_VALUE)
        for s, subgraph in enumerate(all_border_sets):
            for c,component in enumerate(subgraph):
                fill_len = max_border_set_len - len(component)
                border_set_matrix[s,c,:] = torch.cat([torch.LongTensor(list(component)),torch.LongTensor((fill_len)).fill_(config.PAD_VALUE)])
        
        # save border set to file 
        np.save(fname, border_set_matrix.cpu().numpy())
        return border_set_matrix # n_subgraphs, max_n_cc, max_border_set_sz

    def get_border_sets(self, split):
        '''
            Returns the node ids in the k-hop border of each subgraph (where k = neigh_sample_border_size) for the train, val, and test subgraphs
        '''

        # location where similarities are stored
        sim_path = config.PROJECT_ROOT / self.similarities_path
        # Каталог кэша создаём сами: initialize_border_sets делает np.save() по этому
        # пути, не создавая родительскую папку, и на датасете без similarities/ падало
        # с FileNotFoundError на файле, которого там и не должно было быть.
        sim_path.mkdir(parents=True, exist_ok=True)
        
        self.train_P_border = None
        self.val_P_border = None
        self.test_P_border = None

        # We need the border sets if we're using the neighborhood channel or if we're using the edit distance similarity function in the structure channel
        if self._hparams['use_neighborhood'] or (self._hparams['use_structure'] and self._hparams['structure_similarity_fn'] == 'edit_distance'):
            
            # load ego graphs dictionary
            ego_graph_path = config.PROJECT_ROOT / self.ego_graph_path
            if ego_graph_path.exists():
                with open(str(ego_graph_path), 'r') as f:
                    ego_graph_dict = json.load(f)
                ego_graph_dict = {int(key): value for key, value in ego_graph_dict.items()}
            else: ego_graph_dict = None

            # either load in the border sets from file or recompute the border sets
            # В имя кэша входит число подграфов сплита. В ноутбуке здесь был
            # захардкоженный суффикс '_10000' у train/val (размер тогдашней выборки),
            # из-за чего при другом размере датасета молча подхватывался чужой кэш
            # и падало уже в sample_neighborhood_anchor_patch на view() с несходящейся
            # формой. Теперь размер в ключе настоящий.
            def _neigh_path(split_name, n_subgraphs):
                return sim_path / (f'{self._hparams["neigh_sample_border_size"]}_'
                                   f'{config.PAD_VALUE}_{split_name}_border_set_'
                                   f'{n_subgraphs}.npy')

            train_neigh_path = _neigh_path('train', len(self.train_sub_G))
            val_neigh_path = _neigh_path('val', len(self.val_sub_G))
            test_neigh_path = _neigh_path('test', len(self.test_sub_G))
            if split == 'test':
                if test_neigh_path.exists() and not self._hparams['compute_similarities']:
                    self.test_N_border = torch.tensor(np.load(test_neigh_path, allow_pickle=True))
                else:
                    self.test_N_border = self.initialize_border_sets(test_neigh_path, self.test_cc_ids, self._hparams["neigh_sample_border_size"], ego_graph_dict)            
            elif split == 'train_val':
                if train_neigh_path.exists() and not self._hparams['compute_similarities']:
                    self.train_N_border = torch.tensor(np.load(train_neigh_path, allow_pickle=True))
                else:
                    self.train_N_border = self.initialize_border_sets(train_neigh_path, self.train_cc_ids,  self._hparams["neigh_sample_border_size"], ego_graph_dict)
                if val_neigh_path.exists() and not self._hparams['compute_similarities']:
                    self.val_N_border = torch.tensor(np.load(val_neigh_path, allow_pickle=True))
                else:
                    self.val_N_border = self.initialize_border_sets(val_neigh_path, self.val_cc_ids, self._hparams["neigh_sample_border_size"], ego_graph_dict)
         
        else: # otherwise, we can just set these to None
            self.train_N_border = None
            self.val_N_border = None
            self.test_N_border = None

##################################################
# Compute similarities between the anchor patches & the subgraphs

    def compute_shortest_path_similarities(self, fname, shortest_paths, cc_ids):
        '''
        Creates a similarity matrix with shape (n_subgraphs, max num cc, number of nodes in graph) that stores the shortest 
        path between each cc (for each subgraph) and all nodes in the graph. 
        '''

        print('---- Precomputing Shortest Path Similarities ----')
        n_subgraphs, max_n_cc, _ = cc_ids.shape
        n_nodes_in_graph = len(self.networkx_graph.nodes()) #get number of nodes in the underlying base graph

        cc_id_mask = (cc_ids[:,:,0] != config.PAD_VALUE)
        similarities = torch.zeros((n_subgraphs, max_n_cc, n_nodes_in_graph)) \
            .fill_(config.PAD_VALUE)
        
        #NOTE: could use multiprocessing to speed up this calculation
        for s, subgraph in enumerate(cc_ids):
            for c, component in enumerate(subgraph):
                non_padded_component = component[component != config.PAD_VALUE].cpu().numpy() #remove padding
                if len(non_padded_component) > 0:
                    # NOTE: indexing is off by 1 bc node ids are indexed starting at 1
                    similarities[s,c,:] = torch.tensor(np.min(shortest_paths[non_padded_component - 1,:], axis=0))

        
        # add padding (because each subgraph has variable # CC) & save to file
        if not fname.parent.exists(): fname.parent.mkdir(parents=True)
        print('---- Saving Shortest Path Similarities ----')
        similarities[~cc_id_mask] = config.PAD_VALUE 
        np.save(fname, similarities.cpu().numpy())

        return similarities

    def compute_structure_patch_similarities(self, degree_dict, fname, internal, cc_ids, sim_path, dataset_type, border_set=None):
        '''
        Calculate the similarity between the sampled anchor patches and the connected components

        The default structure similarity function is DTW over the patch and component degree sequences.

        Returns tensor of similarities of shape (n_subgraphs, max_n_cc, n anchor patches)
        '''

        print('---Computing Structure Patch Similarities---')
        n_anchors = self.structure_anchors.shape[0]
        n_subgraphs, max_n_cc, _ = cc_ids.shape
        cc_id_mask = (cc_ids[:,:,0] != config.PAD_VALUE)

        # the default structure similarity function is dynamic time warping (DTW) over the degree sequences of the anchor patches & connected components
        if self._hparams['structure_similarity_fn'] == 'dtw':

            # store the degree sequence for each anchor patch into a dict
            anchor_degree_seq_dict = {}
            for a, anchor_patch in enumerate(self.structure_anchors):
                anchor_degree_seq_dict[a] = gamma.get_degree_sequence(self.networkx_graph, anchor_patch, degree_dict, internal=internal)

            # store the degree sequence for each connected component into a dict
            component_degree_seq_dict = {}
            cc_ids_reshaped = cc_ids.view(n_subgraphs*max_n_cc, -1)
            for c, component in enumerate(cc_ids_reshaped):
                component_degree_seq_dict[c] = gamma.get_degree_sequence(self.networkx_graph, component, degree_dict, internal=internal)

            # to use multiprocessing to calculate the similarity, we first create a list of all of the inputs
            inputs = []
            for c in range(len(cc_ids_reshaped)):
                for a in range(len(self.structure_anchors)):
                    inputs.append((component_degree_seq_dict[c], anchor_degree_seq_dict[a]))
        
            # use starmap to calculate DTW between the anchor patches & connected components' degree sequences
            with multiprocessing.Pool(processes=self._hparams['n_processes']) as pool: 
                sims = pool.starmap(gamma.calc_dtw, inputs)

            # reshape similarities to a matrix of shape (n_subgraphs, max_n_cc, n anchor patches)
            similarities = torch.tensor(sims, dtype=torch.float).view(n_subgraphs, max_n_cc, -1)     

        else:
            # other structure similarity functions can be added here
            raise NotImplementedError
        
        # add padding & save to file
        print('---- Saving Similarities ----')
        if not fname.parent.exists(): fname.parent.mkdir(parents=True)
        similarities[~cc_id_mask] = config.PAD_VALUE
        np.save(fname, similarities.cpu().numpy())
        return similarities

    def get_similarities(self, split):
        '''
        For the N/P channels: precomputes the shortest paths between all connected components (for all subgraphs) and all nodes in the graph
        For the S channel: precomputes structure anchor patches & random walks as well as structure similarity calculations between the anchor patches and all connected components
        '''
        # path where similarities are stored
        sim_path = config.PROJECT_ROOT / self.similarities_path 
     
        # If we're using the position or neighborhood channels, we need to calculate the relevant shortest path similarities
        if self._hparams['use_position'] or self._hparams['use_neighborhood']:

            # read in precomputed shortest paths between all nodes in the graph
            pairwise_shortest_paths_path = config.PROJECT_ROOT / self.shortest_paths_path
            pairwise_shortest_paths = np.load(pairwise_shortest_paths_path, allow_pickle=True)

            # Read in precomputed similarities if they exist. If they don't, calculate them
            
            train_np_path = sim_path / (str(config.PAD_VALUE) + '_train_similarities.npy') 
            val_np_path = sim_path / (str(config.PAD_VALUE) + '_val_similarities.npy') 
            test_np_path = sim_path / (str(config.PAD_VALUE) + '_test_similarities.npy')

            if split == 'test':
                if test_np_path.exists() and not self._hparams['compute_similarities']:
                    print('--- Loading Position Similarities from File ---')
                    self.test_neigh_pos_similarities = torch.tensor(np.load(test_np_path, allow_pickle=True))#.to(self.device)
                else:
                    self.test_neigh_pos_similarities = self.compute_shortest_path_similarities(test_np_path, pairwise_shortest_paths, self.test_cc_ids)
            elif split == 'train_val':
                # if train_np_path.exists() and not self._hparams['compute_similarities']:
                #     print('--- Loading Train Position Similarities from File ---')
                #     self.train_neigh_pos_similarities = torch.tensor(np.load(train_np_path, allow_pickle=True))#.to(self.device)
                # else:
                #     self.train_neigh_pos_similarities = self.compute_shortest_path_similarities(train_np_path, pairwise_shortest_paths, self.train_cc_ids)

                if val_np_path.exists() and not self._hparams['compute_similarities']:
                    print('--- Loading Val Position Similarities from File ---')
                    self.val_neigh_pos_similarities = torch.tensor(np.load(val_np_path, allow_pickle=True))#.to(self.device)
                else:
                    self.val_neigh_pos_similarities = self.compute_shortest_path_similarities(val_np_path, pairwise_shortest_paths, self.val_cc_ids)
        else: # if we're only using the structure channel, we can just set these to None
            self.train_neigh_pos_similarities = None
            self.val_neigh_pos_similarities  = None
            self.test_neigh_pos_similarities = None
        
        if self._hparams['use_structure']:
    
            # load in degree dictionary {node id: degree}
            degree_path = config.PROJECT_ROOT / self.degree_dict_path
            if degree_path.exists():
                with open(str(degree_path), 'r') as f:
                    degree_dict = json.load(f)
                degree_dict = {int(key): value for key, value in degree_dict.items()}
            else: degree_dict = None

            # (1) sample structure anchor patches
            # sample walk len: length of the random walk used to sample the anchor patches
            # structure_patch_type: either 'triangular_random_walk' (default) or 'ego_graph'
            # MAX_SIM_EPOCHS: 
            struc_anchor_patches_path = sim_path / ('struc_patches_' + str(self._hparams['sample_walk_len']) +  '_' + self._hparams['structure_patch_type'] + '_' + str(self._hparams['max_sim_epochs']) + '.npy') 

            if struc_anchor_patches_path.exists() and not self._hparams['compute_similarities']:
                self.structure_anchors = torch.tensor(np.load(struc_anchor_patches_path, allow_pickle=True))
            else:
                self.structure_anchors = sample_structure_anchor_patches(self._hparams, self.networkx_graph, self._device, self._hparams['max_sim_epochs'])
                np.save(struc_anchor_patches_path, self.structure_anchors.cpu().numpy())

            # (2) perform internal and border random walks over sampled anchor patches

            #border
            bor_struc_patch_random_walks_path = sim_path / ('bor_struc_patch_random_walks_' + str(self._hparams['n_triangular_walks']) +  '_' + str(self._hparams['random_walk_len']) +  '_' + str(self._hparams['sample_walk_len']) +  '_' + self._hparams['structure_patch_type'] + '_' + str(self._hparams['max_sim_epochs']) + '.npy')

            if bor_struc_patch_random_walks_path.exists() and not self._hparams['compute_similarities']:
                self.bor_structure_anchor_random_walks = torch.tensor(np.load(bor_struc_patch_random_walks_path, allow_pickle=True))#.to(self.device)
            else:
                self.bor_structure_anchor_random_walks = perform_random_walks(self._hparams, self.networkx_graph, self.structure_anchors, inside=False)
                np.save(bor_struc_patch_random_walks_path, self.bor_structure_anchor_random_walks.cpu().numpy())

            #internal
            int_struc_patch_random_walks_path = sim_path / ('int_struc_patch_random_walks_' + str(self._hparams['n_triangular_walks']) +  '_' + str(self._hparams['random_walk_len']) +  '_' + str(self._hparams['sample_walk_len']) +  '_' + self._hparams['structure_patch_type'] + '_' + str(self._hparams['max_sim_epochs']) + '.npy') 

            if int_struc_patch_random_walks_path.exists() and not self._hparams['compute_similarities']:
                self.int_structure_anchor_random_walks = torch.tensor(np.load(int_struc_patch_random_walks_path, allow_pickle=True))#.to(self.device)
            else:
                self.int_structure_anchor_random_walks = perform_random_walks(self._hparams, self.networkx_graph, self.structure_anchors, inside=True)
                np.save(int_struc_patch_random_walks_path, self.int_structure_anchor_random_walks.cpu().numpy())


            # (3) calculate similarities between anchor patches and connected components

            # filenames where outputs will be stored
            struc_sim_type_fname = '_' + self._hparams['structure_similarity_fn']  if self._hparams['structure_similarity_fn'] != 'dtw' else '' #we only add info about the structure similarity function to the filename if it's not the default dtw
            train_int_struc_path = sim_path /  ('int_struc_' + str(self._hparams['sample_walk_len']) + '_' + self._hparams['structure_patch_type'] + '_' + str(self._hparams['max_sim_epochs'])  + '_'  + str(config.PAD_VALUE) +  struc_sim_type_fname + '_train_similarities.npy') 
            val_int_struc_path = sim_path / ('int_struc_' + str(self._hparams['sample_walk_len']) + '_'  + self._hparams['structure_patch_type'] + '_' + str(self._hparams['max_sim_epochs'])  + '_' + str(config.PAD_VALUE) + struc_sim_type_fname + '_val_similarities.npy')
            test_int_struc_path = sim_path / ('int_struc_' + str(self._hparams['sample_walk_len']) + '_'  + self._hparams['structure_patch_type'] + '_' + str(self._hparams['max_sim_epochs'])  + '_' + str(config.PAD_VALUE) + struc_sim_type_fname + '_test_similarities.npy')
            train_bor_struc_path = sim_path /  ('bor_struc_' + str(self._hparams['sample_walk_len']) + '_'  + self._hparams['structure_patch_type'] + '_' + str(self._hparams['max_sim_epochs'])  + '_' + str(config.PAD_VALUE) + struc_sim_type_fname + '_train_similarities.npy')
            val_bor_struc_path = sim_path / ('bor_struc_' + str(self._hparams['sample_walk_len']) + '_'  + self._hparams['structure_patch_type'] + '_' + str(self._hparams['max_sim_epochs']) + '_' + str(config.PAD_VALUE) + struc_sim_type_fname + '_val_similarities.npy')
            test_bor_struc_path = sim_path / ('bor_struc_' + str(self._hparams['sample_walk_len']) + '_'  + self._hparams['structure_patch_type'] + '_' + str(self._hparams['max_sim_epochs'])  + '_' + str(config.PAD_VALUE) + struc_sim_type_fname + '_test_similarities.npy')
            


            if split == 'test':
                if test_int_struc_path.exists() and not self._hparams['compute_similarities']:
                    print('--- Loading Test Structure Similarities from File ---', flush=True)
                    self.test_int_struc_similarities = torch.tensor(np.load(test_int_struc_path, allow_pickle=True))#.to(self.device)
                else:
                    self.test_int_struc_similarities = self.compute_structure_patch_similarities(degree_dict, test_int_struc_path, True, self.test_cc_ids, sim_path, 'test', self.test_N_border)

            elif split == 'train_val':
                if train_int_struc_path.exists() and not self._hparams['compute_similarities']:
                    print('--- Loading Train Structure Similarities from File ---', flush=True)
                    self.train_int_struc_similarities = torch.tensor(np.load(train_int_struc_path, allow_pickle=True))#.to(self.device)
                else:
                    self.train_int_struc_similarities = self.compute_structure_patch_similarities(degree_dict, train_int_struc_path, True, self.train_cc_ids, sim_path, 'train', self.train_N_border)

                if val_int_struc_path.exists() and not self._hparams['compute_similarities']:
                    print('--- Loading Val Structure Similarities from File ---', flush=True)
                    self.val_int_struc_similarities = torch.tensor(np.load(val_int_struc_path, allow_pickle=True))#.to(self.device)
                else:
                    self.val_int_struc_similarities = self.compute_structure_patch_similarities(degree_dict, val_int_struc_path, True, self.val_cc_ids, sim_path, 'val', self.val_N_border)

            print('Done computing internal structure similarities', flush=True)

            # read in structure similarities
            print('computing border structure sims')

            if split == 'test':
                if test_bor_struc_path.exists() and not self._hparams['compute_similarities']:
                    print('--- Loading Test Structure Similarities from File ---')
                    self.test_bor_struc_similarities = torch.tensor(np.load(test_bor_struc_path, allow_pickle=True))
                else:
                    self.test_bor_struc_similarities = self.compute_structure_patch_similarities(degree_dict, test_bor_struc_path, False, self.test_cc_ids, sim_path, 'test', self.test_N_border)

            if split == 'train_val':
                if train_bor_struc_path.exists() and not self._hparams['compute_similarities']:
                    print('--- Loading Train Structure Similarities from File ---')
                    self.train_bor_struc_similarities = torch.tensor(np.load(train_bor_struc_path, allow_pickle=True))
                else:
                    self.train_bor_struc_similarities = self.compute_structure_patch_similarities(degree_dict, train_bor_struc_path, False, self.train_cc_ids, sim_path,'train', self.train_N_border)

                if val_bor_struc_path.exists() and not self._hparams['compute_similarities']:
                    print('--- Loading Val Structure Similarities from File ---')
                    self.val_bor_struc_similarities = torch.tensor(np.load(val_bor_struc_path, allow_pickle=True))
                else:
                    self.val_bor_struc_similarities = self.compute_structure_patch_similarities(degree_dict, val_bor_struc_path, False, self.val_cc_ids, sim_path, 'val', self.val_N_border)
            print('Done computing border structure similarities')

            
        else: # if we're not using the structure channel, we can just set these to None
            self.structure_anchors = None
            self.train_int_struc_similarities = None
            self.val_int_struc_similarities = None
            self.test_int_struc_similarities = None
            self.train_bor_struc_similarities = None
            self.val_bor_struc_similarities = None
            self.test_bor_struc_similarities = None

##################################################
# Prepare data

    def prepare_test_data(self):
        '''
        Same as prepare_data, but for test dataset
        '''
        
        print('--- Started Preparing Test Data ---')
        self.test_cc_ids = self.initialize_cc_ids(self.test_sub_G)

        print('--- Initialize embeddings ---')
        self.init_all_embeddings(split = 'test', trainable = self._hparams['trainable_cc'])

        print('--- Getting Border Sets ---')
        self.get_border_sets(split='test')

        # print('--- Getting Similarities ---')
        # self.get_similarities(split='test')

        print('--- Initializing Anchor Patches ---')
        # note that we don't need to initialize border position & structure anchor patches because those are shared 
        if self._hparams['use_neighborhood']: 
            self.anchors_neigh_int, self.anchors_neigh_border = init_anchors_neighborhood('test', \
                 self._hparams, self.networkx_graph, self._device, None, None, \
                     self.test_cc_ids, None, None, self.test_N_border)
        else: self.anchors_neigh_int, self.anchors_neigh_border = None, None
        if self._hparams['use_position']: 
            self.anchors_pos_int = init_anchors_pos_int('test', self._hparams, self.networkx_graph, self._device, self.train_sub_G, self.val_sub_G, self.test_sub_G) 
        else: self.anchors_pos_int = None

        print('--- Finished Preparing Test Data ---')
    
    def prepare_data(self):
        '''
        Initialize connected components, precomputed similarity calculations, and anchor patches
        '''
        print('--- Started Preparing Data ---', flush=True)

        # Intialize connected component matrix (n_subgraphs, max_n_cc, max_len_cc)
        self.train_cc_ids = self.initialize_cc_ids(self.train_sub_G)
        self.val_cc_ids = self.initialize_cc_ids(self.val_sub_G)

        # initialize embeddings for each cc
        # 'trainable_cc' flag determines whether the cc embeddings are trainable
        print('--- Initializing CC Embeddings ---', flush=True)
        self.init_all_embeddings(split = 'train_val', trainable = self._hparams['trainable_cc'])

        # Initialize border sets for each cc
        print('--- Initializing CC Border Sets ---', flush=True)
        self.get_border_sets(split='train_val')

        # # calculate similarities 
        # print('--- Getting Similarities ---', flush=True)
        # self.get_similarities(split='train_val')

        # Initialize neighborhood, position, and structure anchor patches
        print('--- Initializing Anchor Patches ---', flush=True)
        if self._hparams['use_neighborhood']: 
            self.anchors_neigh_int, self.anchors_neigh_border = init_anchors_neighborhood('train_val', \
                 self._hparams, self.networkx_graph, self._device, self.train_cc_ids, self.val_cc_ids, \
                     None, self.train_N_border, self.val_N_border, None) # we pass in None for the test_N_border
        else: self.anchors_neigh_int, self.anchors_neigh_border = None, None
        if self._hparams['use_position']: 
            self.anchors_pos_int = init_anchors_pos_int('train_val', self._hparams, self.networkx_graph, self._device, self.train_sub_G, self.val_sub_G, self.test_sub_G) 
            self.anchors_pos_ext = init_anchors_pos_ext(self._hparams, self.networkx_graph, self._device)
        else: self.anchors_pos_int, self.anchors_pos_ext = None, None
        if self._hparams['use_structure']:
            # pass in precomputed sampled structure anchor patches and random walks from which to further subsample
            self.anchors_structure = init_anchors_structure(self._hparams,  self.structure_anchors, self.int_structure_anchor_random_walks, self.bor_structure_anchor_random_walks) 
        else: self.anchors_structure = None

        print('--- Finished Preparing Data ---', flush=True)

##################################################
# Data loaders

    def _pad_collate(self, batch):
        '''
        Stacks all examples in the batch to be in shape (batch_sz, ..., ...) 
        & trims padding from border sets & connected component tensors, which were originally 
        padded to the max length across the whole dataset, not the batch
        '''
        subgraph_ids, con_component_ids, N_border, NP_sim, I_S_sim, B_S_sim, idx, labels = zip(*batch)
        # subgraph_ids: (batch_sz, n_nodes_in_subgraph)
        # con_component_ids: (batch_sz, n_con_components, n_nodes_in_cc)
        # con_component_embeds: (batch_sz, n_con_components, hidden_dim)

        # pad subgraph ids in batch to be of shape (batch_sz, max_subgraph_len)
        subgraph_ids_pad = pad_sequence(subgraph_ids, batch_first=True, padding_value=config.PAD_VALUE) 
        
        # stack similarity matrics
        if None in NP_sim: NP_sim = None
        else: NP_sim = torch.stack(NP_sim)
        if None in I_S_sim: I_S_sim = None
        else: I_S_sim = torch.stack(I_S_sim)
        if None in B_S_sim: B_S_sim = None
        else: B_S_sim = torch.stack(B_S_sim)

        # stack and trim the matrix of nodes in each component's border
        if None in N_border: N_border_trimmed = None
        else: 
            N_border = torch.stack(N_border)
            # Trim neighbor border to only be as big as needed for the batch. 
            # This is necessary because the matrix was padded to the max length across all components, not just for the batch
            batch_sz, max_n_cc, _ = N_border.shape
            N_border_reshaped = N_border.view(batch_sz*max_n_cc, -1)
            ind = (torch.sum(torch.abs(N_border_reshaped), dim=0) != 0)
            N_border_trimmed = N_border_reshaped[:,ind].view(batch_sz, max_n_cc, -1)

        
        labels = torch.stack(labels).squeeze() # (batch_sz, 1)
        idx = torch.stack(idx)
        cc_ids = torch.stack(con_component_ids)
        
        # Trim connected component ids to only be as big as needed for the batch 
        batch_sz, max_n_cc, _ = cc_ids.shape
        cc_ids_reshaped = cc_ids.view(batch_sz*max_n_cc, -1)
        ind = (torch.sum(torch.abs(cc_ids_reshaped), dim=0) != 0)
        cc_ids_trimmed = cc_ids_reshaped[:,ind].view(batch_sz, max_n_cc, -1)
        
        return {'subgraph_ids': subgraph_ids_pad, 'cc_ids': cc_ids_trimmed, 'N_border': N_border_trimmed, \
            'NP_sim': NP_sim, 'I_S_sim':I_S_sim, 'B_S_sim':B_S_sim, \
            'subgraph_idx': idx, 'label':labels}

    def train_dataloader(self):
        # dataset = SubgraphDataset(self.train_sub_G, self.train_sub_G_label, self.train_cc_ids, \
        #     self.train_N_border, self.train_neigh_pos_similarities, self.train_int_struc_similarities, \
        #         self.train_bor_struc_similarities, self.is_regression, None)   # multilabel_binarizer игнорируется
        
        from ..subgraph_dataset import SubgraphDataset  # ленивый импорт: см. шапку
        dataset = SubgraphDataset(
            self.train_sub_G,
            self.train_sub_G_label,
            self.train_cc_ids,
            self.train_N_border,
            self.shortest_paths,          # ← теперь передаём матрицу кратчайших путей
            multilabel=self.is_regression,
            multilabel_binarizer=None,
        )
        drop_last = self._hparams['batch_size'] <= len(self.train_sub_G)
        loader = DataLoader(dataset, batch_size=self._hparams['batch_size'], shuffle=True, collate_fn=self._pad_collate, drop_last=drop_last, num_workers=7,)
        return loader

    def val_dataloader(self):
        # dataset = SubgraphDataset(self.val_sub_G, self.val_sub_G_label, self.val_cc_ids, \
        #     self.val_N_border, self.val_neigh_pos_similarities, self.val_int_struc_similarities, \
        #         self.val_bor_struc_similarities, self.is_regression, None)
        from ..subgraph_dataset import SubgraphDataset  # ленивый импорт: см. шапку
        dataset = SubgraphDataset(
            self.val_sub_G,
            self.val_sub_G_label,
            self.val_cc_ids,
            self.val_N_border,
            self.shortest_paths,          # ← теперь передаём матрицу кратчайших путей
            multilabel=self.is_regression,
            multilabel_binarizer=None,
        )
        loader = DataLoader(dataset, batch_size=self._hparams['batch_size'], shuffle=False, collate_fn=self._pad_collate, num_workers=7,)
        return loader

    def test_dataloader(self):
        self.prepare_test_data()
        # dataset = SubgraphDataset(self.test_sub_G, self.test_sub_G_label, self.test_cc_ids, \
        #     self.test_N_border, self.test_neigh_pos_similarities, self.test_int_struc_similarities, \
        #         self.test_bor_struc_similarities, self.is_regression, None)
        from ..subgraph_dataset import SubgraphDataset  # ленивый импорт: см. шапку
        dataset = SubgraphDataset(
            self.test_sub_G,
            self.test_sub_G_label,
            self.test_cc_ids,
            self.test_N_border,
            self.shortest_paths,          # ← теперь передаём матрицу кратчайших путей
            multilabel=self.is_regression,
            multilabel_binarizer=None,
        )
        loader = DataLoader(dataset, batch_size=self._hparams['batch_size'], shuffle=False, collate_fn=self._pad_collate, num_workers=7,)
        return loader

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self._hparams['learning_rate'])
        return optimizer

    # def backward(self, trainer, loss, optimizer, optimizer_idx): 
    #     loss.backward(retain_graph=True)


# Имя, под которым энкодер подключается в GIF-TTE.
SubGNNEncoder = SubGNN
