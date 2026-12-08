"""GIF-TTE with late fusion and a gated log-time prediction."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = ('N_I', 'N_B', 'S_I', 'S_B', 'P_I', 'P_B')


class _CpuAnchorLookup:
    """Index a CPU anchor table with a CUDA batch index, then transfer the slice.

    The supplied SubGNN intentionally stores all precomputed per-subgraph anchor
    tables on CPU, while its trainable component tables live with the model on
    CUDA.  Both paths receive the same ``subgraph_idx``.  This adapter preserves
    that original storage policy without changing any SubGNN source file.
    """

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, index):
        target_device = index.device if isinstance(index, torch.Tensor) else None
        if isinstance(index, torch.Tensor) and index.device.type != 'cpu':
            index = index.detach().cpu()
        selected = self.tensor[index]
        if target_device is not None and target_device.type != 'cpu':
            selected = selected.to(target_device, non_blocking=True)
        return selected


def _adapt_subgnn_anchor_tables(subgnn: nn.Module, device: torch.device) -> None:
    """Install lightweight lookups around CPU tables created by SubGNN."""
    for attribute in ('anchors_neigh_int', 'anchors_neigh_border', 'anchors_pos_int'):
        table = getattr(subgnn, attribute, None)
        if table is None:
            continue
        for layers in table.values():
            for layer, value in list(layers.items()):
                if isinstance(value, torch.Tensor) and value.device.type == 'cpu':
                    layers[layer] = _CpuAnchorLookup(value)

    # External position and structure anchors are global/small rather than
    # per-subgraph tables, so keeping them on the active device is inexpensive.
    position_external = getattr(subgnn, 'anchors_pos_ext', None)
    if position_external is not None:
        for layer, value in list(position_external.items()):
            if isinstance(value, torch.Tensor) and value.device != device:
                position_external[layer] = value.to(device)
    structure = getattr(subgnn, 'anchors_structure', None)
    if structure is not None:
        for layer, values in list(structure.items()):
            structure[layer] = tuple(
                value.to(device) if isinstance(value, torch.Tensor) else value
                for value in values)


def position_encoding(length: int, d_model: int, device: torch.device,
                      dtype: torch.dtype = torch.float32) -> torch.Tensor:
    positions = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    freq = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) *
                     (-math.log(10000.0) / d_model))
    angles = positions * freq
    enc = torch.zeros(length, d_model, device=device, dtype=torch.float32)
    enc[:, 0::2] = angles.sin()
    enc[:, 1::2] = angles.cos()[:, :enc[:, 1::2].shape[1]]
    return enc.to(dtype=dtype)


class GIFTTEExactSubGNN(nn.Module):
    """Fuse the trajectory encoder with a map Transformer and blend two time estimates."""

    def __init__(
        self, subgnn: nn.Module, visual_dim: int, trip_dim: int, step_dim: int,
        d_model: int, nhead: int, layers: int, dropout: float, step_loss_weight: float,
        max_len: int, huber_delta: float, sec_weight: float, road_attr_dim: int,
        modality_dropout: float, ffn_mult: int, use_graph: bool, use_map: bool,
        duplicated_road_length: tuple[int, int] | None = None,
    ):
        super().__init__()
        if not hasattr(subgnn, 'encode_subgraph') or not hasattr(subgnn, 'out_dim'):
            raise TypeError('Required: exact supplied SubGNN with encode_subgraph() and out_dim')
        if d_model % nhead:
            raise ValueError('d_model must be divisible by nhead')
        self.subgnn = subgnn
        self.huber_delta = float(huber_delta)
        self.sec_weight = float(sec_weight)
        self.modality_dropout = float(modality_dropout)
        self.route_summary_dim = 4
        if trip_dim != 5 + self.route_summary_dim:
            raise ValueError('Expected five shared features and four graph features')
        self.duplicated_road_length = duplicated_road_length
        if duplicated_road_length is not None:
            step_dim -= 1
        self.route_proj = nn.Sequential(nn.Linear(subgnn.out_dim, d_model), nn.LayerNorm(d_model))
        self.visual_proj = nn.Sequential(nn.Linear(visual_dim, d_model), nn.GELU(),
                                         nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.road_attr_proj = nn.Sequential(nn.Linear(road_attr_dim, 32), nn.GELU())
        self.step_proj = nn.Sequential(nn.Linear(step_dim + 32, d_model),
                                      nn.GELU(), nn.LayerNorm(d_model))
        self.step_rnn = nn.GRU(d_model, d_model // 2, batch_first=True, bidirectional=True)
        self.trip_proj = nn.Sequential(nn.Linear(trip_dim, d_model), nn.GELU(),
                                      nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.time_embedding = nn.Embedding(168, d_model)
        self.type_embedding = nn.Embedding(4, d_model)
        self.film = nn.Linear(2 * d_model, 2 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.pool_query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.pool_query, std=.02)
        self.pool_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                        dim_feedforward=int(ffn_mult)*d_model, dropout=dropout, batch_first=True,
                        activation='gelu', norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers,
                                                   enable_nested_tensor=False)
        map_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=int(ffn_mult) * d_model,
            dropout=dropout, batch_first=True, activation='gelu', norm_first=True,
        )
        self.map_encoder = nn.TransformerEncoder(map_layer, num_layers=max(1, layers - 1),
                                                 enable_nested_tensor=False)
        self.map_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.map_cls, std=.02)
        self.map_norm = nn.LayerNorm(d_model)
        self.late_proj = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model//2), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d_model//2, 1))
        self.step_head = nn.Sequential(nn.Linear(d_model, d_model//4), nn.GELU(),
                                       nn.Linear(d_model//4, 1))
        self.blend_gate = nn.Linear(d_model, 1)
        self.step_loss_weight = float(step_loss_weight)
        self.register_buffer(
            'position_table',
            position_encoding(int(max_len), d_model, torch.device('cpu')),
            persistent=False,
        )
        self.register_buffer('road_attr_table', None, persistent=False)
        self.register_buffer('speed_bias', torch.zeros(()), persistent=False)
        self.register_buffer('sec_scale', torch.ones(()), persistent=False)
        self.use_graph, self.use_map = bool(use_graph), bool(use_map)
        if not (self.use_graph or self.use_map):
            raise ValueError('use_graph и use_map не могут быть выключены одновременно')
        if not self.use_graph:
            for module in (self.subgnn, self.route_proj, self.step_proj, self.step_rnn, self.road_attr_proj):
                module.requires_grad_(False)
        if not self.use_map:
            for m in (self.visual_proj, self.map_encoder, self.map_norm):
                for p in m.parameters():
                    p.requires_grad_(False)
            self.map_cls.requires_grad_(False)
        else:
            self.visual_step_proj = nn.Linear(4, d_model)
            self.visual_turn_proj = nn.Linear(2, d_model)
            for projection in (self.visual_step_proj, self.visual_turn_proj):
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)

    def set_tables(self, road_attr, speed_bias, sec_scale):
        """Set the inputs and calibration constants for one city."""
        device = self.position_table.device
        if road_attr is not None:
            self.road_attr_table = torch.as_tensor(road_attr, dtype=torch.float32, device=device)
        self.speed_bias = torch.as_tensor(speed_bias, dtype=torch.float32, device=device)
        self.sec_scale = torch.as_tensor(sec_scale, dtype=torch.float32, device=device)

    def graph_embedding(self, batch, split: str):
        gb = batch['graph']
        device = next(self.subgnn.parameters()).device
        _adapt_subgnn_anchor_tables(self.subgnn, device)
        from src.giftte.anchor_sims import push_batch_anchors
        push_batch_anchors(self.subgnn, split, gb['NP_sim'])
        channel_tables = {}
        for name in CHANNELS:
            attr = f'{split}_{name}_cc_embed'
            if not hasattr(self.subgnn, attr):
                raise RuntimeError(f'SubGNN missing {attr}: call prepare_data(), and '
                                   'prepare_test_data() before testing; do not call '
                                   'prepare_test_data() before training is complete.')
            tensor = getattr(self.subgnn, attr)
            channel_tables[name] = tensor.to(device) if tensor is not None else None
        kwargs = dict(dataset_type=split,
            N_I_cc_embed=channel_tables['N_I'], N_B_cc_embed=channel_tables['N_B'],
            S_I_cc_embed=channel_tables['S_I'], S_B_cc_embed=channel_tables['S_B'],
            P_I_cc_embed=channel_tables['P_I'], P_B_cc_embed=channel_tables['P_B'],
            subgraph_ids=gb['subgraph_ids'], cc_ids=gb['cc_ids'],
            subgraph_idx=gb['subgraph_idx'], NP_sim=gb['NP_sim'],
            I_S_sim=gb.get('I_S_sim'), B_S_sim=gb.get('B_S_sim'))
        return self.subgnn.encode_subgraph(**kwargs)

    def _hour_of_week(self, calendar):
        tau = 2 * math.pi
        hour = torch.remainder(torch.atan2(calendar[:, 0], calendar[:, 1]), tau) / tau * 24
        day = torch.remainder(torch.atan2(calendar[:, 2], calendar[:, 3]), tau) / tau * 7
        return (day.round().long() % 7) * 24 + hour.floor().long().clamp(0, 23)

    def forward(self, batch, split='train'):
        visual = batch.get('seq')
        if visual is not None and not torch.is_autocast_enabled():
            visual = visual.float()
        shared = batch['shared_features']
        graph_inputs = batch['graph'] if self.use_graph else None
        B, L = shared.size(0), batch['sequence_size']
        route_summary = (graph_inputs['route_summary'] if self.use_graph else
                         shared.new_zeros(B, self.route_summary_dim))
        trip_features = torch.cat((shared[:, :1], route_summary, shared[:, 1:]), dim=-1)
        lengths = batch['lengths'].view(-1).long().clamp(min=1, max=L)
        step_mask = torch.arange(L, device=lengths.device)[None, :] < lengths[:, None]
        route = self.route_proj(self.graph_embedding(batch, split)) if self.use_graph else None
        trip = self.trip_proj(trip_features)
        if route is None:  # только изображения: SubGNN не вызывается, вместо эмбеддинга маршрута нули
            route = torch.zeros(B, trip.size(-1), device=trip.device, dtype=trip.dtype)
        trip = trip + self.time_embedding(self._hour_of_week(shared[:, 1:5])).to(trip.dtype)
        image = self.visual_proj(visual) if self.use_map else torch.zeros_like(trip[:, None, :1])
        map_summary = None
        if self.use_map:
            image = image + self.visual_step_proj(batch['visual_steps']).to(image.dtype)
            map_summary = self.visual_turn_proj(batch['visual_turns'])[:, None, :]
        if self.training and self.modality_dropout > 0:
            # Случайно выключаем карту или граф у всей поездки: ветки не должны
            # подменять друг друга, и один источник не забивает остальные.
            keep_map = (torch.rand(B, 1, 1, device=image.device) >= self.modality_dropout)
            keep_route = (torch.rand(B, 1, device=image.device) >= self.modality_dropout)
            image = image * keep_map.to(image.dtype)
            if map_summary is not None:
                map_summary = map_summary * keep_map.to(map_summary.dtype)
            route = route * keep_route.to(route.dtype)
        if graph_inputs is None:
            steps = image.new_zeros(B, L, trip.size(-1))
        else:
            step_features = graph_inputs['step_features']
            if self.duplicated_road_length is not None:
                step_col, _ = self.duplicated_road_length
                step_features = torch.cat((step_features[..., :step_col],
                                           step_features[..., step_col + 1:]), dim=-1)
            road_attributes = self.road_attr_proj(self.road_attr_table[graph_inputs['road_ids']].to(image.dtype))
            parts = [step_features.to(image.dtype), road_attributes]
            steps = self.step_proj(torch.cat(parts, dim=-1))
            packed = nn.utils.rnn.pack_padded_sequence(steps.float(), lengths.cpu(), batch_first=True,
                                                       enforce_sorted=False)
            output, _ = self.step_rnn(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=L)
            steps = steps + output.to(steps.dtype)
        gamma, beta = self.film(torch.cat([route, trip], dim=-1)).chunk(2, dim=-1)
        steps = steps * (1 + gamma[:, None, :]) + beta[:, None, :]
        # dtype должен совпадать с autocast-выходом, иначе FP32 encoding повышает
        # всю последовательность обратно до FP32 перед Transformer.
        if L <= self.position_table.size(0):
            pos = self.position_table[:L].to(device=steps.device, dtype=steps.dtype)
        else:
            pos = position_encoding(L, steps.size(-1), steps.device, steps.dtype)
        steps = steps + pos[None, :, :]
        map_tokens = None
        if self.use_map:
            map_tokens = image + pos[None, :, :] + self.type_embedding.weight[3]
        trip = trip + self.type_embedding.weight[0]
        route = route + self.type_embedding.weight[1]
        steps = steps + self.type_embedding.weight[2]
        x = torch.cat([trip[:, None, :], route[:, None, :], steps], dim=1)
        mask = torch.cat([torch.ones(B, 2, device=x.device, dtype=torch.bool), step_mask], dim=1)
        encoded = self.norm(self.transformer(x, src_key_padding_mask=~mask))
        step_tokens = encoded[:, 2:2 + L]
        query = self.pool_query.expand(B, -1, -1).to(encoded.dtype)
        pooled = self.pool_attn(query, encoded, encoded, key_padding_mask=~mask,
                                need_weights=False)[0].squeeze(1)
        if self.use_map:
            cls = self.map_cls.expand(B, -1, -1).to(map_tokens.dtype)
            cls = cls + map_summary.to(cls.dtype)
            m = torch.cat([cls, map_tokens], dim=1)
            m_mask = torch.cat([torch.ones(B, 1, device=m.device, dtype=torch.bool), step_mask], dim=1)
            map_pooled = self.map_norm(self.map_encoder(m, src_key_padding_mask=~m_mask))[:, 0]
        else:
            map_pooled = torch.zeros_like(pooled)
        pooled = self.late_proj(torch.cat([pooled, map_pooled.to(pooled.dtype)], dim=-1))
        interval_sec = F.softplus(self.step_head(step_tokens).squeeze(-1))
        intervals = step_mask.clone()
        intervals[:, 0] = False
        interval_sec = interval_sec * intervals
        direct = self.head(pooled).squeeze(-1)
        length_based_log_time = trip_features[:, 0] + self.speed_bias + direct.float()
        summed_log_time = torch.log1p(interval_sec.float().sum(dim=-1))
        gate = torch.sigmoid(self.blend_gate(pooled)).squeeze(-1).float()
        log_time = gate * length_based_log_time + (1 - gate) * summed_log_time
        return {'pred_log': log_time,
                'pred_sec': torch.expm1(log_time.float().clamp(0, getattr(self, 'max_log', 10.2))),
                'segment_seconds': interval_sec, 'sum_seconds': interval_sec.sum(dim=-1),
                'step_mask': intervals, 'gate': gate}

    def compute_loss(self, batch, output):
        target = batch['y_sec'].view(-1).float()
        # Редукции loss оставляем в FP32 даже при AMP.
        pred_log = output['pred_log'].float()
        target_log = torch.log1p(target)
        loss = F.huber_loss(pred_log, target_log, delta=self.huber_delta)
        if self.sec_weight:
            pred_s = torch.expm1(pred_log.clamp(0, getattr(self, 'max_log', 10.2))) / self.sec_scale
            loss = loss + self.sec_weight * F.smooth_l1_loss(pred_s, target / self.sec_scale)
        if self.step_loss_weight:
            mask = output['step_mask']
            # Intervals are labels only; they are never used as inputs.
            step_target = batch['delta_sec'][mask]
            if step_target.numel():
                loss = loss + self.step_loss_weight * F.smooth_l1_loss(
                    torch.log1p(output['segment_seconds'][mask].float()),
                    torch.log1p(step_target))
        return loss
