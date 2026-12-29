#!/usr/bin/env python3
"""Unified ThermoPro architecture: Stage-1 ThermoProEq encoder and Stage-2 ThermoPro predictor."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from thermopro.graph_layers import (
    AlloyInteractionEncoder,
    LeanEdgeMPNN,
    ElementProcessCrossAttention,
)


class EdgeBiasedGraphLayer(nn.Module):
    """Pre-LN Multi-Head Self-Attention with pairwise physical edge biases (algebraically factorized exact readout)."""
    def __init__(self, d_model: int, edge_dim: int, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, n_heads * 2),
            nn.SiLU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.edge_val = nn.Linear(edge_dim, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, edge_attr, mask):
        B, N, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        eb = self.edge_bias(edge_attr).permute(0, 3, 1, 2)
        attn = attn + eb
        attn = attn.masked_fill((~mask).unsqueeze(1).unsqueeze(2), -1e9)
        w = self.drop(F.softmax(attn, dim=-1))

        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, N, D)
        w_mean = w.mean(dim=1)
        e_agg = torch.einsum("bij,bije->bie", w_mean, edge_attr)
        ev_out = F.linear(e_agg, self.edge_val.weight) + w_mean.sum(dim=-1, keepdim=True) * self.edge_val.bias
        out = out + ev_out * 0.25

        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * mask.unsqueeze(-1).float()


class ThermoCrossBlock(nn.Module):
    """Temperature-Query Cross-Attention over Element Interaction States."""
    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.08):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv, kv_mask):
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        out, _ = self.cross(qn, kvn, kvn, key_padding_mask=(~kv_mask), need_weights=False)
        q = q + self.drop(out)
        q = q + self.ffn(self.norm_ff(q))
        return q


class LengthInvariantTrajectoryEncoder(nn.Module):
    """Strictly length-invariant edge-conditioned trajectory encoder (ZERO unnormalized step sums!)."""
    def __init__(self, n_step_types: int, proc_node_dim: int, proc_edge_dim: int, hidden_dim: int = 64, dropout: float = 0.16, flat_mode: bool = False):
        super().__init__()
        self.flat_mode = flat_mode
        self.step_emb = nn.Embedding(n_step_types + 1, 24)
        self.node_in = nn.Sequential(nn.Linear(proc_node_dim + 24, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        if not flat_mode:
            self.g1 = LeanEdgeMPNN(hidden_dim, proc_edge_dim, dropout)
            self.causal_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
            self.gru_norm = nn.LayerNorm(hidden_dim)
        self.attn = nn.Linear(hidden_dim, 1)
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())

    def forward(self, step_ids, proc_x, proc_ea, proc_adj, proc_mask, proc_len, step_extra=None):
        B = step_ids.size(0)
        pm_f = proc_mask.float().unsqueeze(-1)
        h = self.node_in(torch.cat([self.step_emb(step_ids), proc_x], dim=-1)) * pm_f
        if step_extra is not None:
            h = (h + step_extra) * pm_f
        if not self.flat_mode:
            h = self.g1(h, proc_ea, proc_adj, proc_mask)
            self.causal_gru.flatten_parameters()
            g_out, _ = self.causal_gru(h)
            h = self.gru_norm(h + g_out) * pm_f
            z_term = h[torch.arange(B, device=h.device), (proc_len - 1).clamp(min=0)]
        else:
            z_term = h.sum(dim=1) / pm_f.sum(dim=1).clamp(min=1.0)

        pw = F.softmax(self.attn(h).squeeze(-1).masked_fill(~proc_mask, -1e9), dim=-1) * proc_mask.float()
        z_attn = torch.einsum("bn,bnd->bd", pw, h)
        z_mean = h.sum(dim=1) / pm_f.sum(dim=1).clamp(min=1.0)
        z_proc = self.fuse(torch.cat([z_attn, z_term, z_mean], dim=-1))
        return h, z_proc


class BatchEnsLinear(nn.Module):
    """Parameter-efficient Rank-1 BatchEnsemble (TabM) linear layer across K=16 implicit sub-models."""
    def __init__(self, in_f: int, out_f: int, k: int = 16):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(k, in_f) + torch.randn(k, in_f) * 0.10)
        self.s = nn.Parameter(torch.ones(k, out_f) + torch.randn(k, out_f) * 0.10)
        self.bias = nn.Parameter(torch.zeros(k, out_f))

    def forward(self, x):
        # x: [B, K, in_f]
        return torch.einsum("bki,oi->bko", x * self.r.unsqueeze(0), self.weight) * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class ThermoNet_v6(nn.Module):
    """Stage-1 Thermodynamic Foundation Model (3,369,742 params), pretrained on 61,768 real PyCalphad trajectories."""
    def __init__(
        self,
        comp_node_dim: int,
        comp_edge_dim: int,
        global_comp_dim: int,
        d_model: int = 224,
        n_comp_layers: int = 4,
        n_thermo_layers: int = 2,
        n_heads: int = 8,
        el_emb_dim: int = 32,
        n_phase_channels: int = 8,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_phase_channels = n_phase_channels
        self.el_emb = nn.Embedding(96, el_emb_dim)
        nn.init.normal_(self.el_emb.weight, mean=0.0, std=0.12)

        self.node_in = nn.Sequential(
            nn.Linear(comp_node_dim + el_emb_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.comp_layers = nn.ModuleList([
            EdgeBiasedGraphLayer(d_model, comp_edge_dim, n_heads=n_heads, dropout=dropout)
            for _ in range(n_comp_layers)
        ])
        self.global_proj = nn.Sequential(
            nn.Linear(global_comp_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.chem_fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        freqs = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0]) * math.pi
        self.register_buffer("t_freqs", freqs)
        t_in_dim = 3 + 2 * len(freqs)
        self.t_embed = nn.Sequential(
            nn.Linear(t_in_dim + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.thermo_blocks = nn.ModuleList([
            ThermoCrossBlock(d_model, n_heads=n_heads, dropout=dropout)
            for _ in range(n_thermo_layers)
        ])
        self.thermo_norm = nn.LayerNorm(d_model)
        self.phase_head = nn.Linear(d_model, n_phase_channels)
        self.gm_head = nn.Linear(d_model, 1)
        self.thermo_lat_proj = nn.Sequential(nn.Linear(d_model, 128), nn.LayerNorm(128), nn.GELU())

        self.crit_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 5),
        )

    def encode_chemistry(self, comp_x, comp_edge_attr, comp_mask, global_comp, el_drop_p: float = 0.0):
        z_ids = (comp_x[:, :, 2] * 100.0).round().long().clamp(0, 95)
        e_id = self.el_emb(z_ids)
        if self.training and el_drop_p > 0.0:
            dm = (torch.rand(z_ids.shape, device=z_ids.device) > el_drop_p).float().unsqueeze(-1)
            e_id = e_id * dm
        h = self.node_in(torch.cat([comp_x, e_id], dim=-1)) * comp_mask.unsqueeze(-1).float()
        for layer in self.comp_layers:
            h = layer(h, comp_edge_attr, comp_mask)

        c_w = comp_x[:, :, 0].clamp(min=0.0) * comp_mask.float()
        c_w = c_w / c_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        z_w = torch.sum(h * c_w.unsqueeze(-1), dim=1)
        z_max = h.masked_fill(~comp_mask.unsqueeze(-1), -1e4).max(dim=1).values
        z_g = self.global_proj(torch.tanh(global_comp))
        z_chem = self.chem_fuse(torch.cat([z_w, z_max, z_g], dim=-1))
        return h, z_chem, c_w

    def query_temperatures(self, h_el, z_chem, comp_mask, T_K, T_m_K):
        t_norm = (T_K / 2000.0).clamp(0.05, 2.0)
        t_hom = (T_K / T_m_K.unsqueeze(1).clamp(min=400.0)).clamp(0.05, 1.8)
        t_log = torch.log(T_K.clamp(min=50.0) / 300.0)
        ang = t_norm.unsqueeze(-1) * self.t_freqs.view(1, 1, -1)
        t_feat = torch.cat([t_norm.unsqueeze(-1), t_hom.unsqueeze(-1), t_log.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1)
        q = self.t_embed(torch.cat([t_feat, z_chem.unsqueeze(1).expand(-1, T_K.size(1), -1)], dim=-1))
        for blk in self.thermo_blocks:
            q = blk(q, h_el, comp_mask)
        q = self.thermo_norm(q)
        phase_logits = self.phase_head(q)
        phase_probs = F.softmax(phase_logits, dim=-1)
        gm_pred = self.gm_head(q).squeeze(-1) * 100.0
        z_thermo = self.thermo_lat_proj(q)
        return phase_logits, phase_probs, gm_pred, z_thermo

    def predict_critical(self, z_chem):
        raw = self.crit_head(z_chem)
        t_sol = 2000.0 * F.softplus(raw[:, 0] + 0.5)
        t_liq = t_sol + 500.0 * F.softplus(raw[:, 1] - 1.0)
        # V11 physical ordering guarantee: solid-state solvus & matrix transus NEVER exceed solidus!
        t_solvus = t_sol * torch.sigmoid(raw[:, 2] + 0.5)
        t_matrix = t_sol * torch.sigmoid(raw[:, 3] + 0.5)
        f_ppt_max = torch.sigmoid(raw[:, 4])
        return torch.stack([t_sol, t_liq, t_solvus, t_matrix, f_ppt_max], dim=-1)

    def forward(self, comp_x, comp_edge_attr, comp_mask, global_comp, T_K, T_m_K, el_drop_p: float = 0.0):
        h_el, z_chem, c_w = self.encode_chemistry(comp_x, comp_edge_attr, comp_mask, global_comp, el_drop_p=el_drop_p)
        phase_logits, phase_probs, gm_pred, z_thermo = self.query_temperatures(h_el, z_chem, comp_mask, T_K, T_m_K)
        crit = self.predict_critical(z_chem)
        return {
            "h_el": h_el, "z_chem": z_chem, "c_w": c_w,
            "phase_logits": phase_logits, "phase_probs": phase_probs,
            "gm_pred": gm_pred, "z_thermo": z_thermo, "crit": crit,
        }


class AlloyProGFM_v6(nn.Module):
    """
    Unified Alloy-ProGFM v6 (ThermoProGFM):
    Stage-1 ThermoNet_v6 (3.37M, 61.8K PyCalphad) + Stage-2 K=16 Rank-1 BatchEnsemble over Bounded PLE+Fourier
    + Zero-Init Gated Dual-Graph Process Encoder + Zero-Init Gated ThermoNet Physics Adapter
    + Chemistry-Gated Residual MoE (K=6) + Confidence-Gated CALPHAD-Anchored Thermal Softening
    + Honest Unfrozen Multi-Metal Hall-Petch (c_HP in [1.0, 15.0], ZERO anchor!) + Hard UTS >= YS.
    """
    def __init__(
        self,
        comp_node_dim: int,
        comp_edge_dim: int,
        global_comp_dim: int,
        n_step_types: int,
        proc_node_dim: int,
        proc_edge_dim: int,
        test_ctx_dim: int,
        n_phase_classes: int = 5,
        phys_rt_dim: int = 1200,
        d_model: int = 256,
        d_graph: int = 64,
        thermo_d_model: int = 224,
        k_ens: int = 16,
        n_experts: int = 6,
        el_emb_dim: int = 16,
        dropout: float = 0.22,
        t_tr_hi: float = 1000.0,
        t_tr_lo: float = -200.0,
        use_thermo_pretrain: bool = True,
        use_traj_transformer: bool = True,
        use_phys_plr: bool = True,
        use_moe: bool = True,
        use_phys_constraint: bool = True,
        use_constitutive_decomp: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.k_ens = k_ens
        self.n_experts = n_experts if use_moe else 1
        self.n_phase_classes = n_phase_classes
        self.phys_rt_dim = phys_rt_dim
        self.use_thermo_pretrain = use_thermo_pretrain
        self.use_traj_transformer = use_traj_transformer
        self.use_phys_plr = use_phys_plr and (phys_rt_dim > 0)
        self.use_moe = use_moe
        self.use_phys_constraint = use_phys_constraint
        self.use_constitutive_decomp = use_constitutive_decomp

        self.register_buffer("t_tr_hi", torch.tensor(float(t_tr_hi)))
        self.register_buffer("t_tr_lo", torch.tensor(float(t_tr_lo)))

        # Stage-1 Frozen Thermodynamic Foundation Backbone (3.37M params)
        self.thermo_net = ThermoNet_v6(
            comp_node_dim=comp_node_dim,
            comp_edge_dim=comp_edge_dim,
            global_comp_dim=global_comp_dim,
            d_model=thermo_d_model,
            n_comp_layers=4,
            n_thermo_layers=2,
            n_heads=8,
            dropout=0.0,
        )

        # 1. Lean Dual-Graph Relational Backbone (Composition Graph + Length-Invariant Process Graph + CrossAttn)
        self.el_emb = nn.Embedding(96, el_emb_dim)
        nn.init.normal_(self.el_emb.weight, mean=0.0, std=0.14)
        self.comp_encoder = AlloyInteractionEncoder(
            comp_node_dim + el_emb_dim, comp_edge_dim, global_comp_dim, hidden_dim=d_graph, dropout=dropout * 0.7
        )
        self.proc_encoder = LengthInvariantTrajectoryEncoder(
            n_step_types, proc_node_dim, proc_edge_dim, hidden_dim=d_graph, dropout=dropout * 0.7, flat_mode=(not use_traj_transformer)
        )
        if use_thermo_pretrain:
            self.th_step_to_g = nn.Sequential(nn.Linear(20, d_graph), nn.LayerNorm(d_graph), nn.SiLU())
            self.th_step_g_gate = nn.Parameter(torch.tensor(0.25))
        self.cross_attn = ElementProcessCrossAttention(d_graph, n_heads=4, dropout=dropout * 0.7)
        self.graph_to_d = nn.Sequential(
            nn.Linear(d_graph * 3, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout * 0.5)
        )
        self.graph_res_gate = nn.Parameter(torch.tensor(0.15 if self.use_phys_plr else 1.0))

        # 2. Primary K=16 Rank-1 BatchEnsemble (TabM) Trunk over Bounded PLE-8 + Linear + Fixed-Fourier(0.5, 1.0)
        if self.use_phys_plr:
            self.fc1 = BatchEnsLinear(phys_rt_dim, d_model, k=k_ens)
        else:
            self.fc1 = BatchEnsLinear(d_model, d_model, k=k_ens)
        self.ln1 = nn.LayerNorm(d_model)
        self.fc2 = BatchEnsLinear(d_model, d_model, k=k_ens)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc3 = BatchEnsLinear(d_model, d_model, k=k_ens)
        self.ln3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        # 3. Zero-Init Gated Explicit Stage-1 ThermoPro-Eq Physics Residual Adapter (53 physical phase & critical features!)
        #    Never dilutes Layer 1; smoothly opens where CALPHAD thermodynamics reduces error!
        if use_thermo_pretrain:
            self.th_phys_adapter = nn.Sequential(
                nn.Linear(53, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(dropout * 0.7), nn.Linear(96, d_model)
            )
            nn.init.zeros_(self.th_phys_adapter[-1].weight)
            nn.init.zeros_(self.th_phys_adapter[-1].bias)
            self.th_adapter_gate = nn.Parameter(torch.tensor(0.30))

        # 4. Zero-Init Chemistry-Gated Residual MoE (K=6) over shared physics-latent representation
        self.moe_gate = nn.Sequential(nn.Linear(d_graph + global_comp_dim, 64), nn.SiLU(), nn.Linear(64, self.n_experts))
        self.expert_delta = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, 48), nn.SiLU(), nn.Dropout(dropout * 0.5), nn.Linear(48, 4))
            for _ in range(self.n_experts)
        ])
        for ed in self.expert_delta:
            nn.init.zeros_(ed[-1].weight)
            nn.init.zeros_(ed[-1].bias)

        # 5. Microstructure Heads (Phase + Grain Size)
        self.phase_head = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, n_phase_classes))
        self.hp_head = BatchEnsLinear(d_model, 1, k=k_ens)
        nn.init.zeros_(self.hp_head.weight)
        nn.init.constant_(self.hp_head.bias, -0.75)

        # 6. Target-Dedicated Mechanical Heads (decouples YS / dSigma_WH / EL / HV gradients while preserving hard UTS >= YS!)
        self.ys_head = BatchEnsLinear(d_model, 1, k=k_ens)
        self.duts_head = BatchEnsLinear(d_model, 1, k=k_ens)
        self.el_head = BatchEnsLinear(d_model, 1, k=k_ens)
        self.hv_head = nn.Linear(d_model, 1)
        self.lv_head = BatchEnsLinear(d_model, 3, k=k_ens)
        nn.init.zeros_(self.lv_head.weight)
        nn.init.constant_(self.lv_head.bias, -1.2)

        # 7. HONEST WIDE-RANGE DATA-DRIVEN Multi-Metal Hall-Petch: c_HP in [1.0, 15.0], ZERO anchor!
        self.c_hp_head = nn.Sequential(nn.Linear(d_graph + n_phase_classes, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.c_hp_head[-1].weight)
        nn.init.constant_(self.c_hp_head[-1].bias, -0.55)

        # 8. Smooth Confidence-Gated CALPHAD-Anchored Thermal Constitutive Head
        th_in_d = d_model + n_phase_classes + (5 if use_thermo_pretrain else 0)
        self.th_phys_h = nn.Sequential(nn.Linear(th_in_d, 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.th_phys_h[-1].weight)
        with torch.no_grad():
            self.th_phys_h[-1].bias.copy_(torch.tensor([-0.15, -0.18, -0.30]))

        self.th_res_h = nn.Sequential(
            nn.Linear(d_model + test_ctx_dim + (5 if use_thermo_pretrain else 0), 96),
            nn.LayerNorm(96), nn.SiLU(), nn.Dropout(dropout * 0.5), nn.Linear(96, 2),
        )
        nn.init.zeros_(self.th_res_h[-1].weight)
        nn.init.zeros_(self.th_res_h[-1].bias)
        self.ppt_alpha = nn.Parameter(torch.tensor(0.0))

    def load_pretrained_thermo(self, ckpt_path: str, strict: bool = True):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        self.thermo_net.load_state_dict(sd, strict=strict)

    @torch.no_grad()
    def compute_thermo_features(self, batch):
        self.thermo_net.eval()
        cx, cea, cmask, gc = batch["comp_x"], batch["comp_edge_attr"], batch["comp_mask"], batch["global_comp"]
        px, tctx = batch["proc_x"], batch["test_ctx"]
        pmask, plen = batch["proc_mask"], batch["proc_len"]
        B, L, _ = px.shape

        h_el_th, z_chem_th, _ = self.thermo_net.encode_chemistry(cx, cea, cmask, gc, el_drop_p=0.0)
        T_m_K = (gc[:, 8] * 3000.0).clamp(600.0, 3800.0)
        # V11 P0-3 fix: NEVER query missing-temperature steps (e.g. MELT_CAST/HOT_WORK/QUENCH_COOL w/o T)
        # out-of-domain at 298.15 K! Clamp valid equilibrium queries to Stage-1 lower bound (>=350 K)
        # and strictly zero-mask equilibrium phase features on steps where temp_known == 0.
        has_T = (px[:, :, 1] > 0.5).float()
        step_T_raw = (px[:, :, 0] * 1000.0 + 273.15).clamp(77.0, 2600.0)
        step_T_K = has_T * step_T_raw.clamp(350.0, 2600.0) + (1.0 - has_T) * 350.0
        test_T_K = (tctx[:, 0] * 1000.0 + 273.15).clamp(350.0, 2200.0).unsqueeze(1)
        rt_T_K = torch.full((B, 1), 350.0, device=px.device, dtype=px.dtype)

        all_T_K = torch.cat([step_T_K, test_T_K, rt_T_K], dim=1)
        _, pf_all, gm_all, _ = self.thermo_net.query_temperatures(h_el_th, z_chem_th, cmask, all_T_K, T_m_K)
        crit = self.thermo_net.predict_critical(z_chem_th)
        t_sol, t_liq, t_solvus, t_mat, f_ppt_max = crit.unbind(dim=-1)

        has_T_u = has_T.unsqueeze(-1)
        pf_steps = pf_all[:, :L, :] * has_T_u
        gm_steps = (gm_all[:, :L] / 100.0).clamp(-3.0, 3.0).unsqueeze(-1) * has_T_u
        # Compute phase transitions strictly between consecutive temperature-known steps
        pf_prev = torch.cat([pf_steps[:, :1, :], pf_steps[:, :-1, :]], dim=1)
        has_T_prev = torch.cat([has_T_u[:, :1, :], has_T_u[:, :-1, :]], dim=1)
        df_steps = (pf_steps - pf_prev) * (has_T_u * has_T_prev)

        tm_u = T_m_K.unsqueeze(1)
        dT_sv = (((step_T_K - t_solvus.unsqueeze(1)) / tm_u).clamp(-1.5, 1.5).unsqueeze(-1)) * has_T_u
        dT_so = (((t_sol.unsqueeze(1) - step_T_K) / tm_u).clamp(-1.0, 1.5).unsqueeze(-1)) * has_T_u
        dT_mt = (((step_T_K - t_mat.unsqueeze(1)) / tm_u).clamp(-1.5, 1.5).unsqueeze(-1)) * has_T_u
        step_phys = torch.cat([pf_steps, df_steps, dT_sv, dT_so, dT_mt, gm_steps], dim=-1)

        f_ppt_test = pf_all[:, L, 4:8].sum(dim=-1)
        f_ppt_rt = pf_all[:, L + 1, 4:8].sum(dim=-1)
        ppt_loss = (f_ppt_rt - f_ppt_test).clamp(min=0.0, max=0.8)
        crit_norm = torch.stack([t_sol / 2000.0, (t_liq - t_sol) / 400.0, t_solvus / 2000.0, t_mat / 2000.0, f_ppt_max], dim=-1)

        pm_T = (pmask.float() * has_T).unsqueeze(-1)
        has_any_T = (pm_T.sum(dim=1) > 0.5).float()
        th_mean = (step_phys * pm_T).sum(dim=1) / pm_T.sum(dim=1).clamp(min=1.0)
        # Last temperature-known step (not a missing-T quench/cast step!)
        step_pos = torch.arange(L, device=px.device).unsqueeze(0).expand(B, L)
        valid_pos = torch.where((pmask & (has_T > 0.5)), step_pos, torch.full_like(step_pos, -1))
        last_t_i = valid_pos.max(dim=1).values.clamp(min=0).view(-1, 1, 1).expand(-1, 1, 20)
        th_last = step_phys.gather(1, last_t_i).squeeze(1) * has_any_T
        th_max_pf = (step_phys[:, :, :8] * pm_T).max(dim=1).values * has_any_T
        th_summary = torch.cat([torch.tanh(crit_norm), th_mean, th_last, th_max_pf], dim=-1)  # 53 dims
        return {
            "th_crit": crit, "th_crit_norm": crit_norm,
            "th_step_phys": step_phys, "th_ppt_loss": ppt_loss, "th_summary": th_summary,
        }

    def forward(self, batch, return_latent: bool = False, aug: bool = False, intervene_hp=None):
        cx, cea, cadj, cmask, gc = batch["comp_x"], batch["comp_edge_attr"], batch["comp_adj"], batch["comp_mask"], batch["global_comp"]
        px, pea, padj, pmask, plen = batch["proc_x"], batch["proc_edge_attr"], batch["proc_adj"], batch["proc_mask"], batch["proc_len"]
        tctx = batch["test_ctx"]
        B, L, _ = px.shape
        t_c = tctx[:, 0] * 1000.0

        if aug and self.training:
            cx = cx.clone()
            cx[:, :, 0] = (cx[:, :, 0] + torch.randn_like(cx[:, :, 0]) * 0.002).clamp(min=0.0)
            px = px.clone()
            px[:, :, :6] = px[:, :, :6] + torch.randn_like(px[:, :, :6]) * 0.004

        if self.use_thermo_pretrain:
            th = batch if "th_summary" in batch else self.compute_thermo_features(batch)
            crit = th["th_crit"]
            crit_norm = th["th_crit_norm"]
        else:
            th, crit, crit_norm = None, None, None

        # 1. Dual-Graph Relational Branch
        z_ids = (batch["comp_x"][:, :, 2] * 100.0).round().long().clamp(0, 95)
        e_id = self.el_emb(z_ids)
        if self.training:
            e_id = e_id * (torch.rand(z_ids.shape, device=z_ids.device) > 0.06).float().unsqueeze(-1)
        h_el, z_chem_g, c_l = self.comp_encoder(torch.cat([cx, e_id], dim=-1), cea, cadj, cmask, gc)

        step_ex = None
        if self.use_thermo_pretrain:
            step_ex = torch.tanh(self.th_step_g_gate) * self.th_step_to_g(th["th_step_phys"][:, :L, :])
        h_proc, z_proc_g = self.proc_encoder(batch["proc_step_ids"], px, pea, padj, pmask, plen, step_extra=step_ex)
        z_cross_g, _ = self.cross_attn(h_el, cmask, c_l, h_proc, pmask, return_attn=False)
        z_graph = self.graph_to_d(torch.cat([z_chem_g, z_proc_g, z_cross_g], dim=-1))  # [B, d_model]

        # 2. Primary K=16 Rank-1 BatchEnsemble (TabM) Backbone
        if self.use_phys_plr:
            x_pr = batch["phys_rt"] if "phys_rt" in batch else torch.zeros((B, self.phys_rt_dim), device=cx.device, dtype=cx.dtype)
            if aug and self.training:
                x_pr = x_pr + torch.randn_like(x_pr) * 0.02
            h = self.drop(F.silu(self.ln1(self.fc1(x_pr.unsqueeze(1).expand(-1, self.k_ens, -1)))))
            h = h + torch.tanh(self.graph_res_gate) * z_graph.unsqueeze(1)
        else:
            h = self.drop(F.silu(self.ln1(self.fc1(z_graph.unsqueeze(1).expand(-1, self.k_ens, -1)))))

        # Inject Stage-1 ThermoPro-Eq explicit physics via zero-init gated residual adapter!
        if self.use_thermo_pretrain:
            z_th_ad = self.th_phys_adapter(th["th_summary"])  # [B, d_model]
            h = h + torch.tanh(self.th_adapter_gate) * z_th_ad.unsqueeze(1)

        h = h + self.drop(F.silu(self.ln2(self.fc2(h))))
        h = h + self.drop(F.silu(self.ln3(self.fc3(h))))
        h_mean = h.mean(dim=1)  # [B, d_model]

        # 3. Microstructure Heads (Phase + Grain Size)
        phase_logits = self.phase_head(h_mean)
        phase_probs = F.softmax(phase_logits, dim=-1)
        hp_k = intervene_hp.unsqueeze(1).expand(-1, self.k_ens) if intervene_hp is not None else self.hp_head(h).squeeze(-1).clamp(-1.8, 0.45)

        # 4. Target-Dedicated Heads + Zero-Init Chemistry-Gated Residual MoE (K=6)
        gate_w = F.softmax(self.moe_gate(torch.cat([z_chem_g, gc], dim=-1)), dim=-1)
        if self.use_moe and self.n_experts > 1:
            exp_d = torch.stack([self.expert_delta[k](h_mean) for k in range(self.n_experts)], dim=1)
            moe_d = torch.sum(gate_w.unsqueeze(-1) * exp_d, dim=1).unsqueeze(1)  # [B, 1, 4]
        else:
            moe_d = torch.zeros((B, 1, 4), device=cx.device, dtype=cx.dtype)

        ys_raw = self.ys_head(h).squeeze(-1) + moe_d[:, :, 0]
        duts_raw = self.duts_head(h).squeeze(-1) + moe_d[:, :, 1]
        el_raw = self.el_head(h).squeeze(-1) + moe_d[:, :, 2]
        hv_pred = 300.0 * F.softplus(self.hv_head(h_mean).squeeze(-1) + moe_d[:, 0, 3])
        lv_k = self.lv_head(h).clamp(-4.0, 4.0)

        # 5. HONEST WIDE-RANGE DATA-DRIVEN Hall-Petch Law: c_HP in [1.0, 15.0], ZERO anchor!
        g_bar_gpa = (gc[:, 6] * 150.0).clamp(12.0, 180.0)
        sqrt_b_nm = torch.sqrt(0.2 * (gc[:, 9] * 2.0).clamp(1.0, 2.0))
        c_hp = 1.0 + 14.0 * torch.sigmoid(self.c_hp_head(torch.cat([z_chem_g, phase_probs], dim=-1)).squeeze(-1))
        k_hp = c_hp * g_bar_gpa * sqrt_b_nm

        sigma_mp_k = F.softplus(ys_raw * 350.0 + 600.0, beta=0.025) + 10.0
        d_inv_sqrt_k = torch.pow(10.0, hp_k).clamp(0.03, 1.50)
        if self.use_constitutive_decomp:
            sigma_rt_k = (sigma_mp_k + k_hp.unsqueeze(1) * (d_inv_sqrt_k - 0.178)).clamp(min=10.0)
        else:
            sigma_rt_k = sigma_mp_k

        # 6. Smooth Confidence-Gated CALPHAD-Anchored Thermal Constitutive Law (ZERO manual suite switch!)
        g_hi = torch.sigmoid(6.0 * (self.t_tr_hi - t_c) / 90.0)
        g_lo = torch.sigmoid(6.0 * (t_c - self.t_tr_lo) / 90.0)
        g_data = (g_hi * g_lo)  # [B] ~1 inside training T range, ->0 strictly outside (e.g. Suite 4D!)

        th_in = torch.cat([h_mean, phase_probs, torch.tanh(crit_norm)], dim=-1) if self.use_thermo_pretrain else torch.cat([h_mean, phase_probs], dim=-1)
        tho = self.th_phys_h(th_in)
        beta_net = 3.0 + 6.5 * torch.sigmoid(tho[:, 0])
        tau_c_net = 0.24 + 0.42 * torch.sigmoid(tho[:, 1])
        alpha_cryo = 0.8 + 3.6 * torch.sigmoid(tho[:, 2])

        # CALPHAD-anchored physical baseline softening onset tau_c0 (higher for precipitate-hardened Ni/HEA alloys!)
        if self.use_thermo_pretrain and crit_norm is not None:
            sv_ratio = (crit_norm[:, 2] / crit_norm[:, 0].clamp(min=0.25)).clamp(0.2, 1.0)
            f_ppt = crit_norm[:, 4].clamp(0.0, 1.0)
            tau_c0 = (0.41 + 0.08 * f_ppt * sv_ratio).clamp(0.38, 0.50)
        else:
            tau_c0 = torch.full_like(tau_c_net, 0.43)

        beta = 5.5 + g_data * (beta_net - 5.5)
        tau_c = tau_c0 + g_data * (tau_c_net - tau_c0)

        tau_hot = tctx[:, 2].clamp(min=0.0)
        tau_cryo = tctx[:, 3].clamp(min=0.0)

        if self.use_constitutive_decomp:
            psi_lat = (1.0 + torch.exp(-beta * tau_c)) / (1.0 + torch.exp(beta * (tau_hot - tau_c)))
            if self.use_thermo_pretrain and th is not None and "th_ppt_loss" in th:
                psi_ppt = torch.exp(-F.softplus(self.ppt_alpha) * 0.35 * g_data * th["th_ppt_loss"])
            else:
                psi_ppt = torch.ones_like(psi_lat)
            psi_cryo = torch.exp((alpha_cryo * tau_cryo).clamp(max=0.75))

            res_in = torch.cat([h_mean, torch.tanh(tctx), torch.tanh(crit_norm)], dim=-1) if self.use_thermo_pretrain else torch.cat([h_mean, torch.tanh(tctx)], dim=-1)
            res_th = self.th_res_h(res_in)
            non_rt = ((t_c - 25.0).abs() / 80.0).clamp(0.0, 1.0)
            psi_res = torch.exp(torch.tanh(res_th[:, 0]) * 0.65 * g_data * non_rt)
            psi_hot = (psi_lat * psi_ppt * psi_res).clamp(0.04, 1.85)
            el_mod = 0.5 * torch.tanh(res_th[:, 1]) * g_data
        else:
            psi_lat = torch.ones_like(tau_hot)
            psi_hot = torch.ones_like(tau_hot)
            psi_cryo = torch.ones_like(tau_hot)
            el_mod = torch.zeros_like(tau_hot)

        ys_k = (sigma_rt_k * (psi_hot * psi_cryo).unsqueeze(1)).clamp(min=10.0)
        if self.use_phys_constraint:
            uts_k = ys_k + (250.0 * F.softplus(duts_raw)) * psi_lat.unsqueeze(1)
        else:
            uts_k = F.softplus(duts_raw * 350.0 + 700.0, beta=0.025) + 10.0
        el_k = 20.0 * F.softplus(el_raw + el_mod.unsqueeze(1))

        out = {
            "ys": ys_k.mean(dim=1),
            "uts": uts_k.mean(dim=1),
            "el": el_k.mean(dim=1),
            "hv": hv_pred,
            "ys_k": ys_k,
            "uts_k": uts_k,
            "el_k": el_k,
            "hp_k": hp_k,
            "lv_k": lv_k,
            "ys_logvar": lv_k[:, :, 0].mean(dim=1),
            "uts_logvar": lv_k[:, :, 1].mean(dim=1),
            "el_logvar": lv_k[:, :, 2].mean(dim=1),
            "phase_logits": phase_logits,
            "hp": hp_k.mean(dim=1),
            "k_hp": k_hp,
            "c_hp": c_hp,
            "psi_hot": psi_hot,
            "tau_c": tau_c,
            "moe_gate": gate_w,
            "thermo_crit": crit,
        }
        if return_latent:
            out["latent"] = h_mean
        return out

# Public model aliases and convenience loader
class ThermoProEq(ThermoNet_v6):
    """Stage-1 carbide-resolved equilibrium phase encoder (3.37M parameters)."""

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu"):
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        sd = ckpt["state_dict"]
        d_model = sd["node_in.0.weight"].shape[0]
        el_emb_dim = sd["el_emb.weight"].shape[1]
        comp_node_dim = sd["node_in.0.weight"].shape[1] - el_emb_dim
        comp_edge_dim = sd["comp_layers.0.edge_bias.0.weight"].shape[1]
        global_comp_dim = sd["global_proj.0.weight"].shape[1]
        model = cls(
            comp_node_dim=comp_node_dim,
            comp_edge_dim=comp_edge_dim,
            global_comp_dim=global_comp_dim,
            d_model=d_model,
            el_emb_dim=el_emb_dim,
        )
        model.load_state_dict(sd)
        model.eval()
        return model, ckpt


ThermoPro = AlloyProGFM_v6
