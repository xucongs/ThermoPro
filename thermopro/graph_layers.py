#!/usr/bin/env python3
"""Element-interaction and process-trajectory graph message-passing layers."""


import torch
import torch.nn as nn
import torch.nn.functional as F


class LeanEdgeMPNN(nn.Module):
    """Compact, high-signal residual edge-conditioned attention MPNN over dense masked graphs."""
    def __init__(self, hidden_dim: int = 80, edge_dim: int = 8, dropout: float = 0.18):
        super().__init__()
        self.lin_src = nn.Linear(hidden_dim, hidden_dim)
        self.lin_dst = nn.Linear(hidden_dim, hidden_dim)
        self.lin_e = nn.Linear(edge_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim, hidden_dim)
        self.attn = nn.Linear(hidden_dim, 1)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x, ea, adj, mask):
        m_ij = F.silu(self.lin_dst(x).unsqueeze(2) + self.lin_src(x).unsqueeze(1) + self.lin_e(ea))
        w_ij = self.attn(m_ij).squeeze(-1).masked_fill(~adj, -1e9)
        alpha = F.softmax(w_ij, dim=2) * adj.float()
        msg = (alpha.unsqueeze(-1) * torch.sigmoid(self.gate(m_ij)) * m_ij).sum(dim=2)
        h = self.norm1(x + self.drop(msg))
        return self.norm2(h + self.ffn(h)) * mask.float().unsqueeze(-1)


class AlloyInteractionEncoder(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, global_dim: int, hidden_dim: int = 80, dropout: float = 0.18):
        super().__init__()
        self.node_in = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.g1 = LeanEdgeMPNN(hidden_dim, edge_dim, dropout)
        self.g2 = LeanEdgeMPNN(hidden_dim, edge_dim, dropout)
        self.trace_gate = nn.Sequential(nn.Linear(hidden_dim + 2, hidden_dim), nn.Sigmoid())
        self.global_proj = nn.Sequential(
            nn.Linear(global_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, comp_x, comp_ea, comp_adj, comp_mask, global_comp):
        h = self.node_in(comp_x) * comp_mask.float().unsqueeze(-1)
        h = self.g1(h, comp_ea, comp_adj, comp_mask)
        h = self.g2(h, comp_ea, comp_adj, comp_mask)

        c_f = comp_x[:, :, 0]
        c_l = comp_x[:, :, 1]
        z_stoich = torch.einsum("bn,bnd->bd", c_f, h)
        z_std = torch.sqrt(torch.einsum("bn,bnd->bd", c_f, (h - z_stoich.unsqueeze(1)) ** 2) + 1e-6)
        g_tr = self.trace_gate(torch.cat([h, c_f.unsqueeze(-1), c_l.unsqueeze(-1)], dim=-1))
        z_trace = torch.einsum("bn,bnd->bd", c_l, g_tr * h)
        z_max = h.masked_fill(~comp_mask.unsqueeze(-1), -1e9).max(dim=1).values
        z_glob = self.global_proj(global_comp)
        z_comp = self.fuse(torch.cat([z_stoich, z_std, z_trace, z_max, z_glob], dim=-1))
        return h, z_comp, c_l


class ThermalTrajectoryEncoder(nn.Module):
    def __init__(self, n_step_types: int, proc_node_dim: int, proc_edge_dim: int, hidden_dim: int = 80, dropout: float = 0.18, flat_mode: bool = False):
        super().__init__()
        self.flat_mode = flat_mode
        self.step_emb = nn.Embedding(n_step_types + 1, 32)
        self.node_in = nn.Sequential(nn.Linear(proc_node_dim + 32, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        if not flat_mode:
            self.g1 = LeanEdgeMPNN(hidden_dim, proc_edge_dim, dropout)
            self.causal_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
            self.gru_norm = nn.LayerNorm(hidden_dim)
        self.attn = nn.Linear(hidden_dim, 1)
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())

    def forward(self, step_ids, proc_x, proc_ea, proc_adj, proc_mask, proc_len):
        B = step_ids.size(0)
        h = self.node_in(torch.cat([self.step_emb(step_ids), proc_x], dim=-1)) * proc_mask.float().unsqueeze(-1)
        if not self.flat_mode:
            h = self.g1(h, proc_ea, proc_adj, proc_mask)
            self.causal_gru.flatten_parameters()
            g_out, _ = self.causal_gru(h)
            h = self.gru_norm(h + g_out) * proc_mask.float().unsqueeze(-1)
            z_term = h[torch.arange(B, device=h.device), (proc_len - 1).clamp(min=0)]
        else:
            z_term = h.sum(dim=1) / proc_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)

        pw = F.softmax(self.attn(h).squeeze(-1).masked_fill(~proc_mask, -1e9), dim=-1) * proc_mask.float()
        z_attn = torch.einsum("bn,bnd->bd", pw, h)
        z_sum = h.sum(dim=1) / 3.0
        z_proc = self.fuse(torch.cat([z_attn, z_term, z_sum], dim=-1))
        return h, z_proc


class ElementProcessCrossAttention(nn.Module):
    def __init__(self, hidden_dim: int = 80, n_heads: int = 4, dropout: float = 0.18):
        super().__init__()
        self.p2e = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.e2p = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.norm_p = nn.LayerNorm(hidden_dim)
        self.norm_e = nn.LayerNorm(hidden_dim)
        self.fuse = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())

    def forward(self, h_el, comp_mask, c_l, h_proc, proc_mask, prompt_el=None, prompt_proc=None, return_attn: bool = False):
        B = h_el.size(0)
        e_dense, p_dense = h_el, h_proc
        e_pad, p_pad = ~comp_mask, ~proc_mask

        n_pe, n_pp = 0, 0
        if prompt_el is not None:
            n_pe = prompt_el.size(0)
            e_dense = torch.cat([prompt_el.unsqueeze(0).expand(B, -1, -1), e_dense], dim=1)
            e_pad = torch.cat([torch.zeros((B, n_pe), dtype=torch.bool, device=e_pad.device), e_pad], dim=1)
        if prompt_proc is not None:
            n_pp = prompt_proc.size(0)
            p_dense = torch.cat([prompt_proc.unsqueeze(0).expand(B, -1, -1), p_dense], dim=1)
            p_pad = torch.cat([torch.zeros((B, n_pp), dtype=torch.bool, device=p_pad.device), p_pad], dim=1)

        p_ctx, a_p2e = self.p2e(p_dense, e_dense, e_dense, key_padding_mask=e_pad, need_weights=return_attn, average_attn_weights=True)
        e_ctx, a_e2p = self.e2p(e_dense, p_dense, p_dense, key_padding_mask=p_pad, need_weights=return_attn, average_attn_weights=True)
        p_upd = self.norm_p(p_dense + p_ctx)
        e_upd = self.norm_e(e_dense + e_ctx)

        pv = (~p_pad).float().unsqueeze(-1)
        z_p = (p_upd * pv).sum(dim=1) / pv.sum(dim=1).clamp(min=1.0)
        # Concentration-sensitive pooling over real elements + uniform weight on prompts
        if n_pe > 0:
            w_e = torch.cat([torch.full((B, n_pe), 0.5, device=c_l.device), c_l], dim=1)
        else:
            w_e = c_l
        z_e = torch.einsum("bn,bnd->bd", w_e, e_upd) / w_e.sum(dim=1, keepdim=True).clamp(min=1e-4)
        z_cross = self.fuse(torch.cat([z_p, z_e], dim=-1))

        if return_attn:
            return z_cross, {"p2e": a_p2e[:, n_pp:, n_pe:], "e2p": a_e2p[:, n_pe:, n_pp:]}
        return z_cross, None


class AlloyProGFM(nn.Module):
    def __init__(
        self,
        comp_node_dim: int = 17,
        comp_edge_dim: int = 8,
        global_comp_dim: int = 14,
        n_step_types: int = 12,
        proc_node_dim: int = 15,
        proc_edge_dim: int = 5,
        test_ctx_dim: int = 8,
        n_phase_classes: int = 5,
        hidden_dim: int = 80,
        dropout: float = 0.18,
        use_miedema: bool = True,
        use_homologous_T: bool = True,
        use_trajectory_gnn: bool = True,
        use_cross_attn: bool = True,
        use_micro_mediation: bool = True,
        use_phys_constraint: bool = True,
        comp_only: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.state_dim = hidden_dim * 2
        self.n_step_types = n_step_types
        self.use_miedema = use_miedema
        self.use_homologous_T = use_homologous_T
        self.use_trajectory_gnn = use_trajectory_gnn
        self.use_cross_attn = use_cross_attn
        self.use_micro_mediation = use_micro_mediation
        self.use_phys_constraint = use_phys_constraint
        self.comp_only = comp_only

        self.comp_encoder = AlloyInteractionEncoder(comp_node_dim, comp_edge_dim, global_comp_dim, hidden_dim=hidden_dim, dropout=dropout)
        if not comp_only:
            self.proc_encoder = ThermalTrajectoryEncoder(
                n_step_types, proc_node_dim, proc_edge_dim, hidden_dim=hidden_dim, dropout=dropout, flat_mode=(not use_trajectory_gnn)
            )
            if use_cross_attn:
                self.cross_attn = ElementProcessCrossAttention(hidden_dim=hidden_dim, n_heads=4, dropout=dropout)

        self.ctx_proj = nn.Sequential(nn.Linear(test_ctx_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.SiLU())

        fuse_in = hidden_dim + hidden_dim // 2 if comp_only else (hidden_dim * 3 + hidden_dim // 2 if use_cross_attn else hidden_dim * 2 + hidden_dim // 2)
        sd = self.state_dim
        self.state_in = nn.Sequential(nn.Linear(fuse_in, sd), nn.LayerNorm(sd), nn.SiLU(), nn.Dropout(dropout))
        self.res1 = nn.Sequential(nn.Linear(sd, sd), nn.LayerNorm(sd), nn.SiLU(), nn.Dropout(dropout), nn.Linear(sd, sd), nn.LayerNorm(sd))
        self.res2 = nn.Sequential(nn.Linear(sd, sd), nn.LayerNorm(sd), nn.SiLU(), nn.Dropout(dropout), nn.Linear(sd, sd), nn.LayerNorm(sd))

        # Microstructural Causal Mediation Bottleneck
        self.phase_head = nn.Linear(sd, n_phase_classes)
        self.hp_head = nn.Linear(sd, 1)
        self.micro_to_mech = nn.Sequential(nn.Linear(n_phase_classes + 1, sd), nn.SiLU(), nn.Linear(sd, sd))
        self.micro_gate = nn.Parameter(torch.tensor(0.20))

        # Physics-Constrained Mechanical Readout + Heteroscedastic Variance
        self.head_ys = nn.Linear(sd, 2)
        self.head_dsigma = nn.Linear(sd, 2)
        self.head_el = nn.Linear(sd, 2)
        self.head_hv = nn.Linear(sd, 1)

        # Stage-1 Masked Step Self-Supervised Pretraining Heads
        self.ssl_step_head = nn.Linear(hidden_dim, n_step_types)
        self.ssl_homT_head = nn.Linear(hidden_dim, 1)

        # Stage-2 Graph Prompt & FiLM Domain Adapter
        self.prompt_enabled = False
        self.prompt_el = None
        self.prompt_proc = None
        self.film_gamma = None
        self.film_beta = None
        self.domain_adapter = None

    def enable_graph_prompt(self, n_prompts: int = 4):
        dev = next(self.parameters()).device
        self.prompt_enabled = True
        self.prompt_el = nn.Parameter(torch.randn(n_prompts, self.hidden_dim, device=dev) * 0.02)
        self.prompt_proc = nn.Parameter(torch.randn(n_prompts, self.hidden_dim, device=dev) * 0.02)
        self.film_gamma = nn.Parameter(torch.ones(1, self.state_dim, device=dev))
        self.film_beta = nn.Parameter(torch.zeros(1, self.state_dim, device=dev))
        self.domain_adapter = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.state_dim),
        ).to(dev)
        nn.init.zeros_(self.domain_adapter[-1].weight)
        nn.init.zeros_(self.domain_adapter[-1].bias)

    def _apply_ablations(self, batch, aug: bool = False):
        cx = batch["comp_x"]
        comp_ea = batch["comp_edge_attr"]
        global_comp = batch["global_comp"]
        proc_x = batch["proc_x"]
        proc_ea = batch["proc_edge_attr"]
        test_ctx = batch["test_ctx"]

        if aug and self.training:
            # Physical furnace thermocouple (+/- 10 C) & heat chemistry (+/- 2% rel) jitter!
            cx = cx.clone()
            cx[:, :, :2] = (cx[:, :, :2] * (1.0 + 0.02 * torch.randn_like(cx[:, :, :2]))).clamp(min=0.0)
            proc_x = proc_x.clone()
            tk = (proc_x[:, :, 1] > 0.5).float()
            proc_x[:, :, 0] = proc_x[:, :, 0] + torch.randn_like(proc_x[:, :, 0]) * 0.01 * tk
            proc_x[:, :, 2] = proc_x[:, :, 2] + torch.randn_like(proc_x[:, :, 2]) * 0.005 * tk

        if not self.use_miedema:
            comp_ea = torch.zeros_like(comp_ea)
            global_comp = global_comp.clone()
            global_comp[:, [0, 4]] = 0.0

        if not self.use_homologous_T:
            proc_x = proc_x.clone()
            proc_x[:, :, [2, 5]] = 0.0
            proc_ea = proc_ea.clone()
            proc_ea[:, :, :, 4] = 0.0
            test_ctx = test_ctx.clone()
            test_ctx[:, 1] = 0.0

        return cx, comp_ea, global_comp, proc_x, proc_ea, test_ctx

    def forward(self, batch, return_latent: bool = False, return_attn: bool = False, mask_proc_steps: bool = False, aug: bool = False):
        cx, comp_ea, global_comp, proc_x, proc_ea, test_ctx = self._apply_ablations(batch, aug=aug)

        h_el, z_comp, c_l = self.comp_encoder(cx, comp_ea, batch["comp_adj"], batch["comp_mask"], global_comp)

        ssl_logits, ssl_homT, ssl_mask = None, None, None
        attn_maps = None

        if self.comp_only:
            z_ctx = self.ctx_proj(test_ctx)
            h_state = self.state_in(torch.cat([z_comp, z_ctx], dim=-1))
        else:
            step_ids = batch["proc_step_ids"]
            proc_x_in = proc_x
            if mask_proc_steps and self.training:
                ssl_mask = (torch.rand_like(batch["proc_mask"].float()) < 0.15) & batch["proc_mask"]
                step_ids = torch.where(ssl_mask, torch.full_like(step_ids, self.n_step_types), step_ids)
                proc_x_in = proc_x.clone()
                proc_x_in[:, :, :6] = proc_x_in[:, :, :6] * (~ssl_mask).float().unsqueeze(-1)

            h_proc, z_proc = self.proc_encoder(
                step_ids, proc_x_in, proc_ea, batch["proc_adj"], batch["proc_mask"], batch["proc_len"]
            )
            if mask_proc_steps and ssl_mask is not None:
                ssl_logits = self.ssl_step_head(h_proc)
                ssl_homT = self.ssl_homT_head(h_proc).squeeze(-1)

            z_ctx = self.ctx_proj(test_ctx)
            if self.use_cross_attn:
                pe = self.prompt_el if self.prompt_enabled else None
                pp = self.prompt_proc if self.prompt_enabled else None
                z_cross, attn_maps = self.cross_attn(
                    h_el, batch["comp_mask"], c_l, h_proc, batch["proc_mask"],
                    prompt_el=pe, prompt_proc=pp, return_attn=return_attn,
                )
                h_state = self.state_in(torch.cat([z_comp, z_proc, z_cross, z_ctx], dim=-1))
            else:
                h_state = self.state_in(torch.cat([z_comp, z_proc, z_ctx], dim=-1))

        h_state = F.silu(h_state + self.res1(h_state))
        h_state = F.silu(h_state + self.res2(h_state))

        if self.prompt_enabled:
            h_state = self.film_gamma * h_state + self.film_beta + self.domain_adapter(h_state)

        phase_logits = self.phase_head(h_state)
        hp_pred = self.hp_head(h_state).squeeze(-1)
        if self.use_micro_mediation:
            micro_feat = torch.cat([F.softmax(phase_logits, dim=-1), hp_pred.unsqueeze(-1)], dim=-1)
            h_mech = h_state + torch.tanh(self.micro_gate) * self.micro_to_mech(micro_feat)
        else:
            h_mech = h_state

        ys_out = self.head_ys(h_mech)
        ds_out = self.head_dsigma(h_mech)
        el_out = self.head_el(h_mech)
        hv_out = self.head_hv(h_mech).squeeze(-1)

        ys_pred = F.softplus(ys_out[:, 0]) * 500.0 + 10.0
        if self.use_phys_constraint:
            uts_pred = ys_pred + F.softplus(ds_out[:, 0]) * 250.0
        else:
            uts_pred = F.softplus(ds_out[:, 0]) * 600.0 + 10.0

        el_pred = F.softplus(el_out[:, 0]) * 20.0
        hv_pred = F.softplus(hv_out) * 300.0

        out = {
            "ys": ys_pred,
            "uts": uts_pred,
            "el": el_pred,
            "hv": hv_pred,
            "ys_logvar": ys_out[:, 1].clamp(-4.0, 4.0),
            "uts_logvar": ds_out[:, 1].clamp(-4.0, 4.0),
            "el_logvar": el_out[:, 1].clamp(-4.0, 4.0),
            "phase_logits": phase_logits,
            "hp": hp_pred,
            "ssl_logits": ssl_logits,
            "ssl_homT": ssl_homT,
            "ssl_mask": ssl_mask,
        }
        if return_latent:
            out["latent"] = h_state
            out["z_comp"] = z_comp
        if return_attn:
            out["attn_maps"] = attn_maps
        return out


class TabularResNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, n_blocks: int = 3, dropout: float = 0.15, use_phys_constraint: bool = False):
        super().__init__()
        self.use_phys_constraint = use_phys_constraint
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            )
            for _ in range(n_blocks)
        ])
        self.out_ys = nn.Linear(hidden_dim, 1)
        self.out_uts = nn.Linear(hidden_dim, 1)
        self.out_el = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = F.silu(h + blk(h))
        ys = F.softplus(self.out_ys(h).squeeze(-1)) * 500.0 + 10.0
        uts = (ys + F.softplus(self.out_uts(h).squeeze(-1)) * 250.0) if self.use_phys_constraint else (F.softplus(self.out_uts(h).squeeze(-1)) * 600.0 + 10.0)
        el = F.softplus(self.out_el(h).squeeze(-1)) * 20.0
        return {"ys": ys, "uts": uts, "el": el}
