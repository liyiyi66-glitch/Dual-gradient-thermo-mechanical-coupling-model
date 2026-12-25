import os
import math
import json
import time
import csv
import random

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from torch.autograd import grad

SKIP_TRAINING = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 78)
print("PI-DeepONet ThermoMechanical v41 (from-scratch training)")
print("Device:", device)
print("SKIP_TRAINING =", SKIP_TRAINING)
print("=" * 78)


def seed_everything(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything()


class Config:
    Lx = 23.0
    Ly = 10.0
    interface_y = 7.0
    t_final = 1.0
    T0 = 25.0
    T_hot = 50.0
    eps_max = 0.03
    branch_dim = 50
    latent_dim = 128

    initial_bc_warmup = 20000
    momentum_weight_floor = 1.0
    momentum_y_multiplier_start = 2.0
    momentum_y_multiplier_end = 5.0
    momentum_y_curriculum_epochs = 8000
    interface_weight_floor = 5.0
    interface_normal_penalty_start = 3.0
    interface_normal_penalty_end = 10.0
    interface_normal_penalty_ramp_epochs = 12000
    interface_shear_multiplier = 1.5
    interface_shear_penalty_weight = 0.5
    interface_delta = 5.0e-4
    interface_extra_samples = 5000

    interface_adaptive_candidates = 5
    interface_adaptive_topk = 2
    interface_adaptive_probe_samples = 192
    interface_adaptive_full_samples = 3333
    interface_high_load_anchor_count = 2
    bulk_exclusion = 0.5
    grad_clip = 5.0

    output_l2_lambda = 1e-5

    output_dir = "往期版本的训练结果图/第10大版-V2-上120-下80-下密度1800"
    grid_nx = 180
    grid_ny = 100
    grid_nt = 5
    plot_interval = 500
    plot_dpi = 150

cfg = Config()


class Material:
    rho1 = 1000.0
    cp1 = 900.0
    k1 = 120.0
    E1 = 5e3
    nu1 = 0.33
    alpha_th1 = 40e-6

    rho2 = 1800.0
    cp2 = 1000.0
    k2 = 80
    E2 = 200e3
    nu2 = 0.47
    alpha_th2 = 2e-6

mat = Material()

alpha1 = mat.k1 / (mat.rho1 * mat.cp1)
alpha2 = mat.k2 / (mat.rho2 * mat.cp2)
alpha_ref = alpha1
alpha1_n = alpha1 / alpha_ref
alpha2_n = alpha2 / alpha_ref
print(f"Normalized diffusivity: Upper = {alpha1_n:.4f}, Lower = {alpha2_n:.4f}")
print(f"E ratio (lower/upper) = {mat.E2/mat.E1:.1f}x")
print(f"k ratio (upper/lower) = {mat.k1/mat.k2:.1f}x")


def normalize_coordinate(x, y, t):
    xn = 2 * x / cfg.Lx - 1.0
    yn = 2 * y / cfg.Ly - 1.0
    tn = 2 * t / cfg.t_final - 1.0
    return torch.cat([xn, yn, tn], dim=1)


def sample_load_params(batch_size=1):
    A = torch.empty(batch_size, 1, device=device).uniform_(0.020, 0.040)
    w = torch.empty(batch_size, 1, device=device).uniform_(0.8, 1.4)
    phi = torch.empty(batch_size, 1, device=device).uniform_(0.0, 2 * np.pi)
    c2 = torch.empty(batch_size, 1, device=device).uniform_(0.0, 0.2)
    w2 = torch.empty(batch_size, 1, device=device).uniform_(1.5, 2.5)
    return {'A': A, 'w': w, 'phi': phi, 'c2': c2, 'w2': w2}


def evaluate_load(t, params):
    tau = t / cfg.t_final
    eps = params['A'] * (1.0 - torch.cos(np.pi * params['w'] * tau + params['phi'])) / 2.0
    eps = eps + params['c2'] * params['A'] * torch.sin(2 * np.pi * params['w2'] * tau)

    tau0 = torch.zeros_like(tau)
    eps0 = params['A'] * (1.0 - torch.cos(np.pi * params['w'] * tau0 + params['phi'])) / 2.0
    eps0 = eps0 + params['c2'] * params['A'] * torch.sin(2 * np.pi * params['w2'] * tau0)
    eps = eps - eps0

    return torch.clamp(eps, -0.05, 0.05)


def generate_branch_input(batch_size=1, points=cfg.branch_dim, params=None):
    if params is None:
        params = sample_load_params(batch_size)
    t = torch.linspace(0, cfg.t_final, points, device=device).reshape(1, -1)
    eps = evaluate_load(t, params)
    return eps, params


def make_params_from_scalars(A, w, phi, c2, w2):
    return {
        'A':   torch.tensor([[float(A)]],   device=device),
        'w':   torch.tensor([[float(w)]],   device=device),
        'phi': torch.tensor([[float(phi)]], device=device),
        'c2':  torch.tensor([[float(c2)]],  device=device),
        'w2':  torch.tensor([[float(w2)]],  device=device),
    }


def sample_domain(N):
    x = torch.rand(N, 1, device=device) * cfg.Lx
    y = torch.rand(N, 1, device=device) * cfg.Ly
    t = torch.rand(N, 1, device=device) * cfg.t_final
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    return x, y, t


def sample_upper(N):
    x = torch.rand(N, 1, device=device) * cfg.Lx
    y = cfg.interface_y + torch.rand(N, 1, device=device) * (cfg.Ly - cfg.interface_y)
    t = torch.rand(N, 1, device=device) * cfg.t_final
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    return x, y, t


def sample_lower(N):
    x = torch.rand(N, 1, device=device) * cfg.Lx
    y = torch.rand(N, 1, device=device) * cfg.interface_y
    t = torch.rand(N, 1, device=device) * cfg.t_final
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    return x, y, t


def sample_upper_bulk(N):
    x = torch.rand(N, 1, device=device) * cfg.Lx
    y = cfg.interface_y + cfg.bulk_exclusion + torch.rand(N, 1, device=device) * max(
        cfg.Ly - cfg.interface_y - cfg.bulk_exclusion, 1e-6)
    t = torch.rand(N, 1, device=device) * cfg.t_final
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    return x, y, t


def sample_lower_bulk(N):
    x = torch.rand(N, 1, device=device) * cfg.Lx
    y = torch.rand(N, 1, device=device) * max(cfg.interface_y - cfg.bulk_exclusion, 1e-6)
    t = torch.rand(N, 1, device=device) * cfg.t_final
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    return x, y, t


def sample_interface(N):
    x = torch.rand(N, 1, device=device) * cfg.Lx
    y = torch.ones_like(x) * cfg.interface_y
    t = torch.rand(N, 1, device=device) * cfg.t_final
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    return x, y, t


def sample_boundary(N):
    t = torch.rand(N, 1, device=device) * cfg.t_final
    x_top = torch.rand(N // 2, 1, device=device) * cfg.Lx
    y_top = torch.ones_like(x_top) * cfg.Ly
    x_bot = torch.rand(N // 2, 1, device=device) * cfg.Lx
    y_bot = torch.zeros_like(x_bot)
    x = torch.cat([x_top, x_bot], dim=0)
    y = torch.cat([y_top, y_bot], dim=0)
    t = torch.cat([t[:N // 2], t[N // 2:]], dim=0)
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    return x, y, t


def sample_top(n):
    x = torch.rand(n, 1, device=device) * cfg.Lx
    y = torch.ones_like(x) * cfg.Ly
    t = torch.rand(n, 1, device=device) * cfg.t_final
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    return x, y, t


def sample_bottom(n):
    x = torch.rand(n, 1, device=device) * cfg.Lx
    y = torch.zeros_like(x)
    t = torch.rand(n, 1, device=device) * cfg.t_final
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    return x, y, t


def sample_initial(N):
    x = torch.rand(N, 1, device=device) * cfg.Lx
    y = torch.rand(N, 1, device=device) * cfg.Ly
    t = torch.zeros_like(x)
    return x, y, t


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class FourierEncoder(nn.Module):
    def __init__(self, input_dim=3, num_freq=8):
        super().__init__()
        self.freq = 2 ** torch.arange(num_freq, dtype=torch.float32).to(device)

    def forward(self, x):
        x_proj = x[..., None] * self.freq * np.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1).reshape(x.shape[0], -1)


class BranchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.branch_dim, 256), Swish(),
            nn.Linear(256, 256), Swish(),
            nn.Linear(256, cfg.latent_dim)
        )

    def forward(self, x):
        return self.net(x)


class TrunkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FourierEncoder()
        self.net = nn.Sequential(
            nn.Linear(48, 256), Swish(),
            nn.Linear(256, 256), Swish(),
            nn.Linear(256, cfg.latent_dim)
        )

    def forward(self, x):
        return self.net(self.encoder(x))


class PIDeepONetThermoMechanical(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = BranchNet()
        self.trunk = TrunkNet()
        self.output_layer = nn.Linear(cfg.latent_dim, 3)

        nn.init.normal_(self.output_layer.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.output_layer.bias)

        fixed_scale = float(cfg.eps_max * cfg.Ly)
        self.register_buffer(
            "disp_scale",
            torch.tensor(fixed_scale, dtype=torch.float32)
        )

    def forward(self, x, y, t, branch_input, eps_current=None):
        xt = normalize_coordinate(x, y, t)
        B = self.branch(branch_input)
        Tn = self.trunk(xt)
        latent = B * Tn
        out = self.output_layer(latent)

        ybar = y / cfg.Ly
        envelope = ybar * (1.0 - ybar)

        ux = self.disp_scale * envelope * out[:, 0:1]

        if eps_current is None:
            eps_current = torch.zeros_like(y)

        h_lower = float(cfg.interface_y)
        h_upper = float(cfg.Ly - cfg.interface_y)
        C_lower = h_lower / float(mat.E2)
        C_upper = h_upper / float(mat.E1)
        beta_int = C_lower / (C_lower + C_upper)

        lower_frac = torch.clamp(y / cfg.interface_y, 0.0, 1.0)
        uy_lower = -eps_current * cfg.Ly * beta_int * lower_frac

        upper_frac = torch.clamp(
            (y - cfg.interface_y) / (cfg.Ly - cfg.interface_y), 0.0, 1.0)
        uy_upper = -eps_current * cfg.Ly * (
            beta_int + (1.0 - beta_int) * upper_frac)

        uy_base = torch.where(y <= cfg.interface_y, uy_lower, uy_upper)

        uy = uy_base + self.disp_scale * envelope * out[:, 1:2]

        theta = torch.sigmoid(out[:, 2:3])
        T = cfg.T0 + (cfg.T_hot - cfg.T0) * theta

        return torch.cat([ux, uy, T], dim=1)


def gradient(u, x):
    return grad(u, x, grad_outputs=torch.ones_like(u),
               create_graph=True, retain_graph=True)[0]


def get_mechanical_properties(y):
    E = torch.where(y <= cfg.interface_y,
                    torch.tensor(mat.E2, device=device),
                    torch.tensor(mat.E1, device=device))
    nu = torch.where(y <= cfg.interface_y,
                     torch.tensor(mat.nu2, device=device),
                     torch.tensor(mat.nu1, device=device))
    alpha = torch.where(y <= cfg.interface_y,
                        torch.tensor(mat.alpha_th2, device=device),
                        torch.tensor(mat.alpha_th1, device=device))
    return E, nu, alpha


def get_thermal_properties(y):
    rho = torch.where(y <= cfg.interface_y,
                      torch.tensor(mat.rho2, device=device),
                      torch.tensor(mat.rho1, device=device))
    cp = torch.where(y <= cfg.interface_y,
                     torch.tensor(mat.cp2, device=device),
                     torch.tensor(mat.cp1, device=device))
    k = torch.where(y <= cfg.interface_y,
                    torch.tensor(mat.k2, device=device),
                    torch.tensor(mat.k1, device=device))
    return rho, cp, k


def predict_fields(model, x, y, t, branch_input, load_params=None):
    eps_current = evaluate_load(t, load_params) if load_params is not None else None
    out = model(x, y, t, branch_input, eps_current=eps_current)
    return out[:, 0:1], out[:, 1:2], out[:, 2:3]


def field_quantities(model, x, y, t, branch_input, load_params=None):
    x = x.clone().detach().requires_grad_(True)
    y = y.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    ux, uy, T = predict_fields(model, x, y, t, branch_input, load_params=load_params)

    ux_x = gradient(ux, x); ux_y = gradient(ux, y)
    uy_x = gradient(uy, x); uy_y = gradient(uy, y)
    T_x = gradient(T, x); T_y = gradient(T, y); T_t = gradient(T, t)

    T_xx = gradient(T_x, x); T_yy = gradient(T_y, y)

    eps_xx = ux_x
    eps_yy = uy_y
    eps_xy = 0.5 * (ux_y + uy_x)

    E, nu, alpha = get_mechanical_properties(y)
    rho, cp, k = get_thermal_properties(y)

    eth = alpha * (T - cfg.T0)
    eps_m_xx = eps_xx - eth
    eps_m_yy = eps_yy - eth
    eps_m_xy = eps_xy

    factor = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    D11 = factor * (1.0 - nu)
    D12 = factor * nu
    D33 = E / (2.0 * (1.0 + nu))

    sxx = D11 * eps_m_xx + D12 * eps_m_yy
    syy = D12 * eps_m_xx + D11 * eps_m_yy
    sxy = D33 * eps_m_xy
    szz = D12 * (eps_m_xx + eps_m_yy)
    sigma_h = (sxx + syy + szz) / 3.0

    sxx_x = gradient(sxx, x); sxy_y = gradient(sxy, y)
    sxy_x = gradient(sxy, x); syy_y = gradient(syy, y)
    rx = sxx_x + sxy_y
    ry = sxy_x + syy_y

    r_heat = rho * cp * T_t - k * (T_xx + T_yy)

    vm2 = 0.5 * (
        (sxx - syy) ** 2
        + (syy - szz) ** 2
        + (szz - sxx) ** 2
        + 6.0 * sxy ** 2
    )
    vm = torch.sqrt(torch.clamp(vm2, min=0.0) + 1.0e-12)

    return {
        "x": x, "y": y, "t": t,
        "ux": ux, "uy": uy, "T": T,
        "ux_x": ux_x, "ux_y": ux_y,
        "uy_x": uy_x, "uy_y": uy_y,
        "T_x": T_x, "T_y": T_y, "T_t": T_t,
        "T_xx": T_xx, "T_yy": T_yy,
        "eps_xx": eps_xx, "eps_yy": eps_yy, "eps_xy": eps_xy,
        "eth": eth,
        "eps_m_xx": eps_m_xx, "eps_m_yy": eps_m_yy, "eps_m_xy": eps_m_xy,
        "sxx": sxx, "syy": syy, "sxy": sxy, "szz": szz, "sigma_h": sigma_h,
        "rx": rx, "ry": ry,
        "r_heat": r_heat,
        "vm": vm,
        "rho": rho, "cp": cp, "k": k,
        "E": E, "nu": nu, "alpha": alpha,
    }


def normalized_heat_residual(q):
    ref = (
        torch.maximum(q["rho"] * q["cp"], torch.tensor(1.0, device=device))
        * (cfg.T_hot - cfg.T0)
        / max(cfg.t_final, 1.0e-8)
    )
    return q["r_heat"] / (ref + 1.0e-12)


def normalized_momentum_residual(q):
    eps_ref = max(cfg.eps_max, 1.0e-3)
    L_ref = max(min(cfg.Lx, cfg.Ly), 1.0e-6)
    mom_ref = q["E"] * eps_ref / L_ref
    rxn = q["rx"] / (mom_ref + 1.0e-12)
    ryn = q["ry"] / (mom_ref + 1.0e-12)
    return rxn, ryn


def momentum_y_multiplier(epoch=None):
    w0 = float(cfg.momentum_y_multiplier_start)
    w1 = float(cfg.momentum_y_multiplier_end)
    if epoch is None or cfg.momentum_y_curriculum_epochs <= 0:
        return torch.tensor(w1, device=device)
    frac = min(max(float(epoch) / float(cfg.momentum_y_curriculum_epochs), 0.0), 1.0)
    smooth = frac * frac * (3.0 - 2.0 * frac)
    return torch.tensor(w0 + (w1 - w0) * smooth, device=device)


def heat_residual(model, N, branch_input, load_params):
    n1 = N // 2
    n2 = N - n1
    xu, yu, tu = sample_upper(n1)
    xl, yl, tl = sample_lower(n2)
    x = torch.cat([xu, xl], dim=0)
    y = torch.cat([yu, yl], dim=0)
    t = torch.cat([tu, tl], dim=0)

    q = field_quantities(model, x, y, t, branch_input, load_params=load_params)
    r = normalized_heat_residual(q)
    return torch.mean(r ** 2)


def momentum_residual(model, N, branch_input, load_params, epoch=None):
    n1 = N // 2
    n2 = N - n1
    xu, yu, tu = sample_upper(n1)
    xl, yl, tl = sample_lower(n2)
    x = torch.cat([xu, xl], dim=0)
    y = torch.cat([yu, yl], dim=0)
    t = torch.cat([tu, tl], dim=0)

    q = field_quantities(model, x, y, t, branch_input, load_params=load_params)
    rxn, ryn = normalized_momentum_residual(q)
    Lmx = torch.mean(rxn ** 2)
    Lmy = torch.mean(ryn ** 2)
    w_y = momentum_y_multiplier(epoch)
    return Lmx + w_y * Lmy, Lmx, Lmy


def constitutive_loss(model, N, branch_input, load_params):
    return torch.tensor(0.0, device=device)


def initial_loss(model, N, branch_input, load_params):
    x, y, t = sample_initial(N)
    q = field_quantities(model, x, y, t, branch_input, load_params=load_params)
    target = torch.where(y > cfg.interface_y,
                         torch.tensor(cfg.T_hot, device=device),
                         torch.tensor(cfg.T0, device=device))
    loss_T = torch.mean((q["T"] - target) ** 2)
    loss_u = torch.mean(q["ux"] ** 2 + q["uy"] ** 2)
    return loss_T + loss_u


def boundary_loss(model, N, branch_input, load_params):
    x, y, t = sample_boundary(N)
    N2 = N // 2
    x_top, y_top, t_top = x[:N2], y[:N2], t[:N2]
    x_bot, y_bot, t_bot = x[N2:], y[N2:], t[N2:]

    qt = field_quantities(model, x_top, y_top, t_top, branch_input, load_params=load_params)
    qb = field_quantities(model, x_bot, y_bot, t_bot, branch_input, load_params=load_params)

    loss_top_T = torch.mean((qt["T"] - cfg.T_hot) ** 2)
    loss_ins = torch.mean((qb["k"] * qb["T_y"]) ** 2)

    return 2.0 * loss_top_T + 5.0 * loss_ins


def _interface_normal_loss_for_case(model, N, branch_input, load_params):
    xi, yi, ti = sample_interface(N)
    delta = cfg.interface_delta
    qu = field_quantities(model, xi, yi + delta, ti, branch_input,
                          load_params=load_params)
    ql = field_quantities(model, xi, yi - delta, ti, branch_input,
                          load_params=load_params)
    sigma_scale = mat.E1 * max(cfg.eps_max, 1.0e-3)
    return torch.mean(((qu["syy"] - ql["syy"]) /
                       (sigma_scale + 1.0e-12)) ** 2)


def _adaptive_interface_normal_cases(model, current_branch_input, current_load_params):
    candidates = [(current_branch_input, current_load_params, True)]

    n_candidates = max(int(cfg.interface_adaptive_candidates), 0)
    topk_cfg = int(cfg.interface_adaptive_topk)
    if n_candidates == 0 or topk_cfg <= 0:
        return candidates

    probe_n = max(int(cfg.interface_adaptive_probe_samples), 32)
    sigma_scale = mat.E1 * max(cfg.eps_max, 1.0e-3)

    n_anchor = min(max(int(cfg.interface_high_load_anchor_count), 0), n_candidates)
    n_random = max(n_candidates - n_anchor, 0)

    candidate_records = []

    for _ in range(n_random):
        bi, lp = generate_branch_input()
        candidate_records.append(("random", bi, lp))

    high_load_anchors = [
        (0.040, 1.35, 1.00, 0.18, 2.30),
        (0.040, 1.40, 1.00, 0.20, 2.50),
    ]
    for A, w, phi, c2, w2 in high_load_anchors[:n_anchor]:
        lp = make_params_from_scalars(A=A, w=w, phi=phi, c2=c2, w2=w2)
        bi, _ = generate_branch_input(params=lp)
        candidate_records.append(("high", bi, lp))

    scored_random = []
    scored_high = []

    for kind, bi, lp in candidate_records:
        xi, yi, ti = sample_interface(probe_n)
        delta = cfg.interface_delta
        qu = field_quantities(model, xi, yi + delta, ti, bi,
                              load_params=lp)
        ql = field_quantities(model, xi, yi - delta, ti, bi,
                              load_params=lp)
        score = torch.mean(((qu["syy"] - ql["syy"]) /
                            (sigma_scale + 1.0e-12)) ** 2)
        score_value = float(score.detach().cpu())

        record = (score_value, bi, lp)
        if kind == "high":
            scored_high.append(record)
        else:
            scored_random.append(record)

    scored_random.sort(key=lambda z: z[0], reverse=True)
    scored_high.sort(key=lambda z: z[0], reverse=True)

    topk = min(topk_cfg, len(candidate_records))
    selected = []

    if scored_high and topk >= 1:
        selected.append(scored_high[0])

    all_scored = sorted(scored_random + scored_high,
                        key=lambda z: z[0], reverse=True)
    for record in all_scored:
        if len(selected) >= topk:
            break
        if any(record[1] is s[1] for s in selected):
            continue
        selected.append(record)

    for score, bi, lp in selected:
        candidates.append((bi, lp, False))

    return candidates


def interface_loss(model, N, branch_input, load_params):
    N_eff = int(N + cfg.interface_extra_samples)
    xi, yi, ti = sample_interface(N_eff)
    delta = cfg.interface_delta

    qu = field_quantities(model, xi, yi + delta, ti, branch_input,
                          load_params=load_params)
    ql = field_quantities(model, xi, yi - delta, ti, branch_input,
                          load_params=load_params)

    T_cont = torch.mean((qu["T"] - ql["T"]) ** 2)
    ux_cont = torch.mean((qu["ux"] - ql["ux"]) ** 2)
    uy_cont = torch.mean((qu["uy"] - ql["uy"]) ** 2)

    flux_u = qu["k"] * qu["T_y"]
    flux_l = ql["k"] * ql["T_y"]
    flux_scale = max(mat.k1, mat.k2) * (cfg.T_hot - cfg.T0) / max(cfg.Ly, 1.0)
    flux_cont = torch.mean(((flux_u - flux_l) / (flux_scale + 1.0e-12)) ** 2)

    sigma_scale = mat.E1 * max(cfg.eps_max, 1.0e-3)
    traction_t = torch.mean(((qu["sxy"] - ql["sxy"]) /
                             (sigma_scale + 1.0e-12)) ** 2)

    base_interface = (T_cont + flux_cont + ux_cont + uy_cont
                      + cfg.interface_shear_multiplier * traction_t)

    selected = _adaptive_interface_normal_cases(
        model, branch_input, load_params)

    normal_terms = []
    for bi, lp, _is_current in selected:
        normal_terms.append(
            _interface_normal_loss_for_case(
                model, cfg.interface_adaptive_full_samples, bi, lp))

    traction_n = torch.stack(normal_terms).mean()
    dedicated_shear = traction_t
    return base_interface, traction_n, dedicated_shear


def interface_normal_penalty_weight(epoch=None):
    w0 = float(cfg.interface_normal_penalty_start)
    w1 = float(cfg.interface_normal_penalty_end)
    if epoch is None:
        return torch.tensor(w1, device=device)
    if cfg.interface_normal_penalty_ramp_epochs <= 0:
        return torch.tensor(w1, device=device)
    frac = min(max(float(epoch) / float(cfg.interface_normal_penalty_ramp_epochs), 0.0), 1.0)
    smooth = frac * frac * (3.0 - 2.0 * frac)
    return torch.tensor(w0 + (w1 - w0) * smooth, device=device)


def interface_loss_components(model, N, branch_input, load_params):
    N_eff = int(N + cfg.interface_extra_samples)
    xi, yi, ti = sample_interface(N_eff)
    delta = cfg.interface_delta
    qu = field_quantities(model, xi, yi + delta, ti, branch_input,
                          load_params=load_params)
    ql = field_quantities(model, xi, yi - delta, ti, branch_input,
                          load_params=load_params)

    sigma_scale = mat.E1 * max(cfg.eps_max, 1.0e-3)
    flux_scale = max(mat.k1, mat.k2) * (cfg.T_hot - cfg.T0) / max(cfg.Ly, 1.0)
    return {
        "interface_T": torch.mean((qu["T"] - ql["T"]) ** 2),
        "interface_flux": torch.mean(((qu["k"]*qu["T_y"] - ql["k"]*ql["T_y"])
                                        / (flux_scale + 1e-12)) ** 2),
        "interface_ux": torch.mean((qu["ux"] - ql["ux"]) ** 2),
        "interface_uy": torch.mean((qu["uy"] - ql["uy"]) ** 2),
        "interface_syy": torch.mean(((qu["syy"] - ql["syy"])
                                      / (sigma_scale + 1e-12)) ** 2),
        "interface_sxy": torch.mean(((qu["sxy"] - ql["sxy"])
                                      / (sigma_scale + 1e-12)) ** 2),
    }


class AdaptiveWeights(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(6) - 2.0)

    def forward(self):
        return 0.1 + 9.9 * torch.sigmoid(self.raw)


def total_loss(model, weights, branch_input, load_params, epoch=None):
    Lh = heat_residual(model, 8000, branch_input, load_params)
    Lm_total, Lmx, Lmy = momentum_residual(model, 8000, branch_input, load_params, epoch=epoch)
    Lc = constitutive_loss(model, 2000, branch_input, load_params)
    Lic = initial_loss(model, 8000, branch_input, load_params)
    Lbc = boundary_loss(model, 6000, branch_input, load_params)
    Lint, Lint_n, Lint_s = interface_loss(model, 5000, branch_input, load_params)

    w = weights()
    w_int_n = interface_normal_penalty_weight(epoch)

    if epoch is not None and epoch < cfg.initial_bc_warmup:
        w_heat = torch.clamp(w[0], min=1.0)
        w_mom = torch.clamp(w[1], min=cfg.momentum_weight_floor)
        w_con = w[2]
        w_initial = torch.tensor(12.0, device=device)
        w_boundary = torch.tensor(8.0, device=device)
        w_int = torch.clamp(w[5], min=cfg.interface_weight_floor)
    else:
        w_heat, w_mom, w_con = w[0], torch.clamp(w[1], min=cfg.momentum_weight_floor), w[2]
        w_initial, w_boundary = w[3], w[4]
        w_int = torch.clamp(w[5], min=cfg.interface_weight_floor)

    reg = cfg.output_l2_lambda * sum(
        p.pow(2).sum() for p in model.output_layer.parameters()
    )

    w_int_shear = torch.tensor(cfg.interface_shear_penalty_weight, device=device)
    total = (w_heat * Lh + w_mom * Lm_total + w_con * Lc
             + w_initial * Lic + w_boundary * Lbc + w_int * Lint
             + w_int_n * Lint_n + w_int_shear * Lint_s + reg)
    w_eff = torch.stack([w_heat, w_mom, w_con, w_initial, w_boundary,
                         w_int, w_int_n, w_int_shear])
    losses = [Lh, Lm_total, Lc, Lic, Lbc, Lint, Lint_n, Lint_s]
    return total, losses, w_eff, Lmx, Lmy


class TrainConfig:
    adam_epochs = 4000
    lbfgs_steps = 800
    lr = 1e-3
    save_path = "PI_DeepONet_ThermoMechanical_v41-热参数调整.pt"

train_cfg = TrainConfig()


def train_adam(model, weights, optimizer, scheduler, start_epoch=0):
    history = []
    print("=" * 78)
    print("Adam training (from scratch, start_epoch = {})".format(start_epoch))
    print(f"Total Adam epochs: {train_cfg.adam_epochs}")
    print(f"Warmup until epoch {cfg.initial_bc_warmup}")
    print(f"disp_scale (fixed) = {float(model.disp_scale):.6f}")
    print(f"L2 lambda = {cfg.output_l2_lambda}")
    print(f"Interface weight floor = {cfg.interface_weight_floor}")
    print(f"Dedicated normal penalty = {cfg.interface_normal_penalty_start} -> {cfg.interface_normal_penalty_end}")
    print(f"Piecewise-linear base: y_int = {cfg.interface_y} mm")
    print("=" * 78)
    for epoch in range(start_epoch, train_cfg.adam_epochs):
        optimizer.zero_grad()
        branch_input, load_params = generate_branch_input()

        loss, losses, w, Lmx, Lmy = total_loss(model, weights, branch_input,
                                             load_params, epoch=epoch)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(weights.parameters()),
            max_norm=cfg.grad_clip
        )
        optimizer.step()
        scheduler.step()
        history.append(loss.item())

        if epoch % 100 == 0:
            print("-" * 60)
            print("Epoch:", epoch)
            print("Total Loss:", "%.6e" % loss.item())
            names = ["Heat", "Momentum", "Constitutive",
                     "Initial", "Boundary", "Interface(base)",
                     "Interface(normal)", "Interface(shear-dedicated)"]
            for n, l in zip(names, losses):
                print(n, "%.4e" % l.item())
            print("Momentum-x:", "%.4e" % Lmx.item())
            print("Momentum-y:", "%.4e" % Lmy.item())
            print("Weights:", w.detach().cpu().numpy())

        if epoch % cfg.plot_interval == 0 and epoch > 0:
            try:
                with torch.no_grad():
                    X, Y, ux, uy, T, vm = predict_grid(
                        model, t_value=1.0,
                        branch_input=branch_input,
                        load_params=load_params)
                    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
                    cf1 = axs[0].contourf(X, Y, T, levels=50, cmap='hot')
                    axs[0].set_title(f'Temperature (epoch {epoch})')
                    plt.colorbar(cf1, ax=axs[0])
                    cf2 = axs[1].contourf(
                        X, Y, vm, levels=50,
                        norm=LogNorm(vmin=max(vm.min(), 1e-6),
                                     vmax=max(vm.max(), 1e-5)))
                    axs[1].set_title(f'von-Mises Stress (epoch {epoch})')
                    plt.colorbar(cf2, ax=axs[1])
                    plt.tight_layout()
                    os.makedirs(cfg.output_dir, exist_ok=True)
                    plt.savefig(os.path.join(
                        cfg.output_dir, f'combined_results_epoch_{epoch:05d}.png'),
                        dpi=cfg.plot_dpi)
                    plt.close(fig)
                    print(f"Saved intermediate results at epoch {epoch}")
            except Exception as e:
                print(f"!! intermediate plot failed at epoch {epoch}: {e}")
    return history


def train_lbfgs(model, weights, branch_input, load_params):
    print("=" * 78)
    print("LBFGS refinement")
    print("=" * 78)
    optimizer = torch.optim.LBFGS(
        list(model.parameters()) + list(weights.parameters()),
        lr=0.8, max_iter=train_cfg.lbfgs_steps,
        history_size=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss, _, _, _, _ = total_loss(model, weights, branch_input,
                                      load_params, epoch=train_cfg.adam_epochs)
        loss.backward()
        return loss

    optimizer.step(closure)
    print("LBFGS finished")


def save_model(model, weights):
    torch.save({
        "model": model.state_dict(),
        "weights": weights.state_dict()
    }, train_cfg.save_path)
    print("Saved:", train_cfg.save_path)


def predict_grid(model, t_value=1.0, nx=None, ny=None,
                 branch_input=None, load_params=None):
    if nx is None: nx = cfg.grid_nx
    if ny is None: ny = cfg.grid_ny
    with torch.enable_grad():
        x = torch.linspace(0, cfg.Lx, nx, device=device)
        y = torch.linspace(0, cfg.Ly, ny, device=device)
        X, Y = torch.meshgrid(x, y, indexing="ij")
        xx = X.reshape(-1, 1)
        yy = Y.reshape(-1, 1)
        tt = torch.ones_like(xx) * t_value

        if branch_input is None:
            branch_input, load_params = generate_branch_input()

        q = field_quantities(model, xx, yy, tt, branch_input, load_params=load_params)

        ux = q["ux"].reshape(nx, ny)
        uy = q["uy"].reshape(nx, ny)
        T = q["T"].reshape(nx, ny)
        vm = q["vm"].reshape(nx, ny)

        return (X.detach().cpu(), Y.detach().cpu(),
                ux.detach().cpu(), uy.detach().cpu(),
                T.detach().cpu(), vm.detach().cpu())


def predict_grid_mechanical(model, t_value=1.0, nx=None, ny=None,
                             branch_input=None, load_params=None):
    if nx is None: nx = cfg.grid_nx
    if ny is None: ny = cfg.grid_ny
    with torch.enable_grad():
        x = torch.linspace(0, cfg.Lx, nx, device=device)
        y = torch.linspace(0, cfg.Ly, ny, device=device)
        X, Y = torch.meshgrid(x, y, indexing="ij")
        xx = X.reshape(-1, 1)
        yy = Y.reshape(-1, 1)
        tt = torch.ones_like(xx) * t_value
        if branch_input is None:
            branch_input, load_params = generate_branch_input()
        q = field_quantities(model, xx, yy, tt, branch_input, load_params=load_params)
        fields = {
            "ux": q["ux"].reshape(nx, ny),
            "uy": q["uy"].reshape(nx, ny),
            "T": q["T"].reshape(nx, ny),
            "vm": q["vm"].reshape(nx, ny),
            "sxx": q["sxx"].reshape(nx, ny),
            "syy": q["syy"].reshape(nx, ny),
            "sxy": q["sxy"].reshape(nx, ny),
            "szz": q["szz"].reshape(nx, ny),
        }
        return (X.detach().cpu(), Y.detach().cpu(),
                *(v.detach().cpu() for v in fields.values()))


def _mse(x):
    return torch.mean(x ** 2)


def _scalar(x):
    return float(x.detach().cpu().item())


def evaluate_case_diagnostics(model, params, n=3000):
    model.eval()
    branch_input, _ = generate_branch_input(params=params)

    x, y, t = sample_domain(n)
    q = field_quantities(model, x, y, t, branch_input, load_params=params)
    heat_res = normalized_heat_residual(q)
    rxn, ryn = normalized_momentum_residual(q)

    xu, yu, tu = sample_upper(max(n // 2, 1))
    xl, yl, tl = sample_lower(max(n // 2, 1))
    xub, yub, tub = sample_upper_bulk(max(n // 2, 1))
    xlb, ylb, tlb = sample_lower_bulk(max(n // 2, 1))
    qu = field_quantities(model, xu, yu, tu, branch_input, load_params=params)
    ql = field_quantities(model, xl, yl, tl, branch_input, load_params=params)
    qub = field_quantities(model, xub, yub, tub, branch_input, load_params=params)
    qlb = field_quantities(model, xlb, ylb, tlb, branch_input, load_params=params)

    xt, yt, tt = sample_top(max(n // 2, 1))
    qt = field_quantities(model, xt, yt, tt, branch_input, load_params=params)
    eps_t = evaluate_load(tt, params)
    uy_target = -eps_t * cfg.Ly

    xb, yb, tb = sample_bottom(max(n // 2, 1))
    qb = field_quantities(model, xb, yb, tb, branch_input, load_params=params)

    xi, yi, ti = sample_interface(max(n // 2, 1))
    delta = cfg.interface_delta
    qi_u = field_quantities(model, xi, yi + delta, ti, branch_input, load_params=params)
    qi_l = field_quantities(model, xi, yi - delta, ti, branch_input, load_params=params)
    sigma_scale = mat.E1 * max(cfg.eps_max, 1.0e-3)
    syy_jump = qi_u["syy"] - qi_l["syy"]
    sxy_jump = qi_u["sxy"] - qi_l["sxy"]

    def mean_abs(z):
        return _scalar(torch.mean(torch.abs(z)))

    def mean_val(z):
        return _scalar(torch.mean(z))

    def max_abs(z):
        return _scalar(torch.max(torch.abs(z)))

    metrics = {
        "heat_RMS": _scalar(torch.sqrt(_mse(heat_res))),
        "momentum_x_RMS": _scalar(torch.sqrt(_mse(rxn))),
        "momentum_y_RMS": _scalar(torch.sqrt(_mse(ryn))),
        "momentum_xy_weighted_RMS": _scalar(
            torch.sqrt(_mse(rxn) + float(momentum_y_multiplier(None)) * _mse(ryn))
        ),
        "top_temperature_RMS": _scalar(torch.sqrt(_mse(qt["T"] - cfg.T_hot))),
        "top_displacement_RMS": _scalar(torch.sqrt(_mse(qt["uy"] - uy_target))),
        "top_ux_RMS": _scalar(torch.sqrt(_mse(qt["ux"]))),
        "bottom_ux_RMS": _scalar(torch.sqrt(_mse(qb["ux"]))),
        "bottom_uy_RMS": _scalar(torch.sqrt(_mse(qb["uy"]))),
        "bottom_flux_RMS": _scalar(torch.sqrt(_mse(qb["k"] * qb["T_y"]))),
        "max_von_Mises": _scalar(torch.max(q["vm"])),
        "mean_temperature": _scalar(torch.mean(q["T"])),

        "upper_vm_mean": mean_val(qu["vm"]),
        "upper_vm_max": _scalar(torch.max(qu["vm"])),
        "lower_vm_mean": mean_val(ql["vm"]),
        "lower_vm_max": _scalar(torch.max(ql["vm"])),
        "upper_bulk_vm_mean": mean_val(qub["vm"]),
        "upper_bulk_vm_max": _scalar(torch.max(qub["vm"])),
        "lower_bulk_vm_mean": mean_val(qlb["vm"]),
        "lower_bulk_vm_max": _scalar(torch.max(qlb["vm"])),
        "upper_bulk_syy_abs_mean": mean_abs(qub["syy"]),
        "lower_bulk_syy_abs_mean": mean_abs(qlb["syy"]),
        "upper_bulk_sxx_abs_mean": mean_abs(qub["sxx"]),
        "lower_bulk_sxx_abs_mean": mean_abs(qlb["sxx"]),
        "upper_bulk_hydrostatic_abs_mean": mean_abs(qub["sigma_h"]),
        "lower_bulk_hydrostatic_abs_mean": mean_abs(qlb["sigma_h"]),
        "upper_syy_mean": mean_val(qu["syy"]),
        "upper_syy_abs_mean": mean_abs(qu["syy"]),
        "lower_syy_mean": mean_val(ql["syy"]),
        "lower_syy_abs_mean": mean_abs(ql["syy"]),
        "upper_sxx_mean": mean_val(qu["sxx"]),
        "lower_sxx_mean": mean_val(ql["sxx"]),
        "upper_szz_mean": mean_val(qu["szz"]),
        "lower_szz_mean": mean_val(ql["szz"]),

        "upper_abs_eps_yy_mean": mean_abs(qu["eps_yy"]),
        "lower_abs_eps_yy_mean": mean_abs(ql["eps_yy"]),
        "upper_abs_eps_m_yy_mean": mean_abs(qu["eps_m_yy"]),
        "lower_abs_eps_m_yy_mean": mean_abs(ql["eps_m_yy"]),

        "interface_syy_jump_abs_mean": mean_abs(syy_jump),
        "interface_syy_jump_abs_max": max_abs(syy_jump),
        "interface_upper_syy_abs_mean": mean_abs(qi_u["syy"]),
        "interface_lower_syy_abs_mean": mean_abs(qi_l["syy"]),
        "interface_sxy_jump_abs_mean": mean_abs(sxy_jump),
        "interface_sxy_jump_abs_max": max_abs(sxy_jump),
        "stress_reference_E1_epsmax": float(sigma_scale),
    }

    metrics["interface_syy_continuity_ratio"] = (
        metrics["interface_syy_jump_abs_mean"] /
        (0.5 * (metrics["upper_syy_abs_mean"] + metrics["lower_syy_abs_mean"]) + 1e-12)
    )
    metrics["upper_sxy_abs_mean"] = mean_abs(qu["sxy"])
    metrics["lower_sxy_abs_mean"] = mean_abs(ql["sxy"])
    metrics["interface_sxy_continuity_ratio"] = (
        metrics["interface_sxy_jump_abs_mean"] /
        (0.5 * (metrics["upper_sxy_abs_mean"] + metrics["lower_sxy_abs_mean"]) + 1e-12)
    )

    ic = interface_loss_components(model, max(n // 2, 1), branch_input, params)
    for key, val in ic.items():
        metrics[key] = _scalar(val)

    metrics["upper_lower_abs_eps_yy_ratio"] = (
        metrics["upper_abs_eps_yy_mean"] /
        (metrics["lower_abs_eps_yy_mean"] + 1e-12)
    )
    metrics["upper_lower_elastic_epsyy_ratio"] = (
        metrics["upper_abs_eps_m_yy_mean"] /
        (metrics["lower_abs_eps_m_yy_mean"] + 1e-12)
    )
    metrics["lower_upper_bulk_vm_ratio"] = (
        metrics["lower_bulk_vm_mean"] /
        (metrics["upper_bulk_vm_mean"] + 1e-12)
    )
    metrics["lower_upper_bulk_syy_abs_ratio"] = (
        metrics["lower_bulk_syy_abs_mean"] /
        (metrics["upper_bulk_syy_abs_mean"] + 1e-12)
    )
    metrics["lower_upper_bulk_hydrostatic_abs_ratio"] = (
        metrics["lower_bulk_hydrostatic_abs_mean"] /
        (metrics["upper_bulk_hydrostatic_abs_mean"] + 1e-12)
    )
    metrics["interface_syy_symmetric_error_ratio"] = (
        metrics["interface_syy_jump_abs_mean"] /
        (0.5 * (metrics["interface_upper_syy_abs_mean"] +
                 metrics["interface_lower_syy_abs_mean"]) + 1e-12)
    ) if "interface_upper_syy_abs_mean" in metrics else metrics["interface_syy_continuity_ratio"]
    metrics["expected_series_strain_ratio_E"] = float(mat.E2 / mat.E1)
    M1 = mat.E1 * (1.0 - mat.nu1) / ((1.0 + mat.nu1) * (1.0 - 2.0 * mat.nu1))
    M2 = mat.E2 * (1.0 - mat.nu2) / ((1.0 + mat.nu2) * (1.0 - 2.0 * mat.nu2))
    metrics["plane_strain_constrained_modulus_upper"] = float(M1)
    metrics["plane_strain_constrained_modulus_lower"] = float(M2)
    metrics["expected_plane_strain_strain_ratio_M"] = float(M2 / M1)
    return metrics


def plot_load_history(params, name="load_history"):
    os.makedirs(cfg.output_dir, exist_ok=True)
    t = torch.linspace(0, cfg.t_final, 800, device=device).reshape(-1, 1)
    with torch.no_grad():
        eps = evaluate_load(t, params)
    tt = t.cpu().numpy().ravel()
    ee = eps.cpu().numpy().ravel()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tt, ee, linewidth=2.0)
    ax.axhline(0.0, linewidth=0.8)
    ax.set_xlabel("Time"); ax.set_ylabel("Generalized strain")
    ax.set_title("Generalized load / strain history")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, f"{name}_load_history.png")
    fig.savefig(path, dpi=300); plt.close(fig)
    return path


def plot_field(X, Y, Z, title, filename, cmap="turbo", label=None, log=False):
    os.makedirs(cfg.output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    if log:
        positive = Z[np.isfinite(Z) & (Z > 0)]
        if positive.size > 0:
            vmin = max(np.percentile(positive, 1), 1.0e-12)
            vmax = max(np.percentile(positive, 99.5), vmin * 10.0)
            pcm = ax.pcolormesh(X, Y, np.maximum(Z, vmin), shading="auto",
                                cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax))
        else:
            pcm = ax.pcolormesh(X, Y, Z, shading="auto", cmap=cmap)
    else:
        pcm = ax.pcolormesh(X, Y, Z, shading="auto", cmap=cmap)
    ax.axhline(cfg.interface_y, linestyle="--", linewidth=1.0)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    ax.set_title(title); ax.set_aspect("equal")
    cb = fig.colorbar(pcm, ax=ax)
    if label: cb.set_label(label)
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, filename)
    fig.savefig(path, dpi=300); plt.close(fig)
    return path


def plot_deformed_field(X, Y, ux, uy, Z, field_name="T", scale=1.0, name="deformed"):
    Xd = X.numpy() + scale * ux.numpy()
    Yd = Y.numpy() + scale * uy.numpy()
    Z = Z.numpy()
    titles = {"T": "Temperature on deformed configuration",
              "vm": "von Mises on deformed configuration",
              "sxx": r"$\sigma_{xx}$ on deformed configuration",
              "syy": r"$\sigma_{yy}$ on deformed configuration"}
    labels = {"T": "Temperature [C]", "vm": "von Mises stress",
              "sxx": r"$\sigma_{xx}$", "syy": r"$\sigma_{yy}$"}
    os.makedirs(cfg.output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    pcm = ax.pcolormesh(Xd, Yd, Z, shading="auto", cmap="turbo")
    ax.axhline(cfg.interface_y, linestyle="--", linewidth=1.0)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    ax.set_title(titles.get(field_name, field_name) + f" | scale={scale:g}")
    ax.set_aspect("equal")
    cb = fig.colorbar(pcm, ax=ax); cb.set_label(labels.get(field_name, field_name))
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, f"{name}_{field_name}_deformed.png")
    fig.savefig(path, dpi=300); plt.close(fig)
    return path


def plot_time_snapshots(model, params, name="time_snapshots"):
    os.makedirs(cfg.output_dir, exist_ok=True)
    fractions = np.linspace(0.0, 1.0, cfg.grid_nt)
    branch_input, _ = generate_branch_input(params=params)
    for f in fractions:
        X, Y, ux, uy, T, vm = predict_grid(
            model, t_value=float(f), branch_input=branch_input, load_params=params)
        tag = f"{f:.2f}".replace(".", "p")
        plot_field(X.numpy(), Y.numpy(), T.numpy(),
                   f"Temperature, t/Tfinal = {f:.2f}",
                   f"{name}_T_{tag}.png", label="Temperature [C]")
        plot_field(X.numpy(), Y.numpy(), vm.numpy(),
                   f"von Mises, t/Tfinal = {f:.2f}",
                   f"{name}_VM_{tag}.png", label="von Mises stress", log=True)


def run_manual_load_test(model, A=0.033, w=1.10, phi=0.30, c2=0.10, w2=1.80,
                         name="manual_case", plot_deformation_scale=1.0):
    print("\n" + "=" * 78)
    print(f"Manual load test: {name}")
    print(f"  A={A}, w={w}, phi={phi}, c2={c2}, w2={w2}")
    print("=" * 78)

    params = make_params_from_scalars(A, w, phi, c2, w2)
    branch_input, _ = generate_branch_input(params=params)

    metrics = evaluate_case_diagnostics(model, params, n=3000)
    print("Residual / boundary diagnostics:")
    for k, v in metrics.items():
        print(f"  {k:32s}: {v:.6e}")

    load_path = plot_load_history(params, name=name)

    (X, Y, ux, uy, T, vm, sxx, syy, sxy, szz) = predict_grid_mechanical(
        model, t_value=1.0, branch_input=branch_input, load_params=params)

    print("\n关键物理判断 [v41]:")
    print(f"  Upper total |eps_yy| mean : {metrics['upper_abs_eps_yy_mean']:.6e}")
    print(f"  Lower total |eps_yy| mean : {metrics['lower_abs_eps_yy_mean']:.6e}")
    print(f"  Upper/Lower total ratio   : {metrics['upper_lower_abs_eps_yy_ratio']:.4f}")
    print(f"  Upper elastic |eps_m_yy|  : {metrics['upper_abs_eps_m_yy_mean']:.6e}")
    print(f"  Lower elastic |eps_m_yy|  : {metrics['lower_abs_eps_m_yy_mean']:.6e}")
    print(f"  Upper/Lower elastic ratio : {metrics['upper_lower_elastic_epsyy_ratio']:.4f}  [E2/E1 ref={metrics['expected_series_strain_ratio_E']:.1f}x]")
    print(f"  Plane-strain M ratio ref   : {metrics['expected_plane_strain_strain_ratio_M']:.4f}x")
    print(f"  Upper sigma_yy mean      : {metrics['upper_syy_mean']:.6e}")
    print(f"  Lower sigma_yy mean      : {metrics['lower_syy_mean']:.6e}")
    print(f"  Interface traction ratio : {metrics['interface_syy_continuity_ratio']:.6e}  ← 期望 < 0.05")
    print(f"  Upper VM mean            : {metrics['upper_vm_mean']:.6e}")
    print(f"  Lower VM mean            : {metrics['lower_vm_mean']:.6e}")
    print(f"  Upper bulk VM mean       : {metrics['upper_bulk_vm_mean']:.6e}")
    print(f"  Lower bulk VM mean       : {metrics['lower_bulk_vm_mean']:.6e}")
    print(f"  Lower/Upper bulk VM ratio: {metrics['lower_upper_bulk_vm_ratio']:.4f}")
    print(f"  Upper bulk |syy| mean    : {metrics['upper_bulk_syy_abs_mean']:.6e}")
    print(f"  Lower bulk |syy| mean    : {metrics['lower_bulk_syy_abs_mean']:.6e}")
    print(f"  Lower/Upper bulk |syy|   : {metrics['lower_upper_bulk_syy_abs_ratio']:.4f}")

    paths = {"load_history": load_path}
    paths["temperature"] = plot_field(
        X.numpy(), Y.numpy(), T.numpy(), "Temperature field",
        f"{name}_temperature.png", label="Temperature [C]")
    paths["von_mises"] = plot_field(
        X.numpy(), Y.numpy(), vm.numpy(), "von Mises stress field (3D plane strain)",
        f"{name}_von_mises.png", label="von Mises stress", log=True)
    paths["syy"] = plot_field(
        X.numpy(), Y.numpy(), syy.numpy(), "Normal stress sigma_yy",
        f"{name}_syy.png", label=r"sigma_yy")
    paths["szz"] = plot_field(
        X.numpy(), Y.numpy(), szz.numpy(), "Out-of-plane stress sigma_zz",
        f"{name}_szz.png", label=r"sigma_zz")
    paths["ux"] = plot_field(
        X.numpy(), Y.numpy(), ux.numpy(), "x displacement",
        f"{name}_ux.png", label="ux [mm]")
    paths["uy"] = plot_field(
        X.numpy(), Y.numpy(), uy.numpy(), "y displacement",
        f"{name}_uy.png", label="uy [mm]")

    paths["temperature_deformed"] = plot_deformed_field(
        X, Y, ux, uy, T, field_name="T",
        scale=plot_deformation_scale, name=name)
    paths["von_mises_deformed"] = plot_deformed_field(
        X, Y, ux, uy, vm, field_name="vm",
        scale=plot_deformation_scale, name=name)

    json_path = os.path.join(cfg.output_dir, f"{name}_diagnostics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "parameters": {"A": A, "w": w, "phi": phi, "c2": c2, "w2": w2},
            "metrics": metrics,
        }, f, ensure_ascii=False, indent=2)
    paths["diagnostics"] = json_path

    print("\nGenerated files:")
    for k, p in paths.items():
        print(f"  {k:24s}: {p}")
    print("=" * 78)

    return {"params": params, "metrics": metrics, "paths": paths}


def run_test_interface(model, A=None, w=None, phi=None, c2=None, w2=None,
                       name="custom_test", interactive=False,
                       deformation_scale=1.0, make_time_snapshots=True):
    if interactive:
        print("\n" + "=" * 78)
        print("v41 | GENERALIZED LOAD TEST INTERFACE")
        print("=" * 78)

        def ask_float(label, default):
            raw = input(f"{label} [{default}]: ").strip()
            return float(default) if raw == "" else float(raw)

        A = ask_float("A", 0.033 if A is None else A)
        w = ask_float("w", 1.10 if w is None else w)
        phi = ask_float("phi", 0.30 if phi is None else phi)
        c2 = ask_float("c2", 0.10 if c2 is None else c2)
        w2 = ask_float("w2", 1.80 if w2 is None else w2)
        raw_name = input(f"Case name [{name}]: ").strip()
        if raw_name:
            name = raw_name

    A = 0.033 if A is None else float(A)
    w = 1.10 if w is None else float(w)
    phi = 0.30 if phi is None else float(phi)
    c2 = 0.10 if c2 is None else float(c2)
    w2 = 1.80 if w2 is None else float(w2)

    result = run_manual_load_test(
        model, A=A, w=w, phi=phi, c2=c2, w2=w2,
        name=name, plot_deformation_scale=deformation_scale)

    if make_time_snapshots:
        params = make_params_from_scalars(A=A, w=w, phi=phi, c2=c2, w2=w2)
        plot_time_snapshots(model, params, name=f"{name}_time")

    return result


def run_multiple_manual_tests(model):
    cases = [
        {"A": 0.025, "w": 0.85, "phi": 0.00, "c2": 0.00, "w2": 1.80, "name": "case_low_load"},
        {"A": 0.033, "w": 1.10, "phi": 0.30, "c2": 0.10, "w2": 1.80, "name": "case_reference"},
        {"A": 0.040, "w": 1.35, "phi": 1.00, "c2": 0.18, "w2": 2.30, "name": "case_high_load"},
    ]
    outputs = []
    for case in cases:
        outputs.append(run_manual_load_test(
            model, **case, plot_deformation_scale=1.0))
    return outputs


def run_random_generalization_test(model, n_cases=10, seed=20260912,
                                   save_summary=True):
    rng = np.random.default_rng(seed)
    rows = []

    print("\n" + "=" * 78)
    print(f"Random generalized-load operator test: {n_cases} cases")
    print("=" * 78)

    for i in range(n_cases):
        A = float(rng.uniform(0.020, 0.040))
        w = float(rng.uniform(0.80, 1.40))
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        c2 = float(rng.uniform(0.0, 0.20))
        w2 = float(rng.uniform(1.50, 2.50))

        params = make_params_from_scalars(A=A, w=w, phi=phi, c2=c2, w2=w2)
        metrics = evaluate_case_diagnostics(model, params, n=1500)

        rows.append({"case": i + 1, "A": A, "w": w, "phi": phi,
                     "c2": c2, "w2": w2, **metrics})

        print(f"Case {i+1:02d} | A={A:.4f} w={w:.3f} phi={phi:.3f} "
              f"c2={c2:.3f} w2={w2:.3f} | "
              f"Heat={metrics['heat_RMS']:.3e} | "
              f"Mom={max(metrics['momentum_x_RMS'], metrics['momentum_y_RMS']):.3e} | "
              f"TopUy={metrics['top_displacement_RMS']:.3e} | "
              f"epsRatio(elastic)={metrics['upper_lower_elastic_epsyy_ratio']:.1f}")

    summary = {}
    for key in rows[0]:
        if key in {"case", "A", "w", "phi", "c2", "w2"}:
            continue
        vals = np.asarray([r[key] for r in rows], dtype=float)
        summary[key + "_mean"] = float(vals.mean())
        summary[key + "_max"] = float(vals.max())
        summary[key + "_p95"] = float(np.percentile(vals, 95))

    print("\nGeneralization summary:")
    for k, v in summary.items():
        print(f"  {k:32s}: {v:.6e}")

    if save_summary:
        os.makedirs(cfg.output_dir, exist_ok=True)
        json_path = os.path.join(cfg.output_dir, "random_generalization_summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"n_cases": n_cases, "seed": seed,
                       "cases": rows, "summary": summary},
                      f, ensure_ascii=False, indent=2)

        csv_path = os.path.join(cfg.output_dir, "random_generalization_cases.csv")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        print(f"\nSaved: {json_path}")
        print(f"Saved: {csv_path}")

    return {"cases": rows, "summary": summary}


if __name__ == "__main__":

    os.makedirs(cfg.output_dir, exist_ok=True)

    model = PIDeepONetThermoMechanical().to(device)
    weights = AdaptiveWeights().to(device)

    print("\nV41 training mode: FROM SCRATCH")
    print(f"Adam epochs = {train_cfg.adam_epochs}")
    print(f"LBFGS steps = {train_cfg.lbfgs_steps}")

    print("\n" + "=" * 78)
    print("[训练前 sanity check]")
    print(f"  disp_scale 值           = {float(model.disp_scale):.6e}")
    print(f"  disp_scale 类型          = {type(model.disp_scale).__name__}")
    print(f"  是否在 model.parameters 里 = "
          f"{any(p is model.disp_scale for p in model.parameters())}")
    print(f"  期望值 eps_max * Ly     = {cfg.eps_max * cfg.Ly:.6e}")

    w_std = float(model.output_layer.weight.detach().std())
    print(f"  output_layer 权重 std    = {w_std:.6e}  (小初始化)")
    print(f"  L2 正则强度             = {cfg.output_l2_lambda}")
    print(f"  Momentum-y curriculum   = {cfg.momentum_y_multiplier_start} -> {cfg.momentum_y_multiplier_end}")
    print(f"  Momentum-y curriculum epochs = {cfg.momentum_y_curriculum_epochs}")
    print(f"  Interface weight floor  = {cfg.interface_weight_floor}")
    print(f"  Dedicated normal penalty weight = {cfg.interface_normal_penalty_start} -> {cfg.interface_normal_penalty_end}")
    print(f"  Normal penalty ramp epochs = {cfg.interface_normal_penalty_ramp_epochs}")
    print(f"  Interface shear multiplier  = {cfg.interface_shear_multiplier}")
    print(f"  Dedicated shear penalty weight = {cfg.interface_shear_penalty_weight}")
    print(f"  Interface delta             = {cfg.interface_delta}")
    print(f"  Adaptive normal candidates  = {cfg.interface_adaptive_candidates}")
    print(f"  Adaptive normal top-k       = {cfg.interface_adaptive_topk}")
    print(f"  Adaptive probe samples      = {cfg.interface_adaptive_probe_samples}")
    print(f"  Adaptive full samples       = {cfg.interface_adaptive_full_samples}")
    print(f"  High-load anchor count      = {cfg.interface_high_load_anchor_count}")
    print("  High-load anchors           = [(0.040,1.35,1.00,0.18,2.30), (0.040,1.40,1.00,0.20,2.50)]")
    print(f"  Bulk exclusion band         = {cfg.bulk_exclusion} mm")

    print(f"  compliance-aware base interface = y = {cfg.interface_y} mm "
          f"(normalized {cfg.interface_y/cfg.Ly:.3f})")
    h_u = cfg.Ly - cfg.interface_y
    h_l = cfg.interface_y
    C_u = h_u / mat.E1
    C_l = h_l / mat.E2
    beta = C_l / (C_u + C_l)
    print(f"  Upper compliance h/E          = {C_u:.6e}")
    print(f"  Lower compliance h/E          = {C_l:.6e}")
    print(f"  Interface displacement share  = {beta:.6f} of total U")
    print(f"  Upper displacement share      = {1.0-beta:.6f} of total U")
    print(f"  Expected elastic strain ratio = {mat.E2/mat.E1:.2f}x (E2/E1)")
    print("=" * 78)

    assert not any(p is model.disp_scale for p in model.parameters()), \
        "FATAL: disp_scale 不应出现在 model.parameters() 中"
    assert abs(float(model.disp_scale) - cfg.eps_max * cfg.Ly) < 1e-6, \
        f"FATAL: disp_scale 应为 {cfg.eps_max * cfg.Ly}"

    if SKIP_TRAINING:
        print("\nSKIP_TRAINING = True，直接进入测试（需要已有 checkpoint）\n")
        if os.path.exists(train_cfg.save_path):
            checkpoint = torch.load(train_cfg.save_path, map_location=device)
            model.load_state_dict(checkpoint["model"], strict=True)
            weights.load_state_dict(checkpoint["weights"], strict=True)
            print(f"Loaded: {train_cfg.save_path}")
        else:
            print(f"!! 未找到 {train_cfg.save_path}，将使用随机初始化模型进行测试。")
    else:
        print(f"\n[Adam training] 0 -> {train_cfg.adam_epochs}\n")
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(weights.parameters()),
            lr=train_cfg.lr
        )

        n_opt = sum(len(pg["params"]) for pg in optimizer.param_groups)
        n_model = sum(1 for _ in model.parameters())
        n_weights = sum(1 for _ in weights.parameters())
        print(f"[sanity] optimizer 参数总数 = {n_opt} "
              f"(model={n_model} + weights={n_weights})")
        assert n_opt == n_model + n_weights, \
            f"FATAL: optimizer 参数数 {n_opt} != model+weights {n_model}+{n_weights}"

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(train_cfg.adam_epochs, 1),
            eta_min=1e-6)

        history = train_adam(model, weights, optimizer, scheduler,
                             start_epoch=0)
        save_model(model, weights)

        print("=" * 78)
        print(f"LBFGS refinement: {train_cfg.lbfgs_steps} steps")
        print("=" * 78)
        branch, load_params = generate_branch_input()
        train_lbfgs(model, weights, branch, load_params)
        save_model(model, weights)

    print("\nRunning test suite...\n")

    run_manual_load_test(
        model,
        A=0.033, w=1.10, phi=0.30, c2=0.10, w2=1.80,
        name="my_case_01", plot_deformation_scale=1.0)

    ref_params = make_params_from_scalars(
        A=0.033, w=1.10, phi=0.30, c2=0.10, w2=1.80)
    plot_time_snapshots(model, ref_params, name="reference_time")

    run_multiple_manual_tests(model)
    run_random_generalization_test(model, n_cases=10)

    print("\nAll v41 from-scratch tests finished.")
    print(f"Results directory: {cfg.output_dir}")