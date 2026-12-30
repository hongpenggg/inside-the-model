# NumPy port of selective_scan_ref (scan.py) and Mamba.forward / Mamba.step (m1.py, non-fast path).
# Layout follows the reference: (B, D, L) inside, weights as in torch modules.
import json
import numpy as np

def softplus(x): return np.logaddexp(0.0, x)
def silu(x): return x / (1.0 + np.exp(-x))

def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    if delta_bias is not None: delta = delta + delta_bias[..., None]
    if delta_softplus: delta = softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    x = np.zeros((batch, dim, dstate)); ys = []; states = []
    deltaA = np.exp(np.einsum('bdl,dn->bdln', delta, A))
    deltaB_u = np.einsum('bdl,bnl,bdl->bdln', delta, B, u)      # B.dim() == 3
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        ys.append(np.einsum('bdn,bn->bd', x, C[:, :, i])); states.append(x.copy())
    y = np.stack(ys, axis=2)
    out = y if D is None else y + u * D[:, None]
    if z is not None: out = out * silu(z)
    return out, states, delta

def conv1d_depthwise(x, w, b, padding):   # torch Conv1d with groups = channels (cross-correlation)
    Bn, D, L = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding)))
    K = w.shape[2]
    out = np.zeros((Bn, D, xp.shape[2] - K + 1))
    for t in range(out.shape[2]):
        out[:, :, t] = np.einsum('bdk,dk->bd', xp[:, :, t:t + K], w[:, 0, :]) + b
    return out

def forward(p, hidden):            # hidden: (B, L, d_model)
    B_, L, _ = hidden.shape
    xz = np.einsum('od,bld->bol', p['in_w'], hidden)
    A = -np.exp(p['A_log'])
    Di = A.shape[0]; N = A.shape[1]; R = p['dt_w'].shape[1]; K = p['conv_w'].shape[2]
    x, z = xz[:, :Di], xz[:, Di:]
    x = silu(conv1d_depthwise(x, p['conv_w'], p['conv_b'], K - 1)[..., :L])
    x_dbl = x.transpose(0, 2, 1).reshape(B_ * L, Di) @ p['x_w'].T
    dt, B, C = x_dbl[:, :R], x_dbl[:, R:R + N], x_dbl[:, R + N:]
    dt = (p['dt_w'] @ dt.T).reshape(Di, B_, L).transpose(1, 0, 2)
    B = B.reshape(B_, L, N).transpose(0, 2, 1); C = C.reshape(B_, L, N).transpose(0, 2, 1)
    y, states, delta = selective_scan_ref(x, dt, A, B, C, p['D'], z=z, delta_bias=p['dt_b'], delta_softplus=True)
    out = y.transpose(0, 2, 1) @ p['out_w'].T
    return out, dict(u=x, delta=delta, state=states[-1])

def step(p, hidden, conv_state, ssm_state):   # hidden: (B, d_model)
    xz = hidden @ p['in_w'].T
    A = -np.exp(p['A_log']); Di = A.shape[0]; N = A.shape[1]; R = p['dt_w'].shape[1]
    x, z = xz[:, :Di], xz[:, Di:]
    conv_state[:] = np.roll(conv_state, -1, axis=-1); conv_state[:, :, -1] = x
    x = silu(np.sum(conv_state * p['conv_w'][:, 0, :], axis=-1) + p['conv_b'])
    x_db = x @ p['x_w'].T
    dt, B, C = x_db[:, :R], x_db[:, R:R + N], x_db[:, R + N:]
    dt = softplus(dt @ p['dt_w'].T + p['dt_b'])
    dA = np.exp(np.einsum('bd,dn->bdn', dt, A)); dB = np.einsum('bd,bn->bdn', dt, B)
    ssm_state[:] = ssm_state * dA + x[:, :, None] * dB
    y = np.einsum('bdn,bn->bd', ssm_state, C) + p['D'] * x
    return (y * silu(z)) @ p['out_w'].T

r = np.random.RandomState(7)
def q(*s, lo=-1.0, hi=1.0): return np.round(r.uniform(lo, hi, s), 2)

# 1. scan fixture: L=4, D=2, N=3
u = q(4, 2); dt_raw = q(4, 2); bias = q(2); A_log = q(2, 3); B = q(4, 3); C = q(4, 3); D = q(2)
out, states, delta = selective_scan_ref(u.T[None], dt_raw.T[None], -np.exp(A_log), B.T[None], C.T[None], D,
                                        delta_bias=bias, delta_softplus=True)
scan = dict(u=u, dtRaw=dt_raw, bias=bias, aLog=A_log, B=B, C=C, D=D,
            delta=delta[0].T, y=out[0].T, finalState=states[-1][0])

# 2. block fixture: d_model=2, expand=2, N=3, d_conv=3, dt_rank=2, L=5
dm, Di, N, K, R, L = 2, 4, 3, 3, 2, 5
p = dict(in_w=q(2 * Di, dm), conv_w=q(Di, 1, K), conv_b=q(Di), x_w=q(R + 2 * N, Di), dt_w=q(Di, R),
         dt_b=q(Di, lo=-3, hi=-1), A_log=q(Di, N, lo=0, hi=1.2), D=q(Di, lo=0.5, hi=1.5), out_w=q(dm, Di))
x = q(L, dm, lo=-2, hi=2)
y, aux = forward(p, x[None])
cs = np.zeros((1, Di, K)); ss = np.zeros((1, Di, N))
ys = np.stack([step(p, x[None, t], cs, ss)[0] for t in range(L)])
assert np.allclose(ys, y[0], atol=1e-12), "reference step != reference forward"
block = dict(params=dict(inProj=p['in_w'], convWeight=p['conv_w'][:, 0], convBias=p['conv_b'], xProj=p['x_w'],
                         dtProjWeight=p['dt_w'], dtProjBias=p['dt_b'], aLog=p['A_log'], D=p['D'], outProj=p['out_w']),
             x=x, y=y[0], u=aux['u'][0].T, delta=aux['delta'][0].T, finalState=aux['state'][0])

def conv(o):
    if isinstance(o, dict): return {k: conv(v) for k, v in o.items()}
    if isinstance(o, np.ndarray): return [conv(v) for v in o] if o.ndim > 1 else [float(f"{v:.12g}") for v in o]
    return o
print("export const scanFixture = %s;\nexport const blockFixture = %s;" % (json.dumps(conv(scan)), json.dumps(conv(block))))
