"""Prospective readout definitions. Importing this module loads no FlyVis model."""
import numpy as np

from endpoint_thresholds import threshold_cmp

CELL_TYPES = ('T4b', 'T5b', 'T4a', 'T5a')
OPPONENT = np.array([.5, .5, -.5, -.5])
KEYS = ('opponent', *CELL_TYPES, 'rectified_opponent', 'flow_x')


def central_cells(types, u, v):
    """One index array per subtype. Coordinates are signed axial coordinates."""
    u, v = np.asarray(u), np.asarray(v)
    types = np.asarray(types).astype(str)
    if u.shape != v.shape or types.shape != u.shape or u.ndim != 1:
        raise ValueError('incompatible node arrays')
    mask = np.maximum.reduce([abs(u),abs(v),abs(u+v)])<=5
    groups = []
    for cell in CELL_TYPES:
        ix = np.flatnonzero(mask & (types==cell))
        if len(ix)!=91 or len(set(zip(u[ix],v[ix])))!=91:
            raise ValueError(f'{cell}: expected one neuron at each central coordinate')
        groups.append(ix)
    return groups


def cellular_series(state, groups):
    """One raw and rectified score per sample and Euler update, before averaging."""
    state = np.asarray(state)
    if state.ndim!=3 or len(groups)!=4:
        raise ValueError('use [batch, updates, full graph] and four central groups')
    raw, rect = [], []
    for ix in groups:
        x = state[...,ix]
        raw.append(x.mean(axis=-1,dtype=np.float64))
        rect.append(np.maximum(x,0).mean(axis=-1,dtype=np.float64))
    raw = np.stack(raw,axis=-1)
    return {**{name:raw[...,i] for i,name in enumerate(CELL_TYPES)},
            'opponent':raw@OPPONENT,'rectified_opponent':np.stack(rect,axis=-1)@OPPONENT}


def flow_decoder(view, checkpoint='best'):
    """C2 use only. Require weights explicitly; the FlyVis helper tolerates missing heads."""
    from flyvis.utils.chkpt_utils import get_from_state_dict
    path = view.get_checkpoint(checkpoint)
    if path is None:
        raise ValueError('missing official checkpoint')
    state = get_from_state_dict(path, 'decoder')
    if not state or 'flow' not in state or not state['flow']:
        raise ValueError('missing trained flow decoder')
    decoder = view.init_decoder(checkpoint=checkpoint)['flow']
    # Checkpoint recovery can warn and continue. Strictly match every buffer and weight.
    decoder.load_state_dict(state['flow'],strict=True)
    return decoder.cpu().eval()


def flow_series(activity, decoder, extent):
    """Horizontal flow per sample and Euler update. CPU activity in native full-node order."""
    import torch
    from flyvis.utils.hex_utils import get_hex_coords
    u,v = get_hex_coords(extent)
    roi = np.flatnonzero(np.maximum.reduce([abs(u),abs(v),abs(u+v)])<=5)
    if (len(roi)!=91 or not np.array_equal(u-u.min(),decoder.u)
            or not np.array_equal(v-v.min(),decoder.v)):
        raise ValueError('decoder hexal order differs from expected signed axial grid')
    if decoder.training:
        raise ValueError('flow head must be in evaluation mode')
    with torch.inference_mode():
        inputs = torch.as_tensor(activity,dtype=torch.float32,device='cpu')
        output = decoder(inputs)
        if output.shape!=(*inputs.shape[:2],2,len(u)):
            raise ValueError('expected a dense two-component flow field')
        return output[:,:,0,roi].to(dtype=torch.float64).mean(dim=-1).numpy()


def mirror_difference(series):
    """Input [phase, mirror (+v,-v), scored Euler update]; output one D per phase."""
    data = np.asarray(series,dtype=np.float64)
    if data.ndim!=3 or data.shape[1]!=2 or data.shape[0]==0 or data.shape[2]==0:
        raise ValueError('expected nonempty phase x two-mirror x update series')
    means = data.mean(axis=-1)
    return (means[:,0]-means[:,1])/2


def provisional_sign(two_hz_raw):
    """Find the common strict sign before estimating the positive in-band peak."""
    values = np.asarray(two_hz_raw, dtype=float)
    if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)):
        return 0
    return 1 if np.all(values > 0) else -1 if np.all(values < 0) else 0


def orientation(two_hz_raw, positive_peak, *, phase_count=4):
    """Final orientation requires every signed 2-Hz phase to clear the zero band."""
    values = np.asarray(two_hz_raw, dtype=float)
    if values.shape != (phase_count,) or not np.isfinite(positive_peak) or positive_peak <= 0:
        return 0
    sign = provisional_sign(values)
    if sign and all(threshold_cmp(sign * x / positive_peak, 0) > 0 for x in values):
        return sign
    return 0
