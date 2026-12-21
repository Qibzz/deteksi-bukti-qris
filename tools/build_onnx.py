"""Bangun model.onnx (backbone + head) dari paket web numpy, untuk onnxruntime-web."""
import json, sys, numpy as np, onnx
from onnx import helper, TensorProto, numpy_helper
MODEL_DIR = sys.argv[1]; OUT = sys.argv[2]
man = json.load(open(f'{MODEL_DIR}/manifest.json')); entry = man['models'][0]
spec = json.load(open(f"{MODEL_DIR}/{entry['spec']}")); W = dict(np.load(f"{MODEL_DIR}/{entry['weights']}"))
nodes, inits = [], []
def init(name, arr):
    inits.append(numpy_helper.from_array(np.asarray(arr, np.float32), name)); return name
nodes.append(helper.make_node('Transpose', ['ela'], ['x0'], perm=[0, 3, 1, 2]))
cur, n = 'x0', 0
last_pool = max(i for i, op in enumerate(spec['ops']) if op['op'] == 'maxpool')
last_conv_name = None
for i, op in enumerate(spec['ops']):
    n += 1; out = f't{n}'
    if i == last_pool:
        last_conv_name = cur
    if op['op'] == 'rescale':
        nodes.append(helper.make_node('Mul', [cur, init(f's{n}', [op['scale']])], [out + 'm']))
        nodes.append(helper.make_node('Add', [out + 'm', init(f'o{n}', [op['offset']])], [out]))
    elif op['op'] == 'conv':
        k = W[op['kernel']] * W[op['scale']]                      # BN dilebur: skala masuk ke bobot
        k = np.transpose(k, (3, 2, 0, 1))                         # (kh,kw,cin,cout) -> (cout,cin,kh,kw)
        pad = k.shape[2] // 2
        conv_out = out if op['activation'] == 'linear' else out + 'c'
        nodes.append(helper.make_node('Conv', [cur, init(f'w{n}', k), init(f'b{n}', W[op['shift']])], [conv_out],
                                      kernel_shape=list(k.shape[2:]), pads=[pad, pad, pad, pad]))
        if op['activation'] != 'linear':
            nodes.append(helper.make_node({'relu': 'Relu', 'tanh': 'Tanh', 'sigmoid': 'Sigmoid'}[op['activation']], [conv_out], [out]))
    elif op['op'] == 'maxpool':
        s = int(op['size']); nodes.append(helper.make_node('MaxPool', [cur], [out], kernel_shape=[s, s], strides=[s, s]))
    else:
        raise SystemExit(f'op {op} belum didukung untuk ONNX')
    cur = out
parts = {'gap': helper.make_node('ReduceMean', [cur], ['gap'], axes=[2, 3], keepdims=0),
         'gmp': helper.make_node('ReduceMax', [cur], ['gmp'], axes=[2, 3], keepdims=0)}
for p in spec['head_parts']: nodes.append(parts[p])
nodes.append(helper.make_node('Concat', spec['head_parts'], ['pooled'], axis=1))
nodes.append(helper.make_node('Gemm', ['pooled', init('hk', W['head_kernel']), init('hb', W['head_bias'])], ['logits']))
nodes.append(helper.make_node('Identity', [last_conv_name], ['last_conv']))
graph = helper.make_graph(nodes, 'deteksi_bukti_qris',
                          [helper.make_tensor_value_info('ela', TensorProto.FLOAT, [1, 512, 256, 3])],
                          [helper.make_tensor_value_info('logits', TensorProto.FLOAT, [1, 2]),
                           helper.make_tensor_value_info('last_conv', TensorProto.FLOAT, [1, 128, 64, 32])], inits)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
model.ir_version = 8
onnx.checker.check_model(model); onnx.save(model, OUT)
# bobot Grad-CAM: alpha_k = sum_parts (w_T - w_A) / (u*v); u*v dihitung di JS dari bentuk last_conv
k = W['head_kernel']; ti = man.get('tampered_index', 1); delta = k[:, ti] - k[:, 1 - ti]
K = delta.shape[0] // len(spec['head_parts']); alpha_sum = sum(delta[i*K:(i+1)*K] for i in range(len(spec['head_parts'])))
json.dump({'name': entry['name'], 'threshold': entry['threshold'], 'tampered_index': ti,
           'ela_quality': man['ela_quality'], 'ela_gain': man['ela_gain'],
           'alpha_sum': [float(a) for a in alpha_sum]}, open(OUT.replace('.onnx', '.json'), 'w'))
print('ok', OUT)
