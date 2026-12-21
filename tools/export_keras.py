"""Konversi model Keras (.keras) hasil notebook penelitian ke paket web (numpy).

Dipakai oleh notebook `tools/ekspor_model_web.ipynb` di Colab. Output per model:
  <name>_spec.json    : daftar operasi backbone + susunan kepala
  <name>_weights.npz  : bobot float32, BatchNorm sudah dilebur ke konvolusi
"""
from __future__ import annotations

import json
import os

import numpy as np


def _activation_name(layer) -> str:
    act = getattr(layer, "activation", None)
    name = getattr(act, "__name__", None) or (act if isinstance(act, str) else "linear")
    if name not in {"linear", "relu", "tanh", "sigmoid", "softmax"}:
        raise ValueError(f"Aktivasi '{name}' di layer {layer.name} belum didukung")
    return name


def convert(model, name: str):
    """Kembalikan (spec, weights) dari model Keras fungsional berurutan."""
    import keras  # noqa: F401  (hanya dipakai di Colab)
    from keras import layers as L

    ops, weights = [], {}
    pending = None  # konvolusi yang masih bisa menerima BN / aktivasi
    head_parts, dense, n_conv = [], None, 0

    def flush():
        nonlocal pending
        if pending is not None:
            ops.append(pending)
            pending = None

    for layer in model.layers:
        if isinstance(layer, L.InputLayer):
            continue
        if isinstance(layer, L.Rescaling):
            flush()
            ops.append({"op": "rescale", "scale": float(np.ravel(layer.scale)[0]),
                        "offset": float(np.ravel(layer.offset)[0])})
        elif isinstance(layer, L.Conv2D):
            flush()
            if tuple(layer.strides) != (1, 1) or layer.padding != "same":
                raise ValueError(f"{layer.name}: hanya Conv2D stride 1 padding 'same' yang didukung")
            kernel = layer.get_weights()[0]
            bias = layer.get_weights()[1] if layer.use_bias else np.zeros(kernel.shape[-1])
            key = f"conv{n_conv}"
            n_conv += 1
            weights[key + "_kernel"] = kernel
            weights[key + "_scale"] = np.ones(kernel.shape[-1])
            weights[key + "_shift"] = bias
            pending = {"op": "conv", "kernel": key + "_kernel", "scale": key + "_scale",
                       "shift": key + "_shift", "activation": _activation_name(layer)}
        elif isinstance(layer, L.BatchNormalization):
            gamma, beta, mean, var = layer.get_weights()
            scale = gamma / np.sqrt(var + layer.epsilon)
            shift = beta - mean * scale
            if pending is not None and pending["activation"] == "linear":
                weights[pending["scale"]] = weights[pending["scale"]] * scale
                weights[pending["shift"]] = weights[pending["shift"]] * scale + shift
            else:
                flush()
                key = f"bn{len(ops)}"
                weights[key + "_scale"], weights[key + "_shift"] = scale, shift
                ops.append({"op": "affine", "scale": key + "_scale", "shift": key + "_shift"})
        elif isinstance(layer, (L.Activation, L.ReLU)):
            act = "relu" if isinstance(layer, L.ReLU) else _activation_name(layer)
            if pending is not None and pending["activation"] == "linear":
                pending["activation"] = act
            else:
                flush()
                ops.append({"op": "activation", "activation": act})
        elif isinstance(layer, L.MaxPooling2D):
            flush()
            size = tuple(layer.pool_size)
            if size[0] != size[1] or tuple(layer.strides) != size or layer.padding != "valid":
                raise ValueError(f"{layer.name}: hanya max pooling persegi tanpa overlap yang didukung")
            ops.append({"op": "maxpool", "size": int(size[0])})
        elif isinstance(layer, L.GlobalAveragePooling2D):
            flush()
            head_parts.append(("gap", layer))
        elif isinstance(layer, L.GlobalMaxPooling2D):
            flush()
            head_parts.append(("gmp", layer))
        elif isinstance(layer, (L.Concatenate, L.Dropout)):
            continue
        elif isinstance(layer, L.Dense):
            if dense is not None:
                raise ValueError("Kepala dengan lebih dari satu Dense belum didukung")
            dense = layer
        else:
            raise ValueError(f"Layer {layer.__class__.__name__} ({layer.name}) belum didukung")
    flush()
    if dense is None or not head_parts:
        raise ValueError("Model harus diakhiri GlobalPooling -> Dense")

    order = _concat_order(model, [layer for _, layer in head_parts], [p for p, _ in head_parts])
    kernel, bias = dense.get_weights()
    weights["head_kernel"], weights["head_bias"] = kernel, bias
    head_activation = _activation_name(dense)
    if (head_activation, kernel.shape[1]) not in {("softmax", 2), ("sigmoid", 1)}:
        raise ValueError("Kepala harus Dense(2, softmax) atau Dense(1, sigmoid)")
    spec = {"name": name, "ops": ops, "head_parts": order, "head_activation": head_activation}
    return spec, {k: np.asarray(v, np.float32) for k, v in weights.items()}


def _concat_order(model, pool_layers, kinds):
    """Tentukan urutan GAP/GMP di Concatenate secara numerik (aman untuk semua versi Keras)."""
    import keras
    from keras import layers as L

    if len(pool_layers) == 1:
        return kinds
    concat = next(l for l in model.layers if isinstance(l, L.Concatenate))
    probe = keras.Model(model.inputs, [concat.output] + [l.output for l in pool_layers])
    sample = np.random.default_rng(0).integers(0, 255, (1,) + tuple(model.input_shape[1:])).astype("float32")
    outs = [np.asarray(o)[0] for o in probe.predict(sample, verbose=0)]
    joined, parts = outs[0], dict(zip(kinds, outs[1:]))
    for order in (kinds, kinds[::-1]):
        if np.allclose(np.concatenate([parts[k] for k in order]), joined, atol=1e-5):
            return list(order)
    raise ValueError("Urutan Concatenate tidak bisa ditentukan")


def save(spec, weights, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    name = spec["name"]
    with open(os.path.join(out_dir, f"{name}_spec.json"), "w", encoding="utf8") as handle:
        json.dump(spec, handle, indent=1)
    np.savez_compressed(os.path.join(out_dir, f"{name}_weights.npz"), **weights)
    return {"name": name, "spec": f"{name}_spec.json", "weights": f"{name}_weights.npz"}
