"""Convert Google's MediaPipe hand models from TFLite to TensorFlow.js graph models.

    pip install tflite numpy
    python convert.py palm.tflite landmark.tflite out/
"""
import json, os, sys
import numpy as np
import tflite

OPS = {v: k for k, v in vars(tflite.BuiltinOperator).items() if isinstance(v, int)}
FL, IN = {"type": "DT_FLOAT"}, {"type": "DT_INT32"}


def convert(path, outdir, outputs):
    m = tflite.Model.GetRootAsModel(open(path, "rb").read(), 0)
    g = m.Subgraphs(0)
    nodes, weights, blobs, ref = [], [], [], {}

    def const(name, arr):
        arr = np.asarray(arr)
        is_int = arr.dtype.kind == "i"
        entry = {"name": name, "shape": list(arr.shape), "dtype": "int32" if is_int else "float32"}
        if is_int:
            blobs.append(arr.astype("<i4").tobytes())
        else:  # weights ship as 16-bit floats, so keep them that way
            entry["quantization"] = {"dtype": "float16", "original_dtype": "float32"}
            blobs.append(arr.astype("<f2").tobytes())
        weights.append(entry)
        shape = {"dim": [{"size": str(s)} for s in arr.shape]}
        dt = IN if is_int else FL
        nodes.append({"name": name, "op": "Const", "attr": {"dtype": dt, "value": {"tensor": {"dtype": dt["type"], "tensorShape": shape}}}})
        return name

    def node(name, op, inputs, **attr):
        nodes.append({"name": name, "op": op, "input": list(inputs), "attr": {"T": FL, **attr}})
        return name

    def data(i):
        t = g.Tensors(int(i))
        buf = m.Buffers(t.Buffer())
        if buf.DataLength() == 0:
            return None
        dt = {tflite.TensorType.FLOAT32: "<f4", tflite.TensorType.FLOAT16: "<f2", tflite.TensorType.INT32: "<i4"}[t.Type()]
        shape = t.ShapeAsNumpy() if t.ShapeLength() else []
        return np.frombuffer(buf.DataAsNumpy().tobytes(), dt).reshape(shape)

    arrays = {}

    def value(i):
        i = int(i)
        return arrays[i] if i in arrays else data(i)

    def get(i):
        i = int(i)
        if i not in ref:
            ref[i] = const(f"c{i}", value(i))
        return ref[i]

    def options(op, cls):
        o = cls()
        t = op.BuiltinOptions()
        o.Init(t.Bytes, t.Pos)
        return o

    def activation(name, code):
        if code == tflite.ActivationFunctionType.NONE:
            return name
        kind = {tflite.ActivationFunctionType.RELU: "Relu", tflite.ActivationFunctionType.RELU6: "Relu6"}[code]
        return node(name + "_act", kind, [name])

    inp = int(g.Inputs(0))
    in_shape = [int(s) for s in g.Tensors(inp).ShapeAsNumpy()]
    nodes.append({"name": "input", "op": "Placeholder", "attr": {"dtype": FL, "shape": {"shape": {"dim": [{"size": str(s)} for s in in_shape]}}}})
    ref[inp] = "input"
    pad = lambda p: {"s": __import__("base64").b64encode(b"SAME" if p == tflite.Padding.SAME else b"VALID").decode()}
    ints = lambda *v: {"list": {"i": [str(x) for x in v]}}
    fmt = {"s": "TkhXQw=="}  # NHWC

    for k in range(g.OperatorsLength()):
        op = g.Operators(k)
        code = m.OperatorCodes(op.OpcodeIndex())
        kind = OPS[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
        i, out, n = op.InputsAsNumpy(), int(op.Outputs(0)), f"n{k}"
        shape = [int(s) for s in g.Tensors(out).ShapeAsNumpy()]
        if kind == "DEQUANTIZE":
            arrays[out] = data(i[0]).astype("f4")
            continue
        if kind in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            deep = kind != "CONV_2D"
            o = options(op, tflite.DepthwiseConv2DOptions if deep else tflite.Conv2DOptions)
            w = value(i[1])
            assert not deep or o.DepthMultiplier() == 1
            w = w.transpose(1, 2, 3, 0)
            r = node(n, "DepthwiseConv2dNative" if deep else "Conv2D", [get(i[0]), const(n + "_w", w)],
                     strides=ints(1, o.StrideH(), o.StrideW(), 1), padding=pad(o.Padding()), data_format=fmt,
                     dilations=ints(1, o.DilationHFactor(), o.DilationWFactor(), 1))
            r = node(n + "_b", "BiasAdd", [r, const(n + "_bias", value(i[2]))], data_format=fmt)
            r = activation(r, o.FusedActivationFunction())
        elif kind == "PRELU":
            r = node(n, "Prelu", [get(i[0]), get(i[1])])
        elif kind == "ADD":
            r = activation(node(n, "AddV2", [get(i[0]), get(i[1])]), options(op, tflite.AddOptions).FusedActivationFunction())
        elif kind == "MAX_POOL_2D":
            o = options(op, tflite.Pool2DOptions)
            r = node(n, "MaxPool", [get(i[0])], ksize=ints(1, o.FilterHeight(), o.FilterWidth(), 1),
                     strides=ints(1, o.StrideH(), o.StrideW(), 1), padding=pad(o.Padding()), data_format=fmt)
        elif kind == "PAD":
            r = node(n, "Pad", [get(i[0]), get(i[1])])
        elif kind == "RESIZE_BILINEAR":
            o = options(op, tflite.ResizeBilinearOptions)
            r = node(n, "ResizeBilinear", [get(i[0]), get(i[1])], align_corners={"b": bool(o.AlignCorners())}, half_pixel_centers={"b": bool(o.HalfPixelCenters())})
        elif kind == "RESHAPE":
            r = node(n, "Reshape", [get(i[0]), const(n + "_s", np.array(shape, "i4"))])
        elif kind == "CONCATENATION":
            axis = const(n + "_axis", np.array(options(op, tflite.ConcatenationOptions).Axis(), "i4"))
            r = node(n, "ConcatV2", [get(j) for j in i] + [axis], N={"i": str(len(i))})
        elif kind == "MEAN":
            r = node(n, "Mean", [get(i[0]), get(i[1])], keep_dims={"b": bool(options(op, tflite.ReducerOptions).KeepDims())})
        elif kind == "FULLY_CONNECTED":
            r = node(n, "MatMul", [get(i[0]), const(n + "_w", value(i[1]).T)], transpose_a={"b": False}, transpose_b={"b": False})
            r = node(n + "_b", "BiasAdd", [r, const(n + "_bias", value(i[2]))], data_format=fmt)
            r = activation(r, options(op, tflite.FullyConnectedOptions).FusedActivationFunction())
        elif kind == "LOGISTIC":
            r = node(n, "Sigmoid", [get(i[0])])
        else:
            raise SystemExit("unsupported layer " + kind)
        ref[out] = r

    original = {g.Tensors(int(o)).Name().decode(): int(o) for o in g.OutputsAsNumpy()}
    sig = {}
    for name, sources in outputs.items():
        shape = [int(s) for s in g.Tensors(original[sources[0]]).ShapeAsNumpy()]
        if len(sources) == 1:
            node(name, "Identity", [ref[original[sources[0]]]])
        else:
            shape[-1] = sum(int(g.Tensors(original[s]).ShapeAsNumpy()[-1]) for s in sources)
            node(name, "ConcatV2", [ref[original[s]] for s in sources] + [const(name + "_axis", np.array(2, "i4"))], N={"i": str(len(sources))})
        sig[name + ":0"] = {"name": name + ":0", "dtype": "DT_FLOAT", "tensorShape": {"dim": [{"size": str(s)} for s in shape]}}
    model = {
        "format": "graph-model", "generatedBy": "MediaPipe Hands (Google, Apache-2.0)", "convertedBy": "convert.py",
        "signature": {"inputs": {"input": {"name": "input:0", "dtype": "DT_FLOAT", "tensorShape": {"dim": [{"size": str(s)} for s in in_shape]}}}, "outputs": sig},
        "modelTopology": {"node": nodes, "versions": {"producer": 1}},
        "weightsManifest": [{"paths": ["weights.bin"], "weights": weights}],
    }
    os.makedirs(outdir, exist_ok=True)
    json.dump(model, open(f"{outdir}/model.json", "w"), separators=(",", ":"))
    open(f"{outdir}/weights.bin", "wb").write(b"".join(blobs))
    print(outdir, len(nodes), "nodes", sum(map(len, blobs)) // 1024, "KB")


if __name__ == "__main__":
    palm, landmark, out = sys.argv[1:]
    # The library reads one tensor: score first, then 18 box values.
    convert(palm, out + "/detector", {"Identity": ["Identity_1", "Identity"]})
    # The library expects these names: Identity_2 = points, Identity_1 = hand score,
    # Identity = left/right, Identity_3 = points in meters.
    convert(landmark, out + "/landmark", {"Identity_2": ["Identity"], "Identity_1": ["Identity_1"], "Identity": ["Identity_2"], "Identity_3": ["Identity_3"]})
