"""A framework model module that captures its decoder-layer class at class definition (SGLang 512127045d
qwen3_moe.py's pattern): a default argument and a class attribute holding the model class."""


class Layer:
    def __init__(self, layer_id, prefix=""):
        self.layer_id, self.prefix = layer_id, prefix


class Model:
    def __init__(self, n, prefix="model", decoder_layer_type=Layer):
        self.layers = [decoder_layer_type(i, prefix=f"{prefix}.layers.{i}") for i in range(n)]


class KwModel:
    def __init__(self, n, *, layer_cls=Layer):
        self.layers = [layer_cls(i, prefix=f"model.layers.{i}") for i in range(n)]


class GlobalModel:
    def __init__(self, n):
        self.layers = [Layer(i, prefix=f"model.layers.{i}") for i in range(n)]


class ForCausalLM:
    model_cls = Model
    layer_cls = Layer

    def __init__(self, n):
        self.model = self.model_cls(n)
