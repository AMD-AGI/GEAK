"""A draft model module: its own reference to the layer class (a draft layer numbered 0 under another prefix)."""
from fakefw.models.m import Layer


class Draft:
    def __init__(self):
        self.layers = [Layer(0, prefix="model.layers.0")]
