
import tensorflow as tf
from keras.saving import register_keras_serializable

keras = tf.keras


@register_keras_serializable(package="NextWord")
class MaskAwareSimpleRNN(keras.layers.SimpleRNN):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.supports_masking = True

    def compute_mask(self, inputs, previous_mask=None):
        return None


@register_keras_serializable(package="NextWord")
class MaskAwareLSTM(keras.layers.LSTM):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.supports_masking = True

    def compute_mask(self, inputs, previous_mask=None):
        return None
