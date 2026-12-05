import numpy as np
import tensorflow as tf

from src.models import build_mlp, build_cnn, build_autoencoder


def test_mlp_output_shape():
    model = build_mlp()

    x = np.random.rand(4, 784).astype("float32")
    predictions = model.predict(x, verbose=0)

    assert predictions.shape == (4, 24)
    assert np.allclose(predictions.sum(axis=1), 1.0, atol=1e-5)


def test_cnn_output_shape():
    model = build_cnn(augment=False)

    x = np.random.rand(4, 28, 28, 1).astype("float32")
    predictions = model.predict(x, verbose=0)

    assert predictions.shape == (4, 24)
    assert np.allclose(predictions.sum(axis=1), 1.0, atol=1e-5)


def test_autoencoder_output_shape():
    autoencoder, encoder = build_autoencoder(latent_dim=32)

    x = np.random.rand(4, 784).astype("float32")
    reconstructed = autoencoder.predict(x, verbose=0)

    assert reconstructed.shape == x.shape


def test_mlp_tiny_batch_overfit():
    tf.keras.utils.set_random_seed(42)

    model = build_mlp(dropout=0.0)

    x = np.random.rand(8, 784).astype("float32")
    y = np.array([0, 1, 2, 3, 4, 5, 6, 7])

    model.fit(x, y, epochs=100, verbose=0)

    loss, accuracy = model.evaluate(x, y, verbose=0)

    assert accuracy >= 0.90