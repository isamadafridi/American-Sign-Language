import tensorflow as tf
from tensorflow.keras import layers, Model


def build_autoencoder(latent_dim=32):

    # Encoder
    inputs = layers.Input(shape=(784,))

    x = layers.Dense(256, activation="relu")(inputs)
    x = layers.Dense(128, activation="relu")(x)

    latent = layers.Dense(
        latent_dim,
        activation="relu",
        name="latent_space"
    )(x)

    encoder = Model(inputs, latent, name="encoder")

    # Decoder
    decoder_input = layers.Input(shape=(latent_dim,))

    x = layers.Dense(128, activation="relu")(decoder_input)
    x = layers.Dense(256, activation="relu")(x)

    outputs = layers.Dense(784, activation="sigmoid")(x)

    decoder = Model(decoder_input, outputs, name="decoder")

    # Complete autoencoder
    autoencoder_output = decoder(encoder(inputs))

    autoencoder = Model(
        inputs,
        autoencoder_output,
        name="autoencoder"
    )

    autoencoder.compile(
        optimizer="adam",
        loss="mse"
    )

    return autoencoder, encoder


def build_mlp(
    hidden_units=(256, 128),
    dropout=0.3,
    learning_rate=1e-3
):
    inputs = layers.Input(shape=(784,))

    x = inputs

    # Hidden layers
    for units in hidden_units:
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(dropout)(x)

    # Output layer: 24 sign classes
    outputs = layers.Dense(24, activation="softmax")(x)

    model = Model(inputs, outputs, name="MLP")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

# Build a convolutional neural network (CNN) for sign language classification
def build_cnn(learning_rate=1e-3, augment=True):

    inputs = layers.Input(shape=(28, 28, 1))

    x = inputs

    # Data augmentation
    if augment:
        x = layers.RandomRotation(0.05)(x)
        x = layers.RandomTranslation(
            height_factor=0.1,
            width_factor=0.1
        )(x)
        x = layers.RandomZoom(0.1)(x)

    # First convolution block
    x = layers.Conv2D(
        32,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    )(x)

    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Second convolution block
    x = layers.Conv2D(
        64,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    )(x)

    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Classification layers
    x = layers.Flatten()(x)

    x = layers.Dense(128, activation="relu")(x)

    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        24,
        activation="softmax"
    )(x)

    model = Model(inputs, outputs, name="CNN")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model