"""Train and compare the notebook's three neural networks on MNIST."""
from tensorflow import keras

MODEL_PATH = "model.keras"


def build(hidden):
    model = keras.Sequential(
        [keras.Input(shape=(28, 28)), keras.layers.Flatten()]
        + [keras.layers.Dense(units, activation="relu") for units in hidden]
        + [keras.layers.Dense(10, activation="softmax")]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    keras.utils.set_random_seed(42)
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    X_train, X_test = X_train / 255, X_test / 255

    # name: (hidden layer sizes, epochs)
    configs = {
        "No hidden layer": ([], 5),
        "One hidden layer": ([100], 5),
        "Two hidden layers": ([200, 100], 10),
    }
    results = {}
    for name, (hidden, epochs) in configs.items():
        print(f"\n{name}")
        model = build(hidden)
        history = model.fit(X_train, y_train, epochs=epochs, validation_split=0.1)
        results[name] = (history.history["val_accuracy"][-1], model)

    print(f"\n{'Model':<20}{'Validation':>12}{'Test':>8}")
    for name, (val_acc, model) in results.items():
        test_acc = model.evaluate(X_test, y_test, verbose=0)[1]
        print(f"{name:<20}{val_acc:>12.4f}{test_acc:>8.4f}")

    # Pick on validation accuracy so the test score stays unbiased
    best = max(results, key=lambda n: results[n][0])
    results[best][1].save(MODEL_PATH)
    print(f"\nSaved '{best}' to {MODEL_PATH}")


if __name__ == "__main__":
    main()
