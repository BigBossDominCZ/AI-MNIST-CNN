import os
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from drawapp import DrawApp


MODEL_PATH = "mnist_model.keras"


def plot_training(history):
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure(figsize=(12, 5))

    # Graf presnosti
    plt.subplot(1, 2, 1)
    plt.plot(
        epochs,
        history.history["accuracy"],
        marker="o",
        label="Trénovací přesnost"
    )
    plt.plot(
        epochs,
        history.history["val_accuracy"],
        marker="o",
        label="Validační přesnost"
    )

    plt.title("Přesnost neuronové sítě")
    plt.xlabel("Epocha")
    plt.ylabel("Accuracy")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(True)

    # Graf chybovosti
    plt.subplot(1, 2, 2)
    plt.plot(
        epochs,
        history.history["loss"],
        marker="o",
        label="Trénovací chybovost"
    )
    plt.plot(
        epochs,
        history.history["val_loss"],
        marker="o",
        label="Validační chybovost"
    )

    plt.title("Chybovost neuronové sítě")
    plt.xlabel("Epocha")
    plt.ylabel("Loss")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(model, X_test, y_test):
    # Predpoved vsech testovacich obrazku
    predictions = model.predict(X_test)

    # Prevod pravdepodobnosti na cislice
    y_pred = np.argmax(predictions, axis=1)

    # Prevod one-hot hodnot na skutecne cislice
    y_true = np.argmax(y_test, axis=1)

    # Vytvoreni matice zamen
    matrix = tf.math.confusion_matrix(
        y_true,
        y_pred,
        num_classes=10
    ).numpy()

    # Vykresleni matice
    plt.figure(figsize=(9, 8))
    plt.imshow(matrix, cmap="Blues")

    plt.title("Matice záměn - MNIST")
    plt.xlabel("Předpovězená číslice")
    plt.ylabel("Skutečná číslice")

    plt.xticks(range(10))
    plt.yticks(range(10))
    plt.colorbar()

    # Zobrazeni hodnot v jednotlivych polich
    for i in range(10):
        for j in range(10):
            plt.text(
                j, i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > matrix.max() / 2
                else "black"
            )

    plt.tight_layout()
    plt.show()


def main():

    # Kontrola existence ulozeneho modelu
    if os.path.exists(MODEL_PATH):

        print("Načítám uložený model...")
        model = models.load_model(MODEL_PATH)
        print("Model byl úspěšně načten.")

    else:

        print("Uložený model nebyl nalezen.")
        print("Začínám trénování neuronové sítě...")

        # Nacteni dat
        (X_train, y_train), (X_test, y_test) = mnist.load_data()

        # Priprava vstupnich dat
        X_train = X_train.reshape((-1, 28, 28, 1)).astype("float32") / 255
        X_test = X_test.reshape((-1, 28, 28, 1)).astype("float32") / 255

        # One-hot encoding
        y_train = to_categorical(y_train, 10)
        y_test = to_categorical(y_test, 10)

        # Architektura neuronove site
        model = models.Sequential([
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dense(10, activation="softmax")
        ])

        # Kompilace modelu
        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        # Trenovani modelu
        history = model.fit(
            X_train,
            y_train,
            epochs=5,
            batch_size=64,
            validation_split=0.1
        )

        # Vyhodnoceni modelu
        test_loss, test_acc = model.evaluate(X_test, y_test)

        print(f"Testovací přesnost: {test_acc:.4f}")
        print(f"Úspěšnost: {test_acc * 100:.2f} %")

        # Ulozeni natrenovaneho modelu
        model.save(MODEL_PATH)

        print("Model byl úspěšně uložen.")

        # Zobrazeni grafu trenovani
        plot_training(history)

        # Zobrazeni matice zamen
        plot_confusion_matrix(model, X_test, y_test)

        # Spusteni graficke aplikace
    DrawApp(model)


if __name__ == "__main__":
    main()