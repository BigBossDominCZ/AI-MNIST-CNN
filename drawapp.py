import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import tensorflow as tf
from tkinter import messagebox


# Okno pro kreslení
class DrawApp:
    def __init__(self, model):
        self.model = model

        self.root = tk.Tk()
        self.root.title("Nakresli číslici")

        self.canvas = tk.Canvas(self.root, width=280, height=280, bg='white')
        self.canvas.pack()

        self.button_predict = tk.Button(self.root, text="Předpovědět", command=self.predict)
        self.button_predict.pack()

        self.button_clear = tk.Button(self.root, text="Smazat", command=self.clear)
        self.button_clear.pack()

        self.last_x = None
        self.last_y = None

        self.canvas.bind("<Button-1>", self.start_paint)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.stop_paint)

        self.image = Image.new("L", (280, 280), 'white')
        self.draw = ImageDraw.Draw(self.image)

        self.root.mainloop()

    def start_paint(self, event):
        self.last_x = event.x
        self.last_y = event.y

        x1 = event.x - 8
        y1 = event.y - 8
        x2 = event.x + 8
        y2 = event.y + 8

        self.canvas.create_oval(
            x1, y1, x2, y2,
            fill="black", outline=""
        )

        self.draw.ellipse(
            [x1, y1, x2, y2],
            fill="black"
        )

    def paint(self, event):
        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(
                self.last_x, self.last_y,
                event.x, event.y,
                fill="black",
                width=16,
                capstyle=tk.ROUND
            )

            self.draw.line(
                [self.last_x, self.last_y, event.x, event.y],
                fill="black",
                width=16
            )

            self.draw.ellipse(
                [event.x - 8, event.y - 8,
                 event.x + 8, event.y + 8],
                fill="black"
            )

        self.last_x = event.x
        self.last_y = event.y

    def stop_paint(self, event):
        self.last_x = None
        self.last_y = None

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle(
            [0, 0, 280, 280],
            fill="white"
        )

        self.last_x = None
        self.last_y = None

    def predict(self):
        # Kontrola prazdneho platna
        if self.image.getextrema() == (255, 255):
            messagebox.showwarning(
                "Upozornění",
                "Nejdříve nakreslete číslici!"
            )
            return

        # Obraceni barev
        img = ImageOps.invert(self.image)

        # Oriznuti prazdneho prostoru kolem cislice
        bbox = img.getbbox()
        img = img.crop(bbox)

        # Zmena velikosti se zachovanim pomeru stran
        width, height = img.size
        scale = 20 / max(width, height)

        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        img = img.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

        # Vytvoreni cerneho obrazku 28x28
        small = Image.new("L", (28, 28), 0)

        # Vystredeni cislice
        x = (28 - new_width) // 2
        y = (28 - new_height) // 2

        small.paste(img, (x, y))

        # Priprava vstupu pro neuronovou sit
        small = np.array(small).astype("float32") / 255
        small = small.reshape(1, 28, 28, 1)

        prediction = self.model.predict(small)
        number = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        probabilities = ""

        for i in range(10):
            probabilities += f"{i}: {prediction[0][i] * 100:.2f} %\n"

        print(f"Předpovězená číslice: {number}")
        print(f"Jistota předpovědi: {confidence:.2f} %")
        print(probabilities)

        tk.messagebox.showinfo(
            "Výsledek",
            f"Předpovězená číslice: {number}\n"
            f"Jistota předpovědi: {confidence:.2f} %\n\n"
            f"Pravděpodobnosti jednotlivých číslic:\n"
            f"{probabilities}"
        )