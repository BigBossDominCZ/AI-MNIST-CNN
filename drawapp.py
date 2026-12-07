import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw, ImageOps
import numpy as np


class DrawApp:
    def __init__(self, model):
        self.model = model

        self.root = tk.Tk()
        self.root.title("MNIST - Rozpoznávání číslic")
        self.root.resizable(False, False)

        # Hlavni kontejner
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack()

        # Levy panel
        left_frame = ttk.Frame(main_frame)
        left_frame.grid(row=0, column=0, padx=(0, 20))

        ttk.Label(
            left_frame,
            text="Nakresli číslici",
            font=("Arial", 16, "bold")
        ).pack(pady=(0, 10))

        # Kreslici platno
        self.canvas = tk.Canvas(
            left_frame,
            width=280,
            height=280,
            bg="white",
            highlightthickness=0
        )
        self.canvas.pack()

        # Ovladaci tlacitka
        self.button_predict = ttk.Button(
            left_frame,
            text="Předpovědět (Enter)",
            command=self.predict
        )
        self.button_predict.pack(fill="x", pady=(10, 5))

        self.button_clear = ttk.Button(
            left_frame,
            text="Smazat (Delete)",
            command=self.clear
        )
        self.button_clear.pack(fill="x")

        ttk.Label(
            left_frame,
            text="Esc - Ukončení aplikace",
            foreground="gray",
            font=("Arial", 9)
        ).pack(pady=(10, 0))

        # Pravy panel
        right_frame = ttk.Frame(main_frame)
        right_frame.grid(row=0, column=1, sticky="n")

        ttk.Label(
            right_frame,
            text="Rozpoznaná číslice",
            font=("Arial", 16, "bold")
        ).pack()

        self.result_label = ttk.Label(
            right_frame,
            text="-",
            font=("Arial", 48, "bold"),
            foreground="#2468B4"
        )
        self.result_label.pack(pady=5)

        self.confidence_label = ttk.Label(
            right_frame,
            text="Jistota: -",
            font=("Arial", 12)
        )
        self.confidence_label.pack(pady=(0, 15))

        ttk.Separator(
            right_frame,
            orient="horizontal"
        ).pack(fill="x", pady=5)

        ttk.Label(
            right_frame,
            text="Pravděpodobnosti číslic",
            font=("Arial", 12, "bold")
        ).pack(pady=5)

        # Ukazatele pravdepodobnosti
        self.progress_bars = []
        self.probability_labels = []

        for i in range(10):
            row = ttk.Frame(right_frame)
            row.pack(fill="x", pady=2)

            ttk.Label(
                row,
                text=str(i),
                width=2
            ).pack(side="left")

            progress = ttk.Progressbar(
                row,
                length=150,
                maximum=100,
                mode="determinate"
            )
            progress.pack(side="left", padx=5)

            label = ttk.Label(
                row,
                text="0.00 %",
                width=9
            )
            label.pack(side="left")

            self.progress_bars.append(progress)
            self.probability_labels.append(label)

        # Inicializace kresleni
        self.last_x = None
        self.last_y = None

        self.canvas.bind("<Button-1>", self.start_paint)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.stop_paint)

        self.image = Image.new("L", (280, 280), "white")
        self.draw = ImageDraw.Draw(self.image)

        # Klavesove zkratky
        self.root.bind("<Return>", lambda event: self.predict())
        self.root.bind("<Delete>", lambda event: self.clear())
        self.root.bind("<Escape>", lambda event: self.root.destroy())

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
            fill="black",
            outline=""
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
        # Vymazani platna
        self.canvas.delete("all")

        self.draw.rectangle(
            [0, 0, 280, 280],
            fill="white"
        )

        self.last_x = None
        self.last_y = None

        # Vynulovani vysledku
        self.result_label.config(text="-")
        self.confidence_label.config(text="Jistota: -")

        for i in range(10):
            self.progress_bars[i]["value"] = 0
            self.probability_labels[i].config(text="0.00 %")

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

        # Oriznuti prazdneho prostoru
        bbox = img.getbbox()
        img = img.crop(bbox)

        # Zmena velikosti
        width, height = img.size
        scale = 20 / max(width, height)

        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        img = img.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

        # Vytvoreni cerneho pozadi
        small = Image.new("L", (28, 28), 0)

        # Vystredeni cislice
        x = (28 - new_width) // 2
        y = (28 - new_height) // 2

        small.paste(img, (x, y))

        # Priprava vstupu pro CNN
        small = np.array(small).astype("float32") / 255
        small = small.reshape(1, 28, 28, 1)

        # Predpoved neuronove site
        prediction = self.model.predict(small)

        number = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        # Zobrazeni vysledku
        self.result_label.config(text=str(number))

        self.confidence_label.config(
            text=f"Jistota: {confidence:.2f} %"
        )

        print(f"Předpovězená číslice: {number}")
        print(f"Jistota předpovědi: {confidence:.2f} %")

        # Aktualizace ukazatelu pravdepodobnosti
        for i in range(10):
            probability = prediction[0][i] * 100

            self.progress_bars[i]["value"] = probability

            self.probability_labels[i].config(
                text=f"{probability:.2f} %"
            )

            print(f"{i}: {probability:.2f} %")