# MNIST CNN – Rozpoznávání ručně psaných číslic

## Popis projektu

Školní projekt zaměřený na využití konvoluční neuronové sítě
(CNN) pro rozpoznávání ručně psaných číslic od 0 do 9.

Neuronová síť je vytvořena pomocí knihoven TensorFlow a Keras
a trénována na datasetu MNIST.

Součástí projektu je grafická aplikace, ve které může uživatel
nakreslit vlastní číslici a nechat ji rozpoznat neuronovou sítí.

## Použité technologie

- Python 3.12
- TensorFlow
- Keras
- Tkinter
- NumPy
- Pillow
- Matplotlib
- Git a GitHub

## Dataset MNIST

- 60 000 trénovacích obrázků
- 10 000 testovacích obrázků
- Rozlišení 28 × 28 pixelů
- Šedotónové obrázky
- 10 výstupních tříd (0–9)

## Architektura neuronové sítě

| Vrstva | Výstupní rozměr |
|---|---|
| Input | 28 × 28 × 1 |
| Conv2D (32 filtrů, 3 × 3, ReLU) | 26 × 26 × 32 |
| MaxPooling2D (2 × 2) | 13 × 13 × 32 |
| Conv2D (64 filtrů, 3 × 3, ReLU) | 11 × 11 × 64 |
| MaxPooling2D (2 × 2) | 5 × 5 × 64 |
| Flatten | 1600 |
| Dense (64, ReLU) | 64 |
| Dense (10, Softmax) | 10 |

## Parametry trénování

| Parametr | Hodnota |
|---|---|
| Optimizer | Adam |
| Loss function | Categorical Crossentropy |
| Epochs | 5 |
| Batch size | 64 |
| Validation split | 10 % |
| Metrics | Accuracy |

## Vlastní vylepšení oproti původnímu zadání

- Zobrazení procentuální jistoty předpovědi.
- Zobrazení pravděpodobností všech deseti číslic.
- Kontrola prázdného kreslicího plátna.
- Plynulé kreslení číslic pomocí myši.
- Automatické oříznutí a vystředění číslice.
- Změna velikosti obrázku se zachováním poměru stran.
- Automatické ukládání a načítání modelu.
- Vylepšené grafické uživatelské rozhraní.
- Grafické ukazatele pravděpodobností.
- Ovládání pomocí klávesových zkratek.
- Grafy přesnosti a chybové funkce neuronové sítě.
- Matice záměn (Confusion Matrix).

## Instalace

### Naklonování repozitáře

```bash
git clone https://github.com/BigBossDominCZ/AI-MNIST-CNN.git
cd AI-MNIST-CNN
```

### Vytvoření virtuálního prostředí na Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Vytvoření virtuálního prostředí na Linuxu

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Instalace knihoven

```bash
pip install -r requirements.txt
```

Na Linuxu může být potřeba doinstalovat Tkinter:

```bash
sudo apt install python3-tk
```

## Spuštění aplikace

```bash
python mnist.py
```

Při prvním spuštění se stáhne dataset MNIST a proběhne
trénování neuronové sítě.

Natrénovaný model se uloží do souboru mnist_model.keras.

Při dalších spuštěních se uložený model automaticky načte
bez opakovaného trénování.

## Ovládání aplikace

Uživatel nakreslí číslici pomocí levého tlačítka myši
a následně stiskne tlačítko Předpovědět.

Aplikace zobrazí rozpoznanou číslici, jistotu předpovědi
a pravděpodobnosti všech deseti číslic.

### Klávesové zkratky

| Klávesa | Funkce |
|---|---|
| Enter | Rozpoznání číslice |
| Delete | Vymazání plátna a výsledků |
| Escape | Ukončení aplikace |

## Vyhodnocení neuronové sítě

Při trénování nového modelu program zobrazí:

- Graf trénovací a validační přesnosti (Accuracy).
- Graf trénovací a validační chybové funkce (Loss).
- Matici záměn (Confusion Matrix).
- Výslednou přesnost na testovacích datech v terminálu.

Matice záměn umožňuje zjistit, které číslice neuronová
síť rozpoznává správně a které si nejčastěji plete.

Pro opětovné trénování a zobrazení grafů stačí přejmenovat
soubor mnist_model.keras a znovu spustit aplikaci.

## Struktura projektu

| Soubor | Popis |
|---|---|
| mnist.py | Trénování a vyhodnocování neuronové sítě |
| drawapp.py | Grafická aplikace pro rozpoznávání číslic |
| requirements.txt | Seznam potřebných knihoven |
| .gitignore | Nastavení ignorovaných souborů |
| README.md | Dokumentace projektu |
| mnist_model.keras | Automaticky vytvořený model |

## Vývoj projektu

Projekt byl postupně vyvíjen pomocí systému Git.
Jednotlivá vylepšení jsou zaznamenána v samostatných
commitech na GitHubu.

Vývoj a testování probíhaly na operačních systémech
Linux a Windows.