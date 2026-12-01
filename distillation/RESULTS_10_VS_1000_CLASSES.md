# Porównanie Knowledge Distillation: Uczeń 10-klasowy (`Imagenette`) vs 1000-klasowy (`ImageNetV2`)

## Cel eksperymentu (po ludzku)
Sprawdziliśmy dwie kluczowe rzeczy:
1. **Ile daje destylacja wiedzy (KD) na 10 klasach `Imagenette`:** porównanie niewytrenowanego `EfficientNet-B0` (losowe wagi) z Uczniem po destylacji (`distillation/student_b0.pth`) oraz oryginalnym Nauczycielem `EfficientNet-B7`.
2. **Co się dzieje z Uczniem 10-klasowym, gdy pokażemy mu pozostałe 990 klas**, których nigdy nie widział podczas treningu — czy potrafi je rozpoznać dzięki „miękkim” podpowiedziom Nauczyciela (*dark knowledge*), czy zawsze typuje wyłącznie jedną ze swoich 10 klas?

---

## Test 1: 10 znanych klas (`Imagenette` walidacja, 3 925 zdjęć)

| Model | Plik wag | Val Top-1 | Val Top-5 | % typów w 10 klasach |
| --- | --- | --- | --- | --- |
| **Oryginalny Nauczyciel (`B7`, 600×600)** | `EfficientNet_B7_Weights` | **96.23%** | **99.90%** | 96.23% |
| **Niewytrenowany Uczeń (`B0`, losowe wagi)** | `weights=None` *(przed treningiem)* | **0.05%** | **0.33%** | 0.31% |
| **Uczeń 10-klasowy po KD (`B0`, 224×224)** | `distillation/student_b0.pth` | **89.25%** | **98.78%** | **100.00%** |
| **Uczeń 1000-klasowy po KD (`B0`, 224×224)** | `student_b0_imagenetv2_1000c.pth` | 11.92% | 30.62% | 12.64% |

**Co tu widać?**
* Niewytrenowany `EfficientNet-B0` zgaduje losowo (**0.05% Top-1**).
* Po destylacji na pełnym zbiorze 10 klas `Imagenette` (~9 469 zdjęć treningowych) mały `B0` (12,4× lżejszy niż `B7`) osiąga aż **89.25% Top-1** i **98.78% Top-5** — brakuje mu zaledwie ~7 punktów procentowych do ogromnego Nauczyciela `B7` (`96.23%`)!

---

## Test 2: Pozostałe 990 niewidzianych klas (`ImageNetV2` walidacja bez 10 klas `Imagenette`, 5 940 zdjęć)

| Model | Plik wag | Val Top-1 | Val Top-5 | % typów wpadających w 10 klas `Imagenette` |
| --- | --- | --- | --- | --- |
| **Oryginalny Nauczyciel (`B7`, 600×600)** | `EfficientNet_B7_Weights` | **80.03%** | **95.24%** | 0.20% |
| **Uczeń 10-klasowy po KD (`B0`, 224×224)** | `distillation/student_b0.pth` | **0.00%** | **1.09%** | **100.00%** |
| **Uczeń 1000-klasowy po KD (`B0`, 224×224)** | `student_b0_imagenetv2_1000c.pth` | **28.60%** | **49.61%** | 0.72% |

**Co tu widać? (najważniejsze odkrycie!)**
* **100% efektu „zamkniętego świata” (*class bias / domain collapse*):** Uczeń trenowany wyłącznie na 10 klasach (`distillation/student_b0.pth`) na **wszystkich 5 940 zdjęciach** z pozostałych 990 klas uzyskał dokładnie **0.00% Top-1** i w **100.00% przypadków** upierał się, że widzi jedną ze swoich 10 wyuczonych klas (najczęściej: `217` *English springer* — 1117×, `574` *golf ball* — 912×, `491` *chain saw* — 847×, `566` *French horn* — 641×, `482` *cassette player* — 587×).
* **Śladowy efekt *dark knowledge*:** w `Top-5` model 10-klasowy osiągnął **1.09%** (ponad 2× więcej niż losowe 0.50%), co pokazuje, że na dalszych pozycjach rankingu przetrwały słabe ślady wiedzy Nauczyciela o pozostałych klasach — ale nie wystarczą one, by przebić 10 dominujących klas w `Top-1`.
* **Kontrast z Uczniem 1000-klasowym (`student_b0_imagenetv2_1000c.pth`):** model trenowany na wszystkich 1000 klasach (mimo zaledwie 24 zdjęć treningowych na klasę) nie ma żadnego przechyłu w stronę tych 10 klas (`0.72%` typów) i osiąga **28.60% Top-1 / 49.61% Top-5** na pozostałych 990 klasach.

---

## Wnioski końcowe (kiedy który model ma sens?)

1. **Uczeń 10-klasowy (`distillation/student_b0.pth`) — specjalista o wysokiej celności:**
   * Świetny w **zamkniętej domenie** (gdy wiemy, że na wejściu będą wyłącznie obiekty z 10 wyuczonych klas): **89.25% Top-1 / 98.78% Top-5** przy 12,4× mniejszym rozmiarze i wielokrotnie szybszym działaniu niż `B7`.
   * **Nie nadaje się** jako uniwersalny zamiennik `B7` dla wszystkich 1000 klas ImageNet — na obiektach spoza swoich 10 klas ma **0.00% Top-1** (zawsze „na siłę” przypisuje jedną z 10 znanych klas).
2. **Uczeń 1000-klasowy (`student_b0_imagenetv2_1000c.pth`) — model ogólny w reżimie *low-data*:**
   * Rozpoznaje wszystkie 1000 klas równomiernie (**28.67% Top-1 / 49.67% Top-5**, aż **+41.4%** lepiej niż Baseline bez destylacji), udowadniając skuteczność KD na pełnym zestawie kategorii — choć do osiągnięcia celności bliskiej `B7` (~80%) na 1000 klasach potrzebowałby pełnego zbioru ImageNet-1K (~1300 zdjęć/klasę zamiast 24).
