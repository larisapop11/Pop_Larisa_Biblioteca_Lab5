## 1. Întrebarea

Q1 – Câte evaluări îi trebuie modelului de recomandare?
(curba de învățare) – RMSE

## 2. Rezultatele

Experimentul a fost realizat în proiectul
Biblioteca.ML.Experiment, folosind fișierul
book-ratings.csv.

-Număr total de evaluări: 6599
-Evaluări disponibile pentru antrenare: 5270
-Evaluări pentru testare: 1329

Toate configurațiile folosesc același set de testare,
același algoritm Matrix Factorization și aceiași
parametri: 20 de iterații, rang 16, si seed 1.

Singurul aspect modificat este procentul de evaluări
utilizate din setul de antrenare.

| Configurația | Rezultate |
|---|---|
| C1 – 100% | 5270 evaluări, RMSE = 0,7087 |
| C2 – 30% | 1581 evaluări, RMSE = 1,0819 |
| C3 – 60% | 3162 evaluări, RMSE = 0,8710 |

Pentru predicțiile invalide a fost utilizată media
evaluărilor din setul de antrenare al configurației
respective. C1 și C3 au avut 0 predicții invalide,
iar C2 a avut 9.

## 3. Concluzia și implementarea

* Configurația aleasă: C1 (100% din setul de
  antrenare), deoarece a obținut cea mai mică
  valoare RMSE (0,7087).

* Rezultatele arată că, pentru datele analizate,
  creșterea numărului de evaluări utilizate la
  antrenare reduce eroarea de predicție.

* Unde este implementată în aplicație:
  pagina Admin (/Admin), prin butonul
  „Reantrenează modelul de recomandare”.

* Fișiere:
  - Biblioteca.ML.Experiment/Program.cs
  - Biblioteca/Services/RecommenderTrainer.cs
  - Biblioteca/Controllers/AdminController.cs
  - Biblioteca/Views/Admin/Index.cshtml

* După reantrenare, pagina Admin afișează
  configurația C1, numărul de evaluări utilizate
  la antrenare (5270) și RMSE (0,7087).

## 4. Folosirea AI

* Instrumente folosite: ChatGPT.

* La ce pași: asistență la implementarea experimentului,
  rezolvarea erorilor și structurarea raportului.

* Rezultatele numerice au fost obținute prin
  rularea experimentului și verificate prin
  reantrenarea modelului în aplicație.