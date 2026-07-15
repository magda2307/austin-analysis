# Plakat pracy magisterskiej

Ten katalog zawiera kompletny, samodzielny pakiet plakatu „Predykcja adopcji i czasu pobytu w Austin Animal Center”. Plakat podsumowuje wyniki pracy magisterskiej Magdaleny Sokołowskiej (S32924).

## Zawartość

- `plakat.html` — edytowalne źródło plakatu w HTML i CSS.
- `plakat.pdf` — gotowy eksport plakatu do wyświetlenia, wysłania lub wydruku.
- `praca_magisterska_zrodlowa.pdf` — pełna praca magisterska, na podstawie której przygotowano treść plakatu.
- `reports/figures/streamlit_ui_tab4_full.png` — zrzut dashboardu używany przez `plakat.html`. Ścieżka katalogów jest celowo zachowana, dlatego HTML działa bez zmian po sklonowaniu repozytorium.

## Jak otworzyć plakat

1. Sklonuj repozytorium albo pobierz cały katalog `plakat`.
2. Otwórz `plakat.html` w aktualnej wersji Chrome, Edge lub Firefox.
3. Nie przenoś samego pliku HTML bez podkatalogu `reports`, ponieważ zawiera on obraz używany w plakacie.

GitHub pokazuje pliki HTML jako kod źródłowy. Aby zobaczyć gotowy układ, pobierz katalog i otwórz HTML lokalnie. Plik `plakat.pdf` można podejrzeć bezpośrednio w interfejsie GitHuba.

## Jak zmienić plakat

1. Edytuj treść lub style w `plakat.html`.
2. Otwórz plik w przeglądarce i sprawdź cały układ przy powiększeniu 100%.
3. Jeżeli zmieniasz zrzut dashboardu, zastąp `reports/figures/streamlit_ui_tab4_full.png`, zachowując nazwę i ścieżkę.
4. Po każdej zmianie wygeneruj ponownie `plakat.pdf`, aby HTML i PDF przedstawiały tę samą wersję.

## Jak wygenerować PDF

Plakat ma rozmiar zdefiniowany w CSS jako `13.333 × 7.5 cala`, czyli proporcje 16:9.

1. Otwórz `plakat.html` w Chrome lub Edge.
2. Wybierz **Drukuj** (`Ctrl+P`) i jako drukarkę ustaw **Zapisz jako PDF**.
3. Ustaw marginesy na **Brak**, skalę na **100%**, wyłącz nagłówki i stopki oraz włącz drukowanie grafiki tła.
4. Zapisz wynik jako `plakat.pdf` w tym samym katalogu.
5. Porównaj nowy PDF z widokiem HTML i sprawdź, czy nic nie zostało obcięte oraz czy plakat mieści się na jednej stronie.

## Pochodzenie plików

`plakat.html` i `plakat.pdf` są finalną, zaawansowaną wersją plakatu przygotowaną do trzyminutowej prezentacji. `praca_magisterska_zrodlowa.pdf` jest kopią źródłowej pracy `Praca_magisterska_S32924.pdf`; jej treść stanowi podstawę danych, wyników, hipotez i wniosków przedstawionych na plakacie.

## Kontrola przed publikacją kolejnej wersji

- HTML otwiera się bez błędów i wyświetla zrzut dashboardu.
- PDF ma jedną stronę i odpowiada aktualnemu HTML.
- Liczby, nazwy modeli i zakresy lat są zgodne z pracą źródłową.
- W repozytorium aktualizowane są razem HTML, PDF i ewentualnie używany obraz.
