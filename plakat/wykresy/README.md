# Wykresy do plakatu

Ten katalog zawiera 49 kanonicznych wykresów analitycznych skopiowanych z lokalnego `reports/figures`. Oryginalny katalog jest wyłączony z Gita przez `.gitignore`, dlatego kopie znajdują się tutaj, aby po sklonowaniu repozytorium na innym komputerze był dostępny kompletny materiał do przebudowy plakatu.

Pliki PNG zachowują oryginalne nazwy i zawartość. Nie dołączono zrzutów interfejsu Streamlit ani technicznych renderów stron PDF, ponieważ znajdują się w osobnych częściach pakietu albo nie są wykresami.

## Najbardziej przydatne przy poprawie plakatu

- `model_comparison_classification_pr_auc.png` — porównanie klasyfikatorów według PR-AUC.
- `model_comparison_regression_mae.png` — porównanie modeli regresji według MAE.
- `shap_feature_families_classification.png` — znaczenie rodzin cech dla klasyfikacji; materiał do H1.
- `h2_adoption_rate_by_season.png` i `h2_median_los_by_season.png` — wyniki sezonowe do H2.
- `h3_age_group_adoption_rate.png` i `h3_age_group_median_days.png` — wyniki wieku do H3.
- `diagnostic_precision_recall_curve.png`, `diagnostic_roc_curve.png` i `final_confusion_matrix.png` — diagnostyka finalnego klasyfikatora.

## Dane i trendy opisowe

- `adoption_cumulative_curves.png`
- `adoptions_by_year.png`
- `animal_archetypes_top.png`
- `intakes_by_year.png`
- `profile_contrasts_adoption_rate.png`
- `recency_strategy_comparison.png`
- `vulnerable_profiles.png`

## H1 i wyjaśnialność modeli

- `context_model_delta.png`
- `feature_family_importance_classification.png`
- `feature_family_importance_regression.png`
- `h1_feature_family_importance.png`
- `h1_intake_condition_adoption_rate.png`
- `h1_intake_type_adoption_rate.png`
- `shap_feature_families_classification.png`
- `shap_feature_families_regression.png`
- `shap_summary_classification.png`
- `shap_summary_regression.png`
- `h3_age_shap_summary.png`

## H2 — sezonowość

- `h2_adoption_rate_by_season.png`
- `h2_median_los_by_season.png`

## H3 — wiek

- `h3_adopted_only_median_days_to_adoption.png`
- `h3_age_adopted_only_median_days.png`
- `h3_age_adoption_rate.png`
- `h3_age_group_adoption_rate.png`
- `h3_age_group_median_days.png`
- `km_adoption_by_age_group.png`

## H4 — umaszczenie

- `h4_dark_color_adoption_rate.png`
- `h4_dark_color_median_los.png`

## H5 — okres COVID-19

- `h5_covid_adoption_rate.png`
- `h5_covid_intake_volume.png`
- `h5_covid_median_los.png`
- `h5_covid_period_adoption_rate.png`
- `h5_covid_period_median_days.png`
- `km_adoption_by_covid_period.png`

## Pozostałe krzywe przeżycia

- `km_adoption_by_animal_type.png`
- `km_adoption_by_intake_type.png`

## Porównanie i diagnostyka modeli

- `model_comparison_classification_f1.png`
- `model_comparison_classification_pr_auc.png`
- `model_comparison_classification_roc_auc.png`
- `model_comparison_regression_mae.png`
- `model_comparison_regression_rmse.png`
- `final_confusion_matrix.png`
- `diagnostic_calibration_curve.png`
- `diagnostic_classification_error_slices.png`
- `diagnostic_precision_recall_curve.png`
- `diagnostic_predicted_vs_actual.png`
- `diagnostic_regression_error_slices.png`
- `diagnostic_regression_residuals.png`
- `diagnostic_roc_curve.png`

## Użycie w HTML

W `plakat.html` można osadzić wybrany wykres względną ścieżką, na przykład:

```html
<img src="wykresy/h2_adoption_rate_by_season.png" alt="Wskaźnik adopcji według pory roku">
```

Po zmianie HTML należy ponownie wygenerować `plakat.pdf` zgodnie z instrukcją w głównym `plakat/README.md`.
