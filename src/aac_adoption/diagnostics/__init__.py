"""Model diagnostic artifact generation."""

from aac_adoption.analysis.survival_diagnostics import (
    check_proportional_hazards_assumption,
    create_log_log_plot,
    check_calibration_survival,
    compute_dfbeta_values,
    compute_deviance_residuals,
    check_time_dependent_covariates,
    plot_survival_curves_diagnostics,
    plot_dfbeta_diagnostics,
    plot_deviance_residuals,
    validate_data_for_survival,
    generate_comprehensive_diagnostics,
    SurvivalDiagnosticsRunner,
)

__all__ = [
    "check_proportional_hazards_assumption",
    "create_log_log_plot",
    "check_calibration_survival",
    "compute_dfbeta_values",
    "compute_deviance_residuals",
    "check_time_dependent_covariates",
    "plot_survival_curves_diagnostics",
    "plot_dfbeta_diagnostics",
    "plot_deviance_residuals",
    "validate_data_for_survival",
    "generate_comprehensive_diagnostics",
    "SurvivalDiagnosticsRunner",
]

