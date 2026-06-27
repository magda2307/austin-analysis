"""Narrative dashboard helpers for approach comparison and workflow visuals."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def approach_comparison_rows(translate=lambda x: x) -> pd.DataFrame:
    """Return thesis-friendly comparison of analytical layers."""
    return pd.DataFrame(
        [
            {
                "layer": translate("Baseline models"),
                "technology": translate("Dummy, Logistic Regression, Ridge"),
                "answers": translate("What is minimum credible performance?"),
                "strength": translate("Simple, explainable reference point"),
                "dashboard_use": translate("Model comparison baseline"),
            },
            {
                "layer": translate("Tree ensembles"),
                "technology": translate("Random Forest, Histogram Gradient Boosting"),
                "answers": translate("How much nonlinear signal exists?"),
                "strength": translate("Strong tabular performance"),
                "dashboard_use": translate("Main ROC-AUC / MAE comparison"),
            },
            {
                "layer": translate("Advanced tabular ML"),
                "technology": translate("CatBoost"),
                "answers": translate("Can native categorical modeling improve outcomes?"),
                "strength": translate("Handles shelter categories directly"),
                "dashboard_use": translate("Advanced model and sensitivity demo"),
            },
            {
                "layer": translate("Reliability diagnostics"),
                "technology": translate("Calibration, thresholds, residuals"),
                "answers": translate("Can users trust probabilities and errors?"),
                "strength": translate("Shows confidence and failure modes"),
                "dashboard_use": translate("Model Quality and Risk Explorer"),
            },
            {
                "layer": translate("Interpretability"),
                "technology": translate("SHAP, feature families"),
                "answers": translate("What drives predictions?"),
                "strength": translate("Explains predictive associations"),
                "dashboard_use": translate("Interpretability tab"),
            },
            {
                "layer": translate("Decision storytelling"),
                "technology": translate("Risk quadrants, similar cases, campaigns"),
                "answers": translate("What could shelter staff do with this?"),
                "strength": translate("Turns scores into operational signals"),
                "dashboard_use": translate("Campaign Finder and Sensitivity Demo"),
            },
        ]
    )


def workflow_dot(translate=lambda x: x) -> str:
    """Return Graphviz workflow for Streamlit rendering."""
    raw = translate("Raw AAC\\nintakes + outcomes")
    clean = translate("Clean + match\\nshelter episodes")
    features = translate("Leakage-safe\\nintake features")
    models = translate("Baselines +\\nBoosting + CatBoost")
    diagnostics = translate("Calibration\\nerrors + SHAP")
    story = translate("Dashboard\\nstory views")
    decisions = translate("Thesis evidence +\\nshelter signals")
    
    return f"""
digraph {{
  graph [rankdir=LR, bgcolor="transparent"];
  node [shape=box, style="rounded,filled", color="#d6dee8", fillcolor="#f8fafc", fontname="Arial"];
  edge [color="#64748b", arrowsize=0.8];

  raw [label="{raw}"];
  clean [label="{clean}"];
  features [label="{features}"];
  models [label="{models}"];
  diagnostics [label="{diagnostics}"];
  story [label="{story}"];
  decisions [label="{decisions}"];

  raw -> clean -> features -> models -> diagnostics -> story -> decisions;
}}
"""


def decision_sankey(translate=lambda x: x) -> go.Figure:
    """Return data-to-decision Sankey figure."""
    labels = [
        translate("AAC records"),
        translate("Episode dataset"),
        translate("Adoption model"),
        translate("LOS model"),
        translate("Reliability checks"),
        translate("SHAP explanations"),
        translate("Risk quadrants"),
        translate("Campaign candidates"),
        translate("Model sensitivity demo"),
    ]
    source = [0, 1, 1, 2, 3, 2, 4, 5, 6]
    target = [1, 2, 3, 4, 4, 5, 6, 7, 8]
    value = [10, 5, 5, 3, 3, 2, 3, 2, 2]
    fig = go.Figure(
        data=[
            go.Sankey(
                node={"label": labels, "pad": 18, "thickness": 16},
                link={"source": source, "target": target, "value": value},
            )
        ]
    )
    fig.update_layout(height=360, margin={"l": 10, "r": 10, "t": 10, "b": 10})
    return fig


def story_cards() -> list[dict[str, str]]:
    """Return real-life story cards for dashboard display."""
    return [
        {
            "title": "Probability Trust",
            "question": "When model says 70% adoption chance, does reality agree?",
            "artifact": "Calibration curve",
        },
        {
            "title": "Long-stay Risk",
            "question": "Which animals look adoptable but may wait longer?",
            "artifact": "Placement Risk Quadrant",
        },
        {
            "title": "Model Failure Modes",
            "question": "Where do false negatives and large LOS errors cluster?",
            "artifact": "Error Slice Explorer",
        },
        {
            "title": "Campaign Finder",
            "question": "Which cohorts may deserve targeted visibility?",
            "artifact": "Campaign Candidate Finder",
        },
        {
            "title": "Similar Cases",
            "question": "What happened historically to animals like this one?",
            "artifact": "Similar Historical Cases",
        },
    ]
