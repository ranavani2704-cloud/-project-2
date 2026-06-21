"""
Exploratory Data Analysis (EDA) script for a simple dataset.

This script performs the following steps:
1. Loads the iris dataset from scikit‑learn and converts it into a pandas DataFrame
   with human‑friendly column names. The last column contains the species label.
2. Saves the raw DataFrame to a CSV file in the ``data`` directory.
3. Generates summary statistics for all numerical features and writes them to
   a CSV file. Also computes a correlation matrix for the numerical features
   and writes it to a separate CSV file in the ``output`` directory.
4. Builds an interactive dashboard consisting of four plots laid out in a
   2×2 grid using Plotly:
   - Histogram of sepal length
   - Histogram of sepal width
   - Scatter plot of sepal length vs petal length, colour coded by species
   - Heatmap of the correlation matrix
   The resulting dashboard is saved as an HTML file with the Plotly
   JavaScript library embedded so that it works offline.

The generated files allow you to explore the dataset interactively
without requiring any external network access.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris


def main() -> None:
    # Determine project root relative to this script
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    data_dir = project_root / "data"
    charts_dir = project_root / "charts"
    output_dir = project_root / "output"

    # Ensure directories exist
    for d in (data_dir, charts_dir, output_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load the iris dataset
    iris = load_iris()
    feature_names = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
    df = pd.DataFrame(iris.data, columns=feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

    # Save the raw dataset
    raw_csv_path = data_dir / "iris_raw.csv"
    df.to_csv(raw_csv_path, index=False)

    # Compute summary statistics for numerical features
    summary_stats = df[feature_names].describe().T  # Transpose for readability
    summary_csv_path = output_dir / "summary_statistics.csv"
    summary_stats.to_csv(summary_csv_path)

    # Compute correlation matrix
    corr_matrix = df[feature_names].corr()
    corr_csv_path = output_dir / "correlation_matrix.csv"
    corr_matrix.to_csv(corr_csv_path)

    # Build interactive dashboard
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Sepal Length Distribution",
            "Sepal Width Distribution",
            "Sepal Length vs. Petal Length",
            "Feature Correlation Heatmap",
        ),
        specs=[
            [{"type": "histogram"}, {"type": "histogram"}],
            [{"type": "scatter"}, {"type": "heatmap"}],
        ],
    )

    # Histogram of sepal length
    fig.add_trace(
        go.Histogram(
            x=df["sepal_length"],
            nbinsx=20,
            name="Sepal Length",
            marker=dict(color="#636EFA"),
        ),
        row=1,
        col=1,
    )

    # Histogram of sepal width
    fig.add_trace(
        go.Histogram(
            x=df["sepal_width"],
            nbinsx=20,
            name="Sepal Width",
            marker=dict(color="#EF553B"),
        ),
        row=1,
        col=2,
    )

    # Scatter plot of sepal length vs petal length coloured by species
    # For clarity we loop through species to create separate traces
    species_categories = df["species"].unique()
    colors = ["#00CC96", "#AB63FA", "#FFA15A"]
    for species_name, color in zip(species_categories, colors):
        subset = df[df["species"] == species_name]
        fig.add_trace(
            go.Scatter(
                x=subset["sepal_length"],
                y=subset["petal_length"],
                mode="markers",
                name=species_name,
                marker=dict(color=color, size=6, opacity=0.8),
                showlegend=True,
            ),
            row=2,
            col=1,
        )

    # Heatmap for correlation matrix
    # Flatten correlation matrix for plotly heatmap
    heatmap_trace = go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.index,
        colorscale="Viridis",
        colorbar=dict(title="Correlation"),
    )
    fig.add_trace(heatmap_trace, row=2, col=2)

    # Update layout for readability
    fig.update_layout(
        title_text="Iris Dataset Exploratory Analysis Dashboard",
        height=800,
        width=1200,
        bargap=0.1,
        legend=dict(
            x=1.05,
            y=1,
            bordercolor="rgba(0,0,0,0)",
            bgcolor="rgba(255,255,255,0)",
        ),
    )

    # Save interactive dashboard
    dashboard_path = output_dir / "dashboard.html"
    # include_plotlyjs='embed' ensures the JS library is inlined and does not
    # require external requests. full_html=True produces a standalone HTML file.
    fig.write_html(
        dashboard_path,
        include_plotlyjs="embed",
        full_html=True,
    )

    # Write a simple text report summarising key insights
    report_lines = []
    report_lines.append("Exploratory Data Analysis Report for the Iris Dataset\n")
    report_lines.append("Dataset Overview:\n")
    report_lines.append(
        "The Iris dataset consists of 150 samples of iris flowers with four numerical "
        "features: sepal length, sepal width, petal length and petal width. "
        "Each sample belongs to one of three species: setosa, versicolor or virginica.\n"
    )
    report_lines.append("Key Observations:\n")
    # Observation 1: range of sepal length
    sl_range = df["sepal_length"].min(), df["sepal_length"].max()
    report_lines.append(
        f"- Sepal length varies from {sl_range[0]:.1f} cm to {sl_range[1]:.1f} cm.\n"
    )
    sw_range = df["sepal_width"].min(), df["sepal_width"].max()
    report_lines.append(
        f"- Sepal width ranges from {sw_range[0]:.1f} cm to {sw_range[1]:.1f} cm.\n"
    )
    pl_range = df["petal_length"].min(), df["petal_length"].max()
    report_lines.append(
        f"- Petal length spans from {pl_range[0]:.1f} cm to {pl_range[1]:.1f} cm, indicating a wider spread than sepal measurements.\n"
    )
    # Observations from correlation matrix
    # Identify the strongest absolute correlation between any pair of distinct features.
    # We first create a copy of the correlation matrix with zeros on the diagonal.
    corr_matrix_no_diag = corr_matrix.copy()
    np.fill_diagonal(corr_matrix_no_diag.values, 0)
    # Unstack to a Series to simplify finding the global maximum.
    corr_stacked = corr_matrix_no_diag.abs().unstack()
    # Remove duplicate entries by ensuring the first level is lexically less than the second.
    corr_stacked = corr_stacked[corr_stacked.index.get_level_values(0) < corr_stacked.index.get_level_values(1)]
    # Find the pair with the maximum absolute correlation.
    if not corr_stacked.empty:
        max_pair = corr_stacked.idxmax()
        max_corr_value = corr_matrix.loc[max_pair[0], max_pair[1]]
        report_lines.append(
            f"- The strongest correlation among features is between {max_pair[0]} and {max_pair[1]} "
            f"(correlation = {max_corr_value:.2f}).\n"
        )
    # Save report to a file
    report_path = output_dir / "report.txt"
    report_path.write_text("".join(report_lines))

    print("EDA complete. Files generated:")
    print(f"- Raw dataset: {raw_csv_path}")
    print(f"- Summary statistics: {summary_csv_path}")
    print(f"- Correlation matrix: {corr_csv_path}")
    print(f"- Dashboard: {dashboard_path}")
    print(f"- Report: {report_path}")


if __name__ == "__main__":
    main()