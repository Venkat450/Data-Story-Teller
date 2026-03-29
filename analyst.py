import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from scipy import stats
from scipy.stats import f_oneway, chi2_contingency
from statsmodels.stats.outliers_influence import variance_inflation_factor

def encode_plot():
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

def compute_vif(df, numeric_cols):
    clean = df[numeric_cols].dropna()
    if len(clean.columns) < 2:
        return []
    vif_data = []
    for i, col in enumerate(clean.columns):
        try:
            vif = variance_inflation_factor(clean.values, i)
            vif_data.append({
                "column": col,
                "vif": round(float(vif), 2),
                "interpretation": (
                    "no multicollinearity" if vif < 5
                    else "moderate multicollinearity" if vif < 10
                    else "serious multicollinearity"
                )
            })
        except:
            pass
    return sorted(vif_data, key=lambda x: x["vif"], reverse=True)

def run_anova(df, numeric_col, cat_col, max_categories=10):
    top_cats = df[cat_col].value_counts().head(max_categories).index
    filtered = df[df[cat_col].isin(top_cats)]
    groups = [
        filtered[filtered[cat_col] == cat][numeric_col].dropna()
        for cat in top_cats
    ]
    groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 2:
        return None, None
    f_stat, p_value = f_oneway(*groups)
    return round(float(f_stat), 4), round(float(p_value), 6)

def run_chi_square(df, col_a, col_b):
    contingency = pd.crosstab(df[col_a], df[col_b])
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return None, None
    chi2, p, _, _ = chi2_contingency(contingency)
    return round(float(chi2), 4), round(float(p), 6)

def run_pearson(df, col_a, col_b):
    clean = df[[col_a, col_b]].dropna()
    if len(clean) < 3:
        return None, None
    r, p = stats.pearsonr(clean[col_a], clean[col_b])
    return round(float(r), 4), round(float(p), 6)

def get_significance_label(p):
    if p is None:
        return "untested"
    if p < 0.001:
        return "highly significant"
    if p < 0.01:
        return "very significant"
    if p < 0.05:
        return "significant"
    return "not significant"

def analyse(df: pd.DataFrame, target_col: str = None):
    plots = []
    summary = {}

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # --- Basic info ---
    summary["rows"] = len(df)
    summary["columns"] = len(df.columns)
    summary["missing_total"] = int(df.isnull().sum().sum())
    summary["duplicate_rows"] = int(df.duplicated().sum())
    summary["numeric_columns"] = numeric_cols
    summary["categorical_columns"] = categorical_cols
    summary["target_column"] = target_col
    summary["column_profiles"] = []

    # --- Per column profiles + plots ---
    for col in df.columns:
        col_data = df[col]
        profile = {
            "name": col,
            "type": str(col_data.dtype),
            "missing": int(col_data.isnull().sum()),
            "missing_pct": round(col_data.isnull().mean() * 100, 1)
        }

        if col in numeric_cols:
            clean = col_data.dropna()
            skewness = float(clean.skew())
            z_scores = np.abs(stats.zscore(clean))
            outlier_count = int((z_scores > 3).sum())

            profile.update({
                "min": round(float(clean.min()), 2),
                "max": round(float(clean.max()), 2),
                "mean": round(float(clean.mean()), 2),
                "median": round(float(clean.median()), 2),
                "std": round(float(clean.std()), 2),
                "skewness": round(skewness, 2),
                "skew_interpretation": (
                    "roughly symmetric" if abs(skewness) < 0.5
                    else "moderately skewed" if abs(skewness) < 1
                    else "highly skewed"
                ),
                "outliers": outlier_count,
                "mean_median_gap_pct": round(
                    abs(clean.mean() - clean.median()) / (clean.mean() + 1e-9) * 100, 1
                )
            })

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            fig.suptitle(f'Distribution — {col}', fontsize=13, fontweight='bold')
            axes[0].hist(clean, bins=30, color='#4A90D9', edgecolor='white', linewidth=0.5)
            axes[0].axvline(clean.mean(), color='#E74C3C', linestyle='--', linewidth=1.5, label=f'Mean: {clean.mean():.2f}')
            axes[0].axvline(clean.median(), color='#2ECC71', linestyle='--', linewidth=1.5, label=f'Median: {clean.median():.2f}')
            axes[0].legend(fontsize=9)
            axes[0].set_xlabel(col)
            axes[0].set_ylabel('Count')
            axes[0].spines['top'].set_visible(False)
            axes[0].spines['right'].set_visible(False)
            axes[1].boxplot(clean, vert=True, patch_artist=True,
                           boxprops=dict(facecolor='#4A90D9', alpha=0.7),
                           medianprops=dict(color='#E74C3C', linewidth=2))
            axes[1].set_ylabel(col)
            axes[1].spines['top'].set_visible(False)
            axes[1].spines['right'].set_visible(False)
            plt.tight_layout()
            plots.append({
                "title": f"Distribution — {col}",
                "type": "distribution",
                "column": col,
                "image": encode_plot()
            })

        else:
            value_counts = col_data.value_counts()
            profile.update({
                "unique": int(col_data.nunique()),
                "top_values": {str(k): int(v) for k, v in value_counts.head(5).items()},
                "top_value": str(value_counts.index[0]),
                "top_value_pct": round(value_counts.iloc[0] / len(col_data) * 100, 1)
            })

            top = value_counts.head(10)
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(top.index.astype(str), top.values, color='#4A90D9', edgecolor='white', linewidth=0.5)
            ax.set_title(f'Top values — {col}', fontsize=13, fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel('Count')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            plt.xticks(rotation=30, ha='right')
            plt.tight_layout()
            plots.append({
                "title": f"Top values — {col}",
                "type": "bar",
                "column": col,
                "image": encode_plot()
            })

        summary["column_profiles"].append(profile)

    # --- Correlation matrix (numeric vs numeric — Pearson) ---
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        fig, ax = plt.subplots(figsize=(max(6, len(numeric_cols)), max(5, len(numeric_cols) - 1)))
        im = ax.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_xticks(range(len(numeric_cols)))
        ax.set_yticks(range(len(numeric_cols)))
        ax.set_xticklabels(numeric_cols, rotation=45, ha='right', fontsize=10)
        ax.set_yticklabels(numeric_cols, fontsize=10)
        for i in range(len(numeric_cols)):
            for j in range(len(numeric_cols)):
                ax.text(j, i, f'{corr.values[i, j]:.2f}',
                       ha='center', va='center', fontsize=9,
                       color='white' if abs(corr.values[i, j]) > 0.6 else 'black')
        ax.set_title('Correlation matrix (Pearson)', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plots.append({
            "title": "Correlation matrix",
            "type": "correlation",
            "image": encode_plot()
        })

    # --- Full correlation tests (all column type combinations) ---
    all_relationships = []

    # Numeric vs numeric — Pearson
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            col_a, col_b = numeric_cols[i], numeric_cols[j]
            r, p = run_pearson(df, col_a, col_b)
            if p is not None:
                all_relationships.append({
                    "col_a": col_a,
                    "col_b": col_b,
                    "test": "pearson",
                    "statistic": r,
                    "p_value": p,
                    "significant": p < 0.05,
                    "significance": get_significance_label(p)
                })

    # Categorical vs categorical — Chi-square
    for i in range(len(categorical_cols)):
        for j in range(i + 1, len(categorical_cols)):
            col_a, col_b = categorical_cols[i], categorical_cols[j]
            chi2, p = run_chi_square(df, col_a, col_b)
            if p is not None:
                all_relationships.append({
                    "col_a": col_a,
                    "col_b": col_b,
                    "test": "chi_square",
                    "statistic": chi2,
                    "p_value": p,
                    "significant": p < 0.05,
                    "significance": get_significance_label(p)
                })

    # Numeric vs categorical — ANOVA
    for num_col in numeric_cols:
        for cat_col in categorical_cols:
            f_stat, p = run_anova(df, num_col, cat_col)
            if p is not None:
                all_relationships.append({
                    "col_a": num_col,
                    "col_b": cat_col,
                    "test": "anova",
                    "statistic": f_stat,
                    "p_value": p,
                    "significant": p < 0.05,
                    "significance": get_significance_label(p)
                })

    summary["all_relationships"] = sorted(
        all_relationships, key=lambda x: x["p_value"]
    )

    # --- Top 10 features by significance ---
    if target_col and target_col in df.columns:
        target_relationships = [
            r for r in all_relationships
            if r["col_a"] == target_col or r["col_b"] == target_col
        ]
        summary["top_features"] = sorted(
            target_relationships, key=lambda x: x["p_value"]
        )[:10]
        summary["target_mode"] = f"ranked against target: {target_col}"
    elif target_col and target_col not in df.columns:
        summary["top_features"] = summary["all_relationships"][:10]
        summary["target_mode"] = f"target '{target_col}' not found in dataset — showing top pairwise relationships instead"
    else:
        summary["top_features"] = summary["all_relationships"][:10]
        summary["target_mode"] = "no target selected — showing top pairwise relationships"
    # --- Hypothesis testing summary plot ---
    if summary["top_features"]:
        features = summary["top_features"]
        labels = [f"{r['col_a']} vs {r['col_b']}" for r in features]
        raw_p_values = [r["p_value"] for r in features]
        clamped_p_values = [max(p, 1e-300) for p in raw_p_values]
        colors = ['#2ECC71' if p < 0.05 else '#E74C3C' for p in raw_p_values]

        fig, ax = plt.subplots(figsize=(10, max(4, len(labels) * 0.5)))
        bars = ax.barh(labels, [-np.log10(p) for p in clamped_p_values], color=colors)
        ax.axvline(-np.log10(0.05), color='black', linestyle='--',
                   linewidth=1, label='p = 0.05 threshold')
        ax.set_xlabel('-log10(p-value)  —  longer bar = more significant')
        ax.set_title('Top feature relationships by significance', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        plots.append({
            "title": "Hypothesis testing — top features",
            "type": "hypothesis",
            "image": encode_plot()
        })

    # --- Multicollinearity (VIF) ---
    if len(numeric_cols) >= 2:
        vif_results = compute_vif(df, numeric_cols)
        summary["vif"] = vif_results

        if vif_results:
            labels = [v["column"] for v in vif_results]
            values = [min(v["vif"], 20) for v in vif_results]
            colors = [
                '#2ECC71' if v["vif"] < 5
                else '#F39C12' if v["vif"] < 10
                else '#E74C3C'
                for v in vif_results
            ]

            fig, ax = plt.subplots(figsize=(10, max(4, len(labels) * 0.5)))
            ax.barh(labels, values, color=colors)
            ax.axvline(5, color='#F39C12', linestyle='--', linewidth=1, label='VIF = 5 (moderate)')
            ax.axvline(10, color='#E74C3C', linestyle='--', linewidth=1, label='VIF = 10 (serious)')
            ax.set_xlabel('VIF score (capped at 20 for display)')
            ax.set_title('Multicollinearity — Variance Inflation Factor', fontsize=13, fontweight='bold')
            ax.legend(fontsize=9)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            plt.tight_layout()
            plots.append({
                "title": "Multicollinearity — VIF",
                "type": "vif",
                "image": encode_plot()
            })

    return summary, plots