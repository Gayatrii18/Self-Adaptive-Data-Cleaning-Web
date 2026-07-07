import matplotlib
matplotlib.use('Agg')  # Required for non-interactive background plotting
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import pandas as pd

class DataVisualizer:
    @staticmethod
    def _get_base64_plot():
        """Helper to convert matplotlib figure to base64 string."""
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode('utf-8')
        plt.close()
        return plot_url

    @staticmethod
    def generate_plots(before_df, after_df, column):
        # 1. Check if column is numeric
        if not pd.api.types.is_numeric_dtype(before_df[column]):
            return {"error": "Visualization supported only for numeric columns"}

        plots = {}

        # A. Distribution Comparison (KDE)
        plt.figure(figsize=(10, 5))
        sns.kdeplot(before_df[column], label='Before Cleaning', fill=True, color="red")
        sns.kdeplot(after_df[column], label='After Cleaning', fill=True, color="blue")
        plt.title(f"Distribution Comparison: {column}")
        plt.legend()
        plots['dist'] = DataVisualizer._get_base64_plot()

        # B. Boxplot Comparison
        plt.figure(figsize=(10, 5))
        data_to_plot = [before_df[column].dropna(), after_df[column]]
        plt.boxplot(data_to_plot, labels=['Before', 'After'], patch_artist=True)
        plt.title(f"Outlier Comparison: {column}")
        plots['box'] = DataVisualizer._get_base64_plot()


        # D. Variance Calculation
        var_before = before_df[column].var()
        var_after = after_df[column].var()
        
        return {
            "plots": plots,
            "stats": {
                "var_before": round(float(var_before), 4),
                "var_after": round(float(var_after), 4),
                "diff": round(float(var_before - var_after), 4)
            }
        }