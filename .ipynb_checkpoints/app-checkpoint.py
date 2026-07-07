import os
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, session, jsonify
from processor import DataProcessor
from visualizer import DataVisualizer

app = Flask(__name__)
app.secret_key = "dataforge_secret_key"  # Required for session

UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def index():
    """Clear session on home page to start fresh."""
    session.clear() 
    return render_template('index.html', uploaded=False, processed=False)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return "No file uploaded", 400
    
    file = request.files['file']
    if file.filename == '':
        return "No file selected", 400

    file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_path)
    
    # Store path in session for the next steps
    session['file_path'] = file_path
    return render_template('index.html', uploaded=True, processed=False)

@app.route('/process')
def process_file():
    file_path = session.get('file_path')
    if not file_path:
        return "Please upload a file first", 400

    try:
        # 1. Save a TRULY RAW version for visualization before any processing
        # We read it once simply to save it as a baseline
        raw_df = pd.read_csv(file_path, sep=None, engine='python')
        raw_path = os.path.join(app.config['UPLOAD_FOLDER'], "raw_baseline.csv")
        raw_df.to_csv(raw_path, index=False)
        session['raw_path'] = raw_path

        # 2. Initialize and run the DataProcessor
        processor = DataProcessor(file_path)
        cleaned_df, summary = processor.run_all()
        
        # 3. Save Cleaned Data specifically for the visualization dropdown
        cleaned_path = os.path.join(app.config['UPLOAD_FOLDER'], "cleaned_data.csv")
        cleaned_df.to_csv(cleaned_path, index=False)
        session['cleaned_path'] = cleaned_path
        
        # Generate HTML preview for the UI
        preview = cleaned_df.head(10).to_html(classes='table table-striped table-hover', index=False)
        
        return render_template('index.html', 
                               uploaded=False, 
                               processed=True, 
                               summary=summary, 
                               preview=preview)
    except Exception as e:
        return f"Error during processing: {str(e)}", 500

@app.route('/get_columns')
def get_columns():
    """Returns a list of numeric columns for the dropdown selection."""
    try:
        path = os.path.join(app.config['UPLOAD_FOLDER'], "cleaned_data.csv")
        if not os.path.exists(path):
            return jsonify({"error": "Cleaned data not found", "columns": []})
        
        # Read only numeric columns to populate the dropdown
        df = pd.read_csv(path, nrows=1)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        return jsonify({"columns": numeric_cols})
    except Exception as e:
        return jsonify({"error": str(e), "columns": []})

@app.route('/visualize', methods=['POST'])
def visualize():
    """Generates comparison plots using raw vs cleaned data."""
    try:
        data = request.json
        column = data.get('column')
        
        raw_path = session.get('raw_path')
        cleaned_path = session.get('cleaned_path')

        if not raw_path or not cleaned_path:
            return jsonify({"error": "Data files missing from session"})

        # Load both versions for true comparison
        df_before = pd.read_csv(raw_path)
        df_after = pd.read_csv(cleaned_path)

        # Generate plots via the Visualizer
        viz_results = DataVisualizer.generate_plots(df_before, df_after, column)
        return jsonify(viz_results)
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)