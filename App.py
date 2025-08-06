from flask import Flask, request, render_template
import os
import io
import base64
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend
import matplotlib.pyplot as plt
from ehr_logic4 import EHRQuerier # Make sure to use the updated ehr_logic file

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize the querier once
querier = EHRQuerier()

def fig_to_base64(fig):
    """Converts a Matplotlib figure to a base64 encoded string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

@app.route('/', methods=['GET', 'POST'])
def index():
    """
    Main route for the web application. Handles file uploads, queries,
    and renders results with visualizations.
    """
    results = None
    summary_image_data = None
    drug_images_data = [] # Initialize as empty list

    if request.method == 'POST':
        file = request.files.get('excel_file')
        query = request.form.get('query')

        # Load file if provided. This will persist the loaded df in the querier object.
        if file and file.filename != '':
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            querier.load_file_web(filepath)

        # Process query if a query is entered.
        if query:
            # Check if data is loaded before querying
            if querier.df is None:
                results = "Please upload an Excel file before running a query."
            else:
                # Parse query and filter data
                parsed_types, parsed_gender, _, _, _, _, _ = querier.parse_query(query)
                filtered_df = querier.filter_data(parsed_types, parsed_gender)
                
                # Get summary text
                results = querier.summarize_query_results(filtered_df)
                
                # Generate summary visualizations
                summary_fig = querier.create_summary_visualizations(filtered_df)
                summary_image_data = fig_to_base64(summary_fig)
                plt.close(summary_fig)

                # Generate detailed drug visualizations
                drug_figs = querier.create_drug_visualizations(filtered_df)
                for fig in drug_figs:
                    drug_images_data.append(fig_to_base64(fig))
                    plt.close(fig)

    # Render the main page
    return render_template(
        'index.html', 
        query_results=results, 
        summary_image_data=summary_image_data,
        drug_images_data=drug_images_data
    )

if __name__ == '__main__':
    from waitress import serve
    serve(app, host='0.0.0.0', port=8080)
