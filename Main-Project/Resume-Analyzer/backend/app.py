from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from resume_analyzer import ResumeAnalyzer
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

app = Flask(__name__, 
            template_folder='../frontend/templates',
            static_folder='../frontend/static')
CORS(app)

# Initialize analyzer
BASE_DIR = Path(__file__).parent
data_dir = BASE_DIR / 'data'
analyzer = ResumeAnalyzer(data_dir)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    # Check if either file or text was provided
    if 'resume' not in request.files and 'resume_text' not in request.form:
        return jsonify({"error": "No resume provided"}), 400
    
    resume_text = ""
    
    # Handle file upload
    if 'resume' in request.files:
        file = request.files['resume']
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400
        
        try:
            #  UTF-8 
            file_bytes = file.read()
            try:
                resume_text = file_bytes.decode('utf-8')
            except UnicodeDecodeError:
                resume_text = file_bytes.decode('latin-1')
        except Exception as e:
            return jsonify({"error": f"Error reading file: {str(e)}"}), 400
    
    # Handle direct text input
    else:
        resume_text = request.form.get('resume_text', '')
        if not resume_text.strip():
            return jsonify({"error": "Empty resume text provided"}), 400
    
    try:
        analysis = analyzer.analyze_resume(resume_text)
        return jsonify({
            "skills": analysis.get("skills", []),
            "matches": analysis.get("matches", []),
            "message": "Analysis completed successfully"
        })
    except Exception as e:
        return jsonify({"error": f"Analysis error: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)