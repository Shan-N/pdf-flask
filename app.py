import os
import tempfile
from flask import Flask, request, jsonify
import boto3
from pdfminer.high_level import extract_text
from pdf2image import convert_from_path
import pytesseract
from dotenv import load_dotenv
import google.generativeai as genai

# ----------------- LOAD ENV -----------------
load_dotenv()

AWS_REGION = os.environ.get("AWS_REGION")
AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY")
AWS_S3_BUCKET = os.environ.get("AWS_S3_BUCKET")
GOOGLE_GEMINI_KEY = os.environ.get("GOOGLE_GEMINI_KEY")

if not all([AWS_REGION, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_S3_BUCKET, GOOGLE_GEMINI_KEY]):
    raise RuntimeError("❌ Missing one or more required environment variables!")

# ----------------- AWS CLIENT -----------------
s3 = boto3.client(
    "s3",
    region_name=AWS_REGION,
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
)

# ----------------- GEMINI CLIENT -----------------
genai.configure(api_key=GOOGLE_GEMINI_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")

# ----------------- FLASK APP -----------------
app = Flask(__name__)

# ----------------- HELPERS -----------------
def chunk_text(text, chunk_size=2000):
    """Split text into chunks for Gemini (to avoid token limits)."""
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

def extract_text_from_pdf(file_path):
    """Extract text using pdfminer; fallback to OCR via Tesseract."""
    try:
        text = extract_text(file_path)
        if text.strip():
            return text
    except Exception as e:
        print("⚠️ PDF text extraction failed:", e)

    # OCR fallback
    print("👉 Using OCR fallback...")
    text = ""
    images = convert_from_path(file_path)
    for img in images:
        text += pytesseract.image_to_string(img)
    return text

# ----------------- ROUTES -----------------
@app.route("/analyze", methods=["POST"])
def analyze_pdf():
    s3_key = request.form.get("s3Key")
    if not s3_key:
        return jsonify({"error": "s3Key missing"}), 400

    tmp_file_path = None
    try:
        # Download PDF from S3 into a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            s3.download_fileobj(AWS_S3_BUCKET, s3_key, tmp_file)
            tmp_file_path = tmp_file.name

        # Extract text
        document_text = extract_text_from_pdf(tmp_file_path)
        if not document_text.strip():
            return jsonify({"error": "Unable to extract text from PDF"}), 500

        # Chunk text
        chunks = chunk_text(document_text)

        # Analyze each chunk with Gemini
        results = []
        for i, chunk in enumerate(chunks):
            prompt = f"""
            You are a legal document analyzer.
            Analyze the following text (part {i+1} of {len(chunks)}) clause by clause.
            Limit the response to 5000 words.
            Explain in plain layman’s terms:

            {chunk}
            """

            response = model.generate_content(prompt)

            if response and response.text:
                results.append(response.text)
            else:
                results.append("⚠️ No response from Gemini.")

        return jsonify({"summary": "\n\n---\n\n".join(results)})

    except Exception as e:
        return jsonify({"error": f"Flask server error: {str(e)}"}), 500

    finally:
        if tmp_file_path and os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)

# ----------------- RUN -----------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
