import google.generativeai as genai
import PyPDF2 as pdf
import json
import re

def configure_genai(api_key):
    """Configure the Generative AI API with error handling."""
    try:
        genai.configure(api_key=api_key)
    except Exception as e:
        raise Exception(f"Failed to configure Generative AI: {str(e)}")
    

def get_gemini_response(prompt):
    try:
        model = genai.GenerativeModel("models/gemini-2.5-flash")

        response = model.generate_content(prompt)

        if not response or not hasattr(response, "text") or not response.text:
            raise Exception("Empty response from Gemini API")

        text = response.text.strip()

        # Try to parse JSON directly
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            # Try extracting JSON from inside extra text
            import re
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return match.group()
            raise Exception("Gemini did not return valid JSON")

    except Exception as e:
        raise Exception(f"Error generating response: {str(e)}")


def extract_pdf_text(uploaded_file):
    """Extract text from a PDF file-like object (Streamlit UploadedFile)."""
    try:
        reader = pdf.PdfReader(uploaded_file)
        if len(reader.pages) == 0:
            raise Exception("PDF file is empty")

        text_chunks = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_chunks.append(page_text)

        if not text_chunks:
            raise Exception("No text could be extracted from the PDF")

        return " ".join(text_chunks)

    except Exception as e:
        raise Exception(f"Error extracting PDF text: {str(e)}")


def prepare_prompt(resume_text, job_description):
    """Prepare the input prompt with improved structure and validation."""
    if not resume_text or not job_description:
        raise ValueError("Resume text and job description cannot be empty")
        
    prompt_template = """
    Act as an expert ATS (Applicant Tracking System) specialist with deep expertise in:
    - Technical fields
    - Software engineering
    - Data science
    - Data analysis
    - Big data engineering
    
    Evaluate the following resume against the job description. Consider that the job market 
    is highly competitive. Provide detailed feedback for resume improvement.
    
    Resume:
    {resume_text}
    
    Job Description:
    {job_description}
    
    Provide a response in the following JSON format ONLY:
    {{
        "JD Match": "percentage between 0-100",
        "MissingKeywords": ["keyword1", "keyword2", ...],
        "Profile Summary": "detailed analysis of the match and specific improvement suggestions"
    }}
    """
    
    return prompt_template.format(
        resume_text=resume_text.strip(),
        job_description=job_description.strip()
    )