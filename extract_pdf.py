import pdfplumber
import json

pdf_path = '/vercel/sandbox/uploads/Parallel Computing Project Report.pdf'

with pdfplumber.open(pdf_path) as pdf:
    content = []
    for i, page in enumerate(pdf.pages):
        text = page.extract_text()
        content.append({
            'page': i + 1,
            'text': text
        })
    
    print(json.dumps(content, ensure_ascii=False, indent=2))
