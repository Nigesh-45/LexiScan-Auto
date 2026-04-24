from fpdf import FPDF
import requests
import json

# Generate simple pdf
pdf = FPDF()
pdf.add_page()
pdf.set_font("helvetica", size=12)
text = "This Agreement is entered into by Acme Corp and Beta Ltd on January 1, 2024. The total cost is $50,000. It is governed by the laws of California."
pdf.multi_cell(0, 10, text)
pdf.output("test_contract.pdf")
print("Successfully generated test_contract.pdf")

print("Sending test_contract.pdf to /extract endpoint...\n")
with open("test_contract.pdf", "rb") as f:
    files = {"file": ("test_contract.pdf", f, "application/pdf")}
    response = requests.post("http://localhost:5001/extract", files=files)

print("Status code:", response.status_code)
if response.status_code == 200:
    print(json.dumps(response.json(), indent=4))
else:
    print("Error:", response.text)
