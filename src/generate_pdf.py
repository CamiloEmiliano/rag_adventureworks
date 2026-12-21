import base64
import os
import sys

# Step 1: Ensure required libraries are available
try:
    import markdown
    import requests
    from xhtml2pdf import pisa
except ImportError as exc:
    raise RuntimeError(
        "Missing required libraries. Install dependencies before running this script."
    ) from exc

# Step 2: Fetch and save the system_architecture.png if not present
dir_path = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(dir_path, "system_architecture.png")

mermaid_code = """flowchart TD
    %% Styling definitions
    classDef frontend fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#0D47A1;
    classDef gateway fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#1B5E20;
    classDef pipeline fill:#FFFDE7,stroke:#FBC02D,stroke-width:2px,color:#F57F17;
    classDef db fill:#FFEBEE,stroke:#C62828,stroke-width:2px,color:#B71C1C;
    classDef external fill:#F3E5F5,stroke:#6A1B9A,stroke-width:2px,color:#4A148C;

    %% Nodes
    UI["Streamlit Frontend<br>(user_interface.py)"]:::frontend
    GW["FastAPI Gateway<br>(api_gateway.py)"]:::gateway

    subgraph Orchestration [Orchestration & Validation Pipeline]
        GR["Input Guardrails<br>(guardrails.py)"]:::pipeline
        RT["Query Router<br>(router.py)"]:::pipeline
        EN["Context Enrichment<br>(enrichment.py)"]:::pipeline
        SR["Schema Retriever<br>(retriever.py)"]:::pipeline
        EM["Embeddings Engine<br>(embeddings.py)"]:::pipeline
        GE["SQL Generator<br>(generator.py)"]:::pipeline
    end

    DA["Database Adapter<br>(database.py)"]:::db
    PG[("PostgreSQL DB<br>(AdventureWorks)")]:::db

    OL["Ollama API<br>(Local LLM Server)"]:::external

    %% Connections
    UI -- "REST API (JSON / HTTP POST)" --> GW
    GW -- "1. Validate safety" --> GR
    GW -- "2. Determine routing path" --> RT
    GW -- "3. Enrich question & history" --> EN
    GW -- "4. Retrieve target schemas" --> SR
    SR -- "Generate question vector" --> EM
    EM -- "Embed text via nomic" --> OL
    GW -- "5. Generate safe SQL" --> GE
    GE -- "Prompt qwen2.5-coder" --> OL
    GE -- "Validate tables/columns" --> DA
    GW -- "6. Execute verified query" --> DA
    DA -- "Read-only SELECT / WITH" --> PG
    PG -- "Return raw tuples" --> DA
    DA -- "Format rows to dicts" --> GW
    GW -- "Return JSON payload" --> UI"""

if not os.path.exists(image_path):
    print("Generating system_architecture.png from Mermaid...")
    encoded = base64.b64encode(mermaid_code.encode("utf-8")).decode("utf-8")
    url = f"https://mermaid.ink/img/{encoded}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code == 200:
            with open(image_path, "wb") as f:
                f.write(response.content)
            print("Successfully downloaded image.")
        else:
            print(f"Failed to fetch image: {response.status_code}")
    except Exception as e:
        print(f"Error fetching image: {e}")

# Step 3: Read README.md and convert to HTML
readme_path = os.path.join(dir_path, "README.md")
if not os.path.exists(readme_path):
    print(f"Error: Could not find README.md at {readme_path}")
    sys.exit(1)

with open(readme_path, encoding="utf-8") as f:
    md_content = f.read()

# Remove the details tag from README for PDF print cleanliness
md_content = md_content.replace(
    "<details>\n<summary>💻 View Mermaid UML Source Code</summary>\n",
    "",
)
md_content = md_content.replace("\n</details>", "")

# Replace relative image with absolute image path so xhtml2pdf can find it
md_content = md_content.replace("system_architecture.png", image_path.replace("\\", "/"))

# Convert Markdown to HTML
html_content = markdown.markdown(md_content, extensions=["tables", "fenced_code"])

# Step 4: Inject CSS styling for a clean A4 PDF report
css = """
<style>
    @page {
        size: A4;
        margin: 2cm;
        @bottom-right {
            content: "Page " counter(page) " of " counter(pages);
            font-family: Helvetica, Arial, sans-serif;
            font-size: 8pt;
            color: #777;
        }
    }
    body {
        font-family: Helvetica, Arial, sans-serif;
        color: #333;
        line-height: 1.5;
        font-size: 10pt;
    }
    h1 {
        font-size: 22pt;
        color: #0D47A1;
        border-bottom: 2px solid #0D47A1;
        padding-bottom: 5px;
        margin-top: 0;
    }
    h2 {
        font-size: 15pt;
        color: #1565C0;
        border-bottom: 1px solid #ddd;
        padding-bottom: 3px;
        margin-top: 20px;
    }
    h3 {
        font-size: 11pt;
        color: #1B5E20;
        margin-top: 15px;
    }
    a {
        color: #1565C0;
        text-decoration: none;
    }
    code {
        font-family: Courier, monospace;
        background-color: #f5f5f5;
        padding: 2px 4px;
        font-size: 9pt;
    }
    pre {
        background-color: #f8f9fa;
        border: 1px solid #ddd;
        padding: 10px;
        margin: 10px 0;
        font-family: Courier, monospace;
        font-size: 8.5pt;
    }
    blockquote {
        border-left: 4px solid #1565C0;
        margin: 10px 0;
        padding-left: 10px;
        color: #555;
        background-color: #f9f9f9;
    }
    table {
        width: 100%;
        border-collapse: collapse;
        margin: 15px 0;
    }
    th {
        background-color: #f2f2f2;
        font-weight: bold;
        border: 1px solid #ddd;
        padding: 6px;
        font-size: 9pt;
        text-align: left;
    }
    td {
        border: 1px solid #ddd;
        padding: 6px;
        font-size: 9pt;
    }
    img {
        max-width: 100%;
        height: auto;
        display: block;
        margin: 15px auto;
    }
</style>
"""

full_html = f"<html><head>{css}</head><body>{html_content}</body></html>"

# Step 5: Convert HTML to PDF
pdf_path = os.path.join(dir_path, "README.pdf")
print("Generating PDF...")
with open(pdf_path, "wb") as pdf_file:
    pisa_status = pisa.CreatePDF(full_html, dest=pdf_file)

if not pisa_status.err:
    print(f"Success! PDF generated at: {pdf_path}")
else:
    print("Error during PDF generation:", pisa_status.err)
