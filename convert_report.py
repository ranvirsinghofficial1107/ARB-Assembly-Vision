import os
import re
from fpdf import FPDF

class PDFReport(FPDF):
    def header(self):
        # Header on every page (except cover page)
        if self.page_no() > 1:
            self.set_font("helvetica", "I", 8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 10, clean_text("TATA Motors AI Anti-Roll Bar (ARB) Assembly Verification Project"), border=0, align="L")
            self.cell(0, 10, clean_text(f"Page {self.page_no()}"), border=0, align="R")
            self.ln(12)
            self.set_draw_color(220, 220, 220)
            self.line(15, 20, 195, 20)

    def footer(self):
        # Footer on every page
        if self.page_no() > 1:
            self.set_y(-15)
            self.set_font("helvetica", "I", 8)
            self.set_text_color(150, 150, 150)
            self.cell(0, 10, clean_text("CONFIDENTIAL - FOR INTERNAL USE ONLY"), border=0, align="C")

def clean_text(text):
    # Replace unicode characters that are not supported by Helvetica font (latin-1)
    replacements = {
        "\u2014": "-",   # em dash
        "\u2013": "-",   # en dash
        "\u201c": '"',   # left double quote
        "\u201d": '"',   # right double quote
        "\u2018": "'",   # left single quote
        "\u2019": "'",   # right single quote
        "\u2265": ">=",  # greater than or equal to
        "\u2264": "<=",  # less than or equal to
        "\u00b1": "+/-", # plus-minus
        "\u2192": "->",  # right arrow
        "\u22ef": "...", # ellipsis
        "\u00d7": "x",    # multiplication sign
        "\u25cf": "*",   # black circle bullet
    }
    for orig, rep in replacements.items():
        text = text.replace(orig, rep)
    # Also encode as latin-1, replacing anything else we missed
    return text.encode('latin-1', 'replace').decode('latin-1')

def build_pdf(md_path, pdf_path):
    pdf = PDFReport()
    pdf.set_margins(15, 20, 15)
    pdf.add_page()
    
    # Enable auto page break
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # ─── COVER PAGE ───────────────────────────────────────────────────────────
    pdf.ln(35)
    pdf.set_font("helvetica", "", 16)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 10, clean_text("TATA MOTORS"), align="C", ln=True)
    pdf.ln(5)
    
    pdf.set_font("helvetica", "B", 24)
    pdf.set_text_color(15, 23, 42) # dark navy/slate
    pdf.multi_cell(0, 12, clean_text("AI Anti-Roll Bar (ARB) Assembly\nVerification Project"), align="C")
    pdf.ln(5)
    
    pdf.set_draw_color(239, 68, 68) # Red accent line
    pdf.set_line_width(1)
    pdf.line(40, pdf.get_y(), 170, pdf.get_y())
    pdf.ln(15)
    
    pdf.set_font("helvetica", "", 14)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 10, clean_text("Comprehensive Project Report"), align="C", ln=True)
    pdf.ln(3)
    pdf.set_font("helvetica", "I", 11)
    pdf.cell(0, 10, clean_text("Scalable Computer Vision Quality Control for Industrial ARB Assembly"), align="C", ln=True)
    
    pdf.ln(65)
    pdf.set_font("helvetica", "B", 10)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(40, 6, clean_text("Prepared for:"), ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(0, 6, clean_text("Engineering Leadership & Technical Team"), ln=True)
    
    pdf.set_font("helvetica", "B", 10)
    pdf.cell(40, 6, clean_text("Subject:"), ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(0, 6, clean_text("Multi-threaded Local GUI, YOLOv8 Inference Engine, and System Architecture"), ln=True)
    
    pdf.set_font("helvetica", "B", 10)
    pdf.cell(40, 6, clean_text("Report Type:"), ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(0, 6, clean_text("Technical & Business Project Report"), ln=True)
    
    # ─── REPORT BODY ──────────────────────────────────────────────────────────
    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        
    in_table = False
    table_rows = []
    
    body_started = False
    
    for line in lines:
        line_strip = line.strip()
        
        # We start rendering content from Table of Contents or first chapter
        if "Table of Contents" in line_strip:
            body_started = True
            pdf.add_page()
            pdf.ln(10)
            pdf.set_font("helvetica", "B", 18)
            pdf.set_text_color(15, 23, 42)
            pdf.cell(0, 10, clean_text("Table of Contents"), ln=True)
            pdf.ln(5)
            continue
            
        if not body_started:
            continue
            
        # Skip horizontal dividers
        if line_strip == "---":
            continue
            
        # Handle Table
        if line_strip.startswith("|"):
            in_table = True
            parts = [p.strip() for p in line_strip.split("|")[1:-1]]
            # Skip separator line (e.g. | :--- | :--- |)
            if all(p.startswith(":") or p.startswith("-") or p == "" for p in "".join(parts)):
                continue
            table_rows.append(parts)
            continue
        elif in_table:
            # Table ended, render it using fpdf2's built-in table
            if table_rows:
                pdf.ln(4)
                pdf.set_font("helvetica", "", 9)
                pdf.set_text_color(50, 50, 50)
                with pdf.table(col_widths=(35, 50, 95), line_height=5) as table:
                    for r_data in table_rows:
                        row = table.row()
                        for cell_text in r_data:
                            # Clean markdown bold markers
                            clean_cell = cell_text.replace("**", "").replace("\\n", "\n")
                            # If it looks like a header, make it bold
                            if "UI Section" in clean_cell or "Visual Styling" in clean_cell or "Functionality" in clean_cell:
                                pdf.set_font("helvetica", "B", 9)
                            else:
                                pdf.set_font("helvetica", "", 9)
                            row.cell(clean_text(clean_cell))
                pdf.ln(4)
            in_table = False
            table_rows = []
            
        # Skip Mermaid diagrams & code blocks
        if (line_strip.startswith("```") or 
            line_strip.startswith("graph ") or 
            line_strip.startswith("flowchart ") or 
            line_strip.startswith("subgraph ") or 
            line_strip.startswith("end") or 
            ("-->" in line_strip and not line_strip.startswith("*")) or
            line_strip.startswith(":::") or
            line_strip.startswith("/*") or
            line_strip.startswith("class ") or
            line_strip.startswith("CLASS_NAMES =") or
            line_strip.startswith("CLASS_COLORS =") or
            line_strip.startswith("self.") or
            line_strip.startswith("bar_ok =") or
            line_strip.startswith("results =") or
            line_strip.startswith("model.train(")):
            continue
            
        # Headings
        if line_strip.startswith("# "):
            pdf.ln(10)
            pdf.set_font("helvetica", "B", 18)
            pdf.set_text_color(15, 23, 42)
            pdf.cell(0, 10, clean_text(line_strip[2:]), ln=True)
            pdf.ln(4)
        elif line_strip.startswith("## "):
            pdf.ln(8)
            pdf.set_font("helvetica", "B", 14)
            pdf.set_text_color(15, 23, 42)
            # Add page break before chapters for clean spacing
            if line_strip[3:].startswith("Chapter"):
                pdf.add_page()
                pdf.ln(10)
            pdf.cell(0, 10, clean_text(line_strip[3:]), ln=True)
            pdf.ln(4)
        elif line_strip.startswith("### "):
            pdf.ln(6)
            pdf.set_font("helvetica", "B", 11)
            pdf.set_text_color(180, 50, 50) # red color for sections
            pdf.cell(0, 8, clean_text(line_strip[4:]), ln=True)
            pdf.ln(2)
        elif line_strip.startswith("#### "):
            pdf.ln(4)
            pdf.set_font("helvetica", "B", 10)
            pdf.set_text_color(50, 50, 50)
            pdf.cell(0, 6, clean_text(line_strip[5:]), ln=True)
            pdf.ln(2)
        # Bullet list items
        elif line_strip.startswith("* ") or line_strip.startswith("- "):
            pdf.set_font("helvetica", "", 10)
            pdf.set_text_color(80, 80, 80)
            pdf.set_x(20)
            # Add bullet points character
            pdf.write(5, "- ")
            text = line_strip[2:]
            # Clean markdown links [text](url) -> text
            text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
            # Clean bold markers
            text = text.replace("**", "")
            pdf.multi_cell(0, 5, clean_text(text))
            pdf.ln(1.5)
        elif re.match(r'^\d+\.\s', line_strip):
            pdf.set_font("helvetica", "", 10)
            pdf.set_text_color(80, 80, 80)
            match = re.match(r'^(\d+\.\s)(.*)', line_strip)
            prefix = match.group(1)
            text = match.group(2)
            pdf.set_x(20)
            pdf.write(5, prefix)
            text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
            text = text.replace("**", "")
            pdf.multi_cell(0, 5, clean_text(text))
            pdf.ln(1.5)
        # Normal text paragraph
        elif line_strip:
            # Handle alert callouts (> [!IMPORTANT] style)
            if line_strip.startswith(">"):
                pdf.set_font("helvetica", "I", 9.5)
                pdf.set_text_color(180, 50, 50)
                text = line_strip.lstrip("> ").replace("[!IMPORTANT]", "IMPORTANT:").replace("[!NOTE]", "NOTE:")
            else:
                pdf.set_font("helvetica", "", 10)
                pdf.set_text_color(60, 60, 60)
                text = line_strip
                
            text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
            text = text.replace("**", "")
            pdf.multi_cell(0, 6.5, clean_text(text))
            pdf.ln(3.5)
            
    pdf.output(pdf_path)
    print(f"PDF successfully built and saved to {pdf_path}")

if __name__ == "__main__":
    md_file = "/Users/ranvirsingh/.gemini/antigravity/scratch/GSL-Assembly-Vision/arb_assembly_project_report.md"
    pdf_file = "/Users/ranvirsingh/.gemini/antigravity/scratch/GSL-Assembly-Vision/arb_assembly_project_report.pdf"
    build_pdf(md_file, pdf_file)
