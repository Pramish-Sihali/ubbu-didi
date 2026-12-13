#!/usr/bin/env bash
# Converts the report to PDF with LibreOffice. Run from the project root: bash scripts/make_pdf.sh
set -e
cd "$(dirname "$0")/../report"
zip -d Dashboard_Report.docx '*/' >/dev/null 2>&1 || true
libreoffice --headless --convert-to pdf Dashboard_Report.docx >/dev/null 2>&1
pdfinfo Dashboard_Report.pdf | grep Pages
