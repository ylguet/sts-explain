#!/bin/sh
# Build report.pdf at the repository root from report/report.md.
# Needs pandoc (>= 3) and Google Chrome / Chromium (headless printing).
set -e
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
pandoc report.md --citeproc --bibliography=references.bib --math-method=mathml \
  --standalone --embed-resources --resource-path=.:.. --css=style.css \
  --metadata link-citations=true -o report.html
"$CHROME" --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$(pwd)/../report.pdf" "file://$(pwd)/report.html" 2>/dev/null
rm -f report.html
echo "wrote report.pdf"
