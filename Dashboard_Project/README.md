# Interactive retail sales dashboard

Simulated dataset, 50,000 orders, 2024 to 2025 (random seed 20261207).

## Run the dashboard

```bash
cd dashboard
npm install
npm run dev
```

Then open the address Vite prints (usually http://localhost:5173).

## What is in this folder

| Path | Contents |
|---|---|
| `data/retail_orders.csv` | The dataset (50,000 rows, 13 columns) |
| `dashboard/` | Vite + React + Recharts source. `dashboard/public/data/` holds the copy of the CSV the app loads |
| `screenshots/` | `dashboard_full.png`, `dashboard_filtered_west.png`, and one PNG per chart (`fig1_kpis.png` to `fig8_tooltip_hover.png`) |
| `report/` | `Dashboard_Report.docx` and `Dashboard_Report.pdf` |
| `scripts/` | Scripts that regenerate the data, screenshots, and report |

## Regenerate everything (optional)

From this folder, after `npm install` here and in `dashboard/`:

```bash
node scripts/generate_data.js    # rewrites both copies of the CSV
cd dashboard && npm run build && npm run preview    # serves the built app on port 4173; leave it running
node scripts/screenshots.js      # in a second terminal; needs Google Chrome (set CHROME_PATH if it is not /usr/bin/google-chrome)
node scripts/build_report.js     # writes report/Dashboard_Report.docx
bash scripts/make_pdf.sh         # needs LibreOffice
```

## Patterns built into the data

- Strong fourth-quarter seasonality (Q4 is 37% of revenue)
- 2025 revenue is 11.7% above 2024
- Weekend days have about 55% fewer orders than weekdays
- Tables and Bookcases are loss-making
- Profit margin is 2.6% at a 20% discount and negative at 30% and 50%
