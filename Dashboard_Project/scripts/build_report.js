// Builds report/Dashboard_Report.docx (APA 7 student paper). Run: node scripts/build_report.js
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Header, PageNumber, AlignmentType, Table, TableRow, TableCell,
  WidthType, BorderStyle, ExternalHyperlink, LineRuleType, VerticalAlign,
} = require('docx');

const ROOT = path.join(__dirname, '..');
const FONT = 'Times New Roman';
const SINGLE = { line: 276, lineRule: LineRuleType.AUTO };
const DOUBLE = { line: 480, lineRule: LineRuleType.AUTO };

const run = (text, o = {}) => new TextRun({ text, font: FONT, size: 24, ...o });
const centered = (text, o = {}, spacing = DOUBLE) =>
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { ...spacing, before: 0, after: 0 }, children: [run(text, o)] });
const heading = (text) =>
  new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { ...SINGLE, before: 120, after: 80 }, children: [run(text, { bold: true })] });
// Body paragraph; `parts` is a string or an array of strings / [text, options] pairs
const body = (parts, o = {}) =>
  new Paragraph({
    indent: { firstLine: 720 }, spacing: { ...SINGLE, before: 0, after: 80 }, ...o,
    children: (Array.isArray(parts) ? parts : [parts]).map((p) => (typeof p === 'string' ? run(p) : run(p[0], p[1]))),
  });

// ---------- Title page ----------
const blank = () => centered('');
const titlePage = [
  blank(), blank(), blank(),
  centered('Designing an Interactive Retail Sales Dashboard: Project Report', { bold: true }),
  blank(),
  centered('[Student Name]'),
  centered('[Department, University]'),
  centered('[Course Number: Course Name]'),
  centered('[Instructor Name]'),
  centered('December 7, 2026'),
];

// ---------- Body ----------
const bodyTitle = new Paragraph({
  pageBreakBefore: true, alignment: AlignmentType.CENTER, spacing: { ...SINGLE, before: 0, after: 80 },
  children: [run('Designing an Interactive Retail Sales Dashboard: Project Report', { bold: true })],
});

const T = (text, o = {}) => run(text, { size: 20, ...o });
const line = { style: BorderStyle.SINGLE, size: 6, color: '000000' };
const none = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
const COLS = [1750, 1500, 2850, 3260];
const cell = (text, i, { header = false, last = false } = {}) =>
  new TableCell({
    width: { size: COLS[i], type: WidthType.DXA },
    verticalAlign: VerticalAlign.TOP,
    margins: { top: 30, bottom: 30, left: 60, right: 60 },
    borders: { top: header ? line : none, bottom: header || last ? line : none, left: none, right: none },
    children: [new Paragraph({ spacing: { ...SINGLE, before: 0, after: 0 }, children: [T(text)] })],
  });
const ROWS = [
  ['Key figures', 'Stat tiles', 'How large is the business, and is it growing?', 'Single numbers need no chart; exact values read fastest as text.'],
  ['Monthly revenue', 'Line chart, two series', 'When does revenue peak, and how does 2025 compare with 2024?', 'Position on a common scale; solid and dashed lines separate the years without relying on color.'],
  ['Revenue by region', 'Horizontal bar chart', 'Which region sells the most?', 'Length from a shared baseline; the bars double as a filter control.'],
  ['Category revenue by segment', 'Stacked horizontal bar chart', 'What does each segment contribute to each category?', 'Shows totals and parts together; fixed segment colors with a legend.'],
  ['Profit by sub-category', 'Sorted diverging bar chart', 'Which products make or lose money?', 'Sorting and a zero baseline expose the losses; blue and red mark the sign.'],
  ['Profit margin by discount level', 'Column chart', 'At what discount does margin turn negative?', 'Five ordered levels read left to right; labels give exact values.'],
  ['Order volume by weekday and month', 'Heatmap', 'When are orders placed?', 'Shows a two-way pattern in a compact grid; one-hue scale with the count printed in each cell.'],
];
const table = new Table({
  width: { size: 9360, type: WidthType.DXA },
  columnWidths: COLS,
  borders: { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none },
  rows: [
    new TableRow({ tableHeader: true, children: ['Component', 'Chart type', 'Question answered', 'Design reason'].map((t, i) => cell(t, i, { header: true })) }),
    ...ROWS.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, { last: ri === ROWS.length - 1 })) })),
  ],
});

const bodyContent = [
  bodyTitle,
  heading('Introduction and Dataset'),
  body('This report describes an interactive dashboard built to explore two years of retail sales. Dashboards are now used well beyond single-screen status monitoring, and their design depends on the audience and the decisions they support (Sarikaya et al., 2019). The intended user here is a sales manager who needs to see where revenue and profit come from and where money is being lost. The data are simulated: 50,000 orders dated January 2024 to December 2025, generated with a fixed random seed (20261207) so that every figure can be reproduced. Each order records its date, region, customer segment, category, sub-category, quantity, discount, revenue, and profit. Total revenue is $17.07 million and total profit is $1.88 million, a margin of 11.0%.'),
  heading('Dashboard Layout'),
  body('The dashboard is a single scrolling page built with React and Recharts (see Figure 1). It reads from top to bottom, from summary to detail: a filter bar, a row of five key figures, a full-width monthly trend, two rows of paired charts, and a heatmap. This follows the common pattern of placing aggregated numbers above the detailed views that explain them (Bach et al., 2023). The page uses a white background, thin gray card borders, and light horizontal gridlines, with no shadows, gradients, or 3D effects. Every chart carries a short title and a one-line subtitle that states its main finding, and the subtitle is recalculated whenever a filter changes.'),
  heading('Dashboard Components'),
  body('Table 1 lists the seven components. Chart types were chosen so that the most important comparisons rely on position along a common scale or on length, which readers judge more accurately than angle, area, or color (Cleveland & McGill, 1984). For that reason the dashboard has no pie charts, and color is used only where it carries meaning: one blue for magnitude, blue against red for gain against loss, and a fixed color for each customer segment that does not change under filtering. The charts recover the patterns built into the data. The fourth quarter brings in 37.0% of revenue, and 2025 revenue is 11.7% above 2024. Tables and Bookcases lose $162K and $63K. Margin falls from 23.4% with no discount to 2.6% at a 20% discount and is negative beyond that.'),
  new Paragraph({ keepNext: true, spacing: { ...SINGLE, before: 80, after: 0 }, children: [run('Table 1', { bold: true })] }),
  new Paragraph({ keepNext: true, spacing: { ...SINGLE, before: 0, after: 60 }, children: [run('Dashboard Components and Design Rationale', { italics: true })] }),
  table,
  heading('Interactivity'),
  body('Three drop-down filters (region, category, and segment) and a reset button sit in one row above the charts. All views are coordinated: one filter state drives every key figure, chart, and subtitle, so a selection made in one place is reflected everywhere. Clicking a bar in the region chart applies the same filter; the unselected bars turn gray but stay visible, so the selection can be compared with the rest or changed (see Figure 2). Hovering over any mark opens a tooltip with exact, rounded values. Filtering, coordinating multiple views, and selecting items directly in a chart are core interactions for visual analysis (Heer & Shneiderman, 2012).'),
  heading('Usability Evaluation'),
  body('The dashboard was reviewed by inspection against the course design rules and by checking each screenshot; no user testing was carried out.'),
  body([['Strengths. ', { bold: true }], 'The layout answers the main questions without any interaction, and the subtitles tell a first-time reader what to look for. Encodings are accurate and consistent, and color follows the entity, so a filter never repaints a segment. Nothing depends on color alone: the two years differ by line style, bars carry value labels, heatmap cells print their counts, and each chart has a text description for screen readers.']),
  body([['Limitations. ', { bold: true }], 'The page is longer than one screen at 1,440 pixels, so the heatmap requires scrolling. Only one value can be chosen per filter, there is no date-range filter, and click-to-filter exists only on the region chart. In the stacked bars, the middle and last segments are harder to compare because they do not share a baseline. The data are simulated, so the patterns are cleaner than real sales records would be, and a real deployment would need the knowledge of audience and context that Sarikaya et al. (2019) describe as central to dashboard design.']),
  heading('Conclusion'),
  body('The dashboard turns 50,000 simulated orders into seven coordinated views that show a seasonal, growing business whose profit is eroded by deep discounts and by two loss-making furniture lines. Its design favors accurate encodings, restrained color, and simple filtering over decoration. The next steps would be multi-select and date filters, click-to-filter on every chart, and a test with real users. The appendix shows each component at full size.'),
];

// ---------- References (double spaced, 0.5 in hanging indent) ----------
const ref = (parts, url) =>
  new Paragraph({
    spacing: { ...DOUBLE, before: 0, after: 0 }, indent: { left: 720, hanging: 720 },
    children: [
      ...parts.map((p) => (typeof p === 'string' ? run(p) : run(p[0], { italics: true }))),
      new ExternalHyperlink({ link: url, children: [run(url)] }),
    ],
  });
const references = [
  new Paragraph({ pageBreakBefore: true, alignment: AlignmentType.CENTER, spacing: { ...DOUBLE, before: 0, after: 0 }, children: [run('References', { bold: true })] }),
  ref(['Bach, B., Freeman, E., Abdul-Rahman, A., Turkay, C., Khan, S., Fan, Y., & Chen, M. (2023). Dashboard design patterns. ', ['IEEE Transactions on Visualization and Computer Graphics'], ', ', ['29'], '(1), 342–352. '], 'https://doi.org/10.1109/TVCG.2022.3209448'),
  ref(['Cleveland, W. S., & McGill, R. (1984). Graphical perception: Theory, experimentation, and application to the development of graphical methods. ', ['Journal of the American Statistical Association'], ', ', ['79'], '(387), 531–554. '], 'https://doi.org/10.1080/01621459.1984.10478080'),
  ref(['Heer, J., & Shneiderman, B. (2012). Interactive dynamics for visual analysis. ', ['Communications of the ACM'], ', ', ['55'], '(4), 45–54. '], 'https://doi.org/10.1145/2133806.2133821'),
  ref(['Sarikaya, A., Correll, M., Bartram, L., Tory, M., & Fisher, D. (2019). What do we talk about when we talk about dashboards? ', ['IEEE Transactions on Visualization and Computer Graphics'], ', ', ['25'], '(1), 682–692. '], 'https://doi.org/10.1109/TVCG.2018.2864903'),
];

// ---------- Figures ----------
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}
// APA figure: bold number, italic title, image, note. Scaled to fit maxW x maxH inches.
function figure(label, title, file, note, { maxW = 6.5, maxH = 7.4, breakBefore = false, alt } = {}) {
  const { w, h, data } = pngSize(path.join(ROOT, 'screenshots', file));
  const scale = Math.min((maxW * 96) / w, (maxH * 96) / h);
  return [
    new Paragraph({ pageBreakBefore: breakBefore, keepNext: true, spacing: { ...SINGLE, before: 200, after: 0 }, children: [run(label, { bold: true })] }),
    new Paragraph({ keepNext: true, spacing: { ...SINGLE, before: 0, after: 100 }, children: [run(title, { italics: true })] }),
    new Paragraph({
      keepNext: true, spacing: { ...SINGLE, before: 0, after: 80 },
      children: [new ImageRun({ type: 'png', data, transformation: { width: Math.round(w * scale), height: Math.round(h * scale) }, altText: { title: label, description: alt || title, name: label } })],
    }),
    new Paragraph({ spacing: { ...SINGLE, before: 0, after: 0 }, children: [run('Note. ', { italics: true }), run(note)] }),
  ];
}
const figures = [
  ...figure('Figure 1', 'Full Dashboard With No Filters Applied', 'dashboard_full.png',
    'Screenshot of the dashboard at a width of 1,440 pixels. Simulated dataset, 50,000 orders, 2024 to 2025.', { breakBefore: true }),
  ...figure('Figure 2', 'Dashboard Filtered to the West Region by Clicking a Bar', 'dashboard_filtered_west.png',
    'The West bar was clicked in the region chart. The other region bars turn gray, and every key figure, chart, and subtitle updates to the 16,048 West orders.', { breakBefore: true }),
  new Paragraph({ pageBreakBefore: true, alignment: AlignmentType.CENTER, spacing: { ...DOUBLE, before: 0, after: 0 }, children: [run('Appendix', { bold: true })] }),
  centered('Individual Dashboard Components', { bold: true }),
  ...figure('Figure A1', 'Key Figures Row', 'fig1_kpis.png', 'Revenue, profit, orders with average order value, profit margin, and year-over-year growth.'),
  ...figure('Figure A2', 'Monthly Revenue, 2025 Versus 2024', 'fig2_trend.png', 'The solid blue line is 2025 and the dashed gray line is 2024.'),
  ...figure('Figure A3', 'Revenue by Region', 'fig3_region.png', 'Clicking a bar filters the whole dashboard to that region.', { maxW: 4.6 }),
  ...figure('Figure A4', 'Category Revenue by Customer Segment', 'fig4_category_segment.png', 'Segment colors are fixed and do not change when filters are applied.', { maxW: 4.6, breakBefore: true }),
  ...figure('Figure A5', 'Profit by Sub-Category', 'fig5_subcategory_profit.png', 'Blue bars show profit and red bars show loss, measured from a zero baseline.', { maxW: 4.6 }),
  ...figure('Figure A6', 'Profit Margin by Discount Level', 'fig6_discount_margin.png', 'Margin is negative at discounts of 30% and 50%.', { maxW: 4.6, breakBefore: true }),
  ...figure('Figure A7', 'Order Volume by Weekday and Month', 'fig7_heatmap.png', 'Darker blue means more orders. Counts cover both years.'),
  ...figure('Figure A8', 'Tooltip Shown on Hover', 'fig8_tooltip_hover.png', 'Hovering over October shows the exact revenue for each year and the change between them.'),
];

const doc = new Document({
  creator: 'Student', title: 'Designing an Interactive Retail Sales Dashboard: Project Report',
  styles: { default: { document: { run: { font: FONT, size: 24 } } } },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440, header: 720, footer: 720 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 24 })] })] }) },
    children: [...titlePage, ...bodyContent, ...references, ...figures],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(ROOT, 'report', 'Dashboard_Report.docx');
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, buf);
  console.log('wrote', out, Math.round(buf.length / 1024) + ' KB');
});
