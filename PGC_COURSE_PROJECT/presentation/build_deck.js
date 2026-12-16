// Build: PGC Project 23 progress deck (7 slides, ~10 min). All numbers from project result files (see notes).
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require("C:/Users/Asus/.claude/skills/synced/920c95f9-1dac-49d7-ad78-9795476d3e59_32e28b00-15e9-4766-9086-9d386fb0ad43/pptx/scripts/apply_theme.js");

const OUT = process.argv[2] || "deck.pptx";

const THEME = {
  name: "GPU Scheduler",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1E293B", lt1: "FFFFFF", dk2: "0F2A3D", lt2: "EAF2F4",
    accent1: "0E9F8E", accent2: "E8962E", accent3: "64748B",
    accent4: "94A3B8", accent5: "7DD3C8", accent6: "B45309",
    hlink: "0E7490", folHlink: "6B21A8",
  },
};
const H = THEME.colors; // hex, only for hex-only options (chart colors, grid lines, shadows, icons)

async function icon(Comp, hex, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
  pres.title = "GPU Cluster Scheduling Simulator - progress review";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ---------- layouts ----------
  pres.defineSlideMaster({
    title: "TITLE_DARK",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.4, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.55, w: 11.7, h: 0.7, fontSize: 22, color: C.accent5, margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: C.background1 },
    margin: [0.4, 0.6, 0.6, 0.6],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 34, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
      { text: { text: "Project 23 · GPU Cluster Scheduling Simulator", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent3, margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
  });
  pres.defineSlideMaster({
    title: "CLOSING_DARK",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 34, bold: true, color: C.background1, valign: "middle", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
  });

  const src = (slide, text) => slide.addText(text, { x: 0.6, y: 6.62, w: 12.1, h: 0.3, fontSize: 10, italic: true, color: C.accent3, margin: 0, isTextBox: true, objectName: "Source" });
  const circleIcon = async (slide, Comp, x, y, d, fill, name) => {
    slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" }, objectName: name + " circle" });
    slide.addImage({ data: await icon(Comp, "FFFFFF"), x: x + d * 0.25, y: y + d * 0.25, w: d * 0.5, h: d * 0.5, objectName: name + " icon", altText: name });
  };
  const card = (slide, x, y, w, h, fill, name) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { type: "none" },
    shadow: { type: "outer", color: "94A3B8", opacity: 0.25, blur: 6, offset: 2, angle: 90 }, objectName: name,
  });
  const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

  // ---------- 1. Title ----------
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
  s.addText("GPU Cluster Scheduling Simulator", { placeholder: "title" });
  s.addText("Project 23 · Progress review", { placeholder: "body" });
  s.addText([
    { text: "[Team member names and USNs]", options: { breakLine: true } },
    { text: "Guide: [Guide name]", options: { breakLine: true } },
    { text: "[Department] · [Date]" },
  ], { x: 0.8, y: 4.75, w: 8, h: 1.3, fontSize: 18, color: C.background1, margin: 0, paraSpaceAfter: 4, isTextBox: true, objectName: "Presenters" });
  s.addNotes("Introduce the team and the project: a simulator that tests how GPU clusters should order and place training jobs. Fill in names, USNs, guide, department and date before presenting.");

  // ---------- 2. Problem ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("The problem: who gets the GPUs next?", { placeholder: "title" });
  const probs = [
    [fa.FaServer, "Shared cluster", "Many users submit deep-learning training jobs to one shared pool of GPUs."],
    [fa.FaLayerGroup, "Gang jobs", "A job may need several GPUs at once. It can start only when all of them are free."],
    [fa.FaHourglassHalf, "Order matters", "A poor order leaves jobs waiting for hours while some GPUs sit idle."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * (3.83 + 0.3), y = 1.55;
    card(s, x, y, 3.83, 3.0, C.background1, "Problem card " + (i + 1));
    await circleIcon(s, probs[i][0], x + 0.35, y + 0.35, 0.8, C.accent1, probs[i][1]);
    s.addText(probs[i][1], { x: x + 0.35, y: y + 1.3, w: 3.2, h: 0.45, fontSize: 20, bold: true, color: C.text2, fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: "Card title " + (i + 1) });
    s.addText(probs[i][2], { x: x + 0.35, y: y + 1.8, w: 3.2, h: 1.0, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Card text " + (i + 1) });
  }
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 4.9, w: 12.1, h: 1.5, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" }, objectName: "Goal box" });
  s.addText([
    { text: "Our goal", options: { bold: true, color: C.accent1, fontSize: 18, breakLine: true } },
    { text: "Testing scheduling rules on a real cluster is slow and costly. So we built a simulator, checked it against real GPUs, and then used it to compare scheduling rules on a real production trace.", options: { fontSize: 16, color: C.text1 } },
  ], { x: 0.95, y: 5.0, w: 11.4, h: 1.3, margin: 0, valign: "middle", isTextBox: true, objectName: "Goal text" });
  s.addNotes("Set the context in plain words. A GPU cluster is shared by many users. Training jobs often need several GPUs at the same moment (gang scheduling). The scheduler decides the order; a bad order means long waits and idle GPUs. Trying ideas on a real cluster is expensive, so the project builds a simulator first, checks it against real hardware, then uses it on real cluster data. (About 1.5 min.)");

  // ---------- 3. Approach ----------
  pres.addSection({ title: "Approach" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Approach" });
  s.addText("Our approach: from papers to a real trace", { placeholder: "title" });
  const steps = [
    [fa.FaBook, "1  Literature survey", "20 papers, found through OpenAlex and arXiv"],
    [fa.FaCode, "2  Simulator", "Rules written before code; 83 tests + 69 blind tests pass"],
    [fa.FaMicrochip, "3  Lab check", "Real runs on 1 and 2 GPUs, compared with the simulator"],
    [fa.FaDatabase, "4  Helios trace", "Real production cluster data (SenseTime Helios)"],
  ];
  const sw = 2.75, sg = 0.367;
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * (sw + sg), y = 1.5;
    card(s, x, y, sw, 2.35, C.background2, "Step " + (i + 1));
    await circleIcon(s, steps[i][0], x + 0.25, y + 0.25, 0.65, C.accent1, steps[i][1]);
    s.addText(steps[i][1], { x: x + 0.25, y: y + 1.0, w: sw - 0.45, h: 0.4, fontSize: 17, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Step title " + (i + 1) });
    s.addText(steps[i][2], { x: x + 0.25, y: y + 1.42, w: sw - 0.45, h: 0.8, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Step text " + (i + 1) });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + sw + 0.07, y: y + 1.0, w: 0.23, h: 0.35, fill: { color: C.accent3 }, line: { type: "none" }, objectName: "Arrow " + (i + 1) });
  }
  card(s, 0.6, 4.2, 6.6, 2.25, C.background1, "PBF box");
  s.addText([
    { text: "Our policy: PBF (prediction-driven backfill)", options: { bold: true, fontSize: 18, color: C.accent1, breakLine: true } },
    { text: "Predict each job's runtime from past jobs", options: { bullet: true, breakLine: true } },
    { text: "Run the job with the least predicted GPU-time first", options: { bullet: true, breakLine: true } },
    { text: "Let small jobs fill free gaps without delaying the job at the front", options: { bullet: true } },
  ], { x: 0.9, y: 4.35, w: 6.1, h: 2.0, fontSize: 15, color: C.text1, margin: 0, paraSpaceAfter: 4, valign: "top", isTextBox: true, objectName: "PBF text" });
  card(s, 7.5, 4.2, 5.2, 2.25, C.background1, "Baselines box");
  s.addText([
    { text: "Compared against", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
    { text: "FIFO: strict arrival order", options: { bullet: true, breakLine: true } },
    { text: "SJF: shortest job first", options: { bullet: true, breakLine: true } },
    { text: "EASY backfill: FIFO plus safe gap filling", options: { bullet: true, breakLine: true } },
    { text: "Kueue BestEffortFIFO (industry, added later)", options: { bullet: true } },
  ], { x: 7.8, y: 4.35, w: 4.8, h: 2.0, fontSize: 15, color: C.text1, margin: 0, paraSpaceAfter: 4, valign: "top", isTextBox: true, objectName: "Baselines text" });
  s.addNotes("Four steps. 1) Survey: 20 papers on GPU cluster scheduling. 2) The simulator was built test-first: every rule was written down before the code; 83 tests pass, plus 69 blind tests written by an independent reviewer who never saw the code. 3) We ran real jobs on lab GPUs to check that the simulator matches reality. 4) We then ran the simulator on Helios, a public trace from a real production GPU cluster. Our own policy, PBF, predicts runtimes and runs the smallest jobs first while filling gaps. Baselines are the standard textbook policies, and later the default rule of Kueue, a Kubernetes job-queueing tool. (About 1.5 min.)");

  // ---------- 4. Lab ----------
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Lab runs: the simulator matches real GPUs", { placeholder: "title" });
  const stats = [
    ["Single GPU · RTX 5060 Ti", "13.5 %", "mean error in average job completion time (12 runs)"],
    ["Dual GPU · 2 × RTX 4500 Ada", "6.4 %", "mean error in average job completion time (12 runs); policy ranking agrees in 18 of 18 pairs"],
  ];
  for (let i = 0; i < 2; i++) {
    const y = 1.5 + i * 2.55;
    card(s, 0.6, y, 4.6, 2.25, C.background2, "Stat card " + (i + 1));
    s.addText(stats[i][0], { x: 0.9, y: y + 0.2, w: 4.1, h: 0.35, fontSize: 15, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Stat label " + (i + 1) });
    s.addText(stats[i][1], { x: 0.9, y: y + 0.55, w: 4.1, h: 0.85, fontSize: 48, bold: true, color: C.accent1, fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: "Stat value " + (i + 1) });
    s.addText(stats[i][2], { x: 0.9, y: y + 1.42, w: 4.1, h: 0.75, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Stat note " + (i + 1) });
  }
  s.addChart(pres.charts.BAR, [
    { name: "Real lab run", labels: ["FIFO", "Backfill", "PBF", "SJF"], values: [37.40, 33.40, 26.18, 25.48] },
    { name: "Simulator", labels: ["FIFO", "Backfill", "PBF", "SJF"], values: [36.81, 32.22, 25.03, 25.65] },
  ], {
    x: 5.6, y: 1.5, w: 7.1, h: 4.8, barDir: "col", barGapWidthPct: 60,
    chartColors: [H.accent1, H.accent4],
    showTitle: true, title: "Dual-GPU lab: average job completion time (s), mean of 3 seeds", titleFontSize: 14, titleColor: H.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: H.dk1, dataLabelFormatCode: "0.0",
    showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: H.dk1,
    catAxisLabelColor: H.dk1, catAxisLabelFontSize: 13, valAxisLabelColor: H.accent3, valAxisLabelFontSize: 11,
    valAxisMinVal: 0, valGridLine: { color: "E2E8F0", size: 0.75 }, catGridLine: { style: "none" },
    ...chartText, objectName: "Lab chart", altText: "Real vs simulated average JCT on the dual-GPU lab",
  });
  src(s, "Sources: simulator/validation_E4.csv, simulator/validation_dual.csv, lab_dual/results_dual/OBSERVATIONS.md");
  s.addNotes("Before trusting the simulator on big data, we checked it against real hardware. Single GPU (RTX 5060 Ti): the simulator's average completion time was off by 13.5 % on average over 12 runs; total run time by 3.9 %. Dual GPU (two RTX 4500 Ada, 4 policies x 3 seeds, 39 minutes, no failed job): 6.4 % error in average completion time, 2.4 % in total time, and the simulator ranked the policies the same way as reality in 18 of 18 pairs. In the lab, PBF (26.2 s) was about as good as SJF (25.5 s) and 30 % better than FIFO (37.4 s). (About 1.5 min.)");

  // ---------- 5. Helios first test ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Helios trace: prediction quality decides PBF's result", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "Average JCT (s)", labels: ["FIFO", "PBF, simple predictor", "PBF, improved predictor (GBDT)", "PBF with exact runtimes (not achievable)"], values: [73652, 36724, 21983, 14369] },
  ], {
    x: 0.6, y: 1.5, w: 7.6, h: 4.9, barDir: "bar", barGapWidthPct: 45, catAxisOrientation: "maxMin",
    chartColors: [H.accent3, H.accent2, H.accent1, H.accent5],
    showTitle: true, title: "Average job completion time (s), Venus cluster, Sep 2020", titleFontSize: 14, titleColor: H.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelColor: H.dk1, dataLabelFormatCode: "#,##0",
    showLegend: false, catAxisLabelColor: H.dk1, catAxisLabelFontSize: 12, valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 85000,
    valGridLine: { style: "none" }, catGridLine: { style: "none" },
    ...chartText, objectName: "Helios chart", altText: "Average JCT of FIFO and three PBF variants on Helios Venus, September 2020",
  });
  card(s, 8.6, 1.5, 4.1, 4.9, C.background2, "Helios notes");
  s.addText([
    { text: "Data", options: { bold: true, color: C.text2, fontSize: 16, breakLine: true } },
    { text: "Helios (SenseTime), Venus cluster, September 2020: 25,416 jobs", options: { breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "What we found", options: { bold: true, color: C.text2, fontSize: 16, breakLine: true } },
    { text: "A better predictor cut PBF's time by 40 %", options: { bullet: true, breakLine: true } },
    { text: "With exact runtimes the same rule would reach 14,369 s", options: { bullet: true, breakLine: true } },
    { text: "So prediction error, not the rule, is the main loss", options: { bullet: true } },
  ], { x: 8.9, y: 1.7, w: 3.6, h: 4.5, fontSize: 15, color: C.text1, margin: 0, paraSpaceAfter: 6, valign: "top", isTextBox: true, objectName: "Helios text" });
  src(s, "Sources: simulator/RESULTS_v3.md (E10, E12), results_e10.csv, e12_results_sep.csv. Improved predictor tuned on August only.");
  s.addNotes("Next we ran the simulator on Helios, a public trace of a real production GPU cluster: Venus cluster, September 2020, 25,416 jobs. FIFO averages 73,652 s (about 20 hours). PBF with a simple median-of-last-5 predictor gave 36,724 s. With an improved machine-learning predictor (gradient-boosted trees), tuned fairly on August only, PBF reached 21,983 s (about 6 hours), 40 % better. If runtimes were known exactly, the same rule would reach 14,369 s, but no real scheduler knows exact runtimes, so this is only an upper bound. Message: the rule is good; the prediction error is what costs time. (About 1.5 min.)");

  // ---------- 6. Latest: Kueue BestEffortFIFO ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Latest test: industry rule vs our PBF, 4 months", { placeholder: "title" });
  s.addText([
    { text: "Kueue BestEffortFIFO ", options: { bold: true, color: C.accent1 } },
    { text: "(default rule of Kueue, a Kubernetes job-queueing tool): jobs wait in arrival order, but a later job that fits starts at once. No runtime prediction. Each month below was tuned on the previous month only." },
  ], { x: 0.6, y: 1.35, w: 12.1, h: 0.75, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Kueue explanation" });
  s.addChart(pres.charts.BAR, [
    { name: "Kueue BestEffortFIFO", labels: ["Jun 2020", "Jul 2020", "Aug 2020", "Sep 2020"], values: [14003, 12534, 18520, 21383] },
    { name: "PBF (ours)", labels: ["Jun 2020", "Jul 2020", "Aug 2020", "Sep 2020"], values: [14805, 12840, 22634, 21983] },
  ], {
    x: 0.6, y: 2.2, w: 8.0, h: 4.3, barDir: "col", barGapWidthPct: 55,
    chartColors: [H.accent1, H.accent2],
    showTitle: true, title: "Average job completion time (s), Venus cluster (lower is better)", titleFontSize: 14, titleColor: H.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: H.dk1, dataLabelFormatCode: "#,##0",
    showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: H.dk1,
    catAxisLabelColor: H.dk1, catAxisLabelFontSize: 13, valAxisLabelColor: H.accent3, valAxisLabelFontSize: 11, valAxisLabelFormatCode: "#,##0",
    valAxisMinVal: 0, valGridLine: { color: "E2E8F0", size: 0.75 }, catGridLine: { style: "none" },
    ...chartText, objectName: "Kueue chart", altText: "Average JCT per month: BestEffortFIFO vs PBF",
  });
  const k = [["4 / 4", "months won by BestEffortFIFO"], ["1,506 s", "average extra time per job under PBF (95 % range: 1,125 to 1,898 s)"]];
  for (let i = 0; i < 2; i++) {
    const y = 2.2 + i * 2.2;
    card(s, 8.95, y, 3.75, 1.95, C.background2, "Kueue stat " + (i + 1));
    s.addText(k[i][0], { x: 9.2, y: y + 0.15, w: 3.3, h: 0.8, fontSize: 40, bold: true, color: C.accent1, fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: "Kueue stat value " + (i + 1) });
    s.addText(k[i][1], { x: 9.2, y: y + 0.95, w: 3.3, h: 0.9, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Kueue stat note " + (i + 1) });
  }
  src(s, "Sources: simulator/e14_results.csv, simulator/e14_stats.csv (paired bootstrap, 2,000 resamples); decision rule fixed before the run in REQUIREMENTS.md v7.");
  s.addNotes("To check our idea against industry practice, we added the default rule of Kueue, the Kubernetes job-queueing system. It keeps arrival order, but if a later job fits on free GPUs it starts immediately; it needs no prediction. We tested four months, each tuned only on the month before, with a decision rule written down before running. BestEffortFIFO won all four months. Pooled over all jobs, PBF was 1,506 s slower per job, and the 95 % confidence range (1,125 to 1,898 s) does not include zero, so the difference is real. We also tried PBF's ordering with the same no-blocking rule; it also lost. Honest conclusion: on this trace, runtime prediction did not beat the simpler industry rule. (About 2 min.)");

  // ---------- 7. Conclusion ----------
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Conclusion" });
  s.addText("Conclusion and next steps", { placeholder: "title" });
  const cols = [
    [fa.FaCheckCircle, "What we have", ["A simulator checked against real GPUs (6.4 % error on 2 GPUs)", "A test-first process: 83 tests + 69 blind tests", "A clear finding: on Helios, prediction did not beat Kueue's simple rule"]],
    [fa.FaExclamationTriangle, "Limits", ["Only one cluster tested (Venus)", "Kueue modelled as its job order only (no quotas, no preemption)", "Under BestEffortFIFO some large jobs wait very long"]],
    [fa.FaArrowRight, "Next steps", ["Repeat on the Uranus and Saturn clusters", "Add a guard so large jobs are not starved", "Final report"]],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * (3.83 + 0.3), y = 1.6;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.83, h: 4.7, rectRadius: 0.12, fill: { color: C.background1, transparency: 92 }, line: { color: C.accent5, width: 1, transparency: 60 }, objectName: "Closing card " + (i + 1) });
    await circleIcon(s, cols[i][0], x + 0.35, y + 0.35, 0.75, i === 1 ? C.accent2 : C.accent1, cols[i][1]);
    s.addText(cols[i][1], { x: x + 0.35, y: y + 1.25, w: 3.2, h: 0.45, fontSize: 20, bold: true, color: C.background1, fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: "Closing title " + (i + 1) });
    s.addText(cols[i][2].map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < cols[i][2].length - 1 } })),
      { x: x + 0.35, y: y + 1.8, w: 3.2, h: 2.7, fontSize: 15, color: C.background1, margin: 0, paraSpaceAfter: 8, valign: "top", isTextBox: true, objectName: "Closing text " + (i + 1) });
  }
  s.addNotes("Summary. We have a simulator that matches real GPUs closely, built and checked with a strict test process, and an honest, statistically checked finding: on the Helios Venus cluster, Kueue's simple BestEffortFIFO beat our prediction-based PBF. Limits: one cluster only; our Kueue model keeps only its ordering rule, not quotas or preemption; and BestEffortFIFO can make some large jobs wait very long (longest wait 1,708,268 s). Next: repeat on two more Helios clusters, add a starvation guard, and write the final report. Then invite questions. (About 1.5 min.)");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch(e => { console.error(e); process.exit(1); });
