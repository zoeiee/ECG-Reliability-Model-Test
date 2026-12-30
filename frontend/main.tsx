import React, { useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  LayoutDashboard,
  ChartNoAxesCombined,
  SlidersHorizontal,
  BookOpen,
  ScanLine,
  Search,
  ChartSpline,
  Download,
  ChevronLeft,
  ChevronRight,
  FlaskConical,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from "recharts";
import "@fontsource/ibm-plex-sans/latin-400.css";
import "@fontsource/ibm-plex-sans/latin-500.css";
import "@fontsource/ibm-plex-sans/latin-600.css";
import "./style.css";

const pages = [
  "Research Overview",
  "ECG Workspace",
  "Classification & Uncertainty",
  "Model Evaluation",
  "Reliability Simulator",
  "Failure Analysis",
  "Model Governance",
];
const icons = [
  LayoutDashboard,
  Activity,
  ScanLine,
  ChartNoAxesCombined,
  SlidersHorizontal,
  Search,
  BookOpen,
];
const labels = ["NORM", "MI", "STTC", "CD", "HYP"];
const names = [
  "Normal ECG",
  "Myocardial infarction",
  "ST/T change",
  "Conduction disturbance",
  "Hypertrophy",
];
const f = (x: any, k = 3) => (x == null ? "—" : Number(x).toFixed(k));
const pct = (x: any) => (x == null ? "—" : f(100 * x, 2) + "%");
const num = (n: number) => n.toLocaleString("en-US");
const pretty = (s: string) => s.replaceAll("_", " ");
const text = (s: string[]) => s.map(pretty).join(", ") || "None";
function useData(url: string) {
  const [state, set] = useState<any>({});
  useEffect(() => {
    if (!url) return;
    const ctrl = new AbortController();
    fetch("/api/" + url, { signal: ctrl.signal })
      .then(async (res) => {
        if (!res.ok) throw Error((await res.json()).detail || res.statusText);
        return res.json();
      })
      .then((data) => set({ url, data }))
      .catch((e) => {
        if (!ctrl.signal.aborted) set({ url, error: String(e) });
      });
    return () => ctrl.abort();
  }, [url]);
  return state.url == url ? state : {};
}
function Wait({ error }: any) {
  return (
    <div role="status" className="panel">
      {error ? (
        <>
          <p>{error}</p>
          <button onClick={() => location.reload()}>Reload study</button>
        </>
      ) : (
        "Loading study data…"
      )}
    </div>
  );
}
function Select({ title, options, value, change }: any) {
  return (
    <label>
      {title}
      <select
        aria-label={title}
        value={value}
        onChange={(e) => change(e.target.value)}
      >
        {options.map((o: string) => (
          <option key={o} value={o}>
            {pretty(o)}
          </option>
        ))}
      </select>
    </label>
  );
}
function Table({ head, rows }: any) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {head.map((h: string) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r: any, i: number) => (
            <tr key={i}>
              {r.map((v: any, j: number) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {!rows.length && <p>No matching records.</p>}
    </div>
  );
}
function Stats({ items }: any) {
  return (
    <section className="stats">
      {items.map(([a, b, c]: string[]) => (
        <div key={a}>
          <span>{a}</span>
          <strong>{b}</strong>
          <small>{c}</small>
        </div>
      ))}
    </section>
  );
}
function Export({ kind, model }: any) {
  return (
    <a
      className="export"
      download={kind + ".json"}
      href={"/api/export/" + kind + "?model=" + model}
    >
      <Download size={15} />
      {kind}
    </a>
  );
}
function Overview({ s, go }: any) {
  return (
    <>
      <Stats
        items={[
          ["Source ECGs", num(s.records), "PTB-XL · v1.0.3"],
          ["Unique patients", num(s.patients), "Across all folds"],
          ["Eligible ECGs", num(s.eligible), "With mapped statements"],
          ["Held-out ECGs", num(s.test), "Fold 10 · patient-disjoint"],
        ]}
      />
      <div className="cols">
        <section>
          <h2>Test discrimination</h2>
          <p>Macro AUROC across five superclasses</p>
          {Object.keys(s.models)
            .reverse()
            .map((k) => (
              <div className="bar" key={k}>
                <b>{k}</b>
                <div>
                  <i style={{ width: pct(s.models[k].metrics.auc) }} />
                </div>
                <strong>{f(s.models[k].metrics.auc, 4)}</strong>
              </div>
            ))}
          <button className="link" onClick={() => go(3)}>
            Compare models →
          </button>
        </section>
        <section>
          <h2>Reference annotations</h2>
          <p>All eligible recordings · classes overlap</p>
          {labels.map((k, i) => (
            <div className="bar alt" key={k}>
              <b title={names[i]}>{k}</b>
              <div>
                <i style={{ width: pct(s.counts[i] / s.eligible) }} />
              </div>
              <strong>{num(s.counts[i])}</strong>
            </div>
          ))}
          <button className="link" onClick={() => go(1)}>
            Explore waveforms →
          </button>
        </section>
      </div>
      <section>
        <h2>Patient-independent design</h2>
        <div className="split">
          {["train", "calibrate", "tune", "test"].map((k, i) => (
            <div key={k}>
              <small>
                {["Folds 1–8", "Fold 9 · A", "Fold 9 · B", "Fold 10"][i]}
              </small>
              <h3>
                {pretty(k)} · {num(s.splits[k])}
              </h3>
            </div>
          ))}
        </div>
        <p>
          Historical PTB-XL recordings from 1989–1996. {s.records - s.eligible}{" "}
          records lacked a mapped diagnostic class. Statements are dataset
          annotations and may be incomplete. This study has no clinical
          validation.
        </p>
      </section>
    </>
  );
}
function Workspace({ r, s, go }: any) {
  const peak = Math.max(...r.original.flat().map(Math.abs));
  const ranges = [0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 8, 12, 16, 24, 36, 64];
  const initial = 2 / (ranges.find((x) => x > peak * 1.04) ?? 64);
  const [lead, L] = useState("All leads"),
    [mode, M] = useState("Original"),
    [win, W] = useState(5),
    [start, S] = useState(0),
    [scale, A] = useState(initial);
  const [hover, H] = useState<number | null>(null);
  const show = s.leads
    .map((l: string, i: number) => i)
    .filter((i: number) => lead === "All leads" || lead === s.leads[i]);
  const one = show.length === 1;
  const width = one ? 1000 : 500,
    height = one ? 260 : 87;
  const path = (a: number[]) =>
    a
      .slice(start, start + win * 100)
      .map(
        (v, i) =>
          (i ? "L" : "M") +
          f((i * width) / (win * 100), 2) +
          " " +
          f(height / 2 - (v * scale * height) / 4, 2),
      )
      .join("");
  const clipped = show.some((i: number) =>
    (mode === "Overlay"
      ? [r.original, r.processed]
      : [mode === "Original" ? r.original : r.processed]
    ).some((a) =>
      a[i]
        .slice(start, start + win * 100)
        .some((v: number) => Math.abs(v) > 2 / scale),
    ),
  );
  return (
    <>
      <section className="scope">
        <div className="row">
          <div className="tabs">
            {["Original", "Filtered", "Overlay"].map((k) => (
              <button key={k} aria-pressed={mode === k} onClick={() => M(k)}>
                {k}
              </button>
            ))}
          </div>
          <Select
            title="Lead"
            value={lead}
            change={L}
            options={["All leads", ...s.leads]}
          />
          <Select
            title="Window"
            value={win + " s"}
            change={(v: string) => {
              W(parseInt(v));
              S(0);
            }}
            options={["2 s", "5 s", "10 s"]}
          />
          <Select
            title="Range"
            value={"±" + 2 / scale + " mV"}
            change={(v: string) => A(2 / parseFloat(v.slice(1)))}
            options={ranges.map((x) => "±" + x + " mV")}
          />
        </div>
        <div className="legend">
          <span>
            {mode !== "Filtered" && <b>━ Original</b>}{" "}
            {mode !== "Original" && <em>━ Filtered · 0.5–40 Hz</em>}
          </span>
          <span>
            {hover == null
              ? "Move over a trace to read voltage"
              : f((start + hover) / 100, 2) + " s · mV"}
          </span>
        </div>
        <div
          className={"traces " + (one ? "single" : "")}
          onMouseLeave={() => H(null)}
        >
          {show.map((i: number) => (
            <div key={i} className="trace">
              <div>
                <b>{s.leads[i]}</b>
                {hover !== null && (
                  <small>
                    {f(
                      (mode === "Filtered" ? r.processed : r.original)[i][
                        start + hover
                      ],
                      2,
                    )}
                  </small>
                )}
              </div>
              <svg
                role="img"
                aria-label={s.leads[i] + " waveform in mV"}
                viewBox={"0 0 " + width + " " + height}
                preserveAspectRatio="none"
                onMouseMove={(e) => {
                  let b = e.currentTarget.getBoundingClientRect();
                  H(
                    Math.min(
                      win * 100 - 1,
                      Math.max(
                        0,
                        Math.floor(
                          ((e.clientX - b.left) * win * 100) / b.width,
                        ),
                      ),
                    ),
                  );
                }}
              >
                {Array.from({ length: win * 5 }, (_, j) => (
                  <line
                    key={j}
                    x1={(width * j) / (win * 5)}
                    x2={(width * j) / (win * 5)}
                    y2={height}
                    stroke={j % 5 ? "#edf2f4" : "#d8e1e6"}
                  />
                ))}
                {[1, 2, 3].map((v) => (
                  <line
                    key={v}
                    x2={width}
                    y1={(height * v) / 4}
                    y2={(height * v) / 4}
                    stroke={v === 2 ? "#cbd9e1" : "#e9eef1"}
                  />
                ))}
                {mode !== "Filtered" && (
                  <path d={path(r.original[i])} stroke="#226284" />
                )}
                {mode !== "Original" && (
                  <path d={path(r.processed[i])} stroke="#b36719" />
                )}
                {hover !== null && (
                  <line
                    x1={(width * hover) / (win * 100)}
                    x2={(width * hover) / (win * 100)}
                    y2={height}
                    stroke="#9f6721"
                  />
                )}
              </svg>
            </div>
          ))}
        </div>
        <div className={"axes " + (one ? "single" : "")}>
          {Array.from({ length: one ? 1 : 2 }, (_, i) => (
            <div key={i}>
              {Array.from({ length: win + 1 }, (_, k) => (
                <span key={k}>{+(start / 100 + k).toFixed(2)}s</span>
              ))}
            </div>
          ))}
        </div>
        <div className="row pan">
          <span>
            Pan · {f(start / 100, 2)}–{f(start / 100 + win, 2)} s
          </span>
          <input
            type="range"
            aria-label="Pan"
            value={start}
            onChange={(e) => S(+e.target.value)}
            min={0}
            max={1000 - win * 100}
            disabled={win === 10}
          />
          <button
            onClick={() => {
              L("All leads");
              S(0);
              W(5);
              A(initial);
              M("Original");
            }}
          >
            Reset
          </button>
        </div>
        {clipped && (
          <p className="amber">
            Some peaks exceed the display range. Increase the mV range.
          </p>
        )}
        <small>
          Shared voltage scale · horizontal grid interval{" "}
          {+(1 / scale).toFixed(3)} mV · vertical grid interval 0.2 s. Overlay
          cursor reads the original trace. Filtering can change shape near the
          edges.
        </small>
      </section>
      <section>
        <div className="row">
          <b>Reference · {text(r.reference)}</b>
          <span>Artifacts · {text(r.flags)} documented</span>
          <button className="link" onClick={() => go(2)}>
            View uncertainty →
          </button>
        </div>
      </section>
    </>
  );
}
function Plot({ data, lines, x, y, mark, unit = true, diagonal = false }: any) {
  const colors = ["#107a7d", "#985e12", "#456393"];
  return (
    <div className="plot">
      <b>{y}</b>
      <ResponsiveContainer width="100%" height={235}>
        <LineChart
          data={data}
          margin={{ top: 10, right: 16, bottom: 4, left: -6 }}
        >
          <CartesianGrid stroke="#e3ebef" vertical={false} />
          <XAxis
            type="number"
            domain={[0, 1]}
            dataKey="x"
            tickFormatter={(v: number) => pct(v).replace(".00", "")}
            tickCount={6}
          />
          <YAxis
            domain={unit ? [0, 1] : [0, "auto"]}
            tickFormatter={(v: number) => Math.round(v * 100) + "%"}
          />
          <Tooltip
            formatter={(v: any) => pct(v)}
            labelFormatter={(v) => x + " " + pct(v)}
          />
          {mark && (
            <ReferenceLine x={mark} stroke="#536579" strokeDasharray="4 3" />
          )}
          {diagonal && (
            <ReferenceLine
              segment={[
                { x: 0, y: 0 },
                { x: 1, y: 1 },
              ]}
              stroke="#99a8b4"
              strokeDasharray="5 3"
            />
          )}
          {Object.entries(lines).map(([k, l], i) => (
            <Line
              key={k}
              type="linear"
              dataKey={k}
              name={String(l)}
              stroke={colors[i]}
              strokeWidth={2}
              dot={data.length < 25}
              isAnimationActive={false}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
      <div className="axis">{x}</div>
      <div className="keys">
        {Object.values(lines).map((l: any, i) => (
          <span style={{ color: colors[i] }} key={i}>
            ━ {l}
          </span>
        ))}
      </div>
    </div>
  );
}
function Classify({ r, s, model, e, label, setLabel }: any) {
  const t = e.thresholds.f1,
    a = r.attribution;
  return (
    <>
      <section>
        <div className="row">
          <h2 className={r.status === "Prediction available" ? "" : "amber"}>
            {r.status}
          </h2>
          <Export model={model} kind="predictions" />
        </div>
        <p>
          Research review only · Combined entropy and waveform quality rule.
          Reference annotations are shown separately.
        </p>
        <div className="split">
          <div>
            <small>Reference annotations</small>
            <h3>{text(r.reference)}</h3>
          </div>
          <div>
            <small>Documented artifacts</small>
            <h3>{text(r.flags)}</h3>
          </div>
          <div>
            <small>Waveform quality concern</small>
            <h3>{f(r.quality)}</h3>
          </div>
          <div>
            <small>Lead II candidates</small>
            <h3>{r.reliable ? r.peaks.length : "Unreliable"}</h3>
          </div>
        </div>
      </section>
      <section>
        <h2>Independent label estimates</h2>
        <p>
          Platt calibration on fold 9A · threshold from fold 9B · uncertainty in
          bits
        </p>
        <Table
          head={[
            "Class",
            "Raw score",
            "Calibrated",
            "Threshold",
            "Above or equal",
            "Entropy",
            "MC SD",
          ]}
          rows={labels.map((l, i) => [
            l,
            f(r.score[i]),
            <strong>{pct(r.calibrated[i])}</strong>,
            f(t[i]),
            r.calibrated[i] >= t[i] ? "Yes" : "No",
            f(r.uncertainty[i]),
            f(r.sd?.[i]),
          ])}
        />
      </section>
      {a ? (
        <section>
          <div className="row">
            <h2>Waveform sensitivity</h2>
            <Select
              title="Class"
              value={labels[label]}
              options={labels}
              change={(l: string) => setLabel(labels.indexOf(l))}
            />
          </div>
          <p>
            Each column covers 0.5 s from left to right. Darker cells indicate
            higher absolute sensitivity within each row. Hover for values.
          </p>
          {["delta", "gradient", "lead"].map((k, i) => (
            <div key={k} className="heat">
              <b>
                {["Occlusion Δ logit", "Mean |gradient|", "Lead |gradient|"][i]}
              </b>
              {a[k].map((v: number, j: number) => (
                <span
                  key={j}
                  title={String(v)}
                  style={{
                    background:
                      "rgba(26,111,130," +
                      (0.07 +
                        (0.8 * Math.abs(v)) /
                          Math.max(...a[k].map(Math.abs), 1e-10)) +
                      ")",
                  }}
                >
                  <small>{i === 2 ? s.leads[j] : j / 2}</small>
                </span>
              ))}
            </div>
          ))}
          <p>
            Occlusion replaces all leads with training means. Gradients use
            standardized inputs. These describe model behavior and cannot
            establish pathology.
          </p>
        </section>
      ) : (
        <section>
          Waveform attribution is available for CNN and Residual models.
        </section>
      )}
    </>
  );
}
function Evaluation({ s, e, label, setLabel, model }: any) {
  const [rule, R] = useState("f1"),
    [slice, B] = useState("All");
  const m = e.scores[rule],
    g = e.subgroups[slice];
  const points = (a: any) => a.map(([x, v]: number[]) => ({ x, v }));
  return (
    <>
      <section>
        <div className="row">
          <h2>Held-out performance</h2>
          <Select
            title="Decision rule"
            value={rule}
            change={R}
            options={["f1", "fixed", "youden"]}
          />
          <Export kind="metrics" model={model} />
        </div>
        <p>
          Fixed = 0.50 · f1 maximizes per-label F1 · youden maximizes
          sensitivity + specificity − 1
        </p>
        <Table
          head={[
            "Class",
            "AUROC",
            "AP",
            "F1",
            "Precision",
            "Recall",
            "Specificity",
            "Cutoff",
            "TN",
            "FP",
            "FN",
            "TP",
          ]}
          rows={m.classes.map((a: any, i: number) => [
            a.label,
            ...["auc", "ap", "f1", "precision", "recall", "specificity"].map(
              (k) => f(a[k]),
            ),
            f(e.thresholds[rule][i]),
            a.tn,
            a.fp,
            a.fn,
            a.tp,
          ])}
        />
        <p>
          Micro AUROC {f(m.micro)} · Hamming loss {pct(m.hamming)} · exact match{" "}
          {pct(m.exact)} · macro F1 {f(m.f1)}
        </p>
      </section>
      <section>
        <div className="row">
          <h2>Discrimination & calibration</h2>
          <Select
            title="Class"
            value={labels[label]}
            options={labels}
            change={(l: string) => setLabel(labels.indexOf(l))}
          />
        </div>
        <div className="cols">
          <Plot
            x="False positive rate"
            y="True positive rate"
            data={points(e.roc)}
            lines={{ v: "ROC" }}
            diagonal
          />
          <Plot
            x="Recall"
            y="Precision"
            data={points(e.pr)}
            lines={{ v: "Precision–recall" }}
          />
        </div>
        <div className="cols">
          <Plot
            data={[
              ...points(e.raw.classes[label].bins).map((a: any) => ({
                x: a.x,
                raw: a.v,
              })),
              ...points(m.classes[label].bins),
            ].sort((a, b) => a.x - b.x)}
            x="Mean probability"
            y="Observed frequency"
            lines={{ v: "Calibrated", raw: "Raw" }}
            diagonal
          />
          <div>
            <h3>{labels[label]} calibration</h3>
            <Table
              head={["Metric", "Raw", "Platt"]}
              rows={["brier", "ece", "logloss", "auc"].map((k) => [
                k,
                f(e.raw.classes[label][k]),
                f(m.classes[label][k]),
              ])}
            />
            <p>Ten equal-width bins. Missing bins have no observations.</p>
          </div>
        </div>
      </section>
      <section>
        <h2>Model comparison</h2>
        <p>
          F1-selected thresholds · median CPU milliseconds per ECG · MC includes
          16 stochastic head passes
        </p>
        <Table
          head={[
            "Model",
            "AUROC",
            "AP",
            "F1",
            "Brier",
            "ECE",
            "Forward",
            "With MC",
            "Total",
            "ECG/s",
          ]}
          rows={Object.entries(s.models).map(([k, v]: any) => [
            k,
            ...["auc", "ap", "f1", "brier", "ece"].map((i) => f(v.metrics[i])),
            f(v.bench.single),
            f(v.bench.withMC),
            f(v.bench.end),
            num(Math.round(v.bench.throughput)),
          ])}
        />
      </section>
      <section>
        <div className="row">
          <h2>Subgroup audit</h2>
          <Select
            title="Group"
            options={Object.keys(e.subgroups)}
            value={slice}
            change={B}
          />
        </div>
        <p>
          {g.n} ECGs · {g.patients} patients · Hamming {pct(g.hamming)} ·
          combined deferral {pct(g.deferral)} · retained risk {pct(g.risk)} ·
          F1-selected cutoffs
        </p>
        <Table
          head={["Class", "Prevalence", "AUROC", "AP", "F1", "Brier", "ECE"]}
          rows={g.classes.map((v: any) => [
            v.label,
            pct(v.prevalence),
            ...["auc", "ap", "f1", "brier", "ece"].map((k) => f(v[k])),
          ])}
        />
        <p>
          Small and overlapping groups can yield unstable estimates. Dashes
          indicate unavailable values.
        </p>
      </section>
    </>
  );
}
function Simulator({ model, s }: any) {
  const methods = [
    "Entropy",
    "Margin",
    "Quality",
    "Combined",
    "Random",
    ...(["Residual", "CNN"].includes(model) ? ["Dropout"] : []),
  ];
  const [method, M] = useState("Entropy"),
    [group, G] = useState("All"),
    [base, B] = useState("Random"),
    [cov, C] = useState(80);
  const m = methods.includes(method) ? method : "Entropy",
    b = methods.includes(base) ? base : "Random";
  const { data: a, error } = useData(
    "simulator?" +
      new URLSearchParams({
        model,
        method: m,
        group,
        baseline: b,
        coverage: String(cov),
      }),
  );
  const v = a?.selected;
  return (
    <>
      <section>
        <div className="row">
          <Select
            title="Review signal"
            value={m}
            options={methods}
            change={M}
          />
          <Select
            title="Signal subgroup"
            options={s.groups}
            value={group}
            change={G}
          />
          <Select title="Compare with" options={methods} value={b} change={B} />
          <label>
            Coverage · {cov}%
            <input
              type="range"
              min="1"
              max="100"
              value={cov}
              onChange={(e) => C(+e.target.value)}
              aria-label="Coverage"
            />
          </label>
          <Export kind="review" model={model} />
        </div>
      </section>
      {!a ? (
        <Wait error={error} />
      ) : (
        <>
          <Stats
            items={[
              ["Retained", num(v.kept), pct(v.coverage) + " actual coverage"],
              [
                "Deferred",
                num(v.deferred),
                pct(1 - v.coverage) + " review workload",
              ],
              ["Selective risk", pct(v.risk), "Label error · Hamming"],
              ["Random risk", pct(a.random.risk), "Same retained count"],
            ]}
          />
          <section>
            <div className="row">
              <h2>Risk–coverage curve</h2>
              <b>
                {b} at this coverage · {pct(a.baseline.risk)}
              </b>
            </div>
            <Plot
              x="Fraction retained"
              y="Label error"
              data={a.series}
              lines={{
                policy: m,
                ...(b !== m ? { comparison: b } : {}),
                ...(![m, b].includes("Random") ? { random: "Random" } : {}),
              }}
              unit={false}
              mark={v.coverage}
            />
            <small>
              Lowest review scores retained first. The reference line uses the
              nearest whole-record count. Random order uses a fixed seed.
            </small>
          </section>
          <section>
            <h2>Positive annotations and retained errors</h2>
            <Table
              head={[
                "Class",
                "Kept positives",
                "Deferred positives",
                "Kept prevalence",
                "Recall",
                "False negatives",
                "False positives",
              ]}
              rows={labels.map((l, i) => [
                l,
                v.positive[i],
                v.deferredPositive[i],
                pct(v.prevalence[i]),
                pct(v.recall[i]),
                v.fn[i],
                v.fp[i],
              ])}
            />
            <p>
              Deferral changes case mix. These exploratory scenarios do not
              establish clinical review thresholds.
            </p>
          </section>
        </>
      )}
    </>
  );
}
function Failures({ model, jump }: any) {
  const [kind, K] = useState("Confident errors"),
    [cl, L] = useState("All");
  const { data: a, error } = useData(
    "cases?" +
      new URLSearchParams({ model, kind, label: String(labels.indexOf(cl)) }),
  );
  return (
    <section className="failures">
      <div className="row">
        <Select
          title="Inspect"
          value={kind}
          change={K}
          options={[
            "Errors",
            "Confident errors",
            "High entropy",
            "Artifact documented",
            "Quality flag",
          ]}
        />
        <Select
          title="Require error in"
          value={cl}
          change={L}
          options={["All", ...labels]}
        />
      </div>
      <p>
        Confident errors assign at least 90% probability to an incorrect label
        outcome. Quality flags use the top 5% cutoff from training. Select a
        record to inspect its waveform.
      </p>
      {!a ? (
        <Wait error={error} />
      ) : (
        <>
          <h3>
            {num(a.total)} matches · showing {a.rows.length}
          </h3>
          <Table
            head={[
              "Record",
              "Reference",
              "Predicted",
              "Errors",
              "Entropy",
              "Quality",
              "Artifact tags",
            ]}
            rows={a.rows.map((v: any) => [
              <button className="link" onClick={() => jump(v.number)}>
                #{v.number} →
              </button>,
              text(v.reference),
              text(v.prediction),
              text(v.errors),
              f(v.entropy),
              f(v.quality),
              text(v.flags),
            ])}
          />
        </>
      )}
    </section>
  );
}
function Governance({ model }: any) {
  return (
    <section className="notes">
      <h2>Intended use</h2>
      <p>
        Local retrospective research on benchmark annotations. No uploads,
        patient assessment, medical advice or clinical triage. Review labels
        describe an experiment. Performance on other devices and populations is
        unknown.
      </p>
      <h2>Data & provenance</h2>
      <p>
        <a href="https://physionet.org/content/ptb-xl/1.0.3/">
          PTB-XL 1.0.3 · Wagner et al. · CC BY 4.0
        </a>{" "}
        contains historical recordings from 1989–1996. Twelve leads in mV over
        ten seconds. Waveform-only inputs use 100 Hz. Age code 300 masks older
        ages. Missing artifacts do not certify clean signals.
      </p>
      <p>{labels.map((l, i) => l + " · " + names[i]).join(" / ")}</p>
      <h2>Models & evaluation</h2>
      <p>
        Prevalence, logistic regression and forest use a common feature
        pipeline. The CNN pools temporal features and the residual network adds
        shortcut connections. Five independent sigmoid scores support
        overlapping annotations. Folds 1–8 train, patient-disjoint halves of
        fold 9 fit Platt mappings and tune decisions, fold 10 measures
        performance. See Model Evaluation for test results.
      </p>
      <h2>Review rules</h2>
      <p>
        Entropy averages uncertainty across labels. Margin measures proximity to
        any tuned cutoff. Quality averages waveform feature ranks. Combined
        averages quality and entropy. Dropout measures variation across 16
        classifier-head draws. The record flag uses a fixed development cutoff.
        Simulator coverage ranks within a chosen subgroup and may yield a
        different decision.
      </p>
      <p>
        Repeated recordings, sparse subgroups and annotation error limit
        interpretation. Estimates describe association only. Read the local
        study report for patient-bootstrap intervals.
      </p>
      <div className="row">
        {["predictions", "metrics", "review", "configuration", "intervals"].map(
          (k) => (
            <Export key={k} model={model} kind={k} />
          ),
        )}
      </div>
    </section>
  );
}
function App() {
  const [page, P] = useState(0),
    [model, U] = useState("Residual"),
    [id, I] = useState(1),
    [label, L] = useState(0);
  const study = useData("summary"),
    s = study.data;
  const rec = useData(
    [1, 2].includes(page)
      ? "record/" + id + "?model=" + model + "&label=" + label
      : "",
  );
  const ev = useData(
    [2, 3].includes(page)
      ? "evaluation?model=" + model + "&label=" + label
      : "",
  );
  function go(i: number) {
    P(i);
    window.scrollTo(0, 0);
  }
  if (!s) return <Wait error={study.error} />;
  const props = {
    s,
    model,
    go,
    label,
    setLabel: L,
    r: rec.data,
    e: ev.data,
    jump: (n: number) => {
      I(n);
      go(1);
    },
  };
  const Page = [
    Overview,
    Workspace,
    Classify,
    Evaluation,
    Simulator,
    Failures,
    Governance,
  ][page];
  const loading =
    ([1, 2].includes(page) && !rec.data) || ([2, 3].includes(page) && !ev.data);
  return (
    <div className="app">
      <aside>
        <div className="brand">
          <Activity size={32} />
          <div>
            ECG Lab<small>Reliability study</small>
          </div>
        </div>
        <nav>
          {pages.map((p, i) => {
            const Icon = icons[i];
            return (
              <React.Fragment key={p}>
                {[0, 3, 6].includes(i) && (
                  <small>
                    {i === 0 ? "Workspace" : i === 3 ? "Analysis" : "Study"}
                  </small>
                )}
                <button
                  aria-current={page === i ? "page" : undefined}
                  onClick={() => go(i)}
                >
                  <Icon size={18} />
                  {p}
                </button>
              </React.Fragment>
            );
          })}
        </nav>
        <footer>
          <FlaskConical size={18} /> Research use only
        </footer>
      </aside>
      <main>
        <header>
          <div
            className="picker"
            title="Selected benchmark ECG for Workspace and Classification"
          >
            <button
              aria-label="Previous record"
              disabled={id == 1}
              onClick={() => I(id - 1)}
            >
              <ChevronLeft size={16} />
            </button>
            <label>
              Record{" "}
              <input
                aria-label="Record"
                type="number"
                min={1}
                max={s.test}
                key={id}
                defaultValue={id}
                onKeyDown={(e) => {
                  if (e.key === "Enter") e.currentTarget.blur();
                }}
                onBlur={(e) => {
                  if (e.target.validity.valid && +e.target.value > 0)
                    I(+e.target.value);
                  else e.target.value = String(id);
                }}
              />
            </label>
            <button
              aria-label="Next record"
              disabled={id === s.test}
              onClick={() => I(id + 1)}
            >
              <ChevronRight size={16} />
            </button>
          </div>
          <span>100 Hz</span>
          <span>Test · Fold 10</span>
          <Select
            title="Model · v1"
            value={model}
            options={Object.keys(s.models)}
            change={U}
          />
        </header>
        <article>
          <div className="intro">
            <div>
              <small>PTB-XL &nbsp; / &nbsp; RETROSPECTIVE BENCHMARK</small>
              <h1>{pages[page]}</h1>
            </div>
            {page === 0 && (
              <button className="primary" onClick={() => go(4)}>
                <ChartSpline size={17} />
                Open simulator
              </button>
            )}
          </div>
          {loading ? (
            <Wait error={rec.error || ev.error} />
          ) : (
            <Page {...props} />
          )}
        </article>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
