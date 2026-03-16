import { useState, useCallback, useRef } from "react";

const BIGRAMS = [
  // Compound nouns (very high PMI)
  { w1: "washing", w2: "machine", category: "compound_noun", pmi: "very_high" },
  { w1: "solar", w2: "panel", category: "compound_noun", pmi: "very_high" },
  { w1: "vending", w2: "machine", category: "compound_noun", pmi: "very_high" },
  { w1: "ceiling", w2: "fan", category: "compound_noun", pmi: "high" },
  { w1: "conveyor", w2: "belt", category: "compound_noun", pmi: "very_high" },
  { w1: "swimming", w2: "pool", category: "compound_noun", pmi: "very_high" },
  { w1: "parking", w2: "lot", category: "compound_noun", pmi: "very_high" },
  { w1: "steering", w2: "wheel", category: "compound_noun", pmi: "very_high" },
  { w1: "frying", w2: "pan", category: "compound_noun", pmi: "very_high" },
  { w1: "cutting", w2: "board", category: "compound_noun", pmi: "high" },
  { w1: "sleeping", w2: "bag", category: "compound_noun", pmi: "very_high" },
  { w1: "rocking", w2: "chair", category: "compound_noun", pmi: "very_high" },
  { w1: "ironing", w2: "board", category: "compound_noun", pmi: "very_high" },

  // Proper nouns
  { w1: "New", w2: "York", category: "proper_noun", pmi: "very_high" },
  { w1: "Saudi", w2: "Arabia", category: "proper_noun", pmi: "very_high" },
  { w1: "Sri", w2: "Lanka", category: "proper_noun", pmi: "very_high" },
  { w1: "Puerto", w2: "Rico", category: "proper_noun", pmi: "very_high" },
  { w1: "Costa", w2: "Rica", category: "proper_noun", pmi: "very_high" },
  { w1: "Notre", w2: "Dame", category: "proper_noun", pmi: "very_high" },
  { w1: "Monte", w2: "Carlo", category: "proper_noun", pmi: "very_high" },
  { w1: "Las", w2: "Vegas", category: "proper_noun", pmi: "very_high" },
  { w1: "El", w2: "Salvador", category: "proper_noun", pmi: "high" },

  // Technical terms
  { w1: "machine", w2: "learning", category: "technical", pmi: "very_high" },
  { w1: "neural", w2: "network", category: "technical", pmi: "very_high" },
  { w1: "gradient", w2: "descent", category: "technical", pmi: "very_high" },
  { w1: "binary", w2: "search", category: "technical", pmi: "high" },
  { w1: "principal", w2: "component", category: "technical", pmi: "high" },
  { w1: "Bayesian", w2: "inference", category: "technical", pmi: "high" },
  { w1: "stochastic", w2: "gradient", category: "technical", pmi: "high" },
  { w1: "quantum", w2: "computing", category: "technical", pmi: "high" },

  // Collocations
  { w1: "crystal", w2: "clear", category: "collocation", pmi: "very_high" },
  { w1: "pitch", w2: "black", category: "collocation", pmi: "high" },
  { w1: "fast", w2: "food", category: "collocation", pmi: "high" },
  { w1: "common", w2: "sense", category: "collocation", pmi: "high" },
  { w1: "global", w2: "warming", category: "collocation", pmi: "high" },
  { w1: "social", w2: "media", category: "collocation", pmi: "high" },
  { w1: "stock", w2: "market", category: "collocation", pmi: "high" },
  { w1: "real", w2: "estate", category: "collocation", pmi: "high" },

  // Ambiguous / lower PMI (controls)
  { w1: "green", w2: "tea", category: "ambiguous", pmi: "medium" },
  { w1: "dark", w2: "chocolate", category: "ambiguous", pmi: "medium" },
  { w1: "running", w2: "shoes", category: "ambiguous", pmi: "medium" },
  { w1: "cold", w2: "weather", category: "ambiguous", pmi: "medium" },
  { w1: "high", w2: "school", category: "ambiguous", pmi: "medium" },
  { w1: "long", w2: "term", category: "ambiguous", pmi: "medium" },
  { w1: "big", w2: "deal", category: "ambiguous", pmi: "medium" },
  { w1: "open", w2: "source", category: "ambiguous", pmi: "medium" },
];

const CATEGORY_COLORS = {
  compound_noun: { bg: "#dbeafe", text: "#1e40af", label: "Compound Noun" },
  proper_noun: { bg: "#fce7f3", text: "#9d174d", label: "Proper Noun" },
  technical: { bg: "#d1fae5", text: "#065f46", label: "Technical" },
  collocation: { bg: "#fef3c7", text: "#92400e", label: "Collocation" },
  ambiguous: { bg: "#e5e7eb", text: "#374151", label: "Ambiguous (Control)" },
};

const PMI_LABELS = { very_high: "Very High", high: "High", medium: "Medium" };

async function callAPI(systemPrompt, userPrompt) {
  const resp = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "claude-sonnet-4-20250514",
      max_tokens: 100,
      system: systemPrompt,
      messages: [{ role: "user", content: userPrompt }],
    }),
  });
  const data = await resp.json();
  return data.content?.[0]?.text?.trim() || "";
}

function parseTop5(response) {
  return response
    .split("\n")
    .map((l) => l.replace(/^[\d\.\)\-\s]+/, "").trim().toLowerCase().replace(/[.,!?;:]+$/, ""))
    .filter(Boolean)
    .slice(0, 5);
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

// ── Stats helpers ──
function computeStats(results) {
  if (!results.length) return null;

  const singleCorrect = results.filter((r) => r.singleCorrect).length;
  const top5Correct = results.filter((r) => r.top5Rank !== null).length;

  const byCategory = {};
  const byPMI = {};
  for (const r of results) {
    if (!byCategory[r.category]) byCategory[r.category] = { total: 0, singleOk: 0, top5Ok: 0 };
    byCategory[r.category].total++;
    if (r.singleCorrect) byCategory[r.category].singleOk++;
    if (r.top5Rank !== null) byCategory[r.category].top5Ok++;

    if (!byPMI[r.pmi]) byPMI[r.pmi] = { total: 0, singleOk: 0, top5Ok: 0 };
    byPMI[r.pmi].total++;
    if (r.singleCorrect) byPMI[r.pmi].singleOk++;
    if (r.top5Rank !== null) byPMI[r.pmi].top5Ok++;
  }

  const rankDist = [0, 0, 0, 0, 0, 0]; // idx 0 = rank 1, ... idx 5 = not found
  for (const r of results) {
    if (r.top5Rank !== null) rankDist[r.top5Rank - 1]++;
    else rankDist[5]++;
  }

  return { singleCorrect, top5Correct, total: results.length, byCategory, byPMI, rankDist };
}

// ── Bar component ──
function Bar({ value, max, color }) {
  const pct = max > 0 ? (value / max) * 100 : 0;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{ width: 120, height: 18, background: "#f3f4f6", borderRadius: 4, overflow: "hidden" }}>
        <div style={{ width: `${pct}%`, height: "100%", background: color, transition: "width 0.3s" }} />
      </div>
      <span style={{ fontSize: 13, color: "#374151", fontVariantNumeric: "tabular-nums" }}>
        {value}/{max} ({pct.toFixed(0)}%)
      </span>
    </div>
  );
}

export default function App() {
  const [results, setResults] = useState([]);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [currentWord, setCurrentWord] = useState("");
  const [tab, setTab] = useState("results"); // results | analysis
  const stopRef = useRef(false);

  const runExperiment = useCallback(async () => {
    setRunning(true);
    setResults([]);
    setProgress(0);
    stopRef.current = false;

    const sysPrompt =
      "You are an autocomplete predictor. Given a single word, predict the 5 most likely next words in natural English text, ranked most to least likely. Reply with ONLY 5 words, one per line, numbered 1-5. No explanations.";

    for (let i = 0; i < BIGRAMS.length; i++) {
      if (stopRef.current) break;
      const b = BIGRAMS[i];
      setCurrentWord(b.w1);
      setProgress(i);

      try {
        const resp = await callAPI(sysPrompt, b.w1);
        const preds = parseTop5(resp);
        const expected = b.w2.toLowerCase();
        const rank = preds.indexOf(expected);

        setResults((prev) => [
          ...prev,
          {
            ...b,
            predictions: preds,
            singlePredicted: preds[0] || "—",
            singleCorrect: preds[0] === expected,
            top5Rank: rank >= 0 ? rank + 1 : null,
            rawResponse: resp,
          },
        ]);
      } catch (err) {
        setResults((prev) => [
          ...prev,
          { ...b, predictions: [], singlePredicted: "ERROR", singleCorrect: false, top5Rank: null, rawResponse: String(err) },
        ]);
      }

      await sleep(600);
    }
    setRunning(false);
    setProgress(BIGRAMS.length);
    setCurrentWord("");
  }, []);

  const stats = computeStats(results);

  return (
    <div style={{ fontFamily: "'Inter', system-ui, sans-serif", maxWidth: 960, margin: "0 auto", padding: "24px 16px" }}>
      {/* Header */}
      <div style={{ marginBottom: 24 }}>
        <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0, color: "#111827" }}>
          Experiment 1: LLM Prediction of 2nd Tokens in High-PMI Bigrams
        </h1>
        <p style={{ color: "#6b7280", fontSize: 14, marginTop: 6, lineHeight: 1.5 }}>
          Tests whether Claude (Sonnet 4) can predict the 2nd word in high-PMI two-word phrases from the 1st word alone.
          {" "}46 bigrams across 5 categories, 3 PMI tiers.
        </p>
      </div>

      {/* Controls */}
      <div style={{ display: "flex", gap: 12, alignItems: "center", marginBottom: 20 }}>
        <button
          onClick={running ? () => (stopRef.current = true) : runExperiment}
          style={{
            padding: "10px 24px",
            borderRadius: 8,
            border: "none",
            background: running ? "#dc2626" : "#2563eb",
            color: "#fff",
            fontWeight: 600,
            fontSize: 14,
            cursor: "pointer",
          }}
        >
          {running ? "Stop" : results.length ? "Re-run Experiment" : "Run Experiment"}
        </button>
        {running && (
          <span style={{ fontSize: 13, color: "#6b7280" }}>
            Testing <strong>{currentWord}</strong>… ({progress + 1}/{BIGRAMS.length})
          </span>
        )}
        {!running && results.length > 0 && (
          <span style={{ fontSize: 13, color: "#059669", fontWeight: 500 }}>
            ✓ Complete — {results.length} bigrams tested
          </span>
        )}
      </div>

      {/* Progress bar */}
      {(running || results.length > 0) && (
        <div style={{ height: 4, background: "#e5e7eb", borderRadius: 2, marginBottom: 20 }}>
          <div
            style={{
              height: "100%",
              width: `${(results.length / BIGRAMS.length) * 100}%`,
              background: running ? "#2563eb" : "#059669",
              borderRadius: 2,
              transition: "width 0.3s",
            }}
          />
        </div>
      )}

      {/* Tabs */}
      {results.length > 0 && (
        <>
          <div style={{ display: "flex", gap: 0, marginBottom: 20, borderBottom: "2px solid #e5e7eb" }}>
            {["results", "analysis"].map((t) => (
              <button
                key={t}
                onClick={() => setTab(t)}
                style={{
                  padding: "10px 20px",
                  border: "none",
                  background: "none",
                  fontSize: 14,
                  fontWeight: tab === t ? 600 : 400,
                  color: tab === t ? "#2563eb" : "#6b7280",
                  borderBottom: tab === t ? "2px solid #2563eb" : "2px solid transparent",
                  marginBottom: -2,
                  cursor: "pointer",
                }}
              >
                {t === "results" ? "Raw Results" : "Analysis"}
              </button>
            ))}
          </div>

          {tab === "results" && (
            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
                <thead>
                  <tr style={{ borderBottom: "2px solid #d1d5db" }}>
                    {["Word 1", "Expected", "Top Prediction", "✓?", "Top-5 Rank", "Category", "PMI"].map((h) => (
                      <th key={h} style={{ textAlign: "left", padding: "8px 10px", color: "#374151", fontWeight: 600 }}>
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {results.map((r, i) => (
                    <tr key={i} style={{ borderBottom: "1px solid #e5e7eb", background: i % 2 ? "#fafafa" : "#fff" }}>
                      <td style={{ padding: "7px 10px", fontWeight: 600 }}>{r.w1}</td>
                      <td style={{ padding: "7px 10px" }}>{r.w2}</td>
                      <td style={{ padding: "7px 10px", fontFamily: "monospace" }}>{r.singlePredicted}</td>
                      <td style={{ padding: "7px 10px" }}>
                        {r.singleCorrect ? (
                          <span style={{ color: "#059669", fontWeight: 700 }}>✓</span>
                        ) : (
                          <span style={{ color: "#dc2626", fontWeight: 700 }}>✗</span>
                        )}
                      </td>
                      <td style={{ padding: "7px 10px" }}>
                        {r.top5Rank !== null ? (
                          <span
                            style={{
                              background: r.top5Rank === 1 ? "#d1fae5" : r.top5Rank <= 3 ? "#fef3c7" : "#fee2e2",
                              color: r.top5Rank === 1 ? "#065f46" : r.top5Rank <= 3 ? "#92400e" : "#991b1b",
                              padding: "2px 8px",
                              borderRadius: 4,
                              fontSize: 12,
                              fontWeight: 600,
                            }}
                          >
                            #{r.top5Rank}
                          </span>
                        ) : (
                          <span style={{ color: "#9ca3af", fontSize: 12 }}>not found</span>
                        )}
                      </td>
                      <td style={{ padding: "7px 10px" }}>
                        <span
                          style={{
                            background: CATEGORY_COLORS[r.category].bg,
                            color: CATEGORY_COLORS[r.category].text,
                            padding: "2px 8px",
                            borderRadius: 4,
                            fontSize: 11,
                            fontWeight: 500,
                          }}
                        >
                          {CATEGORY_COLORS[r.category].label}
                        </span>
                      </td>
                      <td style={{ padding: "7px 10px", fontSize: 12, color: "#6b7280" }}>{PMI_LABELS[r.pmi]}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {tab === "analysis" && stats && (
            <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
              {/* Overall */}
              <div style={{ background: "#f9fafb", borderRadius: 10, padding: 20 }}>
                <h3 style={{ margin: "0 0 12px", fontSize: 15, fontWeight: 700 }}>Overall Accuracy</h3>
                <div style={{ display: "flex", gap: 32, flexWrap: "wrap" }}>
                  <div>
                    <div style={{ fontSize: 12, color: "#6b7280", marginBottom: 4 }}>Top-1 (exact match)</div>
                    <Bar value={stats.singleCorrect} max={stats.total} color="#2563eb" />
                  </div>
                  <div>
                    <div style={{ fontSize: 12, color: "#6b7280", marginBottom: 4 }}>In Top-5</div>
                    <Bar value={stats.top5Correct} max={stats.total} color="#059669" />
                  </div>
                </div>
              </div>

              {/* By Category */}
              <div style={{ background: "#f9fafb", borderRadius: 10, padding: 20 }}>
                <h3 style={{ margin: "0 0 12px", fontSize: 15, fontWeight: 700 }}>By Category (Top-1)</h3>
                <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  {Object.entries(stats.byCategory).map(([cat, d]) => (
                    <div key={cat} style={{ display: "flex", alignItems: "center", gap: 12 }}>
                      <span
                        style={{
                          width: 130,
                          fontSize: 13,
                          fontWeight: 500,
                          color: CATEGORY_COLORS[cat]?.text || "#374151",
                        }}
                      >
                        {CATEGORY_COLORS[cat]?.label || cat}
                      </span>
                      <Bar value={d.singleOk} max={d.total} color={CATEGORY_COLORS[cat]?.text || "#6b7280"} />
                    </div>
                  ))}
                </div>
              </div>

              {/* By PMI Tier */}
              <div style={{ background: "#f9fafb", borderRadius: 10, padding: 20 }}>
                <h3 style={{ margin: "0 0 12px", fontSize: 15, fontWeight: 700 }}>By PMI Tier (Top-1)</h3>
                <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  {["very_high", "high", "medium"].map((tier) => {
                    const d = stats.byPMI[tier];
                    if (!d) return null;
                    return (
                      <div key={tier} style={{ display: "flex", alignItems: "center", gap: 12 }}>
                        <span style={{ width: 130, fontSize: 13, fontWeight: 500, color: "#374151" }}>
                          {PMI_LABELS[tier]}
                        </span>
                        <Bar value={d.singleOk} max={d.total} color="#6366f1" />
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Rank distribution */}
              <div style={{ background: "#f9fafb", borderRadius: 10, padding: 20 }}>
                <h3 style={{ margin: "0 0 12px", fontSize: 15, fontWeight: 700 }}>Top-5 Rank Distribution</h3>
                <div style={{ display: "flex", gap: 8, alignItems: "flex-end", height: 120 }}>
                  {stats.rankDist.map((count, i) => {
                    const maxCount = Math.max(...stats.rankDist, 1);
                    const h = (count / maxCount) * 100;
                    return (
                      <div key={i} style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 4, flex: 1 }}>
                        <span style={{ fontSize: 12, fontWeight: 600, color: "#374151" }}>{count}</span>
                        <div
                          style={{
                            width: "100%",
                            maxWidth: 50,
                            height: `${h}%`,
                            minHeight: 2,
                            background: i < 5 ? "#6366f1" : "#ef4444",
                            borderRadius: "4px 4px 0 0",
                          }}
                        />
                        <span style={{ fontSize: 11, color: "#6b7280" }}>{i < 5 ? `#${i + 1}` : "Miss"}</span>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Failures */}
              <div style={{ background: "#fef2f2", borderRadius: 10, padding: 20 }}>
                <h3 style={{ margin: "0 0 12px", fontSize: 15, fontWeight: 700, color: "#991b1b" }}>
                  Failures (not in Top-5)
                </h3>
                {results.filter((r) => r.top5Rank === null).length === 0 ? (
                  <p style={{ color: "#059669", fontSize: 13 }}>All bigrams had the expected word in top 5!</p>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    {results
                      .filter((r) => r.top5Rank === null)
                      .map((r, i) => (
                        <div key={i} style={{ fontSize: 13, color: "#374151" }}>
                          <strong>{r.w1}</strong> → expected <em>{r.w2}</em>, got [{r.predictions.join(", ")}]
                          <span style={{ marginLeft: 8, color: "#9ca3af" }}>
                            [{CATEGORY_COLORS[r.category]?.label}, {PMI_LABELS[r.pmi]}]
                          </span>
                        </div>
                      ))}
                  </div>
                )}
              </div>

              {/* Export */}
              <button
                onClick={() => {
                  const csv = [
                    "w1,w2_expected,category,pmi_tier,top1_predicted,top1_correct,top5_rank,predictions",
                    ...results.map(
                      (r) =>
                        `${r.w1},${r.w2},${r.category},${r.pmi},${r.singlePredicted},${r.singleCorrect},${r.top5Rank ?? "miss"},"${r.predictions.join(";")}"`,
                    ),
                  ].join("\n");
                  const blob = new Blob([csv], { type: "text/csv" });
                  const a = document.createElement("a");
                  a.href = URL.createObjectURL(blob);
                  a.download = "bigram_experiment_results.csv";
                  a.click();
                }}
                style={{
                  padding: "10px 20px",
                  borderRadius: 8,
                  border: "1px solid #d1d5db",
                  background: "#fff",
                  fontSize: 13,
                  cursor: "pointer",
                  alignSelf: "flex-start",
                }}
              >
                Export CSV
              </button>
            </div>
          )}
        </>
      )}

      {results.length === 0 && !running && (
        <div style={{ textAlign: "center", padding: 40, color: "#9ca3af" }}>
          Press <strong>Run Experiment</strong> to start testing 46 high-PMI bigrams
        </div>
      )}
    </div>
  );
}
