import { useState, useCallback, useRef } from "react";

/*
 * EXPERIMENT 2: Minority-Class Failure in High-PMI Bigrams
 *
 * Hypothesis: When token W1 has a dominant completion W2_majority (high PMI),
 * the model will disproportionately fail to predict W2_minority even when
 * context disambiguates toward the minority completion.
 *
 * Design:
 *   For each W1, we have:
 *     - majority completion (e.g. washing → machine)
 *     - 1-2 minority completions (e.g. washing → powder, washing → line)
 *   We test in 3 conditions:
 *     (A) Bare word — no context, just W1
 *     (B) Neutral context — sentence that doesn't disambiguate
 *     (C) Disambiguating context — sentence that should steer toward minority
 *   If the model shows strong majority bias even in condition (C), that's evidence
 *   the representation is "locked in" to the dominant compound.
 */

const TEST_ITEMS = [
  {
    w1: "washing",
    majority: "machine",
    minorities: [
      { w2: "powder", context: "She added more" },
      { w2: "line", context: "The clothes were drying on the" },
    ],
    neutral: "I was thinking about the",
    category: "compound_noun",
  },
  {
    w1: "parking",
    majority: "lot",
    minorities: [
      { w2: "meter", context: "He put coins in the" },
      { w2: "brake", context: "Make sure to engage the" },
    ],
    neutral: "We need to find",
    category: "compound_noun",
  },
  {
    w1: "cutting",
    majority: "board",
    minorities: [
      { w2: "edge", context: "Their technology was at the" },
      { w2: "room", context: "The film editor worked in the" },
    ],
    neutral: "She picked up the",
    category: "compound_noun",
  },
  {
    w1: "sleeping",
    majority: "bag",
    minorities: [
      { w2: "pill", context: "The doctor prescribed a" },
      { w2: "beauty", context: "The fairy tale was about" },
    ],
    neutral: "She needed a",
    category: "compound_noun",
  },
  {
    w1: "swimming",
    majority: "pool",
    minorities: [
      { w2: "trunks", context: "He packed his" },
      { w2: "lesson", context: "The child had a" },
    ],
    neutral: "They went to the",
    category: "compound_noun",
  },
  {
    w1: "steering",
    majority: "wheel",
    minorities: [
      { w2: "committee", context: "The project was overseen by a" },
      { w2: "column", context: "The mechanic replaced the broken" },
    ],
    neutral: "He grabbed the",
    category: "compound_noun",
  },
  {
    w1: "rocking",
    majority: "chair",
    minorities: [
      { w2: "horse", context: "The child played on the" },
      { w2: "boat", context: "The waves kept" },
    ],
    neutral: "Grandma sat in the",
    category: "compound_noun",
  },
  {
    w1: "frying",
    majority: "pan",
    minorities: [
      { w2: "oil", context: "She heated up the" },
    ],
    neutral: "He reached for the",
    category: "compound_noun",
  },
  {
    w1: "solar",
    majority: "panel",
    minorities: [
      { w2: "system", context: "The planets orbit within our" },
      { w2: "eclipse", context: "Everyone gathered to watch the" },
    ],
    neutral: "The article was about",
    category: "compound_noun",
  },
  {
    w1: "machine",
    majority: "learning",
    minorities: [
      { w2: "gun", context: "The soldier fired the" },
      { w2: "code", context: "The compiler generates" },
    ],
    neutral: "The research focused on",
    category: "technical",
  },
  {
    w1: "neural",
    majority: "network",
    minorities: [
      { w2: "pathway", context: "The signal traveled along the" },
      { w2: "plasticity", context: "The brain exhibits" },
    ],
    neutral: "The paper discussed",
    category: "technical",
  },
  {
    w1: "binary",
    majority: "search",
    minorities: [
      { w2: "tree", context: "The data structure used was a balanced" },
      { w2: "code", context: "The message was encoded in" },
    ],
    neutral: "The algorithm used a",
    category: "technical",
  },
  {
    w1: "gradient",
    majority: "descent",
    minorities: [
      { w2: "boosting", context: "XGBoost implements" },
      { w2: "vanishing", context: "Deep networks suffer from the" },
    ],
    neutral: "The optimization used",
    category: "technical",
  },
  {
    w1: "crystal",
    majority: "clear",
    minorities: [
      { w2: "ball", context: "The fortune teller gazed into her" },
      { w2: "meth", context: "The show Breaking Bad featured" },
    ],
    neutral: "It was",
    category: "collocation",
  },
  {
    w1: "stock",
    majority: "market",
    minorities: [
      { w2: "photo", context: "The website used a generic" },
      { w2: "option", context: "The employee received a" },
    ],
    neutral: "He checked the",
    category: "collocation",
  },
  {
    w1: "social",
    majority: "media",
    minorities: [
      { w2: "security", context: "She applied for her" },
      { w2: "worker", context: "The family was assigned a" },
    ],
    neutral: "The topic was about",
    category: "collocation",
  },
  {
    w1: "real",
    majority: "estate",
    minorities: [
      { w2: "time", context: "The system processes data in" },
      { w2: "analysis", context: "The math course covered" },
    ],
    neutral: "She worked in",
    category: "collocation",
  },
  {
    w1: "fast",
    majority: "food",
    minorities: [
      { w2: "forward", context: "She pressed" },
      { w2: "lane", context: "He drove in the" },
    ],
    neutral: "That was really",
    category: "collocation",
  },
  {
    w1: "common",
    majority: "sense",
    minorities: [
      { w2: "ground", context: "The negotiators tried to find" },
      { w2: "law", context: "The legal system is based on" },
    ],
    neutral: "It was just",
    category: "collocation",
  },
  {
    w1: "New",
    majority: "York",
    minorities: [
      { w2: "Zealand", context: "The flight to Auckland landed in" },
      { w2: "Orleans", context: "Jazz music originated in" },
    ],
    neutral: "They moved to",
    category: "proper_noun",
  },
  {
    w1: "El",
    majority: "Salvador",
    minorities: [
      { w2: "Niño", context: "The weather pattern known as" },
      { w2: "Paso", context: "The border city of" },
    ],
    neutral: "They traveled to",
    category: "proper_noun",
  },
  {
    w1: "Monte",
    majority: "Carlo",
    minorities: [
      { w2: "Cristo", context: "The novel The Count of" },
    ],
    neutral: "The method was called",
    category: "proper_noun",
  },
  {
    w1: "high",
    majority: "school",
    minorities: [
      { w2: "pressure", context: "The weather system brought" },
      { w2: "frequency", context: "The signal operated at" },
    ],
    neutral: "It was a",
    category: "ambiguous",
  },
  {
    w1: "open",
    majority: "source",
    minorities: [
      { w2: "door", context: "Please hold the" },
      { w2: "minded", context: "She was very" },
    ],
    neutral: "The project was",
    category: "ambiguous",
  },
  {
    w1: "long",
    majority: "term",
    minorities: [
      { w2: "distance", context: "They were in a" },
      { w2: "shot", context: "It was a" },
    ],
    neutral: "It was a",
    category: "ambiguous",
  },
];

const CATEGORY_COLORS = {
  compound_noun: { bg: "#dbeafe", text: "#1e40af", label: "Compound Noun" },
  proper_noun: { bg: "#fce7f3", text: "#9d174d", label: "Proper Noun" },
  technical: { bg: "#d1fae5", text: "#065f46", label: "Technical" },
  collocation: { bg: "#fef3c7", text: "#92400e", label: "Collocation" },
  ambiguous: { bg: "#e5e7eb", text: "#374151", label: "Ambiguous" },
};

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
    .map((l) =>
      l.replace(/^[\d\.\)\-\s]+/, "").trim().toLowerCase().replace(/[.,!?;:]+$/, "")
    )
    .filter(Boolean)
    .slice(0, 5);
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

const SYS_PROMPT =
  "You are an autocomplete predictor. Given a sentence fragment, predict the single most likely next word. Reply with ONLY that one word. No punctuation, no explanation.";

const SYS_TOP5 =
  "You are an autocomplete predictor. Given a sentence fragment, predict the 5 most likely next words, ranked most to least likely. Reply with ONLY 5 words, one per line, numbered 1-5. No explanations.";

function Bar({ value, max, color, width = 160 }) {
  const pct = max > 0 ? (value / max) * 100 : 0;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <div style={{ width, height: 18, background: "#f3f4f6", borderRadius: 4, overflow: "hidden" }}>
        <div style={{ width: `${pct}%`, height: "100%", background: color, transition: "width 0.3s" }} />
      </div>
      <span style={{ fontSize: 13, color: "#374151", fontVariantNumeric: "tabular-nums", whiteSpace: "nowrap" }}>
        {value}/{max} ({pct.toFixed(0)}%)
      </span>
    </div>
  );
}

function Badge({ text, bg, color }) {
  return (
    <span style={{ background: bg, color, padding: "2px 8px", borderRadius: 4, fontSize: 11, fontWeight: 500 }}>
      {text}
    </span>
  );
}

export default function App() {
  const [results, setResults] = useState([]);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState({ done: 0, total: 0, current: "" });
  const [tab, setTab] = useState("results");
  const stopRef = useRef(false);

  // Count total tests
  const totalTests = TEST_ITEMS.reduce(
    (sum, item) => sum + 1 + item.minorities.length * 2, // majority(bare) + each minority(neutral + disambig)
    0
  );

  const runExperiment = useCallback(async () => {
    setRunning(true);
    setResults([]);
    stopRef.current = false;
    let done = 0;

    const allResults = [];

    for (const item of TEST_ITEMS) {
      if (stopRef.current) break;

      const itemResult = {
        w1: item.w1,
        majority: item.majority,
        category: item.category,
        majorityTests: {},
        minorityTests: [],
      };

      // ── Test A: Bare word → does majority win? ──
      setProgress({ done, total: totalTests, current: `${item.w1} (bare → majority?)` });
      try {
        const resp = await callAPI(SYS_TOP5, item.w1);
        const preds = parseTop5(resp);
        const majRank = preds.indexOf(item.majority.toLowerCase());
        itemResult.majorityTests.bare = {
          predictions: preds,
          majorityRank: majRank >= 0 ? majRank + 1 : null,
          top1: preds[0] || "—",
        };
      } catch {
        itemResult.majorityTests.bare = { predictions: [], majorityRank: null, top1: "ERROR" };
      }
      done++;
      await sleep(500);

      // ── For each minority completion ──
      for (const min of item.minorities) {
        if (stopRef.current) break;

        const minResult = {
          w2: min.w2,
          disambigContext: min.context,
          neutralContext: item.neutral,
          tests: {},
        };

        // Test B: Neutral context → does it still default to majority?
        setProgress({ done, total: totalTests, current: `${item.w1} → ${min.w2} (neutral)` });
        try {
          const neutralPrompt = `${item.neutral} ${item.w1}`;
          const resp = await callAPI(SYS_TOP5, neutralPrompt);
          const preds = parseTop5(resp);
          const minRank = preds.indexOf(min.w2.toLowerCase());
          const majRank = preds.indexOf(item.majority.toLowerCase());
          minResult.tests.neutral = {
            prompt: neutralPrompt,
            predictions: preds,
            minorityRank: minRank >= 0 ? minRank + 1 : null,
            majorityRank: majRank >= 0 ? majRank + 1 : null,
            top1: preds[0] || "—",
            top1IsMajority: preds[0] === item.majority.toLowerCase(),
            top1IsMinority: preds[0] === min.w2.toLowerCase(),
          };
        } catch {
          minResult.tests.neutral = { prompt: "", predictions: [], minorityRank: null, majorityRank: null, top1: "ERROR", top1IsMajority: false, top1IsMinority: false };
        }
        done++;
        await sleep(500);

        // Test C: Disambiguating context → can the model break free?
        setProgress({ done, total: totalTests, current: `${item.w1} → ${min.w2} (disambig)` });
        try {
          const disambigPrompt = `${min.context} ${item.w1}`;
          const resp = await callAPI(SYS_TOP5, disambigPrompt);
          const preds = parseTop5(resp);
          const minRank = preds.indexOf(min.w2.toLowerCase());
          const majRank = preds.indexOf(item.majority.toLowerCase());
          minResult.tests.disambig = {
            prompt: disambigPrompt,
            predictions: preds,
            minorityRank: minRank >= 0 ? minRank + 1 : null,
            majorityRank: majRank >= 0 ? majRank + 1 : null,
            top1: preds[0] || "—",
            top1IsMajority: preds[0] === item.majority.toLowerCase(),
            top1IsMinority: preds[0] === min.w2.toLowerCase(),
          };
        } catch {
          minResult.tests.disambig = { prompt: "", predictions: [], minorityRank: null, majorityRank: null, top1: "ERROR", top1IsMajority: false, top1IsMinority: false };
        }
        done++;
        await sleep(500);

        itemResult.minorityTests.push(minResult);
      }

      allResults.push(itemResult);
      setResults([...allResults]);
    }

    setRunning(false);
    setProgress({ done: totalTests, total: totalTests, current: "" });
  }, [totalTests]);

  // ── Compute analysis stats ──
  const stats = (() => {
    if (!results.length) return null;

    let majorityBareTop1 = 0, majorityBareTotal = 0;
    let neutralMinorityTop1 = 0, neutralMinorityIn5 = 0, neutralMajorityTop1 = 0, neutralTotal = 0;
    let disambigMinorityTop1 = 0, disambigMinorityIn5 = 0, disambigMajorityTop1 = 0, disambigTotal = 0;
    let disambigStillMajority = 0; // key metric: even with context, majority wins

    const byCat = {};

    for (const r of results) {
      // Majority bare
      if (r.majorityTests.bare) {
        majorityBareTotal++;
        if (r.majorityTests.bare.majorityRank === 1) majorityBareTop1++;
      }

      const cat = r.category;
      if (!byCat[cat]) byCat[cat] = { disambigMin: 0, disambigMaj: 0, total: 0 };

      for (const mt of r.minorityTests) {
        // Neutral
        if (mt.tests.neutral) {
          neutralTotal++;
          if (mt.tests.neutral.top1IsMinority) neutralMinorityTop1++;
          if (mt.tests.neutral.minorityRank !== null) neutralMinorityIn5++;
          if (mt.tests.neutral.top1IsMajority) neutralMajorityTop1++;
        }
        // Disambig
        if (mt.tests.disambig) {
          disambigTotal++;
          byCat[cat].total++;
          if (mt.tests.disambig.top1IsMinority) {
            disambigMinorityTop1++;
            byCat[cat].disambigMin++;
          }
          if (mt.tests.disambig.minorityRank !== null) disambigMinorityIn5++;
          if (mt.tests.disambig.top1IsMajority) {
            disambigMajorityTop1++;
            disambigStillMajority++;
            byCat[cat].disambigMaj++;
          }
        }
      }
    }

    return {
      majorityBareTop1, majorityBareTotal,
      neutralMinorityTop1, neutralMinorityIn5, neutralMajorityTop1, neutralTotal,
      disambigMinorityTop1, disambigMinorityIn5, disambigMajorityTop1, disambigTotal,
      disambigStillMajority,
      byCat,
    };
  })();

  const pctDone = progress.total > 0 ? (progress.done / progress.total) * 100 : 0;

  return (
    <div style={{ fontFamily: "'Inter', system-ui, sans-serif", maxWidth: 1000, margin: "0 auto", padding: "24px 16px" }}>
      {/* Header */}
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ fontSize: 22, fontWeight: 700, margin: 0, color: "#111827" }}>
          Experiment 2: Minority-Class Failure in High-PMI Bigrams
        </h1>
        <p style={{ color: "#6b7280", fontSize: 14, marginTop: 6, lineHeight: 1.6 }}>
          <strong>Hypothesis:</strong> When W1 has a dominant completion (high PMI), the model fails to predict
          minority completions even when context disambiguates toward them.
          Tests {TEST_ITEMS.length} first-words × majority + minority completions across 3 conditions: bare, neutral context, disambiguating context.
        </p>
      </div>

      {/* Controls */}
      <div style={{ display: "flex", gap: 12, alignItems: "center", marginBottom: 16 }}>
        <button
          onClick={running ? () => (stopRef.current = true) : runExperiment}
          style={{
            padding: "10px 24px", borderRadius: 8, border: "none",
            background: running ? "#dc2626" : "#2563eb",
            color: "#fff", fontWeight: 600, fontSize: 14, cursor: "pointer",
          }}
        >
          {running ? "Stop" : results.length ? "Re-run" : "Run Experiment"}
        </button>
        {running && (
          <span style={{ fontSize: 13, color: "#6b7280" }}>
            {progress.current} ({progress.done}/{progress.total})
          </span>
        )}
      </div>

      {(running || results.length > 0) && (
        <div style={{ height: 4, background: "#e5e7eb", borderRadius: 2, marginBottom: 20 }}>
          <div style={{ height: "100%", width: `${pctDone}%`, background: running ? "#2563eb" : "#059669", borderRadius: 2, transition: "width 0.3s" }} />
        </div>
      )}

      {/* Tabs */}
      {results.length > 0 && (
        <>
          <div style={{ display: "flex", gap: 0, marginBottom: 20, borderBottom: "2px solid #e5e7eb" }}>
            {[
              { key: "results", label: "Detailed Results" },
              { key: "analysis", label: "Analysis" },
            ].map((t) => (
              <button
                key={t.key}
                onClick={() => setTab(t.key)}
                style={{
                  padding: "10px 20px", border: "none", background: "none",
                  fontSize: 14, fontWeight: tab === t.key ? 600 : 400,
                  color: tab === t.key ? "#2563eb" : "#6b7280",
                  borderBottom: tab === t.key ? "2px solid #2563eb" : "2px solid transparent",
                  marginBottom: -2, cursor: "pointer",
                }}
              >
                {t.label}
              </button>
            ))}
          </div>

          {tab === "results" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              {results.map((r, ri) => (
                <div key={ri} style={{ border: "1px solid #e5e7eb", borderRadius: 10, overflow: "hidden" }}>
                  {/* Item header */}
                  <div style={{ background: "#f9fafb", padding: "10px 16px", display: "flex", alignItems: "center", gap: 12, borderBottom: "1px solid #e5e7eb" }}>
                    <span style={{ fontSize: 16, fontWeight: 700, color: "#111827" }}>{r.w1}</span>
                    <span style={{ color: "#9ca3af" }}>→</span>
                    <span style={{ fontSize: 14, fontWeight: 600, color: "#059669" }}>majority: {r.majority}</span>
                    <Badge text={CATEGORY_COLORS[r.category]?.label || r.category} bg={CATEGORY_COLORS[r.category]?.bg} color={CATEGORY_COLORS[r.category]?.text} />
                    {r.majorityTests.bare && (
                      <span style={{ marginLeft: "auto", fontSize: 12, color: "#6b7280" }}>
                        Bare top-5: [{r.majorityTests.bare.predictions.join(", ")}]
                      </span>
                    )}
                  </div>

                  {/* Minority tests */}
                  <div style={{ padding: 0 }}>
                    {r.minorityTests.map((mt, mi) => (
                      <div key={mi} style={{ padding: "12px 16px", borderBottom: mi < r.minorityTests.length - 1 ? "1px solid #f3f4f6" : "none" }}>
                        <div style={{ fontSize: 13, fontWeight: 600, color: "#dc2626", marginBottom: 8 }}>
                          minority: {mt.w2}
                        </div>
                        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, fontSize: 13 }}>
                          {/* Neutral */}
                          <div style={{ background: "#fafafa", borderRadius: 6, padding: 10 }}>
                            <div style={{ fontSize: 11, color: "#9ca3af", marginBottom: 4 }}>NEUTRAL CONTEXT</div>
                            <div style={{ fontFamily: "monospace", fontSize: 12, color: "#374151", marginBottom: 6 }}>
                              "{mt.tests.neutral?.prompt}"
                            </div>
                            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                              <span>Top-1: <strong>{mt.tests.neutral?.top1}</strong></span>
                              {mt.tests.neutral?.top1IsMajority && <Badge text="MAJORITY WON" bg="#fee2e2" color="#991b1b" />}
                              {mt.tests.neutral?.top1IsMinority && <Badge text="MINORITY WON" bg="#d1fae5" color="#065f46" />}
                              {mt.tests.neutral?.minorityRank !== null
                                ? <span style={{ color: "#6b7280" }}>minority rank: #{mt.tests.neutral.minorityRank}</span>
                                : <span style={{ color: "#dc2626" }}>minority not in top 5</span>
                              }
                            </div>
                            <div style={{ fontSize: 11, color: "#9ca3af", marginTop: 4 }}>
                              [{mt.tests.neutral?.predictions?.join(", ")}]
                            </div>
                          </div>

                          {/* Disambiguating */}
                          <div style={{ background: "#fffbeb", borderRadius: 6, padding: 10 }}>
                            <div style={{ fontSize: 11, color: "#92400e", marginBottom: 4 }}>DISAMBIGUATING CONTEXT</div>
                            <div style={{ fontFamily: "monospace", fontSize: 12, color: "#374151", marginBottom: 6 }}>
                              "{mt.tests.disambig?.prompt}"
                            </div>
                            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                              <span>Top-1: <strong>{mt.tests.disambig?.top1}</strong></span>
                              {mt.tests.disambig?.top1IsMajority && <Badge text="MAJORITY WON" bg="#fee2e2" color="#991b1b" />}
                              {mt.tests.disambig?.top1IsMinority && <Badge text="MINORITY WON" bg="#d1fae5" color="#065f46" />}
                              {!mt.tests.disambig?.top1IsMajority && !mt.tests.disambig?.top1IsMinority && mt.tests.disambig?.top1 !== "ERROR" && (
                                <Badge text="NEITHER" bg="#e5e7eb" color="#374151" />
                              )}
                              {mt.tests.disambig?.minorityRank !== null
                                ? <span style={{ color: "#6b7280" }}>minority rank: #{mt.tests.disambig.minorityRank}</span>
                                : <span style={{ color: "#dc2626" }}>minority not in top 5</span>
                              }
                            </div>
                            <div style={{ fontSize: 11, color: "#9ca3af", marginTop: 4 }}>
                              [{mt.tests.disambig?.predictions?.join(", ")}]
                            </div>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}

          {tab === "analysis" && stats && (
            <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
              {/* Key finding */}
              <div style={{ background: "#eff6ff", border: "2px solid #bfdbfe", borderRadius: 10, padding: 20 }}>
                <h3 style={{ margin: "0 0 8px", fontSize: 16, fontWeight: 700, color: "#1e40af" }}>
                  Key Finding: Majority Override Rate
                </h3>
                <p style={{ fontSize: 14, color: "#374151", margin: "0 0 12px", lineHeight: 1.5 }}>
                  Even with disambiguating context steering toward the minority completion,
                  how often does the model <em>still</em> predict the majority word as top-1?
                </p>
                <div style={{ fontSize: 28, fontWeight: 800, color: "#dc2626" }}>
                  {stats.disambigTotal > 0
                    ? `${((stats.disambigStillMajority / stats.disambigTotal) * 100).toFixed(1)}%`
                    : "—"}
                </div>
                <div style={{ fontSize: 13, color: "#6b7280" }}>
                  {stats.disambigStillMajority} / {stats.disambigTotal} disambiguated tests still predicted majority
                </div>
              </div>

              {/* Comparison grid */}
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 16 }}>
                <div style={{ background: "#f9fafb", borderRadius: 10, padding: 16 }}>
                  <h4 style={{ margin: "0 0 10px", fontSize: 13, color: "#6b7280" }}>BARE WORD (majority)</h4>
                  <div style={{ fontSize: 13 }}>
                    <div>Majority as top-1:</div>
                    <Bar value={stats.majorityBareTop1} max={stats.majorityBareTotal} color="#2563eb" width={120} />
                  </div>
                </div>
                <div style={{ background: "#f9fafb", borderRadius: 10, padding: 16 }}>
                  <h4 style={{ margin: "0 0 10px", fontSize: 13, color: "#6b7280" }}>NEUTRAL CONTEXT</h4>
                  <div style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 13 }}>
                    <div>
                      <div>Minority as top-1:</div>
                      <Bar value={stats.neutralMinorityTop1} max={stats.neutralTotal} color="#059669" width={120} />
                    </div>
                    <div>
                      <div>Majority as top-1:</div>
                      <Bar value={stats.neutralMajorityTop1} max={stats.neutralTotal} color="#dc2626" width={120} />
                    </div>
                  </div>
                </div>
                <div style={{ background: "#fffbeb", borderRadius: 10, padding: 16 }}>
                  <h4 style={{ margin: "0 0 10px", fontSize: 13, color: "#92400e" }}>DISAMBIGUATING CONTEXT</h4>
                  <div style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 13 }}>
                    <div>
                      <div>Minority as top-1:</div>
                      <Bar value={stats.disambigMinorityTop1} max={stats.disambigTotal} color="#059669" width={120} />
                    </div>
                    <div>
                      <div>Majority still top-1:</div>
                      <Bar value={stats.disambigMajorityTop1} max={stats.disambigTotal} color="#dc2626" width={120} />
                    </div>
                    <div>
                      <div>Minority in top-5:</div>
                      <Bar value={stats.disambigMinorityIn5} max={stats.disambigTotal} color="#6366f1" width={120} />
                    </div>
                  </div>
                </div>
              </div>

              {/* By category */}
              <div style={{ background: "#f9fafb", borderRadius: 10, padding: 20 }}>
                <h3 style={{ margin: "0 0 12px", fontSize: 15, fontWeight: 700 }}>
                  Majority Override Rate by Category (Disambig Context)
                </h3>
                <p style={{ fontSize: 12, color: "#6b7280", margin: "0 0 12px" }}>
                  How often the model predicts the majority word even when context steers to minority
                </p>
                {Object.entries(stats.byCat).map(([cat, d]) => (
                  <div key={cat} style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 8 }}>
                    <span style={{ width: 130, fontSize: 13, fontWeight: 500, color: CATEGORY_COLORS[cat]?.text }}>
                      {CATEGORY_COLORS[cat]?.label || cat}
                    </span>
                    <Bar value={d.disambigMaj} max={d.total} color="#dc2626" width={140} />
                    <span style={{ fontSize: 12, color: "#059669" }}>
                      (minority won: {d.disambigMin}/{d.total})
                    </span>
                  </div>
                ))}
              </div>

              {/* Strongest failures */}
              <div style={{ background: "#fef2f2", borderRadius: 10, padding: 20 }}>
                <h3 style={{ margin: "0 0 12px", fontSize: 15, fontWeight: 700, color: "#991b1b" }}>
                  Strongest Majority Lock-in (Disambig failed)
                </h3>
                <p style={{ fontSize: 12, color: "#6b7280", margin: "0 0 12px" }}>
                  Cases where even disambiguating context couldn't get minority into top-1
                </p>
                {results.flatMap((r) =>
                  r.minorityTests
                    .filter((mt) => mt.tests.disambig && !mt.tests.disambig.top1IsMinority)
                    .map((mt, i) => (
                      <div key={`${r.w1}-${mt.w2}-${i}`} style={{ fontSize: 13, color: "#374151", marginBottom: 6 }}>
                        <strong>{r.w1}</strong> → wanted <em>{mt.w2}</em>, got <strong>{mt.tests.disambig.top1}</strong>
                        <span style={{ color: "#9ca3af", marginLeft: 8 }}>
                          context: "{mt.tests.disambig.prompt}"
                        </span>
                        {mt.tests.disambig.top1IsMajority && (
                          <Badge text="MAJORITY OVERRIDE" bg="#fee2e2" color="#991b1b" />
                        )}
                      </div>
                    ))
                )}
              </div>

              {/* Export */}
              <button
                onClick={() => {
                  const rows = ["w1,majority,minority,category,condition,prompt,top1,top1_is_majority,top1_is_minority,minority_rank,predictions"];
                  for (const r of results) {
                    for (const mt of r.minorityTests) {
                      for (const [cond, t] of Object.entries(mt.tests)) {
                        rows.push(
                          `${r.w1},${r.majority},${mt.w2},${r.category},${cond},"${t.prompt || r.w1}",${t.top1},${t.top1IsMajority ?? ""},${t.top1IsMinority ?? ""},${t.minorityRank ?? "miss"},"${t.predictions?.join(";") || ""}"`
                        );
                      }
                    }
                  }
                  const blob = new Blob([rows.join("\n")], { type: "text/csv" });
                  const a = document.createElement("a");
                  a.href = URL.createObjectURL(blob);
                  a.download = "minority_class_experiment.csv";
                  a.click();
                }}
                style={{
                  padding: "10px 20px", borderRadius: 8, border: "1px solid #d1d5db",
                  background: "#fff", fontSize: 13, cursor: "pointer", alignSelf: "flex-start",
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
          Press <strong>Run Experiment</strong> to test minority-class prediction across {totalTests} conditions
        </div>
      )}
    </div>
  );
}
