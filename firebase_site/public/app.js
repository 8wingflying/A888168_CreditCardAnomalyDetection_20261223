let DATA = null;

const CHARTS = [
  {
    id: "01",
    title: "1. 30 個模型 PR-AUC 分組比較",
    file: "charts/01_pr_auc_comparison.png",
    desc: "樹模型集成（CatBoost / ExtraTrees / RandomForest / XGBoost）全面領先；LightGBM 在 SMOTE 下由 0.174 躍升至 0.773（+0.599）。"
  },
  {
    id: "02",
    title: "2. 30 個模型全指標熱力圖",
    file: "charts/02_metrics_heatmap.png",
    desc: "依 PR-AUC 排序檢視 6 大指標：Original 模型在 F1 / Precision / MCC 表現最深最穩，線性模型過採樣則落入高召回低精準區。"
  },
  {
    id: "03",
    title: "3. Original vs SMOTE vs ADASYN 取樣效應",
    file: "charts/03_sampling_impact.png",
    desc: "SMOTE 與 ADASYN 皆把平均 Recall 由 0.741 拉高至 ~0.859，但同時導致平均 Precision 由 0.748 降至 0.421 / 0.263。"
  },
  {
    id: "04",
    title: "4. Top 5 模型 Precision-Recall 與 ROC 曲線",
    file: "charts/04_top5_pr_roc_curves.png",
    desc: "Top 3 Original 模型在 Recall ≤ 0.80 區間維持近 95%–100% Precision；ExtraTrees (SMOTE) 創下全場最高 ROC-AUC（0.9869）。"
  }
];

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function initTabs() {
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.target).classList.add("active");
    });
  });
}

function renderLeaderboard() {
  const checked = [...document.querySelectorAll("input[name='samp']:checked")].map(i => i.value);
  const metric = document.getElementById("metricSelect").value;
  const minPr = parseFloat(document.getElementById("minPrRange").value);
  document.getElementById("minPrVal").textContent = minPr.toFixed(2);

  let rows = DATA.models.filter(m => checked.includes(m.Sampling) && m.PR_AUC >= minPr);
  const asc = metric === "Train_Time_Sec";
  rows.sort((a, b) => asc ? a[metric] - b[metric] : b[metric] - a[metric]);

  document.getElementById("filterCount").textContent = `顯示 ${rows.length} / 30 支模型（依 ${metric} 排序）`;

  // Bar chart
  const maxVal = Math.max(...rows.map(r => r[metric]), metric === "Train_Time_Sec" ? 1 : 1.0);
  const barBox = document.getElementById("barChart");
  barBox.innerHTML = rows.map(r => {
    const pct = Math.min(100, (r[metric] / maxVal) * 100);
    const valStr = metric === "Train_Time_Sec" ? `${r[metric].toFixed(2)}s` : r[metric].toFixed(4);
    return `
      <div class="bar-row">
        <div class="bar-label" title="${r.Algorithm} (${r.Sampling})">${r.Algorithm} <span class="badge ${r.Sampling}">${r.Sampling}</span></div>
        <div class="bar-track"><div class="bar-fill ${r.Sampling}" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="bar-val">${valStr}</div>
      </div>`;
  }).join("") || "<p style='color:#64748b'>無符合篩選條件的模型。</p>";

  // Table
  const tbody = document.getElementById("boardBody");
  tbody.innerHTML = rows.map((r, i) => `
    <tr class="${i < 3 ? 'top-row' : ''}">
      <td>#${r.PR_AUC_Rank}</td>
      <td>${r.Algorithm}</td>
      <td><span class="badge ${r.Sampling}">${r.Sampling}</span></td>
      <td><strong>${r.PR_AUC.toFixed(4)}</strong></td>
      <td>${r.ROC_AUC.toFixed(4)}</td>
      <td>${r.F1.toFixed(4)}</td>
      <td>${r.Precision.toFixed(4)}</td>
      <td>${r.Recall.toFixed(4)}</td>
      <td>${r.MCC.toFixed(4)}</td>
      <td>${r.TP} / ${r.FP} / ${r.FN}</td>
      <td>${r.Train_Time_Sec.toFixed(2)}s</td>
    </tr>`).join("");
}

function initCharts() {
  const sel = document.getElementById("chartSelect");
  sel.innerHTML = CHARTS.map((c, idx) => `<option value="${idx}">${c.title}</option>`).join("");
  const update = () => {
    const c = CHARTS[parseInt(sel.value, 10)];
    document.getElementById("chartCaption").innerHTML = `<strong>圖表重點解讀：</strong>${c.desc}`;
    document.getElementById("chartImg").src = c.file;
  };
  sel.addEventListener("change", update);
  update();
}

function initCodeExplorer() {
  const algos = [...new Set(DATA.models.map(m => m.Algorithm))];
  const aSel = document.getElementById("algoSelect");
  const sSel = document.getElementById("sampSelect");
  aSel.innerHTML = algos.map(a => `<option value="${a}" ${a === "CatBoost" ? "selected" : ""}>${a}</option>`).join("");

  const update = () => {
    const m = DATA.models.find(x => x.Algorithm === aSel.value && x.Sampling === sSel.value);
    if (!m) return;
    document.getElementById("modelTitle").innerHTML =
      `模型 #${String(m.Model_ID).padStart(2, "0")}：<code>${m.Algorithm}</code> × <span class="badge ${m.Sampling}">${m.Sampling}</span>（全場 PR-AUC 第 <strong>${m.PR_AUC_Rank}</strong> 名）`;
    document.getElementById("modelMetrics").innerHTML = `
      <table>
        <thead><tr><th>PR-AUC</th><th>ROC-AUC</th><th>F1</th><th>Precision</th><th>Recall</th><th>MCC</th><th>Accuracy</th><th>TP / FP / FN / TN</th><th>耗時</th></tr></thead>
        <tbody><tr>
          <td><strong>${m.PR_AUC.toFixed(4)}</strong></td><td>${m.ROC_AUC.toFixed(4)}</td><td>${m.F1.toFixed(4)}</td>
          <td>${m.Precision.toFixed(4)}</td><td>${m.Recall.toFixed(4)}</td><td>${m.MCC.toFixed(4)}</td>
          <td>${m.Accuracy.toFixed(5)}</td><td>${m.TP} / ${m.FP} / ${m.FN} / ${m.TN}</td><td>${m.Train_Time_Sec.toFixed(2)}s</td>
        </tr></tbody>
      </table>`;
    document.getElementById("modelDoc").textContent = m.doc_md;
    document.getElementById("modelCode").textContent = m.py_code;
  };

  aSel.addEventListener("change", update);
  sSel.addEventListener("change", update);
  document.getElementById("copyCodeBtn").addEventListener("click", async () => {
    const code = document.getElementById("modelCode").textContent;
    await navigator.clipboard.writeText(code);
    const btn = document.getElementById("copyCodeBtn");
    btn.textContent = "✅ 已複製程式碼";
    setTimeout(() => (btn.textContent = "📋 複製完整程式碼"), 1800);
  });
  update();
}

function renderCostSimulator() {
  const fraudLoss = parseFloat(document.getElementById("fraudLoss").value) || 5000;
  const fpCost = parseFloat(document.getElementById("fpCost").value) || 150;

  const scored = DATA.models.map(m => {
    const totalCost = m.FN * fraudLoss + m.FP * fpCost;
    const saved = m.TP * fraudLoss;
    return { ...m, totalCost, saved };
  }).sort((a, b) => a.totalCost - b.totalCost);

  const best = scored[0];
  const worst = scored[scored.length - 1];
  const noModelCost = 98 * fraudLoss;

  document.getElementById("costSummary").innerHTML = `
    <div class="cost-card" style="border-top:4px solid #059669">
      <h4>🏆 最低風控總成本模型</h4>
      <div><strong>${best.Algorithm}</strong> <span class="badge ${best.Sampling}">${best.Sampling}</span></div>
      <div class="cost-num" style="color:#059669">NT$ ${best.totalCost.toLocaleString()}</div>
      <div style="font-size:0.84rem;color:#475569">漏抓 FN=${best.FN}｜誤報 FP=${best.FP}｜攔截金額 NT$ ${best.saved.toLocaleString()}</div>
    </div>
    <div class="cost-card" style="border-top:4px solid #2563eb">
      <h4>💰 相較「完全不偵測」節省金額</h4>
      <div>無模型總損失（98 筆全漏）：NT$ ${noModelCost.toLocaleString()}</div>
      <div class="cost-num" style="color:#2563eb">NT$ ${(noModelCost - best.totalCost).toLocaleString()}</div>
      <div style="font-size:0.84rem;color:#475569">成本降低率：${(((noModelCost - best.totalCost) / noModelCost) * 100).toFixed(1)}%</div>
    </div>
    <div class="cost-card" style="border-top:4px solid #dc2626">
      <h4>⚠️ 最高總成本（過度誤報警訊）</h4>
      <div><strong>${worst.Algorithm}</strong> <span class="badge ${worst.Sampling}">${worst.Sampling}</span></div>
      <div class="cost-num" style="color:#dc2626">NT$ ${worst.totalCost.toLocaleString()}</div>
      <div style="font-size:0.84rem;color:#475569">雖僅漏抓 FN=${worst.FN}，但誤報高達 FP=${worst.FP.toLocaleString()} 筆</div>
    </div>`;

  document.getElementById("costBody").innerHTML = scored.slice(0, 10).map((m, i) => `
    <tr class="${i === 0 ? 'top-row' : ''}">
      <td>#${i + 1}</td>
      <td>${m.Algorithm}</td>
      <td><span class="badge ${m.Sampling}">${m.Sampling}</span></td>
      <td>${m.TP}</td><td>${m.FP}</td><td>${m.FN}</td>
      <td>NT$ ${(m.FN * fraudLoss).toLocaleString()}</td>
      <td>NT$ ${(m.FP * fpCost).toLocaleString()}</td>
      <td><strong>NT$ ${m.totalCost.toLocaleString()}</strong></td>
    </tr>`).join("");
}

async function boot() {
  initTabs();
  const res = await fetch("data.json");
  DATA = await res.json();

  document.querySelectorAll("input[name='samp']").forEach(el => el.addEventListener("change", renderLeaderboard));
  document.getElementById("metricSelect").addEventListener("change", renderLeaderboard);
  document.getElementById("minPrRange").addEventListener("input", renderLeaderboard);
  document.getElementById("fraudLoss").addEventListener("input", renderCostSimulator);
  document.getElementById("fpCost").addEventListener("input", renderCostSimulator);

  renderLeaderboard();
  initCharts();
  initCodeExplorer();
  renderCostSimulator();
  document.getElementById("reportRaw").textContent = DATA.report_md;
}

boot();