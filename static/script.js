let barChart, pieChart;

/* ---------- Utilidad: fetch que garantiza JSON ---------- */
async function fetchJSON(url, options){
  const res  = await fetch(url, options);
  const ctyp = (res.headers.get("content-type") || "").toLowerCase();
  const text = await res.text();

  // ¿Vino JSON?
  if (ctyp.includes("application/json")) {
    const data = JSON.parse(text);
    if (!res.ok) {
      // si el backend envía {error: "..."} lo mostramos tal cual
      throw new Error(data?.error || `HTTP ${res.status}`);
    }
    return data;
  }

  // No era JSON (probablemente HTML de error). Mostramos snippet.
  const snippet = text.slice(0, 200).replace(/\s+/g, " ");
  throw new Error(`Respuesta no-JSON (${res.status}). Primeros bytes: ${snippet}`);
}

/* ---------- Tabla ---------- */
function renderTable(columns, rows){
  const wrap = document.getElementById("tableWrap");
  const table = document.createElement("table");
  table.className = "table";
  const thead = document.createElement("thead");
  const trh = document.createElement("tr");
  columns.forEach(c => { const th=document.createElement("th"); th.textContent=c; trh.appendChild(th); });
  thead.appendChild(trh);
  const tbody = document.createElement("tbody");
  rows.forEach(r => {
    const tr = document.createElement("tr");
    columns.forEach(c => {
      const td = document.createElement("td");
      td.textContent = String(r[c] ?? "");
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(thead); table.appendChild(tbody);
  wrap.innerHTML = ""; wrap.appendChild(table);
}

/* ---------- Charts ---------- */
function makeBarChart(labels, values){
  const ctx = document.getElementById("barChart").getContext("2d");
  if (barChart) barChart.destroy();
  barChart = new Chart(ctx, {
    type: "bar",
    data: { labels, datasets: [{ label: "Suma", data: values }] },
    options: { responsive:true, maintainAspectRatio:false, scales:{ y:{ beginAtZero:true } } }
  });
}
function makePieChart(labels, percentages){
  const ctx = document.getElementById("pieChart").getContext("2d");
  if (pieChart) pieChart.destroy();
  pieChart = new Chart(ctx, {
    type: "pie",
    data: { labels, datasets: [{ label: "%", data: percentages }] },
    options: {
      responsive:true, maintainAspectRatio:false,
      plugins:{ tooltip:{ callbacks:{ label:(c)=>`${c.label||""}: ${(c.raw||0).toFixed(2)}%` } } }
    }
  });
}

/* ---------- Carga de opciones ---------- */
async function loadOptions(){
  const data = await fetchJSON("/api/options");
  const areaSel = document.getElementById("area");
  const catSel  = document.getElementById("categoria");
  (data.areas||[]).forEach(a => { const opt=document.createElement("option"); opt.value=a; opt.textContent=a; areaSel.appendChild(opt); });
  (data.categorias||[]).forEach(c => { const opt=document.createElement("option"); opt.value=c; opt.textContent=c; catSel.appendChild(opt); });
}

/* ---------- Consulta de métricas ---------- */
async function consultar(){
  const params = new URLSearchParams();
  const start = document.getElementById("start").value;
  const end   = document.getElementById("end").value;
  const area  = document.getElementById("area").value;
  const cat   = document.getElementById("categoria").value;
  if(start) params.set("start", start);
  if(end)   params.set("end", end);
  if(area)  params.set("area", area);
  if(cat)   params.set("categoria", cat);

  const errorEl = document.getElementById("error");
  errorEl.style.display = "none";

  try{
    const data = await fetchJSON(`/api/metrics?${params.toString()}`);

    // KPIs
    document.getElementById("kpis").style.display = "grid";
    document.getElementById("kpiRows").textContent = data?.kpis?.rows ?? 0;
    document.getElementById("kpiCols").textContent = data?.kpis?.columns ?? 0;

    if(data?.category_breakdown){
      document.getElementById("kpiCat").style.display = "block";
      document.getElementById("kpiCatName").textContent = data.category_breakdown.column;
    } else {
      document.getElementById("kpiCat").style.display = "none";
    }

    // Charts
    const ns = data?.numeric_summaries || [];
    makeBarChart(ns.map(x=>x.column), ns.map(x=>x.sum ?? 0));
    if(data?.category_breakdown){
      makePieChart(data.category_breakdown.labels, data.category_breakdown.percentages);
    } else {
      makePieChart([], []);
    }

    // Preview
    document.getElementById("preview").style.display = "block";
    renderTable(data?.columns || [], data?.preview_rows || []);

  }catch(err){
    errorEl.textContent = err.message;
    errorEl.style.display = "block";
  }
}

/* ---------- Recarga de datos desde disco ---------- */
async function reloadData(){
  const errorEl = document.getElementById("error");
  errorEl.style.display = "none";
  try{
    await fetchJSON("/api/reload", { method: "POST" });

    // recargar combos y consultar otra vez
    document.getElementById("area").innerHTML = `<option value="">(Todas)</option>`;
    document.getElementById("categoria").innerHTML = `<option value="">(Todas)</option>`;
    await loadOptions();
    await consultar();
  }catch(err){
    errorEl.textContent = err.message;
    errorEl.style.display = "block";
  }
}

/* ---------- Eventos ---------- */
document.getElementById("btnConsultar").addEventListener("click", consultar);
document.getElementById("btnReload").addEventListener("click", reloadData);
window.addEventListener("DOMContentLoaded", async () => {
  try{
    await loadOptions();
    await consultar();
  }catch(err){
    const errorEl = document.getElementById("error");
    errorEl.textContent = err.message;
    errorEl.style.display = "block";
  }
});
