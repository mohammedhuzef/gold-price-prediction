/* Neo-Brutalism Gold Price Prediction Terminal Client */

const state = {
  overview: null,
  chartData: null,
  city: "All India Benchmark (Live)",
  customRate24k: 127800,
  purity: 24,
  unit: "10g",
  timeframe: "1d",
  chartStyle: "line",
  showBands: true,
  capital: 100000,
  scenarioDirty: false,
};

const els = {};

function cacheDom() {
  const ids = [
    "status-pill",
    "header-subtitle",
    "source-label",
    "synced-at",
    "refresh-btn",
    "alert-banner",
    "alert-message",
    "city-select",
    "custom-rate-wrap",
    "custom-rate-input",
    "purity-toggle",
    "unit-toggle",
    "tel-usdinr",
    "tel-bench24",
    "tel-parity",
    "kpi-today-date",
    "kpi-live-price",
    "kpi-today-delta",
    "kpi-unit-label",
    "kpi-next-date",
    "kpi-forecast-price",
    "kpi-forecast-delta",
    "kpi-ratio-pill",
    "kpi-signal-card",
    "kpi-signal-title",
    "kpi-signal-sub",
    "kpi-comex-price",
    "kpi-comex-delta",
    "chart-title",
    "timeframe-toggle",
    "chart-style-toggle",
    "toggle-bands",
    "price-chart",
    "chart-loading",
    "roi-karat-badge",
    "invest-capital",
    "roi-grams",
    "roi-next-val",
    "roi-profit-box",
    "roi-profit",
    "rates-city-badge",
    "wt-10g-24",
    "wt-shift-24",
    "wt-10g-22",
    "wt-shift-22",
    "wt-8g-22",
    "wt-shift-8g",
    "wt-1g-both",
    "metrics-obs",
    "metrics-range",
    "met-mape",
    "met-rmse",
    "met-dir",
    "retail-history-body",
    "reset-scenario-btn",
    "scenario-unit-tag",
    "scenario-form",
    "sc-p1",
    "sc-p2",
    "sc-p3",
    "sc-p7",
    "scenario-result",
    "sc-res-delta",
    "sc-res-price",
    "sc-res-mom",
    "sc-res-ratio",
    "exp-parity",
    "formula-text",
    "formula-sub",
    "mod-r12",
    "mod-r13",
    "mod-r17",
    "mod-rhat",
    "calc-proof",
  ];
  ids.forEach((id) => {
    els[id] = document.getElementById(id);
  });
}

function fmtMoney(val, sym = "₹", decimals = 2) {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return (
    sym +
    Number(val).toLocaleString("en-IN", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    })
  );
}

function fmtSignedMoney(val, sym = "₹") {
  const sign = val >= 0 ? "+" : "-";
  return `${sign}${fmtMoney(Math.abs(val), sym, 2)}`;
}

function fmtSignedPct(val) {
  const sign = val >= 0 ? "+" : "";
  return `${sign}${Number(val).toFixed(2)}%`;
}

function applyDeltaClass(el, value) {
  el.classList.remove("delta-up", "delta-down", "delta-flat");
  if (value > 0.0001) el.classList.add("delta-up");
  else if (value < -0.0001) el.classList.add("delta-down");
  else el.classList.add("delta-flat");
}

function getActiveRates() {
  const ov = state.overview;
  if (!ov) return null;

  const market = ov.market;
  const forecast = ov.daily_forecast;
  const troyOzGrams = ov.constants.troy_ounce_grams || 31.1034768;

  let base24 = Number(market.benchmark_24k_10g);
  let base22 = Number(market.benchmark_22k_10g);

  if (state.city === "__CUSTOM__") {
    base24 = Math.max(1000, Number(state.customRate24k) || base24);
    base22 = base24 * (22 / 24);
  } else if (market.city_rates && market.city_rates[state.city]) {
    base24 = Number(market.city_rates[state.city]["24k_10g"]);
    base22 = Number(market.city_rates[state.city]["22k_10g"]);
  }

  const is24 = state.purity === 24;
  const activeBench10g = is24 ? base24 : base22;
  const rate1g = activeBench10g / 10;
  const rate8g = rate1g * 8;
  const rateOzInr = rate1g * troyOzGrams;

  let currentPriceDisplay = activeBench10g;
  let unitSym = "₹";
  let unitName = `per 10g (${state.purity}K)`;

  if (state.unit === "1g") {
    currentPriceDisplay = rate1g;
    unitName = `per 1g (${state.purity}K)`;
  } else if (state.unit === "8g") {
    currentPriceDisplay = rate8g;
    unitName = `per 8g Pavan (${state.purity}K)`;
  } else if (state.unit === "oz_inr") {
    currentPriceDisplay = rateOzInr;
    unitName = `per Troy Oz (${state.purity}K)`;
  } else if (state.unit === "oz_usd") {
    currentPriceDisplay = is24
      ? Number(market.gold_usd)
      : Number(market.gold_usd) * (22 / 24);
    unitSym = "$";
    unitName = `per Troy Oz USD (${state.purity}K)`;
  }

  const isUsd = state.unit === "oz_usd";
  const predRatio = isUsd
    ? Number(forecast.predicted_ratio_usd ?? forecast.predicted_ratio)
    : Number(forecast.predicted_ratio);
  const r12 = isUsd ? Number(forecast.r12_usd ?? forecast.r12) : Number(forecast.r12);
  const r13 = isUsd ? Number(forecast.r13_usd ?? forecast.r13) : Number(forecast.r13);
  const r17 = isUsd ? Number(forecast.r17_usd ?? forecast.r17) : Number(forecast.r17);
  const predictedPrice = currentPriceDisplay * predRatio;
  const priceChange = predictedPrice - currentPriceDisplay;
  const pctChange =
    currentPriceDisplay > 0 ? (priceChange / currentPriceDisplay) * 100 : 0;

  return {
    base24,
    base22,
    activeBench10g,
    rate1g,
    currentPriceDisplay,
    unitSym,
    unitName,
    isUsd,
    predRatio,
    r12,
    r13,
    r17,
    predictedPrice,
    priceChange,
    pctChange,
  };
}

function populateCities() {
  const cities = Object.keys(state.overview.market.city_rates || {});
  const current = state.city;
  els["city-select"].innerHTML = "";

  cities.forEach((city) => {
    const opt = document.createElement("option");
    opt.value = city;
    opt.textContent = city;
    els["city-select"].appendChild(opt);
  });

  const customOpt = document.createElement("option");
  customOpt.value = "__CUSTOM__";
  customOpt.textContent = "Custom Rate (Type Any Price)";
  els["city-select"].appendChild(customOpt);

  if (current === "__CUSTOM__" || cities.includes(current)) {
    els["city-select"].value = current;
  } else {
    state.city = cities[0] || "All India Benchmark (Live)";
    els["city-select"].value = state.city;
  }
}

function renderBanner() {
  const ov = state.overview;
  const ch = state.chartData;
  const messages = [];

  if (ov?.daily_forecast?.using_local_fallback) {
    messages.push(
      `Live COMEX feed unavailable — forecasting from latest local CSV point (${ov.daily_forecast.today_str}).`
    );
  }
  if (ch?.fallback_used && state.timeframe !== "1d") {
    messages.push("Intraday feed unavailable — displaying daily timeframe fallback.");
  }

  if (messages.length > 0) {
    els["alert-message"].textContent = messages.join(" ");
    els["alert-banner"].classList.remove("hidden");
  } else {
    els["alert-banner"].classList.add("hidden");
  }
}

function renderAllViews() {
  if (!state.overview) return;
  const ov = state.overview;
  const market = ov.market;
  const forecast = ov.daily_forecast;
  const modelInfo = ov.model_info;
  const rates = getActiveRates();
  const cityLabel =
    state.city === "__CUSTOM__" ? "Custom Rate (India)" : state.city;

  // Header
  els["status-pill"].textContent = market.status.toUpperCase();
  els["status-pill"].className = "nb-tag nb-tag-mint";
  els["source-label"].textContent = market.source_label;
  els["synced-at"].textContent = `Synced ${ov.synced_at}`;
  els["header-subtitle"].textContent =
    `Live rates for ${cityLabel} · ${state.purity}K purity · Ridge Momentum ML next-day forecasting.`;

  // Telemetry strip
  els["tel-usdinr"].textContent = `₹${Number(market.usd_inr).toFixed(2)}`;
  els["tel-bench24"].textContent = fmtMoney(rates.base24, "₹", 0);
  els["tel-parity"].textContent = `+${Number(market.india_parity_pct ?? 17.64).toFixed(1)}%`;

  // KPI 1: Live Price
  const activeTodayPct =
    rates.unitSym === "$"
      ? Number(market.gold_usd_pct_change)
      : Number(market.today_pct_change);
  const todayShift = rates.currentPriceDisplay * (activeTodayPct / 100);

  els["kpi-today-date"].textContent = rates.isUsd
    ? forecast.today_str
    : (forecast.indian_today_str || forecast.today_str);
  els["kpi-live-price"].textContent = fmtMoney(
    rates.currentPriceDisplay,
    rates.unitSym,
    2
  );
  els["kpi-unit-label"].textContent = rates.unitName;
  if (Math.abs(activeTodayPct) < 0.0001) {
    const prevPct = Number(market.last_active_pct_change ?? 0);
    const prevDate = market.last_active_date || "";
    if (!rates.isUsd && Math.abs(prevPct) >= 0.01 && prevDate) {
      els["kpi-today-delta"].textContent = `0.00% TODAY · PREV ${fmtSignedPct(prevPct)}`;
      applyDeltaClass(els["kpi-today-delta"], prevPct);
    } else {
      els["kpi-today-delta"].textContent = "0.00% TODAY";
      applyDeltaClass(els["kpi-today-delta"], 0);
    }
  } else {
    els["kpi-today-delta"].textContent = `${fmtSignedMoney(
      todayShift,
      rates.unitSym
    )} (${fmtSignedPct(activeTodayPct)})`;
    applyDeltaClass(els["kpi-today-delta"], activeTodayPct);
  }

  // KPI 2: Forecast
  els["kpi-next-date"].textContent = rates.isUsd
    ? forecast.next_day_str
    : (forecast.indian_next_day_str || forecast.next_day_str);
  els["kpi-forecast-price"].textContent = fmtMoney(
    rates.predictedPrice,
    rates.unitSym,
    2
  );
  els["kpi-forecast-delta"].textContent = `${fmtSignedMoney(
    rates.priceChange,
    rates.unitSym
  )} (${fmtSignedPct(rates.pctChange)})`;
  applyDeltaClass(els["kpi-forecast-delta"], rates.pctChange);
  els["kpi-ratio-pill"].textContent = `R̂ = ${rates.predRatio.toFixed(6)}`;

  // KPI 3: Signal (calibrated to Ridge daily return distribution: +/-0.05%)
  const sigCard = els["kpi-signal-card"];
  sigCard.classList.remove("kpi-card-mint", "kpi-card-coral", "kpi-card-amber");
  if (rates.pctChange >= 0.05) {
    sigCard.classList.add("kpi-card-mint");
    els["kpi-signal-title"].textContent = "BULLISH";
    els["kpi-signal-sub"].textContent = "Buy / Accumulate · Positive expected drift (>= +0.05%)";
  } else if (rates.pctChange <= -0.05) {
    sigCard.classList.add("kpi-card-coral");
    els["kpi-signal-title"].textContent = "BEARISH";
    els["kpi-signal-sub"].textContent = "Take Profit / Wait · Negative expected drift (<= -0.05%)";
  } else {
    sigCard.classList.add("kpi-card-amber");
    els["kpi-signal-title"].textContent = "NEUTRAL";
    els["kpi-signal-sub"].textContent = "Consolidation / Hold · Flat expected band (+/-0.05%)";
  }

  // KPI 4: COMEX
  els["kpi-comex-price"].textContent = `${fmtMoney(market.gold_usd, "$", 2)} / oz`;
  els["kpi-comex-delta"].textContent = `${fmtSignedPct(
    market.gold_usd_pct_change
  )} 24H`;
  applyDeltaClass(els["kpi-comex-delta"], market.gold_usd_pct_change);

  // ROI Simulator
  els["roi-karat-badge"].textContent = `${state.purity}K`;
  const capital = Math.max(1000, Number(state.capital) || 100000);
  const gramsBought = capital / rates.rate1g;
  const projectedNextVal = gramsBought * (rates.rate1g * rates.predRatio);
  const expectedProfit = projectedNextVal - capital;

  els["roi-grams"].textContent = `${gramsBought.toFixed(2)} g`;
  els["roi-next-val"].textContent = fmtMoney(projectedNextVal, "₹", 2);
  els["roi-profit"].textContent = `${fmtSignedMoney(
    expectedProfit,
    "₹"
  )} (${fmtSignedPct(rates.pctChange)})`;
  els["roi-profit-box"].classList.toggle("is-loss", expectedProfit < 0);

  // Verified Weights Table
  els["rates-city-badge"].textContent =
    state.city === "__CUSTOM__" ? "CUSTOM" : state.city.toUpperCase();
  const shiftLabel =
    Math.abs(market.today_pct_change) < 0.0001
      ? "0.00%"
      : fmtSignedPct(market.today_pct_change);

  els["wt-10g-24"].textContent = fmtMoney(rates.base24, "₹", 2);
  els["wt-10g-22"].textContent = fmtMoney(rates.base22, "₹", 2);
  els["wt-8g-22"].textContent = fmtMoney((rates.base22 / 10) * 8, "₹", 2);
  els["wt-1g-both"].textContent = `${fmtMoney(rates.base24 / 10, "₹", 2)} / ${fmtMoney(
    rates.base22 / 10,
    "₹",
    2
  )}`;
  els["wt-shift-24"].textContent = shiftLabel;
  els["wt-shift-22"].textContent = shiftLabel;
  els["wt-shift-8g"].textContent = shiftLabel;

  // Holdout Metrics
  const met = modelInfo.metrics;
  if (met) {
    els["metrics-obs"].textContent = `${met.test_observations} holdout days`;
    els["metrics-range"].textContent = met.date_range || "2013–Present";
    els["met-mape"].textContent = `${Number(met.mape_percent).toFixed(2)}%`;
    const metSym = met.currency === "INR" ? "₹" : "$";
    els["met-rmse"].textContent = fmtMoney(Number(met.rmse), metSym, 2);
    els["met-dir"].textContent = `${Number(
      met.directional_accuracy_percent
    ).toFixed(1)}%`;
  }

  // 10-Day Verified GoodReturns Retail History
  const histRows = market.retail_history_10d || [];
  if (histRows.length > 0) {
    els["retail-history-body"].innerHTML = histRows
      .map((row) => {
        const sh = Number(row.shift_24k_10g || 0);
        const pct = Number(row.pct_change || 0);
        const cls = sh > 0 ? "shift-up" : sh < 0 ? "shift-down" : "muted";
        const shText =
          sh === 0 ? "0 (0.00%)" : `${fmtSignedMoney(sh, "₹")} (${fmtSignedPct(pct)})`;
        return `<tr>
          <td class="mono">${row.date}</td>
          <td class="mono bold">${fmtMoney(row.rate_24k_10g, "₹", 0)}</td>
          <td class="mono">${fmtMoney(row.rate_22k_10g, "₹", 0)}</td>
          <td class="mono ${cls}">${shText}</td>
        </tr>`;
      })
      .join("");
  } else {
    els["retail-history-body"].innerHTML =
      '<tr><td colspan="4" class="muted">Live GoodReturns history unavailable (using COMEX-INR calibration).</td></tr>';
  }

  // Scenario Defaults (only overwrite if user hasn't edited inputs manually)
  els["scenario-unit-tag"].textContent = rates.unitName;
  if (!state.scenarioDirty) {
    seedScenarioInputs(rates);
  }

  // Under the hood
  els["exp-parity"].textContent = `+${Number(market.india_parity_pct ?? 16.06).toFixed(1)}%`;
  const b0 = Number(modelInfo.intercept);
  const [b1, b2, b3] = modelInfo.coefficients.map(Number);
  const gbrW = Number(modelInfo.gbr_weight ?? 0);
  const fmtCoef = (v) => `${v >= 0 ? "+" : "-"}${Math.abs(v).toFixed(6)}`;
  const ridgeExpr = `${b0.toFixed(6)} ${fmtCoef(b1)}×ratio_1_2 ${fmtCoef(b2)}×ratio_1_3 ${fmtCoef(b3)}×ratio_1_7`;
  if (gbrW > 0) {
    const rw = (1 - gbrW).toFixed(2);
    const gw = gbrW.toFixed(2);
    els["formula-text"].textContent = `R̂ = ${rw}×(${ridgeExpr}) + ${gw}×GBR_depth2(lags)`;
    els["formula-sub"].textContent = `Blend (${Math.round((1 - gbrW) * 100)}% Ridge + ${Math.round(gbrW * 100)}% GBR) · Tomorrow = Today × R̂`;
  } else {
    els["formula-text"].textContent = `R̂ = ${ridgeExpr}`;
    els["formula-sub"].textContent = "Predicted Tomorrow = Today's Price × R̂";
  }

  els["mod-r12"].textContent = `${rates.r12.toFixed(4)} (${fmtSignedPct(
    (rates.r12 - 1) * 100
  )})`;
  els["mod-r13"].textContent = `${rates.r13.toFixed(4)} (${fmtSignedPct(
    (rates.r13 - 1) * 100
  )})`;
  els["mod-r17"].textContent = `${rates.r17.toFixed(4)} (${fmtSignedPct(
    (rates.r17 - 1) * 100
  )})`;
  els["mod-rhat"].textContent = rates.predRatio.toFixed(6);

  els["calc-proof"].textContent =
    `${fmtMoney(rates.currentPriceDisplay, rates.unitSym, 2)} × ${rates.predRatio.toFixed(
      6
    )} = ${fmtMoney(rates.predictedPrice, rates.unitSym, 2)} (${fmtSignedPct(
      rates.pctChange
    )})`;

  renderBanner();
  renderChart();
}

function seedScenarioInputs(rates) {
  const p1 = rates.currentPriceDisplay;
  const p2 = rates.r12 > 0 ? p1 / rates.r12 : p1 * 0.998;
  const p3 = rates.r13 > 0 ? p1 / rates.r13 : p1 * 0.995;
  const p7 = rates.r17 > 0 ? p1 / rates.r17 : p1 * 0.99;

  els["sc-p1"].value = p1.toFixed(2);
  els["sc-p2"].value = p2.toFixed(2);
  els["sc-p3"].value = p3.toFixed(2);
  els["sc-p7"].value = p7.toFixed(2);
}

function renderChart() {
  if (!state.chartData || !state.overview || typeof Plotly === "undefined") {
    return;
  }

  const ch = state.chartData;
  const rates = getActiveRates();
  const useUsdSeries = rates.isUsd;
  const rawOpen = useUsdSeries ? ch.open : (ch.open_inr || ch.open);
  const rawHigh = useUsdSeries ? ch.high : (ch.high_inr || ch.high);
  const rawLow = useUsdSeries ? ch.low : (ch.low_inr || ch.low);
  const rawClose = useUsdSeries ? ch.close : (ch.close_inr || ch.close);
  const rawPred = useUsdSeries ? ch.predicted : (ch.predicted_inr || ch.predicted);
  const latestRaw = useUsdSeries
    ? ch.latest_close_raw
    : (ch.latest_close_inr || ch.latest_close_raw);
  const futureRaw = useUsdSeries
    ? ch.future_close_raw
    : (ch.future_close_inr || ch.future_close_raw);

  const scaleFactor = latestRaw > 0 ? rates.currentPriceDisplay / latestRaw : 1;

  const open = rawOpen.map((v) => v * scaleFactor);
  const high = rawHigh.map((v) => v * scaleFactor);
  const low = rawLow.map((v) => v * scaleFactor);
  const close = rawClose.map((v) => v * scaleFactor);
  const predicted = rawPred.map((v) => (v === null ? null : v * scaleFactor));

  const lastDt = ch.timestamps[ch.timestamps.length - 1];
  const lastPrice = close[close.length - 1];
  const futureDt = ch.future_dt;
  const futureVal = futureRaw * scaleFactor;
  const sym = rates.unitSym;

  els["chart-title"].textContent = `PRICE TREND & ML FORECAST (${rates.unitName.toUpperCase()})`;

  const traces = [];

  if (state.chartStyle === "candle") {
    traces.push({
      type: "candlestick",
      x: ch.timestamps,
      open,
      high,
      low,
      close,
      name: "Actual OHLC",
      increasing: {
        line: { color: "#000000", width: 1.5 },
        fillcolor: "#16A34A",
      },
      decreasing: {
        line: { color: "#000000", width: 1.5 },
        fillcolor: "#DC2626",
      },
    });
  } else {
    traces.push({
      type: "scatter",
      mode: "lines+markers",
      x: ch.timestamps,
      y: close,
      name: "Actual Price",
      line: { color: "#0A0A0A", width: 3 },
      marker: { size: 5, color: "#0A0A0A" },
      hovertemplate: `Actual: ${sym}%{y:,.2f}<extra></extra>`,
    });

    const predX = [];
    const predY = [];
    ch.timestamps.forEach((t, idx) => {
      if (predicted[idx] !== null) {
        predX.push(t);
        predY.push(predicted[idx]);
      }
    });

    if (predX.length > 0) {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: predX,
        y: predY,
        name: "ML Model Tracking",
        line: { color: "#EA580C", width: 2.2, dash: "dot" },
        hovertemplate: `ML Tracking: ${sym}%{y:,.2f}<extra></extra>`,
      });
    }
  }

  const liveLabelDate = rates.isUsd
    ? ch.today_str
    : (state.overview.daily_forecast.indian_today_str || ch.today_str);
  const targetLabelText =
    ch.timeframe === "1d"
      ? `Forecast Target (${rates.isUsd ? ch.next_day_str : (state.overview.daily_forecast.indian_next_day_str || ch.next_day_str)})`
      : ch.target_label;

  // Forecast target segment
  traces.push({
    type: "scatter",
    mode: "lines+markers",
    x: [lastDt, futureDt],
    y: [lastPrice, futureVal],
    name: targetLabelText,
    line: { color: "#0A0A0A", width: 3, dash: "dash" },
    marker: {
      size: [7, 15],
      symbol: ["circle", "star"],
      color: ["#0A0A0A", "#FFD600"],
      line: { color: "#000000", width: 2 },
    },
    hovertemplate: `Target: ${sym}%{y:,.2f}<extra></extra>`,
  });

  const shapes = [];
  const annotations = [
    {
      x: futureDt,
      y: futureVal,
      text: `<b>${targetLabelText}</b><br>${fmtMoney(futureVal, sym, 2)} (${fmtSignedPct(
        rates.pctChange
      )})`,
      showarrow: true,
      arrowhead: 2,
      arrowsize: 1.1,
      arrowwidth: 2,
      arrowcolor: "#000000",
      ax: -24,
      ay: -52,
      bgcolor: "#FFD600",
      bordercolor: "#000000",
      borderwidth: 2,
      borderpad: 6,
      font: { family: "JetBrains Mono, monospace", color: "#000000", size: 11 },
    },
    {
      x: lastDt,
      y: lastPrice,
      text: `<b>LIVE (${liveLabelDate})</b><br>${fmtMoney(lastPrice, sym, 2)}`,
      showarrow: true,
      arrowhead: 2,
      arrowsize: 1.1,
      arrowwidth: 2,
      arrowcolor: "#000000",
      ax: -36,
      ay: 48,
      bgcolor: "#FFFFFF",
      bordercolor: "#000000",
      borderwidth: 2,
      borderpad: 6,
      font: { family: "JetBrains Mono, monospace", color: "#000000", size: 11 },
    },
  ];

  if (state.showBands) {
    const bandPct = Math.max(Math.abs(rates.pctChange), 0.5) / 100;
    const upside = lastPrice * (1 + bandPct);
    const downside = lastPrice * (1 - bandPct);

    shapes.push(
      {
        type: "line",
        xref: "paper",
        x0: 0,
        x1: 1,
        yref: "y",
        y0: upside,
        y1: upside,
        line: { color: "#15803D", width: 1.8, dash: "dot" },
      },
      {
        type: "line",
        xref: "paper",
        x0: 0,
        x1: 1,
        yref: "y",
        y0: downside,
        y1: downside,
        line: { color: "#B91C1C", width: 1.8, dash: "dot" },
      }
    );

    annotations.push(
      {
        xref: "paper",
        x: 0.01,
        xanchor: "left",
        yref: "y",
        y: upside,
        yanchor: "bottom",
        text: `TAKE-PROFIT TARGET: ${fmtMoney(upside, sym, 2)}`,
        showarrow: false,
        bgcolor: "#A7F3D0",
        bordercolor: "#000000",
        borderwidth: 1.5,
        borderpad: 3,
        font: { family: "JetBrains Mono, monospace", color: "#065F46", size: 10 },
      },
      {
        xref: "paper",
        x: 0.01,
        xanchor: "left",
        yref: "y",
        y: downside,
        yanchor: "top",
        text: `SUPPORT / STOP-LOSS: ${fmtMoney(downside, sym, 2)}`,
        showarrow: false,
        bgcolor: "#FECDD3",
        bordercolor: "#000000",
        borderwidth: 1.5,
        borderpad: 3,
        font: { family: "JetBrains Mono, monospace", color: "#9F1239", size: 10 },
      }
    );
  }

  const xaxis = {
    title: { text: "DATE / TIME", font: { family: "Space Grotesk, sans-serif", size: 12, color: "#0A0A0A" } },
    showgrid: true,
    gridcolor: "#E7E1CF",
    linecolor: "#000000",
    linewidth: 2,
    mirror: true,
    rangeslider: { visible: false },
    tickfont: { family: "JetBrains Mono, monospace", size: 11, color: "#0A0A0A" },
  };
  if (ch.timeframe === "1d") {
    xaxis.rangebreaks = [{ bounds: ["sat", "mon"] }];
  }

  const layout = {
    paper_bgcolor: "#FFFFFF",
    plot_bgcolor: "#FFFDF5",
    font: { family: "Inter, sans-serif", color: "#0A0A0A" },
    hovermode: "x unified",
    hoverlabel: {
      bgcolor: "#0A0A0A",
      bordercolor: "#FFD600",
      font: { family: "JetBrains Mono, monospace", color: "#FFFFFF", size: 12 },
    },
    margin: { l: 90, r: 40, t: 54, b: 56 },
    legend: {
      orientation: "h",
      yanchor: "bottom",
      y: 1.03,
      xanchor: "left",
      x: 0,
      bgcolor: "#FFFDF5",
      bordercolor: "#000000",
      borderwidth: 1.5,
      font: { family: "JetBrains Mono, monospace", size: 11 },
    },
    xaxis,
    yaxis: {
      title: {
        text: `PRICE (${sym})`,
        standoff: 12,
        font: { family: "Space Grotesk, sans-serif", size: 12, color: "#0A0A0A" },
      },
      tickprefix: sym,
      tickformat: ",.0f",
      showgrid: true,
      gridcolor: "#E7E1CF",
      linecolor: "#000000",
      linewidth: 2,
      mirror: true,
      tickfont: { family: "JetBrains Mono, monospace", size: 11, color: "#0A0A0A" },
    },
    shapes,
    annotations,
  };

  Plotly.react(els["price-chart"], traces, layout, {
    responsive: true,
    displayModeBar: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d"],
  });
}

async function fetchOverview(refresh = false) {
  const url = refresh ? "/api/overview?refresh=1" : "/api/overview";
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || "Failed to load market overview");
  }
  state.overview = await res.json();
  state.customRate24k = Number(state.overview.market.benchmark_24k_10g);
  els["custom-rate-input"].value = Math.round(state.customRate24k);
  populateCities();
}

async function fetchChart(timeframe, refresh = false) {
  els["chart-loading"].classList.remove("hidden");
  try {
    const params = new URLSearchParams({ timeframe });
    if (refresh) params.set("refresh", "1");
    const res = await fetch(`/api/chart?${params.toString()}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || "Failed to load chart series");
    }
    state.chartData = await res.json();
  } finally {
    els["chart-loading"].classList.add("hidden");
  }
}

async function loadInitial(refresh = false) {
  els["refresh-btn"].disabled = true;
  els["refresh-btn"].classList.add("spinning");
  try {
    await fetchOverview(refresh);
    await fetchChart(state.timeframe, false);
    renderAllViews();
  } catch (err) {
    els["status-pill"].textContent = "FEED ERROR";
    els["status-pill"].className = "nb-tag nb-tag-coral";
    els["alert-message"].textContent = err.message;
    els["alert-banner"].classList.remove("hidden");
  } finally {
    els["refresh-btn"].disabled = false;
    els["refresh-btn"].classList.remove("spinning");
  }
}

function bindEvents() {
  els["refresh-btn"].addEventListener("click", () => {
    state.scenarioDirty = false;
    loadInitial(true);
  });

  els["city-select"].addEventListener("change", (e) => {
    state.city = e.target.value;
    const isCustom = state.city === "__CUSTOM__";
    els["custom-rate-wrap"].classList.toggle("hidden", !isCustom);
    state.scenarioDirty = false;
    renderAllViews();
  });

  els["custom-rate-input"].addEventListener("input", (e) => {
    const val = Number(e.target.value);
    if (val >= 1000) {
      state.customRate24k = val;
      state.scenarioDirty = false;
      renderAllViews();
    }
  });

  els["purity-toggle"].addEventListener("click", (e) => {
    const btn = e.target.closest("[data-purity]");
    if (!btn) return;
    state.purity = Number(btn.dataset.purity);
    els["purity-toggle"]
      .querySelectorAll(".seg-btn")
      .forEach((b) => b.classList.toggle("active", b === btn));
    state.scenarioDirty = false;
    renderAllViews();
  });

  els["unit-toggle"].addEventListener("click", (e) => {
    const btn = e.target.closest("[data-unit]");
    if (!btn) return;
    state.unit = btn.dataset.unit;
    els["unit-toggle"]
      .querySelectorAll(".seg-btn")
      .forEach((b) => b.classList.toggle("active", b === btn));
    state.scenarioDirty = false;
    els["scenario-result"].classList.add("hidden");
    renderAllViews();
  });

  els["timeframe-toggle"].addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-tf]");
    if (!btn || btn.dataset.tf === state.timeframe) return;
    state.timeframe = btn.dataset.tf;
    els["timeframe-toggle"]
      .querySelectorAll(".seg-btn")
      .forEach((b) => b.classList.toggle("active", b === btn));
    try {
      await fetchChart(state.timeframe, false);
      renderBanner();
      renderChart();
    } catch (err) {
      els["alert-message"].textContent = err.message;
      els["alert-banner"].classList.remove("hidden");
    }
  });

  els["chart-style-toggle"].addEventListener("click", (e) => {
    const btn = e.target.closest("[data-style]");
    if (!btn) return;
    state.chartStyle = btn.dataset.style;
    els["chart-style-toggle"]
      .querySelectorAll(".seg-btn")
      .forEach((b) => b.classList.toggle("active", b === btn));
    renderChart();
  });

  els["toggle-bands"].addEventListener("change", (e) => {
    state.showBands = e.target.checked;
    renderChart();
  });

  els["invest-capital"].addEventListener("input", (e) => {
    const val = Number(e.target.value);
    if (val >= 1000) {
      state.capital = val;
      document.querySelectorAll(".preset-btn").forEach((b) => {
        b.classList.toggle("active", Number(b.dataset.amount) === val);
      });
      renderAllViews();
    }
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const amt = Number(btn.dataset.amount);
      state.capital = amt;
      els["invest-capital"].value = amt;
      document.querySelectorAll(".preset-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      renderAllViews();
    });
  });

  ["sc-p1", "sc-p2", "sc-p3", "sc-p7"].forEach((id) => {
    els[id].addEventListener("input", () => {
      state.scenarioDirty = true;
    });
  });

  els["reset-scenario-btn"].addEventListener("click", () => {
    if (!state.overview) return;
    state.scenarioDirty = false;
    seedScenarioInputs(getActiveRates());
    els["scenario-result"].classList.add("hidden");
  });

  els["scenario-form"].addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      p1: Number(els["sc-p1"].value),
      p2: Number(els["sc-p2"].value),
      p3: Number(els["sc-p3"].value),
      p7: Number(els["sc-p7"].value),
    };
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Prediction failed");
      }
      const rates = getActiveRates();
      const sym = rates ? rates.unitSym : "₹";

      els["sc-res-price"].textContent = fmtMoney(data.predicted_price, sym, 2);
      els["sc-res-delta"].textContent = `${fmtSignedMoney(data.diff, sym)} (${fmtSignedPct(
        data.pct_change
      )})`;
      applyDeltaClass(els["sc-res-delta"], data.pct_change);
      els["sc-res-mom"].textContent = fmtSignedPct(data.momentum_1d_pct);
      els["sc-res-ratio"].textContent = Number(data.predicted_ratio).toFixed(6);
      els["scenario-result"].classList.remove("hidden");
    } catch (err) {
      els["alert-message"].textContent = err.message;
      els["alert-banner"].classList.remove("hidden");
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  cacheDom();
  bindEvents();
  loadInitial(false);
});
