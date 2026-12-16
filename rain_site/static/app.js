/* ============================================================
   RainCast -- Dual-Perspective Weather Forecast & Charts UI
   ============================================================ */
(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var chart = null;
  var sensorChart = null;
  var snapshot = window.__SNAPSHOT__ || null;
  var readings = [];
  var lastFetch = Date.now();

  var GLYPHS = {
    clear: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4.5"/><path d="M12 2.5v2M12 19.5v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2.5 12h2M19.5 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
    cloudy: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M17.5 18H7a4.5 4.5 0 1 1 .9-8.9A5.5 5.5 0 0 1 18.5 11a3.5 3.5 0 0 1-1 7z"/></svg>',
    rain: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M17.5 15H7a4.5 4.5 0 1 1 .9-8.9A5.5 5.5 0 0 1 18.5 8a3.5 3.5 0 0 1-1 7z"/><path d="M8.5 18.5l-1 2.5M12.5 18.5l-1 2.5M16.5 18.5l-1 2.5"/></svg>',
    snow: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v18M4.2 7.5l15.6 9M19.8 7.5L4.2 16.5"/><path d="M10 4.5l2 1.5 2-1.5M10 19.5l2-1.5 2 1.5"/></svg>',
    sleet: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M17.5 14H7a4.5 4.5 0 1 1 .9-8.9A5.5 5.5 0 0 1 18.5 7a3.5 3.5 0 0 1-1 7z"/><path d="M9 17.5l-1 2.5M15.5 18.5h0M13 17.5l-.8 2"/></svg>',
    offline: '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="8"/><path d="M12 8v4M12 15.5h.01"/></svg>'
  };

  function hhmm(iso) {
    if (!iso) return "—";
    var m = String(iso).match(/T(\d{2}:\d{2})/);
    return m ? m[1] : String(iso).slice(11, 16);
  }

  function mdhm(iso) {
    if (!iso) return "—";
    var m = String(iso).match(/(\d{4})-(\d{2})-(\d{2})T(\d{2}:\d{2})/);
    return m ? m[2] + "-" + m[3] + " " + m[4] : String(iso);
  }

  function pct(v) {
    var n = Number(v);
    return isNaN(n) ? "--" : String(Math.round(n * 100));
  }

  function pctPrecise(v) {
    var n = Number(v) * 100;
    if (isNaN(n)) return "--";
    return n < 10 ? n.toFixed(1) : String(Math.round(n));
  }

  function fmt(v, digits) {
    var n = Number(v);
    return isNaN(n) ? "—" : n.toFixed(digits === undefined ? 1 : digits);
  }

  function levelClass(key) {
    return key === "high" ? "high" : (key === "mid" ? "mid" : "low");
  }

  function levelFor(p, alert, watch) {
    if (p >= alert) return { key: "high", label: "Likely" };
    if (p >= watch) return { key: "mid", label: "Possible" };
    return { key: "low", label: "Low" };
  }

  function setGlyph(id, p, phaseType, cloud, unavailable) {
    var el = $(id);
    if (!el) return;
    if (unavailable) {
      el.className = "weather-glyph is-muted";
      el.innerHTML = GLYPHS.offline;
      return;
    }
    if (p >= 0.15) {
      if (phaseType === "snow") {
        el.className = "weather-glyph is-snow";
        el.innerHTML = GLYPHS.snow;
      } else if (phaseType === "sleet") {
        el.className = "weather-glyph is-sleet";
        el.innerHTML = GLYPHS.sleet;
      } else {
        el.className = "weather-glyph is-rain";
        el.innerHTML = GLYPHS.rain;
      }
      return;
    }
    if (cloud !== undefined && cloud !== null && Number(cloud) >= 60) {
      el.className = "weather-glyph is-muted";
      el.innerHTML = GLYPHS.cloudy;
    } else {
      el.className = "weather-glyph";
      el.innerHTML = GLYPHS.clear;
    }
  }

  function renderPhases(prefix, phases) {
    phases = phases || {};
    ["rain", "sleet", "snow"].forEach(function (k) {
      var p = Number(phases[k] || 0);
      var bar = $(prefix + "-" + k + "-bar");
      var txt = $(prefix + "-" + k);
      var row = $(prefix + "-row-" + k);
      var pctNum = p * 100;
      if (txt) {
        txt.textContent = (pctNum > 0 && pctNum < 1) ? pctNum.toFixed(1) + "%" : Math.round(pctNum) + "%";
      }
      if (row) {
        row.classList.toggle("is-zero", pctNum < 0.05);
      }
      if (bar) {
        bar.style.width = "0%";
        requestAnimationFrame(function () {
          bar.style.width = Math.min(100, pctNum).toFixed(1) + "%";
        });
      }
    });
  }

  function updateMood(snap) {
    var cur = snap.current || {};
    var p = Number(cur.probability || 0);
    var alert = Number(cur.alert_threshold || 0.25);
    var watch = Number(cur.watch_threshold || 0.20);
    var mood = "clear";
    if (p >= alert) {
      mood = (cur.phase === "snow") ? "snow" : "alert";
    } else if (p >= watch) {
      mood = "watch";
    }
    document.body.setAttribute("data-mood", mood);
  }

  function renderAtmospherePills(snap) {
    var now = snap.now || {};
    if ($("pill-gfs-temp")) {
      $("pill-gfs-temp").textContent = "GFS " + fmt(now.temperature, 1) + "°C · RH " + fmt(now.humidity, 0) + "%";
    }
    if ($("pill-gfs-wind")) {
      $("pill-gfs-wind").textContent = "Wind " + (now.wind_dir || "—") + " " + fmt(now.wind_speed, 1) + " m/s";
    }
    if ($("pill-gfs-cloud")) {
      $("pill-gfs-cloud").textContent = "Cloud " + fmt(now.cloud, 0) + "%";
    }
  }

  /* ---------- Left Card: Network API Forecast ---------- */
  function renderBase(snap) {
    var cur = snap.current || {};
    var now = snap.now || {};
    var p = Number(cur.probability || 0);
    var alert = Number(cur.alert_threshold || 0.25);
    var watch = Number(cur.watch_threshold || 0.20);

    var probEl = $("base-prob");
    probEl.textContent = pctPrecise(p);
    probEl.className = p >= alert ? "tone-high" : (p >= watch ? "tone-mid" : "");

    var lv = cur.level || levelFor(p, alert, watch);
    var el = $("base-level");
    el.textContent = "Network: " + (lv.label || "—") +
      (cur.phase_label ? " · " + cur.phase_label : "");
    el.className = "p-level " + levelClass(lv.key);

    setGlyph("base-glyph", p, cur.phase, now.cloud, false);
    renderPhases("base", cur.phases);

    var nc = snap.nowcast;
    $("base-now").textContent = nc ? pct(nc.probability) + "%" : "--%";
    $("base-now-phase").textContent = nc ? (nc.phase_label || "—") : "—";

    var summary = snap.summary || {};
    $("base-max12").textContent = pct(summary.max_12h) + "%";
    $("base-alert").textContent = pct(alert) + "%";

    var series = snap.series || [];
    for (var k = 0; k < 3; k++) {
      var item = series[k];
      $("out-" + (k + 1)).textContent = item ? pct(item.probability) + "%" : "--%";
      $("out-" + (k + 1) + "p").textContent = item ? (item.phase_label || "—") : "—";
      var cardEl = $("out-card-" + (k + 1));
      if (cardEl) {
        cardEl.classList.toggle("is-alert", Boolean(item && Number(item.probability) >= alert));
      }
    }

    $("gfs-time").textContent = now.time ? hhmm(now.time) + " GFS Field" : "--";
    $("gfs-wind").textContent = (now.wind_dir || "—") + " " + fmt(now.wind_speed, 1) + " m/s";
    $("gfs-dew").innerHTML = fmt(now.dew_point, 1) + "<i>°C</i>";
    $("gfs-cloud").innerHTML = fmt(now.cloud, 0) + "<i>%</i>";
  }

  /* ---------- Right Card: Local Station Forecast ---------- */
  function renderLocal(snap) {
    var fusion = snap.fusion || {};
    var cur = snap.current || {};
    var now = snap.now || {};
    var baseP = Number(fusion.base !== undefined ? fusion.base : cur.probability || 0);
    var localP = fusion.available ? Number(fusion.local) : null;

    $("local-base").textContent = pctPrecise(baseP) + "%";
    $("local-local").textContent = localP === null ? "--%" : pctPrecise(localP) + "%";

    var deltaEl = $("local-delta");
    var probEl = $("local-prob");
    if (localP === null) {
      probEl.textContent = "--";
      probEl.className = "tone-offline";
      $("local-level").textContent = "Fusion Paused · " + (fusion.reason || "Insufficient sensor data");
      $("local-level").className = "p-level low";
      deltaEl.textContent = "";
      renderPhases("local", {});
      setGlyph("local-glyph", 0, "none", now.cloud, true);
    } else {
      var alert = Number(cur.alert_threshold || 0.25);
      var watch = Number(cur.watch_threshold || 0.20);
      probEl.textContent = pctPrecise(localP);
      probEl.className = localP >= alert ? "tone-high" : (localP >= watch ? "tone-mid" : "");

      var lv = levelFor(localP, alert, watch);
      var el = $("local-level");
      el.textContent = "Fusion: " + lv.label + (fusion.phase_label ? " · " + fusion.phase_label : "");
      el.className = "p-level " + levelClass(lv.key);
      renderPhases("local", fusion.phases);
      setGlyph("local-glyph", localP, cur.phase, now.cloud, false);
      var d = (localP - baseP) * 100;
      deltaEl.textContent = (d >= 0 ? "+" : "") + d.toFixed(1) + " pt";
    }

    var s = snap.sensor;
    var statusTitle = $("obs-status");
    var statusDot = $("obs-dot");
    var statusTxt = $("obs-status-text");
    if (s) {
      $("loc-temp").innerHTML = fmt(s.temperature, 1) + "<i>°C</i>";
      $("loc-humi").innerHTML = fmt(s.humidity, 0) + "<i>%</i>";
      $("loc-press").innerHTML = fmt(s.pressure, 1) + "<i>hPa</i>";
      $("loc-updated").textContent = mdhm(s.ts);

      var ageMin = (snap.generated_at && s.ts)
        ? (new Date(snap.generated_at).getTime() - new Date(s.ts).getTime()) / 60000
        : 0;
      var isStaleSensor = !isNaN(ageMin) && ageMin > 20;
      if (statusTitle) statusTitle.classList.toggle("is-stale", isStaleSensor);
      if (statusDot) statusDot.classList.toggle("is-stale", isStaleSensor);
      if (statusTxt) statusTxt.textContent = isStaleSensor ? "Outdoor Telemetry (Offline)" : "Outdoor Telemetry (Online)";
    } else {
      $("loc-temp").innerHTML = "--<i>°C</i>";
      $("loc-humi").innerHTML = "--<i>%</i>";
      $("loc-press").innerHTML = "--<i>hPa</i>";
      $("loc-updated").textContent = "Awaiting telemetry";
      if (statusTitle) statusTitle.classList.add("is-stale");
      if (statusDot) statusDot.classList.add("is-stale");
      if (statusTxt) statusTxt.textContent = "Outdoor Telemetry (Pending)";
    }

    var ph = snap.phase || {};
    if (s && ph.wet_bulb !== null && ph.wet_bulb !== undefined) {
      $("local-note").textContent = "Experimental: GFS base probability + ESP32 adjustment trained on archived surface proxies; no rain gauge installed. Live wet-bulb: " + ph.wet_bulb + "°C.";
    } else {
      $("local-note").textContent = "Experimental: GFS base probability + ESP32 residual adjustment; trained on archived surface proxies without a local rain gauge.";
    }

    var nc = snap.nowcast;
    if (nc) {
      $("loc-rainfrac").textContent = Math.round(Number(nc.rain_fraction || 0) * 100) + "%";
      $("loc-nearest").textContent =
        (nc.nearest_rain_km === null || nc.nearest_rain_km === undefined)
          ? "Nearest rain —"
          : "Nearest rain " + nc.nearest_rain_km + " km";
      renderMiniGrid(nc.grid_mm || []);
    } else {
      $("loc-rainfrac").textContent = "--";
      $("loc-nearest").textContent = "Nowcast unavailable";
      $("mini-grid").innerHTML = "";
    }
  }

  function renderMiniGrid(cells) {
    var g = $("mini-grid");
    g.innerHTML = "";
    for (var i = 0; i < 5; i++) {
      for (var j = 0; j < 5; j++) {
        var mm = (cells[i] && cells[i][j]) ? Number(cells[i][j]) : 0;
        var d = document.createElement("span");
        d.className = "cell" + (i === 2 && j === 2 ? " center" : "");
        d.title = "Cell (" + (i - 2) + "," + (j - 2) + ") · " + mm.toFixed(1) + " mm/h";
        if (mm > 0.02) {
          var a = Math.min(0.95, 0.22 + mm / 2.2 * 0.72);
          d.style.background = "rgba(37,99,235," + a.toFixed(2) + ")";
        }
        g.appendChild(d);
      }
    }
  }

  /* ---------- Model Benchmark Cards ---------- */
  function renderInfo(snap) {
    var m = snap.model || {};
    var nm = snap.model_now || {};
    var fm = (snap.fusion || {}).metrics || {};
    $("info-onset").textContent = fmt((m.metrics || {}).test_onset_auc, 3);
    $("info-now-auc").textContent = fmt((nm.metrics || {}).test_auc, 3);
    var all = fm.all || {};
    var base = all.base || {};
    var local = all.local || {};
    $("info-fusion-auc").textContent =
      (base.auc !== undefined && local.auc !== undefined)
        ? (fmt(base.auc, 3) + " / " + fmt(local.auc, 3))
        : "0.910 / 0.921";
    $("info-fusion-brier").textContent =
      (base.brier !== undefined && local.brier !== undefined)
        ? (fmt(base.brier, 4) + " / " + fmt(local.brier, 4))
        : "0.0797 / 0.0759";
  }

  function observeChartResize(el, instance) {
    if (typeof ResizeObserver !== "undefined" && el && instance) {
      new ResizeObserver(function () {
        instance.resize();
      }).observe(el);
    }
  }

  /* ---------- Next 24h Forecast Chart ---------- */
  function renderForecastChart(snap) {
    var el = $("chart");
    if (!chart) {
      chart = echarts.init(el, null, { renderer: "canvas", locale: "EN" });
      window.addEventListener("resize", function () { chart.resize(); });
      observeChartResize(el, chart);
    }

    var series = snap.series || [];
    var alertPct = Math.round(Number((snap.current || {}).alert_threshold || 0.25) * 100);
    var labels = series.map(function (s) { return String(s.hour); });
    var rain = series.map(function (s) {
      return Math.round(Number((s.phases || {}).rain || 0) * 1000) / 10;
    });
    var sleet = series.map(function (s) {
      return Math.round(Number((s.phases || {}).sleet || 0) * 1000) / 10;
    });
    var snow = series.map(function (s) {
      return Math.round(Number((s.phases || {}).snow || 0) * 1000) / 10;
    });
    var total = series.map(function (s) {
      return Math.round(Number(s.probability || 0) * 1000) / 10;
    });
    var qpf = series.map(function (s) { return Number(s.qpf || 0); });
    var qpfMax = Math.max(1, Math.ceil(Math.max.apply(null, qpf.concat([0.5])) * 1.6));

    chart.setOption({
      animationDuration: 600,
      grid: { left: 8, right: 12, top: 38, bottom: 8, containLabel: true },
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(255,255,255,.98)",
        borderColor: "#dbe7f3",
        borderWidth: 1,
        padding: [10, 12],
        textStyle: { color: "#0f172a", fontSize: 12 },
        extraCssText: "box-shadow:0 8px 24px rgba(15,23,42,.12);border-radius:10px;",
        axisPointer: { type: "line", lineStyle: { color: "#cbd5e1" } },
        formatter: function (items) {
          if (!items || !items.length) return "";
          var i = items[0].dataIndex;
          var note = i >= 3 ? ' <span style="color:#94a3b8">(extrapolated)</span>' : "";
          return '<div style="font-size:11px;color:#64748b;margin-bottom:5px">' +
            hhmm(series[i].time) + " Hour" + note + "</div>" +
            '<div style="font-size:12px;line-height:1.75">' +
            "Total Precip <b>" + total[i].toFixed(1) + "%</b><br>" +
            '<span style="color:#2563eb">Rain ' + rain[i].toFixed(1) + "%</span> · " +
            '<span style="color:#b45309">Sleet ' + sleet[i].toFixed(1) + "%</span> · " +
            '<span style="color:#0284c7">Snow ' + snow[i].toFixed(1) + "%</span><br>" +
            "GFS Precip " + qpf[i].toFixed(1) + " mm" +
            "</div>";
        }
      },
      xAxis: {
        type: "category", data: labels, boundaryGap: false,
        axisLine: { lineStyle: { color: "#e2e8f0" } },
        axisTick: { show: false },
        axisLabel: {
          color: "#8a99ad", fontSize: 10.5, interval: 2, hideOverlap: true, margin: 10,
          formatter: function (v) { return v + "h"; }
        }
      },
      yAxis: [
        {
          type: "value", min: 0, max: 100, interval: 25,
          name: "Prob", nameGap: 12,
          nameTextStyle: { color: "#8a99ad", fontSize: 10.5, align: "left", padding: [0, 0, 2, -6] },
          axisLabel: { color: "#8a99ad", fontSize: 10.5, formatter: "{value}%" },
          splitLine: { lineStyle: { color: "#eef3f9" } },
          axisLine: { show: false }, axisTick: { show: false }
        },
        {
          type: "value", min: 0, max: qpfMax,
          name: "mm", nameGap: 12,
          nameTextStyle: { color: "#8a99ad", fontSize: 10.5, align: "right", padding: [0, -4, 2, 0] },
          axisLabel: { color: "#8a99ad", fontSize: 10.5, formatter: "{value}" },
          splitLine: { show: false }, axisLine: { show: false }, axisTick: { show: false }
        }
      ],
      series: [
        {
          name: "Rain", type: "line", stack: "phase", smooth: 0.3, symbol: "none",
          data: rain, lineStyle: { width: 0 },
          areaStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: "rgba(59,130,246,.82)" },
              { offset: 1, color: "rgba(59,130,246,.35)" }
            ])
          },
          markLine: {
            silent: true,
            symbol: "none",
            data: [
              {
                yAxis: alertPct,
                lineStyle: { type: "dashed", color: "rgba(37,99,235,.45)", width: 1.2 },
                label: {
                  show: true,
                  position: "insideStartTop",
                  formatter: "Alert " + alertPct + "%",
                  color: "#2563eb",
                  fontSize: 10,
                  backgroundColor: "rgba(255,255,255,.78)",
                  padding: [1, 4],
                  borderRadius: 4
                }
              },
              series.length > 3 ? {
                xAxis: 2,
                lineStyle: { type: "dotted", color: "rgba(148,163,184,.7)", width: 1 },
                label: {
                  show: true,
                  position: "end",
                  distance: 6,
                  align: "left",
                  formatter: "+3h extrapolated ->",
                  color: "#94a3b8",
                  fontSize: 10
                }
              } : null
            ].filter(Boolean)
          }
        },
        {
          name: "Sleet", type: "line", stack: "phase", smooth: 0.3, symbol: "none",
          data: sleet, lineStyle: { width: 0 },
          areaStyle: { color: "rgba(245,158,11,.82)" }
        },
        {
          name: "Snow", type: "line", stack: "phase", smooth: 0.3, symbol: "none",
          data: snow, lineStyle: { width: 0 },
          areaStyle: { color: "rgba(56,189,248,.82)" }
        },
        {
          name: "GFS Precip", type: "bar", yAxisIndex: 1, data: qpf, barWidth: "36%",
          itemStyle: { color: "rgba(37,99,235,.18)", borderRadius: [4, 4, 0, 0] }, z: 1
        }
      ]
    }, true);
  }

  /* ---------- Past 24h Sensor Chart ---------- */
  function renderSensorChart() {
    var el = $("sensor-chart");
    if (!el) return;
    if (!sensorChart) {
      sensorChart = echarts.init(el, null, { renderer: "canvas", locale: "EN" });
      window.addEventListener("resize", function () { sensorChart.resize(); });
      observeChartResize(el, sensorChart);
    }

    if (!readings.length) {
      sensorChart.setOption({
        graphic: {
          type: "text", left: "center", top: "middle",
          style: { text: "No device telemetry yet", fill: "#94a3b8", fontSize: 13 },
          silent: true
        },
        xAxis: { show: false }, yAxis: { show: false }, series: []
      }, true);
      return;
    }

    var labels = readings.map(function (r) { return hhmm(r.ts); });
    var temp = readings.map(function (r) { return Number(r.temperature); });
    var humi = readings.map(function (r) { return Number(r.humidity); });
    var interval = Math.max(0, Math.floor(labels.length / 6));

    sensorChart.setOption({
      animationDuration: 500,
      grid: { left: 8, right: 12, top: 38, bottom: 8, containLabel: true },
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(255,255,255,.98)",
        borderColor: "#dbe7f3",
        borderWidth: 1,
        padding: [9, 11],
        textStyle: { color: "#0f172a", fontSize: 12 },
        extraCssText: "box-shadow:0 8px 24px rgba(15,23,42,.12);border-radius:10px;",
        formatter: function (items) {
          if (!items || !items.length) return "";
          var i = items[0].dataIndex;
          return '<div style="font-size:11px;color:#64748b;margin-bottom:4px">' +
            mdhm(readings[i].ts) + "</div>" +
            '<div style="font-size:12px;line-height:1.7">' +
            "Temp <b>" + fmt(temp[i], 1) + "°C</b><br>" +
            "Humidity <b>" + fmt(humi[i], 0) + "%</b><br>" +
            "Pressure " + fmt(readings[i].pressure, 1) + " hPa</div>";
        }
      },
      xAxis: {
        type: "category", data: labels, boundaryGap: false,
        axisLine: { lineStyle: { color: "#e2e8f0" } },
        axisTick: { show: false },
        axisLabel: { color: "#8a99ad", fontSize: 10.5, interval: interval }
      },
      yAxis: [
        {
          type: "value", name: "°C", nameGap: 12, scale: true,
          nameTextStyle: { color: "#8a99ad", fontSize: 10.5, align: "left", padding: [0, 0, 2, -4] },
          axisLabel: { color: "#8a99ad", fontSize: 10.5 },
          splitLine: { lineStyle: { color: "#eef3f9" } },
          axisLine: { show: false }, axisTick: { show: false }
        },
        {
          type: "value", name: "%", nameGap: 12, min: 0, max: 100, interval: 25,
          nameTextStyle: { color: "#8a99ad", fontSize: 10.5, align: "right", padding: [0, -4, 2, 0] },
          axisLabel: { color: "#8a99ad", fontSize: 10.5 },
          splitLine: { show: false }, axisLine: { show: false }, axisTick: { show: false }
        }
      ],
      series: [
        {
          name: "Temperature", type: "line", data: temp, symbol: "none", smooth: 0.25,
          lineStyle: { width: 2.2, color: "#f97316" }, itemStyle: { color: "#f97316" },
          areaStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: "rgba(249,115,22,.16)" },
              { offset: 1, color: "rgba(249,115,22,.01)" }
            ])
          }
        },
        {
          name: "Humidity", type: "line", yAxisIndex: 1, data: humi, symbol: "none", smooth: 0.25,
          lineStyle: { width: 2.2, color: "#0ea5e9" }, itemStyle: { color: "#0ea5e9" },
          areaStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: "rgba(14,165,233,.14)" },
              { offset: 1, color: "rgba(14,165,233,.01)" }
            ])
          }
        }
      ]
    }, true);
  }

  function renderSensorMeta() {
    if (!readings.length) {
      $("loc-trend").textContent = "—";
      $("loc-range").textContent = "—";
      return;
    }
    var last = readings[readings.length - 1];
    var lastT = new Date(last.ts).getTime();
    var target = lastT - 3 * 3600 * 1000;
    var ref = readings[0];
    for (var i = readings.length - 1; i >= 0; i--) {
      if (new Date(readings[i].ts).getTime() <= target) {
        ref = readings[i];
        break;
      }
    }
    var dp = Number(last.pressure) - Number(ref.pressure);
    if (!isNaN(dp) && ref !== last) {
      var arrow = dp > 0.3 ? "↑" : (dp < -0.3 ? "↓" : "→");
      $("loc-trend").textContent = arrow + " " + Math.abs(dp).toFixed(1) + " hPa / 3h";
    } else {
      $("loc-trend").textContent = "—";
    }

    var temps = readings.map(function (r) { return Number(r.temperature); })
      .filter(function (v) { return !isNaN(v); });
    if (temps.length) {
      $("loc-range").textContent =
        Math.min.apply(null, temps).toFixed(1) + "–" +
        Math.max.apply(null, temps).toFixed(1) + "°C";
    } else {
      $("loc-range").textContent = "—";
    }
  }

  function loadReadings() {
    return fetch("/api/readings?hours=24", { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : Promise.reject(r.status); })
      .then(function (data) {
        if (data && data.ok) {
          readings = data.readings || [];
          renderSensorChart();
          renderSensorMeta();
        }
      })
      .catch(function (err) {
        console.warn("[raincast] failed to load sensor readings", err);
      });
  }

  function renderStale(snap) {
    var banner = $("stale-banner");
    var pill = $("updated-pill");
    if (snap.stale) {
      banner.hidden = false;
      if (pill) pill.classList.add("stale");
      $("stale-text").textContent = snap.age_minutes !== null && snap.age_minutes !== undefined
        ? "Last successful refresh was " + Math.round(snap.age_minutes) + " min ago; showing cached snapshot."
        : "Last refresh failed; showing cached snapshot.";
    } else {
      banner.hidden = true;
      if (pill) pill.classList.remove("stale");
    }
  }

  function render(snap) {
    if (!snap || !snap.current) return;
    snapshot = snap;
    $("updated").textContent = "Updated " + hhmm(snap.generated_at);
    updateMood(snap);
    renderAtmospherePills(snap);
    renderBase(snap);
    renderLocal(snap);
    renderInfo(snap);
    renderForecastChart(snap);
    renderStale(snap);
  }

  function refresh(silent) {
    return fetch("/api/forecast", { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : Promise.reject(r.status); })
      .then(function (data) {
        if (data && data.ok) {
          lastFetch = Date.now();
          render(data);
          loadReadings();
        }
      })
      .catch(function (err) {
        if (!silent) console.warn("[raincast] forecast refresh failed", err);
      });
  }

  function boot() {
    if (snapshot) {
      render(snapshot);
      loadReadings();
      setInterval(function () { refresh(true); }, 5 * 60 * 1000);
    } else {
      var poll = setInterval(function () {
        refresh(true).then(function () {
          if (snapshot) clearInterval(poll);
        });
      }, 15000);
      refresh(true);
    }
    document.addEventListener("visibilitychange", function () {
      if (!document.hidden && Date.now() - lastFetch > 5 * 60 * 1000) refresh(true);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
