/* Interactive demos for LC2++ Swiss Editorial Research Page.
 * All numbers match Tables II, III, and V of the IEEE T-RO manuscript verbatim. */
(function () {
  "use strict";

  // ── 1. Live Cross-Modal Localization Demos (4-Tab Video Switcher) ──────────
  const LIVE_DEMOS = {
    kitti: {
      video: "./static/videos/kitti360_c2l.mp4",
      poster: "./static/images/posters/kitti360_c2l.jpg",
      badge: "16:9 Real Drive · 22 Frames",
      stats: [
        { num: "100.0% P", label: "6-DoF pose precision <code>(5 m, 10°)</code> on 263 returned queries of Seq. <code>0009</code> at <code>s ≥ 0.20</code>." },
        { num: "0.177 m / 0.59°", label: "Mean translation and rotation error across accepted C→L poses on Seq. <code>0009</code> (<code>0.219 m</code> on <code>0000</code>)." },
        { num: "+13.0 pp PnP", label: "PnP candidate selection lifts Acc@1@5 m from <strong>54.2%</strong> to <strong>67.2%</strong> (and <strong>39.6% → 66.4%</strong> on <code>0000</code>)." }
      ],
      caption:
        "<strong>KITTI-360 Seq. <code>0009</code> (Camera → LiDAR, LoRA):</strong> Driving through urban Karlsruhe with single rectified RGB queries against a full-sequence range-only single-scan LiDAR map (15 px EDT fill). Stage-2 MINIMA-RoMa + P3P-RANSAC routinely rescues Rank-2–10 retrieval errors to sub-20 cm accuracy while refusing ambiguous frames below <code>s = 0.20</code>."
    },
    vivid: {
      video: "./static/videos/vivid_l2c.mp4",
      poster: "./static/images/posters/vivid_l2c.jpg",
      badge: "16:9 Cross-Session · 16 Frames",
      stats: [
        { num: "79.5% +PnP", label: "L→C Acc@1@5 m on cross-session <code>campus_val1 → campus_day1</code> (up from <strong>57.5%</strong> retrieval)." },
        { num: "90.6% / 95.0%", label: "Verified L→C keyframe precision at <code>&lt;5 m / &lt;25 m</code> under <code>s ≥ 0.20</code> across separate driving sessions." },
        { num: "0 DB Depth", label: "Direction-aware lifting back-projects <strong>query-side</strong> LiDAR depth against a pure RGB database map." }
      ],
      caption:
        "<strong>VIVID++ Cross-Session <code>campus_val1 → campus_day1</code> (LiDAR → Camera, LoRA):</strong> Reversing the cross-modal direction without requiring depth maps on the database side. The query LiDAR scan provides both the normalized disparity appearance and the 3D metric coordinates matched against database RGB images."
    },
    spring: {
      video: "./static/videos/boreas_spring.mp4",
      poster: "./static/images/posters/boreas_spring.jpg",
      badge: "16:9 Cross-Season · 9 Frames",
      stats: [
        { num: "94.4% Pose P", label: "6-DoF precision <code>(5 m, 10°)</code> on Spring C→L returns (<code>93.1–97.1%</code> across all four seasons)." },
        { num: "5-Month Shift", label: "April queries with raindrops and new foliage localized against a 1,997-keyframe November winter map." },
        { num: "4.29 m Spacing", label: "Subsampled Boreas map spacing allows PnP to recover sub-meter poses even from keyframes beyond 5 m." }
      ],
      caption:
        "<strong>Boreas Cross-Season (Nov Map → Spring Query, C→L LoRA):</strong> Testing an unseen 128-beam Alpha Prime LiDAR and 5 MP camera in Toronto. Despite raindrops on the windshield and seasonal appearance change, static road and building structure lets P3P-RANSAC rescue lower-ranked candidates (e.g., Rank #3–#7 → #1)."
    },
    winter: {
      video: "./static/videos/boreas_winter.mp4",
      poster: "./static/images/posters/boreas_winter.jpg",
      badge: "16:9 Safe Rejection · 7 Frames",
      stats: [
        { num: "93.1% / 100%", label: "Winter 6-DoF precision <code>(5 m, 10°)</code> on returned LoRA poses: <strong>93.1%</strong> C→L (29 ret.) and <strong>100%</strong> L→C (4 ret.)." },
        { num: "171 / 200 Refused", label: "Ambiguous heavy-snowfall queries cleanly fall below <code>s = 0.20</code>, preventing false poses from entering SLAM." },
        { num: "Honest Limit", label: "Airborne snow corrupts query LiDAR scans directly, explaining why Winter L→C drops more steeply than C→L." }
      ],
      caption:
        "<strong>Boreas Winter Snowstorm (Nov Map → Jan Query, Safe Rejection):</strong> Under heavy snowfall, reduced visibility and snow clutter degrade both retrieval and dense correspondences. Rather than emitting catastrophic false-positive poses, LC2++ refuses low-support hypotheses (<code>s &lt; 0.20</code>) while retaining high precision on surviving queries."
    }
  };

  function initLiveDemos() {
    const tabs = document.querySelectorAll("[data-live-demo]");
    const video = document.getElementById("live-demo-video");
    const badge = document.getElementById("live-demo-badge");
    const statsEl = document.getElementById("live-demo-stats");
    const capEl = document.getElementById("live-demo-caption");
    if (!video || !tabs.length) return;

    function selectDemo(key) {
      const d = LIVE_DEMOS[key];
      if (!d) return;
      tabs.forEach((b) => b.classList.toggle("is-active", b.dataset.liveDemo === key));
      badge.textContent = d.badge;
      statsEl.innerHTML = d.stats
        .map((s) => `<div class="stat-item"><div class="stat-num">${s.num}</div><div class="stat-label">${s.label}</div></div>`)
        .join("");
      capEl.innerHTML = d.caption;
      video.pause();
      video.poster = d.poster;
      const src = video.querySelector("source");
      if (src) src.src = d.video;
      else video.src = d.video;
      video.load();
      video.play().catch(() => {});
    }

    tabs.forEach((btn) => btn.addEventListener("click", () => selectDemo(btn.dataset.liveDemo)));
  }

  // ── 2. Lab 1: Verification Threshold Operating Curve (Table III exact) ────
  const THRESH_STEPS = ["0.00", "0.10", "0.20", "0.30", "0.40"];
  const TABLE3_DATA = {
    lora: {
      "0.00": [
        { name: "KITTI-360 0000", nv: 422, n: 422, p: 68.7, r: 68.7, f1: 68.7 },
        { name: "KITTI-360 0009", nv: 530, n: 530, p: 69.4, r: 69.4, f1: 69.4 },
        { name: "VIVID campus_val1", nv: 200, n: 200, p: 71.5, r: 71.5, f1: 71.5 },
        { name: "VIVID campus_day2", nv: 200, n: 200, p: 78.0, r: 78.0, f1: 78.0 },
        { name: "VIVID city_val1", nv: 200, n: 200, p: 38.0, r: 38.0, f1: 38.0 },
        { name: "VIVID city_val2", nv: 200, n: 200, p: 9.0, r: 9.0, f1: 9.0 }
      ],
      "0.10": [
        { name: "KITTI-360 0000", nv: 422, n: 315, p: 87.6, r: 65.4, f1: 74.9 },
        { name: "KITTI-360 0009", nv: 530, n: 392, p: 91.1, r: 67.4, f1: 77.4 },
        { name: "VIVID campus_val1", nv: 200, n: 200, p: 71.5, r: 71.5, f1: 71.5 },
        { name: "VIVID campus_day2", nv: 200, n: 200, p: 78.0, r: 78.0, f1: 78.0 },
        { name: "VIVID city_val1", nv: 200, n: 199, p: 38.2, r: 38.0, f1: 38.1 },
        { name: "VIVID city_val2", nv: 200, n: 200, p: 9.0, r: 9.0, f1: 9.0 }
      ],
      "0.20": [
        { name: "KITTI-360 0000", nv: 422, n: 207, p: 99.5, r: 48.8, f1: 65.5 },
        { name: "KITTI-360 0009", nv: 530, n: 263, p: 100.0, r: 49.6, f1: 66.3 },
        { name: "VIVID campus_val1", nv: 200, n: 137, p: 87.6, r: 60.0, f1: 71.2 },
        { name: "VIVID campus_day2", nv: 200, n: 154, p: 87.0, r: 67.0, f1: 75.7 },
        { name: "VIVID city_val1", nv: 200, n: 84, p: 57.1, r: 24.0, f1: 33.8 },
        { name: "VIVID city_val2", nv: 200, n: 88, p: 15.9, r: 7.0, f1: 9.7 }
      ],
      "0.30": [
        { name: "KITTI-360 0000", nv: 422, n: 118, p: 100.0, r: 28.0, f1: 43.7 },
        { name: "KITTI-360 0009", nv: 530, n: 168, p: 100.0, r: 31.7, f1: 48.1 },
        { name: "VIVID campus_val1", nv: 200, n: 69, p: 98.6, r: 34.0, f1: 50.6 },
        { name: "VIVID campus_day2", nv: 200, n: 77, p: 98.7, r: 38.0, f1: 54.9 },
        { name: "VIVID city_val1", nv: 200, n: 9, p: 88.9, r: 4.0, f1: 7.7 },
        { name: "VIVID city_val2", nv: 200, n: 10, p: 40.0, r: 2.0, f1: 3.8 }
      ],
      "0.40": [
        { name: "KITTI-360 0000", nv: 422, n: 42, p: 100.0, r: 10.0, f1: 18.1 },
        { name: "KITTI-360 0009", nv: 530, n: 72, p: 100.0, r: 13.6, f1: 23.9 },
        { name: "VIVID campus_val1", nv: 200, n: 22, p: 100.0, r: 11.0, f1: 19.8 },
        { name: "VIVID campus_day2", nv: 200, n: 27, p: 100.0, r: 13.5, f1: 23.8 },
        { name: "VIVID city_val1", nv: 200, n: 2, p: 100.0, r: 1.0, f1: 2.0 },
        { name: "VIVID city_val2", nv: 200, n: 0, p: null, r: 0.0, f1: null }
      ]
    },
    zs: {
      "0.00": [
        { name: "KITTI-360 0000", nv: 422, n: 422, p: 26.8, r: 26.8, f1: 26.8 },
        { name: "KITTI-360 0009", nv: 530, n: 530, p: 24.2, r: 24.2, f1: 24.2 },
        { name: "VIVID campus_val1", nv: 200, n: 200, p: 28.0, r: 28.0, f1: 28.0 },
        { name: "VIVID campus_day2", nv: 200, n: 200, p: 29.0, r: 29.0, f1: 29.0 },
        { name: "VIVID city_val1", nv: 200, n: 200, p: 6.5, r: 6.5, f1: 6.5 },
        { name: "VIVID city_val2", nv: 200, n: 200, p: 1.0, r: 1.0, f1: 1.0 }
      ],
      "0.10": [
        { name: "KITTI-360 0000", nv: 422, n: 199, p: 51.8, r: 24.4, f1: 33.2 },
        { name: "KITTI-360 0009", nv: 530, n: 208, p: 57.2, r: 22.5, f1: 32.2 },
        { name: "VIVID campus_val1", nv: 200, n: 196, p: 28.6, r: 28.0, f1: 28.3 },
        { name: "VIVID campus_day2", nv: 200, n: 191, p: 30.4, r: 29.0, f1: 29.7 },
        { name: "VIVID city_val1", nv: 200, n: 196, p: 6.6, r: 6.5, f1: 6.6 },
        { name: "VIVID city_val2", nv: 200, n: 200, p: 1.0, r: 1.0, f1: 1.0 }
      ],
      "0.20": [
        { name: "KITTI-360 0000", nv: 422, n: 71, p: 100.0, r: 16.8, f1: 28.8 },
        { name: "KITTI-360 0009", nv: 530, n: 77, p: 100.0, r: 14.5, f1: 25.4 },
        { name: "VIVID campus_val1", nv: 200, n: 59, p: 83.1, r: 24.5, f1: 37.8 },
        { name: "VIVID campus_day2", nv: 200, n: 82, p: 57.3, r: 23.5, f1: 33.3 },
        { name: "VIVID city_val1", nv: 200, n: 39, p: 23.1, r: 4.5, f1: 7.5 },
        { name: "VIVID city_val2", nv: 200, n: 89, p: 2.2, r: 1.0, f1: 1.4 }
      ],
      "0.30": [
        { name: "KITTI-360 0000", nv: 422, n: 38, p: 100.0, r: 9.0, f1: 16.5 },
        { name: "KITTI-360 0009", nv: 530, n: 48, p: 100.0, r: 9.1, f1: 16.6 },
        { name: "VIVID campus_val1", nv: 200, n: 22, p: 95.5, r: 10.5, f1: 18.9 },
        { name: "VIVID campus_day2", nv: 200, n: 27, p: 100.0, r: 13.5, f1: 23.8 },
        { name: "VIVID city_val1", nv: 200, n: 2, p: 0.0, r: 0.0, f1: 0.0 },
        { name: "VIVID city_val2", nv: 200, n: 3, p: 0.0, r: 0.0, f1: 0.0 }
      ],
      "0.40": [
        { name: "KITTI-360 0000", nv: 422, n: 11, p: 100.0, r: 2.6, f1: 5.1 },
        { name: "KITTI-360 0009", nv: 530, n: 22, p: 100.0, r: 4.2, f1: 8.0 },
        { name: "VIVID campus_val1", nv: 200, n: 9, p: 100.0, r: 4.5, f1: 8.6 },
        { name: "VIVID campus_day2", nv: 200, n: 8, p: 100.0, r: 4.0, f1: 7.7 },
        { name: "VIVID city_val1", nv: 200, n: 1, p: 0.0, r: 0.0, f1: 0.0 },
        { name: "VIVID city_val2", nv: 200, n: 0, p: null, r: 0.0, f1: null }
      ]
    }
  };

  function initThresholdLab() {
    const barsEl = document.getElementById("thresh-bars");
    const slider = document.getElementById("thresh-slider");
    const valEl = document.getElementById("thresh-val");
    const readout = document.getElementById("thresh-readout");
    const modeBtns = document.querySelectorAll("[data-thresh-mode]");
    if (!barsEl || !slider) return;

    let mode = "lora";

    function render() {
      const sKey = THRESH_STEPS[parseInt(slider.value, 10)] || "0.20";
      valEl.textContent = sKey;
      const rows = TABLE3_DATA[mode][sKey];
      barsEl.innerHTML = rows
        .map((r) => {
          const pW = r.p === null ? 0 : r.p;
          const pTxt = r.p === null ? "—" : `${r.p.toFixed(1)}%`;
          return `
            <div class="thresh-row">
              <div class="stage-name">${r.name}</div>
              <div class="thresh-dual">
                <div class="stage-bar-track"><div class="stage-bar-fill" style="width:${pW}%;background:#007288;"></div></div>
                <div class="stage-bar-track"><div class="stage-bar-fill" style="width:${r.r}%;background:#64748b;"></div></div>
              </div>
              <div class="stage-vals"><strong>P ${pTxt}</strong> &middot; R ${r.r.toFixed(1)}% &middot; #${r.n}</div>
            </div>`;
        })
        .join("");

      const modeLabel = mode === "lora" ? "LoRA" : "Zero-shot (VLAD-tm)";
      if (sKey === "0.00") {
        readout.innerHTML = `<strong>${modeLabel} at $s_{\\min}=0.00$ (no rejection):</strong> Every query is returned (precision equals all-query pose recall). False positives from wrong Top-10 candidates remain unfiltered.`;
      } else if (sKey === "0.20") {
        readout.innerHTML = `<strong>${modeLabel} at paper operating point $s_{\\min}=0.20$:</strong> On <em>KITTI-360</em>, precision climbs to <strong>${mode === "lora" ? "99.5–100%" : "100%"}</strong> with decimeter mean error (<code>0.177–0.219 m</code>). On <em>VIVID++</em> campus routes, LoRA maintains <strong>87.0–87.6%</strong> precision at <strong>60–67%</strong> coverage.`;
      } else if (sKey === "0.30") {
        readout.innerHTML = `<strong>${modeLabel} at strict $s_{\\min}=0.30$:</strong> Near-zero false positives across KITTI-360 (<strong>100%</strong>) and VIVID++ campus (<strong>95.5–100%</strong>) — ideal for safety-critical pose-graph loop-closure priors.`;
      } else if (sKey === "0.40") {
        readout.innerHTML = `<strong>${modeLabel} at $s_{\\min}=0.40$:</strong> Reaches <strong>100%</strong> precision on KITTI-360 and VIVID++ campus, trading recall down to <code>10–14%</code> (LoRA) or <code>2.6–4.5%</code> (zero-shot).`;
      } else {
        readout.innerHTML = `<strong>${modeLabel} at $s_{\\min}=0.10$:</strong> Maximizes $F_{1,v}$ on KITTI-360 (<code>74.9–77.4%</code> LoRA), keeping high recall when a robust PGO backend (e.g., GNC/PCM) handles residual outliers.`;
      }
      if (window.renderMathInElement) {
        window.renderMathInElement(readout, { delimiters: [{ left: "$", right: "$", display: false }], throwOnError: false });
      }
    }

    modeBtns.forEach((b) =>
      b.addEventListener("click", () => {
        mode = b.dataset.threshMode;
        modeBtns.forEach((x) => {
          x.classList.toggle("is-dark", x.dataset.threshMode === mode);
          x.classList.toggle("is-light", x.dataset.threshMode !== mode);
        });
        render();
      })
    );
    slider.addEventListener("input", render);
    render();
  }

  // ── 3. Lab 2: Retrieval -> +PnP -> +Verif Stage Breakdown (Tables II & V) ─
  const STAGE_DATA = {
    "c2l-lora": [
      { name: "KITTI-360 0000", retr: 39.6, pnp: 66.4, verif: 99.0 },
      { name: "KITTI-360 0003", retr: 7.3, pnp: 17.1, verif: 100.0 },
      { name: "KITTI-360 0007", retr: 26.7, pnp: 69.0, verif: 95.2 },
      { name: "KITTI-360 0009", retr: 54.2, pnp: 67.2, verif: 98.9 },
      { name: "KITTI-360 0010", retr: 21.3, pnp: 47.5, verif: 100.0 },
      { name: "VIVID campus_val1", retr: 57.0, pnp: 63.0, verif: 91.3 },
      { name: "VIVID campus_day2", retr: 65.0, pnp: 73.0, verif: 92.2 },
      { name: "VIVID city_val1", retr: 28.5, pnp: 34.5, verif: 88.9 },
      { name: "VIVID city_val2", retr: 4.5, pnp: 6.5, verif: 30.0 },
      { name: "Boreas Spring", retr: 24.5, pnp: 39.0, verif: 86.1, pose: 94.4 },
      { name: "Boreas Summer", retr: 22.0, pnp: 35.0, verif: 85.3, pose: 97.1 },
      { name: "Boreas Fall", retr: 25.0, pnp: 39.5, verif: 87.1, pose: 93.5 },
      { name: "Boreas Winter", retr: 17.0, pnp: 32.0, verif: 79.3, pose: 93.1 }
    ],
    "l2c-lora": [
      { name: "KITTI-360 0000", retr: 24.4, pnp: 51.2, verif: 99.3 },
      { name: "KITTI-360 0003", retr: 4.9, pnp: 36.6, verif: 100.0 },
      { name: "KITTI-360 0007", retr: 2.6, pnp: 14.7, verif: 85.7 },
      { name: "KITTI-360 0009", retr: 43.0, pnp: 61.1, verif: 99.6 },
      { name: "KITTI-360 0010", retr: 20.5, pnp: 55.7, verif: 100.0 },
      { name: "VIVID campus_val1", retr: 57.5, pnp: 79.5, verif: 90.6 },
      { name: "VIVID campus_day2", retr: 56.0, pnp: 74.5, verif: 89.3 },
      { name: "VIVID city_val1", retr: 24.5, pnp: 41.0, verif: 61.2 },
      { name: "VIVID city_val2", retr: 24.5, pnp: 39.0, verif: 63.0 },
      { name: "Boreas Spring", retr: 23.5, pnp: 50.0, verif: 85.2, pose: 88.9 },
      { name: "Boreas Summer", retr: 21.5, pnp: 40.5, verif: 91.7, pose: 95.8 },
      { name: "Boreas Fall", retr: 30.0, pnp: 42.5, verif: 90.9, pose: 90.9 },
      { name: "Boreas Winter", retr: 3.5, pnp: 10.0, verif: 100.0, pose: 100.0 }
    ],
    "c2l-zs": [
      { name: "KITTI-360 0000", retr: 7.8, pnp: 23.7, verif: 98.6 },
      { name: "KITTI-360 0003", retr: 12.2, pnp: 31.7, verif: 100.0 },
      { name: "KITTI-360 0007", retr: 6.0, pnp: 18.1, verif: 45.8 },
      { name: "KITTI-360 0009", retr: 8.1, pnp: 23.0, verif: 98.7 },
      { name: "KITTI-360 0010", retr: 7.4, pnp: 24.6, verif: 100.0 },
      { name: "VIVID campus_val1", retr: 7.0, pnp: 23.5, verif: 90.9 },
      { name: "VIVID campus_day2", retr: 8.0, pnp: 25.0, verif: 100.0 },
      { name: "VIVID city_val1", retr: 2.5, pnp: 6.0, verif: 0.0 },
      { name: "VIVID city_val2", retr: 0.5, pnp: 1.0, verif: 0.0 },
      { name: "Boreas Spring", retr: 0.5, pnp: 5.0, verif: 100.0, pose: 100.0 },
      { name: "Boreas Summer", retr: 2.0, pnp: 9.0, verif: 85.7, pose: 100.0 },
      { name: "Boreas Fall", retr: 1.0, pnp: 5.0, verif: 100.0, pose: 100.0 },
      { name: "Boreas Winter", retr: 2.0, pnp: 11.0, verif: 81.8, pose: 100.0 }
    ],
    "l2c-zs": [
      { name: "KITTI-360 0000", retr: 5.0, pnp: 11.6, verif: 96.7 },
      { name: "KITTI-360 0003", retr: 2.4, pnp: 4.9, verif: 100.0 },
      { name: "KITTI-360 0007", retr: 16.4, pnp: 40.5, verif: 96.9 },
      { name: "KITTI-360 0009", retr: 4.2, pnp: 14.0, verif: 93.5 },
      { name: "KITTI-360 0010", retr: 13.9, pnp: 27.9, verif: 100.0 },
      { name: "VIVID campus_val1", retr: 11.0, pnp: 26.5, verif: 68.1 },
      { name: "VIVID campus_day2", retr: 12.5, pnp: 28.0, verif: 71.6 },
      { name: "VIVID city_val1", retr: 1.5, pnp: 7.5, verif: 26.7 },
      { name: "VIVID city_val2", retr: 2.0, pnp: 6.0, verif: 18.9 },
      { name: "Boreas Spring", retr: 2.5, pnp: 6.5, verif: 100.0, pose: 100.0 },
      { name: "Boreas Summer", retr: 0.5, pnp: 6.5, verif: 100.0, pose: 100.0 },
      { name: "Boreas Fall", retr: 0.5, pnp: 4.0, verif: 100.0, pose: 100.0 },
      { name: "Boreas Winter", retr: 0.0, pnp: 1.5, verif: null, pose: null }
    ]
  };

  function initStageLab() {
    const el = document.getElementById("stage-bars");
    const readout = document.getElementById("stage-readout");
    const dirBtns = document.querySelectorAll("[data-stage-dir]");
    const modeBtns = document.querySelectorAll("[data-stage-mode]");
    if (!el) return;

    let dir = "c2l";
    let mode = "lora";

    function render() {
      const rows = STAGE_DATA[`${dir}-${mode}`];
      el.innerHTML = rows
        .map((r) => {
          const vW = r.verif === null ? 0 : r.verif;
          const vTxt = r.verif === null ? "—" : `${r.verif.toFixed(1)}%`;
          return `
            <div class="stage-row">
              <div class="stage-name">${r.name}</div>
              <div class="stage-bars">
                <div class="stage-bar-track"><div class="stage-bar-fill" style="width:${r.retr}%;background:#94a3b8;"></div></div>
                <div class="stage-bar-track"><div class="stage-bar-fill" style="width:${r.pnp}%;background:#0284c7;"></div></div>
                <div class="stage-bar-track"><div class="stage-bar-fill" style="width:${vW}%;background:#007288;"></div></div>
              </div>
              <div class="stage-vals">${r.retr.toFixed(1)} &rarr; ${r.pnp.toFixed(1)} &rarr; <strong>${vTxt}</strong></div>
            </div>`;
        })
        .join("");

      const dirTxt = dir === "c2l" ? "Camera → LiDAR (C→L)" : "LiDAR → Camera (L→C)";
      const modeTxt = mode === "lora" ? "Depth-branch LoRA" : "Zero-shot (frozen DINOv3 VLAD-tm)";
      readout.innerHTML = `<strong>${dirTxt} · ${modeTxt}:</strong> Bars compare all-query <code>Retr.</code> Acc@1@5 m (gray), all-query <code>+PnP</code> selection Acc@1@5 m (blue), and returned-subset <code>+Verif.</code> keyframe precision at <code>&lt;5 m</code> under <code>s ≥ 0.20</code> (teal). On <em>Boreas</em> (4.29 m median map spacing), 6-DoF <code>(5 m, 10°)</code> pose precision reaches <strong>${mode === "lora" ? "88.9–100% (93.1–97.1% C→L)" : "100% (all 32 returned poses)"}</strong>.`;
    }

    dirBtns.forEach((b) =>
      b.addEventListener("click", () => {
        dir = b.dataset.stageDir;
        dirBtns.forEach((x) => {
          x.classList.toggle("is-dark", x.dataset.stageDir === dir);
          x.classList.toggle("is-light", x.dataset.stageDir !== dir);
        });
        render();
      })
    );
    modeBtns.forEach((b) =>
      b.addEventListener("click", () => {
        mode = b.dataset.stageMode;
        modeBtns.forEach((x) => {
          x.classList.toggle("is-dark", x.dataset.stageMode === mode);
          x.classList.toggle("is-light", x.dataset.stageMode !== mode);
        });
        render();
      })
    );
    render();
  }

  // ── 4. One-Click Copy BibTeX ───────────────────────────────────────────────
  function initCopyBibtex() {
    const btn = document.getElementById("copy-bibtex-btn");
    const pre = document.getElementById("bibtex-code");
    if (!btn || !pre) return;
    btn.addEventListener("click", () => {
      navigator.clipboard.writeText(pre.textContent.trim()).then(() => {
        const span = btn.querySelector("span:last-child");
        if (span) {
          const orig = span.textContent;
          span.textContent = "Copied!";
          setTimeout(() => { span.textContent = orig; }, 1600);
        }
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initLiveDemos();
    initThresholdLab();
    initStageLab();
    initCopyBibtex();
  });
})();
