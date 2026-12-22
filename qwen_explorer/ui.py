"""Browser UI served by the local HTTP server."""

LOGIT_LENS_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Qwen Model Explorer</title>
  <style>
    :root {
      color-scheme: dark;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --bg: #08111b;
      --surface: rgba(16, 27, 41, 0.92);
      --border: #26394d;
      --border-strong: #38516a;
      --text: #edf3fa;
      --muted: #92a5b9;
      --accent: #7ee8cc;
      --accent-strong: #a5f4df;
      --accent-ink: #041710;
      --blue: #58c4ec;
    }
    * { box-sizing: border-box; }
    [hidden] { display: none !important; }
    body {
      min-width: 320px;
      min-height: 100vh;
      margin: 0;
      color: var(--text);
      background:
        radial-gradient(850px 420px at 88% -100px, rgba(50, 132, 121, 0.28), transparent 68%),
        var(--bg);
      -webkit-font-smoothing: antialiased;
    }
    main { width: min(100% - 40px, 1060px); margin: 0 auto; padding: 48px 0 72px; }
    .hero { display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap;
      gap: 18px; margin-bottom: 30px; }
    .eyebrow { margin: 0 0 10px; color: var(--accent); font-size: 0.72rem; font-weight: 750;
      letter-spacing: 0.14em; text-transform: uppercase; }
    h1 { margin: 0; font-size: clamp(2rem, 4.5vw, 2.75rem); line-height: 1.08;
      letter-spacing: -0.035em; font-weight: 750; }
    .subtitle { max-width: 680px; margin: 12px 0 0; color: var(--muted); font-size: 1rem; line-height: 1.6; }
    .runtime-pill { display: inline-flex; align-items: center; gap: 8px; margin-top: 4px; padding: 8px 12px;
      color: #c5d8e9; background: rgba(19, 35, 50, 0.75); border: 1px solid var(--border);
      border-radius: 999px; font-size: 0.8rem; font-weight: 600; white-space: nowrap; }
    .runtime-pill::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--accent);
      box-shadow: 0 0 0 4px rgba(126, 232, 204, 0.12); }
    .tabbar { display: inline-flex; gap: 4px; margin: 0 0 20px; padding: 4px; background: #0d1824;
      border: 1px solid var(--border); border-radius: 13px; }
    .tab-button { min-height: 40px; padding: 0 18px; color: var(--muted); background: transparent;
      border: 1px solid transparent; border-radius: 9px; font-size: 0.92rem; font-weight: 650; }
    .tab-button:hover { color: var(--text); background: rgba(255, 255, 255, 0.04); }
    .tab-button[aria-selected="true"] { color: var(--accent); background: #143433;
      border-color: #275c53; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2); }
    .panel, .layer { background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
      box-shadow: 0 14px 34px rgba(0, 0, 0, 0.12); }
    .panel { padding: 24px; margin: 0 0 18px; }
    .layer { padding: 20px; margin: 12px 0 0; background: rgba(11, 22, 35, 0.75);
      border-radius: 12px; box-shadow: none; }
    .panel > h2, .layer h2 { margin: 0 0 10px; font-size: 1rem; letter-spacing: -0.01em; }
    label { display: block; margin: 0 0 8px; color: #cbd8e6; font-size: 0.86rem; font-weight: 650; }
    textarea, select { color: var(--text); background: #09131f; border: 1px solid var(--border-strong);
      font: inherit; transition: border-color 0.15s, box-shadow 0.15s; }
    textarea { display: block; width: 100%; min-height: 112px; resize: vertical; padding: 14px 16px;
      border-radius: 11px; line-height: 1.55; }
    select { width: 100%; height: 46px; padding: 0 12px; border-radius: 10px; cursor: pointer; }
    textarea:hover, select:hover { border-color: #4c6985; }
    textarea:focus-visible, select:focus-visible, button:focus-visible, input:focus-visible {
      outline: 2px solid var(--accent); outline-offset: 3px; }
    button { font: inherit; cursor: pointer; transition: background-color 0.15s, border-color 0.15s,
      color 0.15s, transform 0.15s, box-shadow 0.15s; }
    .controls { display: grid; grid-template-columns: 112px 220px; align-items: end; gap: 12px;
      margin-top: 20px; }
    .controls > div { min-width: 0; }
    .controls label { width: max-content; margin-bottom: 8px; white-space: nowrap; }
    .controls select {
      width: 112px;
      height: 44px;
      padding: 0 38px 0 14px;
      appearance: none;
      -webkit-appearance: none;
      background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'%3E%3Cpath d='M1 1.5 6 6.5l5-5' fill='none' stroke='%23a9bfd4' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E");
      background-repeat: no-repeat;
      background-position: right 14px center;
      background-size: 12px 8px;
    }
    .controls .primary-button { width: 100%; height: 44px; }
    .primary-button { padding: 0 20px; color: var(--accent-ink); background: var(--accent);
      border: 1px solid transparent; border-radius: 10px; font-size: 0.92rem; font-weight: 750;
      white-space: nowrap; box-shadow: 0 6px 18px rgba(78, 199, 170, 0.15); }
    .primary-button:not(:disabled):hover { background: var(--accent-strong); transform: translateY(-1px);
      box-shadow: 0 8px 20px rgba(78, 199, 170, 0.22); }
    .primary-button:disabled { opacity: 0.55; cursor: wait; }
    .prefix-wrap { margin-top: 16px; }
    .text-input { display: block; width: 100%; height: 46px; padding: 0 14px; color: var(--text);
      background: #09131f; border: 1px solid var(--border-strong); border-radius: 10px; font: inherit;
      transition: border-color 0.15s, box-shadow 0.15s; }
    .text-input:hover { border-color: #4c6985; }
    .field-hint { margin: 8px 0 0; color: var(--muted); font-size: 0.82rem; line-height: 1.5; }
    .form-hint { max-width: 72ch; margin: 16px 0 0; color: var(--muted); font-size: 0.88rem; line-height: 1.6; }
    .hint { margin: 0; color: var(--muted); font-size: 0.9rem; line-height: 1.6; }
    #logit-results > .hint { margin: 0 2px 16px; }
    #lens-status:empty, #generate-status:empty { display: none; }
    #lens-status:not(:empty), #generate-status:not(:empty) { margin-top: 16px; padding: 10px 12px;
      color: #c4d3e2; background: #0c1a27; border: 1px solid var(--border); border-radius: 9px;
      font-size: 0.86rem; line-height: 1.5; }
    #lens-status.error, #generate-status.error { color: #ffadad; background: #28161a; border-color: #61353a; }
    .summary { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 16px; }
    .pill { padding: 7px 12px; color: #c8d7e6; background: #132335; border: 1px solid var(--border);
      border-radius: 999px; font-size: 0.8rem; font-weight: 550; }
    .final-prediction { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 16px; margin: 0 0 18px; padding: 22px 24px; background: linear-gradient(135deg, #122f30, #102332);
      border: 1px solid #2c6256; border-radius: 16px; }
    .final-label { color: #9bdcc8; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.09em;
      text-transform: uppercase; }
    #final-token { margin-top: 6px; color: #f3fff9; font: 700 1.65rem ui-monospace, SFMono-Regular, Menlo, monospace; }
    #final-token-meta, .final-note { color: #b6c8c4; font-size: 0.9rem; }
    .final-note { max-width: 360px; line-height: 1.55; }
    .layer h2 { display: flex; justify-content: space-between; gap: 12px; margin-bottom: 14px; }
    .layer h2 span:last-child { color: #8292a8; font-size: 0.85rem; font-weight: 400; }
    .candidate { display: grid; grid-template-columns: minmax(100px, 1fr) minmax(100px, 2fr) 78px;
      align-items: center; gap: 12px; margin: 11px 0; }
    .candidate:last-child { margin-bottom: 0; }
    .token { overflow-wrap: anywhere; color: #e9f2ff; }
    .token code { font: 0.9rem ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap; }
    .bar-track { height: 9px; overflow: hidden; background: #263449; border-radius: 99px; }
    .bar { height: 100%; min-width: 2px; background: linear-gradient(90deg, var(--blue), var(--accent));
      border-radius: inherit; }
    .probability { color: #bdc9d8; text-align: right; font-size: 0.88rem; font-variant-numeric: tabular-nums; }
    .layer-nav { display: grid; grid-template-columns: 1fr auto; align-items: center; gap: 12px; }
    .layer-nav label { margin: 0 0 4px; color: var(--muted); font-size: 0.78rem; }
    #layer-name { display: block; color: var(--accent); font-size: 1.1rem; }
    .nav-buttons { display: flex; gap: 8px; }
    .nav-buttons button { min-width: 40px; height: 38px; padding: 0 10px; color: var(--text);
      background: #182b3d; border: 1px solid var(--border-strong); border-radius: 9px; font-weight: 700; }
    .nav-buttons button:hover { background: #213a51; border-color: #527596; }
    input[type="range"] { width: 100%; margin: 20px 0 4px; accent-color: var(--accent); cursor: pointer; }
    .heatmap-wrap { overflow: auto; max-height: 70vh; background: #08121e; border: 1px solid var(--border);
      border-radius: 10px; }
    table { border-collapse: separate; border-spacing: 2px; min-width: 100%; width: max-content; }
    th, td { min-width: 76px; max-width: 150px; padding: 8px 7px; text-align: center;
      font-size: 0.8rem; font-variant-numeric: tabular-nums; }
    th { position: sticky; top: 0; z-index: 2; color: #dce8f5; background: #16283a; }
    th:first-child, td:first-child { position: sticky; left: 0; z-index: 1; min-width: 104px;
      text-align: left; background: #16283a; }
    th:first-child { z-index: 3; }
    th.token-heading { white-space: pre-wrap; overflow-wrap: anywhere; font-family: ui-monospace, monospace; }
    td.heat-cell { border-radius: 5px; cursor: pointer; }
    td.heat-cell:hover { outline: 1px solid #e8edf5; }
    td.heat-cell.missing { color: #526176; background: #0e1926; cursor: default; }
    tr.selected-layer td:first-child { color: var(--accent); font-weight: 700; }
    tr.selected-layer td { outline: 1px solid var(--accent); outline-offset: -1px; }
    .heat-legend { display: flex; align-items: center; gap: 8px; margin-bottom: 10px; color: var(--muted);
      font-size: 0.82rem; }
    .heat-legend-swatch { width: 90px; height: 10px; border-radius: 99px;
      background: linear-gradient(90deg, #16283a, var(--accent)); }
    #generation-results .panel h2 { margin-bottom: 12px; }
    #generated-text { margin: 0; padding: 16px 18px; white-space: pre-wrap; overflow-wrap: anywhere;
      color: var(--text); background: #09131f; border: 1px solid var(--border); border-radius: 10px;
      font: 0.94rem/1.65 ui-monospace, SFMono-Regular, Menlo, monospace; }
    #generation-summary { margin-top: 12px; font-size: 0.85rem; }
    .token-list { display: flex; flex-wrap: wrap; gap: 9px; margin-top: 14px; }
    .token-chip { padding: 10px 12px; color: var(--text); background: #132335; border: 1px solid var(--border-strong);
      border-radius: 9px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9rem; }
    .token-chip strong { display: block; margin-bottom: 5px; color: var(--accent);
      font: 600 0.7rem system-ui, sans-serif; }
    @media (max-width: 640px) {
      main { width: min(100% - 28px, 1060px); padding: 28px 0 48px; }
      .hero { margin-bottom: 24px; gap: 14px; }
      .panel { padding: 18px; }
      .tabbar { display: flex; width: 100%; }
      .tab-button { flex: 1; padding: 0 10px; }
      .controls { grid-template-columns: minmax(0, 1fr); gap: 14px; }
      .controls .primary-button { width: 100%; padding: 0 14px; font-size: 0.9rem; }
      .layer { padding: 15px; }
      .candidate { grid-template-columns: minmax(76px, 1fr) minmax(50px, 1fr) 70px; gap: 8px; }
      th, td { min-width: 65px; padding: 7px 5px; font-size: 0.72rem; }
    }
    @media (max-width: 400px) {
      .tab-button { padding: 0 6px; font-size: 0.86rem; }
    }
  </style>
</head>
<body data-mode="__MODEL_MODE__">
  <main>
    <header class="hero">
      <div>
        <p class="eyebrow">Local inference playground</p>
        <h1>Qwen Model Explorer</h1>
        <p class="subtitle">Explore the model's layer-by-layer guesses, or generate a short continuation.</p>
      </div>
      <span class="runtime-pill">Local · NumPy</span>
    </header>
    <div class="tabbar" role="tablist" aria-label="Choose a view">
      <button id="tab-lens" class="tab-button" type="button" role="tab" aria-controls="lens-panel" aria-selected="true">Layer tracing</button>
      <button id="tab-generate" class="tab-button" type="button" role="tab" aria-controls="generate-panel" aria-selected="false">Next tokens</button>
    </div>

    <section id="lens-panel" class="tab-panel" role="tabpanel" aria-labelledby="tab-lens">
      <section class="panel">
        <form id="lens-form">
          <label for="lens-prompt">Prompt to trace</label>
          <textarea id="lens-prompt" required>The sun rises in the</textarea>
          <div class="prefix-wrap instruct-only" hidden>
            <label for="lens-prefix">Assistant prefix (optional)</label>
            <input id="lens-prefix" class="text-input" type="text" autocomplete="off" spellcheck="false" placeholder="For example: The">
            <p class="field-hint">Placed inside the assistant turn. The next-token prediction continues after this prefix.</p>
          </div>
          <div class="controls">
            <div>
              <label for="top-k">Guesses per layer</label>
              <select id="top-k">
                <option>3</option><option selected>5</option><option>8</option><option>10</option>
              </select>
            </div>
            <button id="run" class="primary-button" type="submit">Trace the prompt</button>
          </div>
          <p class="form-hint">Runs one model pass and compares the next-token guesses at every layer.</p>
        </form>
        <div id="lens-status" role="status" aria-live="polite"></div>
      </section>
      <section id="logit-results" class="result-panel" hidden>
        <p class="hint">Layer tracing projects each layer's internal values into next-token guesses. It is a useful view of changing predictions, not a direct view of the model's thoughts.</p>
        <div id="summary" class="summary"></div>
        <section id="final-prediction" class="final-prediction" hidden aria-live="polite">
          <div>
            <div class="final-label">Final layer · greedy prediction</div>
            <div id="final-token"></div>
            <div id="final-token-meta"></div>
          </div>
          <div class="final-note">This is the last layer's highest-probability next token. If generation uses temperature sampling, it may choose a different token.</div>
        </section>
        <section id="explorer" class="explorer" hidden>
          <section class="panel" aria-label="Selected layer predictions">
            <div class="layer-nav">
              <div>
                <label for="layer-range">Selected stage</label>
                <strong id="layer-name">Embeddings</strong>
              </div>
              <div class="nav-buttons">
                <button id="previous-layer" type="button" aria-label="Previous layer">←</button>
                <button id="play-layers" type="button" aria-label="Play layer animation">▶</button>
                <button id="next-layer" type="button" aria-label="Next layer">→</button>
              </div>
            </div>
            <input id="layer-range" type="range" min="0" max="0" value="0" aria-label="Select a model layer">
            <div id="layer-detail" class="layer"></div>
          </section>
          <section class="panel" aria-label="Token probability heatmap">
            <h2>How candidate tokens change across layers</h2>
            <p class="hint">Columns show up to 12 tokens that appeared in a layer's top guesses. A dash means the token was outside that layer's displayed top-k, not that its probability was zero. Click a row to inspect that layer above.</p>
            <div class="heat-legend"><span>Lower relative probability</span><span class="heat-legend-swatch"></span><span>Higher</span></div>
            <div id="heatmap" class="heatmap-wrap"></div>
          </section>
        </section>
      </section>
    </section>

    <section id="generate-panel" class="tab-panel" role="tabpanel" aria-labelledby="tab-generate" hidden>
      <section class="panel">
        <form id="generate-form">
          <label for="generate-prompt">Prompt to continue</label>
          <textarea id="generate-prompt" required>The sun rises in the</textarea>
          <div class="prefix-wrap instruct-only" hidden>
            <label for="generate-prefix">Assistant prefix (optional)</label>
            <input id="generate-prefix" class="text-input" type="text" autocomplete="off" spellcheck="false" placeholder="For example: The">
            <p class="field-hint">Placed inside the assistant turn before generation. Generated text continues after this prefix.</p>
          </div>
          <div class="controls">
            <div>
              <label for="next-k">Max new tokens (5–20)</label>
              <select id="next-k">
                <option>5</option><option>10</option>
                <option>15</option><option selected>20</option>
              </select>
            </div>
            <button id="run-generate" class="primary-button" type="submit">Generate tokens</button>
          </div>
          <p class="form-hint">Generates up to the chosen number of new tokens after the prompt, stopping early at the end token. Prompt tokens are not counted. Greedy decoding picks the most likely next token at each step.</p>
        </form>
        <div id="generate-status" role="status" aria-live="polite"></div>
      </section>
      <section id="generation-results" class="result-panel" hidden aria-label="Generated tokens">
        <div class="panel">
          <h2>Generated continuation</h2>
          <pre id="generated-text"></pre>
          <p id="generation-summary" class="hint"></p>
        </div>
        <div class="panel">
          <h2>Individual tokens</h2>
          <p class="hint">Each chip is one token selected by the model, in order. Spaces at the start of a token are shown as quoted text.</p>
          <div id="generated-token-list" class="token-list"></div>
        </div>
      </section>
    </section>
  </main>
  <script>
    const lensForm = document.querySelector('#lens-form');
    const lensButton = document.querySelector('#run');
    const generateForm = document.querySelector('#generate-form');
    const generateButton = document.querySelector('#run-generate');
    const lensStatus = document.querySelector('#lens-status');
    const generateStatus = document.querySelector('#generate-status');
    const summary = document.querySelector('#summary');
    const lensPanel = document.querySelector('#lens-panel');
    const generatePanel = document.querySelector('#generate-panel');
    const logitResults = document.querySelector('#logit-results');
    const generationResults = document.querySelector('#generation-results');
    const generationText = document.querySelector('#generated-text');
    const generationSummary = document.querySelector('#generation-summary');
    const generatedTokenList = document.querySelector('#generated-token-list');
    const isInstruct = document.body.dataset.mode === 'instruct';
    const lensPrefix = document.querySelector('#lens-prefix');
    const generatePrefix = document.querySelector('#generate-prefix');
    document.querySelectorAll('.instruct-only').forEach(node => {
      node.hidden = !isInstruct;
    });
    const lensTab = document.querySelector('#tab-lens');
    const generateTab = document.querySelector('#tab-generate');
    const finalPrediction = document.querySelector('#final-prediction');
    const finalToken = document.querySelector('#final-token');
    const finalTokenMeta = document.querySelector('#final-token-meta');
    const explorer = document.querySelector('#explorer');
    const layerRange = document.querySelector('#layer-range');
    const layerName = document.querySelector('#layer-name');
    const layerDetail = document.querySelector('#layer-detail');
    const heatmap = document.querySelector('#heatmap');
    const playButton = document.querySelector('#play-layers');
    let currentLayers = [];
    let playTimer = null;

    function element(tag, className, text) {
      const node = document.createElement(tag);
      if (className) node.className = className;
      if (text !== undefined) node.textContent = text;
      return node;
    }

    function selectTab(name) {
      const showingLens = name === 'lens';
      lensTab.setAttribute('aria-selected', String(showingLens));
      generateTab.setAttribute('aria-selected', String(!showingLens));
      lensPanel.hidden = !showingLens;
      generatePanel.hidden = showingLens;
      if (!showingLens) stopPlayback();
    }

    function render(data) {
      currentLayers = data.layers;
      summary.replaceChildren();
      const pills = [`${data.prompt_tokens} prompt tokens`];
      if (data.assistant_prefix) {
        pills.push(`Assistant prefix: ${JSON.stringify(data.assistant_prefix)}`);
      }
      pills.push(
        `${data.layers.length} stages (embeddings + layers)`,
        `${(data.elapsed_ms / 1000).toFixed(2)} seconds`,
      );
      pills.forEach(value => summary.append(element('span', 'pill', value)));

      const lastLayer = currentLayers[currentLayers.length - 1];
      const selectedToken = lastLayer && lastLayer.top_tokens[0];
      if (selectedToken) {
        finalToken.textContent = JSON.stringify(selectedToken.token);
        finalTokenMeta.textContent =
          `Token ID ${selectedToken.token_id} · ${(selectedToken.probability * 100).toFixed(2)}% probability`;
        finalPrediction.hidden = false;
      } else {
        finalPrediction.hidden = true;
      }

      explorer.hidden = false;
      layerRange.max = String(currentLayers.length - 1);
      layerRange.value = '0';
      renderHeatmap();
      selectLayer(0);
      logitResults.hidden = false;
    }

    function selectLayer(index) {
      if (!currentLayers.length) return;
      const selected = Math.max(0, Math.min(Number(index), currentLayers.length - 1));
      layerRange.value = String(selected);
      const layer = currentLayers[selected];
      layerName.textContent = `${layer.layer} (${selected + 1}/${currentLayers.length})`;

      const heading = element('h2');
      heading.append(element('span', '', `Most likely next tokens`));
      heading.append(element('span', '', `Top ${layer.top_tokens.length}`));
      layerDetail.replaceChildren(heading);
      const largest = Math.max(...layer.top_tokens.map(item => item.probability), 1e-30);
      for (const item of layer.top_tokens) {
        const row = element('div', 'candidate');
        const token = element('div', 'token');
        token.append(element('code', '', JSON.stringify(item.token)));
        const track = element('div', 'bar-track');
        const bar = element('div', 'bar');
        bar.style.width = `${Math.max(1, item.probability / largest * 100)}%`;
        track.append(bar);
        row.append(token, track, element('div', 'probability', `${(item.probability * 100).toFixed(2)}%`));
        layerDetail.append(row);
      }
      heatmap.querySelectorAll('tbody tr').forEach(row => {
        row.classList.toggle('selected-layer', Number(row.dataset.layerIndex) === selected);
      });
    }

    function renderHeatmap() {
      heatmap.replaceChildren();
      const candidates = new Map();
      for (const layer of currentLayers) {
        for (const item of layer.top_tokens) {
          const previous = candidates.get(item.token_id);
          if (!previous || item.probability > previous.maxProbability) {
            candidates.set(item.token_id, { ...item, maxProbability: item.probability });
          }
        }
      }
      // Limit columns to keep the overview readable; detailed top-k remains above.
      const columns = [...candidates.values()]
        .sort((a, b) => b.maxProbability - a.maxProbability)
        .slice(0, 12);
      const table = element('table');
      const head = element('thead');
      const headerRow = element('tr');
      headerRow.append(element('th', '', 'Layer'));
      for (const candidate of columns) {
        const heading = element('th', 'token-heading', JSON.stringify(candidate.token));
        heading.title = `Token ID ${candidate.token_id}`;
        headerRow.append(heading);
      }
      head.append(headerRow);
      table.append(head);

      const body = element('tbody');
      currentLayers.forEach((layer, layerIndex) => {
        const row = element('tr');
        row.dataset.layerIndex = String(layerIndex);
        row.addEventListener('click', () => selectLayer(layerIndex));
        row.append(element('td', '', layer.layer));
        const rowMax = Math.max(...layer.top_tokens.map(item => item.probability), 1e-30);
        for (const column of columns) {
          const candidate = layer.top_tokens.find(item => item.token_id === column.token_id);
          const cell = element('td', 'heat-cell');
          if (!candidate) {
            cell.classList.add('missing');
            cell.textContent = '—';
            cell.title = `Not in this layer's top ${layer.top_tokens.length}; probability may be nonzero.`;
          } else {
            const percent = candidate.probability * 100;
            const relative = candidate.probability / rowMax;
            cell.textContent = percent > 0 && percent < 0.01 ? '<0.01%' : `${percent.toFixed(2)}%`;
            cell.style.backgroundColor = `rgba(114, 223, 192, ${0.12 + relative * 0.72})`;
            cell.title = `${JSON.stringify(candidate.token)} — ${percent.toPrecision(4)}% probability in ${layer.layer}`;
          }
          row.append(cell);
        }
        body.append(row);
      });
      table.append(body);
      heatmap.append(table);
    }

    function stopPlayback() {
      if (playTimer !== null) {
        clearInterval(playTimer);
        playTimer = null;
      }
      playButton.textContent = '▶';
      playButton.setAttribute('aria-label', 'Play layer animation');
    }

    function togglePlayback() {
      if (playTimer !== null) {
        stopPlayback();
        return;
      }
      playButton.textContent = 'Ⅱ';
      playButton.setAttribute('aria-label', 'Pause layer animation');
      playTimer = setInterval(() => {
        const next = Number(layerRange.value) + 1;
        selectLayer(next >= currentLayers.length ? 0 : next);
      }, 800);
    }

    layerRange.addEventListener('input', () => selectLayer(layerRange.value));
    document.querySelector('#previous-layer').addEventListener('click', () => selectLayer(Number(layerRange.value) - 1));
    document.querySelector('#next-layer').addEventListener('click', () => selectLayer(Number(layerRange.value) + 1));
    playButton.addEventListener('click', togglePlayback);
    lensTab.addEventListener('click', () => selectTab('lens'));
    generateTab.addEventListener('click', () => selectTab('generate'));

    lensForm.addEventListener('submit', async event => {
      event.preventDefault();
      stopPlayback();
      lensButton.disabled = true;
      lensStatus.className = '';
      lensStatus.textContent = 'Running the prompt through the model layers…';
      try {
        const response = await fetch('/logit-lens', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: document.querySelector('#lens-prompt').value,
            assistant_prefix: isInstruct ? lensPrefix.value : '',
            top_k: Number(document.querySelector('#top-k').value),
          }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'The diagnostic request failed.');
        render(data);
        lensStatus.textContent = 'Done. Compare the top guesses and probabilities as depth increases.';
      } catch (error) {
        lensStatus.className = 'error';
        lensStatus.textContent = error.message;
      } finally {
        lensButton.disabled = false;
      }
    });

    generateForm.addEventListener('submit', async event => {
      event.preventDefault();
      generateButton.disabled = true;
      generateStatus.className = '';
      generateStatus.textContent = 'Generating tokens without layer tracing…';
      try {
        const response = await fetch('/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: document.querySelector('#generate-prompt').value,
            assistant_prefix: isInstruct ? generatePrefix.value : '',
            max_new_tokens: Number(document.querySelector('#next-k').value),
            temperature: 0,
          }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Token generation failed.');

        generationText.textContent = data.text || '(No visible text was generated.)';
        const prefixNote = data.assistant_prefix
          ? `Assistant prefix: ${JSON.stringify(data.assistant_prefix)} · `
          : '';
        generationSummary.textContent =
          prefixNote +
          `${data.generated_tokens} tokens · ${data.metrics.tokens_per_second.toFixed(2)} tokens/second · ` +
          `${data.metrics.total_ms.toFixed(0)} ms total`;
        generatedTokenList.replaceChildren();
        data.tokens.forEach((token, index) => {
          const chip = element('div', 'token-chip');
          chip.title = `Token ID ${token.token_id}`;
          chip.append(element('strong', '', `Token ${index + 1} · ID ${token.token_id}`));
          chip.append(document.createTextNode(JSON.stringify(token.text)));
          generatedTokenList.append(chip);
        });

        generationResults.hidden = false;
        generateStatus.textContent = 'Done. Tokens were generated autoregressively, without collecting layer traces.';
      } catch (error) {
        generateStatus.className = 'error';
        generateStatus.textContent = error.message;
      } finally {
        generateButton.disabled = false;
      }
    });

    selectTab('lens');
  </script>
</body>
</html>"""
