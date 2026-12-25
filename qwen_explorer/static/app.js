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
    const layersTab = document.querySelector('#tab-layers');
    const layersPanel = document.querySelector('#layers-panel');
    const layersForm = document.querySelector('#layers-form');
    const layersPrompt = document.querySelector('#layers-prompt');
    const layersPrefix = document.querySelector('#layers-prefix');
    const layersNextK = document.querySelector('#layers-next-k');
    const layersSystemPrompt = document.querySelector('#layers-system-prompt');
    const layersButton = document.querySelector('#run-layers');
    const layersStatus = document.querySelector('#layers-status');
    const layersResults = document.querySelector('#layers-results');
    const layersSummary = document.querySelector('#layers-summary');
    const layersGeneratedText = document.querySelector('#layers-generated-text');
    const layersGenerationSummary = document.querySelector('#layers-generation-summary');
    const layersGeneratedTokenList = document.querySelector('#layers-generated-token-list');
    const layersSelectedCount = document.querySelector('#layers-selected-count');
    const layersLayerGrid = document.querySelector('#layers-layer-grid');
    const layersSelectAll = document.querySelector('#layers-select-all');
    const layersSelectNone = document.querySelector('#layers-select-none');
    const chatTab = document.querySelector('#tab-chat');
    const chatPanel = document.querySelector('#chat-panel');
    const chatForm = document.querySelector('#chat-form');
    const chatInput = document.querySelector('#chat-input');
    const chatSystemPrompt = document.querySelector('#chat-system-prompt');
    const chatSend = document.querySelector('#chat-send');
    const chatClear = document.querySelector('#chat-clear');
    const chatMessagesEl = document.querySelector('#chat-messages');
    const chatStatus = document.querySelector('#chat-status');
    const chatMaxTokens = document.querySelector('#chat-max-tokens');
    const chatTemperature = document.querySelector('#chat-temperature');
    const chatSummaryCard = document.querySelector('#chat-summary-card');
    const chatSummaryMeta = document.querySelector('#chat-summary-meta');
    const chatSummaryText = document.querySelector('#chat-summary-text');
    const chatContextLabel = document.querySelector('#chat-context-label');
    const chatContextPercent = document.querySelector('#chat-context-percent');
    const chatContextFill = document.querySelector('#chat-context-fill');
    const archTab = document.querySelector('#tab-arch');
    const archPanel = document.querySelector('#arch-panel');
    const archTokens = document.querySelector('#arch-tokens');
    const archDims = document.querySelector('#arch-dims');
    const archStatus = document.querySelector('#arch-status');
    const archStageButtons = [...document.querySelectorAll('.arch-stage-button')];
    const archLayerPicker = document.querySelector('#arch-layer-picker');
    const archLayerRange = document.querySelector('#arch-layer-range');
    const archLayerLabel = document.querySelector('#arch-layer-label');
    const archLayerGrid = document.querySelector('#arch-layer-grid');
    const archLayerInfo = document.querySelector('#arch-layer-info');
    const archStageTitle = document.querySelector('#arch-stage-title');
    const archStageNote = document.querySelector('#arch-stage-note');
    const archFlow = document.querySelector('#arch-flow');
    const archDetail = document.querySelector('#arch-detail');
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
      const panels = {
        chat: chatPanel,
        arch: archPanel,
        lens: lensPanel,
        generate: generatePanel,
        layers: layersPanel,
      };
      const tabs = {
        chat: chatTab,
        arch: archTab,
        lens: lensTab,
        generate: generateTab,
        layers: layersTab,
      };
      for (const key of Object.keys(panels)) {
        const active = key === name;
        tabs[key].setAttribute('aria-selected', String(active));
        panels[key].hidden = !active;
      }
      if (name !== 'lens') stopPlayback();
      if (name === 'chat' && !chatInput.disabled) chatInput.focus();
      if (name === 'arch' && !archData) loadArchitecture();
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
    layersTab.addEventListener('click', () => selectTab('layers'));
    chatTab.addEventListener('click', () => selectTab('chat'));
    archTab.addEventListener('click', () => selectTab('arch'));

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

    async function checkPromptBudget(payload) {
      const response = await fetch('/prompt-budget', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.error || 'Could not check the prompt token budget.');
      }
    }

    const totalLayers = Number(document.body.dataset.numLayers) || 24;
    const selectedLayers = new Set();
    for (let layer = 1; layer <= totalLayers; layer += 1) {
      selectedLayers.add(layer);
    }
    let layersBusy = false;

    function updateLayerSelectionUI() {
      layersLayerGrid.querySelectorAll('.layer-toggle').forEach(button => {
        const layer = Number(button.dataset.layer);
        button.setAttribute('aria-pressed', String(selectedLayers.has(layer)));
      });
      layersSelectedCount.textContent = `${selectedLayers.size} of ${totalLayers} selected`;
      layersButton.disabled = layersBusy || selectedLayers.size === 0;
      if (selectedLayers.size === 0) {
        layersStatus.className = '';
        layersStatus.textContent = 'Select at least one layer to run.';
      } else if (layersStatus.textContent === 'Select at least one layer to run.') {
        layersStatus.textContent = '';
      }
    }

    function buildLayerToggleGrid() {
      layersLayerGrid.replaceChildren();
      for (let layer = 1; layer <= totalLayers; layer += 1) {
        const button = element('button', 'layer-toggle', String(layer));
        button.type = 'button';
        button.dataset.layer = String(layer);
        button.title = `Layer ${layer} of ${totalLayers}`;
        button.addEventListener('click', () => {
          if (layersBusy) return;
          if (selectedLayers.has(layer)) {
            selectedLayers.delete(layer);
          } else {
            selectedLayers.add(layer);
          }
          updateLayerSelectionUI();
        });
        layersLayerGrid.append(button);
      }
      updateLayerSelectionUI();
    }

    layersSelectAll.addEventListener('click', () => {
      if (layersBusy) return;
      for (let layer = 1; layer <= totalLayers; layer += 1) {
        selectedLayers.add(layer);
      }
      updateLayerSelectionUI();
    });

    layersSelectNone.addEventListener('click', () => {
      if (layersBusy) return;
      selectedLayers.clear();
      updateLayerSelectionUI();
    });

    layersForm.addEventListener('submit', async event => {
      event.preventDefault();
      if (layersBusy) return;
      const chosenLayers = [...selectedLayers].sort((a, b) => a - b);
      if (!chosenLayers.length) {
        layersStatus.className = 'error';
        layersStatus.textContent = 'Select at least one layer to run.';
        return;
      }
      layersBusy = true;
      updateLayerSelectionUI();
      layersStatus.className = '';
      layersStatus.textContent = 'Checking the prompt token budget…';
      const prompt = {
        prompt: layersPrompt.value,
        assistant_prefix: isInstruct ? layersPrefix.value : '',
        system_prompt: isInstruct ? layersSystemPrompt.value : '',
        max_new_tokens: Number(layersNextK.value),
      };
      try {
        await checkPromptBudget({ ...prompt, target: 'generate' });
        layersStatus.textContent =
          `Generating with ${chosenLayers.length} of ${totalLayers} layers…`;
        const response = await fetch('/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            ...prompt,
            temperature: 0,
            layers: chosenLayers,
          }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Custom layer generation failed.');

        const usedLayers = data.layers || chosenLayers;
        layersSummary.replaceChildren();
        const pills = [
          `${data.prompt_tokens} prompt tokens`,
          `${usedLayers.length} of ${totalLayers} layers`,
          `${(data.metrics.total_ms / 1000).toFixed(2)} seconds`,
        ];
        if (data.assistant_prefix) {
          pills.unshift(`Assistant prefix: ${JSON.stringify(data.assistant_prefix)}`);
        }
        pills.forEach(value => layersSummary.append(element('span', 'pill', value)));

        layersGeneratedText.textContent =
          data.text || (data.generated_tokens === 0
            ? '(The model stopped before generating any tokens.)'
            : '(No visible text was generated.)');
        const prefixNote = data.assistant_prefix
          ? `Assistant prefix: ${JSON.stringify(data.assistant_prefix)} · `
          : '';
        layersGenerationSummary.textContent =
          prefixNote +
          `${data.generated_tokens} tokens · ` +
          `${data.metrics.tokens_per_second.toFixed(2)} tokens/second · ` +
          `${data.metrics.total_ms.toFixed(0)} ms total`;
        layersGeneratedTokenList.replaceChildren();
        data.tokens.forEach((token, index) => {
          const chip = element('div', 'token-chip');
          chip.title = `Token ID ${token.token_id}`;
          chip.append(element('strong', '', `Token ${index + 1} · ID ${token.token_id}`));
          chip.append(document.createTextNode(JSON.stringify(token.text)));
          layersGeneratedTokenList.append(chip);
        });
        layersResults.hidden = false;
        layersStatus.textContent =
          usedLayers.length === totalLayers
            ? `Done. Ran all ${totalLayers} layers.`
            : `Done. Ran ${usedLayers.length} of ${totalLayers} layers.`;
      } catch (error) {
        layersStatus.className = 'error';
        layersStatus.textContent = error.message;
      } finally {
        layersBusy = false;
        updateLayerSelectionUI();
      }
    });

    buildLayerToggleGrid();

    let chatHistory = [];
    let chatSummary = '';
    let chatSummaryTokens = 0;
    let chatCompactedTotal = 0;
    let chatContextUsed = 0;
    let chatBusy = false;
    const chatContextBudget = Number(document.body.dataset.chatContextTokens);

    function fillBudgetBar(fill, used, budget) {
      const ratio = budget > 0 ? used / budget : 0;
      fill.style.width = `${Math.min(100, Math.max(0, ratio * 100)).toFixed(1)}%`;
      fill.classList.toggle('warn', ratio >= 0.75 && ratio < 0.95);
      fill.classList.toggle('full', ratio >= 0.95);
    }

    function updateChatContextMeter(used, budget) {
      const safeBudget = budget || chatContextBudget;
      chatContextUsed = used;
      const ratio = safeBudget > 0 ? used / safeBudget : 0;
      chatContextLabel.textContent =
        `Context budget: ${used.toLocaleString()} / ${safeBudget.toLocaleString()} tokens`;
      chatContextPercent.textContent = `${(ratio * 100).toFixed(1)}%`;
      fillBudgetBar(chatContextFill, used, safeBudget);
    }

    function showChatSummaryCard() {
      if (!chatSummary) {
        chatSummaryCard.hidden = true;
        chatSummaryText.textContent = '';
        return;
      }
      chatSummaryCard.hidden = false;
      chatSummaryMeta.textContent =
        `${chatSummaryTokens.toLocaleString()} summary tokens · ` +
        `${chatCompactedTotal} compacted messages carried forward`;
      chatSummaryText.textContent = chatSummary;
    }

    function resetChatView() {
      chatMessagesEl.querySelectorAll('.chat-message').forEach(node => node.remove());
      if (!chatMessagesEl.querySelector('.chat-empty')) {
        chatMessagesEl.append(element(
          'p',
          'hint chat-empty',
          'Start a conversation with the Instruct model. Replies stream token by token and the recent turns are sent as chat history.',
        ));
      }
      const empty = chatMessagesEl.querySelector('.chat-empty');
      if (empty) empty.hidden = chatHistory.length > 0;
      showChatSummaryCard();
    }

    function appendChatBubble(role, text) {
      const empty = chatMessagesEl.querySelector('.chat-empty');
      if (empty) empty.hidden = true;
      const bubble = element('div', `chat-message ${role}`);
      bubble.append(element('div', 'chat-role', role === 'user' ? 'You' : 'Assistant'));
      const body = element('div', 'chat-bubble-text', text);
      bubble.append(body);
      chatMessagesEl.append(bubble);
      chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
      return { bubble, body };
    }

    function setChatBusy(busy) {
      chatBusy = busy;
      chatSend.disabled = busy;
      chatInput.disabled = busy;
      chatSystemPrompt.disabled = busy;
      chatClear.disabled = busy;
    }

    chatClear.addEventListener('click', async () => {
      if (chatBusy) return;
      chatHistory = [];
      chatSummary = '';
      chatSummaryTokens = 0;
      chatCompactedTotal = 0;
      resetChatView();
      updateChatContextMeter(0, chatContextBudget);
      chatStatus.className = '';
      chatStatus.textContent = '';
      try {
        await fetch('/chat/reset', { method: 'POST' });
      } catch (_error) {
        // Clearing the visible chat still succeeded even if the cache reset failed.
      }
      chatInput.focus();
    });

    chatForm.addEventListener('submit', async event => {
      event.preventDefault();
      if (chatBusy) return;
      const text = chatInput.value.trim();
      if (!text) return;
      setChatBusy(true);
      chatStatus.className = '';
      chatStatus.textContent = 'Checking the prompt token budget…';
      const prompt = {
        system_prompt: chatSystemPrompt.value,
        max_new_tokens: Number(chatMaxTokens.value),
      };
      const outgoing = [...chatHistory, { role: 'user', content: text }];
      let userView;
      let assistantView;
      let fullText = '';
      let doneData = null;
      let currentBudget = chatContextBudget;
      const previousContextUsed = chatContextUsed;
      try {
        await checkPromptBudget({ ...prompt, prompt: text, target: 'chat' });
        chatStatus.textContent = 'Waiting for the model to process the new message…';
        userView = appendChatBubble('user', text);
        assistantView = appendChatBubble('assistant', '');
        assistantView.bubble.classList.add('streaming');
        chatInput.value = '';
        const response = await fetch('/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            messages: outgoing,
            summary: chatSummary,
            ...prompt,
            temperature: Number(chatTemperature.value),
            stream: true,
          }),
        });
        if (!response.ok) {
          const data = await response.json().catch(() => ({}));
          throw new Error(data.error || 'Chat request failed.');
        }
        const handleEvent = payload => {
          if (payload.type === 'compact') {
            chatStatus.textContent =
              `Compacted ${payload.compacted_messages} older messages into a ` +
              `${payload.summary_tokens}-token summary. Preparing the reply…`;
            assistantView.body.textContent = fullText;
          } else if (payload.type === 'start') {
            currentBudget = payload.max_context_tokens || currentBudget;
            updateChatContextMeter(payload.prompt_tokens, currentBudget);
            chatStatus.textContent =
              `Prompt uses ${payload.prompt_tokens.toLocaleString()} / ` +
              `${currentBudget.toLocaleString()} tokens` +
              (payload.compacted_messages > 0
                ? ' after compacting older turns. Prompt pass complete, generating…'
                : '. Prompt pass complete, generating…');
          } else if (payload.type === 'token') {
            fullText += payload.text || '';
            assistantView.body.textContent = fullText;
            chatStatus.textContent = `Generating… ${fullText.length} characters received.`;
            chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
          } else if (payload.type === 'done') {
            doneData = payload;
          } else if (payload.type === 'error') {
            throw new Error(payload.error || 'Chat generation failed.');
          }
        };
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
          const chunk = await reader.read();
          if (chunk.done) break;
          buffer += decoder.decode(chunk.value, { stream: true });
          let newline;
          while ((newline = buffer.indexOf('\n')) >= 0) {
            const line = buffer.slice(0, newline).trim();
            buffer = buffer.slice(newline + 1);
            if (line) handleEvent(JSON.parse(line));
          }
        }
        buffer += decoder.decode();
        if (buffer.trim()) handleEvent(JSON.parse(buffer.trim()));
        if (!doneData) throw new Error('The chat stream ended unexpectedly.');

        const compacted = doneData.compacted_messages || 0;
        // Remove bubbles for old turns that were folded into the summary.
        if (compacted > 0) {
          const bubbles = [...chatMessagesEl.querySelectorAll('.chat-message')];
          bubbles.slice(0, compacted).forEach(node => node.remove());
        }
        chatHistory = [...doneData.kept_messages, { role: 'assistant', content: doneData.text }];
        chatSummary = doneData.summary || '';
        chatSummaryTokens = doneData.summary_tokens || 0;
        chatCompactedTotal += compacted;
        showChatSummaryCard();
        assistantView.body.textContent = doneData.text || '(No visible text was generated.)';
        assistantView.bubble.classList.remove('streaming');

        const budget = doneData.max_context_tokens || chatContextBudget;
        const contextPercent = budget > 0
          ? (doneData.context_tokens / budget * 100)
          : 0;
        const turnBudget = element('div', 'chat-turn-budget');
        turnBudget.append(element(
          'div',
          '',
          `Turn context: ${doneData.prompt_tokens.toLocaleString()} prompt + ` +
          `${doneData.generated_tokens.toLocaleString()} reply = ` +
          `${doneData.context_tokens.toLocaleString()} / ${budget.toLocaleString()} tokens ` +
          `(${contextPercent.toFixed(1)}%)`,
        ));
        const turnTrack = element('div', 'chat-budget-track');
        const turnFill = element('div', 'chat-budget-fill');
        fillBudgetBar(turnFill, doneData.context_tokens, budget);
        turnTrack.append(turnFill);
        turnBudget.append(turnTrack);
        assistantView.bubble.append(turnBudget);

        const meta = element('div', 'chat-meta');
        const tps = doneData.metrics.tokens_per_second.toFixed(2);
        let metaText = `${doneData.generated_tokens} tokens · ${tps} tokens/s`;
        if (doneData.metrics.cached_prompt_tokens > 0) {
          metaText += ` · ${doneData.metrics.cached_prompt_tokens} prompt tokens reused`;
        }
        if (doneData.metrics.compaction_ms > 0) {
          metaText += ` · compaction ${(doneData.metrics.compaction_ms / 1000).toFixed(1)}s`;
        }
        meta.textContent = metaText;
        assistantView.bubble.append(meta);
        if (compacted > 0) {
          assistantView.bubble.append(element(
            'div',
            'chat-notice',
            `Compacted ${compacted} older messages into the summary above to stay within the ` +
            `${budget.toLocaleString()}-token chat context.`,
          ));
        }
        updateChatContextMeter(doneData.context_tokens, budget);
        chatStatus.textContent = compacted > 0
          ? 'Done. Older turns were compacted into a summary and the conversation was cached.'
          : 'Done. Reply streamed and the conversation was cached for faster follow-ups.';
        chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
      } catch (error) {
        // Roll back the failed turn so visible history matches what is sent next time.
        if (userView) {
          userView.bubble.remove();
          assistantView?.bubble.remove();
          chatInput.value = text;
          resetChatView();
          updateChatContextMeter(previousContextUsed, chatContextBudget);
        }
        chatStatus.className = 'error';
        chatStatus.textContent = error.message;
      } finally {
        assistantView?.bubble.classList.remove('streaming');
        setChatBusy(false);
        chatInput.focus();
      }
    });

    let archData = null;
    let archStage = 'layer';
    let archLayer = 1;
    let archSelectedOpId = null;
    let archFetchTimer = null;
    let archRequestSeq = 0;

    function formatArchShape(shape) {
      return shape ? `[${shape.join(', ')}]` : '—';
    }

    function currentArchStage() {
      return archData ? archData.stages.find(stage => stage.id === archStage) : null;
    }

    function currentArchLayerInfo() {
      if (!archData || !Array.isArray(archData.layers)) return null;
      return archData.layers.find(item => item.layer === archLayer) || null;
    }

    function currentArchOpWeightInfo(opId) {
      if (!archData) return null;
      if (archStage === 'layer') {
        const layerInfo = currentArchLayerInfo();
        return layerInfo && layerInfo.ops ? (layerInfo.ops[opId] || null) : null;
      }
      return archData.global_ops ? (archData.global_ops[opId] || null) : null;
    }

    function formatMetric(value, digits = 4) {
      if (typeof value !== 'number' || !Number.isFinite(value)) return null;
      return value.toPrecision(digits);
    }

    function renderArchLayerInfo() {
      if (!archData) return;
      const stage = currentArchStage();
      if (!stage || stage.id !== 'layer') {
        archLayerInfo.hidden = true;
        archLayerInfo.replaceChildren();
        return;
      }
      const info = currentArchLayerInfo();
      archLayerInfo.hidden = false;
      archLayerInfo.replaceChildren();
      if (!info) {
        archLayerInfo.textContent = `Layer ${archLayer} of ${archData.dimensions.num_layers}`;
        return;
      }
      const line = element('div');
      line.append(
        `Layer ${info.layer} of ${archData.dimensions.num_layers} · tensor prefix `,
        element('code', '', info.prefix),
        ` · ${Number(info.parameter_count).toLocaleString()} parameters`,
      );
      archLayerInfo.append(line);
      const metrics = element('div', 'arch-layer-metrics');
      const rms = formatMetric(info.weight_rms, 4);
      const absMean = formatMetric(info.weight_abs_mean, 4);
      const maxAbs = formatMetric(info.weight_max_abs, 4);
      if (rms) metrics.append(element('span', 'pill', `weight RMS ${rms}`));
      if (absMean) metrics.append(element('span', 'pill', `mean |w| ${absMean}`));
      if (maxAbs) metrics.append(element('span', 'pill', `max |w| ${maxAbs}`));
      if (!rms) metrics.append(element('span', 'pill', 'weight stats unavailable'));
      archLayerInfo.append(metrics);
    }

    function appendArchWeightBox(container, weightInfo) {
      const box = element('div', 'arch-weight-box');
      const label = archStage === 'layer'
        ? `Learned weights · layer ${archLayer}`
        : 'Learned weights';
      box.append(element('div', 'arch-detail-label', label));
      box.append(element('code', 'arch-weight-name', weightInfo.weight_name));
      const addRow = (name, value) => {
        if (value === null || value === undefined) return;
        const row = element('div', 'arch-weight-row');
        row.append(element('span', '', name), element('span', '', String(value)));
        box.append(row);
      };
      addRow('Tensor shape', formatArchShape(weightInfo.weight_shape));
      if (typeof weightInfo.weight_elements === 'number') {
        addRow('Parameters', weightInfo.weight_elements.toLocaleString());
      }
      const addStats = prefix => {
        const rms = formatMetric(weightInfo[`${prefix}_rms`], 5);
        const absMean = formatMetric(weightInfo[`${prefix}_abs_mean`], 5);
        const maxAbs = formatMetric(weightInfo[`${prefix}_max_abs`], 5);
        if (!rms) return false;
        addRow('RMS', rms);
        addRow('Mean |value|', absMean);
        addRow('Max |value|', maxAbs);
        return true;
      };
      const hasStats = addStats('weight');
      if (!hasStats) addRow('Weight stats', 'unavailable for this model instance');
      if (weightInfo.bias_name) {
        box.append(element('code', 'arch-weight-name', weightInfo.bias_name));
        addRow('Bias shape', formatArchShape(weightInfo.bias_shape));
        addStats('bias');
      }
      container.append(box);
    }

    function renderArchDims() {
      const dims = archData.dimensions;
      archDims.replaceChildren();
      const pills = [
        `hidden ${dims.hidden_size}`,
        `layers ${dims.num_layers}`,
        `Q heads ${dims.num_heads}`,
        `KV heads ${dims.num_kv_heads}`,
        `head dim ${dims.head_dim}`,
        `FFN ${dims.intermediate_size}`,
        `vocab ${dims.vocab_size.toLocaleString()}`,
        `T ${dims.tokens}`,
      ];
      pills.forEach(value => archDims.append(element('span', 'pill', value)));
    }

    function buildArchLayerGrid() {
      archLayerGrid.replaceChildren();
      const count = archData.dimensions.num_layers;
      for (let layer = 1; layer <= count; layer += 1) {
        const button = element('button', 'arch-layer-button', String(layer));
        button.type = 'button';
        button.dataset.layer = String(layer);
        button.title = `Layer ${layer} of ${count}`;
        button.setAttribute('aria-pressed', String(layer === archLayer));
        button.addEventListener('click', () => {
          archLayer = layer;
          updateArchLayer();
        });
        archLayerGrid.append(button);
      }
    }

    function renderArchStage() {
      const stage = currentArchStage();
      if (!stage) return;
      archStageButtons.forEach(button => {
        button.setAttribute('aria-pressed', String(button.dataset.stage === archStage));
      });
      archStageTitle.textContent = stage.repeat > 1
        ? `${stage.label} × ${stage.repeat}`
        : stage.label;
      archStageNote.textContent = stage.note;
      archLayerPicker.hidden = stage.id !== 'layer';
    }

    function updateArchLayer() {
      if (!archData) return;
      const count = archData.dimensions.num_layers;
      archLayer = Math.max(1, Math.min(count, archLayer));
      archLayerLabel.textContent = String(archLayer);
      archLayerRange.max = String(count);
      archLayerRange.value = String(archLayer);
      archLayerGrid.querySelectorAll('.arch-layer-button').forEach(button => {
        button.setAttribute('aria-pressed', String(Number(button.dataset.layer) === archLayer));
      });
      renderArchLayerInfo();
      renderArchFlow();
    }

    function renderArchDetail(op) {
      const stage = currentArchStage();
      archDetail.replaceChildren();
      archDetail.append(element('div', 'arch-detail-category', op.category));
      archDetail.append(element('h2', '', op.name));
      const subtitle = stage && stage.id === 'layer'
        ? `Layer ${archLayer} of ${archData.dimensions.num_layers} · ${archData.model_name}`
        : `${stage ? stage.label : ''} · ${archData.model_name}`;
      archDetail.append(element('p', 'arch-detail-sub', subtitle));

      const shapeRow = element('div', 'arch-shape-row');
      const inChip = element('span', 'arch-shape-chip');
      inChip.append('Input: ', element('strong', '', formatArchShape(op.input_shape)));
      const outChip = element('span', 'arch-shape-chip');
      outChip.append('Output: ', element('strong', '', formatArchShape(op.output_shape)));
      shapeRow.append(inChip, outChip);
      archDetail.append(shapeRow);
      archDetail.append(element('pre', 'arch-formula-box', op.formula));

      const addSection = (label, text) => {
        const section = element('div', 'arch-detail-section');
        section.append(
          element('div', 'arch-detail-label', label),
          element('p', '', text),
        );
        archDetail.append(section);
      };
      addSection('What it does', op.summary);
      addSection('How it works here', op.detail);
      archDetail.append(element('div', 'arch-detail-tip', op.tip));
      const weightInfo = currentArchOpWeightInfo(op.id);
      if (weightInfo) appendArchWeightBox(archDetail, weightInfo);
    }

    function renderArchFlow() {
      const stage = currentArchStage();
      if (!stage) return;
      let selected = stage.ops.find(op => op.id === archSelectedOpId);
      if (!selected) {
        selected = stage.ops[0];
        archSelectedOpId = selected.id;
      }
      archFlow.replaceChildren();
      stage.ops.forEach((op, index) => {
        if (index > 0) archFlow.append(element('div', 'arch-arrow', '↓'));
        const button = element(
          'button',
          `arch-op${op.id === selected.id ? ' selected' : ''}`,
        );
        button.type = 'button';
        button.dataset.opId = op.id;
        button.setAttribute('aria-pressed', String(op.id === selected.id));
        const main = element('span', 'arch-op-main');
        main.append(
          element('span', 'arch-op-name', op.name),
          element('span', 'arch-op-cat', op.category),
          element('span', 'arch-op-formula', op.short),
        );
        const weightInfo = currentArchOpWeightInfo(op.id);
        const shapes = element('span', 'arch-op-shapes');
        shapes.append(element(
          'span',
          'arch-op-shape',
          `${formatArchShape(op.input_shape)} → ${formatArchShape(op.output_shape)}`,
        ));
        if (weightInfo) {
          const rms = formatMetric(weightInfo.weight_rms, 4);
          const prefix = archStage === 'layer' ? `L${archLayer} · ` : '';
          shapes.append(element(
            'span',
            'arch-op-weight',
            rms ? `${prefix}wRMS ${rms}` : `${prefix}wRMS n/a`,
          ));
        }
        button.append(
          element('span', 'arch-op-index', String(index + 1)),
          main,
          shapes,
        );
        button.addEventListener('click', () => {
          archSelectedOpId = op.id;
          renderArchFlow();
        });
        archFlow.append(button);
      });
      renderArchDetail(selected);
    }

    async function loadArchitecture() {
      const tokens = Number(archTokens.value);
      if (!Number.isInteger(tokens) || tokens < 1) {
        archStatus.className = 'error';
        archStatus.textContent = 'Enter a whole number of input tokens (1 or more).';
        return;
      }
      const seq = ++archRequestSeq;
      archStatus.className = '';
      archStatus.textContent = 'Loading architecture…';
      try {
        const response = await fetch(`/architecture?tokens=${tokens}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Could not load architecture.');
        if (seq !== archRequestSeq) return;
        archData = data;
        archTokens.max = String(data.dimensions.context_limit);
        if (archLayer > data.dimensions.num_layers) archLayer = 1;
        archStatus.textContent = '';
        renderArchDims();
        buildArchLayerGrid();
        renderArchStage();
        updateArchLayer();
      } catch (error) {
        if (seq !== archRequestSeq) return;
        archStatus.className = 'error';
        archStatus.textContent = error.message;
      }
    }

    archStageButtons.forEach(button => {
      button.addEventListener('click', () => {
        archStage = button.dataset.stage;
        archSelectedOpId = null;
        if (archData) {
          renderArchStage();
          updateArchLayer();
        }
      });
    });
    archLayerRange.addEventListener('input', () => {
      archLayer = Number(archLayerRange.value);
      updateArchLayer();
    });
    archTokens.addEventListener('input', () => {
      clearTimeout(archFetchTimer);
      archFetchTimer = setTimeout(loadArchitecture, 300);
    });

    selectTab(isInstruct ? 'chat' : 'lens');
