// Shared helpers for showing and selecting the RAG pipeline in the gateway tools.
(() => {
  const style = document.createElement("style");
  style.textContent = `
    .pipeline-info { margin: 6px 0 0; padding: 8px 10px; border-left: 4px solid #176f5b; background: #dcefe5; border-radius: 4px; font-size: 13px; color: #17292c; }
    .pipeline-badge { display: inline-block; padding: 1px 8px; border-radius: 999px; background: #dcefe5; color: #176f5b; font-size: 12px; font-weight: 600; white-space: nowrap; }
    .pipeline-badge.qdrant { background: #e7e4f6; color: #4b3f8f; }
    .unsupported { opacity: .55; }
  `;
  document.head.append(style);

  function badge(pipelineId, type) {
    const element = document.createElement("span");
    element.className = `pipeline-badge ${type || ""}`.trim();
    element.textContent = pipelineId || "unknown";
    return element;
  }

  const providerNames = {
    voyage: "Voyage AI",
    ollama: "Ollama",
    mongodb_atlas: "MongoDB Atlas",
    qdrant: "Qdrant",
    atlas_search: "Atlas Search",
    atlas_native: "Atlas native",
    qdrant_bm25: "Qdrant BM25",
    fastembed: "FastEmbed",
  };

  function providerName(provider) {
    return providerNames[provider] || provider || "unknown";
  }

  function component(info) {
    if (!info) return "";
    const detail = info.model || info.name;
    return detail ? `${providerName(info.provider)} ${detail}` : providerName(info.provider);
  }

  function summary(info) {
    if (!info) return "";
    const parts = [
      `embeddings ${component(info.embedding)}`,
      `vectors ${component(info.vector_store)}`,
    ];
    if (info.lexical) parts.push(`lexical ${component(info.lexical)}`);
    if (info.reranker) parts.push(`rerank ${component(info.reranker)}`);
    return parts.join(" · ");
  }

  function title(info) {
    if (!info) return "Unknown pipeline";
    return info.label ? `${info.id} — ${info.label}` : info.id;
  }

  async function load(token) {
    const response = await fetch("/v1/pipelines", {
      headers: { Authorization: ["Bearer", token].join(" ") },
      cache: "no-store",
    });
    if (!response.ok) {
      throw new Error(`Pipeline list unavailable (HTTP ${response.status})`);
    }
    return response.json();
  }

  function find(catalog, pipelineId) {
    return catalog?.pipelines?.find((item) => item.id === pipelineId) || null;
  }

  function resolve(catalog, pipelineId, tenantId) {
    if (!catalog) return null;
    return find(catalog, pipelineId || catalog.tenant_bindings?.[tenantId] || catalog.default);
  }

  function fill(select, catalog, { automaticLabel = "Tenant default" } = {}) {
    const previous = select.value;
    const options = [];
    if (automaticLabel) {
      const automatic = document.createElement("option");
      automatic.value = "";
      automatic.textContent = `${automaticLabel} (${catalog.default})`;
      options.push(automatic);
    }
    for (const info of catalog.pipelines) {
      const option = document.createElement("option");
      option.value = info.id;
      option.textContent = title(info) + (info.default ? " · default" : "");
      option.title = summary(info);
      options.push(option);
    }
    select.replaceChildren(...options);
    if ([...select.options].some((option) => option.value === previous)) {
      select.value = previous;
    }
    select.disabled = catalog.pipelines.length < 2 && !automaticLabel;
  }

  // Disables per-request toggles that the selected pipeline cannot honor.
  function applyCapabilities(info, controls) {
    for (const [capability, input] of Object.entries(controls)) {
      if (!input) continue;
      const supported = !info || Boolean(info.capabilities?.[capability]);
      input.disabled = !supported;
      if (!supported) input.checked = false;
      const label = input.closest("label");
      if (label) {
        label.title = supported ? "" : `Not supported by the ${info.id} pipeline`;
        label.classList.toggle("unsupported", !supported);
      }
    }
  }

  function render(element, info, { prefix = "Pipeline" } = {}) {
    if (!element) return;
    if (!info) {
      element.hidden = true;
      element.textContent = "";
      return;
    }
    element.hidden = false;
    element.replaceChildren();
    const name = document.createElement("strong");
    name.textContent = `${prefix}: ${title(info)}`;
    const detail = document.createElement("span");
    detail.textContent = ` — ${summary(info)}`;
    element.append(name, detail);
    element.title = `Default minimum score ${info.default_min_score} (${info.capabilities?.score_kind || "score"})`;
  }

  window.RagPipelines = { load, find, resolve, fill, applyCapabilities, render, summary, title, component, badge };
})();
