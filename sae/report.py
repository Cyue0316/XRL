from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _build_html(payload: dict[str, Any], title: str) -> str:
    data_json = json.dumps(payload, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    :root {{
      --bg: #0f1117;
      --fg: #e6e9ef;
      --muted: #9ca3af;
      --card: #171923;
      --accent: #60a5fa;
      --grid: #252a39;
      --warn: #f59e0b;
    }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
    }}
    .container {{ max-width: 1400px; margin: 0 auto; padding: 24px; }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    p.meta {{ margin: 0 0 24px; color: var(--muted); }}
    h2 {{ margin: 28px 0 12px; font-size: 20px; }}
    .section-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(430px, 1fr));
      gap: 16px;
    }}
    .context-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(520px, 1fr));
      gap: 12px;
      margin-bottom: 6px;
    }}
    .structure-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(520px, 1fr));
      gap: 12px;
      margin-bottom: 6px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--grid);
      border-radius: 10px;
      padding: 14px;
    }}
    .tensor-name {{
      margin: 0 0 10px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 13px;
      color: var(--accent);
      word-break: break-all;
    }}
    .stats {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 4px 10px;
      font-size: 12px;
      margin-bottom: 10px;
    }}
    .stats span.key {{ color: var(--muted); }}
    .canvas-row {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      align-items: start;
    }}
    canvas {{
      width: 100%;
      height: 210px;
      background: #0b0d12;
      border: 1px solid var(--grid);
      border-radius: 8px;
    }}
    .topk {{
      margin-top: 8px;
      font-size: 12px;
      color: var(--muted);
      max-height: 120px;
      overflow: auto;
      border-top: 1px dashed var(--grid);
      padding-top: 8px;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid var(--grid);
      color: var(--warn);
      font-size: 11px;
      margin-left: 8px;
    }}
    .kv {{
      display: grid;
      grid-template-columns: 170px 1fr;
      gap: 4px 10px;
      font-size: 12px;
      margin-top: 8px;
    }}
    .kv .k {{ color: var(--muted); }}
    pre.preview {{
      margin: 8px 0 0;
      border: 1px solid var(--grid);
      border-radius: 8px;
      background: #0b0d12;
      padding: 8px;
      color: var(--fg);
      max-height: 180px;
      overflow: auto;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 12px;
    }}
    .structure-svg {{
      width: 100%;
      height: 180px;
      display: block;
      background: #0b0d12;
      border: 1px solid var(--grid);
      border-radius: 8px;
      margin-top: 8px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>{title}</h1>
    <p class="meta" id="meta"></p>
    <h2>Activation Context</h2>
    <div class="context-grid" id="activation-context"></div>
    <h2>Model Structure</h2>
    <div class="structure-grid" id="model-structure"></div>
    <h2>Weights</h2>
    <div class="section-grid" id="weights"></div>
    <h2>Activations</h2>
    <div class="section-grid" id="activations"></div>
  </div>
  <script>
    const payload = {data_json};

    function fmt(n) {{
      if (typeof n !== "number" || Number.isNaN(n)) return "nan";
      const a = Math.abs(n);
      if (a >= 1000 || (a > 0 && a < 0.001)) return n.toExponential(3);
      return n.toFixed(6);
    }}

    function drawHistogram(canvas, hist) {{
      const ctx = canvas.getContext("2d");
      const W = canvas.width = Math.floor(canvas.clientWidth * devicePixelRatio);
      const H = canvas.height = Math.floor(canvas.clientHeight * devicePixelRatio);
      ctx.clearRect(0, 0, W, H);
      const counts = hist.counts || [];
      if (!counts.length) return;
      const maxCount = Math.max(...counts, 1);
      const barW = W / counts.length;
      ctx.fillStyle = "#2b3347";
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "#60a5fa";
      counts.forEach((c, i) => {{
        const h = (c / maxCount) * (H - 24);
        ctx.fillRect(i * barW, H - h - 18, Math.max(1, barW - 1), h);
      }});
      ctx.fillStyle = "#9ca3af";
      ctx.font = `${{12 * devicePixelRatio}}px monospace`;
      const left = hist.edges?.[0];
      const right = hist.edges?.[hist.edges.length - 1];
      ctx.fillText(`x:[${{fmt(left)}}, ${{fmt(right)}}]`, 8, H - 4);
    }}

    function color(v, vmin, vmax) {{
      if (vmax <= vmin) return [120, 120, 120];
      const t = Math.min(1, Math.max(0, (v - vmin) / (vmax - vmin)));
      const r = Math.floor(255 * t);
      const b = Math.floor(255 * (1 - t));
      const g = Math.floor(80 + 120 * (1 - Math.abs(t - 0.5) * 2));
      return [r, g, b];
    }}

    function drawHeatmap(canvas, hm) {{
      const ctx = canvas.getContext("2d");
      const W = canvas.width = Math.floor(canvas.clientWidth * devicePixelRatio);
      const H = canvas.height = Math.floor(canvas.clientHeight * devicePixelRatio);
      ctx.clearRect(0, 0, W, H);
      if (!hm.values?.length) return;
      const rows = hm.rows;
      const cols = hm.cols;
      const cellW = W / cols;
      const cellH = H / rows;
      for (let r = 0; r < rows; r++) {{
        for (let c = 0; c < cols; c++) {{
          const [cr, cg, cb] = color(hm.values[r][c], hm.min, hm.max);
          ctx.fillStyle = `rgb(${{cr}},${{cg}},${{cb}})`;
          ctx.fillRect(c * cellW, r * cellH, Math.ceil(cellW), Math.ceil(cellH));
        }}
      }}
    }}

    function tensorCard(item, tag) {{
      const card = document.createElement("div");
      card.className = "card";
      const stats = item.stats;
      const title = document.createElement("h3");
      title.className = "tensor-name";
      title.textContent = item.name;
      if (tag) {{
        const badge = document.createElement("span");
        badge.className = "badge";
        badge.textContent = tag;
        title.appendChild(badge);
      }}
      card.appendChild(title);

      const statsDiv = document.createElement("div");
      statsDiv.className = "stats";
      const fields = [
        ["shape", JSON.stringify(stats.shape)],
        ["numel", stats.numel],
        ["mean", fmt(stats.mean)],
        ["std", fmt(stats.std)],
        ["min", fmt(stats.min)],
        ["max", fmt(stats.max)],
        ["p01/p50/p99", `${{fmt(stats.p01)}} / ${{fmt(stats.p50)}} / ${{fmt(stats.p99)}}`],
        ["zero_ratio", fmt(stats.zero_ratio)],
        ["near_zero_ratio", fmt(stats.near_zero_ratio)],
        ["positive_ratio", fmt(stats.positive_ratio)]
      ];
      fields.forEach(([k, v]) => {{
        const kEl = document.createElement("span");
        kEl.className = "key";
        kEl.textContent = k;
        const vEl = document.createElement("span");
        vEl.textContent = v;
        statsDiv.appendChild(kEl);
        statsDiv.appendChild(vEl);
      }});
      card.appendChild(statsDiv);

      const row = document.createElement("div");
      row.className = "canvas-row";
      const histCanvas = document.createElement("canvas");
      const heatCanvas = document.createElement("canvas");
      row.appendChild(histCanvas);
      row.appendChild(heatCanvas);
      card.appendChild(row);

      const top = document.createElement("div");
      top.className = "topk";
      const entries = (item.top_abs || []).map(
        t => `idx=${{t.index}}, value=${{fmt(t.value)}}, |v|=${{fmt(t.abs)}}`
      );
      top.textContent = entries.length ? `top-|value|: ${{entries.join(" ; ")}}` : "top-|value|: n/a";
      card.appendChild(top);

      requestAnimationFrame(() => {{
        drawHistogram(histCanvas, item.histogram);
        drawHeatmap(heatCanvas, item.heatmap);
      }});

      return card;
    }}

    function asText(v) {{
      if (v === null || v === undefined) return "n/a";
      if (typeof v === "object") return JSON.stringify(v);
      return String(v);
    }}

    function esc(s) {{
      return String(s)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }}

    function modelStructureSvg(meta) {{
      const layerCount = Number(meta.layer_count || 0);
      const hidden = asText(meta.hidden_size);
      const interm = asText(meta.intermediate_size);
      const heads = asText(meta.num_attention_heads);
      const kvHeads = asText(meta.num_key_value_heads);
      const vocab = asText(meta.vocab_size);
      const modelType = esc(meta.model_type || meta.config_class || "unknown");
      const layerText = layerCount ? `Transformer blocks × ${{layerCount}}` : "Transformer blocks";
      const blockPreview = (() => {{
        if (!layerCount) return "Block 0 ...";
        if (layerCount <= 8) return Array.from({{length: layerCount}}, (_, i) => `Block ${{i}}`).join(" • ");
        return `Block 0 • Block 1 • Block 2 • … • Block ${{layerCount - 3}} • Block ${{layerCount - 2}} • Block ${{layerCount - 1}}`;
      }})();

      return `
        <svg class="structure-svg" viewBox="0 0 960 180" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${{modelType}} model structure">
          <defs>
            <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
              <path d="M0,0 L0,6 L9,3 z" fill="#60a5fa"></path>
            </marker>
          </defs>
          <rect x="16" y="20" width="132" height="52" rx="10" fill="#141824" stroke="#252a39"></rect>
          <text x="82" y="42" text-anchor="middle" fill="#e6e9ef" font-size="14" font-family="monospace">Tokens</text>
          <text x="82" y="60" text-anchor="middle" fill="#9ca3af" font-size="11" font-family="monospace">${{modelType}}</text>

          <line x1="148" y1="46" x2="176" y2="46" stroke="#60a5fa" stroke-width="2" marker-end="url(#arrow)"></line>

          <rect x="180" y="20" width="150" height="52" rx="10" fill="#171923" stroke="#252a39"></rect>
          <text x="255" y="42" text-anchor="middle" fill="#60a5fa" font-size="14" font-family="monospace">Embeddings</text>
          <text x="255" y="60" text-anchor="middle" fill="#9ca3af" font-size="11" font-family="monospace">vocab=${{vocab}}</text>

          <line x1="330" y1="46" x2="366" y2="46" stroke="#60a5fa" stroke-width="2" marker-end="url(#arrow)"></line>

          <rect x="370" y="12" width="350" height="68" rx="12" fill="#171923" stroke="#252a39"></rect>
          <text x="545" y="38" text-anchor="middle" fill="#60a5fa" font-size="15" font-family="monospace">${{layerText}}</text>
          <text x="545" y="58" text-anchor="middle" fill="#e6e9ef" font-size="11" font-family="monospace">hidden=${{hidden}} | attn=${{heads}} | kv=${{kvHeads}} | mlp=${{interm}}</text>
          <text x="545" y="76" text-anchor="middle" fill="#9ca3af" font-size="11" font-family="monospace">${{blockPreview}}</text>

          <line x1="720" y1="46" x2="748" y2="46" stroke="#60a5fa" stroke-width="2" marker-end="url(#arrow)"></line>

          <rect x="752" y="20" width="82" height="52" rx="10" fill="#171923" stroke="#252a39"></rect>
          <text x="793" y="43" text-anchor="middle" fill="#60a5fa" font-size="14" font-family="monospace">Norm</text>
          <text x="793" y="60" text-anchor="middle" fill="#9ca3af" font-size="11" font-family="monospace">final</text>

          <line x1="834" y1="46" x2="862" y2="46" stroke="#60a5fa" stroke-width="2" marker-end="url(#arrow)"></line>

          <rect x="866" y="20" width="78" height="52" rx="10" fill="#171923" stroke="#252a39"></rect>
          <text x="905" y="43" text-anchor="middle" fill="#60a5fa" font-size="14" font-family="monospace">LM</text>
          <text x="905" y="60" text-anchor="middle" fill="#9ca3af" font-size="11" font-family="monospace">head</text>

          <text x="24" y="124" fill="#9ca3af" font-size="12" font-family="monospace">model_type=${{modelType}} | layers=${{layerCount || "?"}}</text>
          <text x="24" y="146" fill="#9ca3af" font-size="12" font-family="monospace">This report visualizes per-layer activations from every exported block.</text>
        </svg>
      `;
    }}

    function renderActivationContext(sources) {{
      const root = document.getElementById("activation-context");
      root.innerHTML = "";
      if (!sources?.length) {{
        const card = document.createElement("div");
        card.className = "card";
        card.textContent = "No activation metadata found in input files.";
        root.appendChild(card);
        return;
      }}
      sources.forEach((s) => {{
        const card = document.createElement("div");
        card.className = "card";
        const title = document.createElement("h3");
        title.className = "tensor-name";
        title.textContent = s.source_name || "activation file";
        card.appendChild(title);

        const meta = s.meta || {{}};
        const kv = document.createElement("div");
        kv.className = "kv";
        const fields = [
          ["checkpoint", meta.checkpoint],
          ["dataset", meta.dataset],
          ["text_column", meta.text_column],
          ["num_samples", meta.num_samples],
          ["max_length", meta.max_length],
          ["layers", meta.layers],
          ["model_loader_mode", meta.model_loader_mode],
          ["tokenizer_mode", meta.tokenizer_mode],
          ["avg_nonpad_tokens", meta.avg_nonpad_tokens],
          ["max_nonpad_tokens", meta.max_nonpad_tokens],
          ["device", meta.device],
        ];
        fields.forEach(([k, v]) => {{
          const kEl = document.createElement("div");
          kEl.className = "k";
          kEl.textContent = k;
          const vEl = document.createElement("div");
          vEl.textContent = asText(v);
          kv.appendChild(kEl);
          kv.appendChild(vEl);
        }});
        card.appendChild(kv);

        const previews = meta.sample_previews || [];
        if (previews.length) {{
          const pre = document.createElement("pre");
          pre.className = "preview";
          pre.textContent = previews
            .map((x, i) => `#${{i + 1}} ${{asText(x)}}`)
            .join("\\n\\n");
          card.appendChild(pre);
        }}
        root.appendChild(card);
      }});
    }}

    function renderModelStructure(sources) {{
      const root = document.getElementById("model-structure");
      root.innerHTML = "";
      if (!sources?.length) {{
        const card = document.createElement("div");
        card.className = "card";
        card.textContent = "No model structure metadata found.";
        root.appendChild(card);
        return;
      }}
      sources.forEach((s) => {{
        const meta = s.meta || {{}};
        const card = document.createElement("div");
        card.className = "card";
        const title = document.createElement("h3");
        title.className = "tensor-name";
        title.textContent = s.source_name || "model";
        card.appendChild(title);
        const summary = document.createElement("div");
        summary.className = "kv";
        const fields = [
          ["config_class", meta.config_class],
          ["model_type", meta.model_type],
          ["layer_count", meta.layer_count],
          ["hidden_size", meta.hidden_size],
          ["intermediate_size", meta.intermediate_size],
          ["num_attention_heads", meta.num_attention_heads],
          ["num_key_value_heads", meta.num_key_value_heads],
          ["vocab_size", meta.vocab_size],
        ];
        fields.forEach(([k, v]) => {{
          const kEl = document.createElement("div");
          kEl.className = "k";
          kEl.textContent = k;
          const vEl = document.createElement("div");
          vEl.textContent = asText(v);
          summary.appendChild(kEl);
          summary.appendChild(vEl);
        }});
        card.appendChild(summary);
        const svgWrap = document.createElement("div");
        svgWrap.innerHTML = modelStructureSvg(meta);
        card.appendChild(svgWrap);
        root.appendChild(card);
      }});
    }}

    document.getElementById("meta").textContent =
      `Generated at ${{payload.generated_at}} | weight_tensors=${{payload.weight_count}} | activation_tensors=${{payload.activation_count}}`;

    renderModelStructure(payload.weight_sources);
    renderActivationContext(payload.activation_sources);
    const wRoot = document.getElementById("weights");
    const aRoot = document.getElementById("activations");
    payload.weights.forEach((item) => wRoot.appendChild(tensorCard(item, "weight")));
    payload.activations.forEach((item) => aRoot.appendChild(tensorCard(item, "activation")));
  </script>
</body>
</html>
"""


def write_report(
    output_path: str | Path,
    title: str,
    weight_items: list[dict[str, Any]],
    activation_items: list[dict[str, Any]],
    weight_sources: list[dict[str, Any]] | None = None,
    activation_sources: list[dict[str, Any]] | None = None,
) -> Path:
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "weight_count": len(weight_items),
        "activation_count": len(activation_items),
        "weights": weight_items,
        "activations": activation_items,
        "weight_sources": weight_sources or [],
        "activation_sources": activation_sources or [],
    }
    html = _build_html(payload, title=title)
    output.write_text(html, encoding="utf-8")
    return output
