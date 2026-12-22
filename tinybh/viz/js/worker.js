const NODE_PADDING = 10;
const rectDims = (lw, lh) => ({ width:lw+NODE_PADDING*2, height:lh+NODE_PADDING*2, labelWidth:lw, labelHeight:lh });

const canvas = new OffscreenCanvas(0, 0);
const ctx = canvas.getContext("2d");
const monoCanvas = new OffscreenCanvas(0, 0);
const monoCtx = monoCanvas.getContext("2d");
const LINE_HEIGHT = 16;
monoCtx.font = `14px/${LINE_HEIGHT}px monospace`;

onmessage = (e) => {
  try {
    const { data, opts } = e.data;
    const g = new dagre.graphlib.Graph({ compound: true }).setDefaultEdgeLabel(function() { return {}; });
    layoutUOp(g, data, opts);
    postMessage({result: dagre.graphlib.json.write(g)});
    self.close();
  } catch (err) {
    postMessage({error: err.stack || err.message || String(err)});
    self.close();
  }
}

const layoutUOp = (g, { graph, change }, opts) => {
  const lineHeight = 14;
  g.setGraph({ rankdir: "LR", font:"sans-serif", lh:lineHeight });
  ctx.font = `300 ${lineHeight}px ${g.graph().font}`;
  if (change?.length) g.setNode("overlay", {label:"", labelWidth:0, labelHeight:0, labelX:0, className:"overlay"});
  let callCount = 0;
  for (const [k, {label, src, color, exclude, addrspace}] of Object.entries(graph)) {
    // adjust node dims by label size (excluding escape codes) + add padding
    let dims, source, lang;
    if (label.startsWith("SOURCE\n")) {
      source = label.slice("SOURCE\n".length); lang = "cpp";
      const lines = source.split("\n");
      let width = 0;
      for (const line of lines) width = Math.max(width, monoCtx.measureText(line).width);
      dims = rectDims(width, lines.length*LINE_HEIGHT);
    } else {
      let [width, height] = [0, 0];
      for (line of label.replace(/\u001B\[(?:K|.*?m)/g, "").split("\n")) {
        width = Math.max(width, ctx.measureText(line).width);
        height += lineHeight;
      }
      dims = rectDims(width, height);
    }
    const op = label.split("\n", 1)[0];
    const callNode = op === "CALL" || op === "PROGRAM";
    const collapsePorts = op === "CALL" ? [0] : op === "PROGRAM" ? [0, 1] : null;
    if (callNode) callCount++;
    g.setNode(k, {...dims, label, labelX:0, id:k, color, callNode, collapsePorts, exclude, addrspace, source, lang,
      className:label.startsWith("REWRITE_ERROR") ? "err" : null});
    // add edges
    const edgeCounts = {};
    for (const [_, s] of src) edgeCounts[s] = (edgeCounts[s] || 0)+1;
    for (const [port, s] of src) g.setEdge(s, k, { label: edgeCounts[s] > 1 ? {type:"tag", text:edgeCounts[s]} : {type:"port", text:port},
      ...(collapsePorts?.includes(port) && {color:"#a0a1b8"})});
    if (change?.includes(parseInt(k))) g.setParent(k, "overlay");
  }
  // optionally hide nodes from the layout
  if (!opts.showSink) {
    for (const n of g.nodes()) {
      const node = g.node(n);
      if ((node.label === "SINK" || node.label.startsWith("SINK\n")) && (g.successors(n) || []).length === 0) g.removeNode(n);
    }
  }
  if (!opts.showIndexing) {
    for (const n of g.nodes()) {
      const node = g.node(n);
      if (node.label.includes("dtypes.weakint")) g.removeNode(n);
    }
  }
  // optionally remove node srcs, track affected nodes
  const disconnected = new Set();
  const CALL_TAG_WIDTH = 14;
  for (const n of g.nodes()) {
    const node = g.node(n);
    for (const consumerId of (g.successors(n) || [])) {
      const consumer = g.node(consumerId);
      // add +- toggle if this consumer has collapsible sources
      const edge = g.edge(n, consumerId);
      const collapsible = consumer.collapsePorts != null ? (consumer.collapsePorts.includes(edge?.label?.text) || node.exclude) : node.exclude;
      if (!collapsible) continue;
      consumer.collapsible = true;
      // increase width of call/function/program nodes to make space for a toggle
      if (consumer.collapsePorts != null) { consumer.width = consumer.labelWidth+NODE_PADDING*2+CALL_TAG_WIDTH; consumer.labelX = CALL_TAG_WIDTH/2; }
      // make sources invisible if UI has toggled it off
      const collapsed = consumer.callNode ? opts.showCallSrc === opts.callSrcMask.has(consumerId) : !opts.expandedNodes.has(consumerId);
      if (!collapsed) continue;
      consumer.collapsed = true;
      g.removeEdge(n, consumerId);
      disconnected.add(n);
    }
  }
  // remove nodes that are now disconnected (no successors), only from affected subtree
  let changed = true;
  while (changed) {
    changed = false;
    for (const n of disconnected) {
      if (!g.hasNode(n)) continue;
      if ((g.successors(n) || []).length === 0) {
        for (const pred of (g.predecessors(n) || [])) disconnected.add(pred);
        g.removeNode(n);
        changed = true;
      }
    }
  }
  g.graph().callCount = callCount;
  dagre.layout(g);
  // remove overlay node if it's empty
  if (!g.node("overlay")?.width) g.removeNode("overlay");
}
