// the reactflow helpers used by chaiNNer's migrations
export const isNode = (el) => 'id' in el && !('source' in el) && !('target' in el);
export const isEdge = (el) => 'id' in el && 'source' in el && 'target' in el;
export const getConnectedEdges = (nodes, edges) => {
  const ids = new Set(nodes.map((n) => n.id));
  return edges.filter((e) => ids.has(e.source) || ids.has(e.target));
};
export const getOutgoers = (node, nodes, edges) => {
  const targets = new Set(edges.filter((e) => e.source === node.id).map((e) => e.target));
  return nodes.filter((n) => targets.has(n.id));
};
