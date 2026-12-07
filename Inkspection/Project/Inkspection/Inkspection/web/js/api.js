// Thin wrapper over the backend API. Every function throws an Error with a readable message.

async function req(url, opts = {}) {
  let res;
  try {
    res = await fetch(url, opts);
  } catch (e) {
    throw new Error("The Inkspection server is not reachable. Is it still running?");
  }
  const type = res.headers.get("content-type") || "";
  const body = type.includes("json") ? await res.json() : await res.text();
  if (!res.ok) throw new Error((body && body.error) || `Request failed (${res.status})`);
  return body;
}

export const api = {
  system: () => req("/api/system"),
  cases: (limit = 30) => req(`/api/cases?limit=${limit}`),
  case: (id) => req(`/api/cases/${id}`),
  upload(file) {
    const fd = new FormData();
    fd.append("file", file);
    return req("/api/cases", { method: "POST", body: fd });
  },
  fromSample: (dataset, split, id) =>
    req("/api/cases/from-sample", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dataset, split, id }) }),
  review: (id, body) =>
    req(`/api/cases/${id}/review`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  queue: () => req("/api/review-queue"),
  benchmarks: () => req("/api/benchmarks"),
  benchmark: (id) => req(`/api/benchmarks/${id}`),
  datasets: () => req("/api/datasets"),
  samples: (ds, split, limit = 48) => req(`/api/datasets/${ds}/${split}?limit=${limit}`),
  thumb: (ds, split, id) => `/api/datasets/${ds}/${split}/${id}/thumb`,
  file: (id, name) => `/api/cases/${id}/files/${name}`,
  events: (id) => new EventSource(`/api/cases/${id}/events`),
};
