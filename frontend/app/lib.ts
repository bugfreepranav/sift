import type {
  ChatResponse,
  FeedbackStats,
  JobRecord,
  SearchResponse,
  ToolCallTrace,
  UserPreferences,
} from "./types";

export type FetchLike = (
  input: string,
  init?: RequestInit,
) => Promise<Response>;

export interface SearchParamsInput {
  query: string;
  userId: string;
  location?: string;
  companyType?: "" | "startup" | "large";
  remoteOnly?: boolean;
  limit?: number;
}

export function makeClientId(
  prefix: string,
  cryptoImpl: { randomUUID?: () => string } | undefined = typeof crypto !==
  "undefined"
    ? crypto
    : undefined,
): string {
  if (cryptoImpl && typeof cryptoImpl.randomUUID === "function") {
    return `${prefix}-${cryptoImpl.randomUUID()}`;
  }
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export function buildSearchParams(input: SearchParamsInput): URLSearchParams {
  const params = new URLSearchParams({
    q: input.query,
    limit: String(input.limit ?? 25),
    user_id: input.userId,
  });
  const loc = input.location?.trim();
  if (loc) params.set("location", loc);
  if (input.companyType) params.set("company_type", input.companyType);
  if (input.remoteOnly) params.set("remote", "true");
  return params;
}

export function truncateDescription(description: string, maxLen = 190): string {
  if (description.length <= maxLen) return description;
  return `${description.slice(0, maxLen)}...`;
}

export function formatConstraints(prefs: UserPreferences): string {
  const company = prefs.company_type || "any company";
  const remote =
    prefs.remote_only === true
      ? "remote only"
      : prefs.remote_only === false
        ? "onsite/hybrid"
        : "remote or onsite";
  const locations = prefs.preferred_locations.length
    ? prefs.preferred_locations.join(", ")
    : "any";
  const excluded =
    prefs.excluded_companies.length > 0
      ? ` | excluded: ${prefs.excluded_companies.join(", ")}`
      : "";
  return `${company} | ${remote} | locations: ${locations}${excluded}`;
}

export function shouldApplyChatJobs(
  toolCalls: ToolCallTrace[],
  chatSeq: number,
  currentSeq: number,
): boolean {
  if (chatSeq !== currentSeq) return false;
  return toolCalls.some(
    (tc) => tc.name === "search_jobs" || tc.name === "get_job_details",
  );
}

export async function searchJobs(
  apiBase: string,
  input: SearchParamsInput,
  fetchImpl: FetchLike = fetch,
  signal?: AbortSignal,
): Promise<SearchResponse> {
  const params = buildSearchParams(input);
  const res = await fetchImpl(`${apiBase}/jobs/search?${params.toString()}`, {
    signal,
    headers: { "X-Sift-User-Id": input.userId },
  });
  if (!res.ok) {
    throw new Error(`Search failed (${res.status})`);
  }
  return (await res.json()) as SearchResponse;
}

export async function fetchUserMetadata(
  apiBase: string,
  userId: string,
  fetchImpl: FetchLike = fetch,
): Promise<{ prefs: UserPreferences | null; stats: FeedbackStats | null }> {
  const headers = { "X-Sift-User-Id": userId };
  const [prefRes, fbRes] = await Promise.all([
    fetchImpl(`${apiBase}/preferences/${encodeURIComponent(userId)}`, {
      headers,
    }),
    fetchImpl(`${apiBase}/feedback/${encodeURIComponent(userId)}`, { headers }),
  ]);
  const prefs = prefRes.ok
    ? ((await prefRes.json()) as UserPreferences)
    : null;
  let stats: FeedbackStats | null = null;
  if (fbRes.ok) {
    const fbData = (await fbRes.json()) as { stats: FeedbackStats };
    stats = fbData.stats;
  }
  return { prefs, stats };
}

export async function sendFeedbackEvent(
  apiBase: string,
  userId: string,
  jobId: number,
  eventType: "click" | "dwell" | "save" | "dismiss",
  dwellSeconds = 0,
  fetchImpl: FetchLike = fetch,
): Promise<FeedbackStats | null> {
  const res = await fetchImpl(`${apiBase}/feedback`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Sift-User-Id": userId,
    },
    body: JSON.stringify({
      user_id: userId,
      job_id: jobId,
      event_type: eventType,
      dwell_seconds: dwellSeconds,
    }),
  });
  if (!res.ok) return null;
  return (await res.json()) as FeedbackStats;
}

export async function fetchJobDetails(
  apiBase: string,
  userId: string,
  jobId: number,
  fetchImpl: FetchLike = fetch,
): Promise<JobRecord | null> {
  const res = await fetchImpl(`${apiBase}/jobs/${jobId}`, {
    headers: { "X-Sift-User-Id": userId },
  });
  if (!res.ok) return null;
  return (await res.json()) as JobRecord;
}

export async function submitChatTurn(
  apiBase: string,
  userId: string,
  sessionId: string,
  message: string,
  fetchImpl: FetchLike = fetch,
): Promise<ChatResponse> {
  const res = await fetchImpl(`${apiBase}/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Sift-User-Id": userId,
    },
    body: JSON.stringify({
      user_id: userId,
      session_id: sessionId,
      message,
    }),
  });
  if (!res.ok) {
    throw new Error(`Chat failed (${res.status})`);
  }
  return (await res.json()) as ChatResponse;
}
