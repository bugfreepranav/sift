import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import { JobCard } from "../app/components/JobCard";
import {
  buildSearchParams,
  fetchJobDetails,
  fetchUserMetadata,
  formatConstraints,
  makeClientId,
  searchJobs,
  sendFeedbackEvent,
  shouldApplyChatJobs,
  submitChatTurn,
  truncateDescription,
} from "../app/lib";
import type { JobRecord, UserPreferences } from "../app/types";

const SAMPLE_JOB: JobRecord = {
  id: 42,
  title: "Senior Python Backend Engineer",
  company: "Sarvam AI",
  company_type: "startup",
  location: "Bengaluru, India",
  remote: true,
  description: "Build distributed FastAPI services and PostgreSQL pipelines. ".repeat(5),
  url: "https://jobs.ashbyhq.com/sarvam/42",
  source: "ashby",
  posted_at: "2026-12-01T00:00:00Z",
  is_active: true,
};

test("makeClientId uses crypto.randomUUID and falls back safely", () => {
  const id1 = makeClientId("u", { randomUUID: () => "abc-123" });
  assert.equal(id1, "u-abc-123");

  const fallbackA = makeClientId("s", {});
  const fallbackB = makeClientId("s", {});
  assert.match(fallbackA, /^s-/);
  assert.notEqual(fallbackA, fallbackB);
});

test("buildSearchParams trims location and includes optional filters", () => {
  const params = buildSearchParams({
    query: "python backend",
    userId: "u-1",
    location: "  India  ",
    companyType: "startup",
    remoteOnly: true,
    limit: 10,
  });
  assert.equal(params.get("q"), "python backend");
  assert.equal(params.get("user_id"), "u-1");
  assert.equal(params.get("location"), "India");
  assert.equal(params.get("company_type"), "startup");
  assert.equal(params.get("remote"), "true");
  assert.equal(params.get("limit"), "10");

  const minimal = buildSearchParams({ query: "ml", userId: "u-2", location: "   " });
  assert.equal(minimal.has("location"), false);
  assert.equal(minimal.has("company_type"), false);
  assert.equal(minimal.has("remote"), false);
});

test("searchJobs sends X-Sift-User-Id header, AbortSignal, and throws on HTTP error", async () => {
  let seenUrl = "";
  let seenHeader: string | undefined;
  let seenSignal: AbortSignal | null | undefined;
  const controller = new AbortController();

  const okFetch = async (url: string, init?: RequestInit): Promise<Response> => {
    seenUrl = url;
    seenHeader = (init?.headers as Record<string, string>)?.["X-Sift-User-Id"];
    seenSignal = init?.signal;
    return new Response(
      JSON.stringify({
        query: "python",
        total: 1,
        personalized: true,
        results: [{ job: SAMPLE_JOB, score: 0.11, fts_rank: 1, vec_rank: 1 }],
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };

  const data = await searchJobs(
    "http://api.test",
    { query: "python", userId: "u-9", location: "India" },
    okFetch,
    controller.signal,
  );
  assert.equal(data.total, 1);
  assert.equal(data.personalized, true);
  assert.match(seenUrl, /^http:\/\/api\.test\/jobs\/search\?/);
  assert.equal(seenHeader, "u-9");
  assert.equal(seenSignal, controller.signal);

  const errFetch = async (): Promise<Response> => new Response("err", { status: 503 });
  await assert.rejects(
    () => searchJobs("http://api.test", { query: "python", userId: "u-9" }, errFetch),
    /Search failed \(503\)/,
  );
});

test("JobCard renders title, metadata, pills, truncated description, and actions", () => {
  const noop = () => undefined;
  const html = renderToStaticMarkup(
    <JobCard
      job={SAMPLE_JOB}
      onOpen={noop}
      onLike={noop}
      onDismiss={noop}
      onApply={noop}
    />,
  );
  assert.match(html, /Senior Python Backend Engineer/);
  assert.match(html, /Sarvam AI/);
  assert.match(html, /Bengaluru, India/);
  assert.match(html, /Startup/);
  assert.match(html, /Remote/);
  assert.match(html, /ashby/);
  assert.match(html, /Details/);
  assert.match(html, /Like/);
  assert.match(html, /Not interested/);
  assert.match(html, /Apply/);
  assert.match(html, /\.\.\./);

  const largeOnsiteHtml = renderToStaticMarkup(
    <JobCard
      job={{
        ...SAMPLE_JOB,
        company_type: "large",
        remote: false,
        description: "Short JD",
      }}
      onOpen={noop}
      onLike={noop}
      onDismiss={noop}
      onApply={noop}
    />,
  );
  assert.doesNotMatch(largeOnsiteHtml, /class="pill startup"/);
  assert.doesNotMatch(largeOnsiteHtml, />Remote</);
  assert.equal(truncateDescription("Short JD"), "Short JD");
});

test("submitChatTurn and shouldApplyChatJobs handle chat flow and stale guards", async () => {
  let seenBody = "";
  const fakeFetch = async (_url: string, init?: RequestInit): Promise<Response> => {
    seenBody = String(init?.body ?? "");
    return new Response(
      JSON.stringify({
        reply: "Found 1 role",
        user_id: "u-1",
        session_id: "s-1",
        jobs: [SAMPLE_JOB],
        preferences: {
          user_id: "u-1",
          preferred_roles: ["python"],
          preferred_locations: ["India"],
          remote_only: true,
          company_type: "startup",
          excluded_companies: ["Palantir"],
        },
        tool_calls: [{ name: "search_jobs", arguments: { query: "python" }, result_count: 1 }],
        is_mock: true,
        preference_backend: "json",
        session_backend: "memory",
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };

  const resp = await submitChatTurn("http://api.test", "u-1", "s-1", "Find python jobs", fakeFetch);
  assert.equal(resp.is_mock, true);
  assert.equal(JSON.parse(seenBody).session_id, "s-1");
  assert.equal(shouldApplyChatJobs(resp.tool_calls, 2, 2), true);
  assert.equal(shouldApplyChatJobs(resp.tool_calls, 1, 2), false);
  assert.equal(
    shouldApplyChatJobs([{ name: "save_preferences", arguments: {}, result_count: null }], 2, 2),
    false,
  );
  assert.equal(
    formatConstraints(resp.preferences),
    "startup | remote only | locations: India | excluded: Palantir",
  );

  const errFetch = async (): Promise<Response> => new Response("bad", { status: 403 });
  await assert.rejects(
    () => submitChatTurn("http://api.test", "u-1", "s-1", "hi", errFetch),
    /Chat failed \(403\)/,
  );
});

test("sendFeedbackEvent, fetchJobDetails, and fetchUserMetadata mock network flows", async () => {
  const seen: Array<{ url: string; method: string; header?: string; body?: string }> = [];
  const fakeFetch = async (url: string, init?: RequestInit): Promise<Response> => {
    seen.push({
      url,
      method: init?.method ?? "GET",
      header: (init?.headers as Record<string, string>)?.["X-Sift-User-Id"],
      body: init?.body ? String(init.body) : undefined,
    });
    if (url.endsWith("/feedback") && init?.method === "POST") {
      return new Response(
        JSON.stringify({
          user_id: "u-1",
          total_events: 1,
          positive_events: 1,
          negative_events: 0,
          profile_ready: true,
          backend: "json",
        }),
        { status: 200 },
      );
    }
    if (url.endsWith("/jobs/42")) {
      return new Response(JSON.stringify(SAMPLE_JOB), { status: 200 });
    }
    if (url.includes("/preferences/")) {
      const prefs: UserPreferences = {
        user_id: "u-1",
        preferred_roles: [],
        preferred_locations: [],
        remote_only: null,
        company_type: null,
        excluded_companies: [],
      };
      return new Response(JSON.stringify(prefs), { status: 200 });
    }
    return new Response(
      JSON.stringify({
        stats: {
          user_id: "u-1",
          total_events: 0,
          positive_events: 0,
          negative_events: 0,
          profile_ready: false,
          backend: "json",
        },
        events: [],
      }),
      { status: 200 },
    );
  };

  const stats = await sendFeedbackEvent("http://api.test", "u-1", 42, "save", 30, fakeFetch);
  assert.equal(stats?.profile_ready, true);
  assert.equal(JSON.parse(seen[0].body ?? "{}").event_type, "save");
  assert.equal(seen[0].header, "u-1");

  const detail = await fetchJobDetails("http://api.test", "u-1", 42, fakeFetch);
  assert.equal(detail?.id, 42);

  const meta = await fetchUserMetadata("http://api.test", "u-1", fakeFetch);
  assert.equal(meta.prefs?.user_id, "u-1");
  assert.equal(meta.stats?.total_events, 0);

  const failedFb = await sendFeedbackEvent(
    "http://api.test",
    "u-1",
    42,
    "dismiss",
    1,
    async () => new Response("err", { status: 500 }),
  );
  assert.equal(failedFb, null);
});
