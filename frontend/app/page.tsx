"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import type {
  ChatResponse,
  FeedbackStats,
  JobRecord,
  SearchResponse,
  UserPreferences,
} from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const USER_STORAGE_KEY = "sift_user_id";
const SESSION_STORAGE_KEY = "sift_session_id";

function makeClientId(prefix: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}-${crypto.randomUUID()}`;
  }
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

const INITIAL_GREETING =
  "Ask me for tech roles (e.g., 'Find Python backend jobs at startups in India' or 'Remember I only want remote roles').";

interface UiMessage {
  role: "user" | "assistant";
  content: string;
  isMock?: boolean;
}

export default function HomePage() {
  const [query, setQuery] = useState("backend python");
  const [location, setLocation] = useState("");
  const [companyType, setCompanyType] = useState<"" | "startup" | "large">("");
  const [remoteOnly, setRemoteOnly] = useState(false);

  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [personalized, setPersonalized] = useState(false);
  const [loadingJobs, setLoadingJobs] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [userId, setUserId] = useState("");
  const [sessionId, setSessionId] = useState("");

  const [chatInput, setChatInput] = useState("");
  const [messages, setMessages] = useState<UiMessage[]>([
    {
      role: "assistant",
      content: INITIAL_GREETING,
    },
  ]);
  const [sendingChat, setSendingChat] = useState(false);
  const [prefs, setPrefs] = useState<UserPreferences | null>(null);
  const [fbStats, setFbStats] = useState<FeedbackStats | null>(null);
  const [selectedJob, setSelectedJob] = useState<JobRecord | null>(null);
  const openedAtRef = useRef<number | null>(null);
  const searchAbortRef = useRef<AbortController | null>(null);
  const searchSeqRef = useRef(0);
  const debounceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const isFirstLoadRef = useRef(true);
  const hasUsedChatRef = useRef(false);

  const fetchSearch = useCallback(async () => {
    if (!userId) return;
    if (debounceTimerRef.current !== null) {
      clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    searchAbortRef.current?.abort();
    const controller = new AbortController();
    searchAbortRef.current = controller;
    const seq = ++searchSeqRef.current;

    setLoadingJobs(true);
    setErrorMsg(null);
    try {
      const params = new URLSearchParams({
        q: query,
        limit: "25",
        user_id: userId,
      });
      if (location.trim()) params.set("location", location.trim());
      if (companyType) params.set("company_type", companyType);
      if (remoteOnly) params.set("remote", "true");

      const res = await fetch(`${API_BASE}/jobs/search?${params.toString()}`, {
        signal: controller.signal,
        headers: { "X-Sift-User-Id": userId },
      });
      if (!res.ok) throw new Error(`Search failed (${res.status})`);
      const data: SearchResponse = await res.json();
      if (controller.signal.aborted || seq !== searchSeqRef.current) return;
      setJobs(data.results.map((item) => item.job));
      setPersonalized(data.personalized);
    } catch (err) {
      if (
        (err instanceof DOMException && err.name === "AbortError") ||
        controller.signal.aborted ||
        seq !== searchSeqRef.current
      ) {
        return;
      }
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to reach Sift API",
      );
    } finally {
      if (seq === searchSeqRef.current) {
        setLoadingJobs(false);
      }
    }
  }, [userId, query, location, companyType, remoteOnly]);

  const loadMetadata = useCallback(async () => {
    if (!userId) return;
    try {
      const headers = { "X-Sift-User-Id": userId };
      const [prefRes, fbRes] = await Promise.all([
        fetch(`${API_BASE}/preferences/${encodeURIComponent(userId)}`, { headers }),
        fetch(`${API_BASE}/feedback/${encodeURIComponent(userId)}`, { headers }),
      ]);
      if (prefRes.ok) setPrefs(await prefRes.json());
      if (fbRes.ok) {
        const fbData = await fbRes.json();
        setFbStats(fbData.stats);
      }
    } catch {
      // Backend might still be starting during static render.
    }
  }, [userId]);

  useEffect(() => {
    let resolvedUser = window.localStorage.getItem(USER_STORAGE_KEY);
    if (!resolvedUser) {
      resolvedUser = makeClientId("u");
      window.localStorage.setItem(USER_STORAGE_KEY, resolvedUser);
    }
    let resolvedSession = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
    if (!resolvedSession) {
      resolvedSession = makeClientId("s");
      window.sessionStorage.setItem(SESSION_STORAGE_KEY, resolvedSession);
    }
    setUserId(resolvedUser);
    setSessionId(resolvedSession);
  }, []);

  useEffect(() => {
    void loadMetadata();
    return () => {
      searchAbortRef.current?.abort();
    };
  }, [loadMetadata]);

  useEffect(() => {
    if (!userId) return;
    if (isFirstLoadRef.current) {
      isFirstLoadRef.current = false;
      void fetchSearch();
      return;
    }
    debounceTimerRef.current = setTimeout(() => {
      debounceTimerRef.current = null;
      void fetchSearch();
    }, 300);

    return () => {
      if (debounceTimerRef.current !== null) {
        clearTimeout(debounceTimerRef.current);
        debounceTimerRef.current = null;
      }
    };
  }, [fetchSearch]);

  const sendFeedback = async (
    jobId: number,
    eventType: "click" | "dwell" | "save" | "dismiss",
    dwellSeconds = 0,
  ) => {
    if (!userId) return;
    try {
      const res = await fetch(`${API_BASE}/feedback`, {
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
      if (res.ok) {
        setFbStats(await res.json());
      }
    } catch {
      // Non-fatal telemetry failure.
    }
  };

  const openJob = async (job: JobRecord) => {
    openedAtRef.current = Date.now();
    setSelectedJob(job);
    void sendFeedback(job.id, "click", 0);
    try {
      const res = await fetch(`${API_BASE}/jobs/${job.id}`);
      if (res.ok) setSelectedJob(await res.json());
    } catch {
      // Keep card snapshot if detail fetch fails.
    }
  };

  const closeJob = () => {
    if (selectedJob && openedAtRef.current !== null) {
      const dwellSeconds = Math.max(
        0,
        (Date.now() - openedAtRef.current) / 1000,
      );
      void sendFeedback(selectedJob.id, "dwell", Number(dwellSeconds.toFixed(1)));
    }
    openedAtRef.current = null;
    setSelectedJob(null);
  };

  const resetChatSession = () => {
    const nextSession = makeClientId("s");
    window.sessionStorage.setItem(SESSION_STORAGE_KEY, nextSession);
    setSessionId(nextSession);
    setMessages([{ role: "assistant", content: INITIAL_GREETING }]);
  };

  const handleChatSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const text = chatInput.trim();
    if (!text || sendingChat || !userId || !sessionId) return;

    hasUsedChatRef.current = true;
    if (debounceTimerRef.current !== null) {
      clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    searchAbortRef.current?.abort();
    const chatSeq = ++searchSeqRef.current;

    setMessages((prev) => [...prev, { role: "user", content: text }]);
    setChatInput("");
    setSendingChat(true);
    setErrorMsg(null);

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Sift-User-Id": userId,
        },
        body: JSON.stringify({
          user_id: userId,
          session_id: sessionId,
          message: text,
        }),
      });
      if (!res.ok) throw new Error(`Chat failed (${res.status})`);
      const data: ChatResponse = await res.json();
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: data.reply, isMock: data.is_mock },
      ]);
      setPrefs(data.preferences);
      const ranChatSearch = data.tool_calls.some(
        (tc) => tc.name === "search_jobs" || tc.name === "get_job_details",
      );
      if (
        hasUsedChatRef.current &&
        chatSeq === searchSeqRef.current &&
        ranChatSearch
      ) {
        setJobs(data.jobs);
        setPersonalized(false);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Chat request failed");
    } finally {
      setSendingChat(false);
    }
  };

  const handleSearchSubmit = (e: FormEvent) => {
    e.preventDefault();
    void fetchSearch();
  };

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brand">
          <h1>Sift</h1>
          <p>Startup &amp; India/Remote Tech Role Discovery</p>
        </div>
        <div className="status-row">
          {personalized && (
            <span className="pill accent">Rocchio Personalized</span>
          )}
          {fbStats && (
            <span className="pill">
              Signals: {fbStats.positive_events}+ / {fbStats.negative_events}-
            </span>
          )}
        </div>
      </header>

      {errorMsg && (
        <div className="panel" style={{ marginBottom: 14, borderColor: "#fca5a5" }}>
          <strong>API Error:</strong> {errorMsg}
        </div>
      )}

      <div className="grid">
        <section className="panel" aria-label="Chat Assistant">
          <div className="job-head" style={{ marginBottom: 8 }}>
            <h2 style={{ margin: 0 }}>Job Agent Chat</h2>
            <button
              type="button"
              className="secondary"
              onClick={resetChatSession}
              style={{ fontSize: "0.8rem" }}
            >
              New chat
            </button>
          </div>
          <div className="chat-log">
            {messages.map((msg, idx) => (
              <div key={idx} className={`msg ${msg.role}`}>
                {msg.content}
                {msg.isMock && (
                  <div style={{ marginTop: 6 }}>
                    <span className="pill mock">Mock LLM Mode</span>
                  </div>
                )}
              </div>
            ))}
          </div>

          <form onSubmit={handleChatSubmit} className="row">
            <input
              type="text"
              className="grow"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Ask about roles or set preferences..."
            />
            <button type="submit" disabled={sendingChat}>
              {sendingChat ? "..." : "Send"}
            </button>
          </form>

          {prefs && (
            <div className="prefs-box">
              <strong>Saved Constraints:</strong>{" "}
              {prefs.company_type || "any company"} |{" "}
              {prefs.remote_only === true
                ? "remote only"
                : prefs.remote_only === false
                  ? "onsite/hybrid"
                  : "remote or onsite"}{" "}
              | locations:{" "}
              {prefs.preferred_locations.length
                ? prefs.preferred_locations.join(", ")
                : "any"}
              {prefs.excluded_companies.length > 0 &&
                ` | excluded: ${prefs.excluded_companies.join(", ")}`}
            </div>
          )}
        </section>

        <section className="panel" aria-label="Job Results">
          <h2>Hybrid Search Results ({jobs.length})</h2>
          <form onSubmit={handleSearchSubmit} className="row">
            <input
              type="text"
              className="grow"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Role, stack, or keywords..."
            />
            <input
              type="text"
              value={location}
              onChange={(e) => setLocation(e.target.value)}
              placeholder="Location (e.g. India)"
              style={{ width: 155 }}
            />
            <select
              value={companyType}
              onChange={(e) =>
                setCompanyType(e.target.value as "" | "startup" | "large")
              }
            >
              <option value="">All sizes</option>
              <option value="startup">Startups</option>
              <option value="large">Large</option>
            </select>
            <label className="row" style={{ fontSize: "0.85rem" }}>
              <input
                type="checkbox"
                checked={remoteOnly}
                onChange={(e) => setRemoteOnly(e.target.checked)}
              />
              Remote
            </label>
            <button type="submit" disabled={loadingJobs}>
              {loadingJobs ? "Searching..." : "Search"}
            </button>
          </form>

          <div className="jobs-list">
            {jobs.map((job) => (
              <article key={job.id} className="job-card">
                <div className="job-head">
                  <div>
                    <h3 className="job-title">{job.title}</h3>
                    <div className="job-meta">
                      <strong>{job.company}</strong> · {job.location}
                    </div>
                  </div>
                  <div className="row">
                    {job.company_type === "startup" && (
                      <span className="pill startup">Startup</span>
                    )}
                    {job.remote && <span className="pill accent">Remote</span>}
                    <span className="pill">{job.source}</span>
                  </div>
                </div>
                <p className="job-desc">
                  {job.description.slice(0, 190)}
                  {job.description.length > 190 ? "..." : ""}
                </p>
                <div className="row">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => void openJob(job)}
                  >
                    Details
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => void sendFeedback(job.id, "save", 30)}
                  >
                    Like
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => void sendFeedback(job.id, "dismiss", 1)}
                  >
                    Not interested
                  </button>
                  <a
                    href={job.url}
                    target="_blank"
                    rel="noreferrer"
                    onClick={() => void sendFeedback(job.id, "click", 10)}
                    style={{ fontSize: "0.85rem", marginLeft: "auto" }}
                  >
                    Apply &rarr;
                  </a>
                </div>
              </article>
            ))}
            {!loadingJobs && jobs.length === 0 && (
              <p style={{ color: "var(--muted)" }}>
                No matching active tech roles found.
              </p>
            )}
          </div>
        </section>
      </div>

      {selectedJob && (
        <div className="modal-backdrop" onClick={closeJob}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="job-head">
              <div>
                <h2 style={{ margin: 0 }}>{selectedJob.title}</h2>
                <p className="job-meta">
                  {selectedJob.company} · {selectedJob.location} ·{" "}
                  {selectedJob.remote ? "Remote" : "Onsite/Hybrid"}
                </p>
              </div>
              <button type="button" className="secondary" onClick={closeJob}>
                Close
              </button>
            </div>
            <p style={{ whiteSpace: "pre-wrap", fontSize: "0.92rem" }}>
              {selectedJob.description}
            </p>
            <div className="row" style={{ marginTop: 14 }}>
              <a href={selectedJob.url} target="_blank" rel="noreferrer">
                Open Original Posting &rarr;
              </a>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
