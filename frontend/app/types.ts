export interface JobRecord {
  id: number;
  title: string;
  company: string;
  company_type: "startup" | "large";
  location: string;
  remote: boolean;
  description: string;
  url: string;
  source: "greenhouse" | "lever" | "ashby";
  posted_at: string | null;
  is_active: boolean;
}

export interface SearchResult {
  job: JobRecord;
  score: number;
  fts_rank: number | null;
  vec_rank: number | null;
}

export interface SearchResponse {
  query: string;
  total: number;
  personalized: boolean;
  results: SearchResult[];
}

export interface UserPreferences {
  user_id: string;
  preferred_roles: string[];
  preferred_locations: string[];
  remote_only: boolean | null;
  company_type: "startup" | "large" | null;
  excluded_companies: string[];
}

export interface ToolCallTrace {
  name: string;
  arguments: Record<string, unknown>;
  result_count: number | null;
}

export interface ChatResponse {
  reply: string;
  user_id: string;
  session_id: string;
  jobs: JobRecord[];
  preferences: UserPreferences;
  tool_calls: ToolCallTrace[];
  is_mock: boolean;
  preference_backend: string;
  session_backend: string;
}

export interface FeedbackStats {
  user_id: string;
  total_events: number;
  positive_events: number;
  negative_events: number;
  profile_ready: boolean;
  backend: string;
}
