import { truncateDescription } from "../lib";
import type { JobRecord } from "../types";

export interface JobCardProps {
  job: JobRecord;
  onOpen: (job: JobRecord) => void;
  onLike: (jobId: number) => void;
  onDismiss: (jobId: number) => void;
  onApply: (jobId: number) => void;
}

export function JobCard({
  job,
  onOpen,
  onLike,
  onDismiss,
  onApply,
}: JobCardProps) {
  return (
    <article className="job-card">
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
      <p className="job-desc">{truncateDescription(job.description)}</p>
      <div className="row">
        <button
          type="button"
          className="secondary"
          onClick={() => onOpen(job)}
        >
          Details
        </button>
        <button
          type="button"
          className="secondary"
          onClick={() => onLike(job.id)}
        >
          Like
        </button>
        <button
          type="button"
          className="secondary"
          onClick={() => onDismiss(job.id)}
        >
          Not interested
        </button>
        <a
          href={job.url}
          target="_blank"
          rel="noreferrer"
          onClick={() => onApply(job.id)}
          style={{ fontSize: "0.85rem", marginLeft: "auto" }}
        >
          Apply &rarr;
        </a>
      </div>
    </article>
  );
}
