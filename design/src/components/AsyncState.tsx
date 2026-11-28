import type { ReactNode } from "react";
import type { ApiError } from "../api/client";
import type { AsyncStatus } from "../api/hooks";

interface AsyncStateViewProps {
  status: AsyncStatus;
  error: ApiError | null;
  onRetry?: () => void;
  loadingMessage?: string;
  emptyTitle?: string;
  emptyMessage?: string;
  notImplementedMessage?: string;
  children: ReactNode;
}

export function AsyncStateView({
  status,
  error,
  onRetry,
  loadingMessage = "Loading from PrivSynth API...",
  emptyTitle = "No data yet",
  emptyMessage = "Run an experiment or upload a dataset to populate this view.",
  notImplementedMessage = "This capability is not implemented in the backend yet (HTTP 501).",
  children,
}: AsyncStateViewProps) {
  if (status === "loading" || status === "idle") {
    return (
      <section className="panel content-panel">
        <p className="muted">{loadingMessage}</p>
      </section>
    );
  }

  if (status === "not_implemented") {
    return (
      <div className="notice notice-yellow">
        <b>Coming soon (HTTP 501)</b>
        <p>{error?.detail || notImplementedMessage}</p>
      </div>
    );
  }

  if (status === "error") {
    return (
      <div className="notice notice-yellow">
        <div className="wide-line">
          <div>
            <b>Request failed</b>
            <p>{error?.detail || "Unable to reach the PrivSynth backend."}</p>
          </div>
          {onRetry && (
            <button className="app-button secondary" onClick={onRetry} type="button">
              Retry
            </button>
          )}
        </div>
      </div>
    );
  }

  if (status === "empty") {
    return (
      <section className="panel content-panel">
        <h2>{emptyTitle}</h2>
        <p className="muted">{emptyMessage}</p>
      </section>
    );
  }

  return <>{children}</>;
}
