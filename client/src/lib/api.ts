export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "") ||
  "http://localhost:8000";

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  model_loaded: boolean;
  device: string;
}

export interface PipelineStage {
  id: string;
  label: string;
  status: string;
  detail: string;
}

export interface PipelineStatusResponse {
  service: string;
  model_loaded: boolean;
  active_model: string;
  device: string;
  max_upload_mb: number;
  max_video_seconds: number;
  target_fps: number;
  allowed_extensions: string[];
  stages: PipelineStage[];
}

export interface TranscribeQueuedResponse {
  job_id: string;
  status: string;
  filename: string;
  size_bytes: number;
}

export interface JobResultResponse {
  job_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  stage: string;
  filename: string;
  content_type: string | null;
  size_bytes: number;
  transcript: string | null;
  polished_transcript: string | null;
  confidence: number | null;
  mouth_preview_data_url: string | null;
  duration_seconds: number | null;
  fps: number | null;
  frame_count: number | null;
  device: string | null;
  processing_ms: number | null;
  error: string | null;
}

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed with status ${res.status}`;
    try {
      const data = (await res.json()) as { detail?: string };
      if (data?.detail) {
        message = data.detail;
      }
    } catch {
      const text = await res.text();
      if (text) message = text;
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, { cache: "no-store" });
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchPipelineStatus(): Promise<PipelineStatusResponse> {
  const res = await fetch(`${API_BASE_URL}/api/pipeline`, {
    cache: "no-store",
  });
  return parseJsonOrThrow<PipelineStatusResponse>(res);
}

export async function submitTranscription(
  file: File
): Promise<TranscribeQueuedResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE_URL}/api/transcribe`, {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow<TranscribeQueuedResponse>(res);
}

export async function fetchJobResult(jobId: string): Promise<JobResultResponse> {
  const res = await fetch(`${API_BASE_URL}/api/result/${jobId}`, {
    cache: "no-store",
  });
  return parseJsonOrThrow<JobResultResponse>(res);
}
