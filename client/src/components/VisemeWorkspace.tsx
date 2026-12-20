"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  API_BASE_URL,
  fetchHealth,
  fetchJobResult,
  fetchPipelineStatus,
  submitTranscription,
  type HealthResponse,
  type JobResultResponse,
  type PipelineStatusResponse,
} from "@/lib/api";

const STAGE_LABELS: Record<string, string> = {
  queued: "Queued for processing...",
  validating: "Validating video format & duration...",
  converting_fps: "Normalizing video to 25 fps with ffmpeg...",
  detecting_face: "Detecting face & cropping 96×96 mouth ROI...",
  transcribing: "Running Auto-AVSR lip-to-text inference...",
  completed: "Transcription complete",
  failed: "Processing failed",
};

function pickRecorderMimeType(): string | undefined {
  if (typeof MediaRecorder === "undefined") return undefined;
  const candidates = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type));
}

export default function VisemeWorkspace() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [pipeline, setPipeline] = useState<PipelineStatusResponse | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [checking, setChecking] = useState<boolean>(true);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [activeJob, setActiveJob] = useState<JobResultResponse | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);

  const [cameraActive, setCameraActive] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [recordDurationSec, setRecordDurationSec] = useState<number>(5);
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [recordElapsedSec, setRecordElapsedSec] = useState<number>(0);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recordTimerRef = useRef<number | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  const fetchBackendData = useCallback(async () => {
    const [healthData, pipelineData] = await Promise.all([
      fetchHealth(),
      fetchPipelineStatus(),
    ]);
    return { healthData, pipelineData };
  }, []);

  const applyBackendSuccess = useCallback(
    (healthData: HealthResponse, pipelineData: PipelineStatusResponse) => {
      setHealth(healthData);
      setPipeline(pipelineData);
      setBackendError(null);
    },
    []
  );

  const applyBackendFailure = useCallback((err: unknown) => {
    setHealth(null);
    setPipeline(null);
    setBackendError(
      err instanceof Error ? err.message : "Failed to connect to backend."
    );
  }, []);

  const handleRefresh = async () => {
    setChecking(true);
    setBackendError(null);
    try {
      const { healthData, pipelineData } = await fetchBackendData();
      applyBackendSuccess(healthData, pipelineData);
    } catch (err) {
      applyBackendFailure(err);
    } finally {
      setChecking(false);
    }
  };

  useEffect(() => {
    let active = true;
    fetchBackendData()
      .then(({ healthData, pipelineData }) => {
        if (active) applyBackendSuccess(healthData, pipelineData);
      })
      .catch((err) => {
        if (active) applyBackendFailure(err);
      })
      .finally(() => {
        if (active) setChecking(false);
      });

    return () => {
      active = false;
      if (pollTimerRef.current !== null) {
        window.clearTimeout(pollTimerRef.current);
      }
      if (recordTimerRef.current !== null) {
        window.clearInterval(recordTimerRef.current);
      }
      streamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, [fetchBackendData, applyBackendSuccess, applyBackendFailure]);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const pollJobUntilDone = useCallback((jobId: string) => {
    const tick = async () => {
      try {
        const job = await fetchJobResult(jobId);
        setActiveJob(job);
        if (job.status === "completed") {
          setSubmitting(false);
          setJobError(null);
          return;
        }
        if (job.status === "failed") {
          setSubmitting(false);
          setJobError(job.error ?? "Lip-reading failed.");
          return;
        }
        pollTimerRef.current = window.setTimeout(() => void tick(), 500);
      } catch (err) {
        setSubmitting(false);
        setJobError(
          err instanceof Error ? err.message : "Failed to poll job status."
        );
      }
    };
    void tick();
  }, []);

  const enqueueVideoFile = useCallback(
    async (file: File) => {
      stopPolling();
      setSubmitting(true);
      setJobError(null);
      setActiveJob(null);

      try {
        const queued = await submitTranscription(file);
        setActiveJob({
          job_id: queued.job_id,
          status: "queued",
          stage: "queued",
          filename: queued.filename,
          content_type: file.type || null,
          size_bytes: queued.size_bytes,
          transcript: null,
          polished_transcript: null,
          confidence: null,
          mouth_preview_data_url: null,
          duration_seconds: null,
          fps: null,
          frame_count: null,
          device: null,
          processing_ms: null,
          error: null,
        });
        pollJobUntilDone(queued.job_id);
      } catch (err) {
        setSubmitting(false);
        setJobError(
          err instanceof Error ? err.message : "Failed to upload video."
        );
      }
    },
    [pollJobUntilDone]
  );

  const stopRecordingTimer = () => {
    if (recordTimerRef.current !== null) {
      window.clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
  };

  const toggleCamera = async () => {
    setCameraError(null);
    if (cameraActive) {
      if (isRecording && recorderRef.current?.state === "recording") {
        recorderRef.current.stop();
      }
      stopRecordingTimer();
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      setIsRecording(false);
      setCameraActive(false);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 25 },
        },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setCameraActive(true);
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? err.message
          : "Unable to access webcam. Check browser permissions."
      );
    }
  };

  const startClipRecording = () => {
    if (!streamRef.current || isRecording || submitting) return;
    setCameraError(null);

    const mimeType = pickRecorderMimeType();
    let recorder: MediaRecorder;
    try {
      recorder = mimeType
        ? new MediaRecorder(streamRef.current, { mimeType })
        : new MediaRecorder(streamRef.current);
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? err.message
          : "Browser MediaRecorder is not supported."
      );
      return;
    }

    const chunks: BlobPart[] = [];
    recorder.ondataavailable = (ev) => {
      if (ev.data.size > 0) chunks.push(ev.data);
    };
    recorder.onstop = () => {
      stopRecordingTimer();
      setIsRecording(false);
      setRecordElapsedSec(0);
      if (chunks.length === 0) {
        setCameraError("Recorded clip was empty. Please try again.");
        return;
      }
      const blob = new Blob(chunks, { type: recorder.mimeType || "video/webm" });
      const file = new File([blob], `webcam_${Date.now()}.webm`, {
        type: blob.type || "video/webm",
      });
      void enqueueVideoFile(file);
    };

    recorderRef.current = recorder;
    setIsRecording(true);
    setRecordElapsedSec(0);
    recorder.start(250);

    const startedAt = Date.now();
    recordTimerRef.current = window.setInterval(() => {
      const elapsed = Math.floor((Date.now() - startedAt) / 1000);
      setRecordElapsedSec(elapsed);
      if (elapsed >= recordDurationSec && recorder.state === "recording") {
        recorder.stop();
      }
    }, 250);
  };

  const stopRecordingEarly = () => {
    if (recorderRef.current?.state === "recording") {
      recorderRef.current.stop();
    }
  };

  const handleUploadSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!selectedFile || submitting) return;
    await enqueueVideoFile(selectedFile);
  };

  const isRunningJob =
    submitting ||
    activeJob?.status === "queued" ||
    activeJob?.status === "processing";

  return (
    <main className="min-h-screen bg-zinc-950 px-6 py-10 text-zinc-100">
      <div className="mx-auto max-w-5xl space-y-8">
        <header className="flex flex-col gap-4 border-b border-zinc-800 pb-6 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="text-xs font-semibold uppercase tracking-widest text-emerald-400">
              Silent Visual Speech Recognition
            </p>
            <h1 className="mt-1 text-3xl font-bold tracking-tight text-white">
              VisemeX-AI
            </h1>
            <p className="mt-1 text-sm text-zinc-400">
              Auto-AVSR + MediaPipe lip-to-text inference on{" "}
              <span className="text-zinc-200">
                {health?.device ?? "detecting..."}
              </span>
            </p>
          </div>

          <div className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${
                health?.model_loaded
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : health
                    ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                    : "border-rose-500/30 bg-rose-500/10 text-rose-300"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.model_loaded
                    ? "bg-emerald-400"
                    : health
                      ? "bg-amber-400"
                      : "bg-rose-400"
                }`}
              />
              {checking
                ? "Checking API..."
                : health?.model_loaded
                  ? `Model Ready (${health.device})`
                  : health
                    ? "API Online (Loading Model)"
                    : "API Offline"}
            </span>
            <button
              type="button"
              onClick={() => void handleRefresh()}
              className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800"
            >
              Refresh
            </button>
          </div>
        </header>

        {backendError && (
          <div className="rounded-xl border border-rose-500/30 bg-rose-950/30 p-4 text-sm text-rose-200">
            Could not reach FastAPI backend at{" "}
            <code className="font-mono text-rose-100">{API_BASE_URL}</code>:{" "}
            {backendError}
          </div>
        )}

        <section className="grid gap-6 md:grid-cols-2">
          <div className="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-lg font-semibold text-white">
                Silent Webcam Clip (5–10s)
              </h2>
              <button
                type="button"
                onClick={() => void toggleCamera()}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  cameraActive
                    ? "bg-zinc-800 text-zinc-200 hover:bg-zinc-700"
                    : "bg-emerald-600 text-white hover:bg-emerald-500"
                }`}
              >
                {cameraActive ? "Turn Off Camera" : "Start Camera"}
              </button>
            </div>

            <div className="relative flex aspect-video items-center justify-center overflow-hidden rounded-xl border border-zinc-800 bg-zinc-950">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className={`h-full w-full -scale-x-100 object-cover ${
                  cameraActive ? "block" : "hidden"
                }`}
              />
              {isRecording && (
                <div className="absolute left-3 top-3 flex items-center gap-2 rounded-full bg-rose-600/90 px-3 py-1 text-xs font-semibold text-white">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-white" />
                  REC {recordElapsedSec}s / {recordDurationSec}s
                </div>
              )}
              {!cameraActive && (
                <p className="px-6 text-center text-sm text-zinc-500">
                  Face the camera in good light, turn on camera, and record a
                  short 5–10s silent clip.
                </p>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <label className="flex items-center gap-2 text-xs text-zinc-400">
                Clip length:
                <select
                  value={recordDurationSec}
                  onChange={(e) => setRecordDurationSec(Number(e.target.value))}
                  disabled={isRecording}
                  className="rounded-md border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-100"
                >
                  <option value={5}>5 sec</option>
                  <option value={8}>8 sec</option>
                  <option value={10}>10 sec</option>
                </select>
              </label>

              {isRecording ? (
                <button
                  type="button"
                  onClick={stopRecordingEarly}
                  className="rounded-lg bg-rose-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-rose-500"
                >
                  Stop &amp; Transcribe
                </button>
              ) : (
                <button
                  type="button"
                  onClick={startClipRecording}
                  disabled={!cameraActive || isRunningJob}
                  className="rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Record &amp; Read Lips
                </button>
              )}
            </div>

            {cameraError && (
              <p className="text-xs text-rose-400">{cameraError}</p>
            )}
          </div>

          <div className="space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6">
            <h2 className="text-lg font-semibold text-white">
              Upload Silent Video
            </h2>
            <p className="text-sm text-zinc-400">
              Accepts{" "}
              <code className="font-mono text-zinc-200">
                {pipeline?.allowed_extensions.join(", ") ?? ".mp4, .webm"}
              </code>{" "}
              up to {pipeline?.max_video_seconds ?? 15}s and{" "}
              {pipeline?.max_upload_mb ?? 50} MB. Auto-converted to{" "}
              {pipeline?.target_fps ?? 25} fps.
            </p>

            <form onSubmit={handleUploadSubmit} className="space-y-4">
              <input
                type="file"
                accept=".mp4,.webm,video/mp4,video/webm"
                onChange={(e) =>
                  setSelectedFile(e.target.files?.[0] ?? null)
                }
                className="block w-full rounded-lg border border-zinc-700 bg-zinc-950 p-2 text-sm text-zinc-300 file:mr-4 file:rounded-md file:border-0 file:bg-zinc-800 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-zinc-100 hover:file:bg-zinc-700"
              />
              <button
                type="submit"
                disabled={!selectedFile || isRunningJob}
                className="w-full rounded-lg bg-white px-4 py-2 text-sm font-semibold text-zinc-950 transition hover:bg-zinc-200 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {isRunningJob ? "Processing..." : "Transcribe Video"}
              </button>
            </form>

            {isRunningJob && activeJob && (
              <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-4 space-y-1">
                <div className="flex items-center justify-between text-xs text-amber-200">
                  <span className="font-semibold">
                    Job #{activeJob.job_id}
                  </span>
                  <span className="uppercase">{activeJob.status}</span>
                </div>
                <p className="text-sm text-amber-100">
                  {STAGE_LABELS[activeJob.stage] ?? activeJob.stage}
                </p>
              </div>
            )}

            {jobError && (
              <div className="rounded-xl border border-rose-500/30 bg-rose-950/30 p-4 text-sm text-rose-200">
                {jobError}
              </div>
            )}
          </div>
        </section>

        {activeJob?.status === "completed" && (
          <section className="rounded-2xl border border-emerald-500/30 bg-zinc-900/70 p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-lg font-semibold text-white">
                Lip-Reading Output
              </h2>
              <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-400">
                {activeJob.confidence !== null && (
                  <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-medium text-emerald-300">
                    Confidence: {(activeJob.confidence * 100).toFixed(1)}%
                  </span>
                )}
                {activeJob.duration_seconds !== null && (
                  <span>
                    {activeJob.duration_seconds}s @ {activeJob.fps} fps (
                    {activeJob.frame_count} frames)
                  </span>
                )}
                {activeJob.processing_ms !== null && (
                  <span>{(activeJob.processing_ms / 1000).toFixed(2)}s</span>
                )}
              </div>
            </div>

            <div className="grid gap-6 md:grid-cols-[160px_1fr] items-start">
              <div className="space-y-2">
                <p className="text-xs font-medium uppercase tracking-wider text-zinc-400">
                  Cropped Mouth ROI
                </p>
                {activeJob.mouth_preview_data_url ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={activeJob.mouth_preview_data_url}
                    alt="Cropped mouth ROI preview"
                    className="h-36 w-36 rounded-xl border border-zinc-700 bg-black object-contain"
                  />
                ) : (
                  <div className="flex h-36 w-36 items-center justify-center rounded-xl border border-zinc-800 bg-zinc-950 text-xs text-zinc-500">
                    No preview
                  </div>
                )}
              </div>

              <div className="space-y-3">
                <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-4">
                  <p className="text-xs uppercase tracking-wider text-zinc-500">
                    Predicted Text
                  </p>
                  <p className="mt-1 text-xl font-semibold text-emerald-300">
                    {activeJob.transcript || "(No speech recognized)"}
                  </p>
                </div>

                {activeJob.polished_transcript && (
                  <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-4">
                    <p className="text-xs uppercase tracking-wider text-zinc-500">
                      LLM Polished Text
                    </p>
                    <p className="mt-1 text-base text-zinc-100">
                      {activeJob.polished_transcript}
                    </p>
                  </div>
                )}
              </div>
            </div>
          </section>
        )}

        <section className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6 space-y-4">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
            <h2 className="text-lg font-semibold text-white">
              VSR Pipeline Status
            </h2>
            <span className="text-xs text-zinc-400">
              Model: {pipeline?.active_model ?? "Unavailable"}
            </span>
          </div>

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {(pipeline?.stages ?? []).map((stage) => (
              <div
                key={stage.id}
                className="rounded-xl border border-zinc-800 bg-zinc-950 p-4 space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-medium text-white">
                    {stage.label}
                  </span>
                  <span
                    className={`rounded px-2 py-0.5 text-[10px] font-semibold uppercase ${
                      stage.status === "ready"
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-amber-500/15 text-amber-300"
                    }`}
                  >
                    {stage.status}
                  </span>
                </div>
                <p className="text-xs text-zinc-400">{stage.detail}</p>
              </div>
            ))}
          </div>
        </section>
      </div>
    </main>
  );
}
