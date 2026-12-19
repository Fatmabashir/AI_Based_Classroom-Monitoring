
import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const EMPTY_STATS = {
  phone_usage: 0,
  sleeping: 0,
  standing: 0,
  leaving: 0,
};

async function api(path, options = {}) {
  const response = await fetch(`${API_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...options.headers,
    },
  });

  let data = {};
  try {
    data = await response.json();
  } catch {
    // Some endpoints may return an empty response.
  }

  if (!response.ok) {
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : `Request failed (${response.status})`
    );
  }

  return data;
}

function App() {
  const [backendStatus, setBackendStatus] = useState("Checking...");
  const [cameraStatus, setCameraStatus] = useState("disconnected");
  const [visionStatus, setVisionStatus] = useState("stopped");
  const [speechStatus, setSpeechStatus] = useState("stopped");

  const [visualStats, setVisualStats] = useState(EMPTY_STATS);
  const [speechData, setSpeechData] = useState(null);

  const [course, setCourse] = useState("Computer Vision");
  const [topic, setTopic] = useState("Image Processing");
  const [mode, setMode] = useState("instructor");

  const [workerRecording, setWorkerRecording] = useState(false);
  const [activeMode, setActiveMode] = useState("instructor");
  const [pendingStop, setPendingStop] = useState(false);
  const [recording, setRecording] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [view, setView] = useState('live');
  const [sessions, setSessions] = useState([]);
  const [report, setReport] = useState(null);
  const [question, setQuestion] = useState('');
  const [chat, setChat] = useState([]);
  const [aiBusy, setAiBusy] = useState(false);
  const [aiError, setAiError] = useState('');
  const [aiConsent, setAiConsent] = useState(false);
  const aiGeneration = useRef(0);
  async function loadHistory() { try { setSessions(await api('/api/sessions')); } catch (e) { setMessage(e.message); } }
  async function openReport(id) {
    try { setReport(await api(`/api/sessions/${encodeURIComponent(id)}`)); setView('report'); aiGeneration.current++; setChat([]); setQuestion(''); setAiError(''); setAiBusy(false); setAiConsent(false); }
    catch (e) { setMessage(e.message); }
  }
  async function askLectureAI() {
    const q = question.trim();
    if (!report || !q || aiBusy || !aiConsent) return;
    const generation = aiGeneration.current;
    setAiBusy(true); setAiError('');
    try {
      const result = await api(`/api/sessions/${encodeURIComponent(report.id)}/ask`, {
        method: 'POST', body: JSON.stringify({question:q, history:chat.slice(-12).map(t=>({...t,content:t.content.slice(0,4000)})), consent:aiConsent})
      });
      if (generation !== aiGeneration.current) return;
      setChat(old=>[...old,{role:'user',content:q},{role:'assistant',content:result.answer}]); setQuestion('');
    } catch(e) { if(generation===aiGeneration.current) setAiError(e.message); }
    finally { if(generation===aiGeneration.current) setAiBusy(false); }
  }

  const processingRef = useRef(false);
  const recordingRef = useRef(false);

  const monitoring =
    visionStatus === "running" || speechStatus === "running";

  async function refreshDashboard() {
    try {
      const [status, stats, speech] = await Promise.all([
        api("/api/status"),
        api("/api/visual_stats"),
        api("/api/speech"),
      ]);

      setBackendStatus("Connected");
      setCameraStatus(status.camera || "disconnected");
      setVisionStatus(status.vision_monitoring || "stopped");
      setSpeechStatus(status.speech_monitoring || "stopped");
      setVisualStats(stats || EMPTY_STATS);
      setSpeechData(speech);

      setWorkerRecording(Boolean(status.worker_recording));
      setActiveMode(status.active_mode || "instructor");
      setPendingStop(Boolean(status.pending_stop));
      const actualRecording = Boolean(status.recording);

      // Avoid treating an in-flight stop request as a
      // completed transcription.
      if (!processingRef.current) {
        setRecording(actualRecording);
        recordingRef.current = actualRecording;
      }

      if (status.mode) {
        setMode(status.mode);
      }

      return { status, speech };
    } catch (error) {
      setBackendStatus("Disconnected");
      setCameraStatus("disconnected");
      setVisionStatus("stopped");
      setSpeechStatus("stopped");
      setMessage(`Backend connection error: ${error.message}`);
      return null;
    }
  }

  useEffect(() => {
    refreshDashboard();

    const timer = setInterval(() => {
      refreshDashboard();
    }, 2000);

    return () => clearInterval(timer);
  }, []);

  async function startMonitoring() {
    if (busy) return;

    setBusy(true);
    setMessage("Starting YOLO and Whisper...");

    try {
      await api("/api/monitoring/start", {
        method: "POST",
        body: JSON.stringify({ course, topic }),
      });

      setMessage(
        "Monitoring launched. Waiting for camera and Whisper to initialize..."
      );

      await refreshDashboard();
    } catch (error) {
      setMessage(`Could not start monitoring: ${error.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function startRecording() {
    if (busy || processingRef.current) return;

    setBusy(true);

    try {
      await api("/api/speech/recording/start", {
        method: "POST",
      });

      setMode("instructor");
      setWorkerRecording(false);
      setRecording(true);
      recordingRef.current = true;
      setMessage("Recording requested. Speak into your microphone.");
    } catch (error) {
      setMessage(`Could not start recording: ${error.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function stopRecording() {
    if (busy || processingRef.current) return;

    setBusy(true);

    try {
      await api("/api/speech/recording/stop", {
        method: "POST",
      });

      setRecording(false);
      recordingRef.current = false;
      setProcessing(true);
      processingRef.current = true;
      setMessage("Recording stopped. Waiting for Whisper analysis...");

      // The worker acknowledges the stop only after
      // transcription and classification have completed.
      const deadline = Date.now() + 1800000;
      let completed = false;

      while (Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 1000));

        const control = await api("/api/speech/control");

        if (
          !control.recording &&
          control.recording_acknowledged
        ) {
          if (control.analysis_error) throw new Error(control.analysis_error);
          completed = true;
          break;
        }

        const status = await api("/api/status");

        if (status.speech_monitoring !== "running") {
          throw new Error(
            "Whisper stopped before confirming the recording."
          );
        }
      }

      if (!completed) {
        throw new Error(
          "Analysis confirmation timed out. Check Whisper status."
        );
      }

      await refreshDashboard();
      setMessage("Speech processing completed.");
    } catch (error) {
      setMessage(`Recording status: ${error.message}`);
    } finally {
      setProcessing(false);
      processingRef.current = false;
      setBusy(false);
    }
  }

  async function switchMode(nextMode) {
    if (busy || processing) return;

    if (!recording || !workerRecording || mode !== activeMode || nextMode === mode) return;

    setBusy(true);

    try {
      await api("/api/speech/mode", {
        method: "POST",
        body: JSON.stringify({ mode: nextMode }),
      });

      setMode(nextMode);
      setMessage(`Switching to ${nextMode}. Wait for the active speaker confirmation.`);
    } catch (error) {
      setMessage(`Could not change mode: ${error.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function endSession() {
    if (busy || processing || recording) return;

    setBusy(true);
    setMessage("Ending monitoring session...");

    try {
      const ended = await api("/api/monitoring/stop", {
        method: "POST",
      });

      await refreshDashboard();
      setMessage("Monitoring session ended.");
      await loadHistory();
      if (ended.session_id) await openReport(ended.session_id);
    } catch (error) {
      setMessage(`Could not end session: ${error.message}`);
    } finally {
      setBusy(false);
    }
  }

  function getSpeechEvents(data) {
    if (!data) return [];

    if (Array.isArray(data)) return data;

    // Support common speech_store response shapes.
    for (const key of [
      "events",
      "session_log",
      "transcripts",
      "results",
      "history",
      "logs",
    ]) {
      if (Array.isArray(data[key])) {
        return data[key];
      }
    }

    return [];
  }

  const speechEvents = getSpeechEvents(speechData);

  if (view === 'report' && report) {
    const visual = report.visual_events || [];
    const speech = report.speech_events || [];
    const counts = report.visual_counts || {};
    const teacher = report.teacher_analytics || {};
    const topics = teacher.topic_categories || {};
    const safety = teacher.safety_categories || {};
    const base = `${API_URL}/api/sessions/${encodeURIComponent(report.id)}`;
    const visualMetrics = [
      { label: "Phone use", value: Number(counts.phone_usage || 0), color: "#6366f1" },
      { label: "Possible sleeping", value: Number(counts.sleeping || 0), color: "#f59e0b" },
      { label: "Standing", value: Number(counts.standing || 0), color: "#06b6d4" },
      { label: "Leaving", value: Number(counts.leaving || 0), color: "#f43f5e" },
    ];
    const totalVisual = visualMetrics.reduce((sum, item) => sum + item.value, 0);
    const topicMetrics = Object.entries(topics).map(([label, value], index) => ({
      label, value: Number(value) || 0,
      color: ["#6366f1", "#14b8a6", "#f59e0b", "#f43f5e"][index % 4]
    }));
    const safetyMetrics = Object.entries(safety).map(([label, value], index) => ({
      label, value: Number(value) || 0,
      color: ["#14b8a6", "#f59e0b", "#f43f5e", "#6366f1"][index % 4]
    }));
    const snapshots = visual.filter((event) => event.Snapshot);
    const formatDate = (value) => value ? new Date(value).toLocaleString() : "—";
    const chart = (items, emptyMessage) => {
      const max = Math.max(1, ...items.map((item) => item.value));
      return items.length ? <div className="analytics-bars">{items.map((item) => (
        <div className="analytics-bar-row" key={item.label}>
          <span className="analytics-bar-label" title={item.label}>{item.label}</span>
          <div className="analytics-bar-track"><div className="analytics-bar-fill" style={{ width: `${item.value / max * 100}%`, background: item.color }} /></div>
          <strong>{item.value}</strong>
        </div>
      ))}</div> : <p className="analytics-muted">{emptyMessage}</p>;
    };
    return (
      <div className="dashboard analytics-dashboard">
        <header className="analytics-header">
          <div><span className="analytics-eyebrow">EDUPILOT AI · SESSION REPORT</span><h1>Lecture Analytics</h1><p>{report.course || "Untitled course"} · {report.topic || "Untitled topic"}</p></div>
          <div className="analytics-actions"><button onClick={() => setView('live')}>Back to Monitoring</button><button onClick={async () => { await loadHistory(); setView('history'); }}>History</button></div>
        </header>
        <div className="analytics-kpis">
          <div className="analytics-kpi"><span>Visual events</span><strong>{visual.length}</strong></div>
          <div className="analytics-kpi"><span>Speech segments</span><strong>{speech.length}</strong></div>
          <div className="analytics-kpi"><span>Instructor segments</span><strong>{teacher.instructor_segments ?? 0}</strong></div>
          <div className="analytics-kpi"><span>Snapshots</span><strong>{snapshots.length}</strong></div>
        </div>
        <div className="analytics-grid">
          <section className="analytics-card"><div className="analytics-card-heading"><h2>Teacher Analytics</h2><span>Speech-derived</span></div>
            <div className="analytics-chart-split"><div><h3>Lecture relevance</h3>{chart(topicMetrics, "No instructor relevance results recorded.")}</div><div><h3>Language safety</h3>{chart(safetyMetrics, "No instructor safety results recorded.")}</div></div>
            <p className="analytics-footnote">These are classifications of instructor speech, not validated scores for patience, humour, clarity, or engagement. Those traits require separately recorded model outputs.</p>
          </section>
          <section className="analytics-card"><div className="analytics-card-heading"><h2>Student Behaviour</h2><span>{totalVisual} counted events</span></div>
            {chart(visualMetrics, "No visual events recorded.")}
            <div className="analytics-downloads"><a href={`${base}/files/visual_report.csv`}>Visual CSV</a><a href={`${base}/files/visual_graph.png`}>Graph PNG</a><a href={`${base}/files/summary.txt`}>Summary</a></div>
          </section>
          <section className="analytics-card"><div className="analytics-card-heading"><h2>Speech Report</h2><a href={`${base}/files/speech_report.csv`}>Download CSV</a></div>
            <div className="analytics-scroll-list">{speech.length ? speech.map((event, index) => <article className="analytics-list-item" key={index}>
              <div className="analytics-item-top"><strong className={`speaker-tag ${String(event.Speaker).toLowerCase()}`}>{event.Speaker || "Speaker"}</strong><span>{event.Timestamp || ""}</span></div>
              <p>{event.Text || "No transcript text"}</p><div className="analytics-tags"><span>{event.Topic || "Relevance unknown"}</span><span>{event.Safety || "Safety unknown"}</span></div>
              {(event.TopicReason || event.SafetyReason) && <small>{[event.TopicReason, event.SafetyReason].filter(Boolean).join(" · ")}</small>}
            </article>) : <p className="analytics-muted">No speech segments saved.</p>}</div>
          </section>
          <section className="analytics-card"><div className="analytics-card-heading"><h2>Abnormal Behaviour Snapshots</h2><span>{snapshots.length} images</span></div>
            <div className="analytics-snapshot-grid">{snapshots.length ? snapshots.map((event, index) => <a className="analytics-snapshot" key={index} href={`${base}/snapshots/${encodeURIComponent(String(event.Snapshot).split(/[\\/]/).pop())}`} target="_blank" rel="noreferrer" title="Open full-size snapshot">
              <img loading="lazy" alt={`${event.Event || "Event"} for student ${event.Student_ID || "unknown"}`} src={`${base}/snapshots/${encodeURIComponent(String(event.Snapshot).split(/[\\/]/).pop())}`} />
              <span>{event.Event || "Event"}</span><small>{event.Timestamp || ""} · ID {event.Student_ID ?? "?"}</small>
            </a>) : <p className="analytics-muted">No event snapshots saved.</p>}</div>
          </section>
          <section className="analytics-card"><div className="analytics-card-heading"><h2>Visual Event Timeline</h2><span>{visual.length} events</span></div>
            <div className="analytics-scroll-list">{visual.length ? visual.map((event, index) => <div className="analytics-timeline-item" key={index}><span>{event.Timestamp || "—"}</span><div><strong>{event.Event || "Event"}</strong><p>Student {event.Student_ID ?? "?"} · {event.Description || "No details"}</p></div></div>) : <p className="analytics-muted">No abnormal visual events recorded.</p>}</div>
          </section>
          <section className="analytics-card lecture-chat"><div className="analytics-card-heading"><h2>Lecture AI · Classroom Assistant</h2><span>Google Gemini</span></div>
            <label className="lecture-consent"><input type="checkbox" checked={aiConsent} onChange={e=>setAiConsent(e.target.checked)} disabled={aiBusy}/> I have permission to send session text to Google Gemini.</label>
            <div className="analytics-ai-answer lecture-messages" role="log" aria-live="polite">
              {!chat.length && <p>Ask about classroom events, student questions or lecture content.</p>}
              {chat.map((turn,i)=><div key={i} className={`lecture-bubble ${turn.role}`}><strong>{turn.role==='user'?'You':'Lecture AI'}</strong><div>{turn.content}</div></div>)}
              {aiBusy && <p>Analyzing saved evidence…</p>}{aiError && <p role="alert" className="lecture-error">{aiError}</p>}
            </div>
            <form className="analytics-ai-input" onSubmit={e=>{e.preventDefault();askLectureAI();}}><input maxLength={2000} value={question} disabled={aiBusy} onChange={e=>setQuestion(e.target.value)} placeholder="Ask anything about this lecture…"/><button disabled={aiBusy||!aiConsent||!question.trim()} type="submit">{aiBusy?'Thinking…':'Ask'}</button></form>
            <div className="analytics-expiry">Completed: {formatDate(report.ended_at)}<br/>Automatically deleted: {formatDate(report.expires_at)}</div>
          </section>
        </div>
      </div>
    );
  }
  if (view === 'history') return <div className="dashboard"><h1>Analytics History</h1><button onClick={()=>setView('live')}>Back to Monitoring</button><button onClick={loadHistory}>Refresh</button>{sessions.length ? sessions.map(s=><div className="panel" key={s.id}><h3>{s.course} · {s.topic}</h3><p>Completed: {s.ended_at}</p><p>Expires: {s.expires_at}</p><button onClick={()=>openReport(s.id)}>Open Analytics</button></div>) : <p>No completed sessions in the last seven days.</p>}</div>;
  return (
    <div className="dashboard">
      <h1>AI Classroom Monitoring</h1>
      <p>Real-Time Speech & Visual Monitoring</p>

      <button onClick={async () => {await loadHistory();setView('history');}}>Analytics History</button>
      <div className="panel">
        <h2>System Status</h2>
        <div className="stats">
          <div>Backend: {backendStatus}</div>
          <div>Camera: {cameraStatus}</div>
          <div>YOLO: {visionStatus}</div>
          <div>Whisper: {speechStatus}</div>
        </div>
      </div>

      <div className="panel">
        <h2>Lecture Information</h2>

        <div className="controls">
          <label>
            Course
            <input
              value={course}
              onChange={(e) => setCourse(e.target.value)}
              disabled={monitoring || busy}
              placeholder="Course name"
              style={{
                display: "block",
                padding: 10,
                marginTop: 6,
                width: 230,
                maxWidth: "100%",
              }}
            />
          </label>

          <label>
            Topic
            <input
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              disabled={monitoring || busy}
              placeholder="Lecture topic"
              style={{
                display: "block",
                padding: 10,
                marginTop: 6,
                width: 230,
                maxWidth: "100%",
              }}
            />
          </label>
        </div>
      </div>

      <div className="monitoring-grid">
        <section className="panel">
          <h2>Live Camera</h2>
          <p>Camera Status: {cameraStatus}</p>

          <div className="camera-placeholder">
            {cameraStatus === "connected" ? (
              <img
                src={`${API_URL}/api/video_feed`}
                alt="Live YOLO Classroom Monitoring"
                style={{
                  width: "100%",
                  height: "100%",
                  objectFit: "contain",
                }}
              />
            ) : (
              <span>Waiting for YOLO camera feed...</span>
            )}
          </div>
        </section>

        <section className="panel">
          <h2>Speech Transcription</h2>

          <p>
            Microphone:{" "}
            <strong>
              {processing
                ? "Processing"
                : recording
                ? "Recording"
                : "Not recording"}
            </strong>
          </p>

          <div
            className="transcript-placeholder"
            style={{
              display: "block",
              overflowY: "auto",
              padding: 15,
            }}
          >
            {speechEvents.length === 0 ? (
              <p>No speech transcription yet.</p>
            ) : (
              [...speechEvents].reverse().map((event, index) => (
                <div
                  key={`${event.Timestamp || index}-${index}`}
                  style={{
                    padding: 12,
                    marginBottom: 12,
                    borderRadius: 8,
                    background: "#ffffff",
                    border: "1px solid #e2e8f0",
                    color: "#1e293b",
                  }}
                >
                  <p>
                    <strong className={`speaker-tag ${String(event.Speaker).toLowerCase()}`}>
                      {event.Speaker || "Speaker"}
                    </strong>
                    {" · "}
                    {event.Timestamp || ""}
                  </p>

                  <p>{event.Text || ""}</p>

                  <p>
                    <strong>Relevance:</strong>{" "}
                    {event.Topic || "UNKNOWN"}
                  </p>

                  {event.TopicReason && (
                    <p>{event.TopicReason}</p>
                  )}

                  <p>
                    <strong>Language Safety:</strong>{" "}
                    {event.Safety || "UNKNOWN"}
                  </p>

                  {event.SafetyReason && (
                    <p>{event.SafetyReason}</p>
                  )}
                </div>
              ))
            )}
          </div>
        </section>
      </div>

      <div className="panel">
        <h2>Visual Monitoring</h2>

        <div className="stats">
          <div>
            Phone Usage: {visualStats.phone_usage ?? 0}
          </div>
          <div>
            Sleeping: {visualStats.sleeping ?? 0}
          </div>
          <div>
            Standing: {visualStats.standing ?? 0}
          </div>
          <div>
            Leaving: {visualStats.leaving ?? 0}
          </div>
        </div>
      </div>

      <div className="panel">
        <h2>Monitoring Controls</h2>

        <div className="controls">
          <button
            onClick={startMonitoring}
            disabled={busy || monitoring}
          >
            Start Monitoring
          </button>

          <button
            onClick={
              recording ? stopRecording : startRecording
            }
            disabled={
              busy ||
              processing ||
              pendingStop ||
              (recording && (!workerRecording || mode !== activeMode)) ||
              speechStatus !== "running"
            }
          >
            {processing
              ? "Processing..."
              : recording
              ? "Stop Recording"
              : "Start Recording"}
          </button>

          <div className="speaker-switch">
            {["instructor", "student"].map(speaker => <button key={speaker}
              className={activeMode === speaker ? "speaker-active " + speaker : "speaker-inactive"}
              disabled={busy || processing || !recording || !workerRecording || mode !== activeMode || mode === speaker}
              onClick={() => switchMode(speaker)}>{speaker === "instructor" ? "Instructor" : "Student"}</button>)}
            <small>{recording ? (!workerRecording || mode !== activeMode ? "Waiting for microphone confirmation…" : `Active: ${activeMode}`) : "Starts in Instructor mode"}</small>
          </div>

          <button
            onClick={endSession}
            disabled={
              busy ||
              !monitoring ||
              pendingStop ||
              recording ||
              processing
            }
          >
            End Session
          </button>
        </div>

        {message && (
          <p
            role="status"
            style={{
              marginTop: 15,
              color: "#334155",
            }}
          >
            {message}
          </p>
        )}
      </div>
    </div>
  );
}

export default App;
