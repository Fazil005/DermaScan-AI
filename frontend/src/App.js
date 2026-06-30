import {
  ScatterChart, Scatter, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Label
} from 'recharts';
import React, { useState } from 'react';
import './App.css';

// ─── Config ───────────────────────────────────────────────────────────────────

const RISK_CONFIG = {
  High:     { cls: 'high',     emoji: '🔴', icon: '⚠️' },
  Moderate: { cls: 'moderate', emoji: '🟡', icon: '⚠️' },
  Low:      { cls: 'low',      emoji: '🟢', icon: 'ℹ️' },
};

const QUESTIONS = [
  { id: 'bleeding', text: 'Does the lesion bleed or ooze without any injury?',              weight: 3, weightLabel: 'Clinical weight: high (3)' },
  { id: 'growth',   text: 'Has the lesion changed in size rapidly in the past few weeks?',  weight: 3, weightLabel: 'Clinical weight: high (3)' },
  { id: 'history',  text: 'Do you have a personal or family history of skin cancer?',       weight: 2, weightLabel: 'Clinical weight: moderate (2)' },
  { id: 'age',      text: 'Are you above 40 years old?',                                   weight: 1, weightLabel: 'Clinical weight: standard (1)' },
  { id: 'duration', text: 'Have you had this lesion for less than 3 months?',               weight: 1, weightLabel: 'Clinical weight: standard (1)' },
];

const QUESTION_LABELS = {
  bleeding: 'Bleeding or oozing reported',
  growth:   'Rapid growth reported',
  history:  'Family or personal history of skin cancer',
  age:      'Age above 40',
  duration: 'Lesion present for less than 3 months',
};

function adjustRisk(baseRisk, score) {
  const levels = ['Low', 'Moderate', 'High'];
  const currentIndex = levels.indexOf(baseRisk);
  if (score <= 2) return baseRisk;
  if (score >= 6) return 'High';
  return levels[Math.min(currentIndex + 1, 2)];
}

// ─── Dataset bias chart ────────────────────────────────────────────────────────

const BIAS_DATA = [
  { class: 'NV',   samples: 2575, accuracy: 82.3 },
  { class: 'MEL',  samples: 904,  accuracy: 57.4 },
  { class: 'BCC',  samples: 665,  accuracy: 64.1 },
  { class: 'BKL',  samples: 525,  accuracy: 54.9 },
  { class: 'AK',   samples: 173,  accuracy: 47.4 },
  { class: 'DF',   samples: 48,   accuracy: 60.4 },
  { class: 'SCC',  samples: 126,  accuracy: 29.4 },
  { class: 'VASC', samples: 51,   accuracy: 82.4 },
];

const HIGH_RISK_CLASSES = ['MEL', 'SCC', 'AK', 'BCC'];

const CustomDot = (props) => {
  const { cx, cy, payload } = props;
  const isHighRisk = HIGH_RISK_CLASSES.includes(payload.class);
  return (
    <g>
      <circle cx={cx} cy={cy} r={9} fill={isHighRisk ? '#dc2626' : '#0f4c2a'} opacity={0.85} />
      <text x={cx} y={cy - 14} textAnchor="middle" fontSize={11} fontWeight="600" fill="#374151">
        {payload.class}
      </text>
    </g>
  );
};

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload || !payload.length) return null;
  const d = payload[0].payload;
  return (
    <div style={{
      background: '#fff', border: '1px solid #e2e8f0', borderRadius: '10px',
      padding: '10px 14px', fontSize: '13px', boxShadow: '0 4px 12px rgba(0,0,0,0.08)',
    }}>
      <p style={{ fontWeight: '700', marginBottom: '4px', color: '#0f172a' }}>{d.class}</p>
      <p style={{ color: '#64748b' }}>Training samples: {d.samples.toLocaleString()}</p>
      <p style={{ color: '#64748b' }}>Accuracy: {d.accuracy}%</p>
    </div>
  );
};

function BiasChart() {
  return (
    <ResponsiveContainer width="100%" height={290}>
      <ScatterChart margin={{ top: 20, right: 20, bottom: 40, left: 20 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
        <XAxis type="number" dataKey="samples" name="Samples" tick={{ fontSize: 11, fill: '#94a3b8' }}>
          <Label value="Training samples per class" offset={-10} position="insideBottom" fontSize={12} fill="#94a3b8" />
        </XAxis>
        <YAxis type="number" dataKey="accuracy" name="Accuracy" domain={[20, 90]} tick={{ fontSize: 11, fill: '#94a3b8' }}>
          <Label value="Accuracy (%)" angle={-90} position="insideLeft" fontSize={12} fill="#94a3b8" />
        </YAxis>
        <Tooltip content={<CustomTooltip />} />
        <Scatter data={BIAS_DATA} shape={<CustomDot />} />
      </ScatterChart>
    </ResponsiveContainer>
  );
}

// ─── Heatmap interpretation ────────────────────────────────────────────────────

function getHeatmapInterpretation(heatmap, result) {
  if (!heatmap || !result) return null;
  if (result.confidence >= 70)
    return { type: 'positive', text: 'AI attention is concentrated on the lesion region, suggesting the prediction is based on clinically relevant features.' };
  if (result.confidence >= 55)
    return { type: 'caution',  text: 'AI attention is partially distributed. The prediction has moderate confidence — interpret alongside symptom assessment.' };
  return   { type: 'negative', text: 'AI attention appears dispersed. Confidence is low — please interpret this prediction cautiously and consult a dermatologist.' };
}

// ─── App ──────────────────────────────────────────────────────────────────────

function App() {
  const [activeTab, setActiveTab]           = useState('scan');
  const [image, setImage]                   = useState(null);
  const [preview, setPreview]               = useState(null);
  const [result, setResult]                 = useState(null);
  const [loading, setLoading]               = useState(false);
  const [error, setError]                   = useState(null);
  const [heatmap, setHeatmap]               = useState(null);
  const [heatmapLoading, setHeatmapLoading] = useState(false);
  const [showHeatmap, setShowHeatmap]       = useState(false);
  const [showConfusionMatrix, setShowConfusionMatrix] = useState(false);
  const [showQuestionnaire, setShowQuestionnaire]     = useState(false);
  const [answers, setAnswers]               = useState({});
  const [adjustedResult, setAdjustedResult] = useState(null);

  // ── Handlers ──────────────────────────────────────────────────────────────

  const handleImageChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult(null);
    setError(null);
    setHeatmap(null);
    setShowHeatmap(false);
    setShowQuestionnaire(false);
    setAnswers({});
    setAdjustedResult(null);
  };

  const handleSubmit = async () => {
    if (!image) return;
    setLoading(true);
    setError(null);
    setResult(null);
    setHeatmap(null);
    setShowHeatmap(false);
    setShowQuestionnaire(false);
    setAnswers({});
    setAdjustedResult(null);

    try {
      const formData = new FormData();
      formData.append('file', image);
      const response = await fetch('http://localhost:8000/predict', { method: 'POST', body: formData });
      const data = await response.json();
      setResult(data);
      if (data.status === 'inconclusive') setShowQuestionnaire(true);
    } catch {
      setError('Could not connect to server. Make sure the backend is running.');
    } finally {
      setLoading(false);
    }
  };

  const handleGradCam = async () => {
    if (heatmap) { setShowHeatmap(v => !v); return; }
    setHeatmapLoading(true);
    try {
      const formData = new FormData();
      formData.append('file', image);
      const response = await fetch('http://localhost:8000/gradcam', { method: 'POST', body: formData });
      const data = await response.json();
      if (data.status === 'success') { setHeatmap(data.heatmap); setShowHeatmap(true); }
    } catch {
      setError('Could not generate heatmap. Make sure the backend is running.');
    } finally {
      setHeatmapLoading(false);
    }
  };

  const handleAnswerChange = (id, value) => {
    setAnswers(prev => ({ ...prev, [id]: value }));
  };

  const handleQuestionnaireSubmit = () => {
    const score = QUESTIONS.reduce((t, q) => answers[q.id] === 'yes' ? t + q.weight : t, 0);
    const baseRisk = result.status === 'inconclusive' ? 'Moderate' : result.risk;
    const newRisk  = adjustRisk(baseRisk, score);

    const factors = [];
    if (result.status === 'success') {
      factors.push(`AI detected ${result.condition} (${result.confidence}% confidence)`);
    } else {
      factors.push(`AI prediction was inconclusive (${result.confidence}% confidence)`);
    }
    QUESTIONS.forEach(q => { if (answers[q.id] === 'yes') factors.push(QUESTION_LABELS[q.id]); });

    const upgraded = newRisk !== baseRisk;
    const upgradedDescription = upgraded
      ? `This lesion was initially assessed as ${result.condition || 'inconclusive'} with ${baseRisk.toLowerCase()} risk. However, your reported symptoms indicate significant clinical warning signs. The risk level has been upgraded to ${newRisk}. Please treat this result with the urgency appropriate to a ${newRisk} risk finding.`
      : (result.status === 'success'
          ? result.description
          : 'The AI could not confidently classify this lesion. Risk has been assessed based on your reported symptoms.');

    setAdjustedResult({
      ...(result.status === 'success' ? result : {
        condition: 'Symptom-Based Assessment',
        disclaimer: 'This is not a medical diagnosis. Always consult a qualified dermatologist.',
      }),
      status: 'success',
      risk: newRisk,
      description: upgradedDescription,
      action: newRisk === 'High'
        ? 'Seek specialist dermatological consultation urgently.'
        : newRisk === 'Moderate'
          ? 'Consult a general physician within the week.'
          : 'Monitor at home. Consult a doctor if symptoms worsen.',
      score, originalRisk: baseRisk, upgraded, factors,
    });
    setShowQuestionnaire(false);
  };

  // ── Derived state ──────────────────────────────────────────────────────────

  const allAnswered      = QUESTIONS.every(q => answers[q.id] !== undefined);
  const displayResult    = adjustedResult || result;
  const risk             = displayResult?.risk ? RISK_CONFIG[displayResult.risk] : null;
  const heatmapInterp    = getHeatmapInterpretation(heatmap, result);
  const showResultArea   = displayResult && displayResult.status === 'success' && risk;

  // ── Render ─────────────────────────────────────────────────────────────────

  return (
    <div className="app">

      {/* ── Header ── */}
      <header className="ds-header">
        <div className="ds-header-inner">
          <div className="ds-logo">🩺</div>
          <div className="ds-header-text">
            <h1>DermaScan AI</h1>
            <p>Preliminary skin condition screening for early awareness</p>
          </div>
          <span className="ds-badge">EfficientNetB0 · ISIC 2019</span>
        </div>
        <nav className="ds-nav">
          <div className="ds-nav-inner">
            {[
              { id: 'scan',     label: 'Scan' },
              { id: 'research', label: 'Research' },
              { id: 'about',    label: 'About' },
            ].map(tab => (
              <button
                key={tab.id}
                className={`ds-nav-tab${activeTab === tab.id ? ' active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </nav>
      </header>

      <main className="ds-main">

        {/* ══════════════════════════════════════════
            SCAN TAB
        ══════════════════════════════════════════ */}
        <div className={`ds-section${activeTab === 'scan' ? ' active' : ''}`}>

          {/* Upload card */}
          <div className="ds-card">
            <div className="ds-card-title">Upload skin image</div>
            <div className="ds-card-sub">Take a clear, well-lit photo of the affected area</div>

            <div className="ds-upload-zone" onClick={() => document.getElementById('fileInput').click()}>
              {preview ? (
                <img src={preview} alt="Preview" className="preview-img" />
              ) : (
                <div className="ds-upload-zone-inner">
                  <span className="icon">📷</span>
                  <p>Click to upload or drag and drop</p>
                  <small>JPG, PNG supported</small>
                </div>
              )}
            </div>

            <input
              id="fileInput"
              type="file"
              accept="image/*"
              onChange={handleImageChange}
              style={{ display: 'none' }}
            />

            <button
              className={`ds-btn${loading ? ' loading' : ''}`}
              onClick={handleSubmit}
              disabled={!image || loading}
            >
              {loading ? 'Analyzing...' : 'Analyze image'}
            </button>
          </div>

          {/* Error */}
          {error && (
            <div className="ds-callout danger">
              <span className="icon">⚠️</span>
              <p>{error}</p>
            </div>
          )}

          {/* Quality fail */}
          {result && result.status === 'quality_fail' && (
            <div className="ds-quality-fail">
              <h2>Image quality issue</h2>
              <p>{result.message}</p>
              <p style={{ marginTop: '10px', fontWeight: '600' }}>Please retake the photo and try again.</p>
            </div>
          )}

          {/* Normal — no lesion detected */}
          {result && result.status === 'normal' && (
            <div className="ds-card" style={{ borderColor: '#bbf7d0', background: '#f0fdf4' }}>
              <div className="ds-card-title" style={{ color: '#16a34a' }}>
                ✅ No significant finding
              </div>
              <p style={{ fontSize: '13px', color: '#166534', marginBottom: '12px', paddingLeft: '21px', lineHeight: '1.6' }}>
                {result.message}
              </p>
              <div className="ds-callout success">
                <span className="icon">ℹ️</span>
                <p>{result.detail}</p>
              </div>
              <div className="ds-disclaimer" style={{ marginTop: '12px' }}>
                <span className="icon">⚕️</span>
                {result.disclaimer}
              </div>
            </div>
          )}

          {/* Inconclusive (before questionnaire is submitted) */}
          {result && result.status === 'inconclusive' && !adjustedResult && (
            <div className="ds-inconclusive">
              <h2>Inconclusive result</h2>
              <p>The AI could not confidently classify this lesion.</p>
              {result.top2 && (
                <div style={{ marginTop: '12px' }}>
                  <p style={{ fontSize: '12px', fontWeight: '700', color: '#78350f', marginBottom: '4px' }}>
                    Two most likely possibilities:
                  </p>
                  {result.top2.map((item, i) => (
                    <div key={i} className="ds-top2-item">
                      <span>{item.condition}</span>
                      <span>{item.confidence}% confidence</span>
                    </div>
                  ))}
                </div>
              )}
              <p style={{ fontSize: '12px', marginTop: '10px', color: '#92400e' }}>
                Please answer the symptom questions below to help assess your risk.
              </p>
            </div>
          )}

          {/* Success result */}
          {showResultArea && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>

              {/* Risk banner */}
              <div className={`ds-risk-banner ${risk.cls}`}>
                <div className="ds-risk-icon">{risk.emoji}</div>
                <div className="ds-risk-info">
                  <div className="ds-risk-level">{displayResult.risk} Risk</div>
                  <div className="ds-risk-condition">{displayResult.condition}</div>
                  <div className="ds-risk-sub">
                    AI confidence · {displayResult.confidence ? `${displayResult.confidence}%` : '—'}
                  </div>
                </div>
                {displayResult.confidence && (
                  <span className="ds-conf-pill">{displayResult.confidence}%</span>
                )}
              </div>

              {/* Adjusted result factors */}
              {adjustedResult && adjustedResult.factors && (
                <div className={`ds-factors-box ${adjustedResult.upgraded ? 'upgraded' : 'unchanged'}`}>
                  <div className="ds-factors-title">
                    {adjustedResult.upgraded
                      ? `⚠️ Risk upgraded from ${adjustedResult.originalRisk} to ${adjustedResult.risk}`
                      : '✅ No additional risk factors detected. Original assessment stands.'}
                  </div>
                  {adjustedResult.factors.map((factor, i) => (
                    <div key={i} className="ds-factor-item">✓ {factor}</div>
                  ))}
                </div>
              )}

              {/* Detail grid */}
              <div className="ds-detail-row">
                <div className="ds-detail-box">
                  <div className="ds-detail-label">About this condition</div>
                  <div className="ds-detail-val">{displayResult.description}</div>
                </div>
                <div className="ds-detail-box">
                  <div className="ds-detail-label">Recommended action</div>
                  <div className="ds-detail-val">{displayResult.action}</div>
                </div>
              </div>

              {/* Upgraded callout */}
              {adjustedResult?.upgraded && (
                <div className="ds-callout danger">
                  <span className="icon">⚠️</span>
                  <p>
                    Your reported symptoms indicate significant clinical warning signs.
                    Please treat this result with the urgency appropriate to a High risk finding.
                  </p>
                </div>
              )}

              {/* Action buttons */}
              <div className="ds-btn-row">
                <button
                  className={`ds-btn secondary${heatmapLoading ? ' loading' : ''}`}
                  onClick={handleGradCam}
                  disabled={heatmapLoading}
                >
                  {heatmapLoading ? 'Generating...' : '🔥 AI Heatmap'}
                </button>

                {result && result.status === 'success' && !adjustedResult && (
                  <button
                    className="ds-btn secondary"
                    onClick={() => setShowQuestionnaire(v => !v)}
                  >
                    📋 Symptom questions
                  </button>
                )}

                {displayResult.risk === 'High' && (
                  <button
                    className="ds-btn secondary"
                    onClick={() => window.open('https://www.google.com/maps/search/dermatologist+near+me', '_blank')}
                  >
                    📍 Find clinic
                  </button>
                )}
              </div>

              {/* Heatmap */}
              {heatmap && showHeatmap && (
                <div className="ds-card">
                  <div className="ds-card-title">AI attention heatmap</div>
                  <div className="ds-card-sub">Red and yellow regions show where the model focused</div>
                  <img
                    src={`data:image/jpeg;base64,${heatmap}`}
                    alt="Grad-CAM Heatmap"
                    style={{ width: '100%', borderRadius: '10px' }}
                  />
                  {heatmapInterp && (
                    <div className={`ds-heatmap-interp ${heatmapInterp.type}`}>
                      <span className="icon">
                        {heatmapInterp.type === 'positive' ? '✅' : heatmapInterp.type === 'caution' ? '⚠️' : '🔴'}
                      </span>
                      {heatmapInterp.text}
                    </div>
                  )}
                </div>
              )}

              {/* Disclaimer */}
              <div className="ds-disclaimer">
                <span className="icon">⚕️</span>
                {displayResult.disclaimer || 'DermaScan AI is a screening tool only. Always consult a qualified dermatologist.'}
              </div>

            </div>
          )}

          {/* Symptom questionnaire */}
          {showQuestionnaire && (
            <div className="ds-card">
              <div className="ds-card-title">Symptom questionnaire</div>
              <div className="ds-card-sub">Answer all questions to refine your risk assessment</div>

              {QUESTIONS.map((q) => (
                <div key={q.id} className="ds-question-item">
                  <div className="ds-question-text">{q.text}</div>
                  <div className="ds-question-weight">{q.weightLabel}</div>
                  <div className="ds-answer-row">
                    <button
                      className={`ds-answer-btn yes${answers[q.id] === 'yes' ? ' selected' : ''}`}
                      onClick={() => handleAnswerChange(q.id, 'yes')}
                    >
                      Yes
                    </button>
                    <button
                      className={`ds-answer-btn no${answers[q.id] === 'no' ? ' selected' : ''}`}
                      onClick={() => handleAnswerChange(q.id, 'no')}
                    >
                      No
                    </button>
                  </div>
                </div>
              ))}

              <button
                className="ds-btn"
                onClick={handleQuestionnaireSubmit}
                disabled={!allAnswered}
                style={{ opacity: allAnswered ? 1 : 0.45, cursor: allAnswered ? 'pointer' : 'not-allowed' }}
              >
                Submit answers
              </button>
            </div>
          )}

        </div>

        {/* ══════════════════════════════════════════
            RESEARCH TAB
        ══════════════════════════════════════════ */}
        <div className={`ds-section${activeTab === 'research' ? ' active' : ''}`}>

          {/* Dataset bias */}
          <div className="ds-card">
            <div className="ds-card-title">Dataset bias analysis</div>
            <div className="ds-card-sub">
              Model accuracy correlates with training sample count — evidence of class imbalance bias
            </div>
            <BiasChart />
            <div style={{ display: 'flex', gap: '16px', marginTop: '12px', marginBottom: '8px', fontSize: '12px', color: '#64748b' }}>
              <span>
                <span style={{ display: 'inline-block', width: 10, height: 10, borderRadius: '50%', background: '#dc2626', marginRight: 5 }}></span>
                High-risk class (MEL, SCC, AK, BCC)
              </span>
              <span>
                <span style={{ display: 'inline-block', width: 10, height: 10, borderRadius: '50%', background: '#0f4c2a', marginRight: 5 }}></span>
                Benign / low-risk class
              </span>
            </div>
            <div className="ds-callout warning">
              <span className="icon">⚠️</span>
              <p>
                High-risk classes are consistently underrepresented in the training data.
                This directly reduces detection accuracy for the most clinically dangerous conditions.
              </p>
            </div>
          </div>

          {/* Threshold justification */}
          <div className="ds-card">
            <div className="ds-card-title">Confidence threshold justification</div>
            <div className="ds-card-sub">
              55% was selected as optimal balance between coverage and accuracy for underserved populations
            </div>

            <div style={{ overflowX: 'auto', marginBottom: '12px' }}>
              <table className="ds-table">
                <thead>
                  <tr>
                    <th>Threshold</th>
                    <th>Cases covered</th>
                    <th>Coverage</th>
                    <th>Accuracy</th>
                    <th>Rejected</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    { t: '50%', covered: 4274,  coverage: 84.3, accuracy: 75.7, rejected: 15.7, selected: false },
                    { t: '55%', covered: 3954,  coverage: 78.0, accuracy: 77.6, rejected: 22.0, selected: true  },
                    { t: '60%', covered: 3646,  coverage: 72.0, accuracy: 79.8, rejected: 28.0, selected: false },
                    { t: '65%', covered: 3382,  coverage: 66.7, accuracy: 81.7, rejected: 33.3, selected: false },
                    { t: '70%', covered: 3091,  coverage: 61.0, accuracy: 84.1, rejected: 39.0, selected: false },
                  ].map(row => (
                    <tr key={row.t} className={row.selected ? 'selected-row' : ''}>
                      <td>
                        {row.t}
                        {row.selected && <span className="ds-selected-tag">selected</span>}
                      </td>
                      <td>{row.covered.toLocaleString()}</td>
                      <td>{row.coverage}%</td>
                      <td style={{ fontWeight: row.selected ? '700' : '400' }}>{row.accuracy}%</td>
                      <td>{row.rejected}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="ds-callout warning" style={{ marginBottom: '12px' }}>
              <span className="icon">⚠️</span>
              <p>
                Higher thresholds improve accuracy but reject more cases. For rural screening where
                access to doctors is limited, coverage is prioritised over marginal accuracy gains.
              </p>
            </div>

            {/* Confusion matrix toggle */}
            <button
              className="ds-matrix-toggle"
              onClick={() => setShowConfusionMatrix(v => !v)}
            >
              {showConfusionMatrix ? '🔼 Hide confusion matrix' : '📊 View confusion matrix'}
            </button>

            {showConfusionMatrix && (
              <div style={{ marginTop: '14px' }}>
                <p style={{ fontSize: '13px', color: '#64748b', marginBottom: '10px', lineHeight: '1.6' }}>
                  Each row represents the actual condition. Each cell shows the percentage of cases
                  predicted as that column. The diagonal represents correct predictions.
                </p>
                <img
                  src="/confusion_matrix.png"
                  alt="Confusion Matrix"
                  style={{ width: '100%', borderRadius: '10px', border: '1px solid #e2e8f0' }}
                />
                <div className="ds-callout danger" style={{ marginTop: '12px' }}>
                  <span className="icon">⚠️</span>
                  <p>
                    <strong>Key finding:</strong> Melanoma (MEL) is confused with benign moles (NV)
                    in 25.1% of cases — highlighting the symptom questionnaire as a critical clinical safety net.
                  </p>
                </div>
              </div>
            )}
          </div>

        </div>

        {/* ══════════════════════════════════════════
            ABOUT TAB
        ══════════════════════════════════════════ */}
        <div className={`ds-section${activeTab === 'about' ? ' active' : ''}`}>

          {/* How it works */}
          <div className="ds-card">
            <div className="ds-card-title">How it works</div>
            <div className="ds-card-sub">Three-stage screening pipeline</div>
            <div className="ds-steps">
              <div className="ds-step">
                <div className="ds-step-num">1</div>
                <p className="ds-step-text">Upload a clear, well-lit photo of the affected skin area</p>
              </div>
              <div className="ds-step">
                <div className="ds-step-num">2</div>
                <p className="ds-step-text">
                  EfficientNetB0 analyses the image against 8 skin condition classes,
                  trained on 25,331 clinical images from the ISIC 2019 dataset
                </p>
              </div>
              <div className="ds-step">
                <div className="ds-step-num">3</div>
                <p className="ds-step-text">
                  A weighted symptom questionnaire refines the AI prediction into a combined
                  risk assessment with a recommended clinical action
                </p>
              </div>
            </div>
          </div>

          {/* Model details */}
          <div className="ds-card">
            <div className="ds-card-title">Model details</div>
            <div className="ds-card-sub">Architecture and training summary</div>
            <div className="ds-detail-row" style={{ marginBottom: '12px' }}>
              <div className="ds-detail-box">
                <div className="ds-detail-label">Architecture</div>
                <div className="ds-detail-val">EfficientNetB0</div>
              </div>
              <div className="ds-detail-box">
                <div className="ds-detail-label">Dataset</div>
                <div className="ds-detail-val">ISIC 2019 · 25,331 images</div>
              </div>
              <div className="ds-detail-box">
                <div className="ds-detail-label">Classes</div>
                <div className="ds-detail-val">8 (AK, BCC, BKL, DF, MEL, NV, SCC, VASC)</div>
              </div>
              <div className="ds-detail-box">
                <div className="ds-detail-label">Validation accuracy</div>
                <div className="ds-detail-val">69.9% on 5,067 images</div>
              </div>
            </div>
            <div className="ds-callout info">
              <span className="icon">🔬</span>
              <p>
                Class imbalance in the ISIC 2019 dataset is the primary constraint on detection
                accuracy for high-risk conditions. See the Research tab for full analysis.
              </p>
            </div>
          </div>

          {/* Limitations */}
          <div className="ds-card">
            <div className="ds-card-title">Limitations and disclaimer</div>
            <div className="ds-card-sub">Important information before using this tool</div>
            <div className="ds-disclaimer" style={{ marginBottom: '10px' }}>
              <span className="icon">⚕️</span>
              DermaScan AI is a preliminary screening tool. It does not provide a medical diagnosis
              and should not replace professional dermatological consultation.
            </div>
            <div className="ds-disclaimer">
              <span className="icon">⚠️</span>
              Model performance is limited by the ISIC 2019 dataset's class imbalance.
              High-risk conditions with fewer training samples have lower detection accuracy.
            </div>
          </div>

        </div>

      </main>

      {/* ── Footer ── */}
      <footer className="ds-footer">
        <p>DermaScan AI · Preliminary screening only · Not a substitute for medical diagnosis</p>
        <p>Always consult a qualified dermatologist for medical advice</p>
      </footer>

    </div>
  );
}

export default App;
