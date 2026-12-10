import { useState } from 'react'
import type { FormEvent } from 'react'
import type { AxiosInstance } from 'axios'
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  CloudSun,
  FlaskConical,
  ImagePlus,
  Loader2,
  MapPin,
  MinusCircle,
  RotateCcw,
  ScanLine,
  Send,
  ShieldAlert,
  Sprout,
  X,
  XCircle,
} from 'lucide-react'

type AgentStatus = 'running' | 'completed' | 'skipped' | 'failed'

interface AgentTrace {
  agent: 'disease_agent' | 'soil_agent' | 'crop_agent' | 'farming_advisor_agent'
  label: string
  status: 'completed' | 'skipped' | 'failed'
  reason: string
  duration_ms: number
  summary?: string | null
  error?: string | null
}

interface DiseaseResult {
  status: string
  source: string
  crop?: string | null
  disease?: string | null
  confidence?: number | null
  uncertain: boolean
  model_mode?: string | null
  model_warning?: string | null
  knowledge?: Record<string, string>
  image_url?: string | null
  prediction_id?: number | null
  message: string
  limitations: string[]
}

interface SoilResult {
  status: string
  data_source: string
  condition: string
  indicators: string[]
  measured_parameters: Record<string, number>
  missing_parameters: string[]
  soil_type?: string | null
  crop?: string | null
  analysis_mode: string
  disclaimer: string
}

interface CropResult {
  status: string
  model_status: string
  parameter_sources: Record<string, string>
  missing_parameters: string[]
  recommendations: { crop: string; score: number; reason: string }[]
  disclaimer: string
}

interface WeatherContext {
  status: string
  location?: string | null
  temperature?: number | null
  humidity?: number | null
  rainfall?: number | null
  wind_speed?: number | null
  condition?: string | null
  observed_at?: string | null
  advisory?: string | null
  source?: string | null
  error?: string | null
}

interface AdvisorResult {
  status: string
  provider: string
  model?: string | null
  fallback_reason?: string | null
  guidance: string
  next_steps: string[]
  missing_information_questions: string[]
  safety_notes: string[]
  retrieved_sources: string[]
}

interface AgenticResponse {
  conversation_id: number
  answer: string
  provider: string
  fallback_reason?: string | null
  routing_mode: 'ibm_watsonx' | 'openai_compatible' | 'deterministic_fallback'
  routing_reason: string
  agent_trace: AgentTrace[]
  weather?: WeatherContext | null
  disease_result?: DiseaseResult | null
  soil_result?: SoilResult | null
  crop_result?: CropResult | null
  advisor_result: AdvisorResult
  missing_information: string[]
  limitations: string[]
  disclaimer: string
}

interface ChatTurn {
  role: 'user' | 'assistant'
  content: string
  imagePreview?: string
  agenticData?: AgenticResponse
}

function providerLabel(provider: string) {
  if (provider === 'ibm_watsonx') return 'IBM watsonx.ai Granite'
  if (provider === 'openai_compatible') return 'OpenAI-compatible LLM'
  return 'Local grounded fallback'
}

function StatusBadge({ status }: { status: AgentStatus }) {
  if (status === 'running') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-bold text-amber-800">
        <Loader2 size={12} className="animate-spin" /> Running
      </span>
    )
  }
  if (status === 'completed') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-[11px] font-bold text-emerald-800">
        <CheckCircle2 size={12} /> Completed
      </span>
    )
  }
  if (status === 'failed') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-red-100 px-2.5 py-0.5 text-[11px] font-bold text-red-800">
        <XCircle size={12} /> Failed
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-bold text-slate-600">
      <MinusCircle size={12} /> Skipped
    </span>
  )
}

export function AgenticAssistant({
  api,
  languages,
}: {
  api: AxiosInstance
  languages: string[][]
}) {
  const [turns, setTurns] = useState<ChatTurn[]>([
    {
      role: 'assistant',
      content:
        'Ask a farming question, upload a crop leaf image, or include soil and location details. The orchestrator will coordinate only the relevant specialist agents.',
    },
  ])
  const [message, setMessage] = useState('')
  const [language, setLanguage] = useState('en')
  const [location, setLocation] = useState('')
  const [useSavedContext, setUseSavedContext] = useState(true)
  const [showParams, setShowParams] = useState(false)

  const [imageFile, setImageFile] = useState<File | null>(null)
  const [imagePreview, setImagePreview] = useState('')

  const [ph, setPh] = useState('')
  const [nitrogen, setNitrogen] = useState('')
  const [phosphorus, setPhosphorus] = useState('')
  const [potassium, setPotassium] = useState('')
  const [moisture, setMoisture] = useState('')
  const [soilType, setSoilType] = useState('')
  const [cropName, setCropName] = useState('')
  const [temperature, setTemperature] = useState('')
  const [humidity, setHumidity] = useState('')
  const [rainfall, setRainfall] = useState('')

  const [conversationId, setConversationId] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [latestResponse, setLatestResponse] = useState<AgenticResponse | null>(null)

  const clearImage = () => {
    setImageFile(null)
    setImagePreview('')
  }

  const resetConversation = () => {
    setConversationId(null)
    setLatestResponse(null)
    setError('')
    setTurns([
      {
        role: 'assistant',
        content:
          'Started a new session. Share your question, optional leaf image, or soil and location context.',
      },
    ])
  }

  const buildSoilPayload = () => {
    const data: Record<string, string | number> = {}
    if (ph !== '') data.ph = Number(ph)
    if (nitrogen !== '') data.nitrogen = Number(nitrogen)
    if (phosphorus !== '') data.phosphorus = Number(phosphorus)
    if (potassium !== '') data.potassium = Number(potassium)
    if (moisture !== '') data.moisture = Number(moisture)
    if (soilType.trim()) data.soil_type = soilType.trim()
    if (cropName.trim()) data.crop = cropName.trim()
    if (location.trim()) data.location = location.trim()
    return Object.keys(data).length > 0 ? data : null
  }

  const buildCropPayload = () => {
    const data: Record<string, number> = {}
    if (nitrogen !== '') data.nitrogen = Number(nitrogen)
    if (phosphorus !== '') data.phosphorus = Number(phosphorus)
    if (potassium !== '') data.potassium = Number(potassium)
    if (ph !== '') data.ph = Number(ph)
    if (temperature !== '') data.temperature = Number(temperature)
    if (humidity !== '') data.humidity = Number(humidity)
    if (rainfall !== '') data.rainfall = Number(rainfall)
    const hasClimate =
      temperature !== '' || humidity !== '' || rainfall !== ''
    return hasClimate && Object.keys(data).length > 0 ? data : null
  }

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const query = message.trim()
    if (!query || busy) return

    setError('')
    setBusy(true)
    const previewForTurn = imagePreview
    setTurns((prev) => [
      ...prev,
      { role: 'user', content: query, imagePreview: previewForTurn || undefined },
    ])
    setMessage('')

    const form = new FormData()
    form.append('message', query)
    form.append('language', language)
    form.append('use_saved_context', String(useSavedContext))
    if (conversationId !== null) form.append('conversation_id', String(conversationId))
    if (location.trim()) form.append('location', location.trim())

    const soilPayload = buildSoilPayload()
    if (soilPayload) form.append('soil_data', JSON.stringify(soilPayload))

    const cropPayload = buildCropPayload()
    if (cropPayload) form.append('crop_data', JSON.stringify(cropPayload))

    if (imageFile) form.append('image', imageFile)

    try {
      const { data } = await api.post<AgenticResponse>('/assistant/agentic', form, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      setConversationId(data.conversation_id)
      setLatestResponse(data)
      setTurns((prev) => [
        ...prev,
        { role: 'assistant', content: data.answer, agenticData: data },
      ])
      if (imageFile) clearImage()
    } catch (err: any) {
      setError(
        err?.response?.data?.detail ||
          'Agentic farming assistant request failed. Please verify your inputs and try again.'
      )
    } finally {
      setBusy(false)
    }
  }

  const activeTrace: {
    agent: string
    label: string
    status: AgentStatus
    reason: string
    duration_ms?: number
    summary?: string | null
    error?: string | null
  }[] = busy
    ? [
        {
          agent: 'orchestrator',
          label: 'Orchestrator & Agents',
          status: 'running',
          reason: 'Routing query and executing selected specialist agents on the backend...',
        },
      ]
    : latestResponse?.agent_trace || []

  return (
    <div className="grid gap-5 xl:grid-cols-[310px_1fr]">
      {/* Left rail: context controls + live/verified agent activity */}
      <aside className="space-y-4">
        <div className="rounded-2xl bg-white p-5 shadow-soft">
          <div className="flex items-center justify-between">
            <p className="text-xs font-bold uppercase tracking-wider text-slate-500">
              Assistant Context
            </p>
            <button
              type="button"
              onClick={resetConversation}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-semibold text-slate-600 hover:bg-slate-50"
            >
              <RotateCcw size={12} /> New chat
            </button>
          </div>

          <label className="mt-4 block text-xs font-bold text-slate-600">
            Response language
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm"
            >
              {languages.map(([code, name]) => (
                <option key={code} value={code}>
                  {name}
                </option>
              ))}
            </select>
          </label>

          <label className="mt-3 block text-xs font-bold text-slate-600">
            Field location (for Open-Meteo weather)
            <div className="mt-1.5 flex items-center gap-2 rounded-xl border border-slate-200 px-3 py-2">
              <MapPin size={15} className="shrink-0 text-leaf" />
              <input
                value={location}
                onChange={(e) => setLocation(e.target.value)}
                placeholder="e.g. Belagavi, Karnataka"
                className="min-w-0 flex-1 bg-transparent text-sm outline-none"
              />
            </div>
          </label>

          <label className="mt-3 flex items-center gap-2 text-xs text-slate-600">
            <input
              type="checkbox"
              checked={useSavedContext}
              onChange={(e) => setUseSavedContext(e.target.checked)}
              className="accent-forest"
            />
            Use my saved profile, soil test, and latest crop scan when relevant
          </label>

          <button
            type="button"
            onClick={() => setShowParams((v) => !v)}
            className="mt-4 flex w-full items-center justify-between rounded-xl border border-slate-200 px-3 py-2.5 text-xs font-bold text-forest hover:bg-slate-50"
          >
            <span>Optional Soil &amp; Climate Inputs</span>
            {showParams ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
          </button>

          {showParams && (
            <div className="mt-3 space-y-2.5 rounded-xl border border-slate-100 bg-slate-50 p-3 text-xs">
              <div className="grid grid-cols-2 gap-2">
                <label className="font-semibold text-slate-600">
                  Soil pH
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    max="14"
                    value={ph}
                    onChange={(e) => setPh(e.target.value)}
                    placeholder="0-14"
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5"
                  />
                </label>
                <label className="font-semibold text-slate-600">
                  Moisture (%)
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    max="100"
                    value={moisture}
                    onChange={(e) => setMoisture(e.target.value)}
                    placeholder="0-100"
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5"
                  />
                </label>
                <label className="font-semibold text-slate-600">
                  Nitrogen
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    value={nitrogen}
                    onChange={(e) => setNitrogen(e.target.value)}
                    placeholder="kg/ha"
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5"
                  />
                </label>
                <label className="font-semibold text-slate-600">
                  Phosphorus
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    value={phosphorus}
                    onChange={(e) => setPhosphorus(e.target.value)}
                    placeholder="kg/ha"
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5"
                  />
                </label>
                <label className="font-semibold text-slate-600">
                  Potassium
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    value={potassium}
                    onChange={(e) => setPotassium(e.target.value)}
                    placeholder="kg/ha"
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5"
                  />
                </label>
                <label className="font-semibold text-slate-600">
                  Crop
                  <input
                    value={cropName}
                    onChange={(e) => setCropName(e.target.value)}
                    placeholder="e.g. Tomato"
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5"
                  />
                </label>
              </div>
              <label className="block font-semibold text-slate-600">
                Soil type
                <select
                  value={soilType}
                  onChange={(e) => setSoilType(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5"
                >
                  <option value="">Not specified</option>
                  <option value="Loamy">Loamy</option>
                  <option value="Sandy">Sandy</option>
                  <option value="Clay">Clay</option>
                  <option value="Silty">Silty</option>
                  <option value="Black">Black</option>
                  <option value="Red">Red</option>
                </select>
              </label>
              <div className="grid grid-cols-3 gap-2 pt-1">
                <label className="font-semibold text-slate-600">
                  Temp (°C)
                  <input
                    type="number"
                    step="0.1"
                    value={temperature}
                    onChange={(e) => setTemperature(e.target.value)}
                    placeholder="Auto"
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5"
                  />
                </label>
                <label className="font-semibold text-slate-600">
                  Humidity %
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    max="100"
                    value={humidity}
                    onChange={(e) => setHumidity(e.target.value)}
                    placeholder="Auto"
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5"
                  />
                </label>
                <label className="font-semibold text-slate-600">
                  Rain (mm)
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    value={rainfall}
                    onChange={(e) => setRainfall(e.target.value)}
                    placeholder="Auto"
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5"
                  />
                </label>
              </div>
            </div>
          )}
        </div>

        {/* Verified Agent Activity Panel */}
        <div className="rounded-2xl bg-white p-5 shadow-soft">
          <div className="flex items-center justify-between">
            <p className="text-xs font-bold uppercase tracking-wider text-slate-500">
              Agent Activity
            </p>
            {latestResponse && !busy && (
              <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-bold text-slate-600">
                {latestResponse.routing_mode}
              </span>
            )}
          </div>

          {activeTrace.length === 0 ? (
            <p className="mt-3 text-xs leading-5 text-slate-500">
              Agent execution traces from the backend orchestrator will appear here after you submit a query.
            </p>
          ) : (
            <div className="mt-3 space-y-2.5">
              {activeTrace.map((item) => (
                <div
                  key={item.agent}
                  className="rounded-xl border border-slate-100 bg-slate-50/70 p-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-xs font-bold text-ink">{item.label}</p>
                    <StatusBadge status={item.status} />
                  </div>
                  <p className="mt-1.5 text-[11px] leading-4 text-slate-600">
                    {item.reason}
                  </p>
                  {item.summary && (
                    <p className="mt-1 text-[11px] font-semibold text-forest">
                      {item.summary}
                    </p>
                  )}
                  {item.error && (
                    <p className="mt-1 text-[11px] font-semibold text-red-700">
                      {item.error}
                    </p>
                  )}
                  {typeof item.duration_ms === 'number' && item.duration_ms > 0 && (
                    <p className="mt-1 text-[10px] text-slate-400">
                      {item.duration_ms.toFixed(0)} ms
                    </p>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </aside>

      {/* Main chat + agent findings */}
      <div className="flex flex-col gap-4">
        <div className="flex min-h-[540px] flex-col rounded-2xl border border-slate-100 bg-white shadow-soft">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b px-5 py-4">
            <div className="flex items-center gap-2.5">
              <span className="grid h-9 w-9 place-items-center rounded-xl bg-forest/10 text-forest">
                <Bot size={19} />
              </span>
              <div>
                <h2 className="font-bold text-ink">Agentic AI Farming Assistant</h2>
                <p className="text-xs text-slate-500">
                  Orchestrated Crop, Disease, Soil &amp; IBM watsonx.ai Granite Advisor
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {[
                'Why are my tomato leaves turning yellow?',
                'Which crop suits my soil and local weather?',
                'Assess soil pH 5.2 and nitrogen 15',
              ].map((sample) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => setMessage(sample)}
                  className="rounded-full border border-slate-200 px-3 py-1 text-[11px] font-medium text-slate-600 hover:border-leaf hover:text-forest"
                >
                  {sample}
                </button>
              ))}
            </div>
          </div>

          <div className="flex-1 space-y-4 overflow-y-auto p-5 max-h-[520px]">
            {turns.map((turn, idx) => (
              <div
                key={idx}
                className={`flex ${turn.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                <div
                  className={`max-w-[90%] rounded-2xl px-4 py-3 text-sm leading-6 ${
                    turn.role === 'user'
                      ? 'bg-forest text-white'
                      : 'bg-slate-100 text-ink'
                  }`}
                >
                  {turn.imagePreview && (
                    <img
                      src={turn.imagePreview}
                      alt="Uploaded crop leaf"
                      className="mb-2 h-32 w-32 rounded-xl object-cover"
                    />
                  )}
                  <p className="whitespace-pre-line">{turn.content}</p>

                  {turn.agenticData && (
                    <div className="mt-3 space-y-2 border-t border-slate-300/60 pt-2.5 text-xs">
                      <p className="font-semibold text-slate-600">
                        Advisor engine: {providerLabel(turn.agenticData.provider)}
                        {turn.agenticData.fallback_reason
                          ? ` · ${turn.agenticData.fallback_reason}`
                          : ''}
                      </p>

                      {turn.agenticData.advisor_result.next_steps.length > 0 && (
                        <div>
                          <p className="font-bold text-forest">Practical Next Steps</p>
                          <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-700">
                            {turn.agenticData.advisor_result.next_steps.map((step, i) => (
                              <li key={i}>{step}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {turn.agenticData.missing_information.length > 0 && (
                        <div className="rounded-xl border border-amber-200 bg-amber-50 p-2.5 text-amber-900">
                          <p className="font-bold">Additional Information Needed</p>
                          <ul className="mt-1 list-disc space-y-0.5 pl-4">
                            {turn.agenticData.missing_information.map((item, i) => (
                              <li key={i}>{item}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {turn.agenticData.limitations.length > 0 && (
                        <div className="rounded-xl border border-slate-200 bg-white p-2.5 text-slate-600">
                          <p className="font-bold text-slate-700">Limitations &amp; Uncertainty</p>
                          <ul className="mt-1 list-disc space-y-0.5 pl-4">
                            {turn.agenticData.limitations.map((lim, i) => (
                              <li key={i}>{lim}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      <p className="flex items-start gap-1.5 text-[11px] text-slate-500">
                        <ShieldAlert size={13} className="mt-0.5 shrink-0 text-amber-600" />
                        <span>{turn.agenticData.disclaimer}</span>
                      </p>
                    </div>
                  )}
                </div>
              </div>
            ))}

            {busy && (
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <Loader2 size={14} className="animate-spin text-forest" />
                Orchestrator is running selected agents…
              </div>
            )}
            {error && (
              <p role="alert" className="rounded-xl bg-red-50 p-3 text-sm text-red-700">
                {error}
              </p>
            )}
          </div>

          <form onSubmit={submit} className="border-t p-4">
            {imagePreview && (
              <div className="mb-3 flex items-center gap-3 rounded-xl border border-slate-200 bg-slate-50 p-2">
                <img
                  src={imagePreview}
                  alt="Selected leaf preview"
                  className="h-14 w-14 rounded-lg object-cover"
                />
                <div className="min-w-0 flex-1 text-xs">
                  <p className="truncate font-semibold text-ink">{imageFile?.name}</p>
                  <p className="text-slate-500">Ready for Disease Agent analysis</p>
                </div>
                <button
                  type="button"
                  aria-label="Remove image"
                  onClick={clearImage}
                  className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-200"
                >
                  <X size={16} />
                </button>
              </div>
            )}

            <div className="flex items-center gap-2.5">
              <label
                title="Attach leaf image"
                className="grid h-11 w-11 shrink-0 cursor-pointer place-items-center rounded-xl border border-slate-200 text-slate-600 hover:border-leaf hover:text-forest"
              >
                <ImagePlus size={19} />
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  className="hidden"
                  onChange={(e) => {
                    const selected = e.target.files?.[0]
                    if (selected) {
                      setImageFile(selected)
                      setImagePreview(URL.createObjectURL(selected))
                    }
                  }}
                />
              </label>
              <input
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                placeholder="Ask about yellow leaves, crop choice, soil health, or weather..."
                className="min-w-0 flex-1 rounded-xl border border-slate-200 px-4 py-2.5 text-sm outline-none focus:border-leaf"
              />
              <button
                type="submit"
                disabled={busy || !message.trim()}
                className="grid h-11 w-11 shrink-0 place-items-center rounded-xl bg-forest text-white disabled:opacity-50"
                aria-label="Send"
              >
                <Send size={18} />
              </button>
            </div>
          </form>
        </div>

        {/* Individual Structured Agent Output Cards */}
        {latestResponse && (
          <div className="grid gap-4 md:grid-cols-2">
            {latestResponse.disease_result && (
              <div className="rounded-2xl bg-white p-5 shadow-soft">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 font-bold text-ink">
                    <ScanLine size={17} className="text-leaf" /> Disease Agent
                  </div>
                  <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-600">
                    {latestResponse.disease_result.status}
                  </span>
                </div>
                <p className="mt-2 text-sm text-slate-700">
                  {latestResponse.disease_result.message}
                </p>
                {typeof latestResponse.disease_result.confidence === 'number' && (
                  <div className="mt-3">
                    <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-leaf"
                        style={{
                          width: `${Math.round(latestResponse.disease_result.confidence * 100)}%`,
                        }}
                      />
                    </div>
                    <p className="mt-1 text-xs text-slate-500">
                      Confidence: {(latestResponse.disease_result.confidence * 100).toFixed(1)}%
                      {latestResponse.disease_result.uncertain ? ' (Uncertain)' : ''}
                    </p>
                  </div>
                )}
                {latestResponse.disease_result.model_warning && (
                  <p className="mt-2 flex items-start gap-1.5 rounded-lg bg-amber-50 p-2 text-[11px] text-amber-800">
                    <AlertTriangle size={13} className="mt-0.5 shrink-0" />
                    <span>{latestResponse.disease_result.model_warning}</span>
                  </p>
                )}
              </div>
            )}

            {latestResponse.soil_result && (
              <div className="rounded-2xl bg-white p-5 shadow-soft">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 font-bold text-ink">
                    <FlaskConical size={17} className="text-leaf" /> Soil Agent
                  </div>
                  <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-600">
                    {latestResponse.soil_result.data_source.replace(/_/g, ' ')}
                  </span>
                </div>
                <p className="mt-2 text-sm font-semibold text-forest">
                  {latestResponse.soil_result.condition}
                </p>
                {Object.keys(latestResponse.soil_result.measured_parameters).length > 0 && (
                  <p className="mt-1 text-xs text-slate-600">
                    Measured:{' '}
                    {Object.entries(latestResponse.soil_result.measured_parameters)
                      .map(([k, v]) => `${k}=${v}`)
                      .join(', ')}
                  </p>
                )}
                {latestResponse.soil_result.missing_parameters.length > 0 && (
                  <p className="mt-1 text-xs text-amber-700">
                    Missing: {latestResponse.soil_result.missing_parameters.join(', ')}
                  </p>
                )}
                {latestResponse.soil_result.indicators.length > 0 && (
                  <ul className="mt-2 space-y-1 text-xs text-slate-600">
                    {latestResponse.soil_result.indicators.slice(0, 3).map((ind, idx) => (
                      <li key={idx}>• {ind}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            {latestResponse.crop_result && (
              <div className="rounded-2xl bg-white p-5 shadow-soft">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 font-bold text-ink">
                    <Sprout size={17} className="text-leaf" /> Crop Agent
                  </div>
                  <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-600">
                    {latestResponse.crop_result.model_status.replace(/_/g, ' ')}
                  </span>
                </div>
                {latestResponse.crop_result.recommendations.length > 0 ? (
                  <div className="mt-2 space-y-1.5">
                    {latestResponse.crop_result.recommendations.map((rec, idx) => (
                      <div
                        key={rec.crop}
                        className="flex items-center justify-between rounded-lg border border-slate-100 px-3 py-2 text-xs"
                      >
                        <span className="font-bold text-forest">
                          {idx + 1}. {rec.crop}
                        </span>
                        <span className="font-semibold text-slate-600">
                          {Math.round(rec.score * 100)}%
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-amber-700">
                    {latestResponse.crop_result.disclaimer}
                  </p>
                )}
              </div>
            )}

            {latestResponse.weather && latestResponse.weather.status !== 'no_location' && (
              <div className="rounded-2xl bg-white p-5 shadow-soft">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 font-bold text-ink">
                    <CloudSun size={17} className="text-leaf" /> Weather Context (Open-Meteo)
                  </div>
                  <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-600">
                    {latestResponse.weather.status}
                  </span>
                </div>
                {latestResponse.weather.status === 'completed' ? (
                  <div className="mt-2 text-xs text-slate-700">
                    <p className="font-semibold">
                      {latestResponse.weather.location} · {latestResponse.weather.condition}
                    </p>
                    <p className="mt-1">
                      Temp {latestResponse.weather.temperature}°C · Humidity{' '}
                      {latestResponse.weather.humidity}% · Rain {latestResponse.weather.rainfall} mm
                    </p>
                    <p className="mt-1.5 text-slate-600">{latestResponse.weather.advisory}</p>
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-slate-600">
                    {latestResponse.weather.error ||
                      'Live weather lookup was skipped for this query.'}
                  </p>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
