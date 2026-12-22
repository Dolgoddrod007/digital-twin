import { useEffect, useMemo, useRef, useState } from 'react'
import type { FormEvent, KeyboardEvent } from 'react'
import './App.css'

type Screen = 'loading' | 'login' | 'consent' | 'twins' | 'chat' | 'onboarding'
type Twin = {
  id: number
  name: string
  kind: 'test' | 'created'
  state: string
  activated_at: string | null
  expires_at: string | null
}
type Message = {
  id: number | string
  role: 'user' | 'assistant'
  content: string
  created_at: string | null
}
type Question = {
  id: string
  prompt: string
  required: boolean
  max_length: number
  block: number
  block_title: string
}
type Questionnaire = {
  questions: Question[]
  answers: Record<string, string>
  step_index: number
  status: string
  has_unconfirmed_conversation: boolean
  twin_id?: number
}
type ApiResult<T> = T

const API_PREFIX = '/api'

class RequestError extends Error {
  code: string
  retry: boolean

  constructor(code: string, message: string, retry = false) {
    super(message)
    this.code = code
    this.retry = retry
  }
}

function csrfToken(): string {
  const entry = document.cookie
    .split('; ')
    .find((item) => item.startsWith('dt_csrf='))
  return entry ? decodeURIComponent(entry.slice('dt_csrf='.length)) : ''
}

async function api<T>(
  path: string,
  init: RequestInit = {},
): Promise<ApiResult<T>> {
  const headers = new Headers(init.headers)
  const method = (init.method ?? 'GET').toUpperCase()
  if (typeof init.body === 'string' && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  if (!['GET', 'HEAD', 'OPTIONS'].includes(method)) {
    const token = csrfToken()
    if (token) headers.set('X-CSRF-Token', token)
  }

  let response: Response
  try {
    response = await fetch(`${API_PREFIX}${path}`, {
      ...init,
      headers,
      credentials: 'same-origin',
    })
  } catch {
    throw new RequestError(
      'network_unavailable',
      'Не удалось связаться с сервером. Проверьте подключение и повторите запрос.',
      true,
    )
  }

  let body: Record<string, unknown>
  try {
    body = (await response.json()) as Record<string, unknown>
  } catch {
    body = {}
  }
  if (response.status === 401 && !path.startsWith('/auth/login')) {
    window.dispatchEvent(new Event('dt-auth-expired'))
  }
  if (!response.ok) {
    const detail = body.detail
    const data =
      typeof detail === 'object' && detail !== null
        ? (detail as Record<string, unknown>)
        : {}
    const code = String(data.code ?? `http_${response.status}`)
    throw new RequestError(
      code,
      userMessageFor(code, response.status),
      data.retry === true,
    )
  }
  return body as ApiResult<T>
}

function userMessageFor(code: string, status: number): string {
  const messages: Record<string, string> = {
    invalid_credentials: 'Проверьте логин и пароль.',
    login_rate_limited: 'Слишком много попыток. Попробуйте позже.',
    registration_rate_limited: 'Слишком много регистраций с этого адреса. Попробуйте позже.',
    username_invalid: 'Логин: от 3 до 64 символов, латинские буквы, цифры, точка, дефис или подчеркивание.',
    username_taken: 'Этот логин уже занят.',
    consent_required: 'Сначала подтвердите условия использования.',
    consent_declined: 'Без согласия продолжить нельзя.',
    twin_not_found: 'Этот профиль недоступен для текущего аккаунта.',
    twin_expired: 'Срок доступности этого профиля завершен.',
    generation_unavailable: 'Не удалось получить ответ от сервера.',
    file_too_large: 'Файл превышает допустимый размер.',
    text_too_long: 'В TXT слишком много текста.',
    txt_only: 'Можно загрузить только TXT-файл.',
    invalid_text_file: 'Файл не распознан как обычный текст.',
    unsupported_text_encoding: 'Сохраните файл в UTF-8 или Windows-1251.',
    empty_text_file: 'В файле нет текста.',
    questionnaire_incomplete: 'Заполните все шаги анкеты или пропустите необязательные.',
    profile_creation_failed: 'Не удалось создать профиль. Ответы сохранены; попробуйте позже.',
    profile_already_created: 'Профиль уже создан.',
    another_message_processing: 'Предыдущий запрос еще обрабатывается.',
    message_rate_limited: 'Слишком частые сообщения. Подождите немного и попробуйте снова.',
    operation_not_completed: 'Запрос уже принят, но еще не завершен. Обновите историю перед новой отправкой.',
    operation_key_conflict: 'Ключ запроса уже использован для другого сообщения.',
    csrf_failed: 'Сессия устарела. Обновите страницу и войдите снова.',
    test_twin_reset_conflict: 'Профиль уже изменился. Обновите список диалогов.',
  }
  return messages[code] ?? (status >= 500 ? 'Сервис временно недоступен.' : 'Не удалось выполнить запрос.')
}

function formatTime(value: string | null): string {
  if (!value) return ''
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return ''
  return new Intl.DateTimeFormat('ru-RU', {
    hour: '2-digit',
    minute: '2-digit',
  }).format(date)
}

function stateLabel(state: string): string {
  if (state === 'ACTIVE') return 'Доступен'
  if (state === 'FADING') return 'Угасает'
  if (state === 'FAREWELL') return 'Завершает работу'
  if (state === 'LOCKED') return 'Срок завершен'
  return 'Состояние не определено'
}

function App() {
  const [screen, setScreen] = useState<Screen>('loading')
  const [username, setUsername] = useState('')
  const [loginName, setLoginName] = useState('')
  const [password, setPassword] = useState('')
  const [passwordConfirmation, setPasswordConfirmation] = useState('')
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login')
  const [consentText, setConsentText] = useState('')
  const [consentVersion, setConsentVersion] = useState('')
  const [consentChecked, setConsentChecked] = useState(false)
  const [twins, setTwins] = useState<Twin[]>([])
  const [testTwins, setTestTwins] = useState<{ key: string; name: string }[]>([])
  const [selectedTwin, setSelectedTwin] = useState<Twin | null>(null)
  const [messages, setMessages] = useState<Record<number, Message[]>>({})
  const [historyBefore, setHistoryBefore] = useState<Record<number, number | null>>({})
  const [historyHasMore, setHistoryHasMore] = useState<Record<number, boolean>>({})
  const [loadingHistory, setLoadingHistory] = useState(false)
  const [resetBusy, setResetBusy] = useState(false)
  const [sendingTwinId, setSendingTwinId] = useState<number | null>(null)
  const [draft, setDraft] = useState('')
  const [pendingSend, setPendingSend] = useState<{
    twinId: number
    text: string
    key: string
  } | null>(null)
  const [pendingRetryAllowed, setPendingRetryAllowed] = useState(false)
  const [loginError, setLoginError] = useState('')
  const [error, setError] = useState('')
  const [loginBusy, setLoginBusy] = useState(false)
  const [questionnaire, setQuestionnaire] = useState<Questionnaire | null>(null)
  const [onboardingStage, setOnboardingStage] = useState<'questions' | 'review' | 'upload'>('questions')
  const [questionIndex, setQuestionIndex] = useState(0)
  const [answerDraft, setAnswerDraft] = useState('')
  const [uploadLimits, setUploadLimits] = useState({ max_bytes: 20 * 1024 * 1024, max_characters: 200_000 })
  const [uploadPreview, setUploadPreview] = useState<{
    preview: string
    characters: number
  } | null>(null)
  const [uploadBusy, setUploadBusy] = useState(false)
  const [profileBusy, setProfileBusy] = useState(false)
  const messageEndRef = useRef<HTMLDivElement>(null)

  const activeQuestions = questionnaire?.questions ?? []
  const currentQuestion = activeQuestions[questionIndex]
  const groupedAnswers = useMemo(() => {
    if (!questionnaire) return []
    const groups = new Map<number, { title: string; questions: Question[] }>()
    questionnaire.questions.forEach((question) => {
      const group = groups.get(question.block) ?? {
        title: question.block_title,
        questions: [],
      }
      group.questions.push(question)
      groups.set(question.block, group)
    })
    return [...groups.values()]
  }, [questionnaire])
  const selectedMessages = selectedTwin ? messages[selectedTwin.id] ?? [] : []

  function clearPrivateState(): void {
    setUsername('')
    setTwins([])
    setTestTwins([])
    setSelectedTwin(null)
    setMessages({})
    setHistoryBefore({})
    setHistoryHasMore({})
    setSendingTwinId(null)
    setPendingSend(null)
    setPendingRetryAllowed(false)
    setQuestionnaire(null)
    setUploadPreview(null)
    setDraft('')
    setError('')
  }

  async function fetchTwins(): Promise<void> {
    const result = await api<{
      available_test_twins: { key: string; name: string }[]
      my_twins: Twin[]
    }>('/twins')
    setTwins(result.my_twins)
    setTestTwins(result.available_test_twins)
    setSelectedTwin((current) =>
      current ? result.my_twins.find((twin) => twin.id === current.id) ?? current : null,
    )
  }

  async function loadTwins(): Promise<void> {
    await fetchTwins()
    setScreen('twins')
  }

  async function loadConsent(): Promise<void> {
    const result = await api<{
      version: string
      text: string
      accepted: boolean
    }>('/consent')
    setConsentText(result.text)
    setConsentVersion(result.version)
    if (result.accepted) await loadTwins()
    else setScreen('consent')
  }

  useEffect(() => {
    let active = true
    const initialize = async () => {
      try {
        const account = await api<{ username: string }>('/auth/me')
        if (!active) return
        setUsername(account.username)
        await loadConsent()
      } catch (reason) {
        if (!active) return
        if (reason instanceof RequestError && reason.code === 'unauthenticated') {
          setScreen('login')
        } else {
          setError(reason instanceof Error ? reason.message : 'Не удалось загрузить приложение.')
          setScreen('login')
        }
      }
    }
    void initialize()
    const onExpired = () => {
      clearPrivateState()
      setScreen('login')
      setLoginError('Сессия завершилась. Войдите снова.')
    }
    window.addEventListener('dt-auth-expired', onExpired)
    return () => {
      active = false
      window.removeEventListener('dt-auth-expired', onExpired)
    }
    // Initialization runs once; loaders are event handlers, not reactive state.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (screen === 'chat') {
      messageEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
    }
  }, [messages, screen, selectedTwin?.id, sendingTwinId])

  async function handleLogin(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    setLoginBusy(true)
    setLoginError('')
    setError('')
    if (authMode === 'register' && password !== passwordConfirmation) {
      setLoginError('Пароли не совпадают.')
      setLoginBusy(false)
      return
    }
    try {
      const account = await api<{ username: string }>(
        authMode === 'register' ? '/auth/register' : '/auth/login',
        {
          method: 'POST',
          body: JSON.stringify({ username: loginName, password }),
        },
      )
      setUsername(account.username)
      setPassword('')
      setPasswordConfirmation('')
      await loadConsent()
    } catch (reason) {
      setLoginError(reason instanceof Error ? reason.message : 'Не удалось войти.')
    } finally {
      setLoginBusy(false)
    }
  }

  async function acceptConsent(): Promise<void> {
    setError('')
    try {
      await api('/consent', {
        method: 'POST',
        body: JSON.stringify({ version: consentVersion, accepted: true }),
      })
      await loadTwins()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Не удалось сохранить согласие.')
    }
  }

  async function signOut(): Promise<void> {
    setError('')
    try {
      await api('/auth/logout', { method: 'POST' })
    } catch (reason) {
      if (!(reason instanceof RequestError && reason.code === 'unauthenticated')) {
        setError(reason instanceof Error ? reason.message : 'Не удалось завершить сессию.')
        return
      }
    }
    clearPrivateState()
    setScreen('login')
  }

  async function refreshTwins(): Promise<void> {
    setError('')
    try {
      await fetchTwins()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Не удалось загрузить профили.')
    }
  }

  async function chooseTestTwin(key: string): Promise<void> {
    setError('')
    try {
      const result = await api<{ twin: Twin }>('/twins/test/select', {
        method: 'POST',
        body: JSON.stringify({ key }),
      })
      await loadTwins()
      await openChat(result.twin)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Профиль недоступен.')
    }
  }

  async function resetSelectedTestTwin(): Promise<void> {
    if (!selectedTwin || selectedTwin.kind !== 'test' || resetBusy || sendingTwinId !== null || pendingSend !== null) return
    const accepted = window.confirm(
      'Начать заново с этим двойником? Создастся новая история и начнётся новый срок до 7 суток. ' +
      'Прежняя история сохранится в базе, но не будет доступна в этом диалоге.',
    )
    if (!accepted) return
    setResetBusy(true)
    setError('')
    try {
      const result = await api<{ twin: Twin }>(`/twins/${selectedTwin.id}/reset-test`, { method: 'POST' })
      setMessages((current) => ({ ...current, [result.twin.id]: [] }))
      await openChat(result.twin)
      await fetchTwins()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Не удалось начать диалог заново.')
    } finally {
      setResetBusy(false)
    }
  }

  async function loadMessages(twinId: number, beforeId?: number): Promise<void> {
    setLoadingHistory(true)
    try {
      const query = new URLSearchParams({ limit: '50' })
      if (beforeId) query.set('before_id', String(beforeId))
      const result = await api<{
        messages: Message[]
        has_more: boolean
        next_before_id: number | null
      }>(`/twins/${twinId}/messages?${query}`)
      setMessages((current) => ({
        ...current,
        [twinId]: beforeId
          ? [...result.messages, ...(current[twinId] ?? [])]
          : result.messages,
      }))
      setHistoryHasMore((current) => ({ ...current, [twinId]: result.has_more }))
      setHistoryBefore((current) => ({
        ...current,
        [twinId]: result.next_before_id,
      }))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Не удалось загрузить историю.')
    } finally {
      setLoadingHistory(false)
    }
  }

  async function openChat(twin: Twin): Promise<void> {
    setSelectedTwin(twin)
    setDraft('')
    setPendingSend(null)
    setError('')
    setScreen('chat')
    await loadMessages(twin.id)
  }

  async function loadOlderMessages(): Promise<void> {
    if (!selectedTwin) return
    const beforeId = historyBefore[selectedTwin.id]
    if (beforeId) await loadMessages(selectedTwin.id, beforeId)
  }

  async function performSend(operation: { twinId: number; text: string; key: string }): Promise<void> {
    setSendingTwinId(operation.twinId)
    setError('')
    try {
      await api(`/twins/${operation.twinId}/messages`, {
        method: 'POST',
        headers: { 'Idempotency-Key': operation.key },
        body: JSON.stringify({ message: operation.text }),
      })
      setPendingSend(null)
      setPendingRetryAllowed(false)
      setDraft('')
      await loadMessages(operation.twinId)
      await refreshTwins()
    } catch (reason) {
      setPendingRetryAllowed(
        !(reason instanceof RequestError) || reason.retry,
      )
      setError(reason instanceof Error ? reason.message : 'Ответ не получен.')
      if (reason instanceof RequestError && reason.code === 'twin_expired') {
        await refreshTwins()
      }
    } finally {
      setSendingTwinId(null)
    }
  }

  async function submitMessage(event?: FormEvent<HTMLFormElement>): Promise<void> {
    event?.preventDefault()
    if (!selectedTwin || !draft.trim() || resetBusy || sendingTwinId !== null) return
    const operation = {
      twinId: selectedTwin.id,
      text: draft.trim(),
      key: crypto.randomUUID(),
    }
    setPendingSend(operation)
    await performSend(operation)
  }

  async function retryMessage(): Promise<void> {
    if (!pendingSend || sendingTwinId !== null || !pendingRetryAllowed) return
    await performSend(pendingSend)
  }

  async function resolvePendingMessage(): Promise<void> {
    if (!pendingSend || sendingTwinId !== null) return
    await loadMessages(pendingSend.twinId)
    setPendingSend(null)
    setPendingRetryAllowed(false)
    setDraft('')
    setError('')
  }

  function onComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>): void {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void submitMessage()
    }
  }

  async function startOnboarding(): Promise<void> {
    setError('')
    try {
      const data = await api<Questionnaire>('/onboarding')
      setQuestionnaire(data)
      setQuestionIndex(data.step_index)
      setAnswerDraft(data.answers[data.questions[data.step_index]?.id] ?? '')
      setOnboardingStage(data.step_index >= data.questions.length ? 'review' : 'questions')
      setScreen('onboarding')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Не удалось открыть анкету.')
    }
  }

  async function saveCurrentAnswer(): Promise<boolean> {
    if (!currentQuestion || !questionnaire) return false
    if (currentQuestion.required && !answerDraft.trim()) {
      setError('Ответьте на обязательный вопрос, чтобы продолжить.')
      return false
    }
    if (answerDraft.length > currentQuestion.max_length) {
      setError(`Максимальная длина ответа — ${currentQuestion.max_length} символов.`)
      return false
    }
    try {
      const data = await api<Questionnaire>('/onboarding/answer', {
        method: 'PUT',
        body: JSON.stringify({
          field_id: currentQuestion.id,
          answer: answerDraft,
        }),
      })
      setQuestionnaire(data)
      setError('')
      return true
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Не удалось сохранить ответ.')
      return false
    }
  }

  async function nextQuestion(): Promise<void> {
    if (!questionnaire) return
    if (!(await saveCurrentAnswer())) return
    if (questionIndex + 1 >= questionnaire.questions.length) {
      setOnboardingStage('review')
      return
    }
    const next = questionIndex + 1
    setQuestionIndex(next)
    setAnswerDraft(questionnaire.answers[questionnaire.questions[next].id] ?? '')
  }

  function previousQuestion(): void {
    if (!questionnaire || questionIndex <= 0) return
    const previous = questionIndex - 1
    setQuestionIndex(previous)
    setAnswerDraft(questionnaire.answers[questionnaire.questions[previous].id] ?? '')
    setError('')
  }

  function editQuestion(index: number): void {
    if (!questionnaire) return
    setQuestionIndex(index)
    setAnswerDraft(questionnaire.answers[questionnaire.questions[index].id] ?? '')
    setOnboardingStage('questions')
    setError('')
  }

  async function openUploadChoice(): Promise<void> {
    setError('')
    try {
      const limits = await api<{ max_bytes: number; max_characters: number }>(
        '/onboarding/file-limits',
      )
      setUploadLimits(limits)
      setUploadPreview(null)
      setOnboardingStage('upload')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Не удалось открыть загрузку.')
    }
  }

  async function previewFile(file: File | undefined): Promise<void> {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.txt')) {
      setError('Выберите файл с расширением .txt.')
      return
    }
    if (file.size > uploadLimits.max_bytes) {
      setError('Файл превышает допустимый размер.')
      return
    }
    setUploadBusy(true)
    setError('')
    try {
      const result = await api<{ preview: string; characters: number }>(
        '/onboarding/conversation/preview',
        {
          method: 'POST',
          headers: {
            'Content-Type': 'text/plain; charset=utf-8',
            'X-Filename': file.name,
          },
          body: file,
        },
      )
      setUploadPreview(result)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Не удалось прочитать файл.')
    } finally {
      setUploadBusy(false)
    }
  }

  async function completeProfile(path: string): Promise<void> {
    setProfileBusy(true)
    setError('')
    try {
      const result = await api<{ twin: Twin; embeddings_available: boolean }>(path, {
        method: 'POST',
      })
      await loadTwins()
      const created = result.twin
      await openChat(created)
      if (!result.embeddings_available) {
        setError('Профиль создан, но локальный поиск по материалам ограничен: эмбеддинги недоступны.')
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Не удалось создать профиль.')
    } finally {
      setProfileBusy(false)
    }
  }

  async function cancelUpload(): Promise<void> {
    setError('')
    try {
      const data = await api<Questionnaire>('/onboarding/conversation/cancel', {
        method: 'POST',
      })
      setQuestionnaire(data)
      setUploadPreview(null)
      setOnboardingStage('review')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Не удалось отменить загрузку.')
    }
  }

  async function loadTwinsAndClearSelection(): Promise<void> {
    setSelectedTwin(null)
    setScreen('twins')
    await refreshTwins()
  }

  if (screen === 'loading') {
    return <main className="loading-screen" aria-live="polite">Загружаем приложение…</main>
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <button
          className="brand"
          type="button"
          onClick={() => (screen === 'chat' ? void loadTwinsAndClearSelection() : void refreshTwins())}
          aria-label="Digital Twin — на главную"
        >
          <span className="brand-mark" aria-hidden="true">dt</span>
          <span>digital twin</span>
        </button>
        <div className="topbar-right">
          {username && <span className="account-name">{username}</span>}
          {username && (
            <button type="button" className="quiet-button" onClick={() => void signOut()}>
              Выйти
            </button>
          )}
        </div>
      </header>

      {error && (
        <div className="notice notice-error" role="alert">
          <span>{error}</span>
          <button type="button" aria-label="Скрыть сообщение" onClick={() => setError('')}>×</button>
        </div>
      )}

      {screen === 'login' && (
        <section className="auth-layout">
          <form className="panel auth-panel" onSubmit={(event) => void handleLogin(event)}>
            <h1>{authMode === 'register' ? 'Создать аккаунт' : 'Войти в аккаунт'}</h1>
            <p className="muted">
              {authMode === 'register'
                ? 'Зарегистрируйтесь, чтобы выбрать демо-образ или создать свой.'
                : 'Войдите, чтобы продолжить.'}
            </p>
            <label className="field-label" htmlFor="login">Логин</label>
            <input
              id="login"
              autoComplete="username"
              maxLength={64}
              value={loginName}
              onChange={(event) => setLoginName(event.target.value)}
              required
            />
            <label className="field-label" htmlFor="password">Пароль</label>
            <input
              id="password"
              type="password"
              autoComplete={authMode === 'register' ? 'new-password' : 'current-password'}
              minLength={authMode === 'register' ? 12 : 1}
              maxLength={1024}
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              required
            />
            {authMode === 'register' && (
              <>
                <p className="password-hint">Не менее 12 символов.</p>
                <label className="field-label" htmlFor="password-confirmation">Повторите пароль</label>
                <input
                  id="password-confirmation"
                  type="password"
                  autoComplete="new-password"
                  minLength={12}
                  maxLength={1024}
                  value={passwordConfirmation}
                  onChange={(event) => setPasswordConfirmation(event.target.value)}
                  required
                />
              </>
            )}
            {loginError && <p className="inline-error" role="alert">{loginError}</p>}
            <button className="primary-button full-width" type="submit" disabled={loginBusy}>
              {loginBusy
                ? 'Подождите…'
                : authMode === 'register'
                  ? 'Зарегистрироваться'
                  : 'Продолжить'}
              <span aria-hidden="true">→</span>
            </button>
            <button
              type="button"
              className="auth-mode-toggle"
              onClick={() => {
                setAuthMode((mode) => (mode === 'login' ? 'register' : 'login'))
                setLoginError('')
                setPassword('')
                setPasswordConfirmation('')
              }}
            >
              {authMode === 'register' ? 'Уже есть аккаунт? Войти' : 'Нет аккаунта? Зарегистрироваться'}
            </button>
            <p className="fine-print">Пароль не менее 12 символов.</p>
          </form>
        </section>
      )}

      {screen === 'consent' && (
        <section className="narrow-page">
          <p className="lead">Пожалуйста, ознакомьтесь с условиями использования веб-приложения.</p>
          <div className="panel consent-copy">
            <div className="consent-icon" aria-hidden="true">i</div>
            <p>{consentText}</p>
            <ul>
              <li>Ваш диалог доступен только этому аккаунту.</li>
              <li>Не загружайте чужие переписки без разрешения.</li>
            </ul>
          </div>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={consentChecked}
              onChange={(event) => setConsentChecked(event.target.checked)}
            />
            <span>Я прочитал(а) и согласен(на) продолжить.</span>
          </label>
          <div className="button-row">
            <button className="quiet-button" type="button" onClick={() => void signOut()}>
              Не согласен
            </button>
            <button
              className="primary-button"
              type="button"
              disabled={!consentChecked}
              onClick={() => void acceptConsent()}
            >
              Согласен и продолжить <span aria-hidden="true">→</span>
            </button>
          </div>
        </section>
      )}

      {screen === 'twins' && (
        <section className="page-content">
          <div className="page-heading">
            <div>
              <div className="eyebrow">ВАШЕ ПРОСТРАНСТВО</div>
              <h1>Выберите собеседника</h1>
              <p className="muted">У каждого профиля своя история и срок доступности.</p>
            </div>
            <button className="primary-button" type="button" onClick={() => void startOnboarding()}>
              <span aria-hidden="true">＋</span> Создать двойника
            </button>
          </div>

          {twins.length > 0 && (
            <>
              <h2 className="section-title">Мои диалоги</h2>
              <div className="twin-grid">
                {twins.map((twin) => (
                  <TwinCard key={twin.id} twin={twin} onOpen={() => void openChat(twin)} />
                ))}
              </div>
            </>
          )}

          {testTwins.length > 0 && (
            <>
              <div className="section-title-row">
                <h2 className="section-title">Тестовые образы</h2>
                <span className="tag">ДОСТУПНЫ ВСЕМ</span>
              </div>
              <div className="twin-grid">
                {testTwins.map((twin) => (
                  <article className="twin-card test-card" key={twin.key}>
                    <div className="avatar avatar-test">{twin.name.slice(0, 1)}</div>
                    <div className="twin-card-content">
                      <span className="eyebrow">ТЕСТОВЫЙ ПРОФИЛЬ</span>
                      <h3>{twin.name}</h3>
                      <p className="muted">Ваша копия и отдельная история диалога.</p>
                      <button
                        type="button"
                        className="outline-button"
                        onClick={() => void chooseTestTwin(twin.key)}
                      >
                        Открыть диалог <span aria-hidden="true">→</span>
                      </button>
                    </div>
                  </article>
                ))}
              </div>
            </>
          )}

          {twins.length === 0 && testTwins.length === 0 && (
            <div className="empty-state panel">
              <div className="empty-symbol" aria-hidden="true">✦</div>
              <h2>Здесь появится ваш диалог</h2>
              <p className="muted">Создайте цифровой образ, ответив на вопросы анкеты.</p>
              <button className="primary-button" type="button" onClick={() => void startOnboarding()}>
                Начать анкету <span aria-hidden="true">→</span>
              </button>
            </div>
          )}
        </section>
      )}

      {screen === 'chat' && selectedTwin && (
        <section className="chat-layout">
          <div className="chat-header">
            <button type="button" className="back-button" disabled={resetBusy} onClick={() => void loadTwinsAndClearSelection()}>
              <span aria-hidden="true">←</span> Все диалоги
            </button>
            <div className="chat-person">
              <div className="avatar avatar-small">{selectedTwin.name.slice(0, 1)}</div>
              <div>
                <h1>{selectedTwin.name}</h1>
                <div className="chat-status">
                  <span className={`status-dot ${selectedTwin.state.toLowerCase()}`} />
                  {stateLabel(selectedTwin.state)}
                </div>
              </div>
            </div>
          </div>
          <div className="chat-intro">
            <span aria-hidden="true">✦</span>
            Вы общаетесь с цифровым образом. Его ответы могут быть неточными.
            {selectedTwin.kind === 'test' && (
              <button
                type="button"
                className="quiet-button"
                disabled={resetBusy || sendingTwinId !== null || pendingSend !== null}
                onClick={() => void resetSelectedTestTwin()}
              >
                {resetBusy ? 'Создаём диалог…' : 'Начать заново'}
              </button>
            )}
          </div>
          <div className="message-list" aria-live="polite" aria-label={`История диалога с ${selectedTwin.name}`}>
            {historyHasMore[selectedTwin.id] && (
              <button
                type="button"
                className="load-older"
                disabled={loadingHistory}
                onClick={() => void loadOlderMessages()}
              >
                {loadingHistory ? 'Загружаем…' : 'Загрузить предыдущие сообщения'}
              </button>
            )}
            {selectedMessages.length === 0 && !loadingHistory && (
              <div className="conversation-empty">
                <span className="empty-symbol" aria-hidden="true">✦</span>
                <p>Начните разговор, когда будете готовы.</p>
              </div>
            )}
            {selectedMessages.map((message) => (
              <MessageBubble key={message.id} message={message} twinName={selectedTwin.name} />
            ))}
            {pendingSend?.twinId === selectedTwin.id && (
              <div className="message-row user-row pending-row">
                <div className="message-bubble user-bubble">
                  <p>{pendingSend.text}</p>
                  <span className="message-time">Отправка не подтверждена</span>
                </div>
              </div>
            )}
            {sendingTwinId === selectedTwin.id && (
              <div className={`message-row assistant-row typing-indicator typing-indicator--${selectedTwin.state.toLowerCase()}`}>
                <div className="message-avatar" aria-hidden="true">{selectedTwin.name.slice(0, 1)}</div>
                <div className="typing-bubble" role="status" aria-live="polite">
                  <span className="typing-dots"><i /><i /><i /></span>
                  <span>Печатает…</span>
                </div>
              </div>
            )}
            <div ref={messageEndRef} />
          </div>
          <div className="composer-wrap">
            {pendingSend?.twinId === selectedTwin.id && sendingTwinId === null && (
              <div className="retry-bar">
                <span>Результат отправки не подтвержден. Проверьте историю перед новым сообщением.</span>
                {pendingRetryAllowed ? (
                  <button type="button" onClick={() => void retryMessage()}>
                    Повторить безопасно
                  </button>
                ) : (
                  <button type="button" onClick={() => void resolvePendingMessage()}>
                    Обновить историю
                  </button>
                )}
              </div>
            )}
            {selectedTwin.state === 'LOCKED' || selectedTwin.state === 'UNKNOWN' ? (
              <div className="locked-message" role="status">
                Срок общения завершен. История остается доступна для просмотра.
              </div>
            ) : (
              <form className="composer" onSubmit={(event) => void submitMessage(event)}>
                <label className="visually-hidden" htmlFor="message-input">Ваше сообщение</label>
                <textarea
                  id="message-input"
                  placeholder="Напишите сообщение…"
                  rows={1}
                  value={draft}
                  maxLength={10_000}
                  onChange={(event) => setDraft(event.target.value)}
                  onKeyDown={onComposerKeyDown}
                  disabled={resetBusy || sendingTwinId !== null || pendingSend !== null}
                />
                <button
                  className="send-button"
                  type="submit"
                  disabled={!draft.trim() || resetBusy || sendingTwinId !== null || pendingSend !== null}
                  aria-label="Отправить сообщение"
                >
                  <span aria-hidden="true">↑</span>
                </button>
              </form>
            )}
          </div>
        </section>
      )}

      {screen === 'onboarding' && questionnaire && (
        <section className="onboarding-layout">
          <div className="onboarding-top">
            <button type="button" className="back-button" onClick={() => void loadTwinsAndClearSelection()}>
              <span aria-hidden="true">←</span> К диалогам
            </button>
            <span className="eyebrow">СОЗДАНИЕ ЦИФРОВОГО ОБРАЗА</span>
          </div>
          {onboardingStage === 'questions' && currentQuestion && (
            <div className="onboarding-card panel">
              <div className="progress-meta">
                <span className="eyebrow">БЛОК {currentQuestion.block} · {currentQuestion.block_title.toUpperCase()}</span>
                <span>Вопрос {questionIndex + 1} из {activeQuestions.length}</span>
              </div>
              <div className="progress-track" aria-hidden="true">
                <span style={{ width: `${((questionIndex + 1) / activeQuestions.length) * 100}%` }} />
              </div>
              <h1>{currentQuestion.prompt}</h1>
              {!currentQuestion.required && <span className="optional-label">Необязательный вопрос</span>}
              <label className="visually-hidden" htmlFor="answer-input">
                Ответ на вопрос {questionIndex + 1}
              </label>
              <textarea
                id="answer-input"
                className="answer-input"
                value={answerDraft}
                maxLength={currentQuestion.max_length}
                rows={5}
                onChange={(event) => setAnswerDraft(event.target.value)}
                placeholder="Ваш ответ…"
              />
              <div className="answer-meta">
                <span>{currentQuestion.required ? 'Ответ обязателен' : 'Можно оставить пустым'}</span>
                <span>{answerDraft.length} / {currentQuestion.max_length}</span>
              </div>
              <div className="onboarding-actions">
                <button
                  type="button"
                  className="quiet-button"
                  disabled={questionIndex === 0}
                  onClick={previousQuestion}
                >
                  Назад
                </button>
                <button className="primary-button" type="button" onClick={() => void nextQuestion()}>
                  {questionIndex + 1 === activeQuestions.length ? 'Проверить ответы' : 'Сохранить и далее'}
                  <span aria-hidden="true">→</span>
                </button>
              </div>
            </div>
          )}

          {onboardingStage === 'review' && (
            <div className="review-page">
              <div className="eyebrow">ПРОВЕРКА</div>
              <h1>Ответы анкеты</h1>
              <p className="muted">Проверьте ответы. Изменения сохранены в черновике и пока не активируют профиль.</p>
              <div className="review-groups">
                {groupedAnswers.map((group) => (
                  <section className="panel review-group" key={group.title}>
                    <h2>{group.title}</h2>
                    {group.questions.map((question) => (
                      <div className="review-answer" key={question.id}>
                        <div>
                          <span>{question.prompt}</span>
                          <p>{questionnaire.answers[question.id]?.trim() || 'Не заполнено'}</p>
                        </div>
                        <button
                          type="button"
                          className="text-button"
                          onClick={() => editQuestion(questionnaire.questions.indexOf(question))}
                        >
                          Исправить
                        </button>
                      </div>
                    ))}
                  </section>
                ))}
              </div>
              <div className="button-row">
                <button type="button" className="quiet-button" onClick={() => editQuestion(activeQuestions.length - 1)}>
                  Назад к анкете
                </button>
                <button type="button" className="primary-button" onClick={() => void openUploadChoice()}>
                  Продолжить <span aria-hidden="true">→</span>
                </button>
              </div>
            </div>
          )}

          {onboardingStage === 'upload' && (
            <div className="upload-page">
              {!uploadPreview ? (
                <div className="panel upload-card">
                  <div className="eyebrow">ПОСЛЕДНИЙ ШАГ</div>
                  <h1>Добавить переписку?</h1>
                  <p className="muted">
                    Можно загрузить TXT, чтобы дополнить материалы профиля. Авторство цитат не будет автоматически подтверждено.
                  </p>
                  <label className="drop-zone">
                    <span className="upload-icon" aria-hidden="true">↑</span>
                    <strong>{uploadBusy ? 'Проверяем файл…' : 'Выберите TXT-файл'}</strong>
                    <span>Максимум {Math.floor(uploadLimits.max_bytes / (1024 * 1024))} МБ · {uploadLimits.max_characters.toLocaleString('ru-RU')} символов</span>
                    <input
                      type="file"
                      accept=".txt,text/plain"
                      disabled={uploadBusy || profileBusy}
                      onChange={(event) => void previewFile(event.target.files?.[0])}
                    />
                  </label>
                  <div className="button-row">
                    <button className="quiet-button" type="button" onClick={() => setOnboardingStage('review')}>
                      Назад
                    </button>
                    <button
                      className="primary-button"
                      type="button"
                      disabled={profileBusy || uploadBusy}
                      onClick={() => void completeProfile('/onboarding/conversation/skip')}
                    >
                      {profileBusy ? 'Создаем профиль…' : 'Продолжить без файла'}
                      {!profileBusy && <span aria-hidden="true">→</span>}
                    </button>
                  </div>
                </div>
              ) : (
                <div className="panel preview-card">
                  <div className="eyebrow">ПРЕДПРОСМОТР TXT</div>
                  <h1>Подтвердите использование</h1>
                  <p className="muted">{uploadPreview.characters.toLocaleString('ru-RU')} символов. Текст пока не используется для создания профиля.</p>
                  <pre className="file-preview">{uploadPreview.preview}</pre>
                  <div className="button-row">
                    <button className="quiet-button" type="button" onClick={() => void cancelUpload()}>
                      Отменить файл
                    </button>
                    <button
                      className="primary-button"
                      type="button"
                      disabled={profileBusy}
                      onClick={() => void completeProfile('/onboarding/conversation/confirm')}
                    >
                      {profileBusy ? 'Создаем профиль…' : 'Подтвердить и создать'}
                      {!profileBusy && <span aria-hidden="true">→</span>}
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      )}
    </main>
  )
}

function TwinCard({ twin, onOpen }: { twin: Twin; onOpen: () => void }) {
  const active = twin.state !== 'LOCKED' && twin.state !== 'UNKNOWN'
  return (
    <article className="twin-card">
      <div className={`avatar ${twin.kind === 'test' ? 'avatar-test' : ''}`}>{twin.name.slice(0, 1)}</div>
      <div className="twin-card-content">
        <div className="twin-card-meta">
          <span className="eyebrow">{twin.kind === 'test' ? 'ТЕСТОВЫЙ ПРОФИЛЬ' : 'СОЗДАН ВАМИ'}</span>
          <span className={`status-pill ${active ? 'status-active' : 'status-ended'}`}>
            <span className={`status-dot ${twin.state.toLowerCase()}`} />
            {stateLabel(twin.state)}
          </span>
        </div>
        <h3>{twin.name}</h3>
        <p className="muted">
          {twin.kind === 'test' ? 'Демо-профиль' : 'Персональный диалог'}
        </p>
        <button type="button" className="outline-button" onClick={onOpen}>
          Открыть диалог <span aria-hidden="true">→</span>
        </button>
      </div>
    </article>
  )
}

function MessageBubble({ message, twinName }: { message: Message; twinName: string }) {
  const isUser = message.role === 'user'
  return (
    <div className={`message-row ${isUser ? 'user-row' : 'assistant-row'}`}>
      {!isUser && <div className="message-avatar" aria-hidden="true">{twinName.slice(0, 1)}</div>}
      <article className={`message-bubble ${isUser ? 'user-bubble' : 'assistant-bubble'}`}>
        {!isUser && <span className="message-author">{twinName}</span>}
        <p>{message.content}</p>
        <time className="message-time" dateTime={message.created_at ?? undefined}>
          {formatTime(message.created_at)}
        </time>
      </article>
    </div>
  )
}

export default App
