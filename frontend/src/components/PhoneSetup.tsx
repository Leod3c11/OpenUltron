import { useCallback, useEffect, useState } from 'react';
import { ArrowLeft, Check, Cpu, FolderOpen, KeyRound, Monitor, Smartphone, Trash2, WifiOff, X } from 'lucide-react';
import {
  activeLocalModel,
  cloudNames,
  copyPcKeys,
  errorText,
  forgetPaidPcKeys,
  FREE,
  keyOwner,
  localModelAccel,
  localModelCancel,
  localModelDelete,
  localModelDownload,
  localModelImport,
  localModelSelect,
  localModelsState,
  openKeyPage,
  pasteKey,
  pcKeys,
  tryKey,
  type GemmaState,
  type LocalModelsSnapshot,
  type LocalModelState,
  type Paid,
  type Provider,
} from '../lib/brain';
import type { PhoneLink } from '../lib/phone';

export type SetupStep = 'start' | 'key' | 'gemma';
const NAMES: Record<Provider, string> = { openrouter: 'OpenRouter', nvidia: 'NVIDIA', google: 'Google', claude: 'Claude', openai: 'OpenAI' };
const BRAINS: (Provider | 'other')[] = ['openrouter', 'nvidia', 'google', 'claude', 'openai', 'other'];
const SIGN_IN: Record<Provider, string> = {
  openrouter: 'It’s free, no card needed.',
  nvidia: 'It’s free; it may ask for your phone number.',
  google: 'It’s free, no card needed, and good with photos. On the free plan Google may use what you send to improve its products. If you turned on billing there, it costs you.',
  claude: 'You pay Anthropic for what you use.',
  openai: 'You pay OpenAI for what you use.',
};
const MAKE: Record<Provider, string> = { openrouter: 'Create Key', nvidia: 'Generate API Key', google: 'Create API key', claude: 'Create Key', openai: 'Create new secret key' };
const CONTEXT_CHOICES = [2048, 3072, 4096, 6144, 8192] as const;

const fmtGb = (bytes: number) => `${(bytes / 1_000_000_000).toFixed(bytes >= 10_000_000_000 ? 1 : 2).replace(/\.?0+$/, '')} GB`;

const FALLBACK_GEMMA: LocalModelState = {
  id: 'gemma-4-e2b',
  name: 'Gemma 4 E2B',
  family: 'Gemma 4',
  quantization: 'LiteRT-LM',
  backend: 'litertlm',
  repo: 'litert-community/gemma-4-E2B-it-litert-lm',
  filename: 'gemma-4-E2B-it.litertlm',
  sizeBytes: 2_481_831_936,
  downloadedBytes: 0,
  progress: 0,
  state: 'none',
  license: 'Apache-2.0',
  experimental: false,
  isDefault: false,
  supportsVision: true,
  warning: '',
  recommendedMinRamGb: 6,
  estimatedRamMb: 3000,
  memoryRisk: 'ok',
  imported: false,
  error: '',
};

/** Polls local model state once a second while visible. */
export function useLocalModels(): [LocalModelsSnapshot | null, () => void] {
  const [snap, setSnap] = useState<LocalModelsSnapshot | null>(null);
  const refresh = useCallback(() => {
    void localModelsState().then(setSnap);
  }, []);
  useEffect(() => {
    refresh();
    const id = setInterval(refresh, 1000);
    return () => clearInterval(id);
  }, [refresh]);
  return [snap, refresh];
}

/** Backwards-compatible hook projecting the active/Gemma state for status summaries. */
export function useGemma(): GemmaState | null {
  const [snap] = useLocalModels();
  if (!snap) return null;
  const active = activeLocalModel(snap);
  const gemma = snap.models.find((m) => m.id === 'gemma-4-e2b');
  const shown = active ?? gemma;
  return {
    state: shown?.state ?? 'none',
    done: shown?.progress ?? 0,
    lowMemory: snap.lowMemory,
  };
}

/** First run on the phone: choose offline local models, PC link, or optional online AI keys. */
export function PhoneSetup(p: { link: PhoneLink; step: SetupStep; onStep: (s: SetupStep) => void; onSave: (l: PhoneLink) => void; onScan: () => void; onClose: () => void }) {
  const { link, step, onStep: setStep } = p;
  const [localSnap, refreshLocal] = useLocalModels();
  const active = activeLocalModel(localSnap);
  const clouds = cloudNames(link);
  const ready = clouds.length > 0 || !!active;
  return (
    <div className="pu" role="dialog" aria-modal="true" aria-label="Set up Ultron">
      <header>
        {step === 'start' ? <span /> : <button className="ph-ico" onClick={() => setStep('start')} aria-label="Back"><ArrowLeft size={24} /></button>}
        <button className="ph-ico" onClick={p.onClose} aria-label="Close setup"><X size={24} /></button>
      </header>
      {step === 'start' && (
        <>
          <h2>How should I think?</h2>
          <p>Run 100% offline with local Qwen3 or Gemma models, link your PC, or add optional online keys.</p>
          <button className="pu-way" onClick={() => setStep('gemma')}>
            {active ? <Check size={26} aria-hidden /> : <Smartphone size={26} aria-hidden />}
            <span>
              <b>Offline local AI</b>
              <small>{active ? `Ready: ${active.name} (${localSnap?.contextTokens ?? 2048} ctx)` : 'Qwen3 8B (default), Qwen3 4B, Qwen3 14B, Gemma 3/4, or import GGUF.'}</small>
            </span>
          </button>
          <button className="pu-way" onClick={() => setStep('key')}>
            {clouds.length ? <Check size={26} aria-hidden /> : <KeyRound size={26} aria-hidden />}
            <span><b>Online AI key (optional)</b><small>{clouds.length ? `Ready: ${clouds.join(', ')}` : 'Free from OpenRouter, NVIDIA or Google. Or your own Claude or OpenAI.'}</small></span>
          </button>
          <button className="pu-way" onClick={p.onScan}>
            <Monitor size={26} aria-hidden />
            <span><b>Link my PC</b><small>Already use Ultron there? Scan its code. Your AI keys and OmniRoute come along.</small></span>
          </button>
          <button className={ready ? 'jv-reset jv-go' : 'jv-reset'} onClick={p.onClose}>{ready ? 'Done' : 'Later'}</button>
        </>
      )}
      {step === 'key' && (
        <>
          <h2>Online AI keys (optional)</h2>
          <KeyStep link={link} onSave={p.onSave} />
        </>
      )}
      {step === 'gemma' && (
        <>
          <h2>Local models (Offline)</h2>
          <GemmaStep link={link} local={localSnap} onRefresh={refreshLocal} onSave={p.onSave} onDone={() => setStep('start')} />
        </>
      )}
      <style>{SETUP_CSS}</style>
    </div>
  );
}

/** Every AI service in its own section: its key, and a switch once it has one. A paid one asks before it goes on. */
export function KeyStep({ link, onSave }: { link: PhoneLink; onSave: (l: PhoneLink) => void }) {
  const [open, setOpen] = useState<Provider | null>(null);
  const [asking, setAsking] = useState<Paid | null>(null);
  const [key, setKey] = useState('');
  const [note, setNote] = useState('');
  const [busy, setBusy] = useState(false);
  const [paidBusy, setPaidBusy] = useState(false);
  const [paidNote, setPaidNote] = useState('');
  const pc = pcKeys();
  const show = (p: Provider | null) => (setOpen(p), setKey(''), setNote(''));

  const add = async (raw: string) => {
    const k = raw.trim();
    const owner = keyOwner(k);
    setKey(k);
    if (!owner) return setNote('That isn’t an AI key. Keys start like this: OpenRouter sk-or-, NVIDIA nvapi-, Google AQ. or AIza, Claude sk-ant-api, OpenAI sk-proj-.');
    setBusy(true);
    setNote('Checking…');
    const problem = await tryKey(link, owner, k);
    setBusy(false);
    if (problem) return setNote(problem);
    onSave({ ...link, [owner]: k });
    show(null);
    if (!FREE.includes(owner)) setAsking(owner as Paid);
  };
  const flip = (b: Provider | 'other', on: boolean) => {
    if (FREE.includes(b as Provider)) onSave({ ...link, off: on ? link.off.filter((x) => x !== b) : [...link.off, b as Provider] });
    else if (on) {
      setPaidNote('');
      setAsking(b as Paid);
    } else {
      forgetPaidPcKeys();
      onSave({ ...link, paid: '' });
    }
  };
  const enablePaid = async (b: Paid) => {
    setPaidNote('');
    const cur = pcKeys();
    const hasOwn = b === 'other' ? !!link.cloudKey : !!link[b];
    const hasCopied = b === 'other' ? !!cur.other : !!cur[b];
    if (!hasOwn && !hasCopied) {
      if (!link.address || !link.key) {
        return setPaidNote('Link your PC first to copy its key, or add one below.');
      }
      setPaidBusy(true);
      const ok = await copyPcKeys(link.address, link.key, true);
      setPaidBusy(false);
      const latest = pcKeys();
      const copied = ok && (b === 'other' ? !!latest.other : !!latest[b]);
      if (!copied) {
        return setPaidNote(`Connect to your PC first to copy its ${b === 'other' ? 'AI' : NAMES[b]} key, or add one below.`);
      }
    }
    onSave({ ...link, paid: b });
    setAsking(null);
  };

  return (
    <>
      <p>Optional online services. They are disabled whenever Offline mode is switched on. Free ones take turns when busy; paid ones ask before turning on.</p>
      {BRAINS.map((b) => {
        const free = FREE.includes(b as Provider);
        const pcHasAvail = !free && !!pc.paid_available?.includes(b as Paid);
        const mine = b === 'other' ? link.cloudKey : link[b];
        const hasCopied = !!(mine || pc[b]);
        const has = hasCopied || pcHasAvail;
        if (b === 'other' && !has) return null; // added in Settings, AI and keys, "Another AI"
        const name = b === 'other' ? 'Another AI' : NAMES[b];
        const on = hasCopied && (free ? !link.off.includes(b as Provider) : link.paid === b);
        const keySource = mine ? 'Key added' : pc[b] ? 'Key from your PC' : 'Key on your PC';
        return (
          <section key={b} className="pu-ai" aria-label={name}>
            <div>
              <button onClick={() => b !== 'other' && show(open === b ? null : b)} aria-expanded={open === b}>
                <b>{name}</b>
                <small>{free ? 'Free' : 'Paid'} · {!has ? 'Add a key' : `${keySource}, ${on ? 'on' : 'off'}`}</small>
              </button>
              {has && <input type="checkbox" role="switch" checked={on} onChange={(e) => flip(b, e.target.checked)} aria-label={`Use ${name}`} />}
            </div>
            {asking === b && (
              <div className="pu-cost" role="alertdialog" aria-label={`Use ${name}?`}>
                <p><b>This will cost you money.</b> {name} is a paid API: every answer is charged to your account there. Make sure you have enough credits.</p>
                <button className="jv-reset jv-go" disabled={paidBusy} onClick={() => void enablePaid(b as Paid)}>
                  {paidBusy ? 'Copying key from PC…' : `Yes, use ${name}`}
                </button>
                <button className="jv-reset" disabled={paidBusy} onClick={() => (setAsking(null), setPaidNote(''))}>Keep it off</button>
                {paidNote && <p role="status">{paidNote}</p>}
              </div>
            )}
            {open === b && (
              <>
                <ol>
                  <li>
                    Open {name} and sign in. {SIGN_IN[b]}
                    <button className="jv-reset jv-go" onClick={() => void openKeyPage(b).catch((e) => setNote(errorText(e)))}>Open {name}</button>
                  </li>
                  <li>Tap <b>{MAKE[b]}</b>, give it any name, then copy the key.</li>
                  <li>
                    Come back here and paste it.
                    <button className="jv-reset jv-go" disabled={busy} onClick={() => void pasteKey().then(add).catch((e) => setNote(errorText(e)))}>Paste my key</button>
                  </li>
                </ol>
                <form onSubmit={(e) => (e.preventDefault(), void add(key))}>
                  <input type="password" value={key} onChange={(e) => setKey(e.target.value)} placeholder="Or type it here" aria-label="AI key" autoComplete="off" />
                  {key && <button className="jv-reset" disabled={busy}>Add</button>}
                </form>
                <p role="status">{note || 'The key stays on this phone and goes only to that service.'}</p>
                {mine && <button className="jv-reset" onClick={() => (onSave({ ...link, [b]: '', paid: link.paid === b ? '' : link.paid }), show(null))}>Remove this key</button>}
              </>
            )}
          </section>
        );
      })}
    </>
  );
}

/** Local models manager: Qwen3 4B/8B/14B, Gemma 3 12B, Gemma 4 E2B, SAF GGUF import, context window, unload-on-switch, and delete confirmation. */
export function GemmaStep({
  link,
  gemma,
  local,
  onRefresh,
  onSave,
  onDone,
}: {
  link: PhoneLink;
  gemma?: GemmaState | null;
  local?: LocalModelsSnapshot | null;
  onRefresh?: () => void;
  onSave: (l: PhoneLink) => void;
  onDone?: () => void;
}) {
  const [note, setNote] = useState('');
  const [importing, setImporting] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [allowMetered, setAllowMetered] = useState(false);

  const models: LocalModelState[] = local?.models?.length
    ? local.models
    : [
        {
          ...FALLBACK_GEMMA,
          state: gemma?.state ?? 'none',
          progress: gemma?.done ?? 0,
        },
      ];
  const activeId = local?.activeModelId || 'qwen3-8b';
  const contextTokens = local?.contextTokens || 2048;
  const accelMode = local?.hardware?.accelMode || 'auto';
  const cpuThreads = local?.hardware?.cpuThreads ?? 0;
  const anyReady = models.some((m) => m.state === 'ready');

  const download = (id: string) => {
    setNote('');
    void localModelDownload(id, allowMetered).then(
      () => onRefresh?.(),
      (e) => setNote(errorText(e)),
    );
  };

  const cancel = (id: string) => {
    setNote('');
    void localModelCancel(id).then(
      () => onRefresh?.(),
      (e) => setNote(errorText(e)),
    );
  };

  const select = (id: string, ctx: number) => {
    setNote('');
    void localModelSelect(id, ctx).then(
      (res) => {
        if (res?.warning) setNote(res.warning);
        onRefresh?.();
      },
      (e) => setNote(errorText(e)),
    );
  };

  const setAccel = (nextMode: 'auto' | 'gpu' | 'cpu', nextThreads: number) => {
    setNote('');
    void localModelAccel(nextMode, nextThreads).then(
      () => onRefresh?.(),
      (e) => setNote(errorText(e)),
    );
  };

  const remove = (id: string) => {
    setNote('');
    setConfirmDelete(null);
    void localModelDelete(id).then(
      () => onRefresh?.(),
      (e) => setNote(errorText(e)),
    );
  };

  const pickGguf = () => {
    setNote('');
    setImporting(true);
    void localModelImport().then(
      (res) => {
        setImporting(false);
        setNote(`Imported ${res.name} (${fmtGb(res.sizeBytes)}). Selecting it…`);
        select(res.id, contextTokens);
      },
      (e) => {
        setImporting(false);
        const msg = errorText(e);
        if (msg !== 'cancelled') setNote(msg);
      },
    );
  };

  return (
    <>
      <p>Models run directly on your phone (offline). Switching models, acceleration, or context automatically unloads the previous model from RAM.</p>

      {local && local.totalRamBytes > 0 && (
        <div className="pu-hw" role="region" aria-label="Device memory and inference backend">
          <span>
            <Cpu size={16} aria-hidden /> <b>{local.hardware.activeBackend || local.hardware.llamaBackend}</b> · {fmtGb(local.availRamBytes)} free of {fmtGb(local.totalRamBytes)} RAM · {fmtGb(local.freeStorageBytes)} free storage
          </span>
          <small>{local.hardware.gpuNote}</small>
        </div>
      )}

      <label className="pu-check">
        <input
          type="checkbox"
          checked={link.offlineOnly}
          onChange={(e) => onSave({ ...link, offlineOnly: e.target.checked })}
        />
        <span>
          <b><WifiOff size={15} aria-hidden style={{ display: 'inline', verticalAlign: '-2px', marginRight: 6 }} />Offline mode</b>
          <small>Keep chats, voice, and commands strictly on this phone. Blocks cloud APIs and live web lookups.</small>
        </span>
      </label>

      {!link.offlineOnly && (
        <label className="pu-check">
          <input type="checkbox" checked={link.gemmaFirst} onChange={(e) => onSave({ ...link, gemmaFirst: e.target.checked })} />
          <span><b>Always use local model first</b><small>Off: cloud keys answer first, local model steps in offline or as fallback.</small></span>
        </label>
      )}

      <div className="pu-ctx" role="group" aria-label="Hardware acceleration">
        <div>
          <b>Acceleration (CPU / GPU)</b>
          <small>GPU uses Vulkan (GGUF) or ML Drift (LiteRT-LM); Auto falls back to CPU safely.</small>
        </div>
        <div className="pu-ctx-pills">
          {([
            ['auto', 'Auto (GPU+CPU)'],
            ['gpu', 'GPU'],
            ['cpu', 'CPU'],
          ] as const).map(([mode, label]) => (
            <button
              key={mode}
              type="button"
              className={accelMode === mode ? 'on' : ''}
              aria-pressed={accelMode === mode}
              onClick={() => setAccel(mode, cpuThreads)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="pu-ctx" role="group" aria-label="CPU threads">
        <div>
          <b>CPU threads</b>
          <small>Auto selects optimal performance cores for arm64-v8a.</small>
        </div>
        <div className="pu-ctx-pills">
          {[0, 2, 4, 6, 8].map((t) => (
            <button
              key={t}
              type="button"
              className={cpuThreads === t ? 'on' : ''}
              aria-pressed={cpuThreads === t}
              onClick={() => setAccel(accelMode, t)}
            >
              {t === 0 ? 'Auto' : String(t)}
            </button>
          ))}
        </div>
      </div>

      <div className="pu-ctx" role="group" aria-label="Context window (tokens)">
        <div>
          <b>Context window</b>
          <small>Starts at 2,048 tokens. Larger contexts use more RAM.</small>
        </div>
        <div className="pu-ctx-pills">
          {CONTEXT_CHOICES.map((c) => (
            <button
              key={c}
              type="button"
              className={contextTokens === c ? 'on' : ''}
              aria-pressed={contextTokens === c}
              onClick={() => select(activeId, c)}
            >
              {c.toLocaleString()}
            </button>
          ))}
        </div>
      </div>

      <div className="pu-actions">
        <button type="button" className="jv-reset jv-go" disabled={importing} onClick={pickGguf}>
          <FolderOpen size={18} aria-hidden style={{ display: 'inline', verticalAlign: '-3px', marginRight: 8 }} />
          {importing ? 'Importing GGUF…' : 'Import .gguf file from phone'}
        </button>
        <label className="pu-inline-check">
          <input type="checkbox" checked={allowMetered} onChange={(e) => setAllowMetered(e.target.checked)} />
          <span>Allow mobile data for downloads (default: Wi‑Fi only)</span>
        </label>
      </div>

      {note && <p className="pu-warn" role="alert">{note}</p>}

      <div className="pu-models">
        {models.map((m) => {
          const isActive = activeId === m.id && m.state === 'ready';
          const pct = Math.min(100, Math.round((m.progress ?? 0) * 100));
          const sizeLabel = m.id === 'gemma-4-e2b' ? '2.5 GB' : fmtGb(m.sizeBytes);
          return (
            <section key={m.id} className={`pu-model ${isActive ? 'active' : ''}`} aria-label={m.name}>
              <div className="pu-model-head">
                <div>
                  <b>{m.name}</b>
                  <div className="pu-badges">
                    <span className="pu-badge">{m.quantization}</span>
                    {m.backend === 'litertlm' && <span className="pu-badge acc">CPU+GPU</span>}
                    {m.isDefault && <span className="pu-badge acc">Default</span>}
                    {m.experimental && <span className="pu-badge warn">Experimental</span>}
                    {m.supportsVision ? <span className="pu-badge acc">Vision</span> : <span className="pu-badge">Text only</span>}
                    {m.imported && <span className="pu-badge">Imported</span>}
                  </div>
                </div>
                <span className="pu-size">{sizeLabel}</span>
              </div>

              <small className="pu-meta">
                {m.repo} · {m.license} · ~{(m.estimatedRamMb / 1000).toFixed(1)} GB RAM
              </small>

              {m.warning && <p className="pu-warn">{m.warning}</p>}
              {m.memoryRisk === 'tight' && !m.warning && (
                <p className="pu-warn">Heavy model for current free RAM; still unlocked to run (close background apps if slow).</p>
              )}
              {m.error && <p className="pu-warn" role="status">{m.error}</p>}

              {(m.state === 'none' || m.state === 'failed') && (
                <button type="button" className="jv-reset jv-go" onClick={() => download(m.id)}>
                  {m.id === 'gemma-4-e2b' ? `Download (2.5 GB, ${allowMetered ? 'any network' : 'on Wi‑Fi'})` : `Download (${sizeLabel}, ${allowMetered ? 'any network' : 'Wi‑Fi'})`}
                </button>
              )}

              {(m.state === 'loading' || m.state === 'waiting' || m.state === 'checking') && (
                <div className="pu-dl">
                  <progress max={100} value={m.state === 'checking' ? 100 : pct} aria-label={`${m.name} download`} />
                  <p role="status">
                    {m.state === 'checking'
                      ? 'Verifying SHA-256 checksum…'
                      : m.state === 'waiting'
                        ? `Waiting for Wi‑Fi (${pct}%)`
                        : `${pct}% (${fmtGb(m.downloadedBytes)} / ${sizeLabel})`}
                  </p>
                  {m.state !== 'checking' && (
                    <button type="button" className="jv-reset" onClick={() => cancel(m.id)}>Cancel</button>
                  )}
                </div>
              )}

              {m.state === 'ready' && (
                <div className="pu-model-btns">
                  <button
                    type="button"
                    className={`jv-reset ${isActive ? 'jv-go' : ''}`}
                    disabled={isActive}
                    onClick={() => select(m.id, contextTokens)}
                  >
                    {isActive ? 'Active model' : 'Use this model'}
                  </button>
                  {confirmDelete === m.id ? (
                    <div className="pu-confirm" role="alertdialog" aria-label={`Delete ${m.name}?`}>
                      <span>Delete {m.name} ({sizeLabel})?</span>
                      <div>
                        <button type="button" className="jv-reset jv-danger" onClick={() => remove(m.id)}>Confirm delete</button>
                        <button type="button" className="jv-reset" onClick={() => setConfirmDelete(null)}>Cancel</button>
                      </div>
                    </div>
                  ) : (
                    <button type="button" className="jv-reset" onClick={() => setConfirmDelete(m.id)} aria-label={`Delete ${m.name}`}>
                      <Trash2 size={16} aria-hidden style={{ display: 'inline', verticalAlign: '-2px', marginRight: 6 }} /> Delete
                    </button>
                  )}
                </div>
              )}
            </section>
          );
        })}
      </div>

      {anyReady && onDone && <button type="button" className="jv-reset jv-go" onClick={onDone}>Done</button>}
    </>
  );
}

export const SETUP_CSS = `
.pu{position:absolute;inset:0;z-index:11;display:flex;flex-direction:column;gap:16px;overflow-y:auto;padding:max(env(safe-area-inset-top),36px) 20px max(env(safe-area-inset-bottom),28px);background:#0d0404;color:var(--text);font:400 16px/1.45 "Geist Variable",sans-serif}
.pu>header{display:flex;justify-content:space-between;flex:none}
.pu h2{margin:0 0 -4px;font-size:32px;font-weight:300;line-height:1.15;letter-spacing:-.02em}
.pu p{margin:0;color:var(--muted)}.pu p:empty{display:none}.pu .pu-warn{color:#ffb4a0;font-size:14px}
.pu-way{display:flex;align-items:center;gap:18px;flex:none;min-height:96px;padding:18px 20px;border:1px solid var(--edge);border-radius:28px;background:#1d0b0b;color:var(--text);text-align:left;font:inherit}
.pu-way:active{background:#2c1010}.pu-way svg{flex:none;color:var(--acc)}
.pu b{font-weight:500}.pu-way b{font-size:18px}.pu small{display:block;margin-top:2px;font-size:14px;line-height:1.4;color:var(--muted)}
.pu .jv-reset{flex:none;width:100%;min-height:48px;padding:0 16px;border:1px solid var(--edge);border-radius:24px;background:none;color:var(--text);font:500 15px "Geist Variable",sans-serif}
.pu .jv-go{border-color:var(--acc);background:color-mix(in srgb,var(--acc) 22%,transparent)}.pu .jv-reset:disabled{opacity:.65}
.pu .jv-danger{border-color:#ff5b5b;background:rgba(255,60,60,.18);color:#ffd4d4}
.pu-ai,.pu-model,.pu-hw,.pu-ctx{flex:none;display:flex;flex-direction:column;gap:12px;padding:14px 18px;border:1px solid var(--edge);border-radius:24px;background:#1d0b0b}
.pu-model.active{border-color:var(--acc);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--acc) 45%,transparent)}
.pu-hw span{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:14px}
.pu-ctx-pills{display:flex;flex-wrap:wrap;gap:8px}
.pu-ctx-pills button{min-height:40px;padding:0 14px;border:1px solid var(--edge);border-radius:20px;background:rgba(255,255,255,.04);color:var(--text);font:500 14px "Geist Variable",sans-serif}
.pu-ctx-pills button.on{border-color:var(--acc);background:color-mix(in srgb,var(--acc) 24%,transparent)}
.pu-actions{display:flex;flex-direction:column;gap:10px}
.pu-inline-check{display:flex;align-items:center;gap:10px;font-size:14px;color:var(--muted)}
.pu-inline-check input{width:18px;height:18px;accent-color:var(--acc)}
.pu-models{display:flex;flex-direction:column;gap:12px}
.pu-model-head{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}
.pu-model-head b{font-size:17px}
.pu-size{flex:none;font-size:14px;color:var(--muted)}
.pu-badges{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.pu-badge{padding:2px 8px;border-radius:10px;background:rgba(255,255,255,.08);font-size:12px;color:var(--muted)}
.pu-badge.acc{background:color-mix(in srgb,var(--acc) 20%,transparent);color:var(--text)}
.pu-badge.warn{background:rgba(255,154,90,.18);color:#ffc299}
.pu-meta{font-size:13px;word-break:break-word}
.pu-dl{display:flex;flex-direction:column;gap:8px}
.pu-model-btns{display:flex;flex-direction:column;gap:8px}
.pu-confirm{display:flex;flex-direction:column;gap:8px;padding:12px;border-radius:16px;background:rgba(255,60,60,.08);border:1px solid rgba(255,90,90,.35)}
.pu-confirm div{display:flex;gap:8px}
.pu-confirm button{flex:1}
.pu-ai>div:first-child{display:flex;align-items:center;gap:16px}.pu-ai>div:first-child>button{flex:1;min-height:48px;padding:0;border:0;background:none;color:var(--text);text-align:left;font:inherit}
.pu-cost{display:flex;flex-direction:column;gap:12px}.pu-cost p{color:#ffb4a0}
.pu ol{margin:0;padding:0;list-style:none;counter-reset:s;display:flex;flex-direction:column;gap:18px}
.pu li{position:relative;padding-left:42px;counter-increment:s}
.pu li::before{content:counter(s);position:absolute;left:0;top:-3px;width:28px;height:28px;border-radius:50%;background:rgba(255,255,255,.1);text-align:center;font-size:15px;line-height:28px}
.pu li .jv-reset{margin-top:12px}
.pu form{display:flex;gap:10px}.pu form .jv-reset{width:auto;padding:0 22px}
.pu input[type=password]{flex:1;min-width:0;height:52px;padding:0 18px;border:1px solid var(--edge);border-radius:26px;background:#1d0b0b;color:var(--text);font:inherit}
.pu progress{width:100%;height:8px;accent-color:var(--acc)}
.pu-check{display:flex;gap:16px;align-items:center;min-height:56px}.pu-check input{flex:none;width:24px;height:24px;accent-color:var(--acc)}
`;
