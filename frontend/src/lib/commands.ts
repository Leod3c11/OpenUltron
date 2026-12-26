/**
 * Instant phone commands, understood here without an AI: they work at once, offline and with no key.
 * Each pattern must cover the whole sentence; anything longer goes to the AI or to Pilot.
 * Adapted from Vikas Kashyap's Ultron phone app (mobile/src/phone/commands.ts). CommandPlugin.kt does them.
 */
import { invoke } from '@tauri-apps/api/core';

export type Command = { action: string; text?: string; target?: string; number?: number; hour?: number; minute?: number };

/** "7", "7:30 am", "19:05", "noon": the next time the clock shows that. */
export function nextClock(text: string, now: Date, morning = false): Date | null {
  const t = text.trim().toLowerCase().replace(/\./g, '').replace(/\s*o'?clock/, '').replace(/^(\d{1,2})h(\d{2})?$/, (_, h, m) => `${h}:${m ?? '00'}`);
  let h: number, mi = 0, half = '';
  if (t === 'noon' || t === 'midnight' || t === 'meio-dia' || t === 'meio dia' || t === 'meia-noite' || t === 'meia noite') {
    h = t.includes('noon') || t.includes('dia') ? 12 : 0;
  } else {
    const m = t.match(/^(\d{1,2})(?:[: ](\d{2}))?\s*(am|pm)?$/);
    if (!m) return null;
    h = Number(m[1]);
    mi = Number(m[2] ?? 0);
    half = m[3] ?? '';
    if (h > 23 || mi > 59 || (half && (h < 1 || h > 12))) return null;
    if (half) h = (h % 12) + (half === 'pm' ? 12 : 0);
  }
  const at = new Date(now);
  at.setHours(h, mi, 0, 0);
  // A bare "7" may mean the evening, whichever comes first; "wake me at 7" never does.
  const vague = !half && h >= 1 && h <= 12 && !/noon|meio/i.test(t) && !morning;
  while (at <= now) at.setTime(at.getTime() + (vague ? 12 : 24) * 3600_000);
  return at;
}

const UNIT: Record<string, number> = { s: 1, m: 60, h: 3600 };
const WORDS: Record<string, number> = {
  a: 1, an: 1, one: 1, two: 2, three: 3, five: 5, ten: 10, fifteen: 15, twenty: 20, thirty: 30,
  um: 1, uma: 1, dois: 2, duas: 2, tres: 3, três: 3, cinco: 5, dez: 10, quinze: 15, vinte: 20, trinta: 30,
};
const SPAN = String.raw`(\d{1,4}|an?|one|two|three|five|ten|fifteen|twenty|thirty|uma?|dois|duas|tr[êe]s|cinco|dez|quinze|vinte|trinta)\s*-?\s*(seconds?|secs?|segundos?|minutes?|mins?|minutos?|hours?|hrs?|horas?)`;
const seconds = (n: string, unit: string) => (WORDS[n.toLowerCase()] ?? Number(n)) * UNIT[unit[0].toLowerCase()];
const CLOCK = String.raw`([\d:.h ]+(?:[ap]\.?m\.?)?|noon|midnight|meio[- ]dia|meia[- ]noite)`;
const NAME = String.raw`([\p{L}\p{M}\p{N} .'&+-]{1,40}?)(?: app)?`;
const PIECE = String.raw`(?:(?:the|this|my|a|o) )?(?:song|track|music|video|playback|audio|m[úu]sica|faixa|v[íi]deo)`;

const alarm = (at: Date | null, text = ''): Command | null =>
  at && { action: 'alarm', hour: at.getHours(), minute: at.getMinutes(), text: text.trim() };
// A reminder is an alarm or timer with your words on it: the clock app rings on time, also after a restart.
// ponytail: so it reaches 24 hours ahead; later days need the calendar.
const DAY = 24 * 3600_000;
const remindIn = (what: string, s: number): Command => (s >= 1 && s * 1000 <= DAY ? { action: 'remindin', number: s, text: what.trim() } : { action: 'toofar' });
function remindAt(what: string, clock: string, tomorrow: boolean, now: Date): Command | null {
  // "tomorrow at 9" is its morning; read it from midnight.
  const from = tomorrow ? new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1, 0, 0, -1) : now;
  const at = nextClock(clock, from, tomorrow);
  if (!at) return null;
  return at.getTime() - now.getTime() > DAY ? { action: 'toofar' } : { action: 'remindat', hour: at.getHours(), minute: at.getMinutes(), text: what.trim() };
}
const torch = (how: string): Command => ({ action: 'torch', number: /on|enable|lig|acend|ativ/i.test(how) ? 1 : 0 });
const LIGHT = String.raw`(?:the |my |a |minha )?(?:flash ?light|torch(?: ?light)?|lanterna)`;

/** Android settings pages, by what people call them. CommandPlugin.kt has the same names. */
const PAGES: Record<string, string> = {
  '': 'main', phone: 'main', celular: 'main', wifi: 'wifi', 'wi-fi': 'wifi', bluetooth: 'bluetooth', display: 'display', screen: 'display', tela: 'display', sound: 'sound', som: 'sound',
  volume: 'sound', battery: 'battery', bateria: 'battery', storage: 'storage', armazenamento: 'storage', apps: 'apps', app: 'apps', aplicativos: 'apps', location: 'location',
  localizacao: 'location', 'localização': 'location', notification: 'notifications', notifications: 'notifications', notificacoes: 'notifications', 'notificações': 'notifications',
};

type Rule = [string, (m: RegExpMatchArray, now: Date) => Command | null];
const RULES: Rule[] = [
  [`(?:pause|stop|halt|pausar|para)(?: playing)? ${PIECE}|pause|pausar|stop playing`, () => ({ action: 'pause' })],
  [`(?:resume|continue|unpause|continuar|tocar)(?: playing)? ${PIECE}|play (?:some |the |my )?music|tocar m[úu]sica`, () => ({ action: 'play' })],
  ['(?:(?:play|skip to|go to) )?(?:the )?next (?:song|track|video)|skip (?:this |the )?(?:song|track|video)|pr[óo]xima m[úu]sica|pular m[úu]sica', () => ({ action: 'next' })],
  ['(?:(?:play|go (?:back )?to) )?(?:the )?(?:previous|last) (?:song|track|video)|m[úu]sica anterior|voltar m[úu]sica', () => ({ action: 'previous' })],
  ['(?:turn )?(?:the )?volume (up|down)|turn (up|down) (?:the )?volume|(?:make it |play it )?(louder|quieter)', (m) => ({ action: /up|louder/i.test(m[1] ?? m[2] ?? m[3]) ? 'louder' : 'quieter' })],
  ['(aumentar|subir|diminuir|abaixar|baixar) (?:o )?volume', (m) => ({ action: /aumentar|subir/i.test(m[1]) ? 'louder' : 'quieter' })],
  ['(?:set (?:the |my )?|turn (?:the |my )?|definir |colocar |ajustar )?volume (?:to |at |para |em )?(\\d{1,3})\\s*(?:%|percent|por cento)?', (m) => (Number(m[1]) <= 100 ? { action: 'volume', number: Number(m[1]) } : null)],
  ['(?:mute|silenciar)(?: (?:the |o )?(?:sound|volume|music|phone|som|celular|telefone))?', () => ({ action: 'volume', number: 0 })],
  [`(?:turn|switch) (on|off) ${LIGHT}|(enable|disable) ${LIGHT}|(?:turn |switch )?${LIGHT} (on|off)`, (m) => torch(m[1] ?? m[2] ?? m[3])],
  [`(ligar|acender|ativar|desligar|apagar|desativar) ${LIGHT}|${LIGHT} (ligada|desligada)`, (m) => torch(m[1] ?? m[2])],
  [`(?:set|create|make) (?:an |my )?alarm (?:for |at )?${CLOCK}(?: (?:called|named|for|to) (.{1,60}))?`, (m, now) => alarm(nextClock(m[1], now), m[2])],
  [`(?:definir|criar|colocar|marcar) (?:um )?alarme (?:para |às |as )?${CLOCK}(?: (?:chamado|para) (.{1,60}))?`, (m, now) => alarm(nextClock(m[1], now), m[2])],
  [`wake me(?: up)? at ${CLOCK}|me acorde (?:às |as )?${CLOCK}`, (m, now) => alarm(nextClock(m[1] ?? m[2], now, true), 'Wake up')],
  [
    `(?:(?:set|start|definir|iniciar|colocar|criar) (?:a |an |um )?)?(?:(?:timer|temporizador|cron[ôo]metro) (?:for |of |de |para )?${SPAN}|${SPAN} timer)`,
    (m) => {
      const s = seconds(m[1] ?? m[3], m[2] ?? m[4]);
      return s >= 1 && s <= 86400 ? { action: 'timer', number: s } : null;
    },
  ],
  [`remind me (?:in|after) ${SPAN} (?:to|about|that) (.{2,100})`, (m) => remindIn(m[3], seconds(m[1], m[2]))],
  [`remind me (?:to|about|that) (.{2,100}?) (?:in|after) ${SPAN}`, (m) => remindIn(m[1], seconds(m[2], m[3]))],
  [`me lembre em ${SPAN} (?:de|para) (.{2,100})`, (m) => remindIn(m[3], seconds(m[1], m[2]))],
  [`remind me (tomorrow )?at ${CLOCK}( tomorrow)? (?:to|about|that) (.{2,100})`, (m, now) => remindAt(m[4], m[2], !!(m[1] || m[3]), now)],
  [`remind me (tomorrow )?(?:to|about|that) (.{2,100}?)( tomorrow)? at ${CLOCK}( tomorrow)?`, (m, now) => remindAt(m[2], m[4], !!(m[1] || m[3] || m[5]), now)],
  ["what(?:'?s| is) (?:my |the )?battery(?: level| status| percentage)?|how much battery (?:do i have|is left)(?: left)?|(?:my )?battery (?:level|status|percentage)", () => ({ action: 'battery' })],
  ['(?:qual (?:[ée] )?(?:o n[íi]vel d[ae] |a )?|ver (?:a )?|n[íi]vel d[ae] )?bateria|quanto tem de bateria', () => ({ action: 'battery' })],
  ['(?:open|show|go to) (?:the |my )?(?:([\\p{L}-]+) )?settings', (m) => {
    const page = PAGES[(m[1] ?? '').toLowerCase()];
    return page ? { action: 'settings', text: page } : null;
  }],
  ['(?:abr(?:ir|a|e)|ir para|mostrar) (?:as )?configura[çc][õo]es(?: (?:de |do |da )?([\\p{L}-]+))?', (m) => {
    const page = PAGES[(m[1] ?? '').toLowerCase()];
    return page ? { action: 'settings', text: page } : null;
  }],
  // A number only: names need the contacts permission, which comes later.
  ['(?:call|dial|phone|ligar para) (\\+?[\\d ()-]{3,20})', (m) => ({ action: 'call', text: m[1].replace(/[^\d+]/g, '') })],
  ['play (?!(?:me |a |an |the |some |any |my )*(?:games?|quiz|chess|cards|trivia|music|songs?|videos?|something|anything|along|with|it|that|this|them|one|store)$)(?!.*\\b(?:game|quiz|chess|with me|and then)\\b)(.{2,80})', (m) => {
    const what = m[1].replace(/^(?:me )?(?:(?:a|the|this|some) )?(?:(?:song|track|video)s? (?:called|named|of|by) )?/i, '').trim();
    const on = what.match(/^(.{2,}) (?:on|in|with) (youtube|spotify)$/i);
    return what.split(/\s+/).length > 10 ? null : { action: 'playthis', text: on ? on[1] : what };
  }],
  // Last, and only when the phone really has such an app: "open the door" goes to the AI.
  [`(?:open|launch|start) (?:the |my )?${NAME}`, (m) => ({ action: 'open', text: m[1].trim() })],
  [`abr(?:ir|a|e) (?:o |a |meu |minha )?(?:aplicativo |app )?${NAME}`, (m) => ({ action: 'open', text: m[1].trim() })],
];

// Not \W: that also strips Hindi letters and vowel signs.
const FILLER = /^[^\p{L}\p{M}\p{N}+]*((hey|ok|okay|oi|ol[áa]|ei)\s+)?(ultron[\s,.!]+)?((please|por favor|can you|could you|voc[êe] pode|pode)\s+)*|([\s,]+(please|por favor|ultron|sir|senhor))*[^\p{L}\p{M}\p{N}%]*$/giu;
const ON_PHONE = /\s+(on|in|no|na) (my |the |this |meu |este )?(phone|mobile|celular|telefone)$/i;

/** The command *said* is, or null when it is for the AI. *linked*: the PC does these, unless you say "on my phone". */
export function parseCommand(said: string, linked = false, now = new Date()): Command | null {
  const words = said.trim().replace(FILLER, '');
  if (linked && !ON_PHONE.test(words)) return null;
  const text = words.replace(ON_PHONE, '').trim();
  for (const [pattern, act] of RULES) {
    const m = text.match(new RegExp(`^(?:${pattern})$`, 'iu'));
    const command = m && act(m, now);
    if (command) return command;
  }
  return null;
}

/** Does it. What Ultron says, or null when the phone can't (no such app): then the AI gets the sentence. */
export const runCommand = (c: Command): Promise<string | null> =>
  c.action === 'toofar' ? Promise.resolve('I can set reminders up to 24 hours ahead for now.') :
  invoke<{ said?: string }>('plugin:ultroncommand|run', c).then((r) => r.said || null, () => null);
