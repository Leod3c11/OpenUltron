/**
 * Separates intent interpretation from action execution on the phone:
 * - Fast offline command/routine/task resolution never waits for LLM generation.
 * - Sensitive or external-app actions (such as preparing a WhatsApp message) are staged
 *   for explicit user confirmation before executing.
 */
import { runCommand, type Command } from './commands';

export type PendingAction = {
  id: string;
  kind: 'whatsapp';
  target: string;
  message: string;
  summary: string;
};

const CLEAN_START = /^[^\p{L}\p{M}\p{N}+]*((hey|ok|okay|oi|ol[áa]|ei)\s+)?(ultron[\s,.!]+)?((please|por favor|can you|could you|voc[êe] pode|pode)\s+)*/iu;

/**
 * Interprets a request to prepare a WhatsApp message without executing it.
 * Always requires explicit user confirmation before opening WhatsApp.
 */
export function parseWhatsAppIntent(raw: string): PendingAction | null {
  const text = raw.trim().replace(CLEAN_START, '').replace(/[.!?]+$/, '').trim();
  if (!/whatsapp/i.test(text)) return null;

  const patterns: RegExp[] = [
    // PT-BR: "preparar/mandar/enviar (uma) mensagem no whatsapp para/pro/pra <target> dizendo/falando/com o texto <msg>"
    /^(?:prepar(?:ar|a|e)|escrev(?:er|a|e)|mand(?:ar|a|e)|envi(?:ar|a|e))\s+(?:uma\s+)?(?:mensagem|msg)\s+(?:no|pelo|via)\s+whatsapp\s+(?:para|pro|pra)\s+(.+?)\s+(?:dizendo|falando(?:\s+que)?|escrevendo|com\s+(?:o\s+texto|a\s+mensagem)|que|:)\s*(.+)$/iu,
    // PT-BR: "mandar um whatsapp para <target> dizendo <msg>"
    /^(?:prepar(?:ar|a|e)|mand(?:ar|a|e)|envi(?:ar|a|e))\s+(?:um\s+)?whatsapp\s+(?:para|pro|pra)\s+(.+?)\s+(?:dizendo|falando(?:\s+que)?|escrevendo|que|:)\s*(.+)$/iu,
    // PT-BR: "preparar mensagem no whatsapp: <msg>" (no recipient yet)
    /^(?:prepar(?:ar|a|e)|escrev(?:er|a|e))\s+(?:uma\s+)?(?:mensagem|msg)\s+(?:no|pelo|para)\s+whatsapp(?:\s+dizendo|\s*:)\s*(.+)$/iu,
    // EN: "prepare/send a whatsapp message to <target> saying <msg>"
    /^(?:prepare|draft|write|send)\s+(?:a\s+)?whatsapp(?:\s+message)?\s+to\s+(.+?)\s+(?:saying|with\s+(?:the\s+)?(?:text|message)|:)\s*(.+)$/iu,
    // EN: "prepare a whatsapp message saying <msg>"
    /^(?:prepare|draft|write)\s+(?:a\s+)?whatsapp(?:\s+message)?\s+(?:saying|:)\s*(.+)$/iu,
  ];

  for (let i = 0; i < patterns.length; i++) {
    const m = text.match(patterns[i]);
    if (!m) continue;
    const hasTarget = m.length >= 3 && i !== 2 && i !== 4;
    const target = hasTarget ? m[1].trim() : '';
    const message = (hasTarget ? m[2] : m[1]).trim().replace(/^["“]|["”]$/g, '');
    if (!message) return null;
    return {
      id: `${Date.now()}`,
      kind: 'whatsapp',
      target,
      message,
      summary: target
        ? `WhatsApp para ${target}: "${message}"`
        : `WhatsApp (rascunho): "${message}"`,
    };
  }
  return null;
}

/** Parses short voice/typed confirmation replies when a PendingAction is waiting. */
export function interpretConfirmationReply(raw: string): 'confirm' | 'cancel' | null {
  const s = raw.trim().toLowerCase().replace(/[.!?,]+$/, '');
  if (/^(sim|s|confirmar|confirmo|pode|pode enviar|pode abrir|enviar|ok|okay|yes|confirm|send|go ahead)$/.test(s)) {
    return 'confirm';
  }
  if (/^(n[ãa]o|n|cancela|cancelar|nao enviar|não enviar|parar|no|cancel|stop)$/.test(s)) {
    return 'cancel';
  }
  return null;
}

/**
 * Extracts an optional structured action proposal from an LLM reply without auto-executing it.
 * Format: [action:whatsapp target="..." message="..."]
 */
export function extractModelActionProposal(reply: string): { cleanReply: string; proposal: PendingAction | null } {
  const tag = reply.match(/\[action:whatsapp\s+target="([^"]*)"\s+message="([^"]+)"\]/i);
  if (!tag) return { cleanReply: reply, proposal: null };
  const target = tag[1].trim();
  const message = tag[2].trim();
  const cleanReply = reply.replace(tag[0], '').trim();
  return {
    cleanReply: cleanReply || (target ? `Preparei esta mensagem para ${target}: "${message}". Deseja abrir no WhatsApp?` : `Preparei esta mensagem: "${message}". Deseja abrir no WhatsApp?`),
    proposal: {
      id: `${Date.now()}`,
      kind: 'whatsapp',
      target,
      message,
      summary: target ? `WhatsApp para ${target}: "${message}"` : `WhatsApp (rascunho): "${message}"`,
    },
  };
}

/** Executes a confirmed PendingAction through Android's CommandPlugin. */
export async function executeConfirmedAction(action: PendingAction): Promise<string> {
  if (action.kind === 'whatsapp') {
    const cmd: Command = { action: 'whatsapp', target: action.target, text: action.message };
    return (await runCommand(cmd)) ?? 'Não foi possível abrir o WhatsApp neste aparelho.';
  }
  return 'Ação não suportada.';
}
