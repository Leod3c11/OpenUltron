import { describe, expect, it, vi } from 'vitest';

const native = vi.hoisted(() => ({ calls: [] as [string, Record<string, unknown>][] }));
vi.mock('@tauri-apps/api/core', () => ({
  invoke: async (cmd: string, args: Record<string, unknown>) => {
    native.calls.push([cmd, args]);
    return { said: 'Abri o WhatsApp com a mensagem preparada. Confira antes de enviar.' };
  },
}));

import { executeConfirmedAction, extractModelActionProposal, interpretConfirmationReply, parseWhatsAppIntent } from './assistant';

describe('WhatsApp interpretation vs execution separation', () => {
  it('parses PT-BR and EN WhatsApp draft intents without executing them', () => {
    native.calls = [];
    const pt = parseWhatsAppIntent('Ultron, preparar mensagem no WhatsApp para Maria dizendo Chego em 10 minutos');
    expect(pt).toMatchObject({
      kind: 'whatsapp',
      target: 'Maria',
      message: 'Chego em 10 minutos',
    });

    const en = parseWhatsAppIntent('Prepare a WhatsApp message to +5511999999999 saying Hello from Ultron');
    expect(en).toMatchObject({
      kind: 'whatsapp',
      target: '+5511999999999',
      message: 'Hello from Ultron',
    });

    const draftOnly = parseWhatsAppIntent('Escrever mensagem no WhatsApp dizendo Boa noite!');
    expect(draftOnly).toMatchObject({
      kind: 'whatsapp',
      target: '',
      message: 'Boa noite',
    });

    expect(native.calls).toEqual([]);
  });

  it('recognizes confirmation and cancellation replies in PT-BR and EN', () => {
    expect(interpretConfirmationReply('sim')).toBe('confirm');
    expect(interpretConfirmationReply('Pode enviar!')).toBe('confirm');
    expect(interpretConfirmationReply('yes')).toBe('confirm');
    expect(interpretConfirmationReply('não')).toBe('cancel');
    expect(interpretConfirmationReply('Cancelar')).toBe('cancel');
    expect(interpretConfirmationReply('talvez depois')).toBeNull();
  });

  it('extracts structured model action proposal without auto-executing', () => {
    const { cleanReply, proposal } = extractModelActionProposal(
      'Claro, preparei o rascunho. [action:whatsapp target="João" message="Bom dia!"]',
    );
    expect(cleanReply).toBe('Claro, preparei o rascunho.');
    expect(proposal).toMatchObject({
      kind: 'whatsapp',
      target: 'João',
      message: 'Bom dia!',
    });
  });

  it('executes WhatsApp draft only after explicit confirmation', async () => {
    native.calls = [];
    const action = parseWhatsAppIntent('Mandar mensagem no WhatsApp para Ana dizendo Tudo bem?')!;
    expect(native.calls).toHaveLength(0);

    const out = await executeConfirmedAction(action);
    expect(out).toMatch(/WhatsApp/);
    expect(native.calls).toEqual([
      [
        'plugin:ultroncommand|run',
        { action: 'whatsapp', target: 'Ana', text: 'Tudo bem' },
      ],
    ]);
  });
});
