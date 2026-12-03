// A shell command in coloured parts, made while the site is built. Classes, not inline styles,
// so a strict Content-Security-Policy allows it.
export interface Part { kind: 'program' | 'word' | 'flag' | 'string' | 'comment'; text: string }

export function shellParts(command: string): Part[] {
  const parts: Part[] = [];
  let program = true;
  for (const [text] of command.matchAll(/\s+|#.*$|"[^"]*"|'[^']*'|[^\s"']+/gm)) {
    let kind: Part['kind'] = 'word';
    if (text.startsWith('#')) kind = 'comment';
    else if (/^["']/.test(text)) kind = 'string';
    else if (/^-/.test(text)) kind = 'flag';
    else if (text.trim() && program) {
      kind = 'program';
      program = false;
    }
    parts.push({ kind, text });
  }
  return parts;
}

/** What the copy button copies: the command without its trailing comment. */
export const copyText = (command: string) => command.replace(/\s+#.*$/gm, '');
