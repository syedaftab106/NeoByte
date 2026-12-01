import { createElement, type ReactNode } from "react";

const INLINE_TOKEN = /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(\*\*|__)(.+?)\3|(`)(.+?)\5|(\*|_)(.+?)\7|(<br\s*\/?>)/gi;
const LIST_MARKER = /^ {0,3}([-+*]|\d+[.)])\s+(.+)$/;
const TABLE_SEPARATOR = /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/;

function CodeBlock({ code, language, onCopy }: { code: string; language: string; onCopy?: (text: string) => Promise<boolean> }) {
  async function copyCode() {
    if (!onCopy) return;
    await onCopy(code);
  }

  return (
    <div className="markdown-code-block">
      <div className="markdown-code-header">
        <span>{language || "Code"}</span>
        <button type="button" onClick={() => void copyCode()} aria-label="Copy code">Copy</button>
      </div>
      <pre><code>{code}</code></pre>
    </div>
  );
}

function inline(text: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  let previousEnd = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  INLINE_TOKEN.lastIndex = 0;
  while ((match = INLINE_TOKEN.exec(text)) !== null) {
    if (match.index > previousEnd) {
      nodes.push(text.slice(previousEnd, match.index));
    }

    if (match[1] && match[2]) {
      nodes.push(<a key={`${keyPrefix}-${key++}`} href={match[2]} target="_blank" rel="noreferrer">{match[1]}</a>);
    } else if (match[4]) {
      nodes.push(<strong key={`${keyPrefix}-${key++}`}>{match[4]}</strong>);
    } else if (match[6]) {
      nodes.push(<code key={`${keyPrefix}-${key++}`}>{match[6]}</code>);
    } else if (match[8]) {
      nodes.push(<em key={`${keyPrefix}-${key++}`}>{match[8]}</em>);
    } else if (match[9]) {
      nodes.push(<br key={`${keyPrefix}-${key++}`} />);
    }

    previousEnd = INLINE_TOKEN.lastIndex;
  }

  if (previousEnd < text.length) nodes.push(text.slice(previousEnd));
  return nodes;
}

function tableCells(line: string): string[] {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim());
}

function isBlockStart(lines: string[], index: number): boolean {
  const line = lines[index] ?? "";
  return /^\s*$/.test(line)
    || /^ {0,3}#{1,6}\s+/.test(line)
    || /^ {0,3}```/.test(line)
    || Boolean(LIST_MARKER.exec(line))
    || /^ {0,3}>/.test(line)
    || Boolean(lines[index + 1]?.includes("|") && TABLE_SEPARATOR.test(lines[index + 1]));
}

/** Render the useful Markdown subset produced by the assistant without HTML injection. */
export default function MessageContent({ text, onCopy }: { text: string; onCopy?: (text: string) => Promise<boolean> }) {
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }

    const fence = /^ {0,3}```/.exec(line);
    if (fence) {
      const language = line.slice(fence[0].length).trim().split(/\s+/, 1)[0] ?? "";
      const codeLines: string[] = [];
      index += 1;
      while (index < lines.length && !/^ {0,3}```/.test(lines[index])) {
        codeLines.push(lines[index++]);
      }
      if (index < lines.length) index += 1;
      blocks.push(<CodeBlock key={`block-${blocks.length}`} code={codeLines.join("\n")} language={language} onCopy={onCopy} />);
      continue;
    }

    const heading = /^( {0,3})(#{1,6})\s+(.+?)\s*#*\s*$/.exec(line);
    if (heading) {
      const level = heading[2].length;
      blocks.push(createElement(`h${level}`, { key: `block-${blocks.length}` }, inline(heading[3], `heading-${blocks.length}`)));
      index += 1;
      continue;
    }

    if (index + 1 < lines.length && lines[index + 1].includes("|") && TABLE_SEPARATOR.test(lines[index + 1])) {
      const headers = tableCells(line);
      const separators = tableCells(lines[index + 1]);
      const alignments = headers.map((_, cellIndex) => {
        const separator = separators[cellIndex] ?? "---";
        return separator.startsWith(":") && separator.endsWith(":")
          ? "center" as const
          : separator.endsWith(":") ? "right" as const : "left" as const;
      });
      index += 2;
      const rows: string[][] = [];
      while (index < lines.length && lines[index].includes("|") && lines[index].trim()) {
        rows.push(tableCells(lines[index++]));
      }
      blocks.push(
        <div className="markdown-table-wrap" key={`block-${blocks.length}`} role="region" aria-label="Scrollable response table" tabIndex={0}>
          <table>
            <thead><tr>{headers.map((cell, cellIndex) => (
              <th key={cellIndex} style={{ textAlign: alignments[cellIndex] }}>{inline(cell, `th-${cellIndex}`)}</th>
            ))}</tr></thead>
            <tbody>{rows.map((row, rowIndex) => (
              <tr key={rowIndex}>{headers.map((_, cellIndex) => (
                <td key={cellIndex} data-label={headers[cellIndex]} style={{ textAlign: alignments[cellIndex] }}>{inline(row[cellIndex] ?? "", `td-${rowIndex}-${cellIndex}`)}</td>
              ))}</tr>
            ))}</tbody>
          </table>
        </div>,
      );
      continue;
    }

    const listMatch = LIST_MARKER.exec(line);
    if (listMatch) {
      const ordered = /^\d/.test(listMatch[1]);
      const items: string[] = [];
      while (index < lines.length) {
        const item = LIST_MARKER.exec(lines[index]);
        if (!item || /^\d/.test(item[1]) !== ordered) break;
        items.push(item[2]);
        index += 1;
      }
      const List = ordered ? "ol" : "ul";
      blocks.push(<List key={`block-${blocks.length}`}>{items.map((item, itemIndex) => (
        <li key={itemIndex}>{inline(item, `list-${blocks.length}-${itemIndex}`)}</li>
      ))}</List>);
      continue;
    }

    if (/^ {0,3}>/.test(line)) {
      const quoteLines: string[] = [];
      while (index < lines.length && /^ {0,3}>/.test(lines[index])) {
        quoteLines.push(lines[index++].replace(/^ {0,3}>\s?/, ""));
      }
      blocks.push(<blockquote key={`block-${blocks.length}`}>{quoteLines.map((part, partIndex) => (
        <span key={partIndex}>{partIndex > 0 && <br />}{inline(part, `quote-${partIndex}`)}</span>
      ))}</blockquote>);
      continue;
    }

    const paragraph: string[] = [];
    while (index < lines.length && !isBlockStart(lines, index)) {
      paragraph.push(lines[index++]);
    }
    if (paragraph.length === 0) {
      paragraph.push(lines[index++]);
    }
    blocks.push(<p key={`block-${blocks.length}`}>{paragraph.map((part, partIndex) => (
      <span key={partIndex}>{partIndex > 0 && <br />}{inline(part, `paragraph-${blocks.length}-${partIndex}`)}</span>
    ))}</p>);
  }

  return <>{blocks}</>;
}
