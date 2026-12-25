import type { ReactNode } from "react";

type Block =
  | { kind: "paragraph"; text: string }
  | { kind: "bullets"; items: string[] }
  | { kind: "numbers"; items: string[] }
  | { kind: "display"; lines: string[] };

const BULLET = /^\s*[-•]\s+/;
const NUMBER = /^\s*\d+[.)]\s+/;
const DISPLAY = /^ {4}/;

/** Split lesson prose into paragraphs, lists and indented display lines. */
function parse(text: string): Block[] {
  const blocks: Block[] = [];
  let paragraph: string[] = [];
  const flush = () => {
    if (paragraph.length) blocks.push({ kind: "paragraph", text: paragraph.join(" ") });
    paragraph = [];
  };
  for (const line of text.replace(/\r\n/g, "\n").split("\n")) {
    const last = blocks[blocks.length - 1];
    if (!line.trim()) {
      flush();
    } else if (DISPLAY.test(line) && !BULLET.test(line) && !NUMBER.test(line)) {
      flush();
      if (last?.kind === "display") last.lines.push(line.slice(4));
      else blocks.push({ kind: "display", lines: [line.slice(4)] });
    } else if (BULLET.test(line)) {
      flush();
      if (last?.kind === "bullets") last.items.push(line.replace(BULLET, ""));
      else blocks.push({ kind: "bullets", items: [line.replace(BULLET, "")] });
    } else if (NUMBER.test(line)) {
      flush();
      if (last?.kind === "numbers") last.items.push(line.replace(NUMBER, ""));
      else blocks.push({ kind: "numbers", items: [line.replace(NUMBER, "")] });
    } else {
      paragraph.push(line.trim());
    }
  }
  flush();
  return blocks;
}

/**
 * Plain-text lesson prose rendered safely as React elements: blank lines
 * separate paragraphs, "- " lines form a bulleted list, "1. " lines a
 * numbered one, and lines indented by four spaces a display block for
 * equations or pseudo-code. Nothing is interpreted as HTML.
 */
export default function RichText({ text, className = "" }: { text: string; className?: string }): ReactNode {
  return parse(text).map((block, index) => {
    switch (block.kind) {
      case "bullets":
        return <ul key={index} className={`list-disc pl-5 space-y-1 mb-3 last:mb-0 ${className}`}>{block.items.map((item, i) => <li key={i}>{item}</li>)}</ul>;
      case "numbers":
        return <ol key={index} className={`list-decimal pl-5 space-y-1 mb-3 last:mb-0 ${className}`}>{block.items.map((item, i) => <li key={i}>{item}</li>)}</ol>;
      case "display":
        return <pre key={index} className="bg-paper-sunken border border-rule px-4 py-3 text-small overflow-x-auto mb-3 last:mb-0 whitespace-pre" tabIndex={0}>{block.lines.join("\n")}</pre>;
      default:
        return <p key={index} className={`mb-3 last:mb-0 ${className}`}>{block.text}</p>;
    }
  });
}
