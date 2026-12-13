// Small shared controls. Keep these dumb: value in, onChange out.
import { useEffect, useRef, useState, type ReactNode } from "react";

/** Numeric input that edits in display units. `scale` converts stored -> shown
 *  (e.g. 1000 for meters shown as mm). Commits on every valid keystroke, so
 *  the model follows while typing; invalid text is kept but flagged and never
 *  reaches the model. A decimal comma is read as a decimal point. Arrow keys step. */
export function NumberInput(props: {
  value: number | null;
  onChange: (v: number) => void;
  scale?: number;
  step?: number;
  min?: number;
  max?: number;
  integer?: boolean;
  digits?: number;
  placeholder?: string;
  disabled?: boolean;
  check?: (v: number) => boolean;
  "aria-label"?: string;
  "data-testid"?: string;
  id?: string;
}) {
  const { value, onChange, scale = 1, step, min, max, integer, digits = 5, check } = props;
  const shown = value === null || value === undefined ? "" : String(Number((value * scale).toPrecision(digits)));
  const [text, setText] = useState(shown);
  const focused = useRef(false);
  const parse = (t: string) => (/^\s*[-+]?(\d+([.,]\d*)?|[.,]\d+)(e[-+]?\d+)?\s*$/i.test(t) ? Number(t.trim().replace(",", ".")) : NaN);
  // follow the model, except while the user is typing the very value the model already has ("1." or "1,50")
  useEffect(() => {
    setText((t) => (focused.current && shown !== "" && Math.abs(parse(t) - Number(shown)) <= 1e-9 * Math.abs(Number(shown)) ? t : shown));
  }, [shown]); // eslint-disable-line react-hooks/exhaustive-deps
  const ok = (v: number) => Number.isFinite(v) && (!integer || Number.isInteger(v))
    && (min === undefined || v >= min) && (max === undefined || v <= max) && (!check || check(v));
  const why = () => {
    const v = parse(text);
    if (text.trim() === "") return "";
    if (!Number.isFinite(v)) return "Not a number.";
    if (integer && !Number.isInteger(v)) return "Must be a whole number.";
    if (min !== undefined && v < min) return `Must be at least ${min}.`;
    if (max !== undefined && v > max) return `Must be at most ${max}.`;
    return check && !check(v) ? "This value is not allowed here." : "";
  };
  const problem = why();
  const commit = (t: string) => { setText(t); const v = parse(t); if (ok(v)) onChange(v / scale); };
  return (
    <input
      id={props.id}
      type="text"
      inputMode={integer ? "numeric" : "decimal"}
      autoComplete="off"
      spellCheck={false}
      role="spinbutton"
      aria-valuenow={Number.isFinite(parse(text)) ? parse(text) : undefined}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-invalid={problem ? true : undefined}
      aria-label={props["aria-label"]}
      data-testid={props["data-testid"]}
      className={problem ? "num invalid" : "num"}
      title={problem || undefined}
      value={text}
      disabled={props.disabled}
      placeholder={props.placeholder}
      onFocus={(e) => { focused.current = true; e.currentTarget.select(); }}
      onBlur={() => { focused.current = false; setText(shown); }}
      onChange={(e) => commit(e.target.value)}
      onKeyDown={(e) => {
        if (e.key === "Enter") { e.currentTarget.blur(); return; }
        if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
        e.preventDefault();
        const cur = parse(text);
        const base = Number.isFinite(cur) ? cur : Number(shown) || 0;
        const st = step ?? (integer ? 1 : Math.max(Math.abs(base) / 20, 1e-6));
        let next = base + (e.key === "ArrowUp" ? st : -st) * (e.shiftKey ? 10 : 1);
        if (step || integer) next = Math.round(next / st) * st;
        if (min !== undefined) next = Math.max(min, next);
        if (max !== undefined) next = Math.min(max, next);
        commit(String(Number(next.toPrecision(digits))));
      }}
    />
  );
}

export function Field(props: { label: string; unit?: string; title?: string; children: ReactNode }) {
  return (
    <div className="field" title={props.title}>
      <label>{props.label}</label>
      <div className="control">
        {props.children}
        <span className="unit">{props.unit ?? ""}</span>
      </div>
    </div>
  );
}

export function Segmented<T extends string>(props: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <div className="segmented" role="radiogroup">
      {props.options.map((o) => (
        <button key={o.value} role="radio" aria-checked={o.value === props.value}
          className={o.value === props.value ? "active" : ""} onClick={() => props.onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Section(props: { title: string; defaultOpen?: boolean; children: ReactNode }) {
  return (
    <details className="section" open={props.defaultOpen ?? true}>
      <summary>{props.title}</summary>
      <div className="section-body">{props.children}</div>
    </details>
  );
}

export function Stat(props: { label: string; value: ReactNode; sub?: ReactNode; title?: string }) {
  return (
    <div className="stat" title={props.title}>
      <div className="label">{props.label}</div>
      <div className="value">{props.value}</div>
      {props.sub !== undefined && <div className="sub">{props.sub}</div>}
    </div>
  );
}

export function Notice(props: { level: "error" | "warning" | "info"; children: ReactNode }) {
  const icon = props.level === "error" ? "✕" : props.level === "warning" ? "!" : "i";
  return (
    <div className={`notice ${props.level}`} role={props.level === "error" ? "alert" : "status"}>
      <span className="icon" aria-hidden>{icon}</span>
      <div>{props.children}</div>
    </div>
  );
}

export function Toggle(props: { checked: boolean; onChange: (v: boolean) => void; label: ReactNode }) {
  return (
    <label className="row" style={{ gap: 5, cursor: "pointer" }}>
      <input type="checkbox" checked={props.checked} onChange={(e) => props.onChange(e.target.checked)} />
      {props.label}
    </label>
  );
}
