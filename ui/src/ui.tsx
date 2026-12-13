// Small shared controls. Keep these dumb: value in, onChange out.
import { useEffect, useRef, useState, type ReactNode } from "react";

/** Numeric input that edits in display units. `scale` converts stored -> shown
 *  (e.g. 1000 for metres shown as mm). Commits on every valid keystroke, so
 *  the model follows while typing; invalid text is kept but flagged. */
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
  "aria-label"?: string;
  id?: string;
}) {
  const { value, onChange, scale = 1, step, min, max, integer, digits = 5 } = props;
  const shown = value === null || value === undefined ? "" : String(Number((value * scale).toPrecision(digits)));
  const [text, setText] = useState(shown);
  const focused = useRef(false);
  useEffect(() => { if (!focused.current) setText(shown); }, [shown]);
  const parsed = Number(text.replace(",", "."));
  const valid = text.trim() !== "" && Number.isFinite(parsed) && (!integer || Number.isInteger(parsed))
    && (min === undefined || parsed >= min) && (max === undefined || parsed <= max);
  return (
    <input
      id={props.id}
      type="number"
      aria-label={props["aria-label"]}
      className={valid || text === "" ? "" : "invalid"}
      value={text}
      step={step ?? "any"}
      min={min}
      max={max}
      placeholder={props.placeholder}
      onFocus={() => { focused.current = true; }}
      onBlur={() => { focused.current = false; setText(shown); }}
      onChange={(e) => {
        const t = e.target.value;
        setText(t);
        const v = Number(t.replace(",", "."));
        const ok = t.trim() !== "" && Number.isFinite(v) && (!integer || Number.isInteger(v))
          && (min === undefined || v >= min) && (max === undefined || v <= max);
        if (ok) onChange(v / scale);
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
