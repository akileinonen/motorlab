// Controls local to the parameter panel. `Num` is the shared NumberInput
// behaviour plus a label, a tooltip and a stable data-testid on the input.
import { useEffect, useRef, useState, type ReactNode } from "react";

export interface NumProps {
  name: string; // field name; the input gets data-testid="param-<name>"
  label: string;
  title: string;
  value: number | null;
  onChange: (v: number) => void;
  unit?: string;
  scale?: number; // stored -> shown
  step?: number;
  min?: number; // in shown units
  max?: number;
  integer?: boolean;
  digits?: number;
  disabled?: boolean;
  placeholder?: string;
  /** Extra validity rule in shown units, e.g. "multiple of 3". */
  check?: (v: number) => boolean;
}

export function NumInput(props: Omit<NumProps, "label" | "unit">) {
  const { value, onChange, scale = 1, step, min, max, integer, digits = 5, check } = props;
  const shown = value === null || value === undefined ? "" : String(Number((value * scale).toPrecision(digits)));
  const [text, setText] = useState(shown);
  const focused = useRef(false);
  useEffect(() => { if (!focused.current) setText(shown); }, [shown]);
  const ok = (t: string) => {
    const v = Number(t.replace(",", "."));
    return t.trim() !== "" && Number.isFinite(v) && (!integer || Number.isInteger(v))
      && (min === undefined || v >= min) && (max === undefined || v <= max) && (!check || check(v));
  };
  return (
    <input
      type="number"
      data-testid={`param-${props.name}`}
      aria-label={props.title ? `${props.name}: ${props.title}` : props.name}
      className={ok(text) || text === "" ? "" : "invalid"}
      value={text}
      step={step ?? "any"}
      min={min}
      max={max}
      disabled={props.disabled}
      placeholder={props.placeholder}
      onFocus={() => { focused.current = true; }}
      onBlur={() => { focused.current = false; setText(shown); }}
      onChange={(e) => {
        const t = e.target.value;
        setText(t);
        if (ok(t)) onChange(Number(t.replace(",", ".")) / scale);
      }}
    />
  );
}

export function Row(props: { label: string; title: string; unit?: string; children: ReactNode }) {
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

export function Num(props: NumProps) {
  return (
    <Row label={props.label} title={props.title} unit={props.unit}>
      <NumInput {...props} />
    </Row>
  );
}

export function Sel<T extends string | number>(props: {
  name: string; label: string; title: string; value: T; unit?: string;
  options: { value: T; label: string; title?: string }[]; onChange: (v: T) => void;
}) {
  const numeric = typeof props.value === "number";
  return (
    <Row label={props.label} title={props.title} unit={props.unit}>
      <select data-testid={`param-${props.name}`} aria-label={props.label} value={String(props.value)}
        onChange={(e) => props.onChange((numeric ? Number(e.target.value) : e.target.value) as T)}>
        {props.options.map((o) => <option key={String(o.value)} value={String(o.value)} title={o.title}>{o.label}</option>)}
      </select>
    </Row>
  );
}

/** Read-only derived value. */
export function Derived(props: { label: string; value: ReactNode; title?: string; status?: "good" | "warning" | "critical" }) {
  const icon = props.status === "critical" ? "✕" : props.status === "warning" ? "!" : props.status === "good" ? "✓" : null;
  return (
    <div className="derived" title={props.title}>
      <span className="k">{props.label}</span>
      <span className={`v ${props.status ?? ""}`}>
        {icon && <span className="st" aria-hidden>{icon}</span>}
        {props.value}
      </span>
    </div>
  );
}

/** Number with an "auto" checkbox for fields where null means "let the model estimate". */
export function AutoNum(props: Omit<NumProps, "value" | "onChange"> & { value: number | null; fallback: number; onChange: (v: number | null) => void }) {
  const auto = props.value === null;
  return (
    <Row label={props.label} title={props.title} unit={props.unit}>
      <label className="auto" title="Auto: let the model estimate this value">
        <input type="checkbox" checked={auto} data-testid={`param-${props.name}-auto`}
          onChange={(e) => props.onChange(e.target.checked ? null : props.fallback)} />auto
      </label>
      <NumInput {...props} value={props.value} disabled={auto} placeholder="auto" onChange={(v) => props.onChange(v)} />
    </Row>
  );
}
