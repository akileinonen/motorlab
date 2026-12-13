// Controls local to the parameter panel. `Num` is the shared NumberInput
// behaviour plus a label, a tooltip and a stable data-testid on the input.
import type { ReactNode } from "react";
import { NumberInput } from "../ui";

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
  return (
    <NumberInput id={`p-${props.name}`} data-testid={`param-${props.name}`} value={props.value} onChange={props.onChange}
      scale={props.scale} step={props.step} min={props.min} max={props.max ?? (props.integer ? 5000 : 1e5)} integer={props.integer} digits={props.digits}
      disabled={props.disabled} placeholder={props.placeholder} check={props.check} />
  );
}

export function Row(props: { label: string; title: string; unit?: string; htmlFor?: string; children: ReactNode }) {
  return (
    <div className="field" title={props.title}>
      <label htmlFor={props.htmlFor}>{props.label}</label>
      <div className="control">
        {props.children}
        <span className="unit">{props.unit ?? ""}</span>
      </div>
    </div>
  );
}

export function Num(props: NumProps) {
  return (
    <Row label={props.label} title={props.title} unit={props.unit} htmlFor={`p-${props.name}`}>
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
    <Row label={props.label} title={props.title} unit={props.unit} htmlFor={`p-${props.name}`}>
      <select id={`p-${props.name}`} data-testid={`param-${props.name}`} value={String(props.value)}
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
    <Row label={props.label} title={props.title} unit={props.unit} htmlFor={`p-${props.name}`}>
      <label className="auto" title="Auto: let the model estimate this value">
        <input type="checkbox" checked={auto} data-testid={`param-${props.name}-auto`} aria-label={`${props.label}: estimate automatically`}
          onChange={(e) => props.onChange(e.target.checked ? null : props.fallback)} />auto
      </label>
      <NumInput {...props} value={props.value} disabled={auto} placeholder="auto" onChange={(v) => props.onChange(v)} />
    </Row>
  );
}
