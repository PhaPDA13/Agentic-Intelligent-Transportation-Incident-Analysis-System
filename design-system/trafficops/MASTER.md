# TrafficOps Design System (MASTER)

Combined **UI/UX Pro Max** (`.agents/skills/ui-ux-pro-max`) and **Frontend Design**
(`.agents/skills/frontend-design`) specification for the **Agentic Intelligent Transportation
& Incident Analysis System** operations dashboard.

## Aesthetic Direction (Night Asphalt & Road Signal Control Room)

- Calm, architectural operations console — avoids generic dark-mode SaaS card soup.
- Boldness lives in **one place**: the live camera stage & signal-colored status rule.
- Everything around the stage stays flat and disciplined (hairline rules instead of nested floating boxes).
- **Sentence case** everywhere in Vietnamese (no `text-transform: uppercase` eyebrow chrome on labels).

## Color Tokens (`:root` in `app/api/static/dashboard.html`)

| Token | Hex / Value | Role |
| --- | --- | --- |
| `--bg` | `#0b1117` | App canvas (night asphalt) |
| `--bg-rail` | `#0f1720` | Navigation rail / mobile bottom dock |
| `--bg-surface` | `#131c26` | Primary panels, unified status ledger, dialogs |
| `--bg-card` | `#1a2533` | Interactive hover surfaces, chips, subtle controls |
| `--bg-card-hover` | `#212f40` | Active / elevated hover state |
| `--bg-stage` | `#080c12` | Video stage, inputs, inset keyframe backdrop |
| `--border` | `#223041` | Default hairline divider |
| `--border-control` | `#314357` | Control borders |
| `--border-strong` | `#4f647b` | Hover / dialog borders |
| `--track` | `#243345` | Progress & chart tracks |
| `--text` | `#f2f6fa` | Primary text |
| `--text-secondary` | `#c4cfdb` | Secondary body text |
| `--muted` | `#8fa1b5` | Metadata & captions (WCAG AA+ on dark surfaces) |
| `--accent` | `#2dd4bf` | Expressway teal brand & active state |
| `--accent-strong` | `#0f5f58` | Checked switches / dark saturated user chat bubble (>7:1 WCAG AAA with `#fff`) |
| `--accent-soft` | `rgba(45, 212, 191, 0.12)` | Active nav, chips, primary subtle badges |
| `--on-accent` | `#042421` | High-contrast text on `--accent` buttons |
| `--high` / `--high-soft` | `#f87171` / `rgba(248, 113, 113, 0.14)` | Critical / congested / Level 3 |
| `--med` / `--med-soft` | `#fbbf24` / `rgba(251, 191, 36, 0.14)` | Warning / moderate / Level 2 |
| `--low` / `--low-soft` | `#34d399` / `rgba(52, 211, 153, 0.14)` | Healthy / clear / live / Level 1 |
| `--purple` / `--purple-soft` | `#a78bfa` / `rgba(167, 139, 250, 0.14)` | Semantic RAG / legal reference chips |

## Radius Hierarchy & Layout

- Outer panels & dialogs: `--radius-lg: 12px`.
- Inner tiles & video frames: `--radius-md: 8px`.
- Controls, buttons, inputs: `--radius-sm: 6px`.
- Status strip (`.kpi-grid`): **single bordered architectural band** with vertical hairlines (`2×2` hairline grid on `≤740px`).
- Camera toolbar & telemetry strip: **flat hairline-separated rows** inside `.camera-panel` (layout switcher + camera filter chips share one row above telemetry).
- Camera cards: **header strip (`.cam-overlay-top`) above `.cam-stage`** (never overlaps the live frame) paired with a flush footer (`border-top` `.cam-actions` blend).
- Inspector drawer (`#inspector`): single `.verdict-box` highlight followed by **hairline-divided flat sections** (no nested card stacks).

## Typography & Accessibility

- **UI Sans:** `"Segoe UI Variable Text", "Inter", "Segoe UI", system-ui, sans-serif` (offline-safe Vietnamese diacritics).
- **Mono / Telemetry only:** `"Cascadia Mono", "Consolas", monospace` with `tabular-nums` (clock, speed, frame counts).
- Visible `:focus-visible` ring (`2px solid var(--accent)`), `scroll-padding-top: 76px` on dialogs, `prefers-reduced-motion` honored, `44px` coarse touch targets.
- Keep all IDs/data-roles bound by `app/api/static/control.js`, preserve `X-Traffic-Control: 1` on `/api/v1/control/*` writes, and bump `?v=` on `control.css` / `control.js` links whenever changing them (`control.css?v=11`).
