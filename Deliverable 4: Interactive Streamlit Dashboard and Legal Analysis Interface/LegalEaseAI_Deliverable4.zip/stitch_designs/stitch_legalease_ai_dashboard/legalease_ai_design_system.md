---
name: "LegalEase AI — Legal Research Workspace"
description: "A calm, editorial legal-tech design system pairing deep plum authority with warm ivory paper surfaces, soft lavender accents, and champagne gold highlights."
---

## Overview

LegalEase AI is an intelligent legal analysis platform designed for attorneys, paralegals, and in-house counsel. Rather than feeling like a dense administrative console, the interface evokes a quiet, well-lit legal research desk: warm ivory paper grounds reduce eye strain during long contract reviews, deep plum anchors navigation and primary actions with quiet authority, and soft lavender and champagne gold mark active analysis, progress, and cited evidence without visual noise.

The design style is **Editorial Minimalism with Tonal Layering**: generous whitespace, crisp card surfaces with subtle warm borders and soft ambient shadows, restrained typography with high contrast, and clear, accessible status indicators.

## Colors

The palette preserves the core LegalEase AI brand colors while providing contrast-compliant foreground pairs and functional status tokens for risk, deadlines, and system states.

- **Deep Plum (`#30243D`):** Sidebar navigation, top workspace headers, and primary action buttons.
- **Soft Lavender (`#B9A7D6`):** Selected navigation states, progress indicators, active tabs, and subtle accents.
- **Warm Ivory (`#FAF7F2`):** Primary workspace canvas background, designed for sustained reading comfort.
- **Champagne Gold (`#D6B77A`):** Subtle highlights, citation pins, and key analytical icons.
- **Dark Ink (`#292532`):** Primary body copy, headings, and legal clause text.
- **Pure White (`#FFFFFF`):** Elevated content cards, document previews, and structured tables.
- **Pale Lavender (`#EAE2F4`):** Secondary panels, citation drawers, filter bars, and summary callouts.

```yaml
colors:
  deep-plum: "#30243D"
  soft-lavender: "#B9A7D6"
  warm-ivory: "#FAF7F2"
  champagne-gold: "#D6B77A"
  dark-ink: "#292532"
  pure-white: "#FFFFFF"
  pale-lavender: "#EAE2F4"

  primary: "#30243D"
  on-primary: "#FFFFFF"
  primary-hover: "#4F415C"
  primary-subtle: "#EAE2F4"
  on-primary-subtle: "#292532"

  secondary: "#B9A7D6"
  on-secondary: "#22143A"
  tertiary: "#D6B77A"
  on-tertiary: "#261A00"

  surface: "#FAF7F2"
  on-surface: "#292532"
  surface-card: "#FFFFFF"
  on-surface-card: "#292532"
  surface-panel: "#EAE2F4"
  on-surface-panel: "#292532"
  surface-muted: "#F3F0EB"
  on-surface-muted: "#5F5E5B"

  outline: "#CCC4CD"
  outline-subtle: "#E8E0E9"

  success: "#1E6B45"
  on-success: "#FFFFFF"
  success-container: "#E6F4EC"
  on-success-container: "#14492E"

  warning: "#8A5300"
  on-warning: "#FFFFFF"
  warning-container: "#FEF3DC"
  on-warning-container: "#5C3700"

  error: "#BA1A1A"
  on-error: "#FFFFFF"
  error-container: "#FFDAD6"
  on-error-container: "#410002"

  info: "#4E4068"
  on-info: "#FFFFFF"
  info-container: "#EAE2F4"
  on-info-container: "#292532"
```

## Typography

A calm editorial pairing balances legal gravitas with screen legibility. **Gelasio** brings measured serif authority to page titles and section headings without oversized display scale. **Lato** handles all body text, tables, clauses, and UI controls with clean humanist clarity. **Red Hat Mono** formats clause identifiers, statutory references, dates, and confidence scores.

```yaml
typography:
  headline-lg:
    fontFamily: "Gelasio"
    fontSize: 28px
    fontWeight: 600
    lineHeight: 36px
    letterSpacing: -0.3px
  headline-md:
    fontFamily: "Gelasio"
    fontSize: 22px
    fontWeight: 600
    lineHeight: 30px
    letterSpacing: -0.2px
  headline-sm:
    fontFamily: "Lato"
    fontSize: 18px
    fontWeight: 700
    lineHeight: 26px
    letterSpacing: 0px
  title-md:
    fontFamily: "Lato"
    fontSize: 15px
    fontWeight: 700
    lineHeight: 22px
    letterSpacing: 0px
  body-lg:
    fontFamily: "Lato"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 26px
    letterSpacing: 0px
  body-md:
    fontFamily: "Lato"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 22px
    letterSpacing: 0px
  body-sm:
    fontFamily: "Lato"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0.1px
  label-lg:
    fontFamily: "Lato"
    fontSize: 14px
    fontWeight: 600
    lineHeight: 20px
    letterSpacing: 0.1px
  label-md:
    fontFamily: "Lato"
    fontSize: 12px
    fontWeight: 600
    lineHeight: 16px
    letterSpacing: 0.2px
  label-sm:
    fontFamily: "Lato"
    fontSize: 12px
    fontWeight: 700
    lineHeight: 14px
    letterSpacing: 0.4px
  mono-sm:
    fontFamily: "Red Hat Mono"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 18px
    letterSpacing: 0px
```

## Layout & Spacing

The workspace uses a persistent **Deep Plum sidebar** (`260px` wide on desktop, collapsible drawer on tablet/mobile) paired with a **Warm Ivory fluid main canvas** (`max-width: 1280px` content container with generous padding). Layouts are structured in clean 12-column grids and simple 2- or 3-column splits practical for Streamlit `st.columns` and container blocks. A strict `4px` / `8px` spacing scale maintains visual calm.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 16px
  gutter-lg: 24px
  gutter-xl: 32px
  section: 40px
  page-margin: 32px
```

## Elevation & Depth

Hierarchy relies on tonal contrast between **Warm Ivory** (`#FAF7F2`), **Pure White** (`#FFFFFF`) cards, and **Pale Lavender** (`#EAE2F4`) secondary panels, reinforced by subtle `1px` `outline-subtle` borders and soft ambient shadows (`0 2px 10px rgba(48, 36, 61, 0.05)`). Avoid heavy drop shadows, neon glows, or excessive gradients. Use a restrained linear gradient (`#30243D` to `#3A2C4A`) only for subtle sidebar or header depth if needed.

## Shapes

Cards, panels, and interactive controls use refined, approachable corner radii that soften the formality of legal text without feeling playful.

```yaml
rounded:
  sm: 6px
  DEFAULT: 10px
  md: 12px
  lg: 16px
  xl: 20px
  full: 9999px
```

## Motion & Micro-interaction

Transitions are quiet, purposeful, and fast. Hover and selection states settle smoothly without bounce or looping animations. Honour `prefers-reduced-motion`.

```yaml
motion:
  state-change:
    duration: 150ms
    delay: 0ms
    timingFunction: ease-out
  panel-expand:
    duration: 220ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
```

## Voice & Content Strategy

- **Tone of voice:** Measured, precise, and calm—like a senior associate briefing a partner. Never alarmist, never casual, no marketing buzzwords.
- **Capitalisation:** Sentence case for all headings, navigation items, button labels, and table headers.
- **Terminology:** Use consistent legal-research terms: *Matter*, *Document*, *Clause*, *Obligation*, *Milestone*, *Risk Factor*, *Counsel Query*, *Citation*.
- **Action labels:** Clear verb-noun phrases (*Upload Document*, *Run 9-Stage Analysis*, *Export Brief*, *Ask Counsel Assistant*).
- **Status & States:** Always pair status color with a clear text label and line icon (*Low Risk*, *Moderate*, *High Risk*, *Pending Review*, *Verified*). Every view supports empty, loading, success, and error states with clear next actions.
- **Numbers & Dates:** Use `tabular-nums` for all dates (`Oct 15, 2026`), currency (`$2,500,000`), percentages (`94%`), and clause references (`§ 8.2(b)`).

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Alert** → `@components/alert.html` — `alert-info`
- **Badge** → `@components/badge.html` — `badge-numeric`, `badge-dot`
- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Table** → `@components/table.html` — `table-standard`, `table-interactive`, `table-selectable`
